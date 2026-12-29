# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 统一训练引擎（Trainer）
"""
统一训练引擎（Trainer）

纯执行引擎，只负责循环流程，不包含任何任务特定逻辑。
所有任务逻辑通过 BaseTask 组件注入（分类 / 检测 / 分割 / 自定义任务）。

能力：
- AMP（fp16 GradScaler）、梯度累积（含 epoch 末 flush）
- 验证循环接入任务 MetricCollection（epoch 级指标）
- 多卡训练（DDP，strategy="ddp"），rank0 专属日志/保存
- 工作目录（work_dir）隔离、完整断点续训（model/optimizer/scheduler/scaler/callbacks/rng）
- 统一日志：utils.logging.TrainingLogger（console + file + JSONL + TensorBoard）
"""

import dataclasses
import functools
import hashlib
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..errors import ExtensionError
from ..utils import get_device, set_seed
from ..utils.logging import TrainingLogger
from .callbacks import Callback, CallbackList, ModelCheckpoint, ProgressBar
from .checkpoint import normalise_state_dict as _normalise_state_dict
from .checkpoint import unwrap_module as _unwrap_module
from .contract import check_batch_fields, check_task_data, check_task_model
from .optim.schedulers import is_step_level_scheduler
from .tasks import BaseTask

#: 完整 checkpoint 的结构版本。
#: 只要 checkpoint 的字段结构发生变化就必须递增，使旧文件被**明确拒绝**，
#: 而不是按错误的结构解出一份看似正常的训练状态（ADR-0009）。
#:
#: v2：新增 ``history`` / ``history_epochs``（训练历史与各行的绝对 epoch），
#: 让 resume 后能写回「前 + 后」的 history.csv 与绝对 ``best_epoch``（BUG-028）；
#: 旧 v1 文件缺少这些字段时按空历史加载，行为向后兼容。
CHECKPOINT_SCHEMA_VERSION = 2


def _flatten_metric_values(logs: Dict[str, Any]) -> Dict[str, Any]:
    """把非标量指标展开成标量子键，避免 ``float(list)`` 直接崩掉训练。

    ``MeanIoU/DiceScore(per_class=True)``、``average="none"`` 等配置会返回 ``list``，
    经 ``_evaluate`` 进入 epoch 汇总后，``TrainingLogger.log_metrics`` 与
    ``ProgressBar`` 都会做 ``float(v)`` → ``TypeError: float() argument must be a
    string or a real number, not 'list'``，训练在**第一个 epoch 末尾**崩溃。

    这里展开为 ``key_0 / key_1 / ...``：既不再崩，又保留了逐类信息
    （取均值会丢掉"哪一类差"这个关键信息）。其余值原样透传。
    """
    flat: Dict[str, Any] = {}
    for key, value in logs.items():
        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                try:
                    flat[f"{key}_{idx}"] = float(item)
                except (TypeError, ValueError):
                    continue
        else:
            flat[key] = value
    return flat


def _make_scaler(amp: bool, device: torch.device):
    """创建 AMP GradScaler（仅 CUDA 启用）。"""
    if not amp or device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # pragma: no cover
        try:
            return torch.cuda.amp.GradScaler()
        except Exception:
            return None


def _derive_epoch_seed(base_seed: int, epoch: int, rank: int, tag: str) -> int:
    """由 ``(seed, epoch, rank, tag)`` 派生 63-bit 非负整数，作为每 epoch 的随机源种子。

    用于 ``torch.Generator.manual_seed``：让第 E 个 epoch 的数据顺序/worker 增广只由
    ``training.seed``、绝对 epoch 与 rank 决定，与主进程全局 RNG 在保存前的消费历史无关。
    因此「连续训练的第 E 个 epoch」与「resume 后跑的第 E 个 epoch」必然一致（`BUG-033`）。

    使用 sha256 而不是内置 ``hash()``：后者受 ``PYTHONHASHSEED`` 盐化影响，跨进程
    （torchrun / DataLoader spawn worker）不稳定，不能作为可复现种子来源。
    """
    payload = f"{int(base_seed)}:{int(epoch)}:{int(rank)}:{tag}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _seed_dataloader_worker(worker_id: int) -> None:
    """DataLoader worker 初始化：由 ``torch.initial_seed()`` 派生 python/numpy/torch 种子。

    在 worker 进程内 ``torch.initial_seed()`` 等于 ``base_seed + worker_id``，而
    ``base_seed`` 由主进程 ``loader.generator`` 抽取（本模块按 epoch/rank 确定性设置）；
    因此 transform 里用 ``random`` / ``np.random`` / ``torch`` 随机都能跨 resume 复现
    （`BUG-033`：此前 worker 的 numpy/python 随机性未受主进程种子控制，persistent worker
    续训后增广不可复现）。
    """
    seed = int(torch.initial_seed())
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _worker_init_with_user(worker_id: int, user_init_fn: Any = None) -> None:
    """先做确定性种子派生，再执行用户自定义 ``worker_init_fn``（用户逻辑优先）。"""
    _seed_dataloader_worker(worker_id)
    if user_init_fn is not None:
        user_init_fn(worker_id)


class _CompiledFallbackModule(nn.Module):
    """``torch.compile`` 包装 + 首步执行失败时自动回退 eager 的安全外壳（`BUG-035`）。

    背景：``_wrap_model`` 此前只在 ``torch.compile(model)`` 的**构造期**捕获异常；
    若包装成功但首次前向/反向执行失败（如 unsupported op、后端编译失败），训练直接
    崩溃，降级承诺不成立。

    设计要点：

    - 保留 ``_orig_mod`` 指向原始 eager 模型（与 ``torch.compile`` 的
      ``OptimizedModule`` 同名的包装前缀），``_unwrap_module`` / ``normalise_state_dict``
      / EMA / EarlyStopping 的键约定完全不变；回退只切换前向调用路径，**不**重建模型、
      优化器或 DDP 包装，因此参数对象、优化器动量、DDP reducer 全部保持有效；
    - 编译产物用 ``object.__setattr__`` 存为普通属性，不注册为子模块，避免参数/状态
      在模块树里重复出现（否则 state_dict 会同时出现两份键）；
    - 前向抛异常时记录告警并立刻用 eager 重试同一前向；若 eager 也失败，抛带双方原因
      的 ``RuntimeError`` 提示关闭 ``training.compile``；
    - :meth:`fallback_to_eager` 供 Trainer 在 backward 等前向之外的失败路径显式切换。
    """

    def __init__(self, eager: nn.Module, compiled: Any, logger: Optional[Any] = None):
        super().__init__()
        self._orig_mod = eager
        # 编译产物内部持有 eager 引用；作为普通属性保存，不注册为子模块（避免重复参数）
        object.__setattr__(self, "_compiled_callable", compiled)
        object.__setattr__(self, "_fallback_logger", logger)
        self._compile_fallback_active = True
        self._compile_fallback_reason: Optional[str] = None

    @property
    def compile_fallback_active(self) -> bool:
        """是否仍在走编译路径（False 表示已回退 eager）。"""
        return self._compile_fallback_active

    def _warn(self, msg: str) -> None:
        logger = getattr(self, "_fallback_logger", None)
        if logger is not None:
            logger.warning(msg)
        else:  # pragma: no cover - 无 logger 的极端情况
            warnings.warn(msg, RuntimeWarning, stacklevel=3)

    def fallback_to_eager(self, reason: Optional[BaseException] = None) -> None:
        """切换到 eager 前向（幂等）；不改变参数/优化器/DDP 包装，只记录告警。"""
        if not self._compile_fallback_active:
            return
        self._compile_fallback_active = False
        detail = f"{type(reason).__name__}: {reason}" if reason is not None else "unknown"
        self._compile_fallback_reason = detail
        self._warn(
            "torch.compile 首步执行失败，已回退 eager 模式继续训练"
            f"（不重建模型/优化器/DDP 包装，参数与优化器状态保持不变）：{detail}。"
            "若继续失败请关闭 training.compile 或检查模型算子是否受 inductor 支持。"
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if not self._compile_fallback_active:
            return self._orig_mod(*args, **kwargs)
        try:
            return self._compiled_callable(*args, **kwargs)
        except Exception as exc:
            self.fallback_to_eager(exc)
            try:
                return self._orig_mod(*args, **kwargs)
            except Exception as eager_exc:
                raise RuntimeError(
                    "torch.compile 首步执行失败并回退 eager 后仍失败："
                    f"compile 错误={type(exc).__name__}: {exc}；"
                    f"eager 错误={type(eager_exc).__name__}: {eager_exc}。"
                    "请关闭 training.compile，或检查模型/数据/算子实现。"
                ) from eager_exc


def _infer_batch_size(batch: Dict[str, Any]) -> int:
    """从 batch 取样本数，用于按样本数加权指标的均值。

    只认明确的图像键（``image`` / SimCLR 的 ``image1``），取不到就**显式报错**。
    v1.0.0 用的是「遍历 step_result 与 batch 的所有值、取第一个带 batch 维的张量」，
    当 ``preds``/``targets`` 是 ``(Tensor, Tensor)`` 形态时会返回 **tuple 的长度 2**
    作为 batch size；``except: return 1`` 也会把错误静默成「每个 batch 记 1 个样本」。
    """
    if isinstance(batch, dict):
        for key in ("image", "image1", "image2"):
            value = batch.get(key)
            if value is not None and hasattr(value, "shape") and value.dim() > 0:
                return int(value.shape[0])
    raise ValueError(
        "无法从 batch 推断 batch size：batch 必须含形如 (B, ...) 的 'image' 键"
        "（SimCLR 可用 'image1'/'image2'）。自定义任务请确保 batch 携带 image。"
    )


def _values_equal(a: Any, b: Any) -> bool:
    """安全比较两个标量/数组是否相等（避免 numpy 数组触发二义性真值错误）。"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
        except Exception:
            return False
    try:
        return bool(a == b)
    except Exception:
        return a is b


def _concat_objects(objs: List[Any]) -> Any:
    """递归合并 DDP ``all_gather`` 得到的各 rank 对象。

    容器类型决定合并语义（与内置任务的返回约定一一对应）：

    - ``Tensor``：沿 dim=0 拼接（batch 维）；
    - ``list``：**按样本排列的变长结果**，逐元素 extend；
    - ``tuple``：**固定字段结构**，按位置递归合并；
    - ``dict``：按 key 递归合并；
    - 其它：要求各 rank 完全一致。

    注意 tuple 不能像 list 那样 extend：检测任务的
    ``preds = (boxes_list, scores_list, labels_list)`` 一旦被拍平成 6 元组，
    ``task.update_metrics`` 的三元解包就会出错（ADR-0009 的 D5）。
    """
    if not objs:
        return objs
    first = objs[0]

    if isinstance(first, torch.Tensor):
        if not all(isinstance(o, torch.Tensor) for o in objs):
            raise TypeError("DDP gathered objects have inconsistent tensor structure")
        return torch.cat(objs, dim=0)

    if isinstance(first, list):
        if not all(isinstance(o, list) for o in objs):
            raise TypeError("DDP gathered objects have inconsistent list structure")
        merged: List[Any] = []
        for obj in objs:
            merged.extend(obj)
        return merged

    if isinstance(first, tuple):
        if not all(isinstance(o, tuple) and len(o) == len(first) for o in objs):
            raise ValueError("DDP gathered tuples have inconsistent structure")
        parts = [_concat_objects([obj[i] for obj in objs]) for i in range(len(first))]
        # 保留 namedtuple 的类型语义
        if hasattr(first, "_fields"):
            return type(first)(*parts)
        return tuple(parts)

    if isinstance(first, dict):
        keys = set(first)
        if not all(isinstance(o, dict) and set(o) == keys for o in objs):
            raise ValueError("DDP gathered dictionaries have inconsistent keys")
        return {key: _concat_objects([obj[key] for obj in objs]) for key in first}

    if any(not _values_equal(o, first) for o in objs[1:]):
        raise ValueError("DDP gathered scalar objects have inconsistent values")
    return first


def _gather_tuple(seq: List[Any]) -> Any:
    """seq: 各 rank 的 (preds, targets) 元组列表 -> (合并 preds, 合并 targets)。"""
    preds = [item[0] for item in seq]
    targets = [item[1] for item in seq]
    return _concat_objects(preds), _concat_objects(targets)


def _move_objects(value: Any, device: torch.device) -> Any:
    """把嵌套结构里的张量递归搬到 ``device``，非张量原样返回。

    支持 ``Tensor / dict / list / tuple``（含 namedtuple），覆盖内置任务的
    ``preds = (boxes_list, scores_list, labels_list)`` 等变长容器结构。

    DDP 跨设备聚合依赖它：``all_gather_object`` 收集到的张量仍停留在各自 GPU，
    直接 ``torch.cat`` 会因跨设备而失败；聚合前统一转 CPU、合并后再搬回训练设备，
    是 NCCL 下最稳妥的对象聚合方式（契约 P2-4.2）。
    """
    if isinstance(value, torch.Tensor):
        if value.device == device:
            return value
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_objects(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_objects(item, device) for item in value]
    if isinstance(value, tuple):
        parts = [_move_objects(item, device) for item in value]
        if hasattr(value, "_fields"):
            return type(value)(*parts)
        return tuple(parts)
    return value


def _gather_preds_targets(
    step_result: Dict[str, Any],
    world_size: int,
    rank: int,
    device: Optional[torch.device] = None,
) -> Optional[Tuple[Any, Any]]:
    """``all_gather`` 各 rank 的 (preds, targets) 并递归合并。

    训练中验证与独立 ``Trainer.validate()`` **共用本函数**，以保证两条路径的全局
    指标口径一致（ADR-0009 / D8）。

    聚合前先把 preds/targets 递归搬到 **CPU**：``all_gather_object`` 会 pickle 对象，
    而各 rank 的张量停留在各自的 GPU 上，合并阶段的 ``torch.cat`` 会直接报
    "Expected all tensors to be on the same device"。给定 ``device`` 时，合并结果
    会再递归搬回该设备，供 ``task.update_metrics`` 正常使用。

    Args:
        step_result: 单步验证结果（需含 ``preds`` / ``targets``）。
        world_size: 进程数。
        rank: 当前 rank。
        device: 合并结果要搬回的训练设备；None 时保持 CPU（供旧调用方使用）。

    Returns:
        rank0 上返回合并后的 ``(preds, targets)``；非 rank0 或 step_result 不含
        preds/targets 时返回 ``None``。
    """
    import torch.distributed as dist

    preds = step_result.get("preds")
    targets = step_result.get("targets")
    if preds is None or targets is None:
        return None
    # 统一转 CPU 再通信：避免各 rank 的 GPU 张量被 cat 到同一设备时失败
    cpu_payload = (
        _move_objects(preds, torch.device("cpu")),
        _move_objects(targets, torch.device("cpu")),
    )
    gathered: List[Any] = [None] * world_size
    dist.all_gather_object(gathered, cpu_payload)
    if rank != 0:
        return None
    merged = _gather_tuple(gathered)
    if device is None:
        return merged
    return _move_objects(merged[0], device), _move_objects(merged[1], device)


def _gather_scalar_stats(
    metric_sums: Dict[str, float],
    metric_counts: Dict[str, int],
    world_size: int,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """``all_gather`` 各 rank 的标量日志加权和 / 样本数，返回**全局**累计值。

    验证循环里每个 rank 只跑验证集的本地分片，``step_result`` 的标量（``loss``、
    子损失等）是按本地 batch 加权的局部均值。若直接用本地分片值更新 epoch 汇总，
    rank0 的 ``val_loss`` / best / 早停 / plateau 都只基于分片数据，与单卡口径不可比
    （`DR-TRAIN-13`，`BUG-002`）。

    本函数把 ``{key: sum(value*batch_size)}`` 与 ``{key: sum(batch_size)}`` 一起聚合：
    - 各 rank 样本数可能不同（最后一个 batch 更小），必须按样本数加权而非等权平均；
    - 聚合后**每个** rank 都拿到同一份全局值，保证后续 scheduler（plateau 的
      monitor）在所有 rank 上看到同一个输入（`BUG-003` 依赖此一致性）；
    - 键集合不一致时（自定义任务按 rank 返回不同分项）取并集，缺失键按 0 贡献。

    通信走 ``all_gather_object``（与 ``_gather_preds_targets`` 一致），因此 CPU gloo
    与 CUDA NCCL 都可用，且不依赖张量所在设备。
    """
    import torch.distributed as dist

    gathered: List[Any] = [None] * world_size
    dist.all_gather_object(gathered, (dict(metric_sums), dict(metric_counts)))

    global_sums: Dict[str, float] = {}
    global_counts: Dict[str, int] = {}
    for sums, counts in gathered:
        for key, value in sums.items():
            global_sums[key] = global_sums.get(key, 0.0) + float(value)
        for key, value in counts.items():
            global_counts[key] = global_counts.get(key, 0) + int(value)
    return global_sums, global_counts


class Trainer:
    """统一训练引擎。

    Args:
        task: BaseTask 实例（任务逻辑）。
        train_loader: 训练数据加载器。
        val_loader: 验证数据加载器（可选）。
        callbacks: 回调列表。
        work_dir: 工作目录（可选；提供后日志/检查点均在其中）。
        device: 设备（'auto' / 'cpu' / 'cuda' / 'cuda:0' 等）。
        max_epochs: 最大训练轮数。
        gradient_clip_val: 梯度裁剪范数阈值（None 表示不裁剪）。
        log_interval: 日志打印间隔（batch 数）。
        amp: 是否启用自动混合精度（仅 CUDA 生效）。
        accumulate_grad_batches: 梯度累积步数。
        seed: 随机种子。
        resume_from: 检查点路径（None 不恢复）。
        strategy: 'auto' / 'ddp' / 'none'。
        devices: DDP 使用的设备列表（如 [0, 1]；None 时使用 LOCAL_RANK）。
        find_unused_parameters: DDP 是否查找未使用参数。
        compile: 是否启用 torch.compile（DDP wrap 前编译；失败自动降级并告警）。
        channels_last: 是否将模型转为 channels_last 内存格式（卷积网络友好）。
        logger: 自定义 TrainingLogger（默认自动创建）。
    """

    def __init__(
        self,
        task: BaseTask,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        callbacks: Optional[List[Callback]] = None,
        work_dir: Optional[str] = None,
        device: str = "auto",
        max_epochs: int = 10,
        gradient_clip_val: Optional[float] = None,
        gradient_clip_value: Optional[float] = None,
        log_interval: int = 50,
        amp: bool = False,
        accumulate_grad_batches: int = 1,
        seed: Optional[int] = None,
        resume_from: Optional[str] = None,
        strategy: str = "auto",
        devices: Optional[List[int]] = None,
        find_unused_parameters: bool = False,
        compile: bool = False,
        channels_last: bool = False,
        logger: Optional[TrainingLogger] = None,
        config_hash: Optional[str] = None,
        non_blocking: bool = False,
    ):
        self.task = task
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.work_dir = work_dir
        self.max_epochs = max_epochs
        self.gradient_clip_val = gradient_clip_val
        self.gradient_clip_value = gradient_clip_value
        self.log_interval = log_interval
        self.amp = amp
        self.accumulate_grad_batches = max(1, int(accumulate_grad_batches))
        self.seed = seed
        self.resume_from = resume_from
        self.find_unused_parameters = find_unused_parameters
        self.compile = compile
        self.channels_last = channels_last
        # 解析后配置的哈希：写入 checkpoint 并在 resume 时校验配置一致性
        self.config_hash = config_hash
        # CPU→GPU 非阻塞搬运：需要配合 DataLoader(pin_memory=True) 才有收益
        self.non_blocking = bool(non_blocking)
        # 评估通信统计（分布式下由 _gather_and_update_metrics 累加）
        self.gather_stats: Dict[str, float] = {
            "calls": 0,
            "ms_total": 0.0,
            "local_samples": 0,
        }

        # 分布式状态
        self.strategy = strategy
        self.devices = devices
        self.is_distributed = False
        self.rank = 0
        self.world_size = 1
        # 用户显式请求的设备（"auto" / "cpu" / "cuda" / "cuda:1"）。
        # NCCL/Gloo 后端选择与"是否自动绑卡"都依赖它，而这两件事发生在
        # self.device 确定之前，所以先留一份原始值。
        self._requested_device = str(device)
        self._init_distributed()

        # 设备设置
        if self.is_distributed and torch.cuda.is_available() and self._requested_device != "cpu":
            # CUDA DDP：每个进程绑定自己的卡。显式给出 devices 时按 LOCAL_RANK 取对应卡，
            # 否则 --devices 是个只被赋值、从不读取的死参数（用户以为用了 1、3 号卡，
            # 实际仍按 LOCAL_RANK 用 0、1 号卡，且不会有任何提示）。
            local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
            self.device = self._resolve_ddp_device(local_rank)
            torch.cuda.set_device(self.device)
        else:
            # 单卡、CPU gloo 分布式、或用户显式指定 cpu：走通用设备解析
            self.device = get_device(device)
        self.scaler = _make_scaler(self.amp, self.device)

        # 日志
        log_dir = os.path.join(work_dir, "logs") if work_dir else None
        tb_dir = os.path.join(work_dir, "tb") if work_dir else None
        self.logger = logger or TrainingLogger("dvisionix.trainer", log_dir=log_dir, tb_dir=tb_dir)
        self.logger.info(
            f"Using device: {self.device}, amp: {bool(self.scaler)}, strategy: {self.strategy}"
        )

        # 回调系统
        default_callbacks = [ProgressBar(log_interval=log_interval)]
        if callbacks:
            self.callbacks = CallbackList(default_callbacks + callbacks)
        else:
            self.callbacks = CallbackList(default_callbacks)

        # 训练状态
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[Any] = None
        self.scheduler_monitor: Optional[str] = None
        self.current_epoch = 0
        self.global_step = 0
        #: 最近一个训练 batch 是否真正执行了 ``optimizer.step()``（`BUG-034`）。
        #: 梯度累积窗口内的 micro-batch 为 False，窗口末（含尾窗）step 后为 True；
        #: 验证 batch 恒为 False。EMA 等按「优化步」更新的回调读取该标记，避免
        #: 在累积窗口内按 micro-batch 重复更新（等效 decay^accum）。
        self.optimizer_stepped = False
        self.stop_training = False
        #: 首个训练 batch 的字段校验只做一次（整个 fit 一次），避免每步开销。
        self._batch_fields_checked = False
        self._last_evaluation_report = None
        self._last_eval_sample_count = 0
        self._last_eval_protocol = None
        #: BUG-033：epoch 末的逐 rank RNG 快照（``{rank: state}``）。在 ``fit`` 的每个
        #: epoch 末、``on_epoch_end`` 回调（ModelCheckpoint 保存）之前由所有 rank 共同
        #: 填充；非 epoch 末时机直接 ``save_checkpoint`` 时为空，退回 rank0 当前状态。
        self._per_rank_rng_snapshot: Optional[Dict[int, Dict[str, Any]]] = None
        #: 已注入确定性 worker 种子配置的 loader id（避免重复注入/重复告警）。
        self._worker_seeded_loader_ids: set = set()
        #: BUG-035：``compile=True`` 时包装模型的安全外壳（可回退 eager）；
        #: 构造期 compile 失败或未开启 compile 时为 None。
        self._compile_wrapper: Optional[_CompiledFallbackModule] = None
        self.history: List[Dict[str, float]] = []
        #: ``history`` 每行对应的**绝对 epoch**（下标与 history 对齐）。
        #: resume 后 history 前缀来自 checkpoint，行序不再等于「0-based 行号」，
        #: 因此 best_metrics.csv 的 best_epoch 必须用这里的绝对 epoch（BUG-028）。
        self._history_epochs: List[int] = []
        self.teacher_logits = None  # DistillCallback 使用

    # ------------------------------------------------------------------
    # 分布式
    # ------------------------------------------------------------------
    def _init_distributed(self) -> None:
        import torch.distributed as dist

        if self.strategy == "auto":
            # 判定为 DDP 的条件（满足任一即可，契约 P2-4.1）：
            # 1. 进程组已初始化且 world_size > 1（torchrun / mp.spawn / 手动 init）；
            # 2. 环境里同时存在 RANK 与 WORLD_SIZE 且 WORLD_SIZE > 1 —— torchrun
            #    会注入这些变量，但此时进程组可能尚未初始化，不能只看 dist 状态。
            # 两者都不满足时保持单进程，避免误把普通 python 启动当成分布式。
            group_ready = (
                dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
            )
            launched_by_torchrun = False
            rank_env = os.environ.get("RANK")
            world_env = os.environ.get("WORLD_SIZE")
            if rank_env is not None and world_env is not None:
                try:
                    launched_by_torchrun = int(world_env) > 1
                except (TypeError, ValueError):
                    launched_by_torchrun = False
            self.strategy = "ddp" if (group_ready or launched_by_torchrun) else "none"
        if self.strategy == "ddp":
            if not dist.is_initialized():
                if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
                    raise RuntimeError(
                        "strategy='ddp' 要求进程组已初始化。请用 torchrun 启动"
                        "（会注入 RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT），"
                        "或先自行调用 dist.init_process_group(backend='gloo')"
                        "（CPU 双进程一致性测试见 tests/test_training/test_ddp_cpu.py）。"
                    )
                # 后端按**实际使用的设备**选择，而不是 torch.cuda.is_available()：
                # 后者会在"有 GPU 但用户显式按 cpu 跑"时选 NCCL 去 all-reduce CPU 张量，
                # 报出的错误与真实原因完全无关。
                use_cuda = torch.cuda.is_available() and self._requested_device != "cpu"
                dist.init_process_group(backend="nccl" if use_cuda else "gloo")
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.is_distributed = True
        else:
            self.is_distributed = False
            self.rank = 0
            self.world_size = 1

    def _is_rank0(self) -> bool:
        return not self.is_distributed or self.rank == 0

    def _resolve_ddp_device(self, local_rank: int) -> torch.device:
        """决定本进程在 CUDA DDP 下绑定的卡。

        ``--devices 1,3`` 应当依次映射到 local_rank 0、1；此前 ``self.devices``
        只被赋值、从不读取，是个**死参数**：用户以为用了 1、3 号卡，实际仍按
        LOCAL_RANK 用 0、1 号卡，且不会有任何提示。
        """
        index = local_rank
        if self.devices and local_rank < len(self.devices):
            index = int(self.devices[local_rank])
        return torch.device(f"cuda:{index}")

    def _broadcast_stop_training(self) -> None:
        """把 rank0 的 ``stop_training`` 广播给所有 rank，保证同时退出 epoch 循环。

        早停等回调只在 rank0 依据全局指标决策（rank≠0 的 ``val_*`` 恒为 0，
        会得出完全不同的结论）。若各 rank 各自决定，rank0 退出循环后其余 rank 仍会
        进入下一轮 DDP 集合通信，**永久 hang** —— 而 ``base.yaml`` 里早停是默认开启的。
        """
        if not self.is_distributed:
            return
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return
        flag = [bool(self.stop_training) if self._is_rank0() else False]
        dist.broadcast_object_list(flag, src=0)
        self.stop_training = bool(flag[0])

    def _broadcast_scheduler_state(self) -> None:
        """把 rank0 完成 epoch 级 step 后的 LR / scheduler 状态同步给其它 rank。

        epoch 级 scheduler 只由 rank0 step（见 ``fit``）：带 monitor 的 scheduler
        依赖验证指标，而任务级指标只在 rank0 上完整，各 rank 独立 step 会让 LR
        与优化器状态静默分叉（`DR-TRAIN-13`，`BUG-003`）。

        广播两类内容：

        - 各 param group 的 ``lr``：非 rank0 的 scheduler 不再 step，优化器里的
          LR 必须显式同步，否则各 rank 用不同学习率更新权重；
        - scheduler 的 ``state_dict``（可序列化时）：让非 rank0 的内部计数器
          （如 plateau 的 ``best`` / ``num_bad_epochs``）与 rank0 保持一致，避免
          后续复用该状态时出现分叉。个别自定义 scheduler 的状态不可 pickle 时
          退化为只同步 LR —— 状态广播失败不能让各 rank 在集合通信上失步。
        """
        if not self.is_distributed or self.optimizer is None:
            return
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return

        payload: Optional[Dict[str, Any]] = None
        if self._is_rank0():
            scheduler_state = None
            if self.scheduler is not None and hasattr(self.scheduler, "state_dict"):
                candidate = self.scheduler.state_dict()
                try:
                    import pickle

                    pickle.dumps(candidate)
                except Exception:  # pragma: no cover - 仅自定义 scheduler 会触发
                    self.logger.warning("scheduler.state_dict 不可序列化，DDP 下只同步 LR")
                    candidate = None
                scheduler_state = candidate
            payload = {
                "lr": [float(group["lr"]) for group in self.optimizer.param_groups],
                "scheduler_state": scheduler_state,
            }

        objects: List[Any] = [payload]
        dist.broadcast_object_list(objects, src=0)
        received = objects[0]
        if received is None:  # pragma: no cover - rank0 总会给出 payload
            return

        # 先恢复 scheduler 内部状态（非 rank0），再按 rank0 的 LR 写回 param_groups：
        # LRScheduler.load_state_dict 不会改优化器的 lr，顺序反过来会被覆盖。
        state = received.get("scheduler_state")
        if (
            state is not None
            and not self._is_rank0()
            and self.scheduler is not None
            and hasattr(self.scheduler, "load_state_dict")
        ):
            self.scheduler.load_state_dict(state)
        for group, lr in zip(self.optimizer.param_groups, received.get("lr") or []):
            group["lr"] = float(lr)

    def _make_distributed_loader(self, loader: DataLoader, shuffle: bool) -> DataLoader:
        if not self.is_distributed:
            return loader
        from torch.utils.data.distributed import DistributedSampler

        # BUG-032：DistributedSampler 默认 drop_last=False 会 padding 复制样本凑齐
        # total_size；重复样本既进入训练梯度，也被验证全局统计重复计票（val_loss /
        # 指标口径偏移）。显式 drop_last=True 丢弃不能整除的尾样本，保证每个 epoch
        # 每个样本最多出现一次；代价是尾样本不参与该 epoch（验证集只覆盖被保留的
        # 子集，val_loss 等按实际覆盖样本数加权，不重复加权；数据量可整除时与单进程
        # 全量口径一致）。
        sampler = DistributedSampler(
            loader.dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
            drop_last=True,
            # BUG-033：训练 seed 参与 DDP 乱序（此前固定 seed=0，不同 training.seed
            # 的 DDP 数据顺序完全相同）；set_epoch 使用绝对 epoch，resume 后对齐。
            seed=int(self.seed) if self.seed is not None else 0,
        )
        # DDP 下要求各 rank 批数一致，DataLoader drop_last=True 避免 all_gather 死锁
        # （各 rank 批数一致也保证 sampler 尾样本丢弃后不会出现半个 batch 的不对称）。
        # pin_memory / persistent_workers / prefetch_factor 一并继承原 loader 的设置。
        extra: Dict[str, Any] = {}
        if loader.num_workers > 0:
            extra["persistent_workers"] = loader.persistent_workers
            if loader.prefetch_factor is not None:
                extra["prefetch_factor"] = loader.prefetch_factor
        return DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            sampler=sampler,
            num_workers=loader.num_workers,
            collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            drop_last=True,
            **extra,
        )

    def _set_sampler_epoch(self, epoch: int) -> None:
        # 内置单设备路径保持原行为（旧实现仅 DDP 调用）；仅扩展任务在单设备下
        # 也需要绝对 epoch 驱动显式采样策略，才能与 DDP 一样在 resume 后对齐。
        if not self.is_distributed and getattr(self.task, "extension_descriptor", None) is None:
            return
        for loader in (self.train_loader, self.val_loader):
            if loader is None:
                continue
            for attr in ("sampler", "batch_sampler"):
                sampler = getattr(loader, attr, None)
                if sampler is not None and hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)

    def _prepare_dataloader_for_epoch(self, epoch: int) -> None:
        """让本 epoch 的 batch 顺序 / worker 随机性只由 ``(seed, epoch, rank)`` 决定。

        `BUG-033` 修复前：训练数据顺序依赖主进程全局 RNG 状态（``RandomSampler`` 与
        DataLoader ``base_seed`` 都从全局 RNG 抽取），DDP 下所有 rank 又被恢复成 rank0
        的 RNG；worker 的随机增广在 persistent worker / 跨进程续训时也不可复现。

        修复后（``seed`` 非 None 时）：

        - 每个 epoch 为 train/val loader 各建一个独立 ``torch.Generator``，种子由
          ``(training.seed, 绝对 epoch, rank, tag)`` 派生；同时挂到 loader（决定 worker
          ``base_seed``）与 ``RandomSampler``（决定 shuffle 顺序）。于是连续训练的第 E 个
          epoch 与 resume 后的第 E 个 epoch **无论主进程 RNG 之前消费过什么**都一致；
        - worker 用 :func:`_seed_dataloader_worker` 从 ``torch.initial_seed()`` 派生
          python/numpy/torch 种子（transform 里三种随机源都可复现）；
        - ``persistent_workers=True`` 的 worker RNG 会跨 epoch 延续（新 worker 只能由
          base_seed 重新播种，无法复现旧 worker 的中间状态），因此 ``seed`` 非 None 时
          禁用该优化、每个 epoch 重建 worker，保证 resume 与连续训练一致。

        ``seed is None`` 时保持旧行为（使用全局 RNG，不承诺逐位复现）。
        """
        if self.seed is None:
            return
        base_seed = int(self.seed)
        for tag, loader in (("train", self.train_loader), ("val", self.val_loader)):
            if loader is None:
                continue
            generator = torch.Generator()
            generator.manual_seed(_derive_epoch_seed(base_seed, epoch, self.rank, tag))
            # DataLoader._base_seed 从 loader.generator 抽取（决定 worker 种子）
            loader.generator = generator
            # RandomSampler 自带 generator；DistributedSampler 的顺序由 set_epoch 决定
            sampler = getattr(loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "generator"):
                sampler.generator = generator
            if getattr(loader, "num_workers", 0) > 0:
                self._configure_worker_seeding(loader)

    def _configure_worker_seeding(self, loader: DataLoader) -> None:
        """给多 worker loader 注入确定性 ``worker_init_fn``，并禁用 persistent workers。

        仅在 ``seed`` 非 None 时由 :meth:`_prepare_dataloader_for_epoch` 调用。
        persistent workers 只在创建时调用一次 ``worker_init_fn``，之后 RNG 状态随
        epoch 延续；resume 后新 worker 只能从当 epoch 的 ``base_seed`` 重新播种，无法
        复现连续训练里「旧 worker 已消费若干随机数」的状态。因此这里明确降级为每
        epoch 重建 worker（并告警），以可复现性优先。
        """
        if id(loader) in self._worker_seeded_loader_ids:
            return
        self._worker_seeded_loader_ids.add(id(loader))
        user_init = getattr(loader, "worker_init_fn", None)
        if user_init is None:
            loader.worker_init_fn = _seed_dataloader_worker
        elif user_init is not _seed_dataloader_worker:
            loader.worker_init_fn = functools.partial(
                _worker_init_with_user, user_init_fn=user_init
            )
        if getattr(loader, "persistent_workers", False):
            # DataLoader.__setattr__ 禁止初始化后修改 persistent_workers；这里在首个 epoch
            # 开始迭代之前用 object.__setattr__ 绕过守卫关闭它，并清掉可能已存在的持久
            # 迭代器引用，使每个 epoch 都按当 epoch 的 base_seed 重建 worker。
            object.__setattr__(loader, "persistent_workers", False)
            object.__setattr__(loader, "_iterator", None)
            self.logger.warning(
                "training.seed 非 None：为保证 resume 后每个 epoch 的 worker 随机种子可复现，"
                "已禁用 DataLoader persistent_workers（每个 epoch 重建 worker）。"
                "如需保留 persistent_workers，请接受 worker 增广在 resume 后不保证逐位一致。"
            )

    def _scheduler_context(self) -> Dict[str, int]:
        """构造 ``task.scheduler_context``：总 epoch 数 + 每 epoch 的 optimizer step 数。

        ``steps_per_epoch = ceil(len(train_loader) / accumulate_grad_batches)``，与
        ``_run_epoch`` 触发 optimizer step 的条件严格一致（尾窗不足也 step 一次）。
        必须在 DDP loader 重建**之后**计算，才能拿到每 rank 的实际批数（`BUG-035`）。
        """
        total_batches = len(self.train_loader)
        accum = max(1, int(self.accumulate_grad_batches))
        steps_per_epoch = max(1, (total_batches + accum - 1) // accum)
        return {"epochs": max(1, int(self.max_epochs)), "steps_per_epoch": steps_per_epoch}

    def _compile_fallback_active(self) -> bool:
        """当前是否仍在走 ``torch.compile`` 路径（已回退或未开启 compile → False）。"""
        wrapper = getattr(self, "_compile_wrapper", None)
        return bool(wrapper is not None and wrapper.compile_fallback_active)

    def _fallback_compile_to_eager(self, exc: BaseException) -> bool:
        """把 compile 包装切回 eager（幂等）；返回是否确实发生了回退。"""
        wrapper = getattr(self, "_compile_wrapper", None)
        if wrapper is None or not wrapper.compile_fallback_active:
            return False
        wrapper.fallback_to_eager(exc)
        return True

    def _wrap_model(self, model: nn.Module) -> nn.Module:
        model = model.to(self.device)
        if self.channels_last:
            try:
                model = model.to(memory_format=torch.channels_last)
            except Exception as exc:  # pragma: no cover
                self.logger.warning(f"channels_last 转换失败，已忽略：{exc}")
        self._compile_wrapper = None
        if self.compile:
            try:
                compiled = torch.compile(model)
            except Exception as exc:
                self.logger.warning(f"torch.compile 不可用，已降级为普通模型：{exc}")
            else:
                if compiled is None:
                    self.logger.warning("torch.compile 返回 None，已降级为普通模型")
                elif compiled is not model:
                    # BUG-035：保留原始 eager 模型引用，包一层「编译失败自动回退 eager」
                    # 的安全外壳；回退不重建模型/优化器/DDP 包装，参数引用与状态不变。
                    wrapper = _CompiledFallbackModule(model, compiled, self.logger)
                    self._compile_wrapper = wrapper
                    model = wrapper
        if self.is_distributed:
            ddp_kwargs: Dict[str, Any] = {
                "find_unused_parameters": self.find_unused_parameters,
            }
            # device_ids/output_device 只对 CUDA 有意义；CPU gloo 下传 None
            # （传 [self.device.index] 会变成 [None] 并直接报错）。
            if self.device.type == "cuda":
                ddp_kwargs["device_ids"] = [self.device.index]
                ddp_kwargs["output_device"] = self.device.index
            model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
        return model

    # ------------------------------------------------------------------
    # 训练主流程
    # ------------------------------------------------------------------
    def fit(self, model: nn.Module) -> Dict[str, Any]:
        """训练主循环：多 epoch 训练 + 验证 + 回调 + history 导出。"""
        extension_descriptor = getattr(self.task, "extension_descriptor", None)
        if extension_descriptor is not None and self.is_distributed:
            raise ExtensionError(
                f"扩展任务 {extension_descriptor.name!r} 不支持 DDP 组合（S1-T 只承诺单设备）",
                hint="以单设备运行扩展任务；不要依赖通用 DDP 静默回退普通采样。",
            )
        if self.seed is not None:
            set_seed(self.seed + self.rank)
        # 把搬运策略下发给 Task（Task 负责把 batch 搬到设备）
        self.task.non_blocking = self.non_blocking

        # P2-3：训练开始前完成任务 / 模型 / 数据契约校验。必须在 _wrap_model 之前，
        # 这样拿到的是用户传入的真实模型（而不是 DDP / compile 包装后的对象），
        # 校验失败时不会留下已构造的优化器与 DDP 包装。
        dataset = getattr(self.train_loader, "dataset", None)
        check_task_model(self.task, model, dataset)
        check_task_data(self.task, dataset)
        self._batch_fields_checked = False

        self.model = self._wrap_model(model)

        # DDP 数据加载器（DistributedSampler）。放在调度器构建之前：one_cycle 等按
        # optimizer step 调度的总步数由 len(train_loader) 推导，必须拿到每 rank 的实际
        # 批数（`BUG-035`）；val 空检查也提前到消耗优化器/调度器之前。
        self.train_loader = self._make_distributed_loader(self.train_loader, shuffle=True)
        if self.val_loader is not None:
            self.val_loader = self._make_distributed_loader(self.val_loader, shuffle=False)
            if self.is_distributed and len(self.val_loader) == 0:
                raise RuntimeError(
                    "DDP 下验证集在每个 rank 上的批数为 0：DistributedSampler + drop_last=True "
                    "要求 len(val_dataset) >= world_size * batch_size。"
                    "此时验证循环一次都不会执行，val_loss 不存在、best.pt 永不产出、"
                    "所有指标恒为 0（且不会报错）。请增大验证集、减小 batch_size，"
                    "或降低 world_size。"
                )

        # 配置优化器和学习率调度器；调度器上下文（epochs / steps_per_epoch）交给任务，
        # 供 one_cycle 推导 total_steps（`BUG-035`）。
        self.scheduler_monitor = None
        self.task.scheduler_context = self._scheduler_context()
        opt_config = self.task.configure_optimizers(self.model)
        if isinstance(opt_config, dict):
            self.optimizer = opt_config["optimizer"]
            self.scheduler = opt_config.get("lr_scheduler")
            self.scheduler_monitor = opt_config.get("monitor")
        elif isinstance(opt_config, tuple) and len(opt_config) == 2:
            self.optimizer, self.scheduler = opt_config
        else:
            self.optimizer = opt_config
            self.scheduler = None

        # 自动 resume（在优化器/调度器就绪后再加载状态）
        if self.resume_from is not None:
            self.load_checkpoint(self.resume_from, self.model)

        self.callbacks.on_train_begin(self)
        self.logger.info(f"Start training for {self.max_epochs} epochs")
        self.logger.info(f"Train batches: {len(self.train_loader)}")
        if self.val_loader is not None:
            self.logger.info(f"Val batches: {len(self.val_loader)}")

        for epoch in range(self.current_epoch, self.max_epochs):
            if self.stop_training:
                break
            self.current_epoch = epoch
            # 新 epoch 开始先作废旧快照：只有本 epoch 末重新采集后的快照才可用于保存
            # checkpoint（BUG-033，避免把上一个 epoch 末的 RNG 当成当前状态写入）。
            self._per_rank_rng_snapshot = None
            self._set_sampler_epoch(epoch)
            self._prepare_dataloader_for_epoch(epoch)

            self.callbacks.on_epoch_begin(self, epoch)
            train_logs = self._run_epoch("train")

            val_logs: Dict[str, float] = {}
            if self.val_loader is not None:
                val_logs = self._run_epoch("val")

            epoch_logs = _flatten_metric_values(
                {
                    **{f"train_{k}": v for k, v in train_logs.items()},
                    **{f"val_{k}": v for k, v in val_logs.items()},
                }
            )

            # 任务级 epoch 指标（accuracy / f1 / mAP ...）已在 _evaluate 内由
            # `on_validation_epoch_end()` 计算并 reset，并以 val_ 前缀并入 val_logs。
            # 这里**不能**再调用一次：它在已重置的累加器上会算出全 0
            # 并覆盖上面的正确值（v1.0.0 的 history.csv 里那列裸 accuracy 正是这么来的）。

            # 学习率调度：按 optimizer step 调度的（one_cycle）已在 _run_epoch 的每个
            # 优化步后由 rank0 step + 广播；这里只处理 epoch 级调度器：DDP 下只允许
            # rank0 step，再把 LR（以及可序列化的 scheduler 状态）广播给其它 rank。
            # scheduler 若带 monitor（如 ReduceLROnPlateau），其输入依赖验证指标，而
            # 任务级指标只在 rank0 上完整；各 rank 独立 step 会让 LR / 优化器状态静默
            # 分叉（`DR-TRAIN-13`，`BUG-003`）。
            if self.scheduler is not None and not is_step_level_scheduler(self.scheduler):
                if self._is_rank0():
                    if self.scheduler_monitor is not None:
                        metric = epoch_logs.get(self.scheduler_monitor)
                        if metric is None:
                            # DR-TRAIN-03：monitor 键缺失不得静默；明确告警并说明本 epoch
                            # 不 step（`BUG-035`）。
                            available = sorted(k for k in epoch_logs if k.startswith("val_"))
                            self.logger.warning(
                                f"调度器 monitor={self.scheduler_monitor!r} 不在本 epoch 的"
                                f"日志键中，本 epoch 跳过 scheduler.step()（DR-TRAIN-03）；"
                                f"可用 val_* 键: {available}。请检查 "
                                "training.scheduler.monitor 是否与任务产出的指标名一致"
                                "（如 val_loss / val_accuracy）。"
                            )
                        else:
                            self.scheduler.step(metric)
                    else:
                        self.scheduler.step()
                if self.is_distributed:
                    self._broadcast_scheduler_state()

            self.history.append(epoch_logs)
            self._history_epochs.append(epoch)
            # TensorBoard / JSONL：v1.0.0 建了 tb 目录却从不写入标量，
            # epoch 指标只落在 history.csv 里（ADR-0009）。
            # console 摘要已在 _run_epoch 里打印，这里不再重复。
            # 仅 rank0 落盘：其它 rank 的 val_* 恒为 0（只有 rank0 更新任务指标），
            # 多进程同时写同一份 JSONL/TensorBoard 既会交错也会写出全 0 的假指标。
            if self._is_rank0():
                self.logger.log_metrics(self.current_epoch, "epoch", epoch_logs, console=False)
            # BUG-033：在 on_epoch_end 回调（ModelCheckpoint 等）保存 checkpoint 之前，
            # 由所有 rank 共同采集各自 RNG 状态，使 checkpoint 能按 rank 独立持久化。
            self._sync_per_rank_rng_snapshot()
            self.callbacks.on_epoch_end(self, epoch, epoch_logs)
            # 早停等回调只在 rank0 决策（rank≠0 的指标是 0，会得出不同结论），
            # 这里把结论同步给所有 rank，避免先停的 rank 退出循环、其余 rank
            # 继续进入下一轮 DDP 集合通信而**永久 hang**。
            self._broadcast_stop_training()

        self.callbacks.on_train_end(self)
        self._write_history_csv()
        self._write_best_metrics_csv()
        self.logger.info("Training finished!")
        if self._is_rank0():
            self.logger.log_event(
                "train_end", epochs=self.current_epoch, global_step=self.global_step
            )

        return {
            "current_epoch": self.current_epoch,
            "global_step": self.global_step,
            "history": self.history,
        }

    # ------------------------------------------------------------------
    # 单 epoch
    # ------------------------------------------------------------------
    def _optimizer_step(self) -> None:
        if self.gradient_clip_value is not None:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_value_(self.model.parameters(), self.gradient_clip_value)
        elif self.gradient_clip_val is not None:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad()

    def _batch_size(self, batch: Any) -> int:
        """Batch sample/unit count: extension BatchPolicy, else legacy image inference."""
        policy = getattr(self.task, "batch_policy", None)
        if policy is not None:
            counter = getattr(policy, "sample_count", None)
            if callable(counter):
                return int(counter(batch))
            return int(policy.count(batch))
        return _infer_batch_size(batch)

    def _run_epoch(self, mode: str) -> Dict[str, float]:
        if mode != "train":
            # 验证一律走 _evaluate —— 与独立 validate() 同一实现
            if self.val_loader is None:
                raise ValueError("No validation loader provided")
            return self._evaluate(self.val_loader)

        self.model.train()
        loader = self.train_loader

        metric_sums: Dict[str, float] = {}
        metric_counts: Dict[str, int] = {}
        if self.optimizer is not None:
            self.optimizer.zero_grad()

        total_batches = len(loader)
        self.optimizer_stepped = False
        # 当前梯度累积窗口内是否已有成功 backward 的梯度：决定 compile 失败时能否
        # zero_grad 后安全重试（窗口已含前序 micro-batch 梯度时不能丢弃）。
        window_has_grads = False
        for batch_idx, batch in enumerate(loader):
            if not self._batch_fields_checked:
                # P2-3：首个训练 batch 校验一次必需字段，确保数据管线的
                # data_type / transforms / collate 与任务一致；失败发生在
                # 第一次前向与反向之前。
                check_batch_fields(self.task, batch)
                self._batch_fields_checked = True
            # BUG-034：本 batch 是否真正执行 optimizer.step()（梯度累积窗口内为 False）。
            # 每个 batch 先复位，窗口末实际 step 后再置 True；on_batch_end 的回调
            # （EMA 等按优化步更新的逻辑）据此判断是否更新。
            self.optimizer_stepped = False
            self.callbacks.on_batch_begin(self, batch_idx, mode, batch)

            step_result = self._run_training_micro_batch(
                batch, batch_idx, total_batches, window_has_grads
            )
            window_has_grads = True
            if (batch_idx + 1) % self.accumulate_grad_batches == 0 or (
                batch_idx + 1
            ) == total_batches:
                self._optimizer_step()
                self.global_step += 1
                self.optimizer_stepped = True
                window_has_grads = False
                # BUG-035：按 optimizer step 调度的 scheduler（one_cycle）在每个优化步
                # 后 step；DDP 下仍由 rank0 step 后广播 LR/状态（DR-TRAIN-13 / BUG-003）。
                if self.scheduler is not None and is_step_level_scheduler(self.scheduler):
                    if self._is_rank0():
                        self.scheduler.step()
                    if self.is_distributed:
                        self._broadcast_scheduler_state()

            step_logs = self._accumulate_step_logs(
                step_result, self._batch_size(batch), metric_sums, metric_counts
            )
            self.callbacks.on_batch_end(self, batch_idx, step_logs, mode, batch)

        return {k: metric_sums[k] / metric_counts[k] for k in metric_sums}

    def _forward_backward(
        self, batch: Dict[str, Any], batch_idx: int, total_batches: int
    ) -> Dict[str, Any]:
        """单个训练 micro-batch 的前向 + 损失 + 反向（含梯度累积分母与 AMP 缩放）。"""
        with torch.autocast(device_type=self.device.type, enabled=bool(self.scaler)):
            step_result = self.task.training_step(self.model, batch, self.device)
        loss = step_result["loss"] / self._accumulation_divisor(batch_idx, total_batches)
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        loss.backward()
        return step_result

    def _run_training_micro_batch(
        self,
        batch: Dict[str, Any],
        batch_idx: int,
        total_batches: int,
        window_has_grads: bool,
    ) -> Dict[str, Any]:
        """执行一个训练 micro-batch；compile 执行期失败时安全回退 eager 并重试（`BUG-035`）。

        - **前向阶段**的 compile 失败由 ``_CompiledFallbackModule.forward`` 原地捕获并
          用 eager 重试（不重建模型/优化器/DDP 包装），不会到达这里；
        - **反向/其它阶段**的失败在这里处理：仅当当前梯度累积窗口**尚无已累积梯度**
          （``window_has_grads=False``，即窗口第一个 micro-batch）且非 DDP 时，才能
          zero_grad 后重试——否则会丢掉窗口内前几个 micro-batch 的梯度，或让 DDP
          reducer 在未完成的 backward 之后进入不确定状态。无法安全重试时切回 eager 并
          抛带 hint 的 ``RuntimeError``；
        - 未启用 compile / 已回退 / 非 compile 相关错误：原样抛出。
        """
        try:
            return self._forward_backward(batch, batch_idx, total_batches)
        except Exception as exc:
            if not self._compile_fallback_active():
                raise
            if window_has_grads or self.is_distributed:
                self._fallback_compile_to_eager(exc)
                where = "梯度累积窗口中途" if window_has_grads else "DDP 包装下（backward 阶段）"
                raise RuntimeError(
                    f"torch.compile 在{where}执行失败：{type(exc).__name__}: {exc}。"
                    "此时无法安全 zero_grad 后重试（会丢失已累积梯度或破坏 DDP reducer "
                    "状态）；已切换为 eager 模式，但本次训练需中止。"
                    "请关闭 training.compile，或使用 accumulate_grad_batches=1 后从最近 "
                    "checkpoint 重新开始。"
                ) from exc
            # 非 DDP 且窗口尚无已累积梯度：回退 eager、清掉失败尝试可能留下的部分梯度后重试
            self._fallback_compile_to_eager(exc)
            self.model.train()
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            try:
                return self._forward_backward(batch, batch_idx, total_batches)
            except Exception as retry_exc:
                raise RuntimeError(
                    "训练首步执行失败：torch.compile 路径报错"
                    f"（{type(exc).__name__}: {exc}），回退 eager 重试仍失败"
                    f"（{type(retry_exc).__name__}: {retry_exc}）。"
                    "已自动关闭 compile；请检查模型/数据/任务实现，"
                    "或关闭 training.compile 后重试。"
                ) from retry_exc

    def _accumulation_divisor(self, batch_idx: int, total_batches: int) -> int:
        """当前 micro-batch 所在累积窗口的**实际长度**，作为梯度累积分母。

        v1.0.0 一律除以 ``accumulate_grad_batches``，于是末尾不足一个完整窗口时
        梯度被系统性低估：例如 5 个 batch + accum=2 的窗口是 2/2/1，
        尾窗只有 1 个 batch 却仍除以 2（ADR-0009）。

        分母必须是**所在窗口**的长度而不是「从当前位置到末尾的剩余数」——
        否则 4 batch + accum=2 时最后一个 batch 会被误算成 /1。
        """
        accum = self.accumulate_grad_batches
        if accum <= 1:
            return 1
        window_start = (batch_idx // accum) * accum
        return max(1, min(accum, total_batches - window_start))

    def _evaluate(self, loader: DataLoader, protocol: Any = None) -> Dict[str, float]:
        """在给定 loader 上评估，返回按样本数加权的指标与 epoch 级指标。

        训练中验证与独立 ``validate()`` / ``evaluate()`` 共用本实现。扩展任务
        若声明 ``make_evaluator``，则共同走 ``reset(protocol) -> update(records) ->
        finalize()`` 全量生命周期；内置任务继续走原指标集合路径。
        """
        self.model.eval()
        self.task.reset_metrics()
        self.optimizer_stepped = False
        metric_sums: Dict[str, float] = {}
        metric_counts: Dict[str, int] = {}
        descriptor = getattr(self.task, "extension_descriptor", None)
        proto = protocol
        if proto is None:
            proto = getattr(self.task, "evaluation_protocol", None)
        evaluator = None
        if descriptor is not None and hasattr(self.task, "make_evaluator"):
            from ..extensions import ExtensionError

            if proto is None:
                raise ExtensionError(
                    f"扩展任务 {descriptor.name!r} 的评估器需要 EvaluationProtocol",
                    hint="通过 evaluate_from_config 或 Trainer.evaluate(protocol=...) 提供协议标识",
                )
            evaluator = self.task.make_evaluator(proto)
        if evaluator is not None:
            from ..extensions import ExtensionError

            for attr in ("reset", "update", "finalize"):
                if not callable(getattr(evaluator, attr, None)):
                    raise ExtensionError(
                        f"扩展任务 {descriptor.name!r} 的 Evaluator 缺少 {attr} 方法",
                        hint="Evaluator 必须实现 reset(protocol)/update(records)/finalize()",
                    )
            evaluator.reset(proto)
        total_samples = 0
        self._last_eval_protocol = proto
        self._last_evaluation_report = None

        self.callbacks.on_validation_begin(self)
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                self.callbacks.on_batch_begin(self, batch_idx, "val", batch)
                step_result = self.task.validation_step(self.model, batch, self.device)
                batch_size = self._batch_size(batch)
                total_samples += batch_size
                if evaluator is not None:
                    if "records" not in step_result:
                        raise ExtensionError(
                            f"扩展任务 {descriptor.name!r} 的 validation_step 未返回 records，"
                            "无法更新共享 Evaluator",
                            hint="validation_step 返回 {'records': [...]}；"
                            "Evaluator.update(records) 消费每批记录",
                        )
                    evaluator.update(step_result["records"])
                self._update_metrics_for_step(step_result)
                step_logs = self._accumulate_step_logs(
                    step_result, batch_size, metric_sums, metric_counts
                )
                self.callbacks.on_batch_end(self, batch_idx, step_logs, "val", batch)
        self.callbacks.on_validation_end(self)

        if self.is_distributed:
            metric_sums, metric_counts = _gather_scalar_stats(
                metric_sums, metric_counts, self.world_size
            )
        avg = {k: metric_sums[k] / metric_counts[k] for k in metric_sums if metric_counts.get(k)}
        avg.update(self.task.on_validation_epoch_end())
        self._last_eval_sample_count = int(total_samples)
        if evaluator is not None:
            from ..extensions import EvaluationReport

            report = evaluator.finalize()
            if not isinstance(report, EvaluationReport):
                raise ExtensionError(
                    f"扩展任务 {descriptor.name!r} 的 Evaluator.finalize() 必须返回 EvaluationReport",
                    hint="使用 dvisionix.extensions.EvaluationReport",
                )
            if report.sample_count != total_samples:
                raise ExtensionError(
                    f"扩展评估报告分母不一致：报告 {report.sample_count}，实际遍历 {total_samples}",
                    hint="必须覆盖全部样本（含末批）；不得用批均值或漏掉尾批",
                )
            if report.sample_ids:
                if len(set(report.sample_ids)) != len(report.sample_ids):
                    raise ExtensionError(
                        "扩展评估报告 sample_ids 含重复项",
                        hint="全量评价的样本 ID 必须唯一",
                    )
                if len(report.sample_ids) != report.sample_count:
                    raise ExtensionError(
                        f"扩展评估报告 sample_ids 数量 {len(report.sample_ids)} 与 "
                        f"sample_count {report.sample_count} 不一致",
                        hint="报告的样本覆盖必须与分母一致",
                    )
            if report.protocol is None:
                report = dataclasses.replace(report, protocol=proto)
            self._last_evaluation_report = report
            avg.update({key: float(value) for key, value in report.metrics.items()})
        if self.is_distributed:
            self.logger.info(f"分布式验证通信统计: {self.gather_report()}")
        return avg

    def _gather_and_update_metrics(self, step_result: Dict[str, Any]) -> None:
        """分布式：all_gather 各 rank 结果，仅 rank0 用全局结果更新指标。

        同时记录通信耗时与样本数（``self.gather_stats``）：评估通信是分布式训练里
        最容易被忽视的开销，没有度量就无法判断是否需要优化（ADR-0009）。
        """
        start = time.perf_counter()
        merged = _gather_preds_targets(step_result, self.world_size, self.rank, device=self.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        preds = step_result.get("preds")
        local_samples = self._count_samples(preds)
        self.gather_stats["calls"] += 1
        self.gather_stats["ms_total"] += elapsed_ms
        self.gather_stats["local_samples"] += local_samples
        if merged is not None:
            self.task.update_metrics(*merged)

    @staticmethod
    def _count_samples(preds: Any) -> int:
        """估计本次通信携带的样本数（用于统计通信吞吐）。"""
        if isinstance(preds, torch.Tensor):
            return int(preds.shape[0]) if preds.dim() > 0 else 1
        if isinstance(preds, (list, tuple)):
            first = preds[0] if len(preds) else None
            if isinstance(first, (list, tuple)):
                return len(first)
            if isinstance(first, torch.Tensor) and first.dim() > 0:
                return int(first.shape[0])
        return 0

    def gather_report(self) -> Dict[str, Any]:
        """返回评估通信统计（耗时 / 次数 / 样本数 / 平均每样本耗时）。"""
        calls = max(1, int(self.gather_stats["calls"]))
        samples = int(self.gather_stats["local_samples"])
        total = float(self.gather_stats["ms_total"])
        return {
            "calls": int(self.gather_stats["calls"]),
            "ms_total": round(total, 3),
            "ms_per_call": round(total / calls, 3),
            "local_samples": samples,
            "ms_per_sample": round(total / samples, 4) if samples else None,
        }

    def _update_metrics_for_step(self, step_result: Dict[str, Any]) -> None:
        """验证步的指标更新入口 —— 训练中验证与 ``validate()`` 共用同一实现。

        单进程直接更新；分布式下走 ``_gather_and_update_metrics``（全局指标，
        而非只统计 rank0 分片）。
        """
        if self.is_distributed:
            self._gather_and_update_metrics(step_result)
            return
        preds = step_result.get("preds")
        targets = step_result.get("targets")
        if preds is not None and targets is not None:
            self.task.update_metrics(preds, targets)

    @staticmethod
    def _accumulate_step_logs(
        step_result: Dict[str, Any],
        batch_size: int,
        metric_sums: Dict[str, float],
        metric_counts: Dict[str, int],
    ) -> Dict[str, float]:
        """把 step_result 的标量日志按 batch size 加权累加，返回本步日志。

        加权是必要的：最后一个 batch 常常更小，等权平均会让它被过度放大。
        训练中验证与 ``validate()`` 共用本函数，避免两条路径给出不同的 val_loss
        （ADR-0009 的 D8）。
        """
        step_logs: Dict[str, float] = {}
        for key, value in step_result.items():
            if key in ("preds", "targets", "records"):
                continue
            step_logs[key] = (
                value.detach().cpu().item() if isinstance(value, torch.Tensor) else float(value)
            )
        for key, value in step_logs.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + value * batch_size
            metric_counts[key] = metric_counts.get(key, 0) + batch_size
        return step_logs

    # ------------------------------------------------------------------
    # 独立验证
    # ------------------------------------------------------------------
    def validate(
        self, model: nn.Module, val_loader: Optional[DataLoader] = None
    ) -> Dict[str, float]:
        """独立验证：对给定模型与验证集计算指标并返回。

        走与训练中验证完全相同的 ``_evaluate`` 实现：
        分布式下给出**全局指标**（不再只统计 rank0 分片），
        并正常触发 ``on_validation_begin/end``（EMA 权重交换依赖它们）。
        """
        self.model = model.to(self.device)
        loader = val_loader or self.val_loader
        if loader is None:
            raise ValueError("No validation loader provided")
        return self._evaluate(loader)

    def evaluate(
        self,
        model: nn.Module,
        val_loader: Optional[DataLoader] = None,
        *,
        protocol: Any = None,
    ) -> Any:
        """独立全量复评：与 ``validate`` 共用 ``_evaluate``，返回 EvaluationReport。

        ``validate`` 的签名与字典返回保持原样；本方法对扩展任务返回 Evaluator
        的完整报告（分母、覆盖与协议），内置任务返回由同一评价路径构造的报告。
        """
        from ..extensions import EvaluationProtocol, EvaluationReport

        self.model = model.to(self.device)
        loader = val_loader or self.val_loader
        if loader is None:
            raise ValueError("No validation loader provided")
        dataset = getattr(loader, "dataset", None)
        proto = protocol or getattr(self.task, "evaluation_protocol", None)
        if proto is None:
            proto = EvaluationProtocol(split=str(getattr(dataset, "split", "val")))
        metrics = self._evaluate(loader, protocol=proto)
        report = self._last_evaluation_report
        if report is not None:
            return report
        sample_ids: tuple[str, ...] = ()
        ids = getattr(dataset, "sample_ids", None)
        if ids is not None:
            try:
                candidate = tuple(str(item) for item in ids)
                if len(candidate) == len(dataset):
                    sample_ids = candidate
            except Exception:  # pragma: no cover - defensive
                sample_ids = ()
        return EvaluationReport(
            metrics={str(k): float(v) for k, v in metrics.items()},
            sample_count=int(self._last_eval_sample_count),
            sample_ids=sample_ids,
            coverage={"sample_count_source": "trainer_batch_policy_or_image"},
            protocol=proto,
            metadata={"task_type": type(self.task).__name__, "evaluator": "builtin"},
        )

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def predict(self, model: nn.Module, batch: Dict[str, Any]) -> Any:
        """推理：对单个 batch 做模型前向。"""
        model = model.to(self.device)
        model.eval()
        images = batch["image"].to(self.device)
        with torch.no_grad():
            return model(images)

    # ------------------------------------------------------------------
    # 检查点
    # ------------------------------------------------------------------
    def _collect_rng_state(self) -> Dict[str, Any]:
        """采集**当前 rank 进程**的 RNG 状态（Python / NumPy / Torch CPU / CUDA）。"""
        cuda_state = None
        if torch.cuda.is_available():
            cuda_state = torch.cuda.get_rng_state_all()
        return {
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": cuda_state,
        }

    def _apply_rng_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        random.setstate(state.get("random", random.getstate()))
        np.random.set_state(state.get("numpy", np.random.get_state()))
        # torch.set_rng_state 只接受 **CPU** 的 ByteTensor；这里再兜一次底，
        # 以免任何来源的 RNG 张量被搬到 GPU 后直接抛错。
        torch_state = state.get("torch", torch.get_rng_state())
        if torch_state.device.type != "cpu":
            torch_state = torch_state.cpu()
        torch.set_rng_state(torch_state)
        cuda_state = state.get("cuda")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [s.cpu() if s.device.type != "cpu" else s for s in cuda_state]
            )

    def _sync_per_rank_rng_snapshot(self) -> None:
        """在 epoch 末采集**所有 rank 各自**的 RNG 状态（`BUG-033`）。

        修复前 ``save_checkpoint`` 只保存 rank0 的 RNG，且 ``load_checkpoint`` 把这份
        rank0 状态应用到所有 rank —— DDP 下 rank≠0 的随机流在续训后变成 rank0 的流，
        与其连续训练轨迹不一致。

        本方法必须在所有 rank 都执行的同步点调用（``fit`` 的 epoch 末、
        ``on_epoch_end`` 回调之前）：DDP 下用 ``all_gather_object`` 收集
        ``{rank: state}``，单进程只存 rank0。快照在下一个 epoch 开始时作废，避免
        epoch 中途保存时误用过期状态。
        """
        local = self._collect_rng_state()
        if not self.is_distributed:
            self._per_rank_rng_snapshot = {0: local}
            return
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            self._per_rank_rng_snapshot = {0: local}
            return
        gathered: List[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, local)
        self._per_rank_rng_snapshot = {int(rank): state for rank, state in enumerate(gathered)}

    def _build_checkpoint_rng_state(self) -> Dict[str, Any]:
        """构造写入 checkpoint 的 ``rng_state``（按 rank 存储 + rank0 扁平兼容字段）。

        结构::

            {
              "format": "per_rank",
              "world_size": N,
              "rank": 0,                  # 顶层扁平字段对应的 rank
              "per_rank": {0: state0, 1: state1, ...},
              "random": ..., "numpy": ..., "torch": ..., "cuda": ...   # rank0 的旧格式回退
            }

        顶层扁平字段保留 rank0 状态，使只认识旧格式（单份 ``random/numpy/torch/cuda``）
        的读取器仍能恢复 rank0；新读取器优先按 ``per_rank[rank]`` 恢复本 rank（见
        :meth:`_select_rng_state`）。完整 rank 快照仅在 epoch 末（``on_epoch_end`` 之前）
        存在；若在其它时机直接 ``save_checkpoint``，退回 rank0 当前状态并告警。
        """
        snapshot = self._per_rank_rng_snapshot
        if not snapshot:
            snapshot = {0: self._collect_rng_state()}
            if self.is_distributed:
                self.logger.warning(
                    "save_checkpoint 在 epoch 末的 RNG 快照之外被调用：只保存了 rank0 的 "
                    "RNG 状态；DDP 下其余 rank 续训时会回退复用 rank0 状态。"
                    "请在 epoch 末通过 ModelCheckpoint 等回调保存以获得逐 rank RNG。"
                )
        per_rank = {int(rank): state for rank, state in snapshot.items() if state}
        if 0 not in per_rank:
            per_rank[0] = self._collect_rng_state()
        if self.is_distributed and len(per_rank) < self.world_size:
            missing = [r for r in range(self.world_size) if r not in per_rank]
            self.logger.warning(
                f"save_checkpoint 的 RNG 快照缺少 rank {missing} 的状态："
                "这些 rank 续训时将回退复用 rank0 的 RNG 状态。"
            )
        rank0_state = per_rank[0]
        payload: Dict[str, Any] = {
            "format": "per_rank",
            "world_size": len(per_rank),
            "rank": 0,
            "per_rank": per_rank,
        }
        # 旧读取器兼容：顶层保留 rank0 的扁平字段（random/numpy/torch/cuda）。
        for key in ("random", "numpy", "torch", "cuda"):
            if key in rank0_state:
                payload[key] = rank0_state[key]
        return payload

    def _select_rng_state(self, rng_state: Any, path: str = "") -> Optional[Dict[str, Any]]:
        """从 checkpoint 的 ``rng_state`` 中选出**当前 rank**应恢复的状态。

        - 新格式（含 ``per_rank``）：取 ``per_rank[self.rank]``；缺本 rank（world_size
          变化）时回退 rank0 并告警；
        - 旧格式（单份扁平 ``random/numpy/torch/cuda``）：作为 rank0/默认回退，所有
          rank 复用该状态（保持旧 checkpoint 可加载，DDP 下告警说明无法逐 rank 恢复）；
        - 结构非法/为空：返回 None（不恢复 RNG，不报错）。
        """
        if not isinstance(rng_state, dict) or not rng_state:
            return None
        per_rank = rng_state.get("per_rank")
        if isinstance(per_rank, dict) and per_rank:
            entry = per_rank.get(self.rank)
            if entry is None:
                entry = per_rank.get(str(self.rank))
            if isinstance(entry, dict) and entry:
                return entry
            fallback = per_rank.get(0, per_rank.get("0"))
            if isinstance(fallback, dict) and fallback:
                if self.rank != 0:
                    self.logger.warning(
                        f"checkpoint {path} 的 rng_state.per_rank 不含 rank {self.rank}"
                        f"（可能 world_size 变化）；回退复用 rank 0 的 RNG 状态。"
                    )
                return fallback
        flat = {
            key: rng_state[key] for key in ("random", "numpy", "torch", "cuda") if key in rng_state
        }
        if flat:
            if self.rank != 0:
                self.logger.warning(
                    f"checkpoint {path} 的 rng_state 为旧格式（仅单份 rank0 状态）；"
                    f"rank {self.rank} 将回退复用该状态（无法逐 rank 独立恢复）。"
                )
            return flat
        return None

    def _resolved_history_epochs(self) -> List[int]:
        """返回与 ``self.history`` 对齐的绝对 epoch 列表（保存 checkpoint 用）。

        正常训练路径下 ``_history_epochs`` 与 ``history`` 同步 append；只有外部代码
        直接改写 ``history`` 时才会失配 —— 此时按「history 最后一行是当前 epoch、
        行序连续」的不变量补全，避免写出长度不一致的 checkpoint 结构。
        """
        if len(self._history_epochs) == len(self.history):
            return [int(epoch) for epoch in self._history_epochs]
        start = int(self.current_epoch) + 1 - len(self.history)
        return list(range(start, start + len(self.history)))

    def _history_epoch(self, index: int) -> int:
        """history 行下标 → 绝对 epoch；缺失映射时退回行号（旧/手工构造数据）。"""
        epochs = self._resolved_history_epochs()
        if 0 <= index < len(epochs):
            return int(epochs[index])
        return int(index)

    def _restore_history(self, checkpoint: Dict[str, Any], path: str) -> None:
        """从 checkpoint 恢复训练历史与各行的绝对 epoch（BUG-028）。

        缺少 ``history`` 字段（v1 / v2.0.2 之前）→ 置空历史，行为向后兼容：
        续训只写出本次 session 的行，不报错、不凭空造历史。
        """
        history = checkpoint.get("history")
        epochs = checkpoint.get("history_epochs")
        if history is None:
            history = []
        if not isinstance(history, list) or any(not isinstance(row, dict) for row in history):
            raise ValueError(
                f"checkpoint {path} 的 history 字段结构损坏：必须为 list[dict]"
                f"（实际类型 {type(history).__name__}）。"
            )
        self.history = [dict(row) for row in history]
        if not self.history:
            self._history_epochs = []
            return

        valid_epochs = (
            isinstance(epochs, list)
            and len(epochs) == len(self.history)
            and all(isinstance(e, int) and not isinstance(e, bool) for e in epochs)
        )
        if valid_epochs:
            self._history_epochs = [int(e) for e in epochs]
        else:
            # 旧格式没有 history_epochs：history 的最后一行对应 saved_epoch=current_epoch-1，
            # 行序连续 → 首行绝对 epoch = current_epoch - len(history)。
            start = int(self.current_epoch) - len(self.history)
            self._history_epochs = list(range(start, int(self.current_epoch)))
        self.logger.info(
            f"Restored {len(self.history)} history rows from checkpoint "
            f"(epochs {self._history_epochs[0]}..{self._history_epochs[-1]})"
        )

    def save_checkpoint(self, path: str) -> None:
        """保存完整检查点（model/optimizer/scheduler/scaler/rng/callbacks/task + 元信息）。

        除训练状态外还持久化 ``history`` / ``history_epochs``：resume 后
        ``history.csv`` 必须能写出「续训前 + 续训后」的全部行，``best_metrics.csv``
        的 ``best_epoch`` 必须是绝对 epoch 而非续训 session 的相对下标（BUG-028）。
        历史每 epoch 只有一行小 dict（纯 float/int），体积可忽略。
        """
        if not self._is_rank0():
            return
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            # 存**未包装**的键：DDP 的 "module." / torch.compile 的 "_orig_mod."
            # 会让跨模式续训、load_backbone 的前缀匹配与 EMA 的 key 过滤全部失配
            # （load_backbone 失配时还会静默一个权重都不加载）。
            "model_state_dict": (_unwrap_module(self.model).state_dict() if self.model else None),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            # BUG-033：逐 rank RNG（per_rank）持久化，顶层保留 rank0 扁平字段兼容旧读取器
            "rng_state": self._build_checkpoint_rng_state(),
            # 训练历史（纯数据）与各行的绝对 epoch；resume 时恢复到 Trainer（BUG-028）
            "history": [dict(row) for row in self.history],
            "history_epochs": self._resolved_history_epochs(),
            **self._checkpoint_meta(),
        }
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        if self.scheduler is not None and hasattr(self.scheduler, "state_dict"):
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        cb_state = self.callbacks.state_dict()
        if cb_state:
            checkpoint["callbacks_state_dict"] = cb_state
        task_state = getattr(self.task, "state_dict", None)
        if callable(task_state):
            ts = task_state()
            if ts:
                checkpoint["task_state_dict"] = ts

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved to: {path}")

    def _checkpoint_meta(self) -> Dict[str, Any]:
        """写成 checkpoint 的运行元信息，供 resume 时做兼容性校验。"""
        model = _unwrap_module(self.model)
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "task_type": type(self.task).__name__ if self.task is not None else None,
            "model_type": type(model).__name__ if model is not None else None,
            "config_hash": self.config_hash,
        }

    @staticmethod
    def _verify_checkpoint_meta(
        saved: Dict[str, Any],
        current: Dict[str, Any],
        path: str,
        allow_config_mismatch: bool,
    ) -> None:
        """校验 checkpoint 与当前运行是否兼容。

        v1.0.0 的 resume 完全不检查任何元信息：拿另一个任务的 checkpoint 续训同一个
        Trainer 会静默加载形状兼容但语义不同的权重，得到没有意义的结果
        （ADR-0009）。
        """
        schema = saved.get("schema_version")
        if schema is None:
            warnings.warn(
                f"checkpoint {path} 缺少 schema_version（v1.0.0 之前保存的旧格式），"
                f"已按当前结构加载；建议用当前版本重新保存。",
                DeprecationWarning,
                stacklevel=3,
            )
        elif int(schema) > CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"checkpoint {path} 的 schema_version={schema} 高于当前支持的 "
                f"{CHECKPOINT_SCHEMA_VERSION}；请升级代码后再加载。"
            )

        for key, label in (("task_type", "任务类型"), ("model_type", "模型类型")):
            saved_value, current_value = saved.get(key), current.get(key)
            if saved_value and current_value and saved_value != current_value:
                raise ValueError(
                    f"checkpoint {path} 的{label}为 {saved_value!r}，当前为 {current_value!r}；"
                    f"该 checkpoint 不属于当前任务，拒绝加载。"
                )

        saved_hash, current_hash = saved.get("config_hash"), current.get("config_hash")
        if saved_hash and current_hash and saved_hash != current_hash and not allow_config_mismatch:
            raise ValueError(
                f"checkpoint {path} 的配置哈希为 {saved_hash}，当前配置为 {current_hash}；"
                f"配置不一致的 resume 可能静默产生无意义的训练结果。"
                f"确认确实要续训请显式传 allow_config_mismatch=True。"
            )

    def load_checkpoint(
        self,
        path: str,
        model: nn.Module,
        strict: bool = True,
        allow_config_mismatch: bool = False,
        trusted: bool = True,
    ) -> None:
        """加载检查点并恢复训练状态（断点续训）。

        Args:
            path: checkpoint 路径。
            model: 目标模型（``self.model`` 为空时使用）。
            strict: 传给 ``load_state_dict`` 的 strict 开关。
            allow_config_mismatch: 显式允许配置哈希不一致的续训（默认拒绝）。
            trusted: **安全开关**。断点续训需要恢复优化器 / 回调 / RNG 等非张量状态，
                这些状态只能通过 pickle 反序列化，因此这里默认 ``True``
                —— 前提是该文件由本项目的 ``save_checkpoint`` 产出。
                **不要**对来源不明的文件使用默认值：反序列化 pickle 等于执行任意代码。
                若只需读取模型权重，请用 ``dvisionix.training.load_backbone``
                （默认安全模式），或显式传 ``trusted=False``
                （此时使用 ``weights_only=True``，携带非张量状态的完整 checkpoint 会加载失败）。

        Notes:
            加载前会校验 checkpoint 结构、schema 版本、任务/模型类型与配置哈希；
            ``model_state_dict`` 的值必须全部是张量。
        """
        try:
            # 一律先加载到 CPU：checkpoint 里除了模型权重还有 RNG 状态等**必须留在 CPU**
            # 的张量。若用 map_location=self.device，CUDA 训练下整份 checkpoint 会被搬到
            # GPU，随后 torch.set_rng_state(CPU ByteTensor) 抛
            # "RNG state must be a torch.ByteTensor"，即 GPU 上断点续训必然失败。
            # 模型/优化器状态由 load_state_dict 自行落到各自设备，不受影响。
            checkpoint = torch.load(path, map_location="cpu", weights_only=not trusted)
        except Exception as exc:
            if trusted:
                raise
            raise ValueError(
                f"以安全模式（weights_only=True）加载 {path} 失败：{type(exc).__name__}: {exc}\n"
                f"完整训练状态（优化器 / 回调 / RNG）无法在安全模式下反序列化。"
                f"如果确认文件由本项目产出且来源可信，请传 trusted=True。"
            ) from exc

        if not isinstance(checkpoint, dict) or not any(
            key in checkpoint
            for key in ("model_state_dict", "optimizer_state_dict", "epoch", "global_step")
        ):
            raise ValueError(
                f"{path} 不是完整 checkpoint（缺少 model_state_dict / epoch 等字段）。"
                f"纯 state_dict 请改用 dvisionix.training.load_backbone 加载骨干权重，"
                f"或显式包装为 {{'model_state_dict': state_dict}}。"
            )

        # 先挂上模型，_checkpoint_meta 才能取到真实的模型类名用于一致性校验
        if self.model is None:
            self.model = model.to(self.device)

        self._verify_checkpoint_meta(
            checkpoint, self._checkpoint_meta(), path, allow_config_mismatch
        )

        # 结构校验：model_state_dict 必须只含张量
        state = checkpoint.get("model_state_dict")
        if state:
            invalid = [k for k, v in state.items() if not isinstance(v, torch.Tensor)]
            if invalid:
                raise ValueError(
                    f"checkpoint {path} 的 model_state_dict 含非张量条目"
                    f"（示例：{invalid[:3]}，共 {len(invalid)} 个）；文件结构可能已损坏或被篡改。"
                )

        if checkpoint.get("model_state_dict"):
            # 兼容历史 checkpoint 里的 DDP / torch.compile 包装前缀
            aligned = _normalise_state_dict(checkpoint["model_state_dict"], self.model)
            if aligned is not checkpoint["model_state_dict"]:
                self.logger.info("checkpoint 的 model_state_dict 带包装前缀，已剥离后加载")
            checkpoint["model_state_dict"] = aligned
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        if checkpoint.get("optimizer_state_dict") and self.optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") and self.scheduler:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict") and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if checkpoint.get("callbacks_state_dict"):
            self.callbacks.load_state_dict(checkpoint["callbacks_state_dict"])
        if checkpoint.get("task_state_dict"):
            load_task = getattr(self.task, "load_state_dict", None)
            if callable(load_task):
                load_task(checkpoint["task_state_dict"])
        if checkpoint.get("rng_state"):
            # BUG-033：各 rank 只恢复自己的 RNG（旧格式/缺 rank 时回退 rank0 默认状态）
            selected_rng = self._select_rng_state(checkpoint["rng_state"], path)
            if selected_rng:
                self._apply_rng_state(selected_rng)

        self.current_epoch = checkpoint.get("epoch", 0) + 1
        self.global_step = checkpoint.get("global_step", 0)
        # BUG-028：恢复训练历史，续训结束时写出「前 + 后」全部行；best_epoch 用绝对 epoch
        self._restore_history(checkpoint, path)
        self.logger.info(f"Checkpoint loaded from: {path}")
        self.logger.info(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")

    def _best_metrics(self) -> Optional[Dict[str, Any]]:
        """从 history 中按 ModelCheckpoint 的 monitor/mode 选出最优 epoch。

        Returns:
            (epoch_index, epoch_logs, best_value) 或 None（无可用监控指标）。
        """
        monitor, mode = None, "min"
        for cb in getattr(self.callbacks, "callbacks", None) or []:
            if isinstance(cb, ModelCheckpoint):
                monitor, mode = cb.monitor, cb.mode
                break
        if not monitor or not self.history:
            return None
        best = None  # (index, logs, value)
        for idx, epoch in enumerate(self.history):
            if monitor not in epoch:
                continue
            try:
                val = float(epoch[monitor])
            except (TypeError, ValueError):
                continue
            if best is None or (val < best[2] if mode == "min" else val > best[2]):
                best = (idx, epoch, val)
        return best

    def _write_best_metrics_csv(self) -> None:
        """导出最优 epoch 指标到 work_dir/best_metrics.csv（配合 ModelCheckpoint 的监控指标）。"""
        if not self._is_rank0():
            # DDP 下所有 rank 都会走到这里，但 rank≠0 的 val_* 恒为 0
            # （只有 rank0 更新任务指标），并发写还会交错截断。
            return
        if not self.work_dir or not self.history:
            return
        best = self._best_metrics()
        if best is None:
            return
        idx, epoch_logs, _ = best
        try:
            import csv

            keys = ["best_epoch"] + sorted({k for epoch in self.history for k in epoch.keys()})
            path = os.path.join(self.work_dir, "best_metrics.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                row = {k: epoch_logs.get(k, "") for k in keys if k != "best_epoch"}
                # BUG-028：续训后 history 前缀来自 checkpoint，行号 ≠ 绝对 epoch；
                # 这里必须写绝对 epoch，否则 best_epoch 会退化成续训 session 的相对下标。
                row["best_epoch"] = self._history_epoch(idx)
                writer.writerow(row)
            self.logger.info(f"Best metrics exported to: {path}")
        except Exception as exc:  # pragma: no cover
            self.logger.warning(f"Failed to export best_metrics.csv: {exc}")

    def _write_history_csv(self) -> None:
        """将训练 history 导出到 work_dir/history.csv（可选，无 work_dir 时跳过）。"""
        if not self._is_rank0():
            # 同 _write_best_metrics_csv：仅 rank0 落盘，避免并发写与全 0 指标
            return
        if not self.work_dir or not self.history:
            return
        try:
            import csv

            keys = sorted({k for epoch in self.history for k in epoch.keys()})
            path = os.path.join(self.work_dir, "history.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for epoch in self.history:
                    writer.writerow({k: epoch.get(k, "") for k in keys})
            self.logger.info(f"History exported to: {path}")
        except Exception as exc:  # pragma: no cover
            self.logger.warning(f"Failed to export history.csv: {exc}")


__all__ = ["Trainer"]
