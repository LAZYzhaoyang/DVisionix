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

from ..utils import get_device, set_seed
from ..utils.logging import TrainingLogger
from .callbacks import Callback, CallbackList, ModelCheckpoint, ProgressBar
from .checkpoint import strip_wrapper_prefixes
from .contract import check_batch_fields, check_task_data, check_task_model
from .tasks import BaseTask

#: 完整 checkpoint 的结构版本。
#: 只要 checkpoint 的字段结构发生变化就必须递增，使旧文件被**明确拒绝**，
#: 而不是按错误的结构解出一份看似正常的训练状态（ADR-0009）。
#:
#: v2：新增 ``history`` / ``history_epochs``（训练历史与各行的绝对 epoch），
#: 让 resume 后能写回「前 + 后」的 history.csv 与绝对 ``best_epoch``（BUG-028）；
#: 旧 v1 文件缺少这些字段时按空历史加载，行为向后兼容。
CHECKPOINT_SCHEMA_VERSION = 2


def _unwrap_module(model: Any) -> Any:
    """剥掉 DDP / torch.compile 的包装，拿到真正的模型对象。

    ``save_checkpoint`` 时 ``self.model`` 可能已被 DDP 或 ``torch.compile`` 包装，
    直接取类名会得到 ``DistributedDataParallel`` / ``OptimizedModule``，
    让「模型类型一致性」校验在单卡/多卡之间误报。
    """
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        inner = getattr(model, "module", None) or getattr(model, "_orig_mod", None)
        if inner is None or inner is model:
            break
        model = inner
    return model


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


def _normalise_state_dict(state: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """让 checkpoint 里 ``model_state_dict`` 的键与 ``model`` 匹配。

    历史 checkpoint 存的是 ``self.model.state_dict()``，而 ``self.model`` 可能已被
    DDP（``module.``）或 ``torch.compile``（``_orig_mod.``）包装。跨模式续训
    （多卡产物→单卡、compile 产物→普通模型）时键对不上，``strict=True`` 会抛
    "Missing/Unexpected keys"，而元信息校验因为特意 unwrap 过反而是通过的，
    报错极具误导性。

    ``save_checkpoint`` 现在统一存**未包装**的键；这里兼容三种情况：
    键已匹配、需要剥前缀、需要补前缀。都不匹配时原样返回，交给
    ``load_state_dict`` 报出真实的缺失/多余键。
    """
    target_keys = set(model.state_dict().keys())
    if set(state.keys()) == target_keys:
        return state

    stripped = strip_wrapper_prefixes(state)
    if set(stripped.keys()) == target_keys:
        return stripped

    for prefix in ("module.", "_orig_mod.", "module._orig_mod."):
        if target_keys and all(k.startswith(prefix) for k in target_keys):
            candidate = {prefix + k: v for k, v in stripped.items()}
            if set(candidate.keys()) == target_keys:
                return candidate
    return state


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
        self.stop_training = False
        #: 首个训练 batch 的字段校验只做一次（整个 fit 一次），避免每步开销。
        self._batch_fields_checked = False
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

        sampler = DistributedSampler(
            loader.dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
        )
        # DDP 下要求各 rank 批数一致，drop_last=True 避免 all_gather 死锁。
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
        if not self.is_distributed:
            return
        for loader in (self.train_loader, self.val_loader):
            sampler = getattr(loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def _wrap_model(self, model: nn.Module) -> nn.Module:
        model = model.to(self.device)
        if self.channels_last:
            try:
                model = model.to(memory_format=torch.channels_last)
            except Exception as exc:  # pragma: no cover
                self.logger.warning(f"channels_last 转换失败，已忽略：{exc}")
        if self.compile:
            try:
                model = torch.compile(model)
            except Exception as exc:
                self.logger.warning(f"torch.compile 不可用，已降级为普通模型：{exc}")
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

        # 配置优化器和学习率调度器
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

        # DDP 数据加载器（DistributedSampler）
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

        self.callbacks.on_train_begin(self)
        self.logger.info(f"Start training for {self.max_epochs} epochs")
        self.logger.info(f"Train batches: {len(self.train_loader)}")
        if self.val_loader is not None:
            self.logger.info(f"Val batches: {len(self.val_loader)}")

        for epoch in range(self.current_epoch, self.max_epochs):
            if self.stop_training:
                break
            self.current_epoch = epoch
            self._set_sampler_epoch(epoch)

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

            # 学习率调度（epoch 级）：DDP 下只允许 rank0 step，再把 LR（以及可序列化
            # 的 scheduler 状态）广播给其它 rank。scheduler 若带 monitor（如
            # ReduceLROnPlateau），其输入依赖验证指标，而任务级指标只在 rank0 上完整；
            # 各 rank 独立 step 会让 LR / 优化器状态静默分叉（`DR-TRAIN-13`，`BUG-003`）。
            # 单进程路径与 monitor 语义（键缺失则不 step）保持不变。
            if self.scheduler is not None:
                if self._is_rank0():
                    if self.scheduler_monitor is not None:
                        metric = epoch_logs.get(self.scheduler_monitor)
                        if metric is not None:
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
        for batch_idx, batch in enumerate(loader):
            if not self._batch_fields_checked:
                # P2-3：首个训练 batch 校验一次必需字段，确保数据管线的
                # data_type / transforms / collate 与任务一致；失败发生在
                # 第一次前向与反向之前。
                check_batch_fields(self.task, batch)
                self._batch_fields_checked = True
            self.callbacks.on_batch_begin(self, batch_idx, mode, batch)

            with torch.autocast(device_type=self.device.type, enabled=bool(self.scaler)):
                step_result = self.task.training_step(self.model, batch, self.device)
            loss = step_result["loss"] / self._accumulation_divisor(batch_idx, total_batches)
            if self.scaler is not None:
                loss = self.scaler.scale(loss)
            loss.backward()
            if (batch_idx + 1) % self.accumulate_grad_batches == 0 or (
                batch_idx + 1
            ) == total_batches:
                self._optimizer_step()
                self.global_step += 1

            step_logs = self._accumulate_step_logs(
                step_result, _infer_batch_size(batch), metric_sums, metric_counts
            )
            self.callbacks.on_batch_end(self, batch_idx, step_logs, mode, batch)

        return {k: metric_sums[k] / metric_counts[k] for k in metric_sums}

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

    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """在给定 loader 上评估，返回按 batch size 加权的指标与 epoch 级指标。

        **训练中验证与独立 ``validate()`` 共用本实现**，因此两条路径口径完全一致，
        并且独立 ``validate()`` 也会触发 ``on_validation_begin`` / ``on_validation_end``
        —— EMA 回调在这两个钩子里交换/恢复权重，v1.0.0 的 ``validate()`` 完全不走回调，
        所以它报的是**未交换 EMA 权重**的指标（ADR-0009 的 D8）。

        DDP 下标量日志（``val_loss`` 等）在 epoch 末聚合为**全局**值后再算平均：
        每个 rank 只看到本地分片，若不 all-gather，best / 早停 / plateau / 曲线
        都会基于 rank0 分片（`DR-TRAIN-13`，`BUG-002`）。
        """
        self.model.eval()
        self.task.reset_metrics()
        metric_sums: Dict[str, float] = {}
        metric_counts: Dict[str, int] = {}

        self.callbacks.on_validation_begin(self)
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                self.callbacks.on_batch_begin(self, batch_idx, "val", batch)
                step_result = self.task.validation_step(self.model, batch, self.device)
                self._update_metrics_for_step(step_result)
                step_logs = self._accumulate_step_logs(
                    step_result, _infer_batch_size(batch), metric_sums, metric_counts
                )
                self.callbacks.on_batch_end(self, batch_idx, step_logs, "val", batch)
        self.callbacks.on_validation_end(self)

        # 分布式：先把各 rank 的标量累计（加权和 + 样本数）聚合成全局值，再做除法。
        # 所有 rank 都得到同一个全局均值 —— 这是 best/早停与 scheduler monitor
        # （plateau 的输入）在各 rank 上语义一致的前提。
        if self.is_distributed:
            metric_sums, metric_counts = _gather_scalar_stats(
                metric_sums, metric_counts, self.world_size
            )
        avg = {k: metric_sums[k] / metric_counts[k] for k in metric_sums if metric_counts.get(k)}
        # on_validation_epoch_end 同时负责 compute 与 reset：
        # 必须**只调用一次**，否则第二次会在已重置的累加器上算出全 0
        avg.update(self.task.on_validation_epoch_end())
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
            if key in ("preds", "targets"):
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
            "rng_state": self._collect_rng_state(),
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
            self._apply_rng_state(checkpoint["rng_state"])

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
