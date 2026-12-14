# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 配置驱动的统一训练入口（v0.3.0）。
"""配置驱动的统一训练入口（v0.3.0）。

用法::

    python tools/train.py --config configs/classification/demo_synthetic.yaml
    python tools/train.py --config xxx.yaml --cfg-options training.learning_rate=0.01
    python tools/train.py --config xxx.yaml --resume auto            # 续最近一次任务
    python tools/train.py --config xxx.yaml --work-dir /path/to/run  # 指定工作目录
    torchrun --nproc_per_node=2 tools/train.py --config xxx.yaml --devices 0,1

配置需包含 task_type / model / data / training 等字段，见 docs/contracts/01-config.md。
训练产物（日志 / TensorBoard / 检查点 / 最终配置）全部落在 work_dir（默认在代码库外）。
"""

import argparse
import copy
import hashlib
import inspect
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from torch.utils.data import DataLoader

from dvisionix.config import Config
from dvisionix.data import CustomDataset, DVXDataset, build_dataset
from dvisionix.data.transforms import resolve_normalization
from dvisionix.errors import ConfigError
from dvisionix.metrics.collection import normalize_metric_specs
from dvisionix.models import build_model
from dvisionix.registry import LOSSES
from dvisionix.training import (
    build_task,
    build_trainer,
    dump_config,
    find_checkpoint,
    load_backbone,
    resolve_work_dir,
)
from dvisionix.utils import get_logger, set_seed

# 任务类型 -> Task 类名。键集合必须与 dvisionix.config.schema.TASK_TYPES 完全一致；
# 该不变量由 tests/test_config/test_schema.py::test_task_mapping_covers_all_task_types 守护。
# （原先此处另有一份 _TASK_TYPES 常量，从未被引用，已删除以免与权威来源漂移。）
_TASK_MAPPING = {
    "classification": "ClassificationTask",
    "detection": "DetectionTask",
    "segmentation": "SegmentationTask",
    # 路由式多任务分类（P3）：每个样本按自身 task 路由到对应分类头
    "multi_task_classification": "MultiTaskClassificationTask",
    "simclr": "SimCLRTask",
}

#: 多任务分类的任务类型名。该任务没有全局 ``model.num_classes``：
#: 类别数由每个 head 自带（模型 ``num_classes`` 是 dict）。
_MULTI_TASK_CLASSIFICATION = "multi_task_classification"


def build_transforms(task, image_size, train, mean=None, std=None):
    """向任务索取预设变换流水线（契约 P2-2：任务承担任务知识）。

    训练入口不再按 ``task_type`` 硬编码 if/else 分派，而是统一委托
    ``task.build_transforms(train, image_size)``。配置了 ``data.mean/std`` 时，
    解析后的归一化参数会透传给任务预设（`BUG-045`：训练实际消费配置的归一化）；
    未配置时保持旧调用形式（任务预设使用 ImageNet 默认值）。

    Args:
        task: 任务实例。
        image_size: 目标图像边长。
        train: True 构建训练变换，False 构建验证变换。
        mean: 归一化均值（RGB 顺序）；``None`` 且 ``std is None`` 时不传。
        std: 归一化标准差（RGB 顺序）；``None`` 且 ``mean is None`` 时不传。

    Raises:
        ConfigError: 任务未提供预设变换（``build_transforms`` 返回 None）。
    """
    kwargs = {}
    if mean is not None or std is not None:
        resolved_mean, resolved_std = resolve_normalization(mean, std)
        kwargs = {"mean": resolved_mean, "std": resolved_std}
    transforms = task.build_transforms(train, image_size, **kwargs)
    if transforms is None:
        raise ConfigError(
            f"任务 {type(task).__name__} 未提供预设变换（build_transforms 返回 None）",
            hint="该任务未提供预设变换；请在任务类中实现 build_transforms(train, image_size)，"
            "或改用已提供预设变换的内置任务",
        )
    return transforms


#: 合成数据支持的 task_type（与 build_synthetic_dataset 分支一一对应）。
_SYNTHETIC_TASK_TYPES = ("classification", "detection", "segmentation", "simclr")
#: 非 rank0 等待 rank0 生成合成 PNG 的默认超时 / 轮询间隔（秒）。
_SYNTHETIC_WAIT_TIMEOUT = 600.0
_SYNTHETIC_POLL_INTERVAL = 0.05


def _distributed_world_size() -> int:
    """当前分布式 world_size；进程组尚未初始化时回退读 torchrun 的 ``WORLD_SIZE``。

    ``tools/train.py`` 在构建数据（``build_data``）之后才构造 ``Trainer``，进程组是在
    ``Trainer.__init__`` 里才 ``init_process_group`` 的；因此合成数据生成阶段必须也能
    仅凭 ``RANK`` / ``WORLD_SIZE`` 识别分布式，不能只看 ``dist.is_initialized()``
    （`BUG-031`）。
    """
    try:
        import torch.distributed as dist
    except ImportError:  # pragma: no cover - torch 为本项目硬依赖
        return 1
    if dist.is_available() and dist.is_initialized():
        try:
            return max(1, int(dist.get_world_size()))
        except (RuntimeError, ValueError):  # pragma: no cover - 进程组异常
            return 1
    try:
        return max(1, int(os.environ.get("WORLD_SIZE", "1")))
    except (TypeError, ValueError):
        return 1


def _synthetic_markers(
    tmp_dir, task_type, num_samples, num_classes, image_size, split, max_boxes=1
):
    """返回该合成数据批次对应的 ``(ready_marker, failed_marker)`` 路径。

    标记名包含生成参数指纹：同一缓存目录被不同参数（样本数/尺寸/类别数/划分/最大框数）
    复用时不会误用旧批次的就绪标记（`BUG-031`、`BUG-050`）。
    """
    payload = f"{task_type}|{split}|{num_samples}|{num_classes}|{image_size}|max_boxes={max_boxes}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return (
        os.path.join(tmp_dir, f".synthetic_ready_{split}_{digest}"),
        os.path.join(tmp_dir, f".synthetic_failed_{split}_{digest}"),
    )


def _write_marker_atomic(path: str, content: str, *, best_effort: bool = False) -> None:
    """原子写标记文件（临时文件 + ``os.replace``），避免读/写方看到半个标记。"""
    tmp_path = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except OSError:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        if not best_effort:
            raise


def _remove_marker_if_exists(path: str) -> None:
    """删除遗留标记；文件不存在时静默忽略（其它 OSError 留给后续写入报错）。"""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:  # pragma: no cover - 权限/文件系统异常
        pass


def _write_png_atomic(path: str, image) -> None:
    """原子写 PNG：写同目录临时文件 → ``os.replace``，失败清理并抛清晰错误。

    旧实现各 rank 直接 ``cv2.imwrite`` 同一路径（segmentation mask 甚至无条件覆盖），
    并发写时目标文件可能被截断成半张图，其它 rank 读到损坏数据（`BUG-031`）。
    ``cv2.imwrite`` 失败时只返回 ``False`` 而不抛异常，这里显式检查并抛 ``RuntimeError``。
    """
    import cv2

    stem, ext = os.path.splitext(path)
    tmp_path = f"{stem}.tmp{os.getpid()}{ext or '.png'}"
    try:
        ok = cv2.imwrite(tmp_path, image)
        if not ok:
            raise RuntimeError(f"写入合成数据 PNG 失败（cv2.imwrite 返回 False）：{path}")
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _verify_synthetic_files(paths, *, tmp_dir: str, split: str) -> None:
    """校验该批次 PNG 全部存在且非空；缺失/空文件给出可定位的清晰错误。"""
    missing = [path for path in paths if not os.path.isfile(path) or os.path.getsize(path) <= 0]
    if missing:
        preview = ", ".join(os.path.basename(p) for p in missing[:5])
        more = f" 等共 {len(missing)} 个" if len(missing) > 5 else ""
        raise RuntimeError(
            f"合成数据文件缺失或为空（split={split}，cache_dir={tmp_dir}）：{preview}{more}；"
            "请确认 rank0 正常完成生成、所有 rank 共享同一 work_dir 且磁盘未写满"
        )


def _wait_for_synthetic_data(
    ready_marker, failed_marker, *, tmp_dir, split, timeout, poll_interval
) -> None:
    """非 rank0 轮询等待 rank0 写完该批次合成数据（就绪/失败标记 + 超时）。"""
    deadline = time.monotonic() + max(0.0, float(timeout))
    poll = max(0.001, float(poll_interval))
    while True:
        if os.path.isfile(failed_marker):
            try:
                with open(failed_marker, "r", encoding="utf-8") as handle:
                    detail = handle.read().strip()
            except OSError:  # pragma: no cover - 标记被并发删除等
                detail = ""
            raise RuntimeError(
                f"rank0 生成合成数据失败（split={split}，cache_dir={tmp_dir}）："
                f"{detail or '未记录错误详情'}；请查看 rank0 日志后重试"
            )
        if os.path.isfile(ready_marker):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"等待 rank0 生成合成数据超时（split={split}，{float(timeout):.1f}s，"
                f"cache_dir={tmp_dir}）：未找到就绪标记 {os.path.basename(ready_marker)}；"
                "请确认所有 rank 共享同一 work_dir、rank0 已启动且生成未失败"
            )
        time.sleep(poll)


def build_synthetic_dataset(
    task_type,
    num_samples,
    num_classes,
    image_size,
    transforms,
    cache_dir=None,
    split="train",
    wait_timeout=_SYNTHETIC_WAIT_TIMEOUT,
    poll_interval=_SYNTHETIC_POLL_INTERVAL,
    max_boxes=1,
):
    """生成内存合成数据集（便于无网络环境快速验证）。

    DDP 下**仅 rank0 写 PNG**（`BUG-031`）：所有 rank 共享同一 work_dir 时，旧实现
    每个 rank 都并发 ``cv2.imwrite`` 同一批文件（segmentation mask 甚至无条件覆盖），
    可能写出/读到半张损坏图。现在：

    - rank0：原子写（临时文件 + ``os.replace``）全部图像/掩码，校验文件齐全后写
      「就绪标记」；生成失败则写「失败标记」并抛错，让其它 rank 立刻得到清晰原因；
    - 非 rank0：不写任何 PNG，轮询等待就绪标记（超时/失败标记 → 清晰 ``RuntimeError``），
      随后构建与 rank0 相同的样本列表；
    - 单进程（非分布式）：行为与旧实现一致（生成并返回；写盘改为原子替换）。

    ``RANK`` / ``WORLD_SIZE`` 在 ``dist.init_process_group`` 之前就由 torchrun 注入，
    而本函数在 ``tools/train.py`` 中早于 ``Trainer`` 构造执行，因此 rank 判定同时看
    进程组与 torchrun 环境变量（见 ``_is_rank0_process``）。

    Args:
        split: 数据集划分标识（``train`` / ``val``）。**必须区分** ——
            v1.0.0 的 train 与 val 共用同一目录和 ``img_%04d.png`` 命名，
            于是验证集的前 N 张就是训练集的前 N 张，验证指标天然含泄漏
            （ADR-0009 的 D13）。
        wait_timeout: 非 rank0 等待 rank0 生成就绪的超时秒数（默认 600s）。
        poll_interval: 非 rank0 轮询间隔秒数（默认 0.05s）。
        max_boxes: 仅检测任务使用：每个样本随机生成 1..max_boxes 个框（默认 1，保持
            历史单框行为；配置键 ``data.max_boxes`` 由 ``build_data`` 透传，`BUG-050`）。

    Raises:
        ValueError: ``task_type`` 不在支持的合成数据任务内，或 ``max_boxes`` 非法。
        RuntimeError: rank0 写盘失败、非 rank0 等超时/收到 rank0 失败标记，或文件缺失。
    """
    if task_type not in _SYNTHETIC_TASK_TYPES:
        raise ValueError(
            f"合成数据不支持 task_type={task_type!r}；"
            f"可选: {sorted(_TASK_MAPPING)}。新增任务类型时必须同时在此登记。"
        )
    if isinstance(max_boxes, bool) or not isinstance(max_boxes, int) or max_boxes < 1:
        raise ValueError(f"max_boxes 必须是 >= 1 的整数，当前: {max_boxes!r}")

    tmp_dir = cache_dir or os.path.join(".cache", "synthetic", task_type)
    os.makedirs(tmp_dir, exist_ok=True)
    # 稳定的划分种子；不能用内置 hash()（对 str 按进程随机化）
    split_seed = sum(ord(c) for c in str(split)) * 100003
    world_size = _distributed_world_size()
    is_rank0 = _is_rank0_process()
    ready_marker, failed_marker = _synthetic_markers(
        tmp_dir, task_type, num_samples, num_classes, image_size, split, max_boxes=max_boxes
    )
    image_paths = [os.path.join(tmp_dir, f"{split}_img_{i:04d}.png") for i in range(num_samples)]
    mask_paths = (
        [os.path.join(tmp_dir, f"{split}_mask_{i:04d}.png") for i in range(num_samples)]
        if task_type == "segmentation"
        else []
    )
    expected_files = image_paths + mask_paths

    if world_size > 1 and not is_rank0:
        _wait_for_synthetic_data(
            ready_marker,
            failed_marker,
            tmp_dir=tmp_dir,
            split=split,
            timeout=wait_timeout,
            poll_interval=poll_interval,
        )

    samples = []
    try:
        if is_rank0 and world_size > 1:
            # 清理上次运行遗留的标记：失败标记必须先删，否则其它 rank 会误判本次失败；
            # 就绪标记也删掉，让等待者以本次 rank0 完成为准（原子替换保证旧文件完整）。
            _remove_marker_if_exists(failed_marker)
            _remove_marker_if_exists(ready_marker)
        for i in range(num_samples):
            rng = np.random.default_rng([split_seed, i])
            img = rng.integers(0, 255, (image_size, image_size, 3), dtype=np.uint8)
            path = image_paths[i]
            if is_rank0:
                _write_png_atomic(path, img)
            if task_type == "classification":
                samples.append({"image": path, "label": i % num_classes})
            elif task_type == "detection":
                half = max(2, image_size // 2)
                # BUG-050：每样本随机 1..max_boxes 个框（max_boxes=1 时与旧行为逐位一致：
                # 不额外消耗随机数，框序列不变）。
                num_boxes = 1 if max_boxes <= 1 else int(rng.integers(1, max_boxes + 1))
                boxes = []
                labels = []
                for box_index in range(num_boxes):
                    x1, y1 = (int(v) for v in rng.integers(0, half, 2))
                    x2 = x1 + int(rng.integers(1, half))
                    y2 = y1 + int(rng.integers(1, half))
                    boxes.append([float(x1), float(y1), float(x2), float(y2)])
                    labels.append((i + box_index) % num_classes)
                samples.append(
                    {
                        "image": path,
                        "boxes": np.array(boxes, dtype=np.float32),
                        "labels": np.array(labels, dtype=np.int64),
                    }
                )
            elif task_type == "segmentation":
                mask_path = mask_paths[i]
                if is_rank0:
                    mask = (rng.random((image_size, image_size)) * num_classes).astype(np.uint8)
                    _write_png_atomic(mask_path, mask)
                samples.append({"image": path, "mask": mask_path})
            elif task_type == "simclr":
                # 自监督：标签由 SimCLRTransforms 对同一图像生成的双视角（image1 / image2）提供，
                # Sample 只需给出 image 即可，不需要 label / boxes / mask。
                samples.append({"image": path})

        if is_rank0 and world_size > 1:
            _verify_synthetic_files(expected_files, tmp_dir=tmp_dir, split=split)
            _write_marker_atomic(ready_marker, "ok\n")
    except Exception as exc:
        if is_rank0 and world_size > 1:
            # 让正在等待的其它 rank 立刻拿到失败原因，而不是干等到超时。
            _remove_marker_if_exists(ready_marker)
            _write_marker_atomic(failed_marker, f"{type(exc).__name__}: {exc}\n", best_effort=True)
        raise

    if world_size > 1 and not is_rank0:
        _verify_synthetic_files(expected_files, tmp_dir=tmp_dir, split=split)

    return CustomDataset(samples=samples, task_type=task_type, transforms=transforms)


def build_data(cfg, task, work_dir=None):
    """根据配置构建 (train_loader, val_loader)。

    数据源三选一：

    - ``data.dataset: dvx`` + ``data.spec``：按 ``dvx_dataset.yaml`` 构建
      ``DVXDataset``（分类 / 检测 / 分割 / 多任务分类）；
    - ``custom`` / ``synthetic``：内存合成数据（无网络环境快速验证）；检测任务用
      ``data.max_boxes`` 控制每样本随机框数（默认 1，BUG-050）；
    - 其它名称：走 ``build_dataset`` 的公开数据集预设。

    预设变换统一来自 ``task.build_transforms``（契约 P2-2），不再由本入口按
    ``task_type`` 硬编码。

    Args:
        cfg: 全局配置。
        task: 任务实例（提供 ``build_transforms``）。
        work_dir: 工作目录；合成数据缓存写到 work_dir/.cache/synthetic（隔离代码库）。

    Raises:
        ConfigError: ``data.dataset: dvx`` 缺少 ``data.spec``，或任务未提供预设变换。
    """
    task_type = cfg.task_type
    image_size = cfg.data.image_size

    data_cfg = cfg.data
    dataset_name = data_cfg.get("dataset", "custom")
    spec_path = None
    if dataset_name == "dvx":
        spec_path = data_cfg.get("spec")
        if not spec_path:
            raise ConfigError(
                "data.dataset 为 dvx 时必须提供 data.spec（dvx_dataset.yaml 路径）",
                hint="例如 data.spec: ./data/cls/dvx_dataset.yaml",
            )

    # `BUG-045`：data.mean/std 是训练实际归一化的来源；未配置时保持旧调用形式
    # （Task 预设默认 ImageNet），配置后解析并传入 train/val 两条流水线。
    normalization = {}
    if data_cfg.get("mean") is not None or data_cfg.get("std") is not None:
        resolved_mean, resolved_std = resolve_normalization(
            data_cfg.get("mean"), data_cfg.get("std")
        )
        normalization = {"mean": resolved_mean, "std": resolved_std}
    train_tf = build_transforms(task, image_size, train=True, **normalization)
    val_tf = build_transforms(task, image_size, train=False, **normalization)

    if dataset_name == "dvx":
        train_ds = DVXDataset(spec_path, split="train", transforms=train_tf)
        val_ds = DVXDataset(spec_path, split="val", transforms=val_tf)
    elif dataset_name in ("custom", "synthetic") or data_cfg.get("synthetic", False):
        n_train = data_cfg.get("num_samples", 64)
        n_val = data_cfg.get("val_samples", 16)
        # BUG-050：data.max_boxes 接入合成检测数据（未写默认 1，保持历史单框行为）
        max_boxes = int(data_cfg.get("max_boxes", 1))
        # 只有合成/自定义数据源需要全局类别数；多任务分类没有全局类别数，
        # 因此不得在函数开头无条件读取 cfg.model.num_classes（P3 契约 §4.4）。
        num_classes = cfg.model.num_classes
        cache_dir = os.path.join(work_dir, ".cache", "synthetic", task_type) if work_dir else None
        # train / val 必须用不同 split，否则二者共用文件名序列、验证集成为训练集子集
        train_ds = build_synthetic_dataset(
            task_type,
            n_train,
            num_classes,
            image_size,
            train_tf,
            cache_dir,
            split="train",
            max_boxes=max_boxes,
        )
        val_ds = build_synthetic_dataset(
            task_type,
            n_val,
            num_classes,
            image_size,
            val_tf,
            cache_dir,
            split="val",
            max_boxes=max_boxes,
        )
    else:
        root = data_cfg.get("root", "./data")
        # BUG-007 / DR-DATA-10：公开数据集预设的有效 split 由 train=True/False 推导，
        # 这样 train / val 一定落到不同 split。若用户在 data 里再显式写 split /
        # image_set，两侧会被强制成同一个子集（历史泄漏根因），因此直接报错。
        conflicting_keys = [key for key in ("split", "image_set") if key in data_cfg]
        if conflicting_keys:
            key = conflicting_keys[0]
            raise ConfigError(
                f"data.{key} 不能与公开数据集预设同时使用：训练入口会为 train/val "
                "自动选择不同 split",
                hint=f"请删除 data.{key}（train/val 由 tools/train.py 分别以 "
                "train=True/False 构造，预设内部推导 split）；"
                "若需要自定义子集/非 train-val 划分，请改用 DVX 数据源"
                "（data.dataset: dvx + data.spec）",
            )
        extra_kwargs = {key: data_cfg[key] for key in ("year",) if key in data_cfg}
        train_kwargs = dict(
            root=root,
            train=True,
            transforms=train_tf,
            download=data_cfg.get("download", False),
            **extra_kwargs,
        )
        val_kwargs = dict(
            root=root,
            train=False,
            transforms=val_tf,
            download=data_cfg.get("download", False),
            **extra_kwargs,
        )
        train_ds = build_dataset({"type": dataset_name, **train_kwargs})
        val_ds = build_dataset({"type": dataset_name, **val_kwargs})

    batch_size = cfg.training.batch_size
    num_workers = cfg.training.get("num_workers", 0)
    training_cfg = cfg.training
    # 数据加载性能开关（配置驱动，默认值与 torch 保持一致）
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(training_cfg.get("pin_memory", False)),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(training_cfg.get("persistent_workers", False))
        if training_cfg.get("prefetch_factor") is not None:
            loader_kwargs["prefetch_factor"] = int(training_cfg.get("prefetch_factor"))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=getattr(train_ds, "collate_fn", None),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=getattr(val_ds, "collate_fn", None),
        **loader_kwargs,
    )
    return train_loader, val_loader


def _copy_config_value(value):
    """把配置片段深拷贝成可编辑的普通 Python 结构（不篡改原 ``cfg``）。"""
    if isinstance(value, Config):
        return copy.deepcopy(value.to_dict())
    return copy.deepcopy(value)


def _validate_loss_config(loss) -> None:
    """校验 ``loss`` 配置形态（单条 dict/str 或多损失 list[dict|str]）。

    Args:
        loss: 已深拷贝的 ``cfg.loss`` 值。

    Raises:
        ConfigError: 顶层类型不受支持、列表为空或列表元素不是损失配置。
    """
    if isinstance(loss, (dict, str)):
        return
    if isinstance(loss, (list, tuple)):
        if len(loss) == 0:
            raise ConfigError(
                "loss 配置为空列表：无法确定使用哪种损失",
                hint="不写 loss（或写 null）表示使用任务默认损失；多损失组合至少写一项，"
                "例如 loss: [{type: cross_entropy, weight: 1.0}, {type: focal, weight: 0.5}]",
            )
        for index, item in enumerate(loss):
            if isinstance(item, (list, tuple)):
                raise ConfigError(
                    f"loss[{index}] 不能是嵌套 list（当前为 {type(item).__name__}）",
                    hint="多损失列表的每一项都应是一份损失配置（dict 或注册名字符串）",
                )
            if isinstance(item, (dict, str)):
                continue
            raise ConfigError(
                f"loss[{index}] 必须是损失配置字典或注册名字符串"
                f"（当前为 {type(item).__name__}）",
                hint="多损失写法：loss: [{type: cross_entropy, weight: 1.0}, "
                "{type: focal, weight: 0.5}]（按 weight 加权求和）",
            )
        return
    raise ConfigError(
        f"loss 配置类型非法：{type(loss).__name__}",
        hint="loss 支持单条损失配置（{type: cross_entropy, ...}）、注册名字符串，"
        "或多损失列表（[{type: ..., weight: ...}, ...]）；"
        "不写 loss（或写 null）表示使用任务默认损失",
    )


def _validate_metrics_config(metrics) -> None:
    """校验 ``metrics`` 配置的顶层形态（完整语义由 ``MetricCollection`` 构建期校验）。

    Raises:
        ConfigError: 顶层类型不受支持（如数字 / 布尔 / 任意对象）。
    """
    if isinstance(metrics, (list, tuple, dict, str)):
        return
    raise ConfigError(
        f"metrics 配置类型非法：{type(metrics).__name__}",
        hint="metrics 支持：指标列表（[{type: accuracy}, {type: f1_score, average: macro}]）、"
        "单条指标字典（{type: accuracy}）、{指标名: 参数} 映射（{accuracy: {}}）"
        "或注册名字符串；不写 metrics（或写 null）表示使用任务默认预设",
    )


def _loss_target_accepts_num_classes(spec) -> bool:
    """注册的损失类构造签名是否接受 ``num_classes``（检测组合损失注入用）。"""
    if not isinstance(spec, dict):
        return False
    name = spec.get("type", spec.get("_name_"))
    if not isinstance(name, str) or name not in LOSSES:
        return False
    try:
        parameters = inspect.signature(LOSSES.get(name)).parameters
    except (TypeError, ValueError):  # pragma: no cover - 理论上不会发生
        return False
    if "num_classes" in parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def _inject_detection_num_classes(loss, num_classes):
    """检测任务：把 ``num_classes`` 注入未显式给出的损失配置。

    单条 dict 保持历史行为（无条件补 ``num_classes``）；list 形式只注入注册类构造
    签名真正接受 ``num_classes``（或含 ``**kwargs``）的子损失，避免给组合里的
    box/giou 等无该参数的子损失塞进非法关键字参数。
    """
    if isinstance(loss, dict):
        if "num_classes" not in loss:
            loss["num_classes"] = num_classes
        return loss
    if isinstance(loss, (list, tuple)):
        injected = []
        for spec in loss:
            if (
                isinstance(spec, dict)
                and "num_classes" not in spec
                and _loss_target_accepts_num_classes(spec)
            ):
                spec = {**spec, "num_classes": num_classes}
            injected.append(spec)
        return injected
    return loss


def build_task_cfg(cfg):
    """从配置组装 Task 构建参数（optimizer/scheduler/loss/metrics 全部配置驱动）。

    本函数只做「配置形态校验 + 深拷贝 + 检测任务 ``num_classes`` 注入」，**不**在
    入口里把配置转成组件实例：``loss`` / ``metrics`` 的构建统一由任务基类
    （``build_losses`` / ``MetricCollection``）完成，因此 ``task`` 配置保持可编辑
    （可继续被改写 / 落盘）。

    ``loss`` 支持的形式（BUG-030）：

    - 单条 dict：如 ``{type: cross_entropy, weight: 1.0}``（历史语义不变）；
    - 注册名字符串：如 ``"cross_entropy"``；
    - list[dict|str]：多损失组合，按各自 ``weight`` 加权求和（``LossComposer``）；
      只有一个元素时等价于单条损失。

    ``metrics`` 支持的形式（BUG-030）：

    - list[dict|str]：逐项构建为 ``MetricCollection``；
    - 单 dict 含 ``type`` / ``_name_``：单个自定义指标；
    - 无选择键的 dict：``{指标名: 参数}`` 映射形式（逐项转 ``{"type": 名称, **参数}``，
      参数保留）；
    - 注册名字符串：单个指标。

    显式给出的 ``metrics`` / ``loss`` **覆盖**任务默认值（任务只在未显式给出时使用
    默认预设 / 默认损失），不是叠加。多任务分类的 ``metrics`` 映射形式是「任务名 →
    指标模板」，语义由 ``MultiTaskClassificationTask`` 自行解释（此处只校验顶层类型）。

    Raises:
        ConfigError: ``loss`` / ``metrics`` 顶层类型、形态或取值不受支持。
    """
    task_cfg = copy.deepcopy(dict(cfg.get("task", {}) or {}))
    if "type" not in task_cfg:
        task_cfg["type"] = _TASK_MAPPING[cfg.task_type]
    # 多任务分类没有全局类别数：模型 num_classes 是 {task: C} 的 dict，且由 heads 自带，
    # 因此不向任务注入 num_classes（P3 契约 §4.4）。其余任务保持原行为。
    if cfg.task_type != _MULTI_TASK_CLASSIFICATION:
        task_cfg.setdefault("num_classes", cfg.model.num_classes)

    training = cfg.get("training", {}) or {}
    optimizer_cfg = dict(training.get("optimizer", {}) or {})
    optimizer_cfg.setdefault("lr", training.get("learning_rate", 1e-3))
    optimizer_cfg.setdefault("weight_decay", training.get("weight_decay", 1e-4))
    task_cfg.setdefault("optimizer_cfg", optimizer_cfg)

    scheduler_cfg = dict(training.get("scheduler", {}) or {})
    task_cfg.setdefault("scheduler_cfg", scheduler_cfg)

    loss = cfg.get("loss")
    if loss is not None:
        loss = _copy_config_value(loss)
        _validate_loss_config(loss)
        if cfg.task_type == "detection":
            loss = _inject_detection_num_classes(loss, cfg.model.num_classes)
        task_cfg.setdefault("loss", loss)

    metrics = cfg.get("metrics")
    if metrics is not None:
        metrics = _copy_config_value(metrics)
        _validate_metrics_config(metrics)
        # 单任务任务的 metrics 语义只有一种（指标组合），提前做完整语义校验，
        # 让配置错误在装配期就带 hint 暴露；多任务分类的映射形式另有语义，跳过。
        if cfg.task_type != _MULTI_TASK_CLASSIFICATION:
            normalize_metric_specs(metrics)
        task_cfg.setdefault("metrics", metrics)

    return task_cfg


def resolve_pretrained_backbone(cfg):
    """返回预训练骨干权重路径：``model.pretrained_backbone`` 优先，兼容旧位置。

    BUG-050：``training.pretrained_backbone`` 是历史写法（旧入口从 training 段读取），
    现在仍被兼容读取，但 schema 会提示迁移到 ``model.pretrained_backbone``；两者同时
    存在时以 ``model.pretrained_backbone`` 为准。
    """
    model_path = cfg.model.get("pretrained_backbone")
    if model_path:
        return model_path
    return cfg.training.get("pretrained_backbone")


def validate_aux_strides(model, task) -> None:
    """装配期校验：模型 PGI 辅助头真实 stride 与任务损失端 ``aux_strides`` 一致。

    背景（`BUG-011`）：检测器已按骨干真实特征 stride 构建/校验辅助头，但损失端仍
    可能写死旧值 → 辅助监督位置再次错位。因此在 ``build_model`` 之后、``trainer.fit``
    之前做一次对齐校验（构建顺序契约见 `contracts/05-training.md`）。

    容错：模型未暴露 ``aux_strides``（非 YOLOv9，或骨干未暴露 stride 元数据）或损失
    无 ``aux_strides``（非 YOLOv9 损失）时跳过 —— 没有可信真实值时不得猜测。

    Args:
        model: 已构建的模型（``build_model`` 输出）。
        task: 已构建的任务实例（其 ``loss`` 为检测损失模块）。

    Raises:
        ConfigError: 模型 ``aux_strides`` 与损失 ``aux_strides`` 不一致。
    """
    model_aux = getattr(model, "aux_strides", None)
    if model_aux is None:
        return
    loss_module = getattr(task, "loss", None)
    if loss_module is None:
        return
    sub_losses = getattr(loss_module, "losses", None)
    candidates = list(sub_losses) if sub_losses is not None else [loss_module]
    expected = [int(s) for s in model_aux]
    for sub_loss in candidates:
        loss_aux = getattr(sub_loss, "aux_strides", None)
        if loss_aux is None:
            continue
        declared = [int(s) for s in loss_aux]
        if declared != expected:
            raise ConfigError(
                f"任务损失 {type(sub_loss).__name__}.aux_strides={declared} 与模型 "
                f"{type(model).__name__}.aux_strides={expected}（辅助头真实特征 stride）不一致",
                hint="YOLOv9 PGI 辅助头必须按 aux_stage_index 对应特征的真实 stride 监督"
                "（C-MOD-10 / DR-MODEL-04）；请把 loss.aux_strides 改为模型的 aux_strides"
                f"（当前真实值 {expected}）",
            )


def parse_devices(value):
    """'0,1' -> [0, 1]。"""
    if value is None:
        return None
    return [int(x) for x in str(value).split(",") if x.strip() != ""]


def _is_rank0_process() -> bool:
    """当前进程是否负责写全局唯一产物（非 DDP、DDP rank0 或 torchrun rank0）。

    ``training.export_best_onnx`` 只允许 rank0 导出：DDP 下所有 rank 并发写同一
    ``best.onnx`` / sidecar 会截断或损坏文件（BUG-010 / ``DR-ART-07``）；合成数据
    PNG 同样只允许 rank0 写（`BUG-031`）。

    torchrun 在 ``dist.init_process_group`` **之前**就注入 ``RANK`` / ``WORLD_SIZE``，
    而合成数据在 ``Trainer`` 构造（进程组初始化）之前构建；此时若只看
    ``dist.is_initialized()``，所有 rank 都会被当作 rank0。因此：进程组已初始化时
    以 ``dist.get_rank()`` 为准；未初始化时回退环境变量（``distributed_rank_from_env``）；
    两者都没有（单进程/非分布式）时返回 True。
    """
    try:
        import torch.distributed as dist
    except ImportError:  # pragma: no cover - torch 为本项目硬依赖
        return True
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    from dvisionix.training.workdir import distributed_rank_from_env

    rank = distributed_rank_from_env()
    return rank is None or rank == 0


def export_best_onnx(cfg, work_dir: str, logger=None):
    """把最优 checkpoint（work_dir/checkpoints/best.pt）导出为 ONNX（best-effort）。

    仅当 ``training.export_best_onnx`` 为 true 时调用；模型不可 trace 时告警降级，
    不影响训练主流程。

    DDP 下**只有 rank0** 执行导出（BUG-010 / ``DR-ART-07``）：其它 rank 记录 info
    后返回 None，避免多进程并发写同一 ONNX/sidecar。
    """
    if not _is_rank0_process():
        if logger:
            logger.info("export_best_onnx: 非 rank0 进程跳过导出（best.onnx 仅由 rank0 写盘）")
        return None
    best_pt = os.path.join(work_dir, "checkpoints", "best.pt")
    if not os.path.exists(best_pt):
        if logger:
            logger.warning(f"export_best_onnx 已开启但未找到 {best_pt}")
        return None
    try:
        import torch

        from dvisionix.export import build_exporter
        from dvisionix.inference.preprocess import resolve_preprocess_spec_from_config

        model = build_model(cfg.model.to_dict())
        state = torch.load(best_pt, map_location="cpu", weights_only=False)
        if state.get("model_state_dict"):
            model.load_state_dict(state["model_state_dict"])
        in_channels = cfg.model.get("in_channels", 3)
        data_cfg = cfg.get("data") or {}
        image_size = int(data_cfg.get("image_size", 32))
        task_type = cfg.get("task_type")
        # `BUG-045`：sidecar 的 preprocess 必须与训练实际消费的归一化一致，
        # 从同一配置解析（data.mean/std → 任务预设流水线）后再交给导出器。
        preprocess = resolve_preprocess_spec_from_config(
            task_type,
            data_cfg,
            image_size=image_size,
            fallback_unknown_task=True,
        )
        mean, std = resolve_normalization(data_cfg.get("mean"), data_cfg.get("std"))
        if preprocess is not None:
            normalize = {
                "mean": list(preprocess.mean),
                "std": list(preprocess.std),
                "scale": preprocess.scale,
            }
        else:
            normalize = {"mean": list(mean), "std": list(std), "scale": 1.0 / 255.0}
        exporter = build_exporter(
            "onnx",
            model,
            input_shape=(in_channels, image_size, image_size),
            device="cpu",
            task_type=task_type,
            normalize=normalize,
            preprocess=preprocess,
        )
        out_path = os.path.join(work_dir, "best.onnx")
        result = exporter.export(out_path, dynamic_batch=True)
        result.save(f"{out_path}.json")
        if logger:
            logger.info(f"Best model exported to ONNX: {result.path}")
        return result.path
    except Exception as exc:  # pragma: no cover - 依赖具体模型可 trace 性
        if logger:
            logger.warning(f"导出 best.onnx 失败（已忽略）：{exc}")
        return None


def main():
    """配置驱动训练入口：解析参数 -> 构建数据/模型/任务/Trainer -> 训练 -> 可选 ONNX 导出。"""
    parser = argparse.ArgumentParser(description="DVisionix config-driven training")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument(
        "--cfg-options",
        nargs="*",
        default=[],
        help="override config, e.g. training.learning_rate=0.01",
    )
    parser.add_argument(
        "--resume", default=None, help="resume mode: auto / latest / <checkpoint path>"
    )
    parser.add_argument(
        "--work-dir", default=None, help="explicit work dir (default: ~/dvisionix_runs/<exp>/<ts>)"
    )
    parser.add_argument("--devices", default=None, help="devices for DDP, e.g. '0,1'")
    parser.add_argument("--strategy", default=None, help="auto / ddp / none")
    parser.add_argument("--force", action="store_true", help="force fresh run (ignore resume)")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    cfg.update_from_cli(args.cfg_options)
    required_keys = ["task_type", "model.num_classes", "training.num_epochs"]
    if cfg.get("task_type") == _MULTI_TASK_CLASSIFICATION:
        # 多任务分类的类别数分散在各 head 中，不存在全局 model.num_classes
        required_keys.remove("model.num_classes")
    cfg.validate(required_keys)
    schema_warnings = cfg.validate_schema(cfg.task_type)

    resume = None if args.force else (args.resume or cfg.get("resume", False))
    if resume is True:
        # `resume: true` 是常见写法，统一归一为 "auto"（否则会被当成路径传给 torch.load）
        resume = "auto"
    work_dir = resolve_work_dir(cfg, cli_work_dir=args.work_dir, resume=resume)
    resume_path = find_checkpoint(work_dir, resume)
    os.makedirs(work_dir, exist_ok=True)
    dump_config(cfg, os.path.join(work_dir, "config.resolved.yaml"))

    seed = cfg.training.get("seed", 42)
    set_seed(seed)
    logger = get_logger("dvisionix.train", level="info", log_dir=os.path.join(work_dir, "logs"))
    logger.info(f"Config: {args.config}")
    logger.info(f"Task: {cfg.task_type}, model: {cfg.model.get('type') or cfg.model.get('name')}")
    logger.info(f"Work dir: {work_dir}")
    if resume_path:
        logger.info(f"Resume from: {resume_path}")
    for w in schema_warnings:
        logger.warning(w)

    # 构造顺序（契约 P2-5）：config -> task -> transforms(task) -> data -> model -> trainer。
    # 先建任务，数据装配才能向任务索取预设变换（P2-2），入口不再硬编码任务分派。
    task = build_task(build_task_cfg(cfg))

    train_loader, val_loader = build_data(cfg, task, work_dir=work_dir)
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_model(cfg.model.to_dict())
    logger.info(f"Model params: {model.count_parameters():,}")
    # 装配期对齐校验（BUG-011）：辅助头真实 stride vs 损失端 aux_strides
    validate_aux_strides(model, task)

    pretrained_backbone = resolve_pretrained_backbone(cfg)
    if pretrained_backbone:
        load_backbone(model, pretrained_backbone)
        logger.info(f"Backbone pretrained weights loaded from: {pretrained_backbone}")

    trainer = build_trainer(
        cfg,
        task,
        train_loader,
        val_loader,
        work_dir=work_dir,
        resume_from=resume_path,
        devices=parse_devices(args.devices),
        strategy=args.strategy,
    )
    trainer.fit(model)

    if cfg.training.get("export_best_onnx", False):
        export_best_onnx(cfg, work_dir, logger=logger)


if __name__ == "__main__":
    main()
