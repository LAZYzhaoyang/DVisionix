# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 训练/评估共享装配（CLI 与 Python 同一后端；显式扩展任务与插件来源检查）。
"""Shared train/evaluate assembly (S1-T).

``tools/train.py`` and ``tools/evaluate.py`` parse CLI arguments and forward to
:func:`train_from_config` / :func:`evaluate_from_config`; built-in helper names
in ``tools/train.py`` remain import-compatible wrappers.  Built-in task mapping,
optimizer/callback order, AMP/DDP/resume/workdir and checkpoint schema/config
hash are left untouched; extension behavior is gated by explicit plugins.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from torch.utils.data import DataLoader

from .config import Config
from .data import CustomDataset, DVXDataset, build_dataset
from .data.transforms import resolve_normalization
from .errors import ConfigError, ExtensionError
from .extensions import (
    _RESERVED_BUILTIN_TASK_NAMES,
    EvaluationProtocol,
    EvaluationReport,
    TaskDescriptor,
    _get_descriptor,
    _is_extension_task,
    _sources_for_task,
    _task_capability_error,
    load_plugins,
)
from .metrics.collection import normalize_metric_specs
from .models import EmbeddingModel, build_model
from .registry import LOSSES, MODELS
from .training import (
    build_task,
    build_trainer,
    dump_config,
    find_checkpoint,
    load_backbone,
    resolve_work_dir,
)
from .training.contract import check_task_data
from .training.tasks import BaseTask
from .training.workdir import distributed_rank_from_env
from .utils import get_logger, set_seed
from .utils.logging import TrainingLogger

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

#: Trusted built-in task names outside the five static ``TASK_TYPES``.  Their
#: descriptors are produced by lazy framework factories, never by the external
#: plugin registry and never by reading extensions.json.
_BUILTIN_TRUSTED_TASK_NAMES = _RESERVED_BUILTIN_TASK_NAMES


def _selected_model_target(cfg: Any) -> Any:
    """Resolve the configured model selector through the existing registry."""
    model_cfg = cfg.get("model") if hasattr(cfg, "get") else None
    if hasattr(model_cfg, "to_dict"):
        model_cfg = model_cfg.to_dict()
    if not isinstance(model_cfg, Mapping):
        return None
    if "type" in model_cfg:
        selector = model_cfg.get("type")
    elif "_name_" in model_cfg:
        selector = model_cfg.get("_name_")
    elif "name" in model_cfg:
        candidate = model_cfg.get("name")
        if not (callable(candidate) or (isinstance(candidate, str) and candidate in MODELS)):
            return None
        selector = candidate
    else:
        return None
    if isinstance(selector, str):
        return MODELS.get(selector) if selector in MODELS else None
    return selector if callable(selector) else None


def _is_embedding_model_target(target: Any) -> bool:
    # Registry entries can be classes, callable class objects, or partial/
    # decorated factories around the built-in class; inspect those without
    # invoking the builder during preflight.
    seen: set[int] = set()
    while target is not None and id(target) not in seen:
        seen.add(id(target))
        if isinstance(target, functools.partial):
            target = target.func
            continue
        wrapped = getattr(target, "__wrapped__", None)
        if wrapped is not None and wrapped is not target:
            target = wrapped
            continue
        break
    if target is None:
        return False
    if target is EmbeddingModel:
        return True
    return isinstance(target, type) and issubclass(target, EmbeddingModel)


def _is_embedding_model_config(cfg: Any) -> bool:
    return _is_embedding_model_target(_selected_model_target(cfg))


def _raise_embedding_model_auto_export_disabled() -> None:
    raise ConfigError(
        "embedding_model（含 retrieval）不支持 training.export_best_onnx 自动导出",
        hint="关闭 training.export_best_onnx；检索向量导出必须使用 tools/export.py 的精确 "
        "task_type: retrieval + export.entry: embed 计划；旧模型自动导出保持原行为。",
    )


def _reject_embedding_model_auto_export(cfg: Any) -> None:
    training = cfg.get("training") if hasattr(cfg, "get") else None
    if not isinstance(training, Mapping) or not bool(training.get("export_best_onnx", False)):
        return
    if _is_embedding_model_config(cfg):
        _raise_embedding_model_auto_export_disabled()


def _retrieval_provenance(cfg: Config, model: Any, dataset: Any) -> Dict[str, Any]:
    """Shared actual-weight/preprocessing provenance for retrieval reports."""
    from .retrieval.pipeline import _build_retrieval_provenance

    context = getattr(dataset, "retrieval_context", None) or {}
    return _build_retrieval_provenance(cfg, model, preprocessing=context.get("preprocessing"))


def _get_builtin_descriptor(name: str) -> Optional[TaskDescriptor]:
    """Lazy built-in trusted descriptor factory (no import-time task registration)."""
    if name == "retrieval":
        from .training.tasks.retrieval import build_retrieval_descriptor

        return build_retrieval_descriptor()
    return None


def _resolve_task_descriptor(task_type: Any) -> Optional[TaskDescriptor]:
    """Resolve built-in trusted descriptors first, then external registrations."""
    if not isinstance(task_type, str):
        return None
    if task_type in _BUILTIN_TRUSTED_TASK_NAMES:
        return _get_builtin_descriptor(task_type)
    return _get_descriptor(task_type)


def _is_external_task_descriptor(descriptor: Optional[TaskDescriptor]) -> bool:
    return descriptor is not None and _is_extension_task(descriptor.name)


def _is_builtin_retrieval_descriptor(descriptor: Optional[TaskDescriptor]) -> bool:
    return (
        descriptor is not None
        and descriptor.name in _BUILTIN_TRUSTED_TASK_NAMES
        and not _is_extension_task(descriptor.name)
    )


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


def build_data(cfg, task, work_dir=None, *, _synthetic_builder=None, _transforms_builder=None):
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
    transform_builder = _transforms_builder or build_transforms
    train_tf = transform_builder(task, image_size, train=True, **normalization)
    val_tf = transform_builder(task, image_size, train=False, **normalization)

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
        synthetic_builder = _synthetic_builder or build_synthetic_dataset
        train_ds = synthetic_builder(
            task_type,
            n_train,
            num_classes,
            image_size,
            train_tf,
            cache_dir,
            split="train",
            max_boxes=max_boxes,
        )
        val_ds = synthetic_builder(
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
    不影响训练主流程。使用 ``embedding_model``（含注册别名/类名）时禁用本通用
    自动导出，必须改走 ``tools/export.py`` 的精确 retrieval embed 计划；该拒绝
    是硬错误，不降级为告警。

    DDP 下**只有 rank0** 执行导出（BUG-010 / ``DR-ART-07``）：其它 rank 记录 info
    后返回 None，避免多进程并发写同一 ONNX/sidecar。
    """
    if _is_embedding_model_config(cfg):
        _raise_embedding_model_auto_export_disabled()
    if not _is_rank0_process():
        if logger:
            logger.info("export_best_onnx: 非 rank0 进程跳过导出（best.onnx 仅由 rank0 写盘）")
        return None
    best_pt = os.path.join(work_dir, "checkpoints", "best.pt")
    if not os.path.exists(best_pt):
        if logger:
            logger.warning(f"export_best_onnx 已开启但未找到 {best_pt}")
        return None
    embedding_model_rejected = False
    try:
        import torch

        from dvisionix.export import build_exporter
        from dvisionix.inference.preprocess import resolve_preprocess_spec_from_config

        model = build_model(cfg.model.to_dict())
        if isinstance(model, EmbeddingModel):
            embedding_model_rejected = True
            _raise_embedding_model_auto_export_disabled()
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
        if embedding_model_rejected:
            raise
        if logger:
            logger.warning(f"导出 best.onnx 失败（已忽略）：{exc}")
        return None


# ---------------------------------------------------------------------------
# S1-T extension task assembly (gated; built-ins above remain the original path)
# ---------------------------------------------------------------------------


class _ExtensionTask(BaseTask):
    """Adapter turning a TaskDescriptor's per-action callables into a BaseTask.

    External extension tasks keep the S1-T wrapper/sidecar semantics.  The
    trusted built-in retrieval descriptor uses the same action adapter with
    ``builtin=True`` (``is_extension_task=False``); it never writes/reads
    ``extensions.json`` or plugin sources.  For ClassPolicy=none no
    ``num_classes`` attribute is ever created (0 is not a stand-in for
    "no classes").
    """

    def __init__(self, descriptor: TaskDescriptor, cfg: Config, *, builtin: bool = False) -> None:
        training = cfg.get("training", {}) or {}
        optimizer_cfg = dict(training.get("optimizer", {}) or {})
        optimizer_cfg.setdefault("lr", training.get("learning_rate", 1e-3))
        optimizer_cfg.setdefault("weight_decay", training.get("weight_decay", 1e-4))
        scheduler_cfg = dict(training.get("scheduler", {}) or {})
        super().__init__(
            optimizer_cfg=optimizer_cfg,
            scheduler_cfg=scheduler_cfg,
            loss=None,
            metrics=None,
        )
        self.descriptor = descriptor
        self.extension_descriptor = descriptor
        self.is_extension_task = not builtin
        self.is_builtin_task = bool(builtin)
        self.task_type = descriptor.name
        self.class_policy = descriptor.class_policy
        self.batch_policy = descriptor.batch_policy
        self.accepted_model_tasks = descriptor.accepted_model_tasks
        self.accepted_data_types = descriptor.accepted_data_types
        self.required_batch_fields = descriptor.required_batch_fields
        self.evaluation_protocol = None
        self._cfg = cfg
        if descriptor.class_policy.mode == "required":
            self.num_classes = cfg.model.get("num_classes")
        elif descriptor.class_policy.mode == "per_task":
            model_classes = cfg.model.get("num_classes")
            if model_classes is not None:
                self.num_classes = model_classes
        if descriptor.actions.make_evaluator is not None:
            self.make_evaluator = self._make_evaluator
        if descriptor.actions.predict is not None:
            self.predict_action = descriptor.actions.predict
        if descriptor.actions.export is not None:
            self.export_action = descriptor.actions.export

    def _action(self, name: str):
        action = getattr(self.descriptor.actions, name)
        if action is None:
            raise ExtensionError(
                f"扩展任务 {self.descriptor.name!r} 未声明动作 {name}",
                hint="在显式装配前检查动作声明；不得静默回退内置实现",
            )
        return action

    def training_step(self, model, batch, device):
        result = self._action("training_step")(self, model, batch, device)
        if not isinstance(result, Mapping) or "loss" not in result:
            raise ExtensionError(
                f"扩展任务 {self.descriptor.name!r} 的 training_step 必须返回含 loss 的字典",
                hint="例如 {'loss': loss, 'acc': acc}",
            )
        return dict(result)

    def validation_step(self, model, batch, device):
        result = self._action("validation_step")(self, model, batch, device)
        if not isinstance(result, Mapping):
            raise ExtensionError(
                f"扩展任务 {self.descriptor.name!r} 的 validation_step 必须返回字典",
                hint="至少返回 loss；评估时还需返回 {'records': [...]}",
            )
        return dict(result)

    def configure_optimizers(self, model):
        action = self.descriptor.actions.configure_optimizers
        if action is None:
            return super().configure_optimizers(model)
        return action(self, model)

    def build_dataset(self, cfg, split: str):
        return self._action("build_dataset")(self, cfg, split)

    def build_transforms(self, train: bool, image_size: int, mean=None, std=None):
        action = self.descriptor.actions.build_transforms
        if action is None:
            return None
        return action(self, train, image_size, mean=mean, std=std)

    def _make_evaluator(self, protocol):
        return self._action("make_evaluator")(self, protocol)


def _loader_common_kwargs(cfg: Config) -> dict:
    training = cfg.get("training", {}) or {}
    num_workers = int(training.get("num_workers", 0))
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(training.get("pin_memory", False)),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(training.get("persistent_workers", False))
        if training.get("prefetch_factor") is not None:
            kwargs["prefetch_factor"] = int(training.get("prefetch_factor"))
    return kwargs


def _extension_loader(
    dataset,
    *,
    split: str,
    cfg: Config,
    descriptor: TaskDescriptor,
    batch_size: int,
):
    policy = descriptor.sampling_policy
    training = cfg.get("training", {}) or {}
    seed = policy.seed if policy.seed is not None else int(training.get("seed", 0) or 0)
    kwargs = _loader_common_kwargs(cfg)
    train_batch_sampler_factory = getattr(dataset, "train_batch_sampler_factory", None)
    if split == "train" and callable(train_batch_sampler_factory):
        return DataLoader(
            dataset,
            batch_sampler=train_batch_sampler_factory(seed=seed),
            collate_fn=policy.collate_fn,
            **kwargs,
        )
    if policy.batch_sampler_factory is not None:
        batch_sampler = policy.batch_sampler_factory(dataset, split, seed)
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=policy.collate_fn,
            **kwargs,
        )
    if policy.sampler_factory is not None:
        sampler = policy.sampler_factory(dataset, split, seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=policy.drop_last,
            collate_fn=policy.collate_fn,
            **kwargs,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=bool(policy.shuffle and split == "train"),
        drop_last=policy.drop_last,
        collate_fn=policy.collate_fn,
        **kwargs,
    )


def _build_extension_loaders(
    cfg: Config,
    task: _ExtensionTask,
    spans: Sequence[str],
) -> dict[str, DataLoader]:
    batch_size = int((cfg.get("training", {}) or {}).get("batch_size", 1))
    if batch_size < 1:
        raise ConfigError(
            "training.batch_size 必须是正整数",
            hint="扩展任务也使用同一 DataLoader 批量配置；不得用 0 或负值",
        )
    loaders: dict[str, DataLoader] = {}
    for split in spans:
        dataset = task.build_dataset(cfg, split)
        if dataset is None:
            raise ExtensionError(
                f"扩展任务 {task.descriptor.name!r} 的 build_dataset({split!r}) 返回 None",
                hint="build_dataset 必须返回实现 __len__/__getitem__ 的 Dataset",
            )
        try:
            dataset_len = len(dataset)
        except TypeError as exc:
            raise ExtensionError(
                f"扩展任务 {task.descriptor.name!r} 的 build_dataset({split!r}) 返回值缺少 __len__",
                hint="build_dataset 必须返回实现 __len__/__getitem__ 的 Dataset",
            ) from exc
        if dataset_len == 0:
            raise ExtensionError(
                f"扩展任务 {task.descriptor.name!r} 的 {split!r} 数据视图为空",
                hint="训练要求明确且非空的 train/validation 视图；独立复评可只用评价分区，"
                "不得复制训练数据填补",
            )
        loader = _extension_loader(
            dataset,
            split=split,
            cfg=cfg,
            descriptor=task.descriptor,
            batch_size=batch_size,
        )
        if len(loader) == 0:
            raise ExtensionError(
                f"扩展任务 {task.descriptor.name!r} 的 {split!r} 数据视图为空",
                hint="训练要求明确且非空的 train/validation 视图；独立复评可只用评价分区，"
                "不得复制训练数据填补",
            )
        loaders[split] = loader
    return loaders


def _distributed_requested(cfg: Config, devices, strategy) -> bool:
    chosen = (
        strategy
        if strategy is not None
        else (cfg.get("training", {}) or {}).get("strategy", "auto")
    )
    if chosen == "ddp":
        return True
    if chosen == "none":
        # Explicit devices still mean the caller asked for multi-device behavior.
        return bool(devices)
    if devices:
        return True
    if distributed_rank_from_env() is not None:
        return True
    try:
        import torch.distributed as dist

        return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
    except Exception:  # pragma: no cover - defensive
        return False


def _dataset_semantics(dataset: Any) -> Any:
    canonical = getattr(dataset, "canonical", None)
    semantics = getattr(canonical, "data_semantics", None)
    if semantics is None:
        semantics = getattr(dataset, "data_semantics", None)
    return semantics


def _data_fingerprint(dataset: Any) -> str:
    semantics = _dataset_semantics(dataset)
    if semantics is not None:
        fingerprints = getattr(semantics, "fingerprints", None)
        if fingerprints is not None:
            data_fp = getattr(fingerprints, "data", None)
            split_fp = getattr(fingerprints, "splits", None)
            if data_fp:
                return f"data={data_fp};splits={split_fp}"
    for attr in ("data_fingerprint", "fingerprint"):
        value = getattr(dataset, attr, None)
        if isinstance(value, str) and value:
            return value
    return "unreported"


def _model_identifier(cfg: Config, model: Any) -> str:
    model_cfg = (
        (cfg.get("model") or {}).to_dict()
        if hasattr(cfg.get("model"), "to_dict")
        else dict(cfg.get("model") or {})
    )
    digest = hashlib.sha256(
        json.dumps(model_cfg, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return f"{type(model).__name__}:{digest}"


def _preprocessing_identifier(cfg: Config, descriptor: Optional[TaskDescriptor]) -> str:
    data_cfg = (
        (cfg.get("data") or {}).to_dict()
        if hasattr(cfg.get("data"), "to_dict")
        else dict(cfg.get("data") or {})
    )
    image_size = int(data_cfg.get("image_size", 32))
    if descriptor is None:
        from .inference.preprocess import resolve_preprocess_spec_from_config

        spec = resolve_preprocess_spec_from_config(
            cfg.get("task_type"),
            data_cfg,
            image_size=image_size,
            fallback_unknown_task=True,
        )
        if spec is None:
            return "none"
        digest = hashlib.sha256(
            json.dumps(spec.to_dict(), ensure_ascii=False, sort_keys=True, default=str).encode(
                "utf-8"
            )
        ).hexdigest()[:12]
        return f"preprocess:{digest}"
    payload = {
        "image_size": image_size,
        "mean": data_cfg.get("mean"),
        "std": data_cfg.get("std"),
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return f"extension-data:{digest}"


def _plugin_fingerprint(sources: Sequence[Any]) -> str:
    payload = [source.to_dict() for source in sources]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _evaluation_protocol(
    cfg: Config,
    descriptor: Optional[TaskDescriptor],
    *,
    split: str,
    model: Any,
    dataset: Any,
    sources: Sequence[Any],
) -> EvaluationProtocol:
    if _is_builtin_retrieval_descriptor(descriptor):
        context = getattr(dataset, "retrieval_context", None) or {}
        preprocessing = copy.deepcopy(context.get("preprocessing") or {})
        data_context = copy.deepcopy(context.get("data") or {})
        protocol_context = copy.deepcopy(context.get("protocol") or {})
        fingerprints = data_context.get("fingerprints") or {}
        provenance = _retrieval_provenance(cfg, model, dataset)
        return EvaluationProtocol(
            split=str(split),
            model_id=str(provenance["model_id"]),
            preprocessing_id=(
                "retrieval-preprocess:" + str(preprocessing.get("fingerprint") or "missing")
            ),
            data_fingerprint=str(fingerprints.get("dataset") or _data_fingerprint(dataset)),
            plugin_fingerprint=None,
            protocol_id=str(protocol_context.get("id") or f"retrieval:{split}"),
            extra={
                "task_type": "retrieval",
                "mode": context.get("mode"),
                "feature_space": context.get("feature_space"),
                "similarity": context.get("similarity"),
                "recall_at": context.get("recall_at"),
                "preprocessing": preprocessing,
                "data_fingerprints": fingerprints,
                "protocol": protocol_context,
                "provenance": provenance,
                "private_seam": "task.retrieval_seam / report.metadata.private_seam",
            },
        )
    task_name = descriptor.name if descriptor is not None else cfg.get("task_type")
    return EvaluationProtocol(
        split=str(split),
        model_id=_model_identifier(cfg, model),
        preprocessing_id=_preprocessing_identifier(cfg, descriptor),
        data_fingerprint=_data_fingerprint(dataset),
        plugin_fingerprint=_plugin_fingerprint(sources) if sources else None,
        protocol_id=f"s1t-evaluate:{task_name}:{split}",
        extra={"task_type": str(task_name)},
    )


def _required_config_keys(cfg: Config, descriptor: Optional[TaskDescriptor]) -> list[str]:
    task_type = cfg.get("task_type")
    keys = ["task_type", "training.num_epochs"]
    if descriptor is None:
        if task_type != _MULTI_TASK_CLASSIFICATION:
            keys.insert(1, "model.num_classes")
        return keys
    if descriptor.class_policy.mode == "required":
        keys.insert(1, "model.num_classes")
    return keys


def _validate_config_for_run(
    cfg: Config,
    descriptor: Optional[TaskDescriptor],
    *,
    require_supervised: bool = True,
) -> list[str]:
    """Validate config before data/model construction.

    ``require_supervised=False`` is used only by independent evaluation for the
    built-in retrieval descriptor: a headless embedding model is a valid vector
    model for evaluation, while training keeps the default and requires the
    supervised head before any data/model work.
    """
    task_type = cfg.get("task_type")
    builtin_retrieval = _is_builtin_retrieval_descriptor(descriptor)
    if descriptor is None and task_type is not None and task_type not in _TASK_MAPPING:
        # Preserve built-in unknown-task behavior; config cannot authorize a plugin.
        cfg.validate_schema(task_type, allowed_task_types=())
    if builtin_retrieval:
        # Retrieval R1 configuration errors are domain errors and must surface
        # before data/model/checkpoint construction.
        try:
            cfg.validate(_required_config_keys(cfg, descriptor))
            warnings = cfg.validate_schema(task_type, allowed_task_types=(descriptor.name,))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    else:
        cfg.validate(_required_config_keys(cfg, descriptor))
        warnings = cfg.validate_schema(
            task_type,
            allowed_task_types=(descriptor.name,) if descriptor is not None else None,
        )
    if descriptor is not None and descriptor.config_validator is not None:
        if builtin_retrieval and not require_supervised:
            from .training.tasks.retrieval import validate_retrieval_config

            validate_retrieval_config(cfg, require_supervised=False)
        else:
            descriptor.config_validator(cfg)
    return warnings


def _extension_sidecar_payload(
    descriptor: TaskDescriptor, sources: Sequence[Any]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "task": {
            "name": descriptor.name,
            "version": descriptor.version,
            "actions": list(descriptor.actions.names()),
            "class_policy": descriptor.class_policy.mode,
            "batch_policy": descriptor.batch_policy.name,
            "sampling_policy": descriptor.sampling_policy.name,
            "accepted_model_tasks": list(descriptor.accepted_model_tasks),
            "accepted_data_types": list(descriptor.accepted_data_types),
            "required_batch_fields": list(descriptor.required_batch_fields),
            "required_annotations": list(descriptor.required_annotations),
        },
        "plugins": [source.to_dict() for source in sources],
        "scope": (
            "entry file provenance only; imported helper modules and arbitrary Python "
            "side effects are not tracked; this sidecar is not an authorization source"
        ),
    }


def _run_dir_for_checkpoint(checkpoint_path: str) -> Path:
    path = Path(os.path.abspath(os.path.expanduser(checkpoint_path))).resolve()
    for parent in path.parents:
        if parent.name == "checkpoints":
            return parent.parent
    return path.parent


def _validate_extension_resume(
    checkpoint_path: str,
    descriptor: TaskDescriptor,
    sources: Sequence[Any],
) -> None:
    sidecar = _run_dir_for_checkpoint(checkpoint_path) / "extensions.json"
    if not sidecar.is_file():
        raise ExtensionError(
            f"扩展恢复缺少原运行目录的 extensions.json: {sidecar}",
            hint="扩展 checkpoint 不可脱离原运行目录的 extensions.json 恢复；"
            "不从目标 workdir 的同名文件推断来源，也不从 sidecar 自动导入插件。"
            "请显式重新授权 --plugin，并确认所选 checkpoint 来自完整扩展运行。",
        )
    try:
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExtensionError(
            f"扩展恢复的 extensions.json 无法读取: {sidecar}（{exc}）",
            hint="来源记录损坏或不是 JSON；不能用它验证扩展来源",
        ) from exc
    expected = _extension_sidecar_payload(descriptor, sources)
    if saved.get("schema_version") != expected["schema_version"]:
        raise ExtensionError(
            f"扩展恢复的 extensions.json schema_version 不匹配: {sidecar}",
            hint="来源记录版本不一致；重新以当前插件运行并生成新的 checkpoint/sidecar",
        )
    if saved.get("task") != expected["task"] or saved.get("plugins") != expected["plugins"]:
        raise ExtensionError(
            f"扩展恢复来源/版本不匹配: {sidecar}",
            hint="当前显式授权的插件入口、文件指纹、版本、任务/动作声明必须与 "
            "checkpoint 原运行保存的 extensions.json 一致；缺失或不匹配不得读取训练状态。"
            "不支持扩展 checkpoint 脱离配套记录便携恢复。",
        )


def _write_extensions_sidecar(
    work_dir: str, descriptor: TaskDescriptor, sources: Sequence[Any]
) -> str:
    payload = _extension_sidecar_payload(descriptor, sources)
    target = Path(work_dir) / "extensions.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".extensions.json.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return str(target)


def _load_plugin_sources_for_task(
    descriptor: TaskDescriptor, requested_sources: Sequence[Any]
) -> tuple[Any, ...]:
    sources = tuple(_sources_for_task(descriptor.name))
    if not sources:
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 缺少插件来源记录（未通过显式 load_plugins/register_task 注册）",
            hint="通过 --plugin 或 load_plugins 显式授权插件后再运行",
        )
    return sources


def _check_extension_runtime_preconditions(
    *,
    descriptor: Optional[TaskDescriptor],
    cfg: Config,
    devices,
    strategy,
) -> None:
    if descriptor is None:
        return
    if _distributed_requested(cfg, devices, strategy):
        if _is_builtin_retrieval_descriptor(descriptor):
            raise ExtensionError(
                f"内置检索任务 {descriptor.name!r} 不支持 DDP/多设备组合（R1 仅支持单设备）",
                hint="以单设备运行 retrieval；不支持时不得静默回退普通采样或通用 DDP。",
            )
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 不支持 DDP 组合（S1-T 只承诺单设备全量评价）",
            hint="以单设备运行扩展任务；不支持时不得静默回退普通采样或通用 DDP。",
        )


def _safe_load_eval_state(checkpoint: str, *, trusted: bool) -> dict[str, Any]:
    """Load model weights for the new evaluate path.

    Default is ``weights_only=True`` safe mode.  A complete Trainer checkpoint
    (containing training-state metadata or non-tensor state) is rejected unless
    the caller explicitly passes ``trusted=True`` (``--trusted``).
    """
    import torch

    from .errors import CheckpointError
    from .training.checkpoint import strip_wrapper_prefixes

    if not os.path.isfile(checkpoint):
        raise CheckpointError(
            f"checkpoint 不存在: {checkpoint}",
            hint="提供存在的纯 state_dict 或完整 Trainer checkpoint；完整 checkpoint 需显式 --trusted",
        )
    try:
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=not trusted)
    except Exception as exc:  # noqa: BLE001
        if trusted:
            raise CheckpointError(
                f"无法加载 checkpoint: {checkpoint}（{type(exc).__name__}: {exc}）",
                hint="确认文件为 torch.save 产物且未损坏",
            ) from exc
        raise CheckpointError(
            f"以安全模式（weights_only=True）加载 checkpoint 失败: {checkpoint}"
            f"（{type(exc).__name__}: {exc}）",
            hint="完整 Trainer checkpoint 携带非张量训练状态，确认来源可信后请显式加 --trusted；"
            "纯模型 state_dict 可直接安全加载。",
        ) from exc
    if not isinstance(loaded, dict):
        raise CheckpointError(
            f"checkpoint 内容不是字典: {checkpoint}（{type(loaded).__name__}）",
            hint="evaluate 需要纯 state_dict 或含 model_state_dict 的完整 checkpoint",
        )
    if not trusted and any(
        key in loaded
        for key in (
            "optimizer_state_dict",
            "schema_version",
            "history",
            "history_epochs",
            "epoch",
            "global_step",
        )
    ):
        raise CheckpointError(
            f"完整 Trainer checkpoint 需要显式 --trusted: {checkpoint}",
            hint="新 evaluate 默认安全权重读取；完整训练状态请确认来源可信后加 --trusted。",
        )
    state = loaded.get("model_state_dict", loaded)
    if not isinstance(state, dict) or not all(
        isinstance(value, torch.Tensor) for value in state.values()
    ):
        raise CheckpointError(
            f"checkpoint 的模型权重不是纯 state_dict: {checkpoint}",
            hint="使用纯 state_dict 或完整 Trainer checkpoint；完整 checkpoint 需 --trusted",
        )
    return strip_wrapper_prefixes(state)


def _validate_extension_class_policy(
    descriptor: Optional[TaskDescriptor], cfg: Config, model: Any, dataset: Any
) -> None:
    if descriptor is None:
        return
    policy = descriptor.class_policy
    if policy.mode == "required":
        model_classes = getattr(model, "num_classes", None)
        if isinstance(model_classes, bool) or not isinstance(model_classes, int):
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 声明 ClassPolicy.required，但模型没有整型 num_classes",
                hint="为模型提供 num_classes，或修改 class_policy；不得用 0 冒充无类别",
            )
        configured = cfg.model.get("num_classes")
        if configured is not None and int(configured) != int(model_classes):
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 的 model.num_classes={configured} 与模型实际 "
                f"{model_classes} 不一致",
            )
    elif policy.mode == "per_task":
        model_classes = getattr(model, "num_classes", None)
        if not isinstance(model_classes, Mapping) or not model_classes:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 声明 ClassPolicy.per_task，但模型没有 "
                "{任务: 类别数} 映射 num_classes",
                hint="为路由多任务模型提供逐任务 num_classes，或修改 class_policy",
            )


def _is_known_non_extension_task_type(task_type: str) -> bool:
    """Whether a task name was already known to the inference/export task alias matrix.

    The two CLI tools historically accepted more names than the training
    ``TASK_TYPES`` tuple (for example MaskFormer/multi-label/linear-eval aliases
    used by preprocessing).  This helper deliberately asks the shared
    preprocessing/task-alias matrix instead of substituting training task types.
    It does not decide whether a tool can execute the task; infer's narrower
    predictor matrix remains enforced by its existing code path.
    """
    from .errors import InferenceError
    from .inference.preprocess import resolve_preprocess_spec_from_config

    try:
        resolve_preprocess_spec_from_config(
            task_type,
            {},
            image_size=32,
            fallback_unknown_task=False,
        )
    except InferenceError:
        return False
    return True


def _resolve_tool_task(
    task_type: Optional[str],
    *,
    tool: str,
    allow_missing: bool = False,
) -> Optional[TaskDescriptor]:
    """Shared explicit-extension authorization/recognition for infer/export.

    Must be called after configuration parsing + explicit plugin loading and
    before any checkpoint existence/read or model build.  Returns the loaded
    extension descriptor (so the caller can apply its existing action/capability
    checks) or ``None`` for a pre-existing built-in/alias task (or an allowed
    absent task_type).  Unknown names that were not explicitly authorized raise
    a domain error.
    """
    if task_type is None or (isinstance(task_type, str) and not task_type.strip()):
        if allow_missing:
            return None
        raise ConfigError(
            f"{tool} 缺少 task_type",
            hint="在配置中写 task_type，或按工具原有方式显式指定",
        )
    if isinstance(task_type, str):
        if task_type in _BUILTIN_TRUSTED_TASK_NAMES:
            if tool == "export":
                return _get_builtin_descriptor(task_type)
            raise ConfigError(
                f"{tool} 不支持任务类型 {task_type!r}：retrieval 仅接入共享训练/"
                "全量复评与专用检索/导出入口，旧 infer 路径保持不支持",
                hint="检索向量提取/比较/索引/查询使用 tools/retrieval.py；"
                "旧 infer 的支持矩阵不变。",
            )
        descriptor = _get_descriptor(task_type)
        if descriptor is not None:
            return descriptor
        normalized = task_type.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in _BUILTIN_TRUSTED_TASK_NAMES:
            raise ConfigError(
                f"{tool} 不支持任务类型 {task_type!r}：内置受信任务 retrieval 只接受精确名称 "
                "'retrieval'（不参与大小写/空白/连字符别名归一化）",
                hint="使用精确 task_type: retrieval；其它名称不是既有内置/别名任务。",
            )
        if _is_known_non_extension_task_type(task_type):
            return None
    raise ConfigError(
        f"{tool} 不支持任务类型 {task_type!r}：该名称不是既有内置/别名任务，"
        "且未通过显式 --plugin 授权扩展任务",
        hint="内置任务请使用本工具原有支持的类型；外部扩展任务必须先显式传入 "
        "--plugin（配置、数据、checkpoint、extensions.json 不会触发导入）。"
        "此检查发生在 checkpoint 读取与模型构建之前。",
    )


def _legacy_training_resume_from(cfg: Config) -> Optional[str]:
    """Resolve the legacy ``training.resume_from`` fallback for extension runs.

    ``build_trainer`` uses ``resume_from or training.get("resume_from")``; for
    extension runs that implicit fallback must not bypass provenance checks, so
    the effective legacy selection is resolved here and passed explicitly.
    Built-in runs keep the original builder fallback unchanged.
    """
    training = cfg.get("training", {}) or {}
    if "resume_from" not in training:
        return None
    value = training.get("resume_from")
    if value is None:
        return None
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"training.resume_from 必须是非空 checkpoint 路径或 null，当前为 {value!r}",
            hint="扩展任务请使用显式 --resume/resume 参数，或把 training.resume_from 写成有效路径/null；"
            "非法值不会被隐式交给 Trainer 读取",
        )
    return value


# ---------------------------------------------------------------------------
# Public assembly entry points
# ---------------------------------------------------------------------------


def _coerce_config(config: Any, cfg_options=None) -> Config:
    if isinstance(config, Config):
        cfg = config
    elif isinstance(config, (str, os.PathLike)):
        cfg = Config.from_yaml(os.fspath(config))
    elif isinstance(config, Mapping):
        cfg = Config(dict(config))
    else:
        raise ConfigError(
            f"config 必须是路径、Config 或 mapping，实际为 {type(config).__name__}",
            hint="train_from_config(config_path_or_config, ...)",
        )
    if cfg_options:
        cfg.update_from_cli(list(cfg_options))
    return cfg


def _coerce_plugins(plugins: Any) -> tuple[str, ...]:
    if plugins is None:
        return ()
    if isinstance(plugins, str):
        return (plugins,)
    return tuple(str(item) for item in plugins)


def train_from_config(
    config: Any,
    *,
    plugins: Sequence[str] | str = (),
    cfg_options: Optional[Sequence[str]] = None,
    resume: Any = None,
    work_dir: Optional[str] = None,
    devices: Any = None,
    strategy: Optional[str] = None,
    force: bool = False,
    config_path: Optional[str] = None,
) -> dict[str, Any]:
    """Shared train assembly used by ``tools/train.py`` and Python callers.

    Explicit ``plugins`` (or a prior explicit Python ``load_plugins`` call)
    authorize extension descriptors; config/data/checkpoint never trigger an
    import.  Built-in behavior (task mapping, optimizer/callback order,
    AMP/DDP/resume/workdir and checkpoint schema/config_hash) is unchanged.
    """
    cfg = _coerce_config(config, cfg_options)
    requested_plugins = _coerce_plugins(plugins)
    if requested_plugins:
        load_plugins(requested_plugins)
    # This guard is model/task-name agnostic and runs before task resolution,
    # config validation, workdir/checkpoint, data or model preparation.
    _reject_embedding_model_auto_export(cfg)
    task_type = cfg.get("task_type")
    descriptor = _resolve_task_descriptor(task_type)
    external_task = _is_external_task_descriptor(descriptor)
    builtin_retrieval = _is_builtin_retrieval_descriptor(descriptor)
    # 显式授权并识别任务后，先校验任务配置，再检查请求动作能力（同一入口顺序）。
    warnings = _validate_config_for_run(cfg, descriptor, require_supervised=True)
    if external_task:
        _task_capability_error(descriptor, "train")
    elif builtin_retrieval:
        missing_actions = [
            name
            for name in ("training_step", "validation_step", "build_dataset")
            if getattr(descriptor.actions, name) is None
        ]
        if missing_actions:
            raise ExtensionError(
                f"内置检索任务缺少训练所需动作: {missing_actions}",
                hint="框架内置受信描述符必须提供训练/验证/数据动作",
            )
        if cfg.training.get("export_best_onnx", False):
            raise ConfigError(
                "retrieval 训练不支持 training.export_best_onnx；请使用 tools/export.py 的 embed 计划",
                hint="关闭 export_best_onnx；检索向量导出通过 tools/export.py --config ... 显式执行",
            )
    _check_extension_runtime_preconditions(
        descriptor=descriptor, cfg=cfg, devices=devices, strategy=strategy
    )

    resume_cfg = None if force else (resume if resume is not None else cfg.get("resume", False))
    if resume_cfg is True:
        resume_cfg = "auto"
    if external_task and resume_cfg and not descriptor.supports_resume:
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 声明不支持恢复（supports_resume=false）",
            hint="不使用 resume 重新开始，或在插件中显式支持恢复",
        )

    resolved_work_dir = resolve_work_dir(cfg, cli_work_dir=work_dir, resume=resume_cfg)
    resume_path = find_checkpoint(resolved_work_dir, resume_cfg)
    if external_task and resume_path is None:
        # Match build_trainer's legacy fallback precedence, but make it explicit
        # so supports_resume/sidecar checks cannot be bypassed by the builder.
        legacy_resume = _legacy_training_resume_from(cfg)
        if legacy_resume is not None:
            if not descriptor.supports_resume:
                raise ExtensionError(
                    f"扩展任务 {descriptor.name!r} 声明不支持恢复（supports_resume=false）",
                    hint="不使用 resume 重新开始，或在插件中显式支持恢复",
                )
            resume_path = legacy_resume
    extension_sources: tuple[Any, ...] = ()
    extensions_path: Optional[str] = None
    if external_task:
        extension_sources = _load_plugin_sources_for_task(descriptor, ())
        if resume_path is not None:
            _validate_extension_resume(resume_path, descriptor, extension_sources)

    os.makedirs(resolved_work_dir, exist_ok=True)
    if external_task:
        extensions_path = _write_extensions_sidecar(
            resolved_work_dir, descriptor, extension_sources
        )
    dump_config(cfg, os.path.join(resolved_work_dir, "config.resolved.yaml"))

    seed = cfg.training.get("seed", 42)
    set_seed(seed)
    logger = get_logger(
        "dvisionix.train", level="info", log_dir=os.path.join(resolved_work_dir, "logs")
    )
    logger.info(f"Config: {config_path or '<python>'}")
    logger.info(f"Task: {cfg.task_type}, model: {cfg.model.get('type') or cfg.model.get('name')}")
    logger.info(f"Work dir: {resolved_work_dir}")
    if resume_path:
        logger.info(f"Resume from: {resume_path}")
    for warning in warnings:
        logger.warning(warning)

    if descriptor is not None:
        task = _ExtensionTask(descriptor, cfg, builtin=builtin_retrieval)
        loaders = _build_extension_loaders(cfg, task, ("train", "val"))
        train_loader, val_loader = loaders["train"], loaders["val"]
        check_task_data(task, train_loader.dataset)
    else:
        task = build_task(build_task_cfg(cfg))
        train_loader, val_loader = build_data(cfg, task, work_dir=resolved_work_dir)
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_model(cfg.model.to_dict())
    logger.info(f"Model params: {model.count_parameters():,}")
    if external_task:
        _validate_extension_class_policy(descriptor, cfg, model, train_loader.dataset)
    elif builtin_retrieval:
        from .training.tasks.retrieval import validate_retrieval_model

        validate_retrieval_model(cfg, model, train_loader.dataset)
    validate_aux_strides(model, task)

    pretrained_backbone = resolve_pretrained_backbone(cfg)
    if pretrained_backbone:
        load_backbone(model, pretrained_backbone)
        logger.info(f"Backbone pretrained weights loaded from: {pretrained_backbone}")

    if builtin_retrieval:
        retrieval_runtime = getattr(task, "_retrieval_runtime", None)
        if retrieval_runtime is None:
            retrieval_runtime = {"datasets": {}, "contexts": {}}
            task._retrieval_runtime = retrieval_runtime
        retrieval_runtime["model"] = model
        retrieval_runtime["provenance_provider"] = (
            lambda dataset, _cfg=cfg, _model=model: _retrieval_provenance(_cfg, _model, dataset)
        )

    if descriptor is not None:
        protocol = _evaluation_protocol(
            cfg,
            descriptor,
            split="val",
            model=model,
            dataset=val_loader.dataset,
            sources=extension_sources,
        )
        task.evaluation_protocol = protocol

    trainer = build_trainer(
        cfg,
        task,
        train_loader,
        val_loader,
        work_dir=resolved_work_dir,
        resume_from=resume_path,
        devices=parse_devices(devices),
        strategy=strategy,
    )
    fit_result = trainer.fit(model)

    if cfg.training.get("export_best_onnx", False):
        if builtin_retrieval:
            raise ConfigError(
                "retrieval 训练不支持 training.export_best_onnx；请使用 tools/export.py 的 embed 计划"
            )
        export_best_onnx(cfg, resolved_work_dir, logger=logger)

    return {
        "work_dir": resolved_work_dir,
        "resume_from": resume_path,
        "trainer": trainer,
        "model": model,
        "fit": fit_result,
        "extensions_path": extensions_path,
        "plugin_sources": tuple(source.to_dict() for source in extension_sources),
    }


def _builtin_eval_loader(cfg: Config, task: Any, split: str, work_dir: Optional[str]):
    if split == "val":
        return build_data(cfg, task, work_dir=work_dir)[1]
    data_cfg = cfg.get("data", {}) or {}
    if data_cfg.get("dataset") == "dvx":
        spec_path = data_cfg.get("spec")
        if not spec_path:
            raise ConfigError(
                "data.dataset 为 dvx 时必须提供 data.spec（dvx_dataset.yaml 路径）",
                hint="例如 data.spec: ./data/cls/dvx_dataset.yaml",
            )
        image_size = cfg.data.image_size
        normalization = {}
        if data_cfg.get("mean") is not None or data_cfg.get("std") is not None:
            mean, std = resolve_normalization(data_cfg.get("mean"), data_cfg.get("std"))
            normalization = {"mean": mean, "std": std}
        transforms = build_transforms(task, image_size, train=False, **normalization)
        dataset = DVXDataset(spec_path, split=split, transforms=transforms)
        loader = DataLoader(
            dataset,
            batch_size=int((cfg.get("training", {}) or {}).get("batch_size", 1)),
            shuffle=False,
            collate_fn=getattr(dataset, "collate_fn", None),
            **_loader_common_kwargs(cfg),
        )
        return loader
    raise ConfigError(
        f"内置任务 evaluate 只支持 split='val' 或 DVX 的显式 split，当前 split={split!r}",
        hint="使用 --split val，或为内置 DVX 规格选择其已声明分区",
    )


def evaluate_from_config(
    config: Any,
    checkpoint: str,
    *,
    plugins: Sequence[str] | str = (),
    cfg_options: Optional[Sequence[str]] = None,
    split: str = "val",
    trusted: bool = False,
    work_dir: Optional[str] = None,
    config_path: Optional[str] = None,
) -> EvaluationReport:
    """Shared independent full-dataset evaluation (safe weights by default).

    CLI ``tools/evaluate.py`` forwards here.  Extension tasks build only the
    requested evaluation view/loader (no train view) and use the same
    Evaluator.reset/update/finalize lifecycle as training validation.
    Complete Trainer checkpoints require explicit ``trusted=True``/``--trusted``.
    """
    cfg = _coerce_config(config, cfg_options)
    requested_plugins = _coerce_plugins(plugins)
    if requested_plugins:
        load_plugins(requested_plugins)
    task_type = cfg.get("task_type")
    descriptor = _resolve_task_descriptor(task_type)
    external_task = _is_external_task_descriptor(descriptor)
    builtin_retrieval = _is_builtin_retrieval_descriptor(descriptor)
    # 先校验任务配置，再检查评估动作能力；两者都在数据/模型/checkpoint 之前。
    _validate_config_for_run(cfg, descriptor, require_supervised=False)
    if external_task:
        _task_capability_error(descriptor, "evaluate")
    elif builtin_retrieval:
        if descriptor.actions.make_evaluator is None:
            raise ExtensionError(
                "内置检索任务缺少评估所需动作 make_evaluator",
                hint="内置受信描述符必须提供评估动作",
            )
        if split == "train":
            raise ConfigError(
                "retrieval 独立复评不允许 train 分区",
                hint="显式请求 val（派生 leave-self-out）或 v2 声明的 eval_split（如 test）；"
                "不得把 test 当作缺 val 的回退",
            )
    if descriptor is not None and _distributed_requested(cfg, None, None):
        if builtin_retrieval:
            raise ExtensionError(
                f"内置检索任务 {descriptor.name!r} 的独立 evaluate 仅支持单设备",
                hint="R1 仅支持单设备复评；不得静默使用通用 DDP。",
            )
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 的独立 evaluate 仅支持单设备",
            hint="S1-T 不承诺扩展 DDP；请用单设备复评。",
        )

    extension_sources: tuple[Any, ...] = ()
    if external_task:
        extension_sources = _load_plugin_sources_for_task(descriptor, ())
    if descriptor is not None:
        task = _ExtensionTask(descriptor, cfg, builtin=builtin_retrieval)
        eval_loader = _build_extension_loaders(cfg, task, (split,))[split]
        check_task_data(task, eval_loader.dataset)
    else:
        task = build_task(build_task_cfg(cfg))
        eval_loader = _builtin_eval_loader(cfg, task, split, work_dir)

    model = build_model(cfg.model.to_dict())
    if descriptor is not None:
        _validate_extension_class_policy(descriptor, cfg, model, eval_loader.dataset)
    state = _safe_load_eval_state(checkpoint, trusted=trusted)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        from .errors import CheckpointError

        raise CheckpointError(
            f"checkpoint 与模型结构不匹配: {checkpoint}（{type(exc).__name__}: {exc}）",
            hint="确认 --config 的 model 段与训练时一致",
        ) from exc

    if builtin_retrieval:
        retrieval_runtime = getattr(task, "_retrieval_runtime", None)
        if retrieval_runtime is None:
            retrieval_runtime = {"datasets": {}, "contexts": {}}
            task._retrieval_runtime = retrieval_runtime
        retrieval_runtime["model"] = model
        retrieval_runtime["provenance_provider"] = (
            lambda dataset, _cfg=cfg, _model=model: _retrieval_provenance(_cfg, _model, dataset)
        )

    protocol = _evaluation_protocol(
        cfg,
        descriptor,
        split=split,
        model=model,
        dataset=eval_loader.dataset,
        sources=extension_sources,
    )
    if descriptor is not None:
        task.evaluation_protocol = protocol

    evaluate_logger = TrainingLogger(
        "dvisionix.evaluate",
        log_dir=os.path.join(work_dir, "logs") if work_dir else None,
        console=False,
    )
    trainer = build_trainer(
        cfg,
        task,
        train_loader=None,
        val_loader=eval_loader,
        work_dir=work_dir,
        resume_from=None,
        devices=None,
        strategy="none",
        logger=evaluate_logger,
    )
    report = trainer.evaluate(model, eval_loader, protocol=protocol)
    if not isinstance(report, EvaluationReport):
        raise ExtensionError(
            "内部错误：Trainer.evaluate 未返回 EvaluationReport",
            hint="检查 Trainer.evaluate 的扩展报告路径",
        )
    return report


__all__ = [
    "build_data",
    "build_synthetic_dataset",
    "build_task_cfg",
    "build_transforms",
    "evaluate_from_config",
    "export_best_onnx",
    "parse_devices",
    "resolve_pretrained_backbone",
    "train_from_config",
    "validate_aux_strides",
]
