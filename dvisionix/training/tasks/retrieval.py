# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 内置受信 retrieval 任务：配置校验/只读身份视图/监督训练/私有记录接缝。
"""Trusted built-in retrieval task (S1-R R1 + R2).

This module is resolved lazily by the framework's built-in task factory; importing
it does **not** register anything in ``TASKS``/``_TASKS`` and never loads an
external plugin.  The descriptor uses the same S1-T actions/assembly/Trainer but
has its own built-in source and does not read or write ``extensions.json``.

R2 adds the optional ``identity_batch`` training sampler and
``supervised``/``metric``/``joint`` objectives.  Training labels still come
exclusively from the train split's sorted ``(namespace, identity)`` keys;
validation and test identities are never added to the head and never receive a
fake CE term.  R1 evaluation/calibration/index/export semantics remain
unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ...data import DVXDataset
from ...data.spec.v2 import build_v2_dataset
from ...data.transforms import resolve_normalization
from ...errors import ConfigError, DatasetSpecError, ExtensionError
from ...extensions import (
    BatchPolicy,
    ClassPolicy,
    EvaluationProtocol,
    EvaluationReport,
    Evaluator,
    SamplingPolicy,
    TaskActions,
    TaskDescriptor,
)
from ...metrics.retrieval import rank_gallery, ranking_metrics, verification_metrics

#: Derived validation protocol for the val split (never splices train/test).
VAL_LEAVE_SELF_OUT_PROTOCOL = "all-val-leave-self-out/v1"
#: Fixed Query/Gallery protocol source read from v2 for the declared eval split.
V2_FIXED_QUERY_GALLERY_PROTOCOL = "v2-fixed-query-gallery/v1"

_RETRIEVAL_TASK_KEYS = {
    "feature_space",
    "similarity",
    "recall_at",
    "threshold",
    "objective",
    "sampler",
    "far",
    "calibration_spec",
    "calibration_split",
}
_OBJECTIVE_TYPES = ("supervised", "metric", "joint")
_RETRIEVAL_DATA_KEYS = {"dataset", "spec", "image_size", "mean", "std", "root"}


def _plain_config(config: Any) -> Dict[str, Any]:
    if hasattr(config, "to_dict"):
        data = config.to_dict()
    elif isinstance(config, Mapping):
        data = dict(config)
    else:
        raise ConfigError(f"retrieval 配置必须是映射（当前 {type(config).__name__}）")
    if not isinstance(data, Mapping):
        raise ConfigError("retrieval 配置转换后不是映射")
    return copy.deepcopy(dict(data))


def _section(raw: Mapping[str, Any], key: str) -> Dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(
            f"retrieval 配置缺少 {key} 段或该段不是映射（当前 {type(value).__name__}）",
            hint=f"请提供 {key}: {{...}}",
        )
    return dict(value)


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{path} 必须是正整数（当前 {value!r}）")
    return int(value)


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} 必须是有限数值（当前 {value!r}）")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{path} 必须是有限数值（当前 {value!r}）")
    return number


def _normalize_recall_at(value: Any) -> Tuple[int, ...]:
    if value is None:
        return (1, 5)
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(
            "task.recall_at 必须是非空正整数列表",
            hint="例如 recall_at: [1, 5]",
        )
    result_list: List[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ConfigError(
                f"task.recall_at 只能包含正整数（当前 {item!r}）",
                hint="K 必须 >=1；不重复、不写 0",
            )
        result_list.append(int(item))
    if len(set(result_list)) != len(result_list):
        raise ConfigError(
            f"task.recall_at 不能重复（当前 {value!r}）",
            hint="K 列表必须唯一",
        )
    return tuple(sorted(result_list))


def _parse_objective(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate ``task.objective`` and return normalized objective settings."""
    explicit = "objective" in task and task.get("objective") is not None
    objective_type = "supervised"
    margin: Optional[float] = None
    metric_weight: Optional[float] = None
    if explicit:
        raw = task.get("objective")
        if not isinstance(raw, Mapping):
            raise ConfigError(
                "task.objective 必须是 {type: supervised|metric|joint} 映射"
                f"（当前 {type(raw).__name__}）",
                hint="例如 task.objective: {type: metric, margin: 0.2}",
            )
        if "type" not in raw:
            raise ConfigError(
                "task.objective 缺少 type",
                hint="type 必须是 supervised / metric / joint 之一",
            )
        objective_type = raw.get("type")
        if objective_type not in _OBJECTIVE_TYPES:
            raise ConfigError(
                f"task.objective.type={objective_type!r} 不受支持；只支持 supervised/metric/joint",
                hint="默认 supervised；metric 为 batch-hard 度量学习；joint 为 CE+加权度量损失",
            )
        allowed = {
            "supervised": {"type"},
            "metric": {"type", "margin"},
            "joint": {"type", "margin", "metric_weight"},
        }[objective_type]
        extra = sorted(str(key) for key in raw if key not in allowed)
        if extra:
            raise ConfigError(
                f"task.objective ({objective_type}) 包含不适用/未知字段: {extra}",
                hint=f"{objective_type} 可用字段: {sorted(allowed)}",
            )
        if objective_type in ("metric", "joint"):
            if "margin" in raw:
                margin = _finite_number(raw.get("margin"), "task.objective.margin")
                if margin < 0.0 or margin > 2.0:
                    raise ConfigError(
                        f"task.objective.margin 必须在 [0, 2] 内（当前 {margin}）",
                        hint="margin 是 1-cos 距离间隔，默认 0.2",
                    )
            else:
                margin = 0.2
        if objective_type == "joint":
            if "metric_weight" in raw:
                metric_weight = _finite_number(
                    raw.get("metric_weight"), "task.objective.metric_weight"
                )
                if metric_weight <= 0.0:
                    raise ConfigError(
                        f"task.objective.metric_weight 必须 > 0（当前 {metric_weight}）",
                        hint="joint 总损失 = CE + metric_weight * batch-hard metric loss",
                    )
            else:
                metric_weight = 1.0
    return {
        "type": objective_type,
        "margin": margin,
        "metric_weight": metric_weight,
        "explicit": explicit,
    }


def _parse_sampler(task: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Validate optional ``task.sampler`` (R2 identity_batch)."""
    if "sampler" not in task or task.get("sampler") is None:
        return None
    raw = task.get("sampler")
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"task.sampler 必须是映射或 null（当前 {type(raw).__name__}）",
            hint="R2 仅支持 {type: identity_batch, identities_per_batch: P, samples_per_identity: K}",
        )
    unknown = sorted(
        str(key)
        for key in raw
        if key not in ("type", "identities_per_batch", "samples_per_identity")
    )
    if unknown:
        raise ConfigError(
            f"task.sampler 包含不支持的键: {unknown}",
            hint="identity_batch 只接受 type/identities_per_batch/samples_per_identity",
        )
    if raw.get("type") != "identity_batch":
        raise ConfigError(
            f"task.sampler.type={raw.get('type')!r} 不受支持；R2 只支持 identity_batch",
            hint="固定 P×K：identities_per_batch 与 samples_per_identity 均 >= 2",
        )
    parsed = {}
    for field in ("identities_per_batch", "samples_per_identity"):
        if field not in raw:
            raise ConfigError(
                f"task.sampler 缺少 {field}",
                hint="identity_batch 需要显式 identities_per_batch 与 samples_per_identity",
            )
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ConfigError(
                f"task.sampler.{field} 必须是 >= 2 的整数（当前 {value!r}）",
                hint="固定 P×K 批次，不静默复制样本或普通采样回退",
            )
        parsed[field] = int(value)
    return {"type": "identity_batch", **parsed}


def build_preprocessing_spec(
    image_size: int, mean: Sequence[float], std: Sequence[float]
) -> Dict[str, Any]:
    """Complete deterministic preprocessing descriptor shared by R1 train/eval.

    The transform is fixed: decode RGB, stretch-resize directly to
    ``image_size x image_size`` with ``cv2.INTER_LINEAR`` (no crop/pad/augment),
    scale to [0, 1], normalize by the configured RGB mean/std, emit float32 CHW.
    """
    descriptor = {
        "schema_version": "s1r-preprocess-v1",
        "decode": {
            "library": "cv2",
            "op": "imread",
            "flags": "IMREAD_COLOR",
            "bgr_to_rgb": True,
        },
        "color": "RGB",
        "resize": {
            "height": int(image_size),
            "width": int(image_size),
            "op": "cv2.resize",
            "interpolation": "INTER_LINEAR",
            "interpolation_code": int(cv2.INTER_LINEAR),
            "aspect_ratio": "stretch",
            "antialias": False,
        },
        "crop": None,
        "pad": None,
        "normalization": {
            "scale": "1/255",
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "formula": "(pixel/255 - mean) / std",
            "dtype": "float32",
        },
        "layout": "CHW",
        "output_dtype": "float32",
        "augmentation": None,
    }
    canonical = json.dumps(descriptor, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {"descriptor": descriptor, "fingerprint": fingerprint}


def _retrieval_options(config: Any, *, require_supervised: bool = True) -> Dict[str, Any]:
    """Validate the retrieval config and return normalized options.

    This is pure config validation (no dataset/model/checkpoint access) and is
    invoked by the trusted descriptor before data/model construction.
    """
    raw = _plain_config(config)
    task_type = raw.get("task_type")
    if task_type != "retrieval":
        raise ConfigError(f"retrieval 配置的 task_type 必须为 'retrieval'（当前 {task_type!r}）")

    task = _section(raw, "task")
    unknown_task = sorted(key for key in task if key not in _RETRIEVAL_TASK_KEYS)
    if unknown_task:
        raise ConfigError(
            f"task 段包含 retrieval 不支持的键: {unknown_task}",
            hint=f"允许的 task 键: {sorted(_RETRIEVAL_TASK_KEYS)}",
        )
    objective = _parse_objective(task)
    sampler = _parse_sampler(task)

    feature_space = task.get("feature_space")
    if not isinstance(feature_space, str) or not feature_space.strip():
        raise ConfigError(
            "task.feature_space 必须是非空语义名称",
            hint="例如 feature_space: coil20_embedding_v1",
        )
    similarity = task.get("similarity")
    if similarity != "cosine":
        raise ConfigError(
            f"task.similarity={similarity!r} 不受支持；余弦检索固定 similarity: cosine",
            hint="模型固定 L2 归一化，距离规则固定 cosine",
        )
    recall_at = _normalize_recall_at(task.get("recall_at"))
    threshold = None
    if task.get("threshold") is not None:
        threshold = _finite_number(task.get("threshold"), "task.threshold")
    far = None
    if task.get("far") is not None:
        far = _finite_number(task.get("far"), "task.far")
        if far < 0.0 or far > 1.0:
            raise ConfigError(
                f"task.far 必须在 [0, 1] 内（当前 {task.get('far')!r}）",
                hint="far 是目标误报率；不写则只计算 ROC-AUC，不计算 TAR@FAR",
            )
    calibration_spec = task.get("calibration_spec")
    calibration_split = task.get("calibration_split")
    if calibration_spec is not None:
        if not isinstance(calibration_spec, str) or not calibration_spec.strip():
            raise ConfigError("task.calibration_spec 必须是非空 v2 spec 路径")
    if calibration_split is not None:
        if not isinstance(calibration_split, str) or not calibration_split.strip():
            raise ConfigError("task.calibration_split 必须是非空分区名（train/val/test）")
        if calibration_split not in ("train", "val", "test"):
            raise ConfigError(
                f"task.calibration_split={calibration_split!r} 非法（仅支持 train/val/test）",
                hint="校准 spec 的切分名必须属于 v2 允许的三个分区",
            )
    if (calibration_spec is None) != (calibration_split is None):
        raise ConfigError(
            "task.calibration_spec 与 task.calibration_split 必须同时提供或同时省略",
            hint="校准材料指向独立 v2 spec 的一个显式分区",
        )

    model = _section(raw, "model")
    selector = model.get("type")
    if selector is None:
        selector = model.get("_name_")
    if selector not in ("embedding_model", "EmbeddingModel"):
        raise ConfigError(
            f"retrieval 需要 model.type: embedding_model（当前 {selector!r}）",
            hint="使用 backbone/pooling/projection/normalize 组成的 embedding_model",
        )
    head = model.get("head")
    head_cfg: Optional[Dict[str, Any]] = None
    objective_type = objective["type"]
    objective_explicit = bool(objective["explicit"])
    if head is None:
        if objective_type == "supervised" and require_supervised:
            raise ConfigError(
                "retrieval 监督训练必须在 model.head 显式配置训练分类头",
                hint="例如 head: {type: cls_head, num_classes: N}；train 身份数必须与 N 一致",
            )
        if objective_type in ("supervised", "joint") and (
            objective_explicit or require_supervised or objective_type == "joint"
        ):
            raise ConfigError(
                f"无 head 的向量模型（headless）不能使用 objective={objective_type!r}",
                hint="task.objective: metric 可无 head；supervised/joint 需要 model.head/num_classes；"
                "默认无显式 objective 的 headless 仅用于 R1 兼容的复评/提取/导出",
            )
        if model.get("num_classes") is not None:
            raise ConfigError(
                "model.num_classes 需要同时提供 model.head",
                hint="无 head 的向量模型不要写 num_classes",
            )
        expected_num_classes = None
    else:
        if not isinstance(head, Mapping):
            raise ConfigError(
                "model.head 必须是配置字典",
                hint="例如 head: {type: cls_head, num_classes: N}",
            )
        head_cfg = dict(head)
        if "type" not in head_cfg:
            raise ConfigError(
                "model.head 必须显式写 type",
                hint="例如 {type: cls_head, num_classes: N}",
            )
        top_classes = model.get("num_classes")
        head_classes = head_cfg.get("num_classes")
        if top_classes is not None:
            top_classes = _positive_int(top_classes, "model.num_classes")
        if head_classes is not None:
            head_classes = _positive_int(head_classes, "model.head.num_classes")
        if top_classes is None and head_classes is None:
            raise ConfigError(
                "retrieval 监督训练必须显式提供类别数（model.num_classes 或 head.num_classes）",
                hint="不得用 0 或伪造类别数代表无类别",
            )
        if top_classes is not None and head_classes is not None and top_classes != head_classes:
            raise ConfigError(
                f"model.num_classes={top_classes} 与 model.head.num_classes={head_classes} 不一致"
            )
        expected_num_classes = top_classes if top_classes is not None else head_classes
        assert expected_num_classes is not None

    data = _section(raw, "data")
    unknown_data = sorted(key for key in data if key not in _RETRIEVAL_DATA_KEYS)
    if unknown_data:
        raise ConfigError(
            f"retrieval data 段只支持 {sorted(_RETRIEVAL_DATA_KEYS)}；收到未知/不支持键: {unknown_data}",
            hint="R1 使用 data.dataset: dvx、data.spec、显式 data.image_size 与 data.mean/std",
        )
    if data.get("dataset") != "dvx":
        raise ConfigError(
            f"retrieval 只支持 data.dataset: dvx（当前 {data.get('dataset')!r}）",
            hint="身份数据必须来自只读 DVX v2 规格",
        )
    spec = data.get("spec")
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigError("retrieval 必须显式提供 data.spec（v2 dvx_dataset.yaml 路径）")
    if "image_size" not in data or data.get("image_size") is None:
        raise ConfigError(
            "retrieval 必须显式提供 data.image_size（不继承隐含默认值）",
            hint="尺寸是预处理指纹的一部分，必须由配置显式给出",
        )
    image_size = _positive_int(data.get("image_size"), "data.image_size")
    mean, std = resolve_normalization(data.get("mean"), data.get("std"))
    preprocessing = build_preprocessing_spec(image_size, mean, std)

    training = _section(raw, "training")
    if training.get("export_best_onnx"):
        raise ConfigError(
            "retrieval 训练不支持 training.export_best_onnx；请使用 tools/export.py 的 embed 计划",
            hint="关闭 export_best_onnx；检索向量导出通过 tools/export.py --config ... 显式执行",
        )
    if training.get("amp"):
        raise ConfigError(
            "retrieval 单设备 CPU 不支持 training.amp",
            hint="设置 training.amp: false",
        )
    strategy = training.get("strategy")
    if strategy not in (None, "auto", "none"):
        raise ConfigError(
            f"retrieval 不支持 training.strategy={strategy!r}（仅单设备）",
            hint="strategy 使用 auto/none，且不得配置多设备/devices",
        )
    devices = training.get("devices")
    if devices is not None:
        if isinstance(devices, (str, bytes)) or not isinstance(devices, (list, tuple)):
            raise ConfigError("training.devices 必须是设备列表或 null")
        if devices:
            raise ConfigError(
                "retrieval 仅支持单设备，training.devices 不能非空",
                hint="删除 devices 或设为空/null",
            )

    for key in ("loss", "metrics"):
        if raw.get(key) is not None:
            raise ConfigError(
                f"retrieval 不支持顶层 {key} 配置；检索损失由 task.objective 选择，检索指标由独立评估集成提供",
                hint=f"移除 {key}；R1 配置只使用已批准键",
            )

    return {
        "task": {
            "feature_space": feature_space,
            "similarity": similarity,
            "recall_at": list(recall_at),
            "threshold": threshold,
            "objective": objective_type,
            "far": far,
            "calibration_spec": calibration_spec,
            "calibration_split": calibration_split,
        },
        "objective": copy.deepcopy(objective),
        "sampler": copy.deepcopy(sampler) if sampler is not None else None,
        "feature_space": feature_space,
        "similarity": similarity,
        "recall_at": list(recall_at),
        "threshold": threshold,
        "far": far,
        "calibration_spec": calibration_spec,
        "calibration_split": calibration_split,
        "expected_num_classes": (
            int(expected_num_classes) if expected_num_classes is not None else None
        ),
        "data": {
            "dataset": "dvx",
            "spec": spec,
            "image_size": image_size,
            "mean": tuple(float(v) for v in mean),
            "std": tuple(float(v) for v in std),
        },
        "preprocessing": preprocessing,
        "training": {
            "strategy": strategy,
            "amp": bool(training.get("amp", False)),
            "export_best_onnx": bool(training.get("export_best_onnx", False)),
        },
    }


def validate_retrieval_config(config: Any, *, require_supervised: bool = True) -> None:
    """Descriptor ``config_validator`` (raises domain ConfigError before data/model)."""
    _retrieval_options(config, require_supervised=require_supervised)


def validate_retrieval_model(config: Any, model: Any, train_dataset: Any) -> None:
    """Verify the model hooks/head dimensions required by the selected objective."""
    options = _retrieval_options(config)
    objective_type = options["objective"]["type"]
    if objective_type == "metric":
        if not hasattr(model, "embed"):
            raise ConfigError(
                "retrieval metric 训练模型必须提供 EmbeddingModel 的 embed 接口",
                hint="metric 可在无 head 的向量模型上训练；不需要 head/num_classes",
            )
        return
    train_count = getattr(train_dataset, "identity_count", None)
    if isinstance(train_count, bool) or not isinstance(train_count, int) or train_count < 1:
        raise ExtensionError(
            "retrieval 训练数据缺少稳定的 train 身份计数",
            hint="训练集必须从 train split 的 (namespace,id) 构建身份映射",
        )
    expected_raw = options["expected_num_classes"]
    if expected_raw is None:
        raise ConfigError(
            f"retrieval objective={objective_type} 训练需要显式 head/num_classes",
            hint="为 model 配置 head 与类别数；metric 才允许无 head",
        )
    expected = int(expected_raw)
    if train_count != expected:
        raise ConfigError(
            "监督训练头维度与 train 身份数不一致："
            f"配置/head 类别数={expected}，train 唯一身份数={train_count}",
            hint="按 train 的 (namespace,id) 唯一身份数修正 model.num_classes/head.num_classes；"
            "val/test 未见身份不得加入训练头",
        )
    if not hasattr(model, "forward_with_head") or not hasattr(model, "embed"):
        raise ConfigError(
            "retrieval 训练模型必须提供 EmbeddingModel 的 embed/forward_with_head 接口",
            hint="model.type 使用 embedding_model",
        )
    head = getattr(model, "head", None)
    if head is None:
        raise ConfigError(
            "retrieval 监督训练模型缺少训练头",
            hint="模型需配置 head/num_classes；无 head 仅作为向量模型，不是 supervised train",
        )
    actual = getattr(head, "num_classes", None)
    if isinstance(actual, bool) or not isinstance(actual, int) or actual < 1:
        raise ConfigError(
            "retrieval 训练头没有可核对的整型 num_classes",
            hint="使用显式声明类别维度的监督头",
        )
    if actual != train_count or actual != expected:
        raise ConfigError(
            "retrieval 训练头实际维度与 train 身份数不一致："
            f"head={actual}, train唯一身份数={train_count}, 配置类别数={expected}",
            hint="训练头只用于 train 身份监督；维度必须相等，val/test 未见身份不得加入",
        )


class _RetrievalImageTransform:
    """Deterministic RGB/CHW preprocessing matching ``build_preprocessing_spec``."""

    def __init__(self, image_size: int, mean: Sequence[float], std: Sequence[float]) -> None:
        self.image_size = int(image_size)
        self.mean = np.asarray([float(v) for v in mean], dtype=np.float32)
        self.std = np.asarray([float(v) for v in std], dtype=np.float32)

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        image = sample.get("image")
        if not isinstance(image, np.ndarray):
            raise TypeError(f"retrieval transform 需要 numpy 图像，实际 {type(image).__name__}")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"retrieval 预处理需要 RGB 3 通道图像，实际 shape={tuple(image.shape)}"
            )
        resized = cv2.resize(
            image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
        )
        arr = resized.astype(np.float32) / np.float32(255.0)
        arr = (arr - self.mean) / self.std
        tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return {"image": tensor}


def _identity_dict(record: Any) -> Optional[Dict[str, str]]:
    identity = getattr(record, "identity", None)
    if identity is None:
        return None
    return {"namespace": str(identity.namespace), "id": str(identity.id)}


def _identity_key(identity: Mapping[str, str]) -> Tuple[str, str]:
    return (str(identity["namespace"]), str(identity["id"]))


def _data_fingerprint_context(canonical: Any) -> Dict[str, Any]:
    return {
        "fingerprints": dict(canonical.fingerprints.to_dict()),
        "sample_ids": list(canonical.sample_ids),
        "media_hashes": {
            sample_id: canonical.media_hashes.get(sample_id) for sample_id in canonical.sample_ids
        },
        "relations": [relation.to_dict() for relation in canonical.relations],
    }


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Deterministic cosine similarity used by evaluation, pipeline and index."""
    if len(left) != len(right):
        raise ConfigError(f"余弦相似度要求向量维度一致（left={len(left)}, right={len(right)}）")
    dot = math.fsum(float(a) * float(b) for a, b in zip(left, right))
    norm_left = math.sqrt(math.fsum(float(a) * float(a) for a in left))
    norm_right = math.sqrt(math.fsum(float(b) * float(b) for b in right))
    if not (math.isfinite(dot) and math.isfinite(norm_left) and math.isfinite(norm_right)):
        raise ConfigError("余弦相似度输入含非有限值")
    if norm_left <= 0.0 or norm_right <= 0.0:
        raise ConfigError("余弦相似度不接受零向量（无法定义方向）")
    value = dot / (norm_left * norm_right)
    return max(-1.0, min(1.0, value))


def _load_calibration(
    primary_canonical: Any, options: Mapping[str, Any]
) -> Optional[Dict[str, Any]]:
    """Load and validate the independent calibration v2 spec/split.

    Validation is read-only and checks identity + media-content disjointness
    against every primary record (train/val/test), not only the requested split.
    """
    spec_path = options.get("calibration_spec")
    split = options.get("calibration_split")
    if spec_path is None:
        return None
    if not isinstance(spec_path, str) or not isinstance(split, str):
        raise ConfigError("校准 spec/split 配置不完整")
    try:
        calibration = build_v2_dataset(spec_path)
    except (OSError, DatasetSpecError) as exc:
        raise ConfigError(f"无法加载校准 v2 spec: {spec_path}（{exc}）") from exc
    if split not in calibration.splits:
        raise ConfigError(
            f"校准数据没有声明分区 {split!r}（已声明: {sorted(calibration.splits)}）",
            hint="task.calibration_split 必须是校准 spec 的显式分区",
        )
    split_ids = list(calibration.splits[split])
    if not split_ids:
        raise ConfigError(f"校准分区 {split!r} 为空，无法提供独立校准材料")
    by_id = {record.sample_id: record for record in calibration.records}
    cal_records = [by_id[sample_id] for sample_id in split_ids]
    primary_ids = {record.sample_id for record in primary_canonical.records}
    primary_identities = {
        _identity_key(_identity_dict(record))
        for record in primary_canonical.records
        if _identity_dict(record) is not None
    }
    primary_media = {primary_canonical.media_hashes.get(sample_id) for sample_id in primary_ids}
    if any(not isinstance(value, str) or not value for value in primary_media):
        raise ConfigError(
            "训练/验证/测试数据存在缺失媒体内容哈希的样本，无法证明与校准集内容不重叠"
        )
    cal_identities = {
        _identity_key(_identity_dict(record))
        for record in cal_records
        if _identity_dict(record) is not None
    }
    cal_media = {calibration.media_hashes.get(sample_id) for sample_id in split_ids}
    if any(not isinstance(value, str) or not value for value in cal_media):
        raise ConfigError("校准分区存在缺失媒体内容哈希的样本，无法证明内容不重叠")
    identity_overlap = sorted(primary_identities & cal_identities)
    media_overlap = sorted(primary_media & cal_media)
    if identity_overlap:
        raise ConfigError(
            f"校准集与训练/验证/测试身份重叠: {identity_overlap}",
            hint="校准身份必须与主数据集全部身份互斥；不得用 train/val/test 反向校准",
        )
    if media_overlap:
        raise ConfigError(
            f"校准集与训练/验证/测试媒体内容重叠: {media_overlap[:5]}"
            f"（共 {len(media_overlap)} 个哈希）",
            hint="校准媒体内容必须与主数据集全部内容互斥（含重复字节不同 ID）",
        )
    calibration_protocol = getattr(calibration, "retrieval", None)
    relations_enabled = bool(
        calibration_protocol is not None and calibration_protocol.pair_relations
    )
    pair_counts = {"positive_pair": 0, "negative_pair": 0, "ignore_pair": 0}
    unresolved = 0
    if relations_enabled:
        cal_id_set = set(split_ids)
        for relation in calibration.relations:
            if relation.left in cal_id_set and relation.right in cal_id_set:
                pair_counts[relation.kind] += 1
            else:
                unresolved += 1
    return {
        "canonical": calibration,
        "records": cal_records,
        "metadata": {
            "spec": str(spec_path),
            "split": split,
            "sample_ids": sorted(split_ids),
            "sample_count": len(split_ids),
            "fingerprints": calibration.fingerprints.to_dict(),
            "identity_overlap": [],
            "media_overlap": [],
            "pair_relations": relations_enabled,
            "pair_relations_source": (
                "protocols.retrieval.pair_relations"
                if calibration_protocol is not None
                else "missing_protocol"
            ),
            "pair_counts": pair_counts,
            "unresolved_relation_pairs": unresolved,
            "relation_types": list(calibration.spec.relation_types),
            "verification_unavailable_reason": (
                None
                if relations_enabled
                else "calibration spec protocols.retrieval.pair_relations is missing or false; "
                "explicit relations are not used for calibration verification pairs"
            ),
        },
    }


def _pair_relations_enabled(context: Mapping[str, Any]) -> bool:
    """Whether this evaluation context permits explicit source relations."""
    protocol = context.get("protocol")
    if isinstance(protocol, Mapping) and "pair_relations" in protocol:
        return bool(protocol["pair_relations"])
    # Only hand-built internal contexts may carry the switch at top level;
    # persisted v2 protocol contexts always use protocols.retrieval.pair_relations.
    return bool(context.get("pair_relations", False))


def _build_retrieval_ranking_inputs(
    records: Sequence[Mapping[str, Any]], context: Mapping[str, Any]
) -> Dict[str, Any]:
    """Single candidate/positive-selection helper for R candidate metrics.

    - candidate set = declared gallery - self - ignore_pair neighbours;
      ``negative_pair`` stays a rankable candidate;
    - positives = same identity (self excluded) + positive_pair additions -
      negative_pair/ignore_pair removals, restricted to candidates;
    - queries without identity stay uncomputable (relations never reclassify them);
    - D/derived protocol summaries are only carried for comparison, never overwritten.
    """
    protocol = context.get("protocol") or {}
    query_ids = list(protocol.get("query_ids") or [])
    gallery_ids = list(protocol.get("gallery_ids") or [])
    by_id = {str(item["sample_id"]): item for item in records}
    missing = sorted({sample_id for sample_id in query_ids + gallery_ids if sample_id not in by_id})
    if missing:
        raise ExtensionError(
            f"retrieval 评估记录缺少协议声明的样本: {missing}",
            hint="评估必须遍历声明的 Query/Gallery 全集",
        )
    query_set = set(query_ids)
    gallery_set = set(gallery_ids)
    identity_by_id = {
        sample_id: (_identity_key(item["identity"]) if item.get("identity") is not None else None)
        for sample_id, item in by_id.items()
    }
    relations_enabled = _pair_relations_enabled(context)
    relations = (
        list((context.get("data") or {}).get("relations") or []) if relations_enabled else []
    )
    positives: Dict[str, set] = {}
    for query_id in query_ids:
        identity = identity_by_id.get(query_id)
        if identity is None:
            positives[query_id] = set()
            continue
        positives[query_id] = {
            gallery_id
            for gallery_id in gallery_ids
            if gallery_id != query_id and identity_by_id.get(gallery_id) == identity
        }
    ignored: Dict[str, set] = {query_id: set() for query_id in query_ids}
    applicable = {"positive_pair": 0, "negative_pair": 0, "ignore_pair": 0}
    for relation in relations:
        kind = str(relation.get("kind") or relation.get("type"))
        left, right = str(relation.get("left")), str(relation.get("right"))
        for query_id, other in ((left, right), (right, left)):
            if query_id not in query_set or other not in gallery_set:
                continue
            applicable[kind] = applicable.get(kind, 0) + 1
            if kind == "ignore_pair":
                ignored[query_id].add(other)
            if identity_by_id.get(query_id) is None:
                continue
            if kind == "positive_pair":
                positives[query_id].add(other)
            elif kind in ("negative_pair", "ignore_pair"):
                positives[query_id].discard(other)
    computable = sorted(
        query_id for query_id in query_ids if identity_by_id.get(query_id) is not None
    )
    candidate_sets: Dict[str, set] = {}
    for query_id in query_ids:
        candidates = set(gallery_set)
        if query_id in gallery_set:
            candidates.discard(query_id)
        candidates -= ignored[query_id]
        candidate_sets[query_id] = candidates
        positives[query_id] &= candidates
    selection = {
        "declared_query_count": len(query_ids),
        "declared_gallery_count": len(gallery_ids),
        "computable_query_count": len(computable),
        "uncomputable_query_count": len(query_ids) - len(computable),
        "self_excluded_count": sum(1 for query_id in query_ids if query_id in gallery_set),
        "ignore_excluded_entries": sum(len(ignored[q] & gallery_set) for q in query_ids),
        "candidate_count_total": sum(len(candidate_sets[q]) for q in query_ids),
        "positive_query_count": sum(1 for q in computable if positives[q]),
        "no_positive_query_count": sum(1 for q in computable if not positives[q]),
        "relation_applicable": applicable,
    }
    return {
        "query_ids": query_ids,
        "gallery_ids": gallery_ids,
        "computable_queries": computable,
        "excluded_by_query": {q: sorted(ignored[q] & gallery_set) for q in query_ids},
        "positives_by_query": {q: sorted(positives[q]) for q in query_ids},
        "candidate_sets": {q: sorted(candidate_sets[q]) for q in query_ids},
        "selection": selection,
    }


def _val_derived_report(records: Sequence[Any]) -> Dict[str, Any]:
    """Read-only identity report for the derived val leave-self-out protocol.

    This is the base identity/self-exclusion accounting only; relation-based
    ignore/negative candidate corrections belong to the shared evaluation
    pipeline (and are reported separately there).
    """
    by_id = {record.sample_id: _identity_dict(record) for record in records}
    gallery_ids = sorted(by_id)
    computable = sorted(sample_id for sample_id, identity in by_id.items() if identity is not None)
    uncomputable = sorted(sample_id for sample_id, identity in by_id.items() if identity is None)
    no_positive: List[str] = []
    for query_id in computable:
        identity = by_id[query_id]
        assert identity is not None
        positives = [
            gallery_id
            for gallery_id in gallery_ids
            if gallery_id != query_id and by_id[gallery_id] == identity
        ]
        if not positives:
            no_positive.append(query_id)
    return {
        "protocol": VAL_LEAVE_SELF_OUT_PROTOCOL,
        "positive_rule": "same_identity",
        "exclude_self": True,
        "eval_split": "val",
        "query_count": len(gallery_ids),
        "gallery_count": len(gallery_ids),
        "effective_query_count": len(computable),
        "uncomputable_query_count": len(uncomputable),
        "positive_query_count": len(computable) - len(no_positive),
        "no_positive_count": len(no_positive),
        "effective_query_ids": computable,
        "uncomputable_query_ids": uncomputable,
        "no_positive_query_ids": sorted(no_positive),
        "denominator": {
            "declared_queries": len(gallery_ids),
            "uncomputable_excluded": len(uncomputable),
            "effective": len(computable),
            "no_positive_retained": len(no_positive),
        },
        "identity_base_only": True,
        "relation_corrections": "deferred_to_evaluation_pipeline",
    }


def _context_for_split(
    *,
    options: Dict[str, Any],
    canonical: Any,
    split: str,
    mode: str,
    selected_ids: Sequence[str],
    protocol: Optional[Dict[str, Any]],
    relation_types: Sequence[str],
) -> Dict[str, Any]:
    data_context = _data_fingerprint_context(canonical)
    # Keep only the selected sample IDs/hashes in the evaluation seam; the full
    # canonical fingerprints/relations remain for audit and relation rules.
    data_context["split"] = split
    data_context["selected_sample_ids"] = list(selected_ids)
    data_context["selected_media_hashes"] = {
        sample_id: data_context["media_hashes"].get(sample_id) for sample_id in selected_ids
    }
    data_context["sample_ids"] = list(canonical.sample_ids)
    data_context["relation_types"] = list(relation_types)
    main_protocol = getattr(canonical, "retrieval", None)
    pair_relations_enabled = bool(main_protocol is not None and main_protocol.pair_relations)
    pair_relations_source = (
        "protocols.retrieval.pair_relations" if main_protocol is not None else "missing_protocol"
    )
    context: Dict[str, Any] = {
        "schema_version": 1,
        "task_type": "retrieval",
        "mode": mode,
        "split": split,
        "feature_space": options["feature_space"],
        "similarity": options["similarity"],
        "recall_at": list(options["recall_at"]),
        "threshold": options["threshold"],
        "threshold_semantics": (
            "caller_supplied_uncalibrated" if options["threshold"] is not None else None
        ),
        "far": options.get("far"),
        "calibration": (
            {
                "spec": options.get("calibration_spec"),
                "split": options.get("calibration_split"),
            }
            if options.get("calibration_spec") is not None
            else None
        ),
        "preprocessing": copy.deepcopy(options["preprocessing"]),
        "data": data_context,
        "protocol": protocol,
        "pair_relations": pair_relations_enabled,
        "pair_relations_source": pair_relations_source,
        "objective": copy.deepcopy(options.get("objective")),
        "sampler": copy.deepcopy(options.get("sampler")),
    }
    if protocol is not None:
        context["protocol_id"] = protocol.get("id")
        context["protocol"].setdefault("relation_types", list(relation_types))
    return context


def _stable_seed(seed: int, epoch: int, *parts: Any) -> int:
    payload = json.dumps(
        ["identity_batch", int(seed), int(epoch), *parts],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _identity_doc(key: Tuple[str, str]) -> Dict[str, str]:
    return {"namespace": str(key[0]), "id": str(key[1])}


class IdentityBatchSampler:
    """Deterministic P×K identity-batch sampler for R2 training.

    Each identity's samples are sorted by stable sample id and shuffled with a
    per-identity RNG derived from ``(seed, absolute epoch, identity)``, then
    partitioned into complete K-sample groups.  Each batch consumes one complete
    group from P distinct identities, choosing identities with the most
    remaining groups (ties rotate via a seed+epoch permutation).  Incomplete
    remainders and leftover complete groups are never used silently and are
    listed in ``epoch_report``; no copy/resample fallback is performed.
    """

    def __init__(
        self,
        *,
        sample_ids: Sequence[str],
        labels: Sequence[int],
        identity_keys: Mapping[int, Tuple[str, str]],
        identities_per_batch: int,
        samples_per_identity: int,
        seed: int = 0,
    ) -> None:
        for name, value in (
            ("identities_per_batch", identities_per_batch),
            ("samples_per_identity", samples_per_identity),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ConfigError(
                    f"task.sampler.{name} 必须是 >= 2 的整数（当前 {value!r}）",
                    hint="固定 P×K 批次，不静默复制样本或普通采样回退",
                )
        self._identities_per_batch = int(identities_per_batch)
        self._samples_per_identity = int(samples_per_identity)
        self._seed = int(seed)
        self._sample_ids = tuple(str(item) for item in sample_ids)
        if len(self._sample_ids) != len(set(self._sample_ids)):
            raise ConfigError("identity_batch 训练样本 sample_id 必须唯一")
        if len(labels) != len(self._sample_ids):
            raise ConfigError("identity_batch 标签数量与 sample_id 数量不一致")
        self._sample_index = {sample_id: index for index, sample_id in enumerate(self._sample_ids)}
        self._identity_keys = {
            int(label): (str(key[0]), str(key[1])) for label, key in identity_keys.items()
        }
        self._samples_by_identity: Dict[int, Tuple[str, ...]] = {}
        self._label_by_sample: Dict[str, int] = {}
        for sample_id, label in zip(self._sample_ids, labels):
            if isinstance(label, bool) or not isinstance(label, int):
                raise ConfigError(f"identity_batch label 必须是整数（当前 {label!r}）")
            if label not in self._identity_keys:
                raise ConfigError(f"identity_batch 缺少 label={label} 的身份标识")
            self._label_by_sample[sample_id] = label
            self._samples_by_identity.setdefault(label, []).append(sample_id)
        self._samples_by_identity = {
            label: tuple(sorted(sample_ids))
            for label, sample_ids in self._samples_by_identity.items()
        }
        self._identity_order = tuple(
            sorted(
                self._samples_by_identity,
                key=lambda label: (self._identity_keys[label], label),
            )
        )
        self._identity_rank = {label: rank for rank, label in enumerate(self._identity_order)}
        sufficient = [
            label
            for label, sample_ids in self._samples_by_identity.items()
            if len(sample_ids) >= self._samples_per_identity
        ]
        if len(sufficient) < self._identities_per_batch:
            details = [
                {
                    "identity": _identity_doc(self._identity_keys[label]),
                    "sample_count": len(self._samples_by_identity[label]),
                }
                for label in sorted(
                    self._samples_by_identity,
                    key=lambda item: (self._identity_keys[item], item),
                )
            ]
            raise ConfigError(
                "identity_batch 无法构造训练批次：至少需要 "
                f"{self._identities_per_batch} 个身份拥有 >= {self._samples_per_identity} 个样本，"
                f"当前仅 {len(sufficient)} 个；身份统计={details}",
                hint="补齐样本或调整 identities_per_batch/samples_per_identity；"
                "不复制样本、不回退普通采样",
            )
        self._group_counts = {
            label: len(sample_ids) // self._samples_per_identity
            for label, sample_ids in self._samples_by_identity.items()
        }
        self._batch_count = self._count_batches(self._group_counts)
        if self._batch_count < 1:
            raise ConfigError("identity_batch 无法构造任何合法批次")
        self._epoch = 0
        self._last_report: Optional[Dict[str, Any]] = None
        self._last_report_epoch: Optional[int] = None

    @property
    def batch_count(self) -> int:
        return self._batch_count

    def __len__(self) -> int:
        return self._batch_count

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ConfigError(f"identity_batch epoch 必须是非负整数（当前 {epoch!r}）")
        self._epoch = int(epoch)

    def _count_batches(self, group_counts: Mapping[int, int]) -> int:
        remaining = [int(group_counts[label]) for label in self._identity_order]
        batches = 0
        while True:
            active = [index for index, count in enumerate(remaining) if count > 0]
            if len(active) < self._identities_per_batch:
                break
            selected = sorted(active, key=lambda index: (-remaining[index], index))[
                : self._identities_per_batch
            ]
            for index in selected:
                remaining[index] -= 1
            batches += 1
        return batches

    def _build_schedule(self, epoch: int) -> tuple[list[tuple[str, ...]], Dict[str, Any]]:
        tie_generator = torch.Generator()
        tie_generator.manual_seed(_stable_seed(self._seed, epoch, "identity_tie"))
        tie_order = torch.randperm(len(self._identity_order), generator=tie_generator).tolist()
        tie_rank = {self._identity_order[position]: rank for rank, position in enumerate(tie_order)}
        groups: Dict[int, list[tuple[str, ...]]] = {}
        partial_remainders: Dict[int, tuple[str, ...]] = {}
        for label in self._identity_order:
            sample_ids = sorted(self._samples_by_identity[label])
            namespace, ident = self._identity_keys[label]
            generator = torch.Generator()
            generator.manual_seed(
                _stable_seed(self._seed, epoch, "identity_group", namespace, ident)
            )
            permutation = torch.randperm(len(sample_ids), generator=generator).tolist()
            shuffled = [sample_ids[position] for position in permutation]
            count = self._samples_per_identity
            complete = len(shuffled) // count
            groups[label] = [
                tuple(shuffled[index * count : (index + 1) * count]) for index in range(complete)
            ]
            # Identities with no complete K-group are reported as insufficient;
            # a partial remainder here means a leftover after >=1 complete group.
            partial_remainders[label] = tuple(shuffled[complete * count :]) if complete > 0 else ()
        remaining = {label: len(groups[label]) for label in self._identity_order}
        used_groups = {label: 0 for label in self._identity_order}
        batches: list[tuple[str, ...]] = []
        batch_identities: list[list[Dict[str, str]]] = []
        while True:
            active = [label for label in self._identity_order if remaining[label] > 0]
            if len(active) < self._identities_per_batch:
                break
            selected = sorted(
                active,
                key=lambda label: (-remaining[label], tie_rank[label], self._identity_keys[label]),
            )[: self._identities_per_batch]
            selected_sorted = sorted(selected, key=lambda label: self._identity_rank[label])
            batch_ids: list[str] = []
            for label in selected_sorted:
                group_index = used_groups[label]
                batch_ids.extend(groups[label][group_index])
                used_groups[label] += 1
                remaining[label] -= 1
            batches.append(tuple(batch_ids))
            batch_identities.append(
                [_identity_doc(self._identity_keys[label]) for label in selected_sorted]
            )
        if len(batches) != self._batch_count:
            raise ExtensionError(
                "identity_batch 调度批数与预先固定批数不一致："
                f"{len(batches)} != {self._batch_count}",
                hint="批数必须在调度器推导前固定；检查 sampler 计数/选择规则",
            )
        used_flat = [sample_id for batch_ids in batches for sample_id in batch_ids]
        if len(used_flat) != len(set(used_flat)):
            raise ExtensionError("identity_batch 调度出现重复样本")
        used_set = set(used_flat)
        unused = sorted(sample_id for sample_id in self._sample_ids if sample_id not in used_set)
        insufficient = [
            {
                "identity": _identity_doc(self._identity_keys[label]),
                "sample_count": len(self._samples_by_identity[label]),
                "sample_ids": list(self._samples_by_identity[label]),
            }
            for label in self._identity_order
            if len(self._samples_by_identity[label]) < self._samples_per_identity
        ]
        remainder_rows = [
            {
                "identity": _identity_doc(self._identity_keys[label]),
                "sample_ids": list(partial_remainders[label]),
            }
            for label in self._identity_order
            if partial_remainders[label]
        ]
        leftover_rows = []
        for label in self._identity_order:
            if remaining[label] <= 0:
                continue
            leftover_rows.append(
                {
                    "identity": _identity_doc(self._identity_keys[label]),
                    "groups": [list(group) for group in groups[label][used_groups[label] :]],
                }
            )
        if len(used_set) + len(unused) != len(self._sample_ids):
            raise ExtensionError("identity_batch 样本守恒检查失败")
        report = {
            "epoch": int(epoch),
            "seed": self._seed,
            "identities_per_batch": self._identities_per_batch,
            "samples_per_identity": self._samples_per_identity,
            "batch_count": len(batches),
            "total_samples": len(self._sample_ids),
            "used_sample_count": len(used_flat),
            "used_sample_ids": sorted(used_set),
            "unused_sample_count": len(unused),
            "unused_sample_ids": unused,
            "insufficient_identities": insufficient,
            "partial_remainders": remainder_rows,
            "leftover_complete_groups": leftover_rows,
            "batch_sample_ids": [list(batch_ids) for batch_ids in batches],
            "batch_identities": batch_identities,
            "conservation": {
                "used_plus_unused_equals_total": len(used_set) + len(unused)
                == len(self._sample_ids),
                "samples_used_once": len(used_flat) == len(used_set),
            },
        }
        return batches, report

    def __iter__(self):
        batches, report = self._build_schedule(self._epoch)
        self._last_report = report
        self._last_report_epoch = self._epoch
        for batch_ids in batches:
            yield [self._sample_index[sample_id] for sample_id in batch_ids]

    def epoch_report(self, epoch: Optional[int] = None) -> Dict[str, Any]:
        """Return the explicit per-epoch batch/tail diagnostics (no silent drop)."""
        if epoch is None:
            target = self._epoch
        elif isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ConfigError(
                f"identity_batch epoch 必须是非负整数（当前 {epoch!r}）",
                hint="绝对 epoch 从 0 开始，用于重建 seed+epoch 采样顺序",
            )
        else:
            target = epoch
        if self._last_report is not None and self._last_report_epoch == target:
            return copy.deepcopy(self._last_report)
        _, report = self._build_schedule(target)
        return copy.deepcopy(report)


def _collect_training_ignore_pairs(
    canonical: Any,
    records: Sequence[Any],
    *,
    pair_relations: bool,
) -> tuple[Dict[str, Tuple[str, ...]], Dict[str, Any]]:
    train_ids = {record.sample_id for record in records}
    mapping: Dict[str, set[str]] = {}
    pairs: list[list[str]] = []
    outside = 0
    if pair_relations:
        for relation in canonical.relations:
            if getattr(relation, "kind", None) != "ignore_pair":
                continue
            left, right = str(relation.left), str(relation.right)
            if left not in train_ids or right not in train_ids:
                outside += 1
                continue
            mapping.setdefault(left, set()).add(right)
            mapping.setdefault(right, set()).add(left)
            pairs.append([left, right])
    report = {
        "pair_relations": bool(pair_relations),
        "pair_relations_source": (
            "protocols.retrieval.pair_relations"
            if getattr(canonical, "retrieval", None) is not None
            else "missing_protocol"
        ),
        "relation_types": list(canonical.spec.relation_types),
        "ignore_pairs_in_train": sorted(pairs),
        "ignored_relations_outside_train": outside,
    }
    return {key: tuple(sorted(values)) for key, values in sorted(mapping.items())}, report


class RetrievalDataset(Dataset):
    """Read-only identity view over a v2 split with deterministic preprocessing."""

    def __init__(
        self,
        *,
        canonical: Any,
        view: Any,
        records: Sequence[Any],
        indices: Sequence[int],
        split: str,
        mode: str,
        options: Dict[str, Any],
        context: Dict[str, Any],
        identity_map: Optional[Dict[Tuple[str, str], int]] = None,
    ) -> None:
        self._canonical = canonical
        self._view = view
        self._records = tuple(records)
        self._indices = tuple(indices)
        self._split = split
        self._mode = mode
        self._options = options
        self._context = context
        self._identity_map = identity_map
        self.collate_fn = retrieval_collate
        self.sample_ids = tuple(record.sample_id for record in self._records)
        self.identity_count = len(identity_map) if identity_map is not None else None
        self.identity_keys = (
            tuple({"namespace": key[0], "id": key[1]} for key in sorted(identity_map))
            if identity_map is not None
            else ()
        )
        self._training_ignore_pairs: Dict[str, Tuple[str, ...]] = {}
        self._training_relation_report: Dict[str, Any] = {
            "pair_relations": bool(self._context.get("pair_relations", False)),
            "pair_relations_source": self._context.get("pair_relations_source"),
            "relation_types": list(canonical.spec.relation_types),
            "ignore_pairs_in_train": [],
            "ignored_relations_outside_train": 0,
        }
        if self._split == "train":
            self._training_ignore_pairs, self._training_relation_report = (
                _collect_training_ignore_pairs(
                    canonical,
                    self._records,
                    pair_relations=bool(self._context.get("pair_relations", False)),
                )
            )
        self.train_batch_sampler_factory = None
        if self._split == "train" and self._options.get("sampler") is not None:
            self.train_batch_sampler_factory = self._make_train_batch_sampler

    @property
    def canonical(self) -> Any:
        return self._canonical

    @property
    def split(self) -> str:
        return self._split

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def retrieval_context(self) -> Dict[str, Any]:
        return copy.deepcopy(self._context)

    @property
    def identity_map(self) -> Optional[Dict[Tuple[str, str], int]]:
        return dict(self._identity_map) if self._identity_map is not None else None

    @property
    def fingerprints(self) -> Any:
        return self._canonical.fingerprints

    @property
    def training_ignore_pairs(self) -> Dict[str, Tuple[str, ...]]:
        return {key: tuple(values) for key, values in self._training_ignore_pairs.items()}

    @property
    def training_relation_report(self) -> Dict[str, Any]:
        return copy.deepcopy(self._training_relation_report)

    def _make_train_batch_sampler(self, *, seed: int) -> IdentityBatchSampler:
        options = self._options.get("sampler")
        if options is None or self._identity_map is None:
            raise ExtensionError(
                "retrieval 训练采样器未配置或缺少 train 身份映射",
                hint="identity_batch 只用于 train，并且需要稳定的 train 身份标签",
            )
        labels = []
        for record in self._records:
            identity = _identity_dict(record)
            if identity is None:
                raise ConfigError(
                    f"train 样本 {record.sample_id!r} 缺少 identity，无法构造 identity_batch",
                    hint="train 分区每个样本都必须有 (namespace,id) 身份",
                )
            labels.append(int(self._identity_map[_identity_key(identity)]))
        identity_keys = {label: key for key, label in self._identity_map.items()}
        return IdentityBatchSampler(
            sample_ids=self.sample_ids,
            labels=labels,
            identity_keys=identity_keys,
            identities_per_batch=int(options["identities_per_batch"]),
            samples_per_identity=int(options["samples_per_identity"]),
            seed=int(seed),
        )

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._records[index]
        sample = dict(self._view[self._indices[index]])
        identity = _identity_dict(record)
        sample["sample_id"] = record.sample_id
        sample["identity"] = identity
        sample["split"] = self._split
        sample["media_sha256"] = self._canonical.media_hashes.get(record.sample_id)
        if self._mode == "train":
            if identity is None:
                raise ConfigError(
                    f"train 样本 {record.sample_id!r} 缺少 identity，无法构造监督标签",
                    hint="train 分区每个样本都需要 identity；不从未知样本推断类标签",
                )
            assert self._identity_map is not None
            sample["label"] = int(self._identity_map[_identity_key(identity)])
        return sample


def retrieval_collate(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Collate retrieval samples without requiring every split to carry a label."""
    if not batch:
        raise ExtensionError("retrieval collate 收到空 batch")
    images = [item["image"] for item in batch]
    out: Dict[str, Any] = {
        "image": torch.stack(images, dim=0),
        "sample_id": [item["sample_id"] for item in batch],
        "identity": [copy.deepcopy(item["identity"]) for item in batch],
        "split": [item["split"] for item in batch],
        "media_sha256": [item.get("media_sha256") for item in batch],
    }
    if all("label" in item for item in batch):
        out["label"] = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    return out


def _retrieval_batch_count(batch: Mapping[str, Any]) -> int:
    if "sample_id" not in batch:
        raise ExtensionError(
            "retrieval batch 缺少 sample_id，无法按样本计数",
            hint="retrieval 数据集必须提供 sample_id 列表",
        )
    sample_ids = batch["sample_id"]
    if isinstance(sample_ids, (str, bytes)) or not isinstance(sample_ids, Sequence):
        raise ExtensionError("retrieval batch.sample_id 必须是样本 ID 列表")
    return len(sample_ids)


def _view_indices(view: Any) -> Dict[str, int]:
    return {record.sample_id: index for index, record in enumerate(view.records)}


def build_retrieval_dataset(cfg: Any, split: str) -> RetrievalDataset:
    """Build one retrieval split without ever falling back to another split."""
    if split not in ("train", "val", "test"):
        raise ConfigError(
            f"retrieval 只支持 train/val/test split（当前 {split!r}）",
            hint="独立复评显式请求 val 或 v2 声明的 eval_split（如 test）；不自动回退",
        )
    # Only the train view requires a supervised head.  A headless vector model
    # remains valid for independent evaluation on val/test; the shared
    # evaluator/extractor path uses the same contract as C-RET-01.
    options = _retrieval_options(cfg, require_supervised=(split == "train"))
    data = options["data"]
    spec_path = data["spec"]
    image_size = data["image_size"]
    transform = _RetrievalImageTransform(image_size, data["mean"], data["std"])
    canonical = build_v2_dataset(spec_path)
    if split not in canonical.splits:
        raise ConfigError(
            f"retrieval 数据没有 {split!r} 分区（已声明: {sorted(canonical.splits)}）",
            hint="不得用 test 作为缺 val 的回退；请补齐显式分区",
        )
    if not canonical.splits[split]:
        raise ConfigError(
            f"retrieval 数据 {split!r} 分区为空，拒绝空视图",
            hint="训练/验证/固定评价分区都必须非空",
        )

    protocol_map: Optional[Dict[str, Any]] = None
    if split == "val":
        mode = "derived_leave_self_out"
        view = DVXDataset(canonical, split=split, transforms=transform)
        selected_records = list(view.records)
        all_ids = sorted(record.sample_id for record in selected_records)
        protocol_map = {
            "id": VAL_LEAVE_SELF_OUT_PROTOCOL,
            "source": "derived_from_val",
            "eval_split": "val",
            "query_ids": list(all_ids),
            "gallery_ids": list(all_ids),
            "positive_rule": "same_identity",
            "exclude_self": True,
            "no_positive": "report",
            # Derived val follows the dataset-level v2 retrieval protocol switch.
            # Missing protocol or pair_relations=false means explicit relations
            # are not an implicit input to R candidate/extraction/verification.
            "pair_relations": bool(
                canonical.retrieval is not None and canonical.retrieval.pair_relations
            ),
            "v2_protocol_report": None,
            "derived_report": _val_derived_report(selected_records),
        }
        relation_types = list(canonical.spec.relation_types)
        identity_map = None
    elif split == "train":
        mode = "train"
        view = DVXDataset(canonical, split=split, transforms=transform)
        selected_records = list(view.records)
        identities = set()
        identity_counts: Dict[Tuple[str, str], int] = {}
        for record in selected_records:
            identity = _identity_dict(record)
            if identity is None:
                raise ConfigError(
                    f"train 样本 {record.sample_id!r} 缺少 identity，无法构造稳定类别映射",
                    hint="训练身份标签只从 train 的 (namespace,id) 生成",
                )
            key = _identity_key(identity)
            identities.add(key)
            identity_counts[key] = identity_counts.get(key, 0) + 1
        sorted_identities = sorted(identities)
        identity_map = {key: index for index, key in enumerate(sorted_identities)}
        if not identity_map:
            raise ConfigError("train 分区没有可用的 identity，拒绝空类别映射")
        if (
            options["objective"]["type"] in ("supervised", "joint")
            and len(identity_map) != options["expected_num_classes"]
        ):
            raise ConfigError(
                "监督训练头维度与 train 身份数不一致："
                f"配置/head 类别数={options['expected_num_classes']}，"
                f"train 唯一身份数={len(identity_map)}",
                hint="按 train 的 (namespace,id) 唯一身份数修正 model.num_classes/head.num_classes；"
                "val/test 未见身份不得加入训练头",
            )
        sampler_cfg = options.get("sampler")
        if sampler_cfg is not None:
            need_p = int(sampler_cfg["identities_per_batch"])
            need_k = int(sampler_cfg["samples_per_identity"])
            eligible = sum(1 for count in identity_counts.values() if count >= need_k)
            if eligible < need_p:
                details = [
                    {
                        "namespace": key[0],
                        "id": key[1],
                        "sample_count": identity_counts[key],
                    }
                    for key in sorted(identity_counts)
                ]
                raise ConfigError(
                    "identity_batch 无法构造合法训练批次：至少需要 "
                    f"{need_p} 个身份拥有 >= {need_k} 个样本，当前仅 {eligible} 个；"
                    f"身份样本数={details}",
                    hint="补齐训练样本或调整 task.sampler；不复制样本、不回退普通采样",
                )
        protocol_map = None
        relation_types = list(canonical.spec.relation_types)
    else:
        protocol = canonical.retrieval
        if protocol is None:
            raise ConfigError(
                "retrieval test 只接受 v2 中显式声明的固定 Query/Gallery 协议；当前数据没有 retrieval 协议",
                hint="在 v2 spec 中声明 protocols.retrieval；不得用训练/验证数据临时构造 test",
            )
        if protocol.eval_split != split:
            raise ConfigError(
                f"retrieval 独立复评必须显式请求 v2 声明的 eval_split={protocol.eval_split!r}，"
                f"当前请求 {split!r}",
                hint="按 v2 协议声明的 eval_split 请求；不得把 test 当作缺 val 的默认回退",
            )
        mode = "fixed_query_gallery"
        view = DVXDataset(canonical, split=split, transforms=transform)
        view_by_id = _view_indices(view)
        declared = set(protocol.query_ids) | set(protocol.gallery_ids)
        missing = sorted(declared - set(view_by_id))
        if missing:
            raise ConfigError(
                f"v2 retrieval 协议的 Query/Gallery 含不在 {split!r} 视图中的样本: {missing}",
                hint="检查协议清单与分区；不得静默跳过样本",
            )
        selected_records = sorted(
            (view.records[view_by_id[sample_id]] for sample_id in declared),
            key=lambda record: record.sample_id,
        )
        protocol_map = {
            "id": V2_FIXED_QUERY_GALLERY_PROTOCOL,
            "source": "v2_fixed_query_gallery",
            "eval_split": protocol.eval_split,
            "query_ids": list(protocol.query_ids),
            "gallery_ids": list(protocol.gallery_ids),
            "positive_rule": protocol.positive_rule,
            "exclude_self": bool(protocol.exclude_self),
            "no_positive": protocol.no_positive,
            "pair_relations": bool(protocol.pair_relations),
            "v2_protocol_report": copy.deepcopy(dict(protocol.report)),
            "derived_report": None,
        }
        relation_types = list(canonical.spec.relation_types)
        identity_map = None

    indices = [_view_indices(view)[record.sample_id] for record in selected_records]
    selected_ids = [record.sample_id for record in selected_records]
    calibration_loaded = _load_calibration(canonical, options)
    context = _context_for_split(
        options=options,
        canonical=canonical,
        split=split,
        mode=mode,
        selected_ids=selected_ids,
        protocol=protocol_map,
        relation_types=relation_types,
    )
    if calibration_loaded is not None:
        context["calibration"] = calibration_loaded["metadata"]
    return RetrievalDataset(
        canonical=canonical,
        view=view,
        records=selected_records,
        indices=indices,
        split=split,
        mode=mode,
        options=options,
        context=context,
        identity_map=identity_map,
    )


def _unwrap_model(model: Any) -> Any:
    seen: set[int] = set()
    current = model
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "module", None) or getattr(current, "_orig_mod", None)
        if inner is None or inner is current:
            break
        current = inner
    return current


def _objective_for_task(task: Any) -> Dict[str, Any]:
    cfg = getattr(task, "_cfg", None)
    if cfg is None:
        return {"type": "supervised", "margin": None, "metric_weight": None}
    return _retrieval_options(cfg, require_supervised=True)["objective"]


def _training_ignore_pairs(task: Any) -> Dict[str, Tuple[str, ...]]:
    runtime = getattr(task, "_retrieval_runtime", None)
    datasets = runtime.get("datasets") if isinstance(runtime, Mapping) else None
    dataset = datasets.get("train") if isinstance(datasets, Mapping) else None
    if dataset is None or not hasattr(dataset, "training_ignore_pairs"):
        return {}
    return dataset.training_ignore_pairs


def _batch_hard_metric_loss(
    embeddings: torch.Tensor,
    labels: Any,
    sample_ids: Sequence[Any],
    *,
    margin: float,
    ignore_pairs: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Batch-hard triplet loss with d=1-cos and explicit valid/active counts.

    For each anchor, positives are same-identity samples (excluding self) and
    negatives are different-identity samples.  Explicit ``ignore_pair`` entries
    remove endpoints from both candidate sets for the anchor.  The farthest
    valid positive and nearest valid negative are selected, with sample-id
    lexicographic tie-breaking.  A batch with no valid anchor is rejected
    before backward; valid anchors whose margin is already satisfied contribute
    a zero loss instead of being rejected.
    """
    if not isinstance(embeddings, torch.Tensor) or embeddings.dim() != 2:
        raise ExtensionError("batch-hard metric 输入必须是 [B,D] 向量张量")
    if embeddings.shape[0] < 1:
        raise ExtensionError("batch-hard metric 收到空 batch")
    if not torch.isfinite(embeddings).all():
        raise ExtensionError("batch-hard metric 向量含非有限值")
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=embeddings.device)
    if labels_t.dim() != 1 or labels_t.shape[0] != embeddings.shape[0]:
        raise ExtensionError(f"batch-hard metric label 形状应为 (B,)，实际 {tuple(labels_t.shape)}")
    ids = [str(item) for item in sample_ids]
    if len(ids) != embeddings.shape[0]:
        raise ExtensionError(
            f"batch-hard metric sample_id 数量 {len(ids)} 与 batch {embeddings.shape[0]} 不一致"
        )
    if len(set(ids)) != len(ids):
        raise ExtensionError("batch-hard metric batch 内 sample_id 必须唯一")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ExtensionError(f"batch-hard metric margin 必须是数值（当前 {margin!r}）")
    margin = float(margin)
    if not math.isfinite(margin) or margin < 0.0 or margin > 2.0:
        raise ExtensionError(f"batch-hard metric margin 必须在 [0, 2]（当前 {margin!r}）")

    norms = torch.linalg.vector_norm(embeddings, dim=1, keepdim=True)
    if bool((norms <= 0).any()):
        raise ExtensionError("batch-hard metric 不接受零向量（无法定义余弦距离）")
    normalized = embeddings / norms
    distances = (1.0 - normalized @ normalized.t()).clamp(min=0.0, max=2.0)

    ignore_symmetric: Dict[str, set[str]] = {}
    if ignore_pairs:
        for left, partners in ignore_pairs.items():
            left_id = str(left)
            for right in partners:
                right_id = str(right)
                if left_id == right_id:
                    continue
                ignore_symmetric.setdefault(left_id, set()).add(right_id)
                ignore_symmetric.setdefault(right_id, set()).add(left_id)
    ignored_in_batch: set[frozenset[str]] = set()
    if ignore_symmetric:
        batch_id_set = set(ids)
        for left_id, partners in ignore_symmetric.items():
            if left_id not in batch_id_set:
                continue
            for right_id in partners:
                if right_id in batch_id_set and left_id < right_id:
                    ignored_in_batch.add(frozenset((left_id, right_id)))

    valid_losses: List[torch.Tensor] = []
    missing_positive = 0
    missing_negative = 0
    active_anchors = 0
    for index, sample_id in enumerate(ids):
        same = labels_t.eq(labels_t[index])
        same[index] = False
        different = labels_t.ne(labels_t[index])
        ignored_ids = ignore_symmetric.get(sample_id, set())
        if ignored_ids:
            ignored_mask = torch.tensor(
                [candidate in ignored_ids for candidate in ids],
                dtype=torch.bool,
                device=embeddings.device,
            )
            same = same & ~ignored_mask
            different = different & ~ignored_mask
        positive_indices = torch.nonzero(same, as_tuple=False).flatten()
        negative_indices = torch.nonzero(different, as_tuple=False).flatten()
        if positive_indices.numel() == 0:
            missing_positive += 1
        if negative_indices.numel() == 0:
            missing_negative += 1
        if positive_indices.numel() == 0 or negative_indices.numel() == 0:
            continue
        positive_distances = distances[index, positive_indices]
        farthest = positive_distances.max()
        farthest_indices = positive_indices[positive_distances == farthest].tolist()
        positive_index = min(farthest_indices, key=lambda candidate: ids[candidate])
        negative_distances = distances[index, negative_indices]
        nearest = negative_distances.min()
        nearest_indices = negative_indices[negative_distances == nearest].tolist()
        negative_index = min(nearest_indices, key=lambda candidate: ids[candidate])
        anchor_loss = torch.clamp(
            distances[index, positive_index] - distances[index, negative_index] + margin,
            min=0.0,
        )
        valid_losses.append(anchor_loss)
        if float(anchor_loss.detach().cpu()) > 0.0:
            active_anchors += 1
    stats = {
        "anchors": len(ids),
        "valid_anchors": len(valid_losses),
        "active_anchors": active_anchors,
        "missing_positive": missing_positive,
        "missing_negative": missing_negative,
        "margin": margin,
        "ignored_pairs_in_batch": len(ignored_in_batch),
    }
    if not valid_losses:
        raise ExtensionError(
            "batch-hard metric 没有合法有效锚点，拒绝该批（未执行 backward）：" f"{stats}",
            hint="检查 identity_batch/批次身份分布与 protocols.retrieval.pair_relations 下的 ignore_pair；"
            "不得以 NaN、假 0 或伪造配对继续训练",
        )
    loss = torch.stack(valid_losses).mean()
    if not torch.isfinite(loss):
        raise ExtensionError(f"batch-hard metric loss 非有限：{stats}")
    return {"loss": loss, "stats": stats}


def _metric_stats_for_result(stats: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "valid_anchors": int(stats["valid_anchors"]),
        "active_anchors": int(stats["active_anchors"]),
        "missing_positive": int(stats["missing_positive"]),
        "missing_negative": int(stats["missing_negative"]),
    }


def _training_step(task: Any, model: Any, batch: Mapping[str, Any], device: Any) -> Dict[str, Any]:
    base_model = _unwrap_model(model)
    objective = _objective_for_task(task)
    objective_type = objective["type"]
    if "label" not in batch:
        raise ExtensionError(
            "retrieval 训练 batch 缺少 label；不得在验证/测试未见身份上伪造监督标签"
        )
    images = task.to_device(batch["image"], device)
    labels = task.to_device(batch["label"], device).long()
    if labels.shape != (images.shape[0],):
        raise ExtensionError(
            f"retrieval label 形状应为 (B,)，实际 {tuple(labels.shape)}（B={images.shape[0]}）"
        )
    if objective_type == "supervised":
        if not hasattr(base_model, "forward_with_head"):
            raise ExtensionError(
                "retrieval 监督训练需要 embedding_model（缺少 forward_with_head）",
                hint="model.type 必须是 embedding_model，且提供 head/num_classes",
            )
        logits = base_model.forward_with_head(images, labels=labels)
        if not isinstance(logits, torch.Tensor) or logits.dim() != 2:
            raise ExtensionError(
                "retrieval forward_with_head 必须返回 [B,C] logits 张量",
                hint="训练头只在这里被调用一次；向量路径不得返回分类分数",
            )
        if logits.shape[0] != images.shape[0]:
            raise ExtensionError(
                f"retrieval logits 批次大小 {logits.shape[0]} 与输入 {images.shape[0]} 不一致"
            )
        if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= logits.shape[1]):
            raise ExtensionError(
                f"retrieval label 越界：类别数 {logits.shape[1]}，"
                f"label 范围 [{int(labels.min())}, {int(labels.max())}]"
            )
        if not torch.isfinite(logits).all():
            raise ExtensionError("retrieval logits 含非有限值，拒绝继续训练")
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise ExtensionError("retrieval 监督损失非有限，拒绝继续训练")
        with torch.no_grad():
            accuracy = (logits.argmax(dim=1) == labels).float().mean()
        return {"loss": loss, "acc": accuracy}

    if not hasattr(base_model, "embed"):
        raise ExtensionError(
            f"retrieval {objective_type} 训练需要 embedding_model（缺少 embed 接口）",
            hint="metric 可使用 headless 向量模型；joint 同时需要训练 head",
        )
    sample_ids = batch.get("sample_id")
    if isinstance(sample_ids, (str, bytes)) or not isinstance(sample_ids, Sequence):
        raise ExtensionError("retrieval 训练 batch 缺少 sample_id 列表")
    embedding = base_model.embed(images)
    if not isinstance(embedding, torch.Tensor) or embedding.dim() != 2:
        raise ExtensionError("retrieval embed 必须返回 [B,D] 向量张量")
    if embedding.shape[0] != images.shape[0]:
        raise ExtensionError(
            f"retrieval 向量批次大小 {embedding.shape[0]} 与输入 {images.shape[0]} 不一致"
        )
    if not torch.isfinite(embedding).all():
        raise ExtensionError("retrieval 向量含非有限值，拒绝继续训练")
    metric_result = _batch_hard_metric_loss(
        embedding,
        labels,
        sample_ids,
        margin=float(objective["margin"]),
        ignore_pairs=_training_ignore_pairs(task),
    )
    metric_loss = metric_result["loss"]
    stats = _metric_stats_for_result(metric_result["stats"])
    if hasattr(task, "__dict__"):
        task._last_objective_stats = {
            "objective": objective_type,
            **metric_result["stats"],
        }
    if objective_type == "metric":
        return {"loss": metric_loss, "metric_loss": metric_loss, **stats}

    if objective_type == "joint":
        if not hasattr(base_model, "_head_logits"):
            raise ExtensionError(
                "retrieval joint 训练需要 EmbeddingModel 的训练头入口",
                hint="joint 单次编码需 embedding 与 head logits；不得二次前向",
            )
        # Joint: embedding came from the single embed() call above; head runs once on it.
        logits = base_model._head_logits(embedding, labels=labels)
        if not isinstance(logits, torch.Tensor) or logits.dim() != 2:
            raise ExtensionError("retrieval joint head 必须返回 [B,C] logits 张量")
        if logits.shape[0] != images.shape[0]:
            raise ExtensionError(
                f"retrieval joint logits 批次大小 {logits.shape[0]} 与输入 {images.shape[0]} 不一致"
            )
        if not torch.isfinite(logits).all():
            raise ExtensionError("retrieval joint logits 含非有限值，拒绝继续训练")
        if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= logits.shape[1]):
            raise ExtensionError(
                f"retrieval joint label 越界：类别数 {logits.shape[1]}，"
                f"label 范围 [{int(labels.min())}, {int(labels.max())}]"
            )
        ce_loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(ce_loss):
            raise ExtensionError("retrieval joint CE loss 非有限，拒绝继续训练")
        metric_weight = float(objective["metric_weight"])
        total_loss = ce_loss + metric_weight * metric_loss
        if not torch.isfinite(total_loss):
            raise ExtensionError("retrieval joint 总损失非有限，拒绝继续训练")
        with torch.no_grad():
            accuracy = (logits.argmax(dim=1) == labels).float().mean()
        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "metric_loss": metric_loss,
            "acc": accuracy,
            **stats,
        }
    raise ExtensionError(f"未知 retrieval objective: {objective_type!r}")


def _validation_step(
    task: Any, model: Any, batch: Mapping[str, Any], device: Any
) -> Dict[str, Any]:
    base_model = _unwrap_model(model)
    if not hasattr(base_model, "embed"):
        raise ExtensionError(
            "retrieval 验证需要 embedding_model（缺少 embed 向量入口）",
            hint="model.forward/embed 必须只返回向量，不得调用训练头",
        )
    required = ("sample_id", "identity", "split", "media_sha256")
    missing = [key for key in required if key not in batch]
    if missing:
        raise ExtensionError(f"retrieval 验证 batch 缺少字段: {missing}")
    images = task.to_device(batch["image"], device)
    with torch.no_grad():
        embedding = base_model.embed(images)
    if not isinstance(embedding, torch.Tensor) or embedding.dim() != 2:
        raise ExtensionError("retrieval embed 必须返回 [B,D] 向量张量（不含训练类别分数）")
    if embedding.shape[0] != len(batch["sample_id"]):
        raise ExtensionError(
            f"retrieval 向量批次大小 {embedding.shape[0]} 与样本数 "
            f"{len(batch['sample_id'])} 不一致"
        )
    if not torch.isfinite(embedding).all():
        raise ExtensionError("retrieval 向量含非有限值，拒绝私有记录")
    vectors = embedding.detach().to(dtype=torch.float32).cpu().tolist()
    records: List[Dict[str, Any]] = []
    for index, sample_id in enumerate(batch["sample_id"]):
        records.append(
            {
                "sample_id": str(sample_id),
                "embedding": [float(value) for value in vectors[index]],
                "identity": copy.deepcopy(batch["identity"][index]),
                "split": str(batch["split"][index]),
                "media_sha256": batch["media_sha256"][index],
            }
        )
    return {"records": records}


def _relation_pair_scores(
    records_by_id: Mapping[str, Mapping[str, Any]],
    relations: Sequence[Any],
    *,
    allowed_ids: Optional[set[str]] = None,
) -> tuple[List[float], List[int], Dict[str, Any]]:
    """Build deterministic verification pairs from explicit v2 relations.

    ``positive_pair`` -> label 1, ``negative_pair`` -> label 0, ``ignore_pair``
    is removed before scoring.  Pairs are unordered and counted once (canonical
    v2 relations are unique; a defensive seen-set keeps that invariant).
    """
    scores: List[float] = []
    labels: List[int] = []
    seen: set[frozenset] = set()
    counts = {"positive_pair": 0, "negative_pair": 0, "ignore_pair": 0}
    skipped_outside = 0
    for relation in relations:
        if isinstance(relation, Mapping):
            kind = str(relation.get("kind") or relation.get("type"))
            left = str(relation.get("left"))
            right = str(relation.get("right"))
        else:
            kind = str(getattr(relation, "kind", ""))
            left = str(getattr(relation, "left", ""))
            right = str(getattr(relation, "right", ""))
        if kind not in ("positive_pair", "negative_pair", "ignore_pair"):
            continue
        endpoints = {left, right}
        if allowed_ids is not None and not endpoints <= allowed_ids:
            skipped_outside += 1
            continue
        if left not in records_by_id or right not in records_by_id:
            raise ExtensionError(
                f"验证关系引用了未评估样本: {left!r}/{right!r}",
                hint="验证对必须使用本次评价已遍历样本；不静默补样本",
            )
        key = frozenset({left, right})
        if key in seen:
            raise ExtensionError(
                f"验证关系对重复/冲突: {sorted(key)}",
                hint="同一无序样本对只允许一条 positive_pair/negative_pair/ignore_pair 关系",
            )
        seen.add(key)
        counts[kind] += 1
        if kind == "ignore_pair":
            continue
        score = _cosine_similarity(
            records_by_id[left]["embedding"], records_by_id[right]["embedding"]
        )
        scores.append(float(score))
        labels.append(1 if kind == "positive_pair" else 0)
    metadata = {
        "pair_counts": counts,
        "scored_pairs": len(scores),
        "skipped_outside_allowed": skipped_outside,
        "ignored_pairs_excluded": counts["ignore_pair"],
    }
    return scores, labels, metadata


def _embed_view_records(
    model: Any,
    view: Any,
    records: Sequence[Any],
    *,
    batch_size: int = 32,
) -> Dict[str, List[float]]:
    """Embed a v2 view's records with the same model.embed/transform path."""
    base_model = _unwrap_model(model)
    if not hasattr(base_model, "embed"):
        raise ExtensionError(
            "校准评估需要 embedding_model 的 embed 向量入口",
            hint="model.type 必须是 embedding_model",
        )
    parameter = next(base_model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    was_training = base_model.training
    base_model.eval()
    vectors: Dict[str, List[float]] = {}
    try:
        with torch.no_grad():
            for start in range(0, len(records), max(1, int(batch_size))):
                end = min(start + max(1, int(batch_size)), len(records))
                batch = torch.stack([view[index]["image"] for index in range(start, end)], dim=0)
                embedding = base_model.embed(batch.to(device))
                if not isinstance(embedding, torch.Tensor) or embedding.dim() != 2:
                    raise ExtensionError("校准评估的 embed 必须返回 [B,D] 向量张量")
                if not torch.isfinite(embedding).all():
                    raise ExtensionError("校准评估向量含非有限值")
                rows = embedding.detach().to(dtype=torch.float32).cpu().tolist()
                for offset, row in enumerate(rows):
                    sample_id = str(records[start + offset].sample_id)
                    vectors[sample_id] = [float(value) for value in row]
    finally:
        base_model.train(was_training)
    return vectors


def _collect_calibration_pairs(
    cfg: Any,
    model: Any,
    primary_canonical: Any,
    options: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Load calibration samples, embed them with the current model and pair them."""
    loaded = _load_calibration(primary_canonical, options)
    if loaded is None:
        return None
    metadata = dict(loaded["metadata"])
    metadata["source"] = (
        f"calibration_split={options['calibration_split']};"
        f"data={metadata['fingerprints']['dataset']}"
    )
    if not metadata.get("pair_relations", False):
        # Do not embed or score relation endpoints when the calibration spec
        # has no protocol switch or pair_relations=false.  The verification
        # kernel then records "no calibration positive or negative pairs".
        metadata.update(
            {
                "pair_counts": {"positive_pair": 0, "negative_pair": 0, "ignore_pair": 0},
                "unresolved_relation_pairs": 0,
                "scored_pairs": 0,
                "skipped_outside_allowed": 0,
                "ignored_pairs_excluded": 0,
                "embedded_sample_count": 0,
            }
        )
        return {"scores": [], "labels": [], "metadata": metadata}
    calibration = loaded["canonical"]
    records = loaded["records"]
    data = options["data"]
    transform = _RetrievalImageTransform(data["image_size"], data["mean"], data["std"])
    view = DVXDataset(calibration, split=str(options["calibration_split"]), transforms=transform)
    ordered_records = list(view.records)
    # Ensure the same order as view; records list from _load_calibration was split order.
    if [record.sample_id for record in ordered_records] != [record.sample_id for record in records]:
        raise ExtensionError("校准视图顺序与规范记录顺序不一致")
    vectors = _embed_view_records(model, view, ordered_records)
    records_by_id = {
        sample_id: {"sample_id": sample_id, "embedding": vector}
        for sample_id, vector in vectors.items()
    }
    scores, labels, pair_metadata = _relation_pair_scores(
        records_by_id, calibration.relations, allowed_ids=set(vectors)
    )
    metadata.update(pair_metadata)
    metadata["embedded_sample_count"] = len(vectors)
    return {"scores": scores, "labels": labels, "metadata": metadata}


class RetrievalRecordEvaluator(Evaluator):
    """Private full-dataset record collector.

    It enforces full, duplicate-free sample coverage and exposes a plain-dict
    records/context seam for the R1 integration evaluator.  It intentionally does
    **not** compute retrieval metrics; final metrics are supplied by the later R1
    evaluator/Pipeline integration.
    """

    def __init__(self, task: Any = None, dataset: Any = None) -> None:
        self.task = task
        self.dataset = dataset
        self.protocol: Optional[EvaluationProtocol] = None
        self.records: List[Dict[str, Any]] = []
        self.context: Optional[Dict[str, Any]] = None
        self.seam: Optional[Dict[str, Any]] = None
        self._seen: set[str] = set()
        self._dimension: Optional[int] = None

    def reset(self, protocol: EvaluationProtocol) -> None:
        self.protocol = protocol
        self.records = []
        self.context = None
        self.seam = None
        self._seen = set()
        self._dimension = None

    def update(self, records: Any) -> None:
        if isinstance(records, Mapping):
            records = [records]
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ExtensionError("retrieval evaluator 需要记录列表")
        for item in records:
            if not isinstance(item, Mapping):
                raise ExtensionError("retrieval evaluator 记录必须是映射")
            sample_id = item.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ExtensionError("retrieval 记录缺少非空 sample_id")
            if sample_id in self._seen:
                raise ExtensionError(
                    f"retrieval 评估重复样本 ID: {sample_id!r}",
                    hint="每个评测样本只能出现一次；不得用重复样本凑分母",
                )
            embedding = item.get("embedding")
            if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
                raise ExtensionError(f"retrieval 记录 {sample_id!r} 缺少向量列表")
            vector = [float(value) for value in embedding]
            if not vector or not all(math.isfinite(value) for value in vector):
                raise ExtensionError(f"retrieval 记录 {sample_id!r} 的向量为空或非有限")
            if self._dimension is None:
                self._dimension = len(vector)
            elif len(vector) != self._dimension:
                raise ExtensionError(
                    f"retrieval 记录 {sample_id!r} 向量维度 {len(vector)} 与先前 "
                    f"{self._dimension} 不一致"
                )
            identity = item.get("identity")
            if identity is not None and not isinstance(identity, Mapping):
                raise ExtensionError(f"retrieval 记录 {sample_id!r} 的 identity 必须是映射或 null")
            self._seen.add(sample_id)
            self.records.append(copy.deepcopy(dict(item)))

    def finalize(self) -> EvaluationReport:
        expected_ids: Optional[List[str]] = None
        if self.dataset is not None:
            expected_ids = list(self.dataset.sample_ids)
            set_expected = set(expected_ids)
            set_actual = set(self._seen)
            if set_actual != set_expected:
                missing = sorted(set_expected - set_actual)
                extra = sorted(set_actual - set_expected)
                raise ExtensionError(
                    "retrieval 评估记录未覆盖声明样本全集：" f"缺少 {missing}，多出 {extra}",
                    hint="验证/复评遍历全部分区样本（含末批）；不得用有效查询子集冒充遍历数",
                )
        if len(self.records) != len(self._seen):
            raise ExtensionError("retrieval 评估记录含重复 ID")
        runtime = getattr(self.task, "_retrieval_runtime", None) or {}
        context: Dict[str, Any] = {}
        if self.dataset is not None:
            context = self.dataset.retrieval_context
        provider = runtime.get("provenance_provider")
        provenance: Optional[Dict[str, Any]] = None
        if callable(provider):
            provenance = provider(self.dataset)
            if not isinstance(provenance, Mapping):
                raise ExtensionError(
                    "retrieval provenance provider 必须返回映射",
                    hint="内部错误：检查共享装配的 provenance provider",
                )
            provenance = copy.deepcopy(dict(provenance))
            context["model_provenance"] = provenance
            if self.protocol is not None:
                preprocessing = provenance.get("preprocessing") or {}
                self.protocol = EvaluationProtocol(
                    split=self.protocol.split,
                    model_id=str(provenance.get("model_id") or "") or self.protocol.model_id,
                    preprocessing_id=(
                        "retrieval-preprocess:" + str(preprocessing.get("fingerprint") or "missing")
                    ),
                    data_fingerprint=self.protocol.data_fingerprint,
                    plugin_fingerprint=self.protocol.plugin_fingerprint,
                    protocol_id=self.protocol.protocol_id,
                    extra={
                        **dict(self.protocol.extra),
                        "provenance": provenance,
                    },
                )
        if self.protocol is not None:
            context["evaluation_protocol"] = self.protocol.to_dict()
        context["embedding_dim"] = self._dimension
        context["record_count"] = len(self.records)
        context["record_keys"] = [
            "sample_id",
            "embedding",
            "identity",
            "split",
            "media_sha256",
        ]
        context["expected_sample_count"] = len(expected_ids) if expected_ids is not None else None
        sample_ids = tuple(str(item["sample_id"]) for item in self.records)
        records_by_id = {str(item["sample_id"]): item for item in self.records}
        relations_enabled = _pair_relations_enabled(context)

        ranking_input = _build_retrieval_ranking_inputs(self.records, context)
        rankings: Dict[str, List[str]] = {}
        positives: Dict[str, List[str]] = {}
        for query_id in ranking_input["computable_queries"]:
            query_vector = records_by_id[query_id]["embedding"]
            scores = {
                gallery_id: _cosine_similarity(query_vector, records_by_id[gallery_id]["embedding"])
                for gallery_id in ranking_input["gallery_ids"]
            }
            ranked = rank_gallery(
                ranking_input["gallery_ids"],
                scores,
                exclude_ids=ranking_input["excluded_by_query"].get(query_id, ()),
                self_id=query_id,
            )
            rankings[query_id] = list(ranked["sample_ids"])
            positives[query_id] = list(ranking_input["positives_by_query"][query_id])
        recall_at = list(context.get("recall_at") or [1, 5])
        ranking_result = ranking_metrics(
            rankings,
            positives,
            computable_queries=ranking_input["computable_queries"],
            query_ids=ranking_input["query_ids"],
            recall_at=recall_at,
        )

        relations = (
            ((context.get("data") or {}).get("relations") or []) if relations_enabled else []
        )
        eval_scores, eval_labels, eval_pair_meta = _relation_pair_scores(
            records_by_id, relations, allowed_ids=set(records_by_id)
        )
        split = str(context.get("split"))
        far_target = context.get("far") if split == "test" else None
        calibration_scores = None
        calibration_labels = None
        calibration_source = None
        calibration_pair_meta: Dict[str, Any] = {}
        calibration_meta = copy.deepcopy(context.get("calibration") or {})
        if split == "test" and far_target is not None and context.get("calibration"):
            model = runtime.get("model")
            cfg = getattr(self.task, "_cfg", None)
            if model is None or cfg is None:
                raise ExtensionError(
                    "校准 TAR@FAR 需要已加载的模型与配置",
                    hint="通过共享装配/完整评估流程运行校准评价",
                )
            options = _retrieval_options(cfg, require_supervised=False)
            collected = _collect_calibration_pairs(cfg, model, self.dataset.canonical, options)
            if collected is None:
                raise ExtensionError("校准配置存在但未加载到校准材料")
            calibration_scores = collected["scores"]
            calibration_labels = collected["labels"]
            calibration_pair_meta = dict(collected["metadata"])
            calibration_meta.update(calibration_pair_meta)
            calibration_meta.update(
                {"spec": options.get("calibration_spec"), "split": options.get("calibration_split")}
            )
            calibration_source = str(calibration_pair_meta.get("source") or "")
        protocol_id = str(context.get("protocol_id") or "")
        data_fingerprints = (context.get("data") or {}).get("fingerprints") or {}
        eval_source = (
            f"protocol={protocol_id};split={split};"
            f"dataset={data_fingerprints.get('dataset', 'unreported')}"
        )
        verification_result = verification_metrics(
            eval_scores,
            eval_labels,
            calibration_scores=calibration_scores,
            calibration_labels=calibration_labels,
            far=far_target,
            eval_source=eval_source,
            calibration_source=calibration_source,
        )
        flat_metrics: Dict[str, float] = {}
        for name, value in (ranking_result.get("retrieval") or {}).get("metrics", {}).items():
            flat_metrics[f"retrieval.{name}"] = float(value)
        for name, value in (ranking_result.get("reid") or {}).get("metrics", {}).items():
            flat_metrics[f"reid.{name}"] = float(value)
        for name, value in (verification_result.get("metrics") or {}).items():
            flat_metrics[f"verification.{name}"] = float(value)

        context["retrieval"] = {
            "selection": ranking_input["selection"],
            "result": ranking_result,
            "eval_pairs": eval_pair_meta,
            "far_scope": "test_only",
        }
        context["verification"] = verification_result
        if calibration_meta:
            context["calibration"] = calibration_meta
        self.context = context
        self.seam = {
            "schema_version": 1,
            "records": tuple(copy.deepcopy(item) for item in self.records),
            "context": copy.deepcopy(context),
        }
        if self.task is not None:
            # Private, explicit handoff seam.  Plain dicts avoid coupling the
            # metric kernel to internal classes.
            self.task.retrieval_seam = self.seam
        coverage = {
            "source": "retrieval-dataset",
            "split": split or None,
            "observed_samples": len(self.records),
            "expected_samples": len(expected_ids) if expected_ids is not None else None,
            "sample_ids_match_expected": True if expected_ids is not None else None,
            "duplicates": 0,
            "private_seam_records": len(self.records),
            "retrieval_counts": copy.deepcopy(ranking_result.get("counts")),
            "retrieval_denominators": copy.deepcopy(
                (ranking_result.get("retrieval") or {}).get("denominators")
            ),
            "reid_denominators": copy.deepcopy(
                (ranking_result.get("reid") or {}).get("denominators")
            ),
            "verification_counts": copy.deepcopy(verification_result.get("counts")),
            "verification_denominators": copy.deepcopy(verification_result.get("denominators")),
            "verification_incomputable": copy.deepcopy(verification_result.get("incomputable")),
            "pair_relations": relations_enabled,
            "candidate_selection": copy.deepcopy(ranking_input["selection"]),
            "traversal": {
                "declared_query_count": len(ranking_input["query_ids"]),
                "declared_gallery_count": len(ranking_input["gallery_ids"]),
                "unique_evaluated_samples": len(self.records),
                "expected_sample_count": len(expected_ids) if expected_ids is not None else None,
            },
        }
        protocol_context = copy.deepcopy(context.get("protocol") or {})
        metadata = {
            "task_type": "retrieval",
            "metrics_status": "computed",
            "pair_relations": relations_enabled,
            "private_seam": {
                "schema_version": 1,
                "record_count": len(self.records),
                "record_keys": list(context["record_keys"]),
                "context": copy.deepcopy(context),
            },
            "feature_space": context.get("feature_space"),
            "similarity": context.get("similarity"),
            "preprocessing": copy.deepcopy(context.get("preprocessing")),
            "model_provenance": copy.deepcopy(provenance),
            "protocol_id": context.get("protocol_id"),
            "v2_protocol_report": copy.deepcopy(protocol_context.get("v2_protocol_report")),
            "derived_report": copy.deepcopy(protocol_context.get("derived_report")),
            "protocol_summary_preserved": True,
            "candidate_selection": copy.deepcopy(ranking_input["selection"]),
            "retrieval": copy.deepcopy(ranking_result),
            "retrieval_metrics": copy.deepcopy(ranking_result.get("retrieval")),
            "reid_metrics": copy.deepcopy(ranking_result.get("reid")),
            "verification": copy.deepcopy(verification_result),
            "verification_pairs": copy.deepcopy(eval_pair_meta),
            "calibration": copy.deepcopy(calibration_meta) if calibration_meta else None,
            "threshold": (
                {
                    "semantics": "caller_supplied_uncalibrated",
                    "score": context.get("threshold"),
                }
                if context.get("threshold") is not None
                else None
            ),
            "far_target": far_target,
            "far_scope": "test_only" if split == "test" else "not_applicable_non_test_split",
        }
        return EvaluationReport(
            metrics=flat_metrics,
            sample_count=len(self.records),
            sample_ids=sample_ids,
            coverage=coverage,
            protocol=self.protocol,
            metadata=metadata,
        )


def _build_dataset(task: Any, cfg: Any, split: str) -> RetrievalDataset:
    dataset = build_retrieval_dataset(cfg, split)
    runtime = getattr(task, "_retrieval_runtime", None)
    if runtime is None:
        runtime = {"datasets": {}, "contexts": {}}
        task._retrieval_runtime = runtime
    runtime["datasets"][split] = dataset
    runtime["contexts"][split] = dataset.retrieval_context
    return dataset


def _make_evaluator(task: Any, protocol: EvaluationProtocol) -> RetrievalRecordEvaluator:
    runtime = getattr(task, "_retrieval_runtime", None) or {}
    datasets = runtime.get("datasets", {})
    dataset = datasets.get(getattr(protocol, "split", None))
    return RetrievalRecordEvaluator(task=task, dataset=dataset)


def build_retrieval_descriptor() -> TaskDescriptor:
    """Trusted built-in descriptor factory (called lazily by the assembly only)."""
    return TaskDescriptor(
        name="retrieval",
        description=(
            "Built-in trusted S1-R retrieval task (R1 encodings plus R2 identity "
            "sampling and supervised/metric/joint objectives); no external "
            "plugin/extension sidecar"
        ),
        version="1",
        actions=TaskActions(
            training_step=_training_step,
            validation_step=_validation_step,
            build_dataset=_build_dataset,
            make_evaluator=_make_evaluator,
        ),
        class_policy=ClassPolicy.none(),
        batch_policy=BatchPolicy(count=_retrieval_batch_count, name="retrieval-samples"),
        sampling_policy=SamplingPolicy(
            collate_fn=retrieval_collate,
            shuffle=True,
            drop_last=False,
            name="retrieval-supervised",
        ),
        accepted_model_tasks=(),
        accepted_data_types=(),
        required_batch_fields=("image", "label"),
        required_annotations=("identity",),
        config_validator=validate_retrieval_config,
        supports_ddp=False,
        supports_resume=True,
    )
