# -*- coding: utf-8 -*-
"""复用既有导出装配的构包计划：能力/权重信任/导出参数/检索 provenance。

不另造训练或推理算法；ONNX 导出复用公开 ``build_model`` 与
``ONNXExporter.export``（显式 ``input_names=["image"]``、trace、opset 17、
``dynamic_batch=True``、``dynamic_size=False``；检索强制
``export.entry: embed``/``output_names=["embedding"]`` 并带同批新权重的 S1-R
legacy provenance）。不自动导入插件或下载预训练权重。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from . import BuildError
from .profiles import REPO_ROOT, RouteProfile

#: 五种获准代表路线的公开模型类（build_model 产物类型必须精确匹配）
MODEL_CLASS_BY_TASK = {
    "classification": "LinearClassifier",
    "detection": "YOLODetector",
    "segmentation": "SegmentationModel",
    "multi_task_classification": "MultiTaskClassifier",
    "retrieval": "EmbeddingModel",
}

_EXPORT_MODULE_NAME = "dvx_s2_build_export"
_export_module = None


def load_export_module():
    """按文件加载 ``tools/export.py``（复用其导出装配函数，不依赖 shell cwd）。"""
    global _export_module
    if _export_module is not None:
        return _export_module
    path = REPO_ROOT / "tools" / "export.py"
    if not path.is_file():
        raise BuildError(
            "tools/export.py is missing; cannot reuse the approved export assembly",
            stage="export",
            field=str(path),
            expected="existing tools/export.py",
        )
    spec = importlib.util.spec_from_file_location(_EXPORT_MODULE_NAME, str(path))
    if spec is None or spec.loader is None:
        raise BuildError("cannot load tools/export.py", stage="export", field=str(path))
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise BuildError(
            "failed to import tools/export.py assembly helpers",
            stage="export",
            field=str(path),
            expected="importable export assembly",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    _export_module = module
    return module


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BuildError(
            "value cannot be serialized as canonical JSON",
            stage="manifest",
            expected="finite JSON-serializable value",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc


def config_sha256(cfg: Any) -> str:
    """已解析配置的稳定摘要（排序键/无空白/拒非有限；不冒充训练 config_hash）。"""
    import hashlib

    payload = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def validate_capabilities(cfg: Any, route: RouteProfile):
    """能力与导出前置：拒绝 embedding 绕过、校验检索前置、解析输入/预处理规格。"""
    from dvisionix.assembly import _is_embedding_model_config

    try:
        embedding_cfg = _is_embedding_model_config(cfg)
    except Exception as exc:
        raise BuildError(
            "cannot resolve the configured model target",
            stage="capabilities",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    if embedding_cfg and route.task_type != "retrieval":
        raise BuildError(
            "embedding_model is only allowed through the trusted retrieval embed plan",
            stage="capabilities",
            field="task_type",
            expected="task_type: retrieval with export.entry: embed",
            actual=route.task_type,
            hint="embedding_model cannot be exported through the generic route",
        )
    if route.task_type == "retrieval":
        from dvisionix.retrieval.pipeline import _validate_retrieval_export_config

        try:
            _validate_retrieval_export_config(cfg)
        except Exception as exc:
            raise BuildError(
                "retrieval export preconditions are not satisfied",
                stage="capabilities",
                field="task",
                expected="valid built-in retrieval embed plan",
                actual=f"{type(exc).__name__}: {exc}",
                hint="fix task/export config; builder does not bypass retrieval validation",
            ) from exc

    export_module = load_export_module()
    try:
        input_shape, normalize, preprocess = export_module.resolve_export_spec(cfg)
    except Exception as exc:
        raise BuildError(
            "failed to resolve the export input/preprocess specification",
            stage="capabilities",
            field="data",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    if preprocess is None:
        raise BuildError(
            "config has no resolvable preprocessing specification",
            stage="capabilities",
            field="task_type",
            expected="classification/retrieval preprocessing spec",
            actual=None,
        )
    if len(input_shape) != 3 or int(input_shape[0]) != 3:
        raise BuildError(
            "approved routes require a 3-channel RGB input",
            stage="capabilities",
            field="model",
            expected="input_shape (3, S, S)",
            actual=list(input_shape),
        )
    if int(input_shape[1]) != int(input_shape[2]):
        raise BuildError(
            "approved routes use a fixed square network input",
            stage="capabilities",
            field="data.image_size",
            expected="S x S",
            actual=list(input_shape[1:]),
        )
    if getattr(preprocess, "task_type", None) != route.task_type:
        raise BuildError(
            "resolved preprocessing task_type does not match the configured route",
            stage="capabilities",
            field="task_type",
            expected=route.task_type,
            actual=getattr(preprocess, "task_type", None),
        )
    image_size = int(input_shape[1])
    if getattr(preprocess, "image_size", None) != image_size:
        raise BuildError(
            "resolved preprocess image_size does not match the exporter input shape",
            stage="capabilities",
            field="data.image_size",
            expected=image_size,
            actual=getattr(preprocess, "image_size", None),
        )
    # 预处理 mean/std 的 6 位十进制规格（manifest/runtime 使用）必须与 PT 实际
    # 变换消费的解析值在 float32 上逐位一致；否则 PT 黄金参考与运行端会漂移，
    # builder 直接拒绝（不放宽验证容差，也不偷换实际归一化）。
    from dvisionix.data.transforms import resolve_normalization

    data_cfg = cfg.get("data") or {}
    try:
        actual_mean, actual_std = resolve_normalization(
            data_cfg.get("mean") if isinstance(data_cfg, Mapping) else None,
            data_cfg.get("std") if isinstance(data_cfg, Mapping) else None,
        )
    except Exception as exc:
        raise BuildError(
            "failed to resolve the training-preprocessing normalization",
            stage="capabilities",
            field="data.mean/std",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    for key, actual_values in (("mean", actual_mean), ("std", actual_std)):
        spec_values = list(getattr(preprocess, key))
        if len(spec_values) != 3 or any(not np.isfinite(np.float32(v)) for v in spec_values):
            raise BuildError(
                f"preprocess {key} must be three finite float32 values",
                stage="capabilities",
                field=f"data.{key}",
                expected="3 finite numbers",
                actual=spec_values,
            )
        if key == "std" and any(float(v) <= 0.0 for v in spec_values):
            raise BuildError(
                "preprocess std must be positive",
                stage="capabilities",
                field="data.std",
                expected="all > 0",
                actual=spec_values,
            )
        for axis, (spec_value, actual_value) in enumerate(zip(spec_values, actual_values)):
            if float(np.float32(spec_value)) != float(np.float32(actual_value)):
                raise BuildError(
                    "manifest preprocess normalization is not float32-identical to the actual PT transform",
                    stage="capabilities",
                    field=f"data.{key}[{axis}]",
                    expected=float(np.float32(actual_value)),
                    actual=float(np.float32(spec_value)),
                    hint="use normalization values whose 6-decimal spec round-trips to the same float32 as the configured value",
                )
    return input_shape, normalize, preprocess, image_size


def build_route_model(cfg: Any, route: RouteProfile):
    """用公开 ``build_model`` 构建获准路线；拒绝 embedding_model 非检索绕过。"""
    from dvisionix.assembly import _is_embedding_model_target
    from dvisionix.models import build_model

    try:
        model = build_model(cfg.model.to_dict())
    except Exception as exc:
        raise BuildError(
            "build_model failed for the configured route",
            stage="model",
            field="model",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    if route.task_type != "retrieval" and _is_embedding_model_target(type(model)):
        raise BuildError(
            "embedding_model config resolved to an embedding model outside the retrieval plan",
            stage="model",
            field="model.type",
            expected=route.model_type,
            actual=type(model).__name__,
        )
    expected_class = MODEL_CLASS_BY_TASK.get(route.task_type)
    if expected_class is None:  # pragma: no cover - route_for 已限定五种路线
        raise BuildError(
            "task_type has no approved representative model class",
            stage="model",
            field="task_type",
            expected=sorted(MODEL_CLASS_BY_TASK),
            actual=route.task_type,
        )
    if type(model).__name__ != expected_class:
        raise BuildError(
            "built model class does not match the approved representative route",
            stage="model",
            field="model.type",
            expected=expected_class,
            actual=type(model).__name__,
            hint="only the approved representative model per task is supported",
        )
    return model


def _is_pure_tensor_state(value: Any, torch_module: Any) -> bool:
    """纯权重映射：顶层 dict/OrderedDict[str, Tensor]，不含任何外壳/非张量值。"""
    return (
        isinstance(value, Mapping)
        and len(value) > 0
        and all(
            isinstance(key, str) and isinstance(item, torch_module.Tensor)
            for key, item in value.items()
        )
    )


def load_weights(model: Any, checkpoint: str, *, trusted: bool) -> str:
    """载入权重并返回 ``weight_source``（``state_dict`` / ``trainer_checkpoint``）。

    信任边界：
    - 默认（``trusted=False``）：只用 ``torch.load(weights_only=True)``，且**仅接受
      纯 tensor mapping**；完整 Trainer 外壳（含 ``model_state_dict`` 或任何非张量
      值）在拆封前拒绝，即使它恰好可被安全模式读出；不会自动重试 trusted。
    - ``trusted=True``：显式允许完整 checkpoint 反序列化（``weights_only=False``），
      接受 ``model_state_dict`` 外壳或纯 state_dict；仍严格匹配模型结构。
    """
    if not isinstance(checkpoint, str) or not checkpoint:
        raise BuildError(
            "--checkpoint must be a non-empty path", stage="args", field="--checkpoint"
        )
    if not Path(checkpoint).is_file():
        raise BuildError(
            "checkpoint file does not exist",
            stage="checkpoint",
            field="--checkpoint",
            expected="existing .pt/.pth checkpoint",
            actual=checkpoint,
        )
    import torch

    from dvisionix.training.checkpoint import strip_wrapper_prefixes

    if not trusted:
        try:
            loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise BuildError(
                "checkpoint cannot be loaded in pure-weights safe mode (weights_only=True)",
                stage="checkpoint",
                field="--checkpoint",
                expected="pure state_dict of tensors (safe serialization)",
                actual=f"{type(exc).__name__}: {exc}",
                hint=(
                    "only a pure state_dict is accepted by default; a full Trainer checkpoint "
                    "carrying non-tensor state requires explicit --trusted after verifying its source"
                ),
            ) from exc
        if not _is_pure_tensor_state(loaded, torch):
            if isinstance(loaded, Mapping):
                detected = sorted(str(key) for key in list(loaded)[:10])
            else:
                detected = type(loaded).__name__
            raise BuildError(
                "checkpoint is not a pure tensor state_dict; full Trainer checkpoint wrappers are rejected before unwrapping",
                stage="checkpoint",
                field="--checkpoint",
                expected="pure mapping str -> Tensor",
                actual=detected,
                hint=(
                    "a safe-readable wrapper such as {'model_state_dict': ...} is still a full "
                    "checkpoint: pass --trusted only after confirming its origin, otherwise save "
                    "torch.save(model.state_dict())"
                ),
            )
        state = loaded
        weight_source = "state_dict"
    else:
        try:
            loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise BuildError(
                "trusted checkpoint cannot be deserialized",
                stage="checkpoint",
                field="--checkpoint",
                expected="readable PyTorch checkpoint",
                actual=f"{type(exc).__name__}: {exc}",
            ) from exc
        if isinstance(loaded, Mapping) and "model_state_dict" in loaded:
            state = loaded["model_state_dict"]
            if not _is_pure_tensor_state(state, torch):
                raise BuildError(
                    "model_state_dict must be a pure tensor mapping",
                    stage="checkpoint",
                    field="--checkpoint.model_state_dict",
                    expected="non-empty mapping str -> Tensor",
                    actual=type(state).__name__,
                )
            weight_source = "trainer_checkpoint"
        elif _is_pure_tensor_state(loaded, torch):
            state = loaded
            weight_source = "state_dict"
        else:
            raise BuildError(
                "trusted checkpoint must be a pure state_dict or contain model_state_dict with only tensors",
                stage="checkpoint",
                field="--checkpoint",
                expected="pure state_dict or Trainer wrapper with model_state_dict",
                actual=type(loaded).__name__,
            )

    try:
        state = strip_wrapper_prefixes(dict(state))
    except Exception as exc:  # pragma: no cover - 防御
        raise BuildError(
            "failed to normalize checkpoint key prefixes",
            stage="checkpoint",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise BuildError(
            "checkpoint does not match the model structure (strict=True)",
            stage="checkpoint",
            field="--checkpoint",
            expected="state_dict keys/shapes exactly matching the built model",
            actual=f"{type(exc).__name__}: {exc}",
            hint="confirm the config matches the weights; builder never loads partial weights",
        ) from exc
    return weight_source


def retrieval_extra(cfg: Any, model: Any, preprocess: Any) -> dict:
    """检索 legacy provenance（与 tools/export.py 同源的 ``result_extra``）。"""
    from dvisionix.retrieval.pipeline import _build_retrieval_provenance

    if (
        preprocess is None
        or not getattr(preprocess, "extra", None)
        or not preprocess.extra.get("fingerprint")
    ):
        raise BuildError(
            "retrieval export requires a complete preprocessing descriptor/fingerprint",
            stage="capabilities",
            field="preprocess",
            expected="retrieval PreprocessSpec with extra.descriptor/fingerprint",
            actual=(preprocess.extra if preprocess is not None else None),
        )
    try:
        provenance = _build_retrieval_provenance(cfg, model, preprocessing=preprocess.extra)
    except Exception as exc:
        raise BuildError(
            "failed to compute the S1-R retrieval provenance",
            stage="provenance",
            actual=f"{type(exc).__name__}: {exc}",
            hint="fix the retrieval config/model; legacy provenance is required for retrieval packages",
        ) from exc
    return {
        "entry": "embed",
        "feature_space": provenance["feature_space"],
        "embedding_dim": provenance["embedding_dim"],
        "similarity": provenance["similarity"],
        "normalization": provenance["normalization"],
        "model_type": provenance["model_type"],
        "model_id": provenance["model_id"],
        "model_structure_sha256": provenance["model_structure_sha256"],
        "model_weights_sha256": provenance["model_weights_sha256"],
        "model_weights_scope": provenance["model_weights_scope"],
        "preprocessing": provenance["preprocessing"],
        "provenance": provenance,
    }


def export_graph(
    model: Any,
    cfg: Any,
    route: RouteProfile,
    *,
    input_shape: tuple,
    normalize: Mapping[str, Any],
    preprocess: Any,
    output_path: str,
    extra: Optional[dict] = None,
):
    """调用既有 ONNXExporter 导出 raw forward（trace/opset 17/动态 batch）。"""
    from dvisionix.export import build_exporter

    try:
        exporter = build_exporter(
            "onnx",
            model,
            input_shape=input_shape,
            device="cpu",
            task_type=cfg.get("task_type"),
            normalize=normalize,
            preprocess=preprocess,
        )
    except Exception as exc:
        raise BuildError(
            "failed to construct the ONNX exporter",
            stage="export",
            field="model",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    export_kwargs: dict[str, Any] = {
        "dynamic_batch": True,
        "dynamic_size": False,
        "opset_version": 17,
        "input_names": ["image"],
        "backend": "trace",
        "simplify": False,
    }
    if route.task_type == "retrieval":
        export_kwargs.update({"output_names": ["embedding"], "result_extra": extra})
    try:
        return exporter.export(output_path, **export_kwargs)
    except Exception as exc:
        raise BuildError(
            "ONNX export failed for the approved route",
            stage="export",
            field="graphs/model.onnx",
            expected="trace export, opset 17, dynamic batch, input_names=['image']",
            actual=f"{type(exc).__name__}: {exc}",
            hint="check the config/model and that onnx is installed in the build environment",
        ) from exc


__all__ = [
    "MODEL_CLASS_BY_TASK",
    "build_route_model",
    "canonical_json_bytes",
    "config_sha256",
    "export_graph",
    "load_export_module",
    "load_weights",
    "retrieval_extra",
    "validate_capabilities",
]
