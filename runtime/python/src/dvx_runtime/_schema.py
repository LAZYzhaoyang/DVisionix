# -*- coding: utf-8 -*-
"""包 v1 的严格 JSON、路径与字段常量。

本模块只放无副作用的解析/校验原语与已批准契约 v2 的固定字面量；负载语义校验在
``_package``，会话/图签名在 ``_session``。不 import torch/dvisionix/onnx/PIL。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterable

from ._errors import DVXRuntimeError

# ---------------------------------------------------------------------------
# 已批准契约 v2 的固定字面量（builder 与 runtime 各自实现、由测试互锁）
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 1
PACKAGE_KIND = "dvx_model_package"
VERIFICATION_KIND = "dvx_verification"
PREDICTION_KIND = "dvx_prediction"

#: v1 契约定义的五种任务名
KNOWN_TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
    "multi_task_classification",
    "retrieval",
)
#: 本运行版本实现的图外解码（切片 2 起五类全部实现）
SUPPORTED_TASK_TYPES = KNOWN_TASK_TYPES

ENTRY_FOR_TASK = {
    "classification": "predict",
    "detection": "predict",
    "segmentation": "predict",
    "multi_task_classification": "predict",
    "retrieval": "embed",
}
POSTPROCESS_ALGORITHM = {
    "classification": "softmax_topk",
    "detection": "yolo_ltrb_nms",
    "segmentation": "semantic_argmax_nearest",
    "multi_task_classification": "routed_softmax_topk",
    "retrieval": "embedding_identity",
}
PREPROCESS_ALGORITHM = "rgb_stretch"
PREPROCESS_VERSION = 1
POSTPROCESS_VERSION = 1

PREPROCESS_ORDER = {
    "classification": [
        "decode",
        "color_convert",
        "resize",
        "center_crop",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ],
    "retrieval": [
        "decode",
        "color_convert",
        "resize",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ],
    "detection": [
        "decode",
        "color_convert",
        "resize",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ],
    "segmentation": [
        "decode",
        "color_convert",
        "resize",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ],
    "multi_task_classification": [
        "decode",
        "color_convert",
        "resize",
        "center_crop",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ],
}
POSTPROCESS_ORDER = {
    "classification": ["graph_raw", "softmax", "topk", "assemble"],
    "retrieval": ["graph_raw", "validate_embedding", "assemble"],
    "detection": [
        "graph_raw",
        "decode_candidates",
        "class_offset_nms",
        "inverse_transform",
        "assemble",
    ],
    "segmentation": ["graph_raw", "argmax", "nearest_resize", "assemble"],
    "multi_task_classification": ["graph_raw", "route", "softmax", "topk", "assemble"],
}

#: 固定容差（契约 §4）：包不得放宽或改写
TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}

#: S1-R 规范化内容摘要范围（含训练头；不得被别的范围悄悄替代）
MODEL_WEIGHTS_SCOPE = "all_parameters_and_buffers_sha256_conservative_including_training_head"
TRAINING_HEAD_INCLUDED = True

RUNTIME_NAME = "dvx-runtime"
RUNTIME_PYTHON = "3.11"
RUNTIME_OS = "linux"
RUNTIME_ARCH = "x86_64"
RUNTIME_PROVIDER = "CPUExecutionProvider"
RUNTIME_PRECISION = "float32"
#: 依赖交付必须声明的基础发行物；OpenCV 恰选一个发行物（GUI/headless）
REQUIRED_DISTRIBUTIONS = ("numpy", "onnxruntime", "flatbuffers", "protobuf", "packaging")
OPENCV_DISTRIBUTIONS = ("opencv-python", "opencv-python-headless")

#: 预处理/后处理固定字面量（params 闭集校验）
PREPROCESS_PARAM_KEYS = frozenset(
    {
        "decode",
        "source_color",
        "array_color",
        "size_hw",
        "resize",
        "interpolation",
        "coordinates",
        "border",
        "rounding",
        "antialias",
        "crop",
        "pad",
        "scale_op",
        "scale",
        "mean",
        "std",
        "layout",
        "dtype",
        "geometry",
    }
)
POSTPROCESS_PARAM_KEYS = {
    "classification": frozenset(
        {
            "input",
            "class_axis",
            "top_k_max",
            "tie_break",
            "probability_tolerance",
        }
    ),
    "retrieval": frozenset(
        {
            "input",
            "feature_space",
            "embedding_dim",
            "normalization",
            "similarity",
            "norm_target",
            "norm_tolerance",
        }
    ),
    "detection": frozenset(
        {
            "cls_outputs",
            "reg_outputs",
            "strides",
            "topk_per_level",
            "score_threshold",
            "iou_threshold",
            "max_detections",
            "score_activation",
            "reg_activation",
            "grid_offset",
            "ltrb_unit",
            "flatten_order",
            "tie_break",
            "processed_clip",
            "coord_order",
            "class_offset",
            "max_coord_scope",
            "nms_iou_epsilon",
            "nms_suppression",
            "nms_area_plus_one",
            "nms_order",
            "nms_truncation",
            "geometry",
        }
    ),
    "segmentation": frozenset(
        {
            "input",
            "class_axis",
            "tie_break",
            "resize",
            "resize_index",
            "resize_stage",
            "remap",
            "geometry",
        }
    ),
    "multi_task_classification": frozenset(
        {
            "head_order",
            "head_outputs",
            "class_axis",
            "top_k_max",
            "tie_break",
            "probability_tolerance",
            "tasks_none",
            "tasks_given",
            "unknown_head",
            "length_mismatch",
        }
    ),
}

# manifest 根：必填闭集 + 仅可选 metadata
MANIFEST_REQUIRED_KEYS = frozenset(
    {
        "kind",
        "schema_version",
        "task_type",
        "model_id",
        "weights_id",
        "provenance",
        "entries",
        "bounds",
        "preprocess",
        "postprocess",
        "resources",
        "dependencies",
        "checksums",
        "verification",
    }
)
MANIFEST_OPTIONAL_KEYS = frozenset({"metadata"})
PROVENANCE_KEYS = frozenset(
    {
        "model_type",
        "model_structure_sha256",
        "model_weights_sha256",
        "model_weights_scope",
        "config_sha256",
        "preprocess_sha256",
        "producer_version",
        "weight_source",
        "usage",
    }
)
PROVENANCE_OPTIONAL_KEYS = frozenset({"legacy"})
WEIGHT_SOURCES = frozenset({"state_dict", "trainer_checkpoint"})
ENTRY_KEYS = frozenset({"graph", "opset", "inputs", "outputs", "output_path_map"})
TENSOR_KEYS = frozenset({"name", "dtype", "axes", "shape", "semantic"})
TENSOR_OPTIONAL_KEYS = frozenset({"head", "level"})
TENSOR_AXES_RANK = {"NCHW": 4, "NC": 2, "ND": 2}
TENSOR_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
#: 结果 JSON 每图恰含七键
PREDICTION_KEYS = frozenset(
    {"kind", "schema_version", "task_type", "entry", "index", "original_hw", "result"}
)
HEX64_RE = re.compile(r"[0-9a-f]{64}")
SHA256_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
CASE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
#: S1-R legacy descriptor 的已知形状（用于交叉核对，不替代包级 preprocess）
LEGACY_PREPROCESS_DESCRIPTOR_KEYS = frozenset(
    {
        "schema_version",
        "decode",
        "color",
        "resize",
        "crop",
        "pad",
        "normalization",
        "layout",
        "output_dtype",
        "augmentation",
    }
)
LEGACY_PROVENANCE_REQUIRED = frozenset(
    {
        "schema_version",
        "entry",
        "feature_space",
        "embedding_dim",
        "similarity",
        "normalization",
        "preprocessing",
        "model_type",
        "model_id",
        "model_structure_sha256",
        "model_weights_sha256",
        "model_weights_scope",
    }
)
LEGACY_PROVENANCE_KEYS = LEGACY_PROVENANCE_REQUIRED | {
    "training_head_included_in_weight_fingerprint"
}
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


# ---------------------------------------------------------------------------
# 基础判定
# ---------------------------------------------------------------------------
def is_int(value: Any) -> bool:
    """JSON 整数（bool 不算整数）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    """JSON 数值（int/float，不含 bool；有限性另查）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    """有限 JSON 数值；超大整数（如 ``10**400``）不得抛原生 OverflowError。"""
    if not is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def is_finite_float(value: Any) -> bool:
    """精确 JSON float（bool/int 不算）且有限；固定结构中的浮点字段用此判定。"""
    return type(value) is float and math.isfinite(value)


def strict_equal(actual: Any, expected: Any) -> bool:
    """固定结构的“值 + 类型”递归严格比较。

    JSON 的 ``true``/``1``/``1.0`` 在 Python 中可能相等，但 v1 固定结构必须区分
    bool / int / float：bool 必须 ``isinstance(..., bool)``，整数必须 ``is_int``，
    浮点必须精确 ``float``，列表/对象逐项递归；字符串与 None 按精确类型比较。
    这样 ``bgr_to_rgb=1``、``top_k_max=5.0``、``norm_target=true`` 等全部被拒绝。
    """
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, bool) or expected is None or isinstance(expected, (int, float, str)):
        return actual == expected
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            strict_equal(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            strict_equal(actual[key], expected[key]) for key in expected
        )
    return actual == expected


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and HEX64_RE.fullmatch(value) is not None


def is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def fail(
    message: str,
    *,
    stage: str,
    field: str | None = None,
    entry: str | None = None,
    sample_index: int | None = None,
    expected: Any = None,
    actual: Any = None,
    hint: str | None = None,
):
    raise DVXRuntimeError(
        message,
        stage=stage,
        field=field,
        entry=entry,
        sample_index=sample_index,
        expected=expected,
        actual=actual,
        hint=hint,
    )


def check(condition: bool, message: str, **kwargs: Any) -> None:
    if not condition:
        fail(message, **kwargs)


# ---------------------------------------------------------------------------
# 严格 JSON
# ---------------------------------------------------------------------------
class _DuplicateKey(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r}")


def _no_duplicate_pairs(pairs: Iterable[tuple[str, Any]]) -> dict:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _check_finite(value: Any, *, stage: str, field: str, path: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            fail(
                "non-finite JSON number is not allowed",
                stage=stage,
                field=path,
                expected="finite JSON number",
                actual=value,
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, stage=stage, field=field, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, stage=stage, field=field, path=f"{path}[{index}]")


def loads_strict(raw: Any, *, stage: str, field: str) -> Any:
    """严格 UTF-8 JSON：拒绝重复键、NaN/Infinity 与溢出为非有限数的字面量。"""
    if isinstance(raw, str):
        data = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
    else:
        fail(
            "strict JSON input must be bytes or str",
            stage=stage,
            field=field,
            expected="bytes or str",
            actual=type(raw).__name__,
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        fail(
            "JSON is not valid UTF-8",
            stage=stage,
            field=field,
            expected="strict UTF-8",
            actual=f"{type(exc).__name__}: {exc}",
            hint="write the file as UTF-8 (no BOM, no invalid byte sequences)",
        )
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except _DuplicateKey as exc:
        fail(
            "duplicate JSON object key",
            stage=stage,
            field=f"{field}.{exc.key}",
            expected="each object key at most once",
            actual=f"duplicate key {exc.key!r}",
        )
    except ValueError as exc:
        fail(
            "invalid JSON document",
            stage=stage,
            field=field,
            expected="strict UTF-8 JSON without duplicate keys or non-finite numbers",
            actual=f"{type(exc).__name__}: {exc}",
        )
    _check_finite(value, stage=stage, field=field, path=field)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """稳定 UTF-8 JSON：排序键、无空白、拒绝非有限数（S1-R 同规则）。"""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


# ---------------------------------------------------------------------------
# 包根相对 POSIX 路径
# ---------------------------------------------------------------------------
def validate_rel_path(value: Any, *, stage: str, field: str) -> str:
    """校验包根相对 POSIX 路径；返回原串。

    逐段拒绝：空段、``.``、``..``；整体拒绝绝对路径、盘符、反斜线、NUL 与控制字符。
    不在规范化后检查（避免把 ``a/../b`` 当成 ``b`` 放行）。
    """
    if not isinstance(value, str) or value == "":
        fail(
            "package path must be a non-empty string",
            stage=stage,
            field=field,
            expected="package-root relative POSIX path",
            actual=value,
        )
    if value.startswith("/"):
        fail(
            "absolute package path is not allowed",
            stage=stage,
            field=field,
            expected="relative path",
            actual=value,
        )
    if _DRIVE_RE.match(value):
        fail(
            "drive-letter package path is not allowed",
            stage=stage,
            field=field,
            expected="relative path",
            actual=value,
        )
    if "\\" in value:
        fail(
            "backslash in package path is not allowed",
            stage=stage,
            field=field,
            expected="POSIX '/' separators",
            actual=value,
        )
    if any(ord(ch) < 32 or ch == "\x7f" for ch in value):
        fail(
            "control character in package path is not allowed",
            stage=stage,
            field=field,
            expected="printable relative path",
            actual=value,
        )
    if value.endswith("/"):
        fail(
            "package path must name a file, not a directory",
            stage=stage,
            field=field,
            expected="file path without trailing '/'",
            actual=value,
        )
    segments = value.split("/")
    for segment in segments:
        if segment == "":
            fail(
                "empty path segment is not allowed",
                stage=stage,
                field=field,
                expected="non-empty path segments",
                actual=value,
            )
        if segment in (".", ".."):
            fail(
                "'.'/'..' path segments are not allowed",
                stage=stage,
                field=field,
                expected="no '.' or '..' segments",
                actual=value,
            )
    return value


def require_plain_str(value: Any, *, stage: str, field: str, label: str = "string") -> str:
    if not isinstance(value, str):
        fail(
            f"{label} must be a string",
            stage=stage,
            field=field,
            expected="str",
            actual=value,
        )
    return value
