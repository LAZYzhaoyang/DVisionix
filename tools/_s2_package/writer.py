# -*- coding: utf-8 -*-
"""S2 构包写盘层：ONNX 构建侧硬检查/相对化、清单块、摘要、无覆盖发布与受控验证绑定。

这里只写 staging 内的文件；正式包要么在全部检查（含受控 runtime verify）通过后
通过 ``renameat2(RENAME_NOREPLACE)`` 一次性出现，要么不存在。任何失败不写 sidecar、
不覆盖已有输出、不删除/改写旧导出产物。运行端不依赖本模块；两份实现由测试互锁。
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from . import BuildError
from .profiles import REPO_ROOT, RUNTIME_PROJECT_DIR, RouteProfile

# ---------------------------------------------------------------------------
# 包 v1 固定字面量（与已批准契约 v2 一致；本文件不 import dvx_runtime）
# ---------------------------------------------------------------------------
GRAPH_REL_PATH = "graphs/model.onnx"
MANIFEST_REL_PATH = "manifest.json"
CHECKSUMS_REL_PATH = "checksums.json"
CLASSES_REL_PATH = "resources/classes.json"
CASES_REL_PATH = "verification/cases.json"
PACKAGE_KIND = "dvx_model_package"
SCHEMA_VERSION = 1
VERIFICATION_KIND = "dvx_verification"
TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}
MODEL_WEIGHTS_SCOPE = "all_parameters_and_buffers_sha256_conservative_including_training_head"
RUNTIME_NAME = "dvx-runtime"
RUNTIME_PYTHON = "3.11"
RUNTIME_OS = "linux"
RUNTIME_ARCH = "x86_64"
RUNTIME_PROVIDER = "CPUExecutionProvider"
RUNTIME_PRECISION = "float32"
REQUIRED_DISTRIBUTIONS = (
    "numpy",
    "opencv-python-headless",
    "onnxruntime",
    "flatbuffers",
    "protobuf",
    "packaging",
)
GRAPH_EXPORT_KEYS = (
    "path",
    "format",
    "input_names",
    "input_shapes",
    "output_names",
    "opset",
    "dynamic_axes",
    "preprocess",
    "parity_max_abs_diff",
    "extra",
)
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
    "retrieval": [
        "decode",
        "color_convert",
        "resize",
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
OUTPUT_PATH_MAP = {
    "classification": {"output": "output"},
    "retrieval": {"embedding": "output"},
}
ENTRY_FOR_TASK = {
    "classification": "predict",
    "detection": "predict",
    "segmentation": "predict",
    "multi_task_classification": "predict",
    "retrieval": "embed",
}
BATCH_DIM_NAME = "batch_size"
HEADS_NAMES_KEY = "heads"
DETECTION_CLS_FORMAT = "cls_{level}"
DETECTION_REG_FORMAT = "reg_{level}"
#: case id 规则（与运行端 _schema.CASE_ID_RE 一致）
_CASE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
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
USAGE = (
    "Read-only local CPU inference and golden verification with dvx-runtime; "
    "verification cases are newly generated synthetic samples; this package is not "
    "a training checkpoint, not an evaluation report, and does not redistribute "
    "third-party data or weights."
)
PROBE_ENV_VAR = "DVX_RUNTIME_PYTHON"
_PROBE_PYTHON = (
    "import importlib.metadata as metadata\n"
    "import importlib.util as util\n"
    "import json\n"
    "import sys\n"
    "out = {'ok': False}\n"
    "try:\n"
    "    import dvx_runtime\n"
    "    import cv2\n"
    "    import numpy as np\n"
    "    import onnxruntime as ort\n"
    "    out['runtime_version'] = getattr(dvx_runtime, '__version__', None)\n"
    "    try:\n"
    "        out['dist_version'] = metadata.version('dvx-runtime')\n"
    "    except metadata.PackageNotFoundError:\n"
    "        out['dist_version'] = None\n"
    "    out['file'] = getattr(dvx_runtime, '__file__', None)\n"
    "    out['python'] = [sys.version_info.major, sys.version_info.minor]\n"
    "    out['forbidden_modules'] = [\n"
    "        name\n"
    "        for name in ('torch', 'torchvision', 'dvisionix', 'onnx', 'PIL')\n"
    "        if util.find_spec(name) is not None\n"
    "    ]\n"
    "    try:\n"
    "        out['gui_opencv'] = metadata.version('opencv-python')\n"
    "    except metadata.PackageNotFoundError:\n"
    "        out['gui_opencv'] = None\n"
    "    out['ort_providers'] = list(ort.get_available_providers())\n"
    "    out['ort_device'] = ort.get_device()\n"
    "    out['ok'] = True\n"
    "except BaseException as exc:\n"
    "    out['error'] = type(exc).__name__ + ': ' + str(exc)\n"
    "print(json.dumps(out, sort_keys=True))\n"
)


# ---------------------------------------------------------------------------
# 基础：canonical JSON / 严格解析 / 文件写入
# ---------------------------------------------------------------------------
def canonical_json_bytes(value: Any) -> bytes:
    """稳定 UTF-8 JSON（排序键、无空白、拒非有限值）；用于摘要与 preprocess_sha256。"""
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise BuildError(
            "value cannot be serialized as canonical JSON",
            stage="package",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    return text.encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def compact_json_bytes(value: Any) -> bytes:
    """文件用紧凑 JSON（稳定键顺序）+ 末尾换行。"""
    return canonical_json_bytes(value) + b"\n"


def _strict_parse(raw: bytes, *, stage: str, field: str) -> Any:
    """严格 UTF-8 JSON：重复键/NaN/Infinity/溢出非有限数均拒绝。"""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant {token!r}")

    def _finite_float(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return value

    def _pairs(pairs: Any) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(
            "value is not strict UTF-8 JSON",
            stage=stage,
            field=field,
            expected="strict UTF-8 JSON without duplicate keys or non-finite numbers",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc


def _write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


def _write_json(path: str, payload: Any, *, stage: str, field: str) -> bytes:
    try:
        data = compact_json_bytes(payload)
    except BuildError as exc:
        raise BuildError(
            "cannot serialize package JSON",
            stage=stage,
            field=field,
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    _write_bytes(path, data)
    return data


def _hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """有限数值；超大整数（如 ``10**400``）不得抛原生 ``OverflowError``。"""
    if not _is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _rel_path_ok(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or value.startswith("/"):
        return False
    segments = value.split("/")
    return all(segment not in ("", ".", "..") for segment in segments)


# ---------------------------------------------------------------------------
# 清单块（与运行端独立实现同一已批准契约）
# ---------------------------------------------------------------------------
def build_preprocess_block(preprocess: Any, *, task_type: str, image_size: int) -> dict:
    """从已解析的 PreprocessSpec 构造 manifest.preprocess（rgb_stretch/v1）。"""
    if task_type not in PREPROCESS_ORDER:
        raise BuildError(
            "manifest preprocess task_type is not one of the five approved routes",
            stage="manifest",
            field="task_type",
            expected=sorted(PREPROCESS_ORDER),
            actual=task_type,
        )
    if getattr(preprocess, "task_type", None) not in (None, task_type):
        raise BuildError(
            "resolved preprocessing task_type does not match the manifest task_type",
            stage="manifest",
            field="preprocess.task_type",
            expected=task_type,
            actual=getattr(preprocess, "task_type", None),
        )
    if not _is_plain_int(image_size) or image_size < 1:
        raise BuildError(
            "image_size must be a positive integer",
            stage="manifest",
            field="preprocess.params.size_hw",
            expected="int >= 1",
            actual=image_size,
        )
    mean = [float(v) for v in getattr(preprocess, "mean", ())]
    std = [float(v) for v in getattr(preprocess, "std", ())]
    if len(mean) != 3 or len(std) != 3:
        raise BuildError(
            "preprocess mean/std must be three numbers",
            stage="manifest",
            field="preprocess.params.mean/std",
            expected="[r, g, b]",
            actual={"mean": mean, "std": std},
        )
    if any(not _is_finite_number(v) for v in mean + std) or any(v <= 0.0 for v in std):
        raise BuildError(
            "preprocess mean/std must be finite and std positive",
            stage="manifest",
            field="preprocess.params.mean/std",
            expected="finite floats, std > 0",
            actual={"mean": mean, "std": std},
        )
    # 分类/多任务同尺寸中心裁剪恒等；检测/分割不做裁剪；检索仍无裁剪。
    crop_identity = task_type in ("classification", "multi_task_classification")
    crop = (
        {
            "enabled": True,
            "type": "center_crop",
            "size_hw": [image_size, image_size],
            "identity": True,
        }
        if crop_identity
        else {"enabled": False}
    )
    # 普通任务乘 scale=1/255；检索按原实现除 255.0（不把除法近似成乘法）
    if task_type == "retrieval":
        scale_op, scale = "divide", 255.0
    else:
        scale_op, scale = "multiply", 1.0 / 255.0
    return {
        "algorithm": "rgb_stretch",
        "version": 1,
        "order": list(PREPROCESS_ORDER[task_type]),
        "params": {
            "decode": {
                "library": "cv2",
                "op": "imread",
                "flags": "IMREAD_COLOR",
                "bgr_to_rgb": True,
            },
            "source_color": "BGR",
            "array_color": "RGB",
            "size_hw": [image_size, image_size],
            "resize": {"mode": "stretch", "antialias": False},
            "interpolation": "INTER_LINEAR",
            "coordinates": "pixel_center_half_offset",
            "border": "replicate",
            "rounding": "opencv_uint8_inter_linear",
            "antialias": False,
            "crop": crop,
            "pad": {"enabled": False},
            "scale_op": scale_op,
            "scale": scale,
            "mean": mean,
            "std": std,
            "layout": "CHW",
            "dtype": "float32",
            "geometry": {
                "scale": "processed_hw_over_original_hw",
                "offset_hw": [0, 0],
                "letterbox": False,
            },
        },
    }


def _is_positive_plain_int(value: Any) -> bool:
    return _is_plain_int(value) and value >= 1


def _validate_heads(heads: Any) -> list[str]:
    """校验多任务有序头表 ``[(name, num_classes), ...]``；返回头名顺序。"""
    if not isinstance(heads, (list, tuple)) or not heads:
        raise BuildError(
            "multi-task postprocess requires a non-empty ordered head table",
            stage="manifest",
            field="postprocess.params.head_order",
            expected="non-empty ordered [(name, num_classes), ...]",
            actual=heads,
        )
    from .profiles import HEAD_NAME_RE

    names: list[str] = []
    for item in heads:
        if isinstance(item, Mapping):
            name = item.get("name")
            count = item.get("num_classes")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            name, count = item
        else:
            name, count = None, None
        if not isinstance(name, str) or HEAD_NAME_RE.fullmatch(name) is None:
            raise BuildError(
                "multi-task head name must be a valid tensor identifier",
                stage="manifest",
                field="postprocess.params.head_order",
                expected="[A-Za-z_][A-Za-z0-9_]{0,127}",
                actual=name,
            )
        if not _is_positive_plain_int(count):
            raise BuildError(
                "multi-task head num_classes must be a positive integer",
                stage="manifest",
                field=f"postprocess.params.head_order.{name}",
                expected="int >= 1",
                actual=count,
            )
        if name in names:
            raise BuildError(
                "duplicate multi-task head name",
                stage="manifest",
                field="postprocess.params.head_order",
                expected="unique head names",
                actual=name,
            )
        names.append(name)
    return names


def _build_detection_postprocess_params(detection_params: Mapping[str, Any] | None) -> dict:
    """构造检测 ``yolo_ltrb_nms`` 的固定参数；阈值/步长来自已核实配置与模型。"""
    if not isinstance(detection_params, Mapping):
        raise BuildError(
            "detection postprocess requires resolved detection parameters",
            stage="manifest",
            field="postprocess.params",
            expected="strides/topk_per_level/score_threshold/iou_threshold/max_detections",
            actual=detection_params,
        )
    strides = detection_params.get("strides")
    if (
        not isinstance(strides, (list, tuple))
        or not strides
        or any(not _is_positive_plain_int(value) for value in strides)
    ):
        raise BuildError(
            "detection strides must be a non-empty list of positive integers",
            stage="manifest",
            field="postprocess.params.strides",
            expected="positive ints",
            actual=strides,
        )
    topk = detection_params.get("topk_per_level")
    if not _is_positive_plain_int(topk):
        raise BuildError(
            "detection topk_per_level must be a positive integer",
            stage="manifest",
            field="postprocess.params.topk_per_level",
            expected="int >= 1",
            actual=topk,
        )
    score = detection_params.get("score_threshold")
    iou = detection_params.get("iou_threshold")
    for name, value in (("score_threshold", score), ("iou_threshold", iou)):
        if not _is_finite_number(value) or not (0.0 <= float(value) <= 1.0):
            raise BuildError(
                f"detection {name} must be a finite number in [0, 1]",
                stage="manifest",
                field=f"postprocess.params.{name}",
                expected="finite number in [0, 1]",
                actual=value,
            )
    max_detections = detection_params.get("max_detections")
    if not _is_positive_plain_int(max_detections):
        raise BuildError(
            "detection max_detections must be a positive integer",
            stage="manifest",
            field="postprocess.params.max_detections",
            expected="int >= 1",
            actual=max_detections,
        )
    levels = len(strides)
    tie_break = "score_descending_then_level_ascending_then_flat_index_ascending"
    return {
        "cls_outputs": [DETECTION_CLS_FORMAT.format(level=index) for index in range(levels)],
        "reg_outputs": [DETECTION_REG_FORMAT.format(level=index) for index in range(levels)],
        "strides": [int(value) for value in strides],
        "topk_per_level": int(topk),
        "score_threshold": float(score),
        "iou_threshold": float(iou),
        "max_detections": int(max_detections),
        "score_activation": "sigmoid",
        "reg_activation": "none",
        "grid_offset": 0.5,
        "ltrb_unit": "stride",
        "flatten_order": "location_major_then_class",
        "tie_break": tie_break,
        "processed_clip": {"min": 0, "max": "S"},
        "coord_order": "xyxy",
        "class_offset": "label_times_max_coord_plus_one",
        "max_coord_scope": "per_image_retained_candidates_all_four_coords",
        "nms_iou_epsilon": 1e-8,
        "nms_suppression": "iou_greater_than_threshold",
        "nms_area_plus_one": False,
        "nms_order": tie_break,
        "nms_truncation": "max_detections",
        "geometry": {
            "scale": "processed_hw_over_original_hw",
            "offset_hw": [0, 0],
            "letterbox": False,
        },
    }


def build_postprocess_block(
    task_type: str,
    *,
    feature_space: str | None = None,
    embedding_dim: int | None = None,
    detection_params: Mapping[str, Any] | None = None,
    heads: Sequence[tuple[str, int]] | None = None,
) -> dict:
    """构造 manifest.postprocess（五类）。

    检索必须给 feature_space 与 embedding_dim；检测必须给真实阈值/步长参数；
    多任务必须给 ``[(head_name, num_classes), ...]`` 有序头表。
    """
    if task_type == "classification":
        return {
            "algorithm": "softmax_topk",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "input": "output",
                "class_axis": -1,
                "top_k_max": 5,
                "tie_break": "score_descending_then_id_ascending",
                "probability_tolerance": dict(TOLERANCE),
            },
        }
    if task_type == "retrieval":
        if not isinstance(feature_space, str) or not feature_space.strip():
            raise BuildError(
                "retrieval feature_space must be a non-empty string",
                stage="manifest",
                field="postprocess.params.feature_space",
                expected="non-empty semantic name",
                actual=feature_space,
            )
        if not _is_plain_int(embedding_dim) or embedding_dim <= 0:
            raise BuildError(
                "retrieval embedding_dim must be a positive integer",
                stage="manifest",
                field="postprocess.params.embedding_dim",
                expected="int > 0",
                actual=embedding_dim,
            )
        return {
            "algorithm": "embedding_identity",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "input": "embedding",
                "feature_space": feature_space,
                "embedding_dim": embedding_dim,
                "normalization": "l2",
                "similarity": "cosine",
                "norm_target": 1.0,
                "norm_tolerance": dict(TOLERANCE),
            },
        }
    if task_type == "detection":
        return {
            "algorithm": "yolo_ltrb_nms",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": _build_detection_postprocess_params(detection_params),
        }
    if task_type == "segmentation":
        return {
            "algorithm": "semantic_argmax_nearest",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "input": "output",
                "class_axis": 1,
                "tie_break": "lowest_class_id",
                "resize": "nearest",
                "resize_index": "floor(dst*src_size/dst_size)",
                "resize_stage": "after_argmax",
                "remap": "none",
                "geometry": {
                    "scale": "processed_hw_over_original_hw",
                    "offset_hw": [0, 0],
                    "letterbox": False,
                },
            },
        }
    if task_type == "multi_task_classification":
        head_order = _validate_heads(heads)
        return {
            "algorithm": "routed_softmax_topk",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "head_order": list(head_order),
                "head_outputs": {name: name for name in head_order},
                "class_axis": -1,
                "top_k_max": 5,
                "tie_break": "score_descending_then_id_ascending",
                "probability_tolerance": dict(TOLERANCE),
                "tasks_none": "all_heads_in_class_order",
                "tasks_given": "one_head_per_sample_positional",
                "unknown_head": "reject_before_inference",
                "length_mismatch": "reject_before_inference",
            },
        }
    raise BuildError(
        "manifest postprocess task_type is not one of the five approved routes",
        stage="manifest",
        field="task_type",
        expected=sorted(POSTPROCESS_ORDER),
        actual=task_type,
    )


def build_resources_block(task_type: str) -> list[dict]:
    if task_type in (
        "classification",
        "detection",
        "segmentation",
        "multi_task_classification",
    ):
        return [{"role": "classes", "path": CLASSES_REL_PATH}]
    if task_type == "retrieval":
        return []
    raise BuildError(
        "manifest resources task_type is not one of the five approved routes",
        stage="manifest",
        field="task_type",
        expected=sorted(ENTRY_FOR_TASK),
        actual=task_type,
    )


def expected_output_layout(
    task_type: str,
    *,
    image_size: int,
    class_count: int | None = None,
    detection_params: Mapping[str, Any] | None = None,
    heads: Sequence[tuple[str, int]] | None = None,
    embedding_dim: int | None = None,
) -> list[dict[str, Any]]:
    """返回五类路线期望的图输出布局（名称/路径/轴/语义/形状尾部/层号或头名）。

    名称与路径直接对应导出器 ``_flatten_outputs`` 的实际输出：分类 ``output``、
    检索 ``embedding``（路径 ``output``）、分割 ``output``、检测 ``cls_i/reg_i``
    （路径 ``cls[i]/reg[i]``）、多任务按 ``model.heads`` 顺序的每个头名（路径同名）。
    检测/分割的形状尾部来自构包时固定的 S、strides 与类别数（图符号维由运行端
    逐批核对）；多任务/分类的通道维必须与类别表一致。
    """
    if task_type not in ENTRY_FOR_TASK:
        raise BuildError(
            "task_type has no approved output layout",
            stage="manifest",
            field="task_type",
            expected=sorted(ENTRY_FOR_TASK),
            actual=task_type,
        )
    if not _is_positive_plain_int(image_size):
        raise BuildError(
            "output layout requires a positive image_size",
            stage="manifest",
            field="entries.inputs[0].shape",
            expected="int >= 1",
            actual=image_size,
        )
    if task_type in ("classification", "segmentation", "detection") and not _is_positive_plain_int(
        class_count
    ):
        raise BuildError(
            "route requires a positive class count for its output layout",
            stage="manifest",
            field="entries.outputs",
            expected="int >= 1",
            actual=class_count,
        )
    if task_type == "classification":
        return [
            {
                "name": "output",
                "path": "output",
                "axes": "NC",
                "semantic": "logits",
                "shape_suffix": [int(class_count)],
            }
        ]
    if task_type == "retrieval":
        if not _is_positive_plain_int(embedding_dim):
            raise BuildError(
                "retrieval output layout requires a positive embedding dimension",
                stage="manifest",
                field="entries.outputs[0].shape[1]",
                expected="int >= 1",
                actual=embedding_dim,
            )
        return [
            {
                "name": "embedding",
                "path": "output",
                "axes": "ND",
                "semantic": "embedding",
                "shape_suffix": [int(embedding_dim)],
            }
        ]
    if task_type == "segmentation":
        return [
            {
                "name": "output",
                "path": "output",
                "axes": "NCHW",
                "semantic": "semantic_logits",
                "shape_suffix": [int(class_count), int(image_size), int(image_size)],
            }
        ]
    if task_type == "detection":
        if not isinstance(detection_params, Mapping):
            raise BuildError(
                "detection output layout requires resolved detection parameters",
                stage="manifest",
                field="postprocess.params",
                actual=detection_params,
            )
        strides = detection_params.get("strides")
        if not isinstance(strides, (list, tuple)) or not strides:
            raise BuildError(
                "detection output layout requires non-empty strides",
                stage="manifest",
                field="postprocess.params.strides",
                actual=strides,
            )
        layout: list[dict[str, Any]] = []
        grids: list[int] = []
        for level, stride in enumerate(strides):
            if not _is_positive_plain_int(stride) or image_size % int(stride) != 0:
                raise BuildError(
                    "detection stride must divide the fixed square input size",
                    stage="manifest",
                    field=f"postprocess.params.strides[{level}]",
                    expected=f"positive divisor of {image_size}",
                    actual=stride,
                )
            grid = image_size // int(stride)
            grids.append(grid)
        for level, grid in enumerate(grids):
            layout.append(
                {
                    "name": DETECTION_CLS_FORMAT.format(level=level),
                    "path": f"cls[{level}]",
                    "axes": "NCHW",
                    "semantic": "detection_raw",
                    "shape_suffix": [int(class_count), grid, grid],
                    "level": level,
                }
            )
        for level, grid in enumerate(grids):
            layout.append(
                {
                    "name": DETECTION_REG_FORMAT.format(level=level),
                    "path": f"reg[{level}]",
                    "axes": "NCHW",
                    "semantic": "detection_raw",
                    "shape_suffix": [4, grid, grid],
                    "level": level,
                }
            )
        return layout
    # multi_task_classification
    _validate_heads(heads)
    return [
        {
            "name": str(name),
            "path": str(name),
            "axes": "NC",
            "semantic": "logits",
            "shape_suffix": [int(count)],
            "head": str(name),
        }
        for name, count in heads
    ]


def expected_output_path_map(layout: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """从输出布局生成 ``output_path_map``（实际名 -> 原导出访问路径）。"""
    result: dict[str, str] = {}
    for spec in layout:
        name = spec["name"]
        if name in result:
            raise BuildError(
                "output layout has duplicate output names",
                stage="manifest",
                field="entries.output_path_map",
                expected="unique output names",
                actual=name,
            )
        result[str(name)] = str(spec["path"])
    return result


def build_dependencies_block(*, runtime_version: str, distributions: Mapping[str, str]) -> dict:
    if not isinstance(runtime_version, str) or not runtime_version:
        raise BuildError(
            "runtime version must be non-empty",
            stage="manifest",
            field="dependencies.runtime.version",
            actual=runtime_version,
        )
    names = list(distributions) if isinstance(distributions, Mapping) else []
    if sorted(names) != sorted(REQUIRED_DISTRIBUTIONS):
        raise BuildError(
            "runtime distributions must be exactly the locked runtime closure",
            stage="manifest",
            field="dependencies.distributions",
            expected=list(REQUIRED_DISTRIBUTIONS),
            actual=sorted(names),
        )
    clean: dict[str, str] = {}
    for name in REQUIRED_DISTRIBUTIONS:
        version = distributions[name]
        if not isinstance(version, str) or not version:
            raise BuildError(
                "distribution version must be a non-empty string",
                stage="manifest",
                field=f"dependencies.distributions.{name}",
                actual=version,
            )
        clean[name] = version
    if "opencv-python-headless" not in clean:
        raise BuildError(
            "runtime must pin opencv-python-headless",
            stage="manifest",
            field="dependencies.distributions",
            expected="opencv-python-headless",
            actual=sorted(clean),
        )
    return {
        "runtime": {"name": RUNTIME_NAME, "version": runtime_version},
        "python": RUNTIME_PYTHON,
        "os": RUNTIME_OS,
        "arch": RUNTIME_ARCH,
        "provider": RUNTIME_PROVIDER,
        "precision": RUNTIME_PRECISION,
        "distributions": clean,
    }


def validate_legacy_provenance(
    legacy: Any,
    *,
    model_type: str,
    structure_sha256: str,
    weights_sha256: str,
    weights_scope: str,
    feature_space: str,
    embedding_dim: int,
    preprocessing: Mapping[str, Any],
    expected_descriptor_size: int,
) -> None:
    """构包侧交叉核对 S1-R legacy provenance（运行端会再次独立核对）。"""
    stage = "provenance"
    if not isinstance(legacy, Mapping):
        raise BuildError(
            "S1-R legacy provenance must be an object",
            stage=stage,
            field="legacy.s1r",
            expected="object",
            actual=type(legacy).__name__,
        )
    missing = sorted(LEGACY_PROVENANCE_REQUIRED - set(legacy))
    extra = sorted(set(legacy) - LEGACY_PROVENANCE_KEYS)
    if missing or extra:
        raise BuildError(
            "legacy provenance does not have the S1-R schema shape",
            stage=stage,
            field="legacy.s1r",
            expected=sorted(LEGACY_PROVENANCE_KEYS),
            actual={"missing": missing, "unknown": extra},
        )
    checks = [
        ("schema_version", 1, legacy["schema_version"]),
        ("entry", "embed", legacy["entry"]),
        ("feature_space", feature_space, legacy["feature_space"]),
        ("embedding_dim", embedding_dim, legacy["embedding_dim"]),
        ("similarity", "cosine", legacy["similarity"]),
        ("normalization", "l2", legacy["normalization"]),
        ("model_type", model_type, legacy["model_type"]),
        ("model_structure_sha256", structure_sha256, legacy["model_structure_sha256"]),
        ("model_weights_sha256", weights_sha256, legacy["model_weights_sha256"]),
        ("model_weights_scope", weights_scope, legacy["model_weights_scope"]),
        ("model_id", f"{model_type}:{weights_sha256}", legacy["model_id"]),
    ]
    for label, expected, actual in checks:
        if actual != expected:
            raise BuildError(
                f"legacy provenance cross-check failed: {label}",
                stage=stage,
                field=f"legacy.s1r.{label}",
                expected=expected,
                actual=actual,
            )
    if legacy.get("training_head_included_in_weight_fingerprint") is not True:
        raise BuildError(
            "legacy provenance must record the conservative training-head weight scope",
            stage=stage,
            field="legacy.s1r.training_head_included_in_weight_fingerprint",
            expected=True,
            actual=legacy.get("training_head_included_in_weight_fingerprint"),
        )
    if weights_scope != MODEL_WEIGHTS_SCOPE:
        raise BuildError(
            "model weight scope is not the approved conservative scope",
            stage=stage,
            field="provenance.model_weights_scope",
            expected=MODEL_WEIGHTS_SCOPE,
            actual=weights_scope,
        )
    if not isinstance(preprocessing, Mapping):
        raise BuildError(
            "preprocessing must be an object",
            stage=stage,
            field="legacy.s1r.preprocessing",
            expected="object",
            actual=type(preprocessing).__name__,
        )
    descriptor = preprocessing.get("descriptor")
    fingerprint = preprocessing.get("fingerprint")
    if not isinstance(descriptor, Mapping) or set(descriptor) != LEGACY_PREPROCESS_DESCRIPTOR_KEYS:
        raise BuildError(
            "legacy preprocessing descriptor does not have the S1-R shape",
            stage=stage,
            field="legacy.s1r.preprocessing.descriptor",
            expected=sorted(LEGACY_PREPROCESS_DESCRIPTOR_KEYS),
            actual=(
                sorted(descriptor) if isinstance(descriptor, Mapping) else type(descriptor).__name__
            ),
        )
    if not _hex64(fingerprint) or fingerprint != canonical_sha256(descriptor):
        raise BuildError(
            "legacy preprocessing fingerprint does not match its descriptor",
            stage=stage,
            field="legacy.s1r.preprocessing.fingerprint",
            expected=canonical_sha256(descriptor),
            actual=fingerprint,
        )
    if descriptor["schema_version"] != "s1r-preprocess-v1":
        raise BuildError(
            "legacy preprocessing schema_version must be 's1r-preprocess-v1'",
            stage=stage,
            field="legacy.s1r.preprocessing.descriptor.schema_version",
            expected="s1r-preprocess-v1",
            actual=descriptor["schema_version"],
        )
    resize = descriptor["resize"]
    if (
        not isinstance(resize, Mapping)
        or resize.get("height") != expected_descriptor_size
        or resize.get("width") != expected_descriptor_size
        or resize.get("aspect_ratio") != "stretch"
        or resize.get("interpolation") != "INTER_LINEAR"
        or resize.get("op") != "cv2.resize"
        or resize.get("antialias") is not False
        or descriptor.get("crop") is not None
        or descriptor.get("pad") is not None
        or descriptor.get("augmentation") is not None
    ):
        raise BuildError(
            "legacy retrieval preprocessing descriptor does not match the approved template",
            stage=stage,
            field="legacy.s1r.preprocessing.descriptor",
            expected="stretch resize to (S,S), no crop/pad/augmentation",
            actual={"resize": dict(resize) if isinstance(resize, Mapping) else resize},
        )
    normalization = descriptor["normalization"]
    if (
        not isinstance(normalization, Mapping)
        or normalization.get("scale") != "1/255"
        or normalization.get("formula") != "(pixel/255 - mean) / std"
        or normalization.get("dtype") != "float32"
    ):
        raise BuildError(
            "legacy normalization declaration is not the approved formula",
            stage=stage,
            field="legacy.s1r.preprocessing.descriptor.normalization",
            actual=(dict(normalization) if isinstance(normalization, Mapping) else normalization),
        )
    if legacy["preprocessing"] != preprocessing:
        raise BuildError(
            "legacy provenance preprocessing must equal the manifest preprocess extra",
            stage=stage,
            field="legacy.s1r.preprocessing",
            expected="same descriptor/fingerprint as the exported graph",
            actual="different",
        )


def build_provenance_block(
    *,
    model_type: str,
    structure_sha256: str,
    weights_sha256: str,
    weights_scope: str,
    config_sha256: str,
    preprocess_block: Mapping[str, Any],
    producer_version: str,
    weight_source: str,
    legacy: Mapping[str, Any] | None = None,
) -> dict:
    """构造根 provenance（检索含 legacy.s1r 原样副本）。"""
    stage = "provenance"
    for label, value in (
        ("structure", structure_sha256),
        ("weights", weights_sha256),
        ("config", config_sha256),
    ):
        if not _hex64(value):
            raise BuildError(
                f"{label} sha256 must be 64 lowercase hex digits",
                stage=stage,
                field=f"provenance.{label}_sha256",
                expected="64 lowercase hex",
                actual=value,
            )
    if not isinstance(model_type, str) or not model_type:
        raise BuildError(
            "model_type must be non-empty",
            stage=stage,
            field="provenance.model_type",
            actual=model_type,
        )
    if weights_scope != MODEL_WEIGHTS_SCOPE:
        raise BuildError(
            "model weight scope is not the approved conservative scope",
            stage=stage,
            field="provenance.model_weights_scope",
            expected=MODEL_WEIGHTS_SCOPE,
            actual=weights_scope,
        )
    if weight_source not in ("state_dict", "trainer_checkpoint"):
        raise BuildError(
            "weight_source is not one of the approved sources",
            stage=stage,
            field="provenance.weight_source",
            expected=["state_dict", "trainer_checkpoint"],
            actual=weight_source,
        )
    if not isinstance(producer_version, str) or not producer_version:
        raise BuildError(
            "producer_version must be non-empty",
            stage=stage,
            field="provenance.producer_version",
            actual=producer_version,
        )
    provenance: dict[str, Any] = {
        "model_type": model_type,
        "model_structure_sha256": structure_sha256,
        "model_weights_sha256": weights_sha256,
        "model_weights_scope": weights_scope,
        "config_sha256": config_sha256,
        "preprocess_sha256": canonical_sha256(dict(preprocess_block)),
        "producer_version": producer_version,
        "weight_source": weight_source,
        "usage": USAGE,
    }
    if legacy is not None:
        copied = json.loads(json.dumps(dict(legacy), ensure_ascii=False, allow_nan=False))
        provenance["legacy"] = {"s1r": copied}
    return provenance


def build_manifest(
    *,
    task_type: str,
    provenance: Mapping[str, Any],
    entries: Mapping[str, Any],
    preprocess_block: Mapping[str, Any],
    postprocess_block: Mapping[str, Any],
    resources: Sequence[Mapping[str, Any]],
    dependencies: Mapping[str, Any],
) -> dict:
    """组装 manifest（checksums/verification 固定引用；Builder 不写 metadata）。"""
    if (
        provenance.get("model_structure_sha256") is None
        or provenance.get("model_weights_sha256") is None
    ):
        raise BuildError(
            "provenance must carry both content/structure digests",
            stage="manifest",
            field="provenance",
        )
    manifest = {
        "kind": PACKAGE_KIND,
        "schema_version": SCHEMA_VERSION,
        "task_type": task_type,
        "model_id": "sha256:" + str(provenance["model_structure_sha256"]),
        "weights_id": "sha256:" + str(provenance["model_weights_sha256"]),
        "provenance": dict(provenance),
        "entries": dict(entries),
        "bounds": {"B": [1, 4]},
        "preprocess": dict(preprocess_block),
        "postprocess": dict(postprocess_block),
        "resources": [dict(resource) for resource in resources],
        "dependencies": dict(dependencies),
        "checksums": CHECKSUMS_REL_PATH,
        "verification": CASES_REL_PATH,
    }
    if task_type not in ENTRY_FOR_TASK:
        raise BuildError(
            "manifest task_type is not one of the five approved routes",
            stage="manifest",
            field="task_type",
            expected=sorted(ENTRY_FOR_TASK),
            actual=task_type,
        )
    if list(manifest["entries"]) != [ENTRY_FOR_TASK[task_type]]:
        raise BuildError(
            "entry name does not match the task type",
            stage="manifest",
            field="entries",
            expected=ENTRY_FOR_TASK[task_type],
            actual=list(manifest["entries"]),
        )
    return manifest


# ---------------------------------------------------------------------------
# ONNX 构建侧硬检查与路径相对化
# ---------------------------------------------------------------------------
def _export_record_fail(message: str, *, field: str, expected: Any = None, actual: Any = None):
    raise BuildError(
        message,
        stage="graph",
        field=field,
        expected=expected,
        actual=actual,
        hint="graph metadata must come from the approved ONNXExporter export record",
    )


def _normalize_axis_keys(value: Any) -> Any:
    """ExportResult.to_dict() 保留 int 轴键，JSON 往返后变字符串；统一按字符串核对。"""
    if not isinstance(value, dict):
        return value
    normalized: dict[str, Any] = {}
    for name, axes in value.items():
        if isinstance(axes, dict):
            normalized[str(name)] = {str(axis): label for axis, label in axes.items()}
        else:
            normalized[str(name)] = axes
    return normalized


def _check_dynamic_axes(record: Mapping[str, Any], *, output_names: Sequence[str]) -> None:
    dynamic_axes = _normalize_axis_keys(record["dynamic_axes"])
    if not isinstance(dynamic_axes, dict) or set(dynamic_axes) != set(
        ["image"] + list(output_names)
    ):
        _export_record_fail(
            "export dynamic_axes must cover the input and every output",
            field="dvisionix_export.dynamic_axes",
            expected=sorted(["image"] + list(output_names)),
            actual=(
                sorted(dynamic_axes)
                if isinstance(dynamic_axes, dict)
                else type(dynamic_axes).__name__
            ),
        )
    for name in ["image"] + list(output_names):
        if dynamic_axes[name] != {"0": "batch_size"}:
            _export_record_fail(
                "only batch axis 0 may be dynamic",
                field=f"dvisionix_export.dynamic_axes.{name}",
                expected={"0": "batch_size"},
                actual=dynamic_axes[name],
            )


def _validate_export_record(
    record: Any,
    *,
    route: RouteProfile,
    expected_path: str,
    output_names: Sequence[str],
    expected_path_map: Mapping[str, str],
    image_size: int,
    expected_preprocess: Mapping[str, Any],
    expected_extra: Mapping[str, Any] | None,
) -> None:
    """核对 ExportResult/ONNX metadata 的共同字段（不含 normalize_*）。"""
    if not isinstance(record, dict) or sorted(record) != sorted(GRAPH_EXPORT_KEYS):
        _export_record_fail(
            "export record does not have the approved ExportResult shape",
            field="dvisionix_export",
            expected=sorted(GRAPH_EXPORT_KEYS),
            actual=(sorted(record) if isinstance(record, dict) else type(record).__name__),
        )
    if record["path"] != expected_path:
        _export_record_fail(
            "export record path is not the expected output path",
            field="dvisionix_export.path",
            expected=expected_path,
            actual=record["path"],
        )
    if record["format"] != "onnx" or not _is_plain_int(record["opset"]) or record["opset"] != 17:
        _export_record_fail(
            "export record must declare format='onnx' and opset=17",
            field="dvisionix_export",
            expected={"format": "onnx", "opset": 17},
            actual={"format": record["format"], "opset": record["opset"]},
        )
    if record["input_names"] != ["image"]:
        _export_record_fail(
            "export input names must be ['image']",
            field="dvisionix_export.input_names",
            expected=["image"],
            actual=record["input_names"],
        )
    if record["input_shapes"] != [[1, 3, image_size, image_size]]:
        _export_record_fail(
            "export input shape must be [[1,3,S,S]]",
            field="dvisionix_export.input_shapes",
            expected=[[1, 3, image_size, image_size]],
            actual=record["input_shapes"],
        )
    if record["output_names"] != list(output_names):
        _export_record_fail(
            "export output order does not match the graph outputs",
            field="dvisionix_export.output_names",
            expected=list(output_names),
            actual=record["output_names"],
        )
    _check_dynamic_axes(record, output_names=list(output_names))
    if record["preprocess"] != dict(expected_preprocess):
        _export_record_fail(
            "export preprocess metadata does not match the resolved PreprocessSpec",
            field="dvisionix_export.preprocess",
            expected=dict(expected_preprocess),
            actual=record["preprocess"],
        )
    if record["parity_max_abs_diff"] is not None:
        _export_record_fail(
            "export parity must remain null until the package runtime verify runs",
            field="dvisionix_export.parity_max_abs_diff",
            expected=None,
            actual=record["parity_max_abs_diff"],
        )
    extra = record["extra"]
    if not isinstance(extra, dict):
        _export_record_fail(
            "export extra must be an object",
            field="dvisionix_export.extra",
            expected="object",
            actual=type(extra).__name__,
        )
    base = {"backend", "simplify", "output_path_map"}
    expected_map = dict(expected_path_map)
    if route.task_type == "retrieval":
        if expected_extra is None:
            raise BuildError(
                "retrieval export requires the same-weight S1-R provenance extra",
                stage="graph",
                field="dvisionix_export.extra",
                expected="legacy provenance extra",
                actual=None,
            )
        allowed = base | set(expected_extra)
    else:
        allowed = base
    if set(extra) != allowed:
        _export_record_fail(
            "export extra fields do not match the approved route",
            field="dvisionix_export.extra",
            expected=sorted(allowed),
            actual=sorted(extra),
        )
    if extra.get("backend") != "trace" or extra.get("simplify") is not False:
        _export_record_fail(
            "export must use the trace backend without simplification",
            field="dvisionix_export.extra",
            expected={"backend": "trace", "simplify": False},
            actual={"backend": extra.get("backend"), "simplify": extra.get("simplify")},
        )
    if extra.get("output_path_map") != expected_map:
        _export_record_fail(
            "export output_path_map does not match the approved route",
            field="dvisionix_export.extra.output_path_map",
            expected=expected_map,
            actual=extra.get("output_path_map"),
        )
    if route.task_type == "retrieval":
        assert expected_extra is not None
        for key, value in expected_extra.items():
            if extra.get(key) != value:
                _export_record_fail(
                    f"export retrieval extra {key} does not match the same-weight S1-R provenance",
                    field=f"dvisionix_export.extra.{key}",
                    expected=value,
                    actual=extra.get(key),
                )
        if extra.get("provenance") != expected_extra.get("provenance"):
            _export_record_fail(
                "export retrieval provenance extra does not equal legacy provenance",
                field="dvisionix_export.extra.provenance",
            )


def validate_export_result(
    result: Any,
    *,
    route: RouteProfile,
    preprocess: Any,
    image_size: int,
    expected_extra: Mapping[str, Any] | None,
    export_path: str,
    layout: Sequence[Mapping[str, Any]],
) -> dict:
    """核对 ONNXExporter 返回的 ExportResult（写盘前；path 仍为 staging 绝对路径）。"""
    try:
        record = result.to_dict()
    except Exception as exc:
        raise BuildError(
            "export result is not an ExportResult-like object",
            stage="export",
            field="result",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    expected_preprocess = preprocess.to_dict()
    output_names = [str(spec["name"]) for spec in layout]
    _validate_export_record(
        record,
        route=route,
        expected_path=export_path,
        output_names=output_names,
        expected_path_map=expected_output_path_map(layout),
        image_size=image_size,
        expected_preprocess=expected_preprocess,
        expected_extra=expected_extra,
    )
    return record


def _iter_graph_nodes(graph: Any) -> Iterable[Any]:
    for node in graph.node:
        yield node
        for attribute in node.attribute:
            for subgraph in attribute.graphs:
                yield from _iter_graph_nodes(subgraph)


def _iter_graph_tensors(graph: Any) -> Iterable[Any]:
    for tensor in graph.initializer:
        yield tensor
    for sparse in graph.sparse_initializer:
        yield sparse.values
        yield sparse.indices
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                yield attribute.t
            for tensor in attribute.tensors:
                yield tensor
            for subgraph in attribute.graphs:
                yield from _iter_graph_tensors(subgraph)


def _atomic_tensor_fail(message: str, *, field: str, expected: Any = None, actual: Any = None):
    raise BuildError(message, stage="graph", field=field, expected=expected, actual=actual)


def _inspect_onnx_graph(
    model: Any,
    *,
    route: RouteProfile,
    expected_image_size: int,
    layout: Sequence[Mapping[str, Any]],
):
    import onnx

    graph = model.graph
    # 1) 结构/域/opset/外部数据/训练信息
    if len(model.functions) != 0:
        _atomic_tensor_fail(
            "ONNX model functions are not allowed in a v1 package graph",
            field="graphs/model.onnx.functions",
            expected=[],
            actual=len(model.functions),
        )
    if len(getattr(model, "training_info", [])) != 0:
        _atomic_tensor_fail(
            "ONNX training_info is not allowed in a v1 package graph",
            field="graphs/model.onnx.training_info",
            expected=[],
            actual=len(model.training_info),
        )
    opsets = list(model.opset_import)
    if len(opsets) != 1 or opsets[0].domain not in ("", "ai.onnx") or opsets[0].version != 17:
        _atomic_tensor_fail(
            "graph must import exactly one standard ai.onnx opset 17 domain",
            field="graphs/model.onnx.opset_import",
            expected="[('', 17)]",
            actual=[(item.domain, item.version) for item in opsets],
        )
    for node in _iter_graph_nodes(graph):
        if node.domain not in ("", "ai.onnx"):
            _atomic_tensor_fail(
                "graph uses a non-standard operator domain",
                field="graphs/model.onnx.node.domain",
                expected=["", "ai.onnx"],
                actual=node.domain,
            )
        if not node.op_type:
            _atomic_tensor_fail(
                "graph node is missing op_type",
                field="graphs/model.onnx.node.op_type",
                actual=node.op_type,
            )
    for tensor in _iter_graph_tensors(graph):
        if tensor.data_location == onnx.TensorProto.EXTERNAL or len(tensor.external_data) != 0:
            _atomic_tensor_fail(
                "graph must embed all weights (external data is not allowed)",
                field=f"graphs/model.onnx.initializer.{tensor.name}",
                expected="inline raw_data",
                actual="external data",
            )
    if len(graph.sparse_initializer) != 0:
        _atomic_tensor_fail(
            "sparse initializers are not allowed in v1 package graphs",
            field="graphs/model.onnx.sparse_initializer",
            expected=[],
            actual=len(graph.sparse_initializer),
        )
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as exc:
        raise BuildError(
            "ONNX graph failed the ONNX checker",
            stage="graph",
            field="graphs/model.onnx",
            expected="valid ai.onnx opset 17 graph",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc

    # 2) 输入
    inputs = list(graph.input)
    if len(inputs) != 1:
        _atomic_tensor_fail(
            "graph must have exactly one input",
            field="graphs/model.onnx.inputs",
            expected=["image"],
            actual=[item.name for item in inputs],
        )
    input_vi = inputs[0]
    if input_vi.name != "image":
        _atomic_tensor_fail(
            "graph input must be named 'image'",
            field="graphs/model.onnx.inputs[0].name",
            expected="image",
            actual=input_vi.name,
        )
    input_tt = input_vi.type.tensor_type
    if not input_vi.type.HasField("tensor_type") or input_tt.elem_type != onnx.TensorProto.FLOAT:
        _atomic_tensor_fail(
            "graph input must be a float32 tensor",
            field="graphs/model.onnx.inputs[0].type",
            expected="tensor(float)",
            actual=(
                input_vi.type.WhichOneof("value") if input_vi.type.WhichOneof("value") else "unset"
            ),
        )
    input_dims = list(input_tt.shape.dim)
    if len(input_dims) != 4:
        _atomic_tensor_fail(
            "graph input must be rank 4 NCHW",
            field="graphs/model.onnx.inputs[0].shape",
            expected=["batch_size", 3, expected_image_size, expected_image_size],
            actual=[(d.dim_param or d.dim_value) for d in input_dims],
        )
    if input_dims[0].HasField("dim_value") or input_dims[0].dim_param != BATCH_DIM_NAME:
        _atomic_tensor_fail(
            "graph input batch axis must be symbolic 'batch_size'",
            field="graphs/model.onnx.inputs[0].shape[0]",
            expected=BATCH_DIM_NAME,
            actual=(input_dims[0].dim_param or input_dims[0].dim_value),
        )
    for position, expected_dim in ((1, 3), (2, expected_image_size), (3, expected_image_size)):
        dim = input_dims[position]
        if (
            dim.HasField("dim_param")
            or not dim.HasField("dim_value")
            or int(dim.dim_value) != expected_dim
        ):
            _atomic_tensor_fail(
                "graph input must be [batch_size, 3, S, S] with fixed S",
                field=f"graphs/model.onnx.inputs[0].shape[{position}]",
                expected=expected_dim,
                actual=(dim.dim_param or dim.dim_value),
            )

    # 3) 输出（逐输出按布局核对名称/顺序/类型/轴；图符号维留到运行端逐批核对）
    outputs = list(graph.output)
    expected_names = [str(spec["name"]) for spec in layout]
    if [item.name for item in outputs] != expected_names:
        _atomic_tensor_fail(
            "graph output names do not match the approved route layout",
            field="graphs/model.onnx.outputs",
            expected=expected_names,
            actual=[item.name for item in outputs],
        )
    symbolic_positions = {
        "classification": (),
        "retrieval": (1,),
        "multi_task_classification": (),
        "segmentation": (1, 2, 3),
        "detection": (2, 3),
    }[route.task_type]
    rank_for_axes = {"NC": 2, "ND": 2, "NCHW": 4}
    output_records: list[dict[str, Any]] = []
    for position, (output_vi, spec) in enumerate(zip(outputs, layout)):
        axes = spec["axes"]
        rank = rank_for_axes.get(axes)
        if rank is None:  # pragma: no cover - 布局构造已限定
            _atomic_tensor_fail(
                "output layout has an unsupported axes declaration",
                field=f"entries.outputs[{position}].axes",
                expected=sorted(rank_for_axes),
                actual=axes,
            )
        output_tt = output_vi.type.tensor_type
        if (
            not output_vi.type.HasField("tensor_type")
            or output_tt.elem_type != onnx.TensorProto.FLOAT
        ):
            _atomic_tensor_fail(
                "graph output must be a float32 tensor",
                field=f"graphs/model.onnx.outputs[{position}].type",
                expected="tensor(float)",
                actual=(
                    output_vi.type.WhichOneof("value")
                    if output_vi.type.WhichOneof("value")
                    else "unset"
                ),
            )
        output_dims = list(output_tt.shape.dim)
        if len(output_dims) != rank:
            _atomic_tensor_fail(
                "graph output rank does not match the declared axes",
                field=f"graphs/model.onnx.outputs[{position}].shape",
                expected=f"rank {rank} ({axes})",
                actual=[(d.dim_param or d.dim_value) for d in output_dims],
            )
        if output_dims[0].HasField("dim_value") or output_dims[0].dim_param != BATCH_DIM_NAME:
            _atomic_tensor_fail(
                "graph output batch axis must be symbolic 'batch_size'",
                field=f"graphs/model.onnx.outputs[{position}].shape[0]",
                expected=BATCH_DIM_NAME,
                actual=(output_dims[0].dim_param or output_dims[0].dim_value),
            )
        suffix = [int(value) for value in spec["shape_suffix"]]
        if len(suffix) != rank - 1:  # pragma: no cover - 布局构造已限定
            _atomic_tensor_fail(
                "output layout shape does not match its axes rank",
                field=f"entries.outputs[{position}].shape",
                expected=f"rank {rank}",
                actual=suffix,
            )
        for offset, expected_dim in enumerate(suffix, start=1):
            dim = output_dims[offset]
            concrete = int(dim.dim_value) if dim.HasField("dim_value") else None
            symbolic = concrete is None and bool(dim.dim_param)
            if concrete is not None:
                if concrete != expected_dim:
                    _atomic_tensor_fail(
                        "graph output dimension does not match the declared layout",
                        field=f"graphs/model.onnx.outputs[{position}].shape[{offset}]",
                        expected=expected_dim,
                        actual=concrete,
                    )
            elif offset in symbolic_positions and symbolic:
                continue
            else:
                _atomic_tensor_fail(
                    "graph output dimension must be a concrete integer for this route",
                    field=f"graphs/model.onnx.outputs[{position}].shape[{offset}]",
                    expected=expected_dim,
                    actual=(dim.dim_param if symbolic else "missing"),
                )
        record: dict[str, Any] = {
            "name": str(spec["name"]),
            "axes": axes,
            "shape": ["B"] + suffix,
            "semantic": spec["semantic"],
            "path": spec["path"],
        }
        if "level" in spec:
            record["level"] = int(spec["level"])
        if "head" in spec:
            record["head"] = str(spec["head"])
        output_records.append(record)
    output_dim = None
    if len(layout) == 1:
        output_dim = int(layout[0]["shape_suffix"][0])
    return {
        "input_shape": ["B", 3, expected_image_size, expected_image_size],
        "size": expected_image_size,
        "output_dim": output_dim,
        "outputs": output_records,
        "output_names": expected_names,
        "layout": [dict(spec) for spec in layout],
    }


def _parse_metadata(model: Any, *, graph_path: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    seen: set[str] = set()
    for prop in model.metadata_props:
        key = str(prop.key)
        if key in seen:
            raise BuildError(
                "graph metadata contains duplicate keys",
                stage="graph",
                field=f"{graph_path}.metadata.{key}",
                expected="unique metadata keys",
                actual=key,
            )
        seen.add(key)
        metadata[key] = prop.value
    for required in ("dvisionix_export", "output_path_map"):
        if required not in metadata:
            raise BuildError(
                f"graph metadata is missing {required!r}",
                stage="graph",
                field=f"{graph_path}.metadata.{required}",
                expected="export record written by the approved exporter",
                actual=sorted(metadata),
            )
    return metadata


def inspect_and_scrub_graph(
    path: str,
    *,
    graph_path: str,
    route: RouteProfile,
    layout: Sequence[Mapping[str, Any]],
    expected_preprocess: Mapping[str, Any],
    expected_extra: Mapping[str, Any] | None,
    expected_image_size: int,
    forbidden_substrings: Sequence[str] = (),
) -> dict:
    """硬检查图（域/opset/外部数据/签名/metadata），把路径相对化后写回。

    Returns:
        图信息（供 manifest.entries 与构建侧交叉核对）。
    """
    import onnx

    abs_graph_path = os.path.abspath(path)
    try:
        model = onnx.load(abs_graph_path, load_external_data=False)
    except Exception as exc:
        raise BuildError(
            "cannot load the exported ONNX graph",
            stage="graph",
            field=graph_path,
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc

    graph_info = _inspect_onnx_graph(
        model,
        route=route,
        expected_image_size=expected_image_size,
        layout=layout,
    )
    metadata = _parse_metadata(model, graph_path=graph_path)

    record = _strict_parse(
        metadata["dvisionix_export"].encode("utf-8"),
        stage="graph",
        field="dvisionix_export",
    )
    _validate_export_record(
        record,
        route=route,
        expected_path=abs_graph_path,
        output_names=graph_info["output_names"],
        expected_path_map=expected_output_path_map(layout),
        image_size=expected_image_size,
        expected_preprocess=expected_preprocess,
        expected_extra=expected_extra,
    )
    top_map = _strict_parse(
        metadata["output_path_map"].encode("utf-8"),
        stage="graph",
        field="output_path_map",
    )
    expected_map = expected_output_path_map(layout)
    if top_map != expected_map:
        raise BuildError(
            "top-level output_path_map metadata does not match the approved route",
            stage="graph",
            field=f"{graph_path}.output_path_map",
            expected=expected_map,
            actual=top_map,
        )
    for key in ("normalize_mean", "normalize_std", "normalize_scale"):
        if key not in metadata:
            raise BuildError(
                "graph metadata is missing exporter normalization metadata",
                stage="graph",
                field=f"{graph_path}.metadata.{key}",
                expected="normalize_mean/normalize_std/normalize_scale",
                actual=sorted(metadata),
            )
    for key, expected_key in (
        ("normalize_mean", "mean"),
        ("normalize_std", "std"),
        ("normalize_scale", "scale"),
    ):
        value = _strict_parse(metadata[key].encode("utf-8"), stage="graph", field=key)
        expected_value = expected_preprocess[expected_key]
        if value != expected_value:
            raise BuildError(
                "exporter normalization metadata does not match the resolved preprocess spec",
                stage="graph",
                field=f"{graph_path}.metadata.{key}",
                expected=expected_value,
                actual=value,
            )

    # 相对化：export record 的 path 改为包内相对路径；其余字段必须保持共同字段一致。
    relocated = dict(record)
    relocated["path"] = graph_path
    relocated_json = canonical_json_bytes(relocated).decode("utf-8")
    _validate_export_record(
        relocated,
        route=route,
        expected_path=graph_path,
        output_names=graph_info["output_names"],
        expected_path_map=expected_map,
        image_size=expected_image_size,
        expected_preprocess=expected_preprocess,
        expected_extra=expected_extra,
    )
    replaced = False
    for prop in model.metadata_props:
        if prop.key == "dvisionix_export":
            prop.value = relocated_json
            replaced = True
    if not replaced:  # pragma: no cover - _parse_metadata 已确认存在
        raise BuildError("graph metadata lost dvisionix_export", stage="graph", field=graph_path)

    forbidden = [item for item in forbidden_substrings if item]
    for prop in model.metadata_props:
        for needle in forbidden:
            if needle in str(prop.value):
                raise BuildError(
                    "graph metadata still embeds a local absolute path after relocation",
                    stage="graph",
                    field=f"{graph_path}.metadata.{prop.key}",
                    expected="no local absolute paths",
                    actual=needle,
                )
    try:
        onnx.save_model(model, abs_graph_path)
    except Exception as exc:
        raise BuildError(
            "failed to write the relocated ONNX graph",
            stage="graph",
            field=graph_path,
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc

    # 落盘后重新加载，确认相对化结果与文件摘要（不让内存对象与文件漂移）。
    try:
        saved = onnx.load(abs_graph_path, load_external_data=False)
        saved_meta = _parse_metadata(saved, graph_path=graph_path)
        saved_record = _strict_parse(
            saved_meta["dvisionix_export"].encode("utf-8"),
            stage="graph",
            field="dvisionix_export",
        )
        _validate_export_record(
            saved_record,
            route=route,
            expected_path=graph_path,
            output_names=graph_info["output_names"],
            expected_path_map=expected_map,
            image_size=expected_image_size,
            expected_preprocess=expected_preprocess,
            expected_extra=expected_extra,
        )
        _inspect_onnx_graph(
            saved,
            route=route,
            expected_image_size=expected_image_size,
            layout=layout,
        )
    except BuildError:
        raise
    except Exception as exc:
        raise BuildError(
            "saved ONNX graph cannot be re-validated",
            stage="graph",
            field=graph_path,
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    with open(abs_graph_path, "rb") as handle:
        graph_bytes = handle.read()
    graph_info.update(
        {
            "graph_path": graph_path,
            "export": saved_record,
            "output_path_map": expected_map,
            "file_size": len(graph_bytes),
            "file_sha256": hashlib.sha256(graph_bytes).hexdigest(),
        }
    )
    return graph_info


# ---------------------------------------------------------------------------
# 1. 入口块
# ---------------------------------------------------------------------------
def build_entry_block(*, route: RouteProfile, graph_info: Mapping[str, Any]) -> dict:
    layout = list(graph_info.get("layout") or [])
    if not layout:
        raise BuildError(
            "graph info carries no approved output layout",
            stage="manifest",
            field="entries.outputs",
            expected="non-empty output layout",
            actual=type(graph_info.get("layout")).__name__,
        )
    outputs: list[dict[str, Any]] = []
    for spec in layout:
        tensor: dict[str, Any] = {
            "name": str(spec["name"]),
            "dtype": "float32",
            "axes": str(spec["axes"]),
            "shape": ["B"] + [int(value) for value in spec["shape_suffix"]],
            "semantic": str(spec["semantic"]),
        }
        if "level" in spec:
            tensor["level"] = int(spec["level"])
        if "head" in spec:
            tensor["head"] = str(spec["head"])
        outputs.append(tensor)
    expected_map = expected_output_path_map(layout)
    entry = {
        "graph": graph_info["graph_path"],
        "opset": 17,
        "inputs": [
            {
                "name": "image",
                "dtype": "float32",
                "axes": "NCHW",
                "shape": list(graph_info["input_shape"]),
                "semantic": "preprocessed_rgb",
            }
        ],
        "outputs": outputs,
        "output_path_map": dict(graph_info["output_path_map"]),
    }
    if entry["inputs"][0]["shape"] != ["B", 3, graph_info["size"], graph_info["size"]]:
        raise BuildError(
            "input tensor shape does not match the graph",
            stage="manifest",
            field="entries.inputs[0].shape",
            actual=entry["inputs"][0]["shape"],
        )
    if entry["output_path_map"] != expected_map:
        raise BuildError(
            "output_path_map does not cover exactly the approved graph outputs",
            stage="manifest",
            field="entries.output_path_map",
            expected=expected_map,
            actual=entry["output_path_map"],
        )
    return {route.entry: entry}


# ---------------------------------------------------------------------------
# 2. 资源/样例/清单/摘要（staging 内）
# ---------------------------------------------------------------------------
def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_staging_files(root: str) -> set[str]:
    files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        for dirname in dirnames:
            candidate = os.path.join(dirpath, dirname)
            if os.path.islink(candidate):
                raise BuildError(
                    "staging must not contain symlinks",
                    stage="package",
                    field=os.path.relpath(candidate, root).replace(os.sep, "/"),
                    expected="regular directory",
                    actual="symlink",
                )
        for filename in filenames:
            candidate = os.path.join(dirpath, filename)
            stats = os.lstat(candidate)
            relative = os.path.relpath(candidate, root).replace(os.sep, "/")
            if not stat.S_ISREG(stats.st_mode):
                raise BuildError(
                    "staging must contain only regular files",
                    stage="package",
                    field=relative,
                    expected="regular file",
                    actual="special file",
                )
            files.add(relative)
    return files


def _prod_int(values: Sequence[Any]) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


def _validate_case_tensor_record(
    tensor: Any,
    *,
    field: str,
    expected_axes: str,
    batch_size: int,
    reachable: set[str],
) -> None:
    """校验 case 张量记录（path/dtype/axes/shape/byte_order/size）并登记可达路径。"""
    expected_keys = {"path", "dtype", "axes", "shape", "byte_order", "size"}
    if not isinstance(tensor, dict):
        raise BuildError(
            "case tensor record must be an object",
            stage="verification",
            field=field,
            expected=sorted(expected_keys),
            actual=type(tensor).__name__,
        )
    if set(tensor) != expected_keys:
        raise BuildError(
            "case tensor record must have exactly the v1 fields",
            stage="verification",
            field=field,
            expected=sorted(expected_keys),
            actual=sorted(tensor),
        )
    path = tensor["path"]
    if not _rel_path_ok(path):
        raise BuildError(
            "case tensor record path must be package-relative and safe",
            stage="verification",
            field=f"{field}.path",
            expected="relative path without '.'/'..' segments",
            actual=path,
        )
    reachable.add(path)
    if tensor["dtype"] != "float32" or tensor["byte_order"] != "little":
        raise BuildError(
            "case tensor record must declare little-endian float32 bytes",
            stage="verification",
            field=field,
            expected={"dtype": "float32", "byte_order": "little"},
            actual={"dtype": tensor["dtype"], "byte_order": tensor["byte_order"]},
        )
    if tensor["axes"] != expected_axes:
        raise BuildError(
            "case tensor axes must match the manifest tensor axes",
            stage="verification",
            field=f"{field}.axes",
            expected=expected_axes,
            actual=tensor["axes"],
        )
    shape = tensor["shape"]
    if (
        not isinstance(shape, list)
        or not shape
        or any(not _is_plain_int(value) or value < 1 for value in shape)
    ):
        raise BuildError(
            "case tensor shape must be a non-empty list of positive integers",
            stage="verification",
            field=f"{field}.shape",
            expected="[batch, ...] positive ints",
            actual=shape,
        )
    if shape[0] != batch_size:
        raise BuildError(
            "case tensor batch dimension must equal the case batch size",
            stage="verification",
            field=f"{field}.shape[0]",
            expected=batch_size,
            actual=shape[0],
        )
    size = tensor["size"]
    expected_size = 4 * _prod_int(shape)
    if not _is_plain_int(size) or size != expected_size:
        raise BuildError(
            "case tensor byte size must equal 4 * element count",
            stage="verification",
            field=f"{field}.size",
            expected=expected_size,
            actual=size,
        )


def _case_reachable_paths(
    cases_payload: Any,
    *,
    task_type: str,
    output_axes: Mapping[str, str],
    head_names: Sequence[str] | None = None,
) -> set[str]:
    """校验 cases 结构（含多任务可选 tasks 路由）并返回可达文件路径集合。"""
    if not isinstance(cases_payload, dict) or set(cases_payload) != {"schema_version", "cases"}:
        raise BuildError(
            "verification cases payload must be {'schema_version', 'cases'}",
            stage="verification",
            field="verification/cases.json",
            expected=["cases", "schema_version"],
            actual=(
                sorted(cases_payload)
                if isinstance(cases_payload, dict)
                else type(cases_payload).__name__
            ),
        )
    if cases_payload["schema_version"] != 1:
        raise BuildError(
            "unsupported verification cases schema_version",
            stage="verification",
            field="verification/cases.json.schema_version",
            expected=1,
            actual=cases_payload["schema_version"],
        )
    cases = cases_payload["cases"]
    if not isinstance(cases, list) or not cases:
        raise BuildError(
            "verification cases must be a non-empty list",
            stage="verification",
            field="verification/cases.json.cases",
            expected="non-empty list",
            actual=cases,
        )
    required_keys = {"id", "images", "batch_size", "inputs", "outputs", "expected", "tolerance"}
    allowed_keys = required_keys | {"tasks"}
    reachable: set[str] = set()
    seen_ids: set[str] = set()
    for position, case in enumerate(cases):
        field = f"verification/cases.json.cases[{position}]"
        if not isinstance(case, dict):
            raise BuildError("case must be an object", stage="verification", field=field)
        missing = sorted(required_keys - set(case))
        unknown = sorted(set(case) - allowed_keys)
        if missing or unknown:
            raise BuildError(
                "case keys must be the approved v1 set (tasks is multi-task only)",
                stage="verification",
                field=field,
                expected=sorted(allowed_keys),
                actual={"missing": missing, "unknown": unknown},
            )
        case_id = case["id"]
        if (
            not isinstance(case_id, str)
            or _CASE_ID_RE.fullmatch(case_id) is None
            or case_id in seen_ids
        ):
            raise BuildError(
                "case id must be a unique short identifier string",
                stage="verification",
                field=f"{field}.id",
                expected="[A-Za-z0-9][A-Za-z0-9._-]{0,127} unique",
                actual=case_id,
            )
        seen_ids.add(case_id)
        images = case["images"]
        if not isinstance(images, list) or not (1 <= len(images) <= 4):
            raise BuildError(
                "case images must list 1..4 package-relative paths",
                stage="verification",
                field=f"{field}.images",
                expected="1..4 paths",
                actual=images,
            )
        for index, image in enumerate(images):
            if not _rel_path_ok(image):
                raise BuildError(
                    "case image path must be package-relative and safe",
                    stage="verification",
                    field=f"{field}.images[{index}]",
                    expected="relative path without '.'/'..' segments",
                    actual=image,
                )
            reachable.add(image)
        batch_size = case["batch_size"]
        if not _is_plain_int(batch_size) or batch_size != len(images):
            raise BuildError(
                "case batch_size must equal the image count",
                stage="verification",
                field=f"{field}.batch_size",
                expected=len(images),
                actual=batch_size,
            )
        tolerance = case["tolerance"]
        if (
            not isinstance(tolerance, dict)
            or set(tolerance) != set(TOLERANCE)
            or any(
                type(tolerance[key]) is not float or tolerance[key] != TOLERANCE[key]
                for key in TOLERANCE
            )
        ):
            raise BuildError(
                "case tolerance must be exactly the fixed v1 tolerance",
                stage="verification",
                field=f"{field}.tolerance",
                expected=dict(TOLERANCE),
                actual=tolerance,
            )
        # 输入：唯一 image，NCHW。
        inputs = case["inputs"]
        if not isinstance(inputs, dict) or set(inputs) != {"image"}:
            raise BuildError(
                "case inputs must declare exactly the graph input name 'image'",
                stage="verification",
                field=f"{field}.inputs",
                expected=["image"],
                actual=(sorted(inputs) if isinstance(inputs, dict) else type(inputs).__name__),
            )
        _validate_case_tensor_record(
            inputs["image"],
            field=f"{field}.inputs.image",
            expected_axes="NCHW",
            batch_size=batch_size,
            reachable=reachable,
        )
        # 输出：按清单声明的全部输出名与轴逐项核对。
        outputs = case["outputs"]
        if not isinstance(outputs, dict) or set(outputs) != set(output_axes):
            raise BuildError(
                "case outputs must declare exactly the manifest graph output names",
                stage="verification",
                field=f"{field}.outputs",
                expected=sorted(output_axes),
                actual=(sorted(outputs) if isinstance(outputs, dict) else type(outputs).__name__),
            )
        for name, expected_axes in output_axes.items():
            _validate_case_tensor_record(
                outputs[name],
                field=f"{field}.outputs.{name}",
                expected_axes=expected_axes,
                batch_size=batch_size,
                reachable=reachable,
            )
        expected_path = case["expected"]
        if not _rel_path_ok(expected_path):
            raise BuildError(
                "case expected path must be package-relative and safe",
                stage="verification",
                field=f"{field}.expected",
                expected="relative path without '.'/'..' segments",
                actual=expected_path,
            )
        reachable.add(expected_path)
        if "tasks" in case:
            tasks = case["tasks"]
            if task_type != "multi_task_classification":
                raise BuildError(
                    "case tasks routing is only defined for multi-task packages",
                    stage="verification",
                    field=f"{field}.tasks",
                    expected="absent for this task_type",
                    actual=tasks,
                )
            if (
                not isinstance(tasks, list)
                or len(tasks) != batch_size
                or any(not isinstance(name, str) for name in tasks)
                or any(name not in (head_names or ()) for name in tasks)
            ):
                raise BuildError(
                    "multi-task case tasks must list one declared head name per image",
                    stage="verification",
                    field=f"{field}.tasks",
                    expected={"length": batch_size, "names": list(head_names or ())},
                    actual=tasks,
                )
    return reachable


def finalize_package(
    staging_root: str,
    *,
    task_type: str,
    manifest: Mapping[str, Any],
    cases_payload: Any,
    classes_payload: Any,
) -> dict:
    """写 resources/cases/manifest/checksums，核对封闭文件集与可达性。"""
    if (
        manifest.get("checksums") != CHECKSUMS_REL_PATH
        or manifest.get("verification") != CASES_REL_PATH
    ):
        raise BuildError(
            "manifest must reference the fixed checksums/verification paths",
            stage="manifest",
            field="checksums/verification",
            expected={"checksums": CHECKSUMS_REL_PATH, "verification": CASES_REL_PATH},
            actual={
                "checksums": manifest.get("checksums"),
                "verification": manifest.get("verification"),
            },
        )
    if manifest.get("task_type") != task_type:
        raise BuildError(
            "manifest task_type differs from the package finalizer route",
            stage="manifest",
            field="task_type",
            expected=task_type,
            actual=manifest.get("task_type"),
        )
    if task_type not in ENTRY_FOR_TASK:
        raise BuildError(
            "finalize_package task_type is not one of the five approved routes",
            stage="manifest",
            field="task_type",
            expected=sorted(ENTRY_FOR_TASK),
            actual=task_type,
        )
    entries = manifest["entries"]
    if not isinstance(entries, Mapping) or len(entries) != 1:
        raise BuildError(
            "manifest entries must contain exactly one entry",
            stage="manifest",
            field="entries",
            actual=entries,
        )
    entry_name, entry = next(iter(entries.items()))
    if entry_name != ENTRY_FOR_TASK[task_type]:
        raise BuildError(
            "entry name does not match the task type",
            stage="manifest",
            field="entries",
            expected=ENTRY_FOR_TASK[task_type],
            actual=entry_name,
        )
    if not isinstance(entry, Mapping) or entry.get("graph") != GRAPH_REL_PATH:
        raise BuildError(
            "package graph must be the fixed graphs/model.onnx payload",
            stage="manifest",
            field="entries.graph",
            expected=GRAPH_REL_PATH,
            actual=(entry.get("graph") if isinstance(entry, Mapping) else type(entry).__name__),
        )
    graph_path = entry["graph"]
    entry_outputs = entry.get("outputs")
    if not isinstance(entry_outputs, list) or not entry_outputs:
        raise BuildError(
            "entry outputs must be a non-empty list",
            stage="manifest",
            field="entries.outputs",
            actual=entry_outputs,
        )
    tensor_keys = {"name", "dtype", "axes", "shape", "semantic"}
    optional_keys = {"level", "head"}
    output_axes: dict[str, str] = {}
    output_shapes: dict[str, list[Any]] = {}
    output_heads: dict[str, Any] = {}
    for position, tensor in enumerate(entry_outputs):
        field = f"entries.outputs[{position}]"
        if not isinstance(tensor, Mapping):
            raise BuildError("entry output tensor must be an object", stage="manifest", field=field)
        missing = sorted(tensor_keys - set(tensor))
        unknown = sorted(set(tensor) - tensor_keys - optional_keys)
        if missing or unknown:
            raise BuildError(
                "entry output tensor fields are not the approved v1 set",
                stage="manifest",
                field=field,
                expected=sorted(tensor_keys | optional_keys),
                actual={"missing": missing, "unknown": unknown},
            )
        name = tensor["name"]
        if not isinstance(name, str) or not name or name in output_axes:
            raise BuildError(
                "entry output names must be unique non-empty strings",
                stage="manifest",
                field=f"{field}.name",
                expected="unique tensor name",
                actual=name,
            )
        if tensor["dtype"] != "float32" or tensor["semantic"] not in (
            "logits",
            "detection_raw",
            "semantic_logits",
            "embedding",
        ):
            raise BuildError(
                "entry output tensor dtype/semantic is not approved",
                stage="manifest",
                field=field,
                expected={"dtype": "float32", "semantic": "route semantic"},
                actual={"dtype": tensor["dtype"], "semantic": tensor["semantic"]},
            )
        if tensor["axes"] not in ("NC", "ND", "NCHW"):
            raise BuildError(
                "entry output axes are not one of NC/ND/NCHW",
                stage="manifest",
                field=f"{field}.axes",
                expected=["NC", "ND", "NCHW"],
                actual=tensor["axes"],
            )
        shape = tensor["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) != {"NC": 2, "ND": 2, "NCHW": 4}[tensor["axes"]]
            or shape[0] != "B"
            or any(not _is_plain_int(value) or value < 1 for value in shape[1:])
        ):
            raise BuildError(
                "entry output shape must be ['B', ...positive ints] matching its axes",
                stage="manifest",
                field=f"{field}.shape",
                expected="['B', ...]",
                actual=shape,
            )
        output_axes[name] = str(tensor["axes"])
        output_shapes[name] = list(shape)
        if "head" in tensor:
            output_heads[name] = tensor["head"]
    path_map = entry.get("output_path_map")
    if not isinstance(path_map, Mapping) or set(path_map) != set(output_axes):
        raise BuildError(
            "output_path_map must cover exactly the declared output tensors",
            stage="manifest",
            field="entries.output_path_map",
            expected=sorted(output_axes),
            actual=(sorted(path_map) if isinstance(path_map, Mapping) else type(path_map).__name__),
        )
    for name, original in path_map.items():
        if not isinstance(original, str) or not original:
            raise BuildError(
                "output_path_map values must be non-empty original export paths",
                stage="manifest",
                field=f"entries.output_path_map.{name}",
                expected="non-empty str",
                actual=original,
            )

    head_names: list[str] | None = None
    if task_type == "retrieval":
        if manifest.get("resources") != []:
            raise BuildError(
                "retrieval manifest must not declare class resources",
                stage="manifest",
                field="resources",
                expected=[],
                actual=manifest.get("resources"),
            )
        if classes_payload is not None:
            raise BuildError(
                "retrieval packages must not receive a class table",
                stage="classes",
                field="--classes",
                expected="omitted",
                actual="provided",
            )
    else:
        expected_resources = [{"role": "classes", "path": CLASSES_REL_PATH}]
        if manifest.get("resources") != expected_resources:
            raise BuildError(
                "non-retrieval manifest must declare exactly the classes resource",
                stage="manifest",
                field="resources",
                expected=expected_resources,
                actual=manifest.get("resources"),
            )
        if task_type == "multi_task_classification":
            if not isinstance(classes_payload, dict) or set(classes_payload) != {"heads"}:
                raise BuildError(
                    "multi-task packages require the ordered heads class payload",
                    stage="classes",
                    field=CLASSES_REL_PATH,
                    expected={"heads": [{"name": "...", "classes": ["..."]}]},
                    actual=classes_payload,
                )
            heads = classes_payload["heads"]
            if not isinstance(heads, list) or not heads:
                raise BuildError(
                    "multi-task heads class payload must be a non-empty list",
                    stage="classes",
                    field=f"{CLASSES_REL_PATH}.heads",
                    expected="non-empty list",
                    actual=heads,
                )
            postprocess_params = manifest["postprocess"]["params"]
            head_order = postprocess_params.get("head_order")
            if not isinstance(head_order, list) or head_order != [
                item.get("name") if isinstance(item, Mapping) else None for item in heads
            ]:
                raise BuildError(
                    "multi-task classes heads must follow postprocess head_order",
                    stage="classes",
                    field=f"{CLASSES_REL_PATH}.heads",
                    expected=head_order,
                    actual=[
                        item.get("name") if isinstance(item, Mapping) else None for item in heads
                    ],
                )
            seen: set[str] = set()
            head_names = []
            for index, item in enumerate(heads):
                field = f"{CLASSES_REL_PATH}.heads[{index}]"
                if not isinstance(item, dict) or set(item) != {"name", "classes"}:
                    raise BuildError(
                        "multi-task head entry must contain exactly {'name','classes'}",
                        stage="classes",
                        field=field,
                        expected=["classes", "name"],
                        actual=(sorted(item) if isinstance(item, dict) else type(item).__name__),
                    )
                name = item["name"]
                if not isinstance(name, str) or not name or name in seen:
                    raise BuildError(
                        "multi-task head name must be a unique non-empty string",
                        stage="classes",
                        field=f"{field}.name",
                        expected="unique non-empty str",
                        actual=name,
                    )
                seen.add(name)
                classes = item["classes"]
                if (
                    not isinstance(classes, list)
                    or not classes
                    or any(
                        not isinstance(value, str) or not value or value != value.strip()
                        for value in classes
                    )
                    or len(set(classes)) != len(classes)
                ):
                    raise BuildError(
                        "multi-task head classes must be unique non-empty stripped strings",
                        stage="classes",
                        field=f"{field}.classes",
                        expected="non-empty unique class names",
                        actual=classes,
                    )
                shape = output_shapes.get(name)
                if shape is None or shape[1] != len(classes):
                    raise BuildError(
                        "multi-task head class count must equal the output tensor width",
                        stage="classes",
                        field=f"{field}.classes",
                        expected=(shape[1] if shape is not None else "declared head output"),
                        actual=len(classes),
                    )
                if output_heads.get(name) != name:
                    raise BuildError(
                        "multi-task output tensors must bind each head name to its output",
                        stage="manifest",
                        field=f"entries.outputs.{name}.head",
                        expected=name,
                        actual=output_heads.get(name),
                    )
                head_names.append(name)
            if set(output_heads) != set(head_names) or len(output_heads) != len(head_names):
                raise BuildError(
                    "multi-task entries outputs must correspond one-to-one with the ordered heads",
                    stage="manifest",
                    field="entries.outputs",
                    expected=head_names,
                    actual=list(output_heads),
                )
            _write_json(
                os.path.join(staging_root, CLASSES_REL_PATH),
                classes_payload,
                stage="classes",
                field=CLASSES_REL_PATH,
            )
        else:
            if not isinstance(classes_payload, dict) or set(classes_payload) != {"classes"}:
                raise BuildError(
                    "packages require the single classes table payload",
                    stage="classes",
                    field=CLASSES_REL_PATH,
                    expected={"classes": [...]},
                    actual=classes_payload,
                )
            classes = classes_payload["classes"]
            if (
                not isinstance(classes, list)
                or not classes
                or any(
                    not isinstance(value, str) or not value or value != value.strip()
                    for value in classes
                )
                or len(set(classes)) != len(classes)
            ):
                raise BuildError(
                    "classes table must be unique non-empty stripped strings",
                    stage="classes",
                    field=f"{CLASSES_REL_PATH}.classes",
                    expected="non-empty unique class names",
                    actual=classes,
                )
            if task_type == "detection":
                count_name = DETECTION_CLS_FORMAT.format(level=0)
                shape = output_shapes.get(count_name)
            else:
                shape = output_shapes.get("output")
            expected_count = shape[1] if shape is not None and len(shape) > 1 else None
            if expected_count is None or len(classes) != expected_count:
                raise BuildError(
                    "classes table length must equal the graph class dimension",
                    stage="classes",
                    field=f"{CLASSES_REL_PATH}.classes",
                    expected=expected_count,
                    actual=len(classes),
                )
            _write_json(
                os.path.join(staging_root, CLASSES_REL_PATH),
                classes_payload,
                stage="classes",
                field=CLASSES_REL_PATH,
            )

    _write_json(
        os.path.join(staging_root, CASES_REL_PATH),
        cases_payload,
        stage="verification",
        field=CASES_REL_PATH,
    )
    case_paths = _case_reachable_paths(
        cases_payload,
        task_type=task_type,
        output_axes=output_axes,
        head_names=head_names,
    )

    reachable = {
        MANIFEST_REL_PATH,
        CHECKSUMS_REL_PATH,
        graph_path,
        CASES_REL_PATH,
        *case_paths,
    }
    for resource in manifest["resources"]:
        reachable.add(resource["path"])
    expected_actual = reachable - {CHECKSUMS_REL_PATH}
    expected_before_manifest = expected_actual - {MANIFEST_REL_PATH}
    actual_before = _scan_staging_files(staging_root)
    if actual_before != expected_before_manifest:
        raise BuildError(
            "staging file set does not match the files reachable from manifest and cases",
            stage="package",
            field="staging",
            expected={
                "unexpected": sorted(actual_before - expected_before_manifest),
                "missing": sorted(expected_before_manifest - actual_before),
            },
        )
    manifest_bytes = _write_json(
        os.path.join(staging_root, MANIFEST_REL_PATH),
        manifest,
        stage="manifest",
        field=MANIFEST_REL_PATH,
    )
    actual_after = actual_before | {MANIFEST_REL_PATH}
    if actual_after != expected_actual:
        raise BuildError(
            "staging file set changed while writing the manifest",
            stage="package",
            field="staging",
            expected=sorted(expected_actual),
            actual=sorted(actual_after),
        )
    entries_out: list[dict[str, Any]] = []
    for relative in sorted(actual_after):
        absolute = os.path.join(staging_root, relative)
        with open(absolute, "rb") as handle:
            data = handle.read()
        entries_out.append(
            {"path": relative, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    checksums_payload = {
        "schema_version": 1,
        "algorithm": "sha256",
        "files": entries_out,
    }
    checksums_bytes = _write_json(
        os.path.join(staging_root, CHECKSUMS_REL_PATH),
        checksums_payload,
        stage="checksums",
        field=CHECKSUMS_REL_PATH,
    )
    # 写完后再次核对文件集：checksums.json 自身不应出现在 entries 中，且没有多余文件。
    final_files = _scan_staging_files(staging_root)
    if final_files != expected_actual | {CHECKSUMS_REL_PATH}:
        raise BuildError(
            "final staging file set does not match the closed package",
            stage="package",
            field="staging",
            expected=sorted(expected_actual | {CHECKSUMS_REL_PATH}),
            actual=sorted(final_files),
        )
    return {
        "files": entries_out,
        "file_count": len(entries_out),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checksums_sha256": hashlib.sha256(checksums_bytes).hexdigest(),
        "graph_sha256": _file_sha256(os.path.join(staging_root, graph_path)),
        "graph_path": graph_path,
    }


# ---------------------------------------------------------------------------
def _rename_noreplace(source: str, destination: str) -> None:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    at_fdcwd = -100
    rename_noreplace = 1
    sys_renameat2 = 316  # x86_64 Linux
    fn = getattr(libc, "renameat2", None)
    if fn is not None:
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_int
        rc = fn(at_fdcwd, os.fsencode(source), at_fdcwd, os.fsencode(destination), rename_noreplace)
    else:  # pragma: no cover - 老 glibc 的回退到 syscall 包装
        libc.syscall.restype = ctypes.c_long
        rc = libc.syscall(
            sys_renameat2,
            at_fdcwd,
            os.fsencode(source),
            at_fdcwd,
            os.fsencode(destination),
            rename_noreplace,
        )
    if rc != 0:
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise BuildError(
                "refusing to overwrite an existing output path",
                stage="output",
                field="--output",
                expected="path that does not exist",
                actual=destination,
            )
        if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise BuildError(
                "atomic no-replace publish is not supported on this filesystem/kernel",
                stage="output",
                field="--output",
                expected="renameat2(RENAME_NOREPLACE) support",
                actual=os.strerror(err),
                hint="use a local filesystem that supports RENAME_NOREPLACE; never fall back to overwrite",
            )
        raise BuildError(
            "failed to publish the package directory without replacing an existing path",
            stage="output",
            field="--output",
            expected="atomic rename of the verified staging directory",
            actual=os.strerror(err),
        )


def publish_no_replace(staging_root: str, output: str) -> None:
    if os.path.lexists(output):
        raise BuildError(
            "refusing to overwrite an existing output path",
            stage="output",
            field="--output",
            expected="path that does not exist",
            actual=output,
        )
    parent = os.path.dirname(output)
    if not parent or not os.path.isdir(parent):
        raise BuildError(
            "output parent directory does not exist",
            stage="output",
            field="--output",
            expected="existing parent directory",
            actual=parent,
        )
    if os.path.realpath(os.path.dirname(os.path.abspath(staging_root))) != os.path.realpath(parent):
        raise BuildError(
            "staging directory and output must share the same parent filesystem",
            stage="output",
            field="--output",
            expected=parent,
            actual=os.path.dirname(os.path.abspath(staging_root)),
        )
    staging_abs = os.path.abspath(staging_root)
    try:
        # mkdtemp 默认 0700；正式包目录应为普通可遍历目录（内容仍由构建者所有）。
        os.chmod(staging_abs, 0o755)
    except OSError as exc:
        raise BuildError(
            "cannot make the verified staging directory world-readable/traversable",
            stage="output",
            field="--output",
            expected="chmod 0755 on the verified package root",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    _rename_noreplace(staging_abs, os.path.abspath(output))


# ---------------------------------------------------------------------------
# 4. 受控干净解释器绑定（仅 DVX_RUNTIME_PYTHON，不回落）
# ---------------------------------------------------------------------------
def _probe_fail(message: str, *, expected: Any = None, actual: Any = None, hint: str | None = None):
    raise BuildError(
        message,
        stage="runtime",
        field=PROBE_ENV_VAR,
        expected=expected,
        actual=actual,
        hint=hint,
    )


def resolve_runtime_python(expected_version: str) -> str:
    """解析 ``DVX_RUNTIME_PYTHON`` 并探测：必须是干净 venv 中已安装同版本 wheel 的 Python。

    绝不回落到 ``sys.executable``、仓库源码路径、包/配置内容或 CLI 参数；未提供或
    不可用都直接报错（不跳过 runtime verify）。探测使用 ``-I -B``，不写字节码、不
    受 PYTHONPATH/用户站点影响。
    """
    env_value = os.environ.get(PROBE_ENV_VAR)
    if not env_value or not env_value.strip():
        _probe_fail(
            "DVX_RUNTIME_PYTHON is not set",
            expected="absolute path to a clean venv python with dvx-runtime installed",
            actual="unset",
            hint=(
                "create a clean Python 3.11 runtime venv, install the locked runtime "
                "dependencies and the dvx-runtime wheel, export DVX_RUNTIME_PYTHON=<venv>/bin/python, "
                "then re-run the builder"
            ),
        )
    if not os.path.isabs(env_value):
        _probe_fail(
            "DVX_RUNTIME_PYTHON must be an absolute interpreter path",
            expected="absolute path to a clean venv python",
            actual=env_value,
        )
    interpreter = os.path.abspath(env_value)
    if not os.path.isfile(interpreter):
        _probe_fail(
            "DVX_RUNTIME_PYTHON does not point to an existing file",
            expected="existing executable python in a clean venv",
            actual=env_value,
        )
    if not os.access(interpreter, os.X_OK):
        _probe_fail(
            "DVX_RUNTIME_PYTHON is not executable",
            expected="executable python",
            actual=env_value,
        )
    with tempfile.TemporaryDirectory(prefix="dvx-runtime-probe-") as probe_cwd:
        try:
            completed = subprocess.run(
                [interpreter, "-I", "-B", "-c", _PROBE_PYTHON],
                cwd=probe_cwd,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            _probe_fail(
                "probing DVX_RUNTIME_PYTHON timed out",
                expected="clean runtime interpreter importable within 120s",
                actual="timeout",
                hint="check the runtime venv; builder never falls back to another interpreter",
            )
            raise AssertionError from exc  # pragma: no cover
        except OSError as exc:
            _probe_fail(
                "DVX_RUNTIME_PYTHON could not be executed",
                expected="executable python",
                actual=f"{type(exc).__name__}: {exc}",
            )
            raise AssertionError from exc  # pragma: no cover
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip()[-600:]
        _probe_fail(
            "probing DVX_RUNTIME_PYTHON failed",
            expected="python that can import dvx-runtime and onnxruntime CPU",
            actual=f"exit {completed.returncode}: {tail}",
            hint="install the locked runtime venv and the local dvx-runtime wheel; do not point at the training env",
        )
    lines = [line for line in (completed.stdout or "").splitlines() if line.strip()]
    if not lines:
        _probe_fail(
            "DVX_RUNTIME_PYTHON probe returned no output",
            expected="JSON probe result",
            actual="empty stdout",
        )
    try:
        data = _strict_parse(lines[-1].encode("utf-8"), stage="runtime", field=PROBE_ENV_VAR)
    except BuildError as exc:
        _probe_fail(
            "DVX_RUNTIME_PYTHON probe output is not strict JSON",
            expected="JSON probe result",
            actual=str(exc),
        )
        raise AssertionError from exc  # pragma: no cover
    if not isinstance(data, dict) or data.get("ok") is not True:
        _probe_fail(
            "DVX_RUNTIME_PYTHON could not import the runtime stack",
            expected="importable dvx_runtime + onnxruntime CPU",
            actual=data.get("error") if isinstance(data, dict) else data,
            hint="use a clean Python 3.11 runtime venv with the lock and dvx-runtime wheel installed",
        )
    if (
        data.get("runtime_version") != expected_version
        or data.get("dist_version") != expected_version
    ):
        _probe_fail(
            "DVX_RUNTIME_PYTHON has a different or missing dvx-runtime version",
            expected={"runtime_version": expected_version, "dist_version": expected_version},
            actual={
                "runtime_version": data.get("runtime_version"),
                "dist_version": data.get("dist_version"),
            },
            hint="install the same-version local dvx-runtime wheel into the clean runtime venv",
        )
    if data.get("python") != [3, 11]:
        _probe_fail(
            "DVX_RUNTIME_PYTHON must be CPython 3.11",
            expected=[3, 11],
            actual=data.get("python"),
        )
    forbidden = data.get("forbidden_modules")
    if not isinstance(forbidden, list) or forbidden:
        _probe_fail(
            "DVX_RUNTIME_PYTHON is not a clean runtime venv (training/extra modules present)",
            expected="no torch/torchvision/dvisionix/onnx/PIL importable",
            actual=forbidden,
            hint="do not point DVX_RUNTIME_PYTHON at the training/build environment",
        )
    if data.get("gui_opencv") is not None:
        _probe_fail(
            "DVX_RUNTIME_PYTHON has GUI OpenCV installed",
            expected="only opencv-python-headless (approved runtime distribution)",
            actual={"opencv-python": data.get("gui_opencv")},
            hint="do not co-install opencv-python and opencv-python-headless in the runtime venv",
        )
    providers = data.get("ort_providers")
    if (
        not isinstance(providers, list)
        or "CPUExecutionProvider" not in providers
        or data.get("ort_device") != "CPU"
    ):
        _probe_fail(
            "DVX_RUNTIME_PYTHON onnxruntime does not expose the CPU provider",
            expected={"providers": "CPUExecutionProvider", "device": "CPU"},
            actual={"providers": providers, "device": data.get("ort_device")},
        )
    runtime_file = data.get("file")
    if not isinstance(runtime_file, str) or not runtime_file:
        _probe_fail(
            "DVX_RUNTIME_PYTHON dvx_runtime has no importable package file",
            expected="installed wheel under site-packages",
            actual=runtime_file,
        )
    runtime_real = os.path.realpath(runtime_file)
    repo_real = os.path.realpath(str(REPO_ROOT))
    source_real = os.path.realpath(str(RUNTIME_PROJECT_DIR))
    if (
        runtime_real == repo_real
        or runtime_real.startswith(repo_real + os.sep)
        or runtime_real.startswith(source_real + os.sep)
    ):
        _probe_fail(
            "DVX_RUNTIME_PYTHON imports dvx_runtime from the repository source tree",
            expected="installed dvx-runtime wheel",
            actual=runtime_real,
            hint="install the built wheel into a clean venv; never verify against the source tree",
        )
    if "site-packages" not in runtime_real.split(
        os.sep
    ) and "dist-packages" not in runtime_real.split(os.sep):
        _probe_fail(
            "DVX_RUNTIME_PYTHON does not import dvx_runtime from an installed distribution",
            expected="site-packages/dvx_runtime",
            actual=runtime_real,
        )
    return interpreter


def run_runtime_verify(runtime_python: str, package_dir: str, expected_case_count: int) -> dict:
    """用受控解释器执行 ``python -I -B -m dvx_runtime verify <staging>``；失败即失败。"""
    if not _is_plain_int(expected_case_count) or expected_case_count < 1:
        raise BuildError(
            "packages must carry at least one verification case",
            stage="verify",
            field=CASES_REL_PATH,
            expected="case_count >= 1",
            actual=expected_case_count,
        )
    package_abs = os.path.abspath(package_dir)
    try:
        completed = subprocess.run(
            [runtime_python, "-I", "-B", "-m", "dvx_runtime", "verify", package_abs],
            cwd=os.path.dirname(package_abs),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BuildError(
            "runtime verification timed out",
            stage="verify",
            field=PROBE_ENV_VAR,
            expected="dvx_runtime verify to finish within 600s",
            actual="timeout",
        ) from exc
    except OSError as exc:
        raise BuildError(
            "runtime verification could not be started",
            stage="verify",
            field=PROBE_ENV_VAR,
            expected="usable DVX_RUNTIME_PYTHON interpreter",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    if completed.returncode != 0:
        stderr_tail = (completed.stderr or "").strip()[-1200:]
        raise BuildError(
            "runtime verification failed on the staged package",
            stage="verify",
            field=CASES_REL_PATH,
            expected="dvx_runtime verify exit code 0",
            actual=f"exit {completed.returncode}: {stderr_tail}",
            hint="fix the package/graph or the clean runtime environment; builder never publishes an unverified package",
        )
    stdout = (completed.stdout or "").strip()
    if not stdout:
        raise BuildError(
            "runtime verification printed no JSON document",
            stage="verify",
            field=PROBE_ENV_VAR,
            expected="one dvx_verification JSON document on stdout",
            actual="empty stdout",
        )
    document = _strict_parse(stdout.encode("utf-8"), stage="verify", field="dvx_verification")
    if not isinstance(document, dict):
        raise BuildError(
            "runtime verification output is not a JSON object",
            stage="verify",
            field="dvx_verification",
            expected="object",
            actual=type(document).__name__,
        )
    expected = {
        "kind": VERIFICATION_KIND,
        "schema_version": SCHEMA_VERSION,
        "passed": True,
        "case_count": expected_case_count,
    }
    if document != expected:
        raise BuildError(
            "runtime verification document does not confirm every golden case",
            stage="verify",
            field="dvx_verification",
            expected=expected,
            actual=document,
        )
    return document


__all__ = [
    "BATCH_DIM_NAME",
    "CASES_REL_PATH",
    "CHECKSUMS_REL_PATH",
    "CLASSES_REL_PATH",
    "GRAPH_REL_PATH",
    "MANIFEST_REL_PATH",
    "PROBE_ENV_VAR",
    "USAGE",
    "build_dependencies_block",
    "build_entry_block",
    "build_manifest",
    "build_postprocess_block",
    "build_preprocess_block",
    "build_provenance_block",
    "build_resources_block",
    "canonical_json_bytes",
    "canonical_sha256",
    "compact_json_bytes",
    "finalize_package",
    "inspect_and_scrub_graph",
    "publish_no_replace",
    "resolve_runtime_python",
    "run_runtime_verify",
    "validate_export_result",
    "validate_legacy_provenance",
]
