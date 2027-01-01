# -*- coding: utf-8 -*-
"""运行端测试包夹具：用独立实现生成小型合法模型包 v1 与可复现的破坏器。

本文件**不 import dvx_runtime**（避免与被测实现共享真值）：ONNX 小图由
``_onnx_fixture`` 手工编码；预处理/raw/期望结果用 NumPy/cv2/数学独立计算；
清单/摘要/校验和按已批准契约 v2 的字段语义手写。测试可调用 ``make_package``
得到正常包，再用下列 helper 做定点破坏并重写校验和（校验和本身也用于负向测试）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
from importlib import metadata as importlib_metadata

import _onnx_fixture
import cv2
import numpy as np

SIZE = 8
DETECTION_SIZE = 64
DETECTION_STRIDES = (4, 8, 16, 32)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = ["alpha", "beta", "gamma"]
MULTI_HEADS = (("licence", ["a", "b", "c"]), ("logo", ["x", "y"]))
MULTI_BIAS = {"licence": [1.2, 0.1, -0.4], "logo": [0.6, -0.2]}
FEATURE_SPACE = "fixture_space"
EMBEDDING_DIM = 3
TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}
SCOPE = "all_parameters_and_buffers_sha256_conservative_including_training_head"
RUNTIME_VERSION = importlib_metadata.version("dvx-runtime")
DISTRIBUTIONS = {
    name: importlib_metadata.version(name)
    for name in (
        "numpy",
        "opencv-python-headless",
        "onnxruntime",
        "flatbuffers",
        "protobuf",
        "packaging",
    )
}
SYNTHETIC_IMAGES = (
    ("img_00", (5, 7)),
    ("img_01", (6, 4)),
    ("img_02", (9, 3)),
    ("img_03", (4, 10)),
)
TASK_SIZES = {
    "classification": SIZE,
    "retrieval": SIZE,
    "detection": DETECTION_SIZE,
    "segmentation": SIZE,
    "multi_task_classification": SIZE,
}
REFERENCE_CASES = (
    ("b1_00", ("img_00",)),
    ("b2_00", ("img_01", "img_02")),
    ("b4_00", ("img_00", "img_01", "img_02", "img_03")),
)
MULTI_TASK_CASES = (
    ("b1_00", ("img_00",), None),
    ("b2_00", ("img_01", "img_02"), ["logo", "logo"]),
    ("b4_00", ("img_00", "img_01", "img_02", "img_03"), ["licence", "logo", "logo", "licence"]),
)


def size_for(task_type: str) -> int:
    return TASK_SIZES[task_type]


def detection_bias(name: str, channels: int, height: int, width: int) -> list[float]:
    """确定性偏置向量（`[-2.5, 2.5]` 步长 0.05）；图与参考 raw 共用同一值。"""
    seed = sum(ord(char) for char in name)
    count = channels * height * width
    return [
        float(np.float32(((index * 37 + seed * 13) % 101 - 50) / 20.0)) for index in range(count)
    ]


# ---------------------------------------------------------------------------
# 小型通用 helper
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(payload) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(payload) -> str:
    return _sha256_bytes(_canonical_bytes(payload))


def _json_file_bytes(payload) -> bytes:
    return _canonical_bytes(payload) + b"\n"


def _write_bytes(path, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


def _write_json(path, payload) -> None:
    _write_bytes(path, _json_file_bytes(payload))


def _float32_le_bytes(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array, dtype=np.float32).astype("<f4", copy=False).tobytes()


def _list_files(root) -> list[str]:
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            relative = os.path.relpath(os.path.join(dirpath, filename), root).replace(os.sep, "/")
            found.append(relative)
    return sorted(found)


def rewrite_checksums(root, *, update: bool = True) -> dict:
    """按当前实际文件重写 checksums.json（默认排除自身）。"""
    root = str(root)
    entries = []
    for relative in _list_files(root):
        if relative == "checksums.json":
            continue
        with open(os.path.join(root, relative), "rb") as handle:
            data = handle.read()
        entries.append(
            {
                "path": relative,
                "size": len(data),
                "sha256": _sha256_bytes(data),
            }
        )
    payload = {"schema_version": 1, "algorithm": "sha256", "files": entries}
    if update:
        _write_json(os.path.join(root, "checksums.json"), payload)
    return payload


def write_file(root, relative: str, data, *, update_checksums: bool = True) -> None:
    if isinstance(data, str):
        data = data.encode("utf-8")
    _write_bytes(os.path.join(str(root), relative), data)
    if update_checksums:
        rewrite_checksums(root)


def read_json(root, relative: str):
    with open(os.path.join(str(root), relative), "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def read_manifest(root) -> dict:
    return read_json(root, "manifest.json")


def read_cases(root) -> dict:
    return read_json(root, "verification/cases.json")


def write_manifest(root, manifest: dict, *, update_checksums: bool = True) -> None:
    _write_json(os.path.join(str(root), "manifest.json"), manifest)
    if update_checksums:
        rewrite_checksums(root)


def write_cases(root, cases_payload: dict, *, update_checksums: bool = True) -> None:
    _write_json(os.path.join(str(root), "verification/cases.json"), cases_payload)
    if update_checksums:
        rewrite_checksums(root)


def mutate_manifest(root, mutator, *, update_checksums: bool = True) -> dict:
    manifest = read_manifest(root)
    mutator(manifest)
    write_manifest(root, manifest, update_checksums=update_checksums)
    return manifest


def mutate_cases(root, mutator, *, update_checksums: bool = True) -> dict:
    payload = read_cases(root)
    mutator(payload)
    write_cases(root, payload, update_checksums=update_checksums)
    return payload


def copy_package(source, destination):
    shutil.copytree(source, destination)
    return str(destination)


def case_by_id(cases_payload: dict, case_id: str) -> dict:
    for case in cases_payload["cases"]:
        if case["id"] == case_id:
            return case
    raise KeyError(case_id)


def mutate_expected(root, case_id: str, mutator, *, update_checksums: bool = True) -> None:
    cases_payload = read_cases(root)
    case = case_by_id(cases_payload, case_id)
    path = os.path.join(str(root), case["expected"])
    with open(path, "rb") as handle:
        expected = json.loads(handle.read().decode("utf-8"))
    mutator(expected)
    _write_json(path, expected)
    if update_checksums:
        rewrite_checksums(root)


def corrupt_tensor(
    root, case_id: str, kind: str, *, delta: float = 0.25, update_checksums: bool = True
) -> None:
    """kind='raw' 修改 raw 输出张量；kind='input' 修改输入张量（保持 shape 与有限值）。"""
    manifest = read_manifest(root)
    cases_payload = read_cases(root)
    case = case_by_id(cases_payload, case_id)
    if kind == "raw":
        output_name = next(iter(case["outputs"]))
        record = case["outputs"][output_name]
    elif kind == "input":
        record = case["inputs"]["image"]
    else:  # pragma: no cover - 测试参数错误
        raise ValueError(kind)
    path = os.path.join(str(root), record["path"])
    with open(path, "rb") as handle:
        data = handle.read()
    array = np.frombuffer(data, dtype="<f4").copy()
    array[0] = np.float32(array[0] + np.float32(delta))
    _write_bytes(path, array.astype("<f4", copy=False).tobytes())
    if update_checksums:
        rewrite_checksums(root)
    del manifest


# ---------------------------------------------------------------------------
# 已批准契约 v2 的独立清单块
# ---------------------------------------------------------------------------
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


def preprocess_block(task_type: str) -> dict:
    center_crop = task_type in ("classification", "multi_task_classification")
    scale_op = "divide" if task_type == "retrieval" else "multiply"
    size = TASK_SIZES[task_type]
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
            "size_hw": [size, size],
            "resize": {"mode": "stretch", "antialias": False},
            "interpolation": "INTER_LINEAR",
            "coordinates": "pixel_center_half_offset",
            "border": "replicate",
            "rounding": "opencv_uint8_inter_linear",
            "antialias": False,
            "crop": (
                {"enabled": True, "type": "center_crop", "size_hw": [size, size], "identity": True}
                if center_crop
                else {"enabled": False}
            ),
            "pad": {"enabled": False},
            "scale_op": scale_op,
            "scale": (1.0 / 255.0) if scale_op == "multiply" else 255.0,
            "mean": list(MEAN),
            "std": list(STD),
            "layout": "CHW",
            "dtype": "float32",
            "geometry": {
                "scale": "processed_hw_over_original_hw",
                "offset_hw": [0, 0],
                "letterbox": False,
            },
        },
    }


def postprocess_block(task_type: str) -> dict:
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
    if task_type == "detection":
        return {
            "algorithm": "yolo_ltrb_nms",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "cls_outputs": [f"cls_{index}" for index in range(4)],
                "reg_outputs": [f"reg_{index}" for index in range(4)],
                "strides": list(DETECTION_STRIDES),
                "topk_per_level": 1000,
                "score_threshold": 0.5,
                "iou_threshold": 0.5,
                "max_detections": 100,
                "score_activation": "sigmoid",
                "reg_activation": "none",
                "grid_offset": 0.5,
                "ltrb_unit": "stride",
                "flatten_order": "location_major_then_class",
                "tie_break": "score_descending_then_level_ascending_then_flat_index_ascending",
                "processed_clip": {"min": 0, "max": "S"},
                "coord_order": "xyxy",
                "class_offset": "label_times_max_coord_plus_one",
                "max_coord_scope": "per_image_retained_candidates_all_four_coords",
                "nms_iou_epsilon": 1e-8,
                "nms_suppression": "iou_greater_than_threshold",
                "nms_area_plus_one": False,
                "nms_order": "score_descending_then_level_ascending_then_flat_index_ascending",
                "nms_truncation": "max_detections",
                "geometry": {
                    "scale": "processed_hw_over_original_hw",
                    "offset_hw": [0, 0],
                    "letterbox": False,
                },
            },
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
        head_order = [name for name, _ in MULTI_HEADS]
        return {
            "algorithm": "routed_softmax_topk",
            "version": 1,
            "order": list(POSTPROCESS_ORDER[task_type]),
            "params": {
                "head_order": head_order,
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
    return {
        "algorithm": "embedding_identity",
        "version": 1,
        "order": list(POSTPROCESS_ORDER[task_type]),
        "params": {
            "input": "embedding",
            "feature_space": FEATURE_SPACE,
            "embedding_dim": EMBEDDING_DIM,
            "normalization": "l2",
            "similarity": "cosine",
            "norm_target": 1.0,
            "norm_tolerance": dict(TOLERANCE),
        },
    }


def entry_block(task_type: str) -> dict:
    if task_type == "classification":
        return {
            "predict": {
                "graph": "graphs/model.onnx",
                "opset": 17,
                "inputs": [
                    {
                        "name": "image",
                        "dtype": "float32",
                        "axes": "NCHW",
                        "shape": ["B", 3, SIZE, SIZE],
                        "semantic": "preprocessed_rgb",
                    }
                ],
                "outputs": [
                    {
                        "name": "output",
                        "dtype": "float32",
                        "axes": "NC",
                        "shape": ["B", len(CLASSES)],
                        "semantic": "logits",
                    }
                ],
                "output_path_map": {"output": "output"},
            }
        }
    if task_type == "detection":
        outputs = []
        for index, stride in enumerate(DETECTION_STRIDES):
            grid = DETECTION_SIZE // stride
            outputs.append(
                {
                    "name": f"cls_{index}",
                    "dtype": "float32",
                    "axes": "NCHW",
                    "shape": ["B", len(CLASSES), grid, grid],
                    "semantic": "detection_raw",
                    "level": index,
                }
            )
            outputs.append(
                {
                    "name": f"reg_{index}",
                    "dtype": "float32",
                    "axes": "NCHW",
                    "shape": ["B", 4, grid, grid],
                    "semantic": "detection_raw",
                    "level": index,
                }
            )
        return {
            "predict": {
                "graph": "graphs/model.onnx",
                "opset": 17,
                "inputs": [
                    {
                        "name": "image",
                        "dtype": "float32",
                        "axes": "NCHW",
                        "shape": ["B", 3, DETECTION_SIZE, DETECTION_SIZE],
                        "semantic": "preprocessed_rgb",
                    }
                ],
                "outputs": outputs,
                "output_path_map": {
                    **{f"cls_{index}": f"cls[{index}]" for index in range(4)},
                    **{f"reg_{index}": f"reg[{index}]" for index in range(4)},
                },
            }
        }
    if task_type == "segmentation":
        return {
            "predict": {
                "graph": "graphs/model.onnx",
                "opset": 17,
                "inputs": [
                    {
                        "name": "image",
                        "dtype": "float32",
                        "axes": "NCHW",
                        "shape": ["B", 3, SIZE, SIZE],
                        "semantic": "preprocessed_rgb",
                    }
                ],
                "outputs": [
                    {
                        "name": "output",
                        "dtype": "float32",
                        "axes": "NCHW",
                        "shape": ["B", len(CLASSES), SIZE, SIZE],
                        "semantic": "semantic_logits",
                    }
                ],
                "output_path_map": {"output": "output"},
            }
        }
    if task_type == "multi_task_classification":
        outputs = []
        for name, classes in MULTI_HEADS:
            outputs.append(
                {
                    "name": name,
                    "dtype": "float32",
                    "axes": "NC",
                    "shape": ["B", len(classes)],
                    "semantic": "logits",
                    "head": name,
                }
            )
        return {
            "predict": {
                "graph": "graphs/model.onnx",
                "opset": 17,
                "inputs": [
                    {
                        "name": "image",
                        "dtype": "float32",
                        "axes": "NCHW",
                        "shape": ["B", 3, SIZE, SIZE],
                        "semantic": "preprocessed_rgb",
                    }
                ],
                "outputs": outputs,
                "output_path_map": {name: name for name, _ in MULTI_HEADS},
            }
        }
    return {
        "embed": {
            "graph": "graphs/model.onnx",
            "opset": 17,
            "inputs": [
                {
                    "name": "image",
                    "dtype": "float32",
                    "axes": "NCHW",
                    "shape": ["B", 3, SIZE, SIZE],
                    "semantic": "preprocessed_rgb",
                }
            ],
            "outputs": [
                {
                    "name": "embedding",
                    "dtype": "float32",
                    "axes": "ND",
                    "shape": ["B", EMBEDDING_DIM],
                    "semantic": "embedding",
                }
            ],
            "output_path_map": {"embedding": "output"},
        }
    }


def dependencies_block() -> dict:
    return {
        "runtime": {"name": "dvx-runtime", "version": RUNTIME_VERSION},
        "python": "3.11",
        "os": "linux",
        "arch": "x86_64",
        "provider": "CPUExecutionProvider",
        "precision": "float32",
        "distributions": dict(DISTRIBUTIONS),
    }


def legacy_preprocessing() -> dict:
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
            "height": SIZE,
            "width": SIZE,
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
            "mean": list(MEAN),
            "std": list(STD),
            "formula": "(pixel/255 - mean) / std",
            "dtype": "float32",
        },
        "layout": "CHW",
        "output_dtype": "float32",
        "augmentation": None,
    }
    return {"descriptor": descriptor, "fingerprint": _canonical_sha256(descriptor)}


def provenance_block(task_type: str, preprocess: dict) -> dict:
    structure = _sha256_bytes(f"fixture-structure-{task_type}".encode("utf-8"))
    weights = _sha256_bytes(f"fixture-weights-{task_type}".encode("utf-8"))
    config = _sha256_bytes(b"fixture-config")
    model_type = {
        "classification": "FixtureLinearClassifier",
        "detection": "FixtureYoloDetector",
        "segmentation": "FixtureSegmentationModel",
        "multi_task_classification": "FixtureMultiTaskClassifier",
        "retrieval": "FixtureEmbeddingModel",
    }[task_type]
    provenance = {
        "model_type": model_type,
        "model_structure_sha256": structure,
        "model_weights_sha256": weights,
        "model_weights_scope": SCOPE,
        "config_sha256": config,
        "preprocess_sha256": _canonical_sha256(preprocess),
        "producer_version": RUNTIME_VERSION,
        "weight_source": "state_dict",
        "usage": "synthetic fixture package for dvx-runtime tests",
    }
    if task_type == "retrieval":
        preprocessing = legacy_preprocessing()
        provenance["legacy"] = {
            "s1r": {
                "schema_version": 1,
                "entry": "embed",
                "feature_space": FEATURE_SPACE,
                "embedding_dim": EMBEDDING_DIM,
                "similarity": "cosine",
                "normalization": "l2",
                "preprocessing": preprocessing,
                "model_type": model_type,
                "model_id": f"{model_type}:{weights}",
                "model_structure_sha256": structure,
                "model_weights_sha256": weights,
                "model_weights_scope": SCOPE,
                "training_head_included_in_weight_fingerprint": True,
            }
        }
    return provenance


def manifest_for(task_type: str) -> dict:
    preprocess = preprocess_block(task_type)
    provenance = provenance_block(task_type, preprocess)
    return {
        "kind": "dvx_model_package",
        "schema_version": 1,
        "task_type": task_type,
        "model_id": "sha256:" + provenance["model_structure_sha256"],
        "weights_id": "sha256:" + provenance["model_weights_sha256"],
        "provenance": provenance,
        "entries": entry_block(task_type),
        "bounds": {"B": [1, 4]},
        "preprocess": preprocess,
        "postprocess": postprocess_block(task_type),
        "resources": (
            []
            if task_type == "retrieval"
            else [{"role": "classes", "path": "resources/classes.json"}]
        ),
        "dependencies": dependencies_block(),
        "checksums": "checksums.json",
        "verification": "verification/cases.json",
    }


# ---------------------------------------------------------------------------
# 预处理 / 参考 raw / 期望结果（独立实现，公差与运行端独立）
# ---------------------------------------------------------------------------
def _synthetic_rgb(height: int, width: int, index: int) -> np.ndarray:
    ys = np.arange(height, dtype=np.int64)[:, None]
    xs = np.arange(width, dtype=np.int64)[None, :]
    red = (ys * 17 + xs * 29 + index * 31 + 13) % 256
    green = (ys * 31 + xs * 7 + index * 11 + 55) % 256
    blue = (ys * 11 + xs * 19 + index * 23 + 89) % 256
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


def preprocess_rgb(rgb: np.ndarray, task_type: str) -> np.ndarray:
    params = preprocess_block(task_type)["params"]
    size = TASK_SIZES[task_type]
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32)
    if params["scale_op"] == "multiply":
        arr = arr * np.float32(params["scale"])
    else:
        arr = arr / np.float32(params["scale"])
    mean = np.asarray(params["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(params["std"], dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _detection_raw(batch: int, *, empty: bool = False) -> dict:
    """确定性检测 raw：level 0 有一个高分候选（class 1, y=2, x=3, ltrb=0.25），其余 -12。"""
    raw = {}
    class_count = len(CLASSES)
    for level, stride in enumerate(DETECTION_STRIDES):
        grid = DETECTION_SIZE // stride
        cls = np.full((batch, class_count, grid, grid), -12.0, dtype=np.float32)
        reg = np.zeros((batch, 4, grid, grid), dtype=np.float32)
        if level == 0 and not empty:
            cls[:, 1, 2, 3] = np.float32(2.0)
            reg[:, :, 2, 3] = np.float32(0.25)
        raw[f"cls_{level}"] = cls
        raw[f"reg_{level}"] = reg
    return raw


def _segmentation_logits() -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    class_map = ((ys * 3 + xs * 5 + ys * xs) % len(CLASSES)).astype(np.int64)
    logits = np.full((len(CLASSES), SIZE, SIZE), -1.0, dtype=np.float32)
    for class_id in range(len(CLASSES)):
        logits[class_id][class_map == class_id] = np.float32(1.0)
    return logits, class_map


def _segmentation_raw(batch: int) -> np.ndarray:
    logits, _ = _segmentation_logits()
    return np.ascontiguousarray(np.tile(logits[None, ...], (batch, 1, 1, 1)), dtype=np.float32)


def _multi_task_raw(batch: int) -> dict:
    return {
        name: np.ascontiguousarray(
            np.tile(np.asarray(MULTI_BIAS[name], dtype=np.float32), (batch, 1)), dtype=np.float32
        )
        for name, _ in MULTI_HEADS
    }


def reference_raw(input_batch: np.ndarray, task_type: str, *, detection_empty: bool = False):
    batch = int(input_batch.shape[0])
    if task_type == "detection":
        return _detection_raw(batch, empty=detection_empty)
    if task_type == "segmentation":
        return _segmentation_raw(batch)
    if task_type == "multi_task_classification":
        return _multi_task_raw(batch)
    raw = np.mean(input_batch, axis=(2, 3), dtype=np.float32).astype(np.float32)
    if task_type == "retrieval":
        norms = np.sqrt(np.sum(raw.astype(np.float64) ** 2, axis=1, keepdims=True)).astype(
            np.float32
        )
        raw = (raw / norms).astype(np.float32)
    return np.ascontiguousarray(raw)


def _softmax_topk(logits: list[float], class_names: list[str]):
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    denominator = math.fsum(exponentials)
    probs = [value / denominator for value in exponentials]
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    topk = [
        {"id": class_id, "name": class_names[class_id], "score": probs[class_id]}
        for class_id in order[: min(5, len(probs))]
    ]
    return probs, topk


def _detection_results(raw: dict, original_hws: list[list[int]]) -> list[dict]:
    """独立实现 yolo_ltrb_nms 参考解码（契约 §3；仅用于生成黄金期望）。"""
    params = postprocess_block("detection")["params"]
    strides = params["strides"]
    cls_names = params["cls_outputs"]
    reg_names = params["reg_outputs"]
    threshold = np.float32(params["score_threshold"])
    iou_threshold = float(params["iou_threshold"])
    topk = int(params["topk_per_level"])
    max_detections = int(params["max_detections"])
    epsilon = float(params["nms_iou_epsilon"])
    size = DETECTION_SIZE
    batch = int(raw[cls_names[0]].shape[0])
    results = []
    for sample in range(batch):
        cand_boxes = []
        cand_scores = []
        cand_labels = []
        cand_levels = []
        cand_flats = []
        for level, stride in enumerate(strides):
            cls = raw[cls_names[level]][sample]
            reg = raw[reg_names[level]][sample]
            class_count, height, width = int(cls.shape[0]), int(cls.shape[1]), int(cls.shape[2])
            probs = (np.float32(1.0) / (np.float32(1.0) + np.exp(-cls))).astype(np.float32)
            flat_scores = probs.transpose(1, 2, 0).reshape(-1)
            ranked = np.argsort(-flat_scores, kind="stable")[: min(topk, flat_scores.size)]
            for raw_index in ranked:
                score = flat_scores[raw_index]
                if score < threshold:
                    continue
                flat = int(raw_index)
                label = flat % class_count
                location = flat // class_count
                y, x = divmod(location, width)
                stride_f = np.float32(stride)
                cx = (np.float32(x) + np.float32(params["grid_offset"])) * stride_f
                cy = (np.float32(y) + np.float32(params["grid_offset"])) * stride_f
                ltrb = reg[:, y, x] * stride_f
                box = np.asarray(
                    [cx - ltrb[0], cy - ltrb[1], cx + ltrb[2], cy + ltrb[3]], dtype=np.float32
                )
                box = np.clip(box, np.float32(0.0), np.float32(size)).astype(np.float32)
                cand_boxes.append(box)
                cand_scores.append(score)
                cand_labels.append(label)
                cand_levels.append(level)
                cand_flats.append(flat)
        if not cand_boxes:
            results.append({"boxes": [], "scores": [], "labels": []})
            continue
        boxes = np.stack(cand_boxes)
        scores = np.asarray(cand_scores, dtype=np.float32)
        labels = np.asarray(cand_labels, dtype=np.int64)
        levels = np.asarray(cand_levels, dtype=np.int64)
        flats = np.asarray(cand_flats, dtype=np.int64)
        max_coord = np.float32(boxes.max())
        offsets = (labels.astype(np.float32) * (max_coord + np.float32(1.0))).astype(np.float32)
        shifted = (boxes + offsets[:, None]).astype(np.float32)
        order = sorted(
            range(len(cand_boxes)),
            key=lambda i: (-float(scores[i]), int(levels[i]), int(flats[i])),
        )
        suppressed = [False] * len(cand_boxes)
        selected = []
        for index in order:
            if suppressed[index]:
                continue
            selected.append(index)
            if len(selected) >= max_detections:
                break
            anchor = shifted[index]
            area_a = max(0.0, float(anchor[2] - anchor[0])) * max(0.0, float(anchor[3] - anchor[1]))
            for other in range(len(cand_boxes)):
                if suppressed[other]:
                    continue
                box_b = shifted[other]
                area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
                ix1 = max(float(anchor[0]), float(box_b[0]))
                iy1 = max(float(anchor[1]), float(box_b[1]))
                ix2 = min(float(anchor[2]), float(box_b[2]))
                iy2 = min(float(anchor[3]), float(box_b[3]))
                intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = area_a + area_b - intersection + epsilon
                if intersection / union > iou_threshold:
                    suppressed[other] = True
        height, width = original_hws[sample]
        scale_h = np.float32(size / height)
        scale_w = np.float32(size / width)
        out_boxes = []
        out_scores = []
        out_labels = []
        for index in selected:
            box = boxes[index]
            x1 = float(np.clip(box[0] / scale_w, np.float32(0.0), np.float32(max(width - 1, 0))))
            y1 = float(np.clip(box[1] / scale_h, np.float32(0.0), np.float32(max(height - 1, 0))))
            x2 = float(np.clip(box[2] / scale_w, np.float32(0.0), np.float32(max(width - 1, 0))))
            y2 = float(np.clip(box[3] / scale_h, np.float32(0.0), np.float32(max(height - 1, 0))))
            out_boxes.append([x1, y1, x2, y2])
            out_scores.append(float(scores[index]))
            out_labels.append(int(labels[index]))
        results.append({"boxes": out_boxes, "scores": out_scores, "labels": out_labels})
    return results


def _segmentation_results(raw: np.ndarray, original_hws: list[list[int]]) -> list[dict]:
    size = int(raw.shape[2])
    results = []
    for sample in range(int(raw.shape[0])):
        class_map = np.argmax(raw[sample], axis=0)
        height, width = original_hws[sample]
        rows = (np.arange(height, dtype=np.int64) * size) // height
        cols = (np.arange(width, dtype=np.int64) * size) // width
        mask = class_map[rows][:, cols]
        results.append({"mask": [[int(value) for value in row] for row in mask]})
    return results


def _multi_task_results(raw: dict, tasks: list[str] | None) -> list[dict]:
    class_by_head = {name: list(classes) for name, classes in MULTI_HEADS}
    batch = int(raw[MULTI_HEADS[0][0]].shape[0])
    results = []
    for sample in range(batch):
        selected = [name for name, _ in MULTI_HEADS] if tasks is None else [tasks[sample]]
        items = []
        for name in selected:
            logits = [float(value) for value in raw[name][sample]]
            probs, topk = _softmax_topk(logits, class_by_head[name])
            items.append({"name": name, "probs": probs, "topk": topk})
        results.append({"heads": items})
    return results


def expected_results(
    raw,
    task_type: str,
    original_hws: list[list[int]],
    entry: str,
    *,
    tasks: list[str] | None = None,
) -> list[dict]:
    if task_type == "classification":
        results = []
        for index in range(int(raw.shape[0])):
            probs, topk = _softmax_topk([float(value) for value in raw[index]], list(CLASSES))
            results.append({"probs": probs, "topk": topk})
    elif task_type == "retrieval":
        results = [
            {"embedding": [float(value) for value in raw[index]], "feature_space": FEATURE_SPACE}
            for index in range(int(raw.shape[0]))
        ]
    elif task_type == "detection":
        results = _detection_results(raw, original_hws)
    elif task_type == "segmentation":
        results = _segmentation_results(raw, original_hws)
    else:
        results = _multi_task_results(raw, tasks)
    predictions = []
    for index, result in enumerate(results):
        predictions.append(
            {
                "kind": "dvx_prediction",
                "schema_version": 1,
                "task_type": task_type,
                "entry": entry,
                "index": index,
                "original_hw": list(original_hws[index]),
                "result": result,
            }
        )
    return predictions


# ---------------------------------------------------------------------------
# 导出记录 / 图元数据 / 图重建
# ---------------------------------------------------------------------------
def canonical_export_record(manifest: dict) -> dict:
    task_type = manifest["task_type"]
    entry_name = next(iter(manifest["entries"]))
    entry = manifest["entries"][entry_name]
    output_names = [tensor["name"] for tensor in entry["outputs"]]
    size = int(entry["inputs"][0]["shape"][2])
    preprocess = manifest["preprocess"]
    export_preprocess = {
        "task_type": task_type,
        "image_size": size,
        "mean": list(preprocess["params"]["mean"]),
        "std": list(preprocess["params"]["std"]),
        "scale": 1.0 / 255.0,
    }
    extra = {
        "backend": "trace",
        "simplify": False,
        "output_path_map": dict(entry["output_path_map"]),
    }
    if task_type == "retrieval":
        legacy = manifest["provenance"]["legacy"]["s1r"]
        export_preprocess["extra"] = copy.deepcopy(legacy["preprocessing"])
        for key in (
            "entry",
            "feature_space",
            "embedding_dim",
            "similarity",
            "normalization",
            "model_type",
            "model_id",
            "model_structure_sha256",
            "model_weights_sha256",
            "model_weights_scope",
            "preprocessing",
        ):
            extra[key] = copy.deepcopy(legacy[key])
        extra["provenance"] = copy.deepcopy(legacy)
    return {
        "path": "graphs/model.onnx",
        "format": "onnx",
        "input_names": ["image"],
        "input_shapes": [[1, 3, size, size]],
        "output_names": output_names,
        "opset": 17,
        "dynamic_axes": {
            "image": {"0": "batch_size"},
            **{name: {"0": "batch_size"} for name in output_names},
        },
        "preprocess": export_preprocess,
        "parity_max_abs_diff": None,
        "extra": extra,
    }


def graph_metadata(manifest: dict, record: dict) -> list[tuple[str, str]]:
    entry_name = next(iter(manifest["entries"]))
    entry = manifest["entries"][entry_name]
    preprocess = record.get("preprocess", {})
    properties = [
        ("normalize_mean", json.dumps(preprocess.get("mean", []), separators=(",", ":"))),
        ("normalize_std", json.dumps(preprocess.get("std", []), separators=(",", ":"))),
        ("normalize_scale", json.dumps(preprocess.get("scale", 1.0 / 255.0))),
        (
            "output_path_map",
            json.dumps(entry["output_path_map"], separators=(",", ":"), sort_keys=True),
        ),
        (
            "dvisionix_export",
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        ),
    ]
    return properties


def _bias_outputs_spec(specs: list[dict]) -> list[dict]:
    """把 ``{"name","dims"}`` 声明转成 ONNX fixture 的常量偏置输出规格。

    ``dims`` 是图里声明的输出维（可含符号维或未知 ``None``）；可选的 ``concrete``
    给出图实际算出的固定维（默认等于 ``dims``），用于“声明符号维、实际逐批形状
    由 run 核对”的夹具。
    """
    result = []
    for spec in specs:
        dims = list(spec["dims"])
        concrete = list(spec.get("concrete", dims))
        kind = spec.get("kind", "bias")
        width = 1
        for dim in concrete[1:]:
            width *= int(dim)
        item = {
            "name": spec["name"],
            "dims": dims,
            "kind": kind,
            "bias": [0.0] * width,
        }
        if kind == "dynamic":
            item["concrete"] = concrete
        elif len(concrete) >= 3:
            item["reshape"] = [0] + [int(value) for value in concrete[1:]]
        result.append(item)
    return result


def regenerate_graph(
    root,
    *,
    export_record_override: dict | None = None,
    export_record_patch: dict | None = None,
    metadata_remove: tuple[str, ...] = (),
    input_name: str = "image",
    input_dims: list | None = None,
    output_name: str | None = None,
    output_dims: list | None = None,
    projection_dim: int | None = None,
    opset: int = 17,
    ir_version: int = 8,
    graph_task_type: str | None = None,
    include_export: bool = True,
    include_top_map: bool = True,
    graph_outputs: list[dict] | None = None,
    output_elem_type: int = 1,
) -> dict:
    manifest = read_manifest(root)
    task_type = graph_task_type or manifest["task_type"]
    entry = manifest["entries"][next(iter(manifest["entries"]))]
    default_output_name = entry["outputs"][0]["name"]
    default_output_dim = int(entry["outputs"][0]["shape"][1])
    size = int(entry["inputs"][0]["shape"][2])
    if export_record_override is not None:
        record = copy.deepcopy(export_record_override)
    else:
        record = canonical_export_record(manifest)
        if export_record_patch:
            record.update(copy.deepcopy(export_record_patch))
    if output_name is None:
        output_name = default_output_name
    if output_dims is None:
        output_dims = [
            "batch_size",
            projection_dim if projection_dim is not None else default_output_dim,
        ]
    if input_dims is None:
        input_dims = ["batch_size", 3, size, size]
    outputs_spec = None
    if graph_outputs is not None:
        outputs_spec = _bias_outputs_spec(graph_outputs)
    elif task_type in ("detection", "segmentation", "multi_task_classification"):
        outputs_spec = _bias_outputs_spec(
            [
                {"name": tensor["name"], "dims": ["batch_size"] + list(tensor["shape"][1:])}
                for tensor in entry["outputs"]
            ]
        )
    properties = graph_metadata(manifest, record)
    filtered = []
    for key, value in properties:
        if key in metadata_remove:
            continue
        if not include_export and key == "dvisionix_export":
            continue
        if not include_top_map and key == "output_path_map":
            continue
        filtered.append((key, value))
    data = _onnx_fixture.model_bytes(
        task_type=task_type,
        input_dims=input_dims,
        output_dims=output_dims,
        metadata_props=filtered,
        input_name=input_name,
        output_name=output_name,
        projection_dim=projection_dim,
        opset=opset,
        ir_version=ir_version,
        outputs_spec=outputs_spec,
        output_elem_type=output_elem_type,
    )
    write_file(root, "graphs/model.onnx", data, update_checksums=True)
    return record


# ---------------------------------------------------------------------------
# 包生成
# ---------------------------------------------------------------------------
def _write_synthetic_images(root) -> list[dict]:
    records = []
    for index, (image_id, (height, width)) in enumerate(SYNTHETIC_IMAGES):
        relative = f"verification/images/{image_id}.png"
        absolute = os.path.join(root, relative)
        os.makedirs(os.path.dirname(absolute), exist_ok=True)
        rgb = _synthetic_rgb(height, width, index)
        if not cv2.imwrite(absolute, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("fixture failed to write PNG")
        readback = cv2.imread(absolute, cv2.IMREAD_COLOR)
        if readback is None:
            raise RuntimeError("fixture failed to read back PNG")
        rgb = np.ascontiguousarray(cv2.cvtColor(readback, cv2.COLOR_BGR2RGB))
        records.append(
            {
                "id": image_id,
                "path": relative,
                "abs_path": absolute,
                "height": int(rgb.shape[0]),
                "width": int(rgb.shape[1]),
                "rgb": rgb,
            }
        )
    return records


def _graph_for(
    manifest: dict,
    task_type: str,
    detection_empty: bool,
    symbolic_output_positions: tuple[int, ...] = (),
) -> bytes:
    """按任务类型生成与 case raw 一致的小图（多输出走常量偏置规格）。"""
    entry = manifest["entries"][next(iter(manifest["entries"]))]
    output_tensors = entry["outputs"]
    size = TASK_SIZES[task_type]
    record = canonical_export_record(manifest)
    if task_type in ("classification", "retrieval"):
        output_name = output_tensors[0]["name"]
        output_dim = int(output_tensors[0]["shape"][1])
        symbolic = 1 in symbolic_output_positions
        return _onnx_fixture.model_bytes(
            task_type=task_type,
            input_dims=["batch_size", 3, size, size],
            output_dims=["batch_size", "symbolic_1" if symbolic else output_dim],
            metadata_props=graph_metadata(manifest, record),
            output_name=output_name,
            dynamic_reshape_suffix=[output_dim] if symbolic else None,
        )
    if task_type == "detection":
        raw_one = _detection_raw(1, empty=detection_empty)
    elif task_type == "segmentation":
        raw_one = _segmentation_raw(1)
        raw_one = {"output": raw_one}
    else:
        raw_one = _multi_task_raw(1)
    specs = []
    for tensor in output_tensors:
        array = raw_one[tensor["name"]]
        suffix = [int(value) for value in tensor["shape"][1:]]
        dims = ["batch_size"] + [
            f"symbolic_{position}" if position in symbolic_output_positions else value
            for position, value in enumerate(suffix, start=1)
        ]
        symbolic = bool(symbolic_output_positions)
        spec = {
            "name": tensor["name"],
            "dims": dims,
            "kind": "dynamic" if symbolic else "bias",
            "bias": [float(value) for value in np.asarray(array).reshape(-1)],
        }
        if symbolic:
            spec["concrete"] = ["batch_size"] + suffix
        elif len(dims) == 4:
            spec["reshape"] = [0] + dims[1:]
        specs.append(spec)
    return _onnx_fixture.model_bytes(
        task_type=task_type,
        input_dims=["batch_size", 3, size, size],
        output_dims=["batch_size", 1],
        metadata_props=graph_metadata(manifest, record),
        outputs_spec=specs,
    )


def make_package(
    root,
    task_type: str = "classification",
    *,
    detection_empty: bool = False,
    symbolic_output_positions: tuple[int, ...] = (),
) -> dict:
    """生成一个小型合法模型包；返回含路径/清单/用例/图像记录的字典。"""
    if task_type not in TASK_SIZES:
        raise ValueError(task_type)
    root = str(root)
    os.makedirs(root, exist_ok=True)
    manifest = manifest_for(task_type)
    entry_name = next(iter(manifest["entries"]))
    entry = manifest["entries"][entry_name]
    output_tensors = entry["outputs"]
    output_names = [tensor["name"] for tensor in output_tensors]
    size = TASK_SIZES[task_type]
    images = _write_synthetic_images(root)
    by_id = {item["id"]: item for item in images}

    if task_type == "multi_task_classification":
        _write_json(
            os.path.join(root, "resources/classes.json"),
            {"heads": [{"name": name, "classes": list(classes)} for name, classes in MULTI_HEADS]},
        )
    elif task_type != "retrieval":
        _write_json(os.path.join(root, "resources/classes.json"), {"classes": list(CLASSES)})

    case_definitions = (
        list(MULTI_TASK_CASES)
        if task_type == "multi_task_classification"
        else [(case_id, image_ids, None) for case_id, image_ids in REFERENCE_CASES]
    )
    cases = []
    for case_id, image_ids, case_tasks in case_definitions:
        ordered = [by_id[image_id] for image_id in image_ids]
        tensors = [preprocess_rgb(item["rgb"], task_type) for item in ordered]
        input_batch = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
        raw = reference_raw(input_batch, task_type, detection_empty=detection_empty)
        raw_by_name = (
            {name: np.ascontiguousarray(raw[name], dtype=np.float32) for name in output_names}
            if isinstance(raw, dict)
            else {output_names[0]: np.ascontiguousarray(raw, dtype=np.float32)}
        )
        original_hws = [[item["height"], item["width"]] for item in ordered]
        expected = expected_results(raw, task_type, original_hws, entry_name, tasks=case_tasks)
        batch = len(ordered)
        case_root = f"verification/{case_id}"
        input_rel = f"{case_root}/input.f32le"
        input_bytes = _float32_le_bytes(input_batch)
        _write_bytes(os.path.join(root, input_rel), input_bytes)
        output_records = {}
        for tensor in output_tensors:
            name = tensor["name"]
            array = raw_by_name[name]
            raw_rel = f"{case_root}/raw/{name}.f32le"
            raw_bytes = _float32_le_bytes(array)
            _write_bytes(os.path.join(root, raw_rel), raw_bytes)
            output_records[name] = {
                "path": raw_rel,
                "dtype": "float32",
                "axes": tensor["axes"],
                "shape": list(array.shape),
                "byte_order": "little",
                "size": len(raw_bytes),
            }
        expected_rel = f"{case_root}/expected.json"
        expected_bytes = (
            json.dumps(expected, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        _write_bytes(os.path.join(root, expected_rel), expected_bytes)
        case_record = {
            "id": case_id,
            "images": [item["path"] for item in ordered],
            "batch_size": batch,
            "inputs": {
                "image": {
                    "path": input_rel,
                    "dtype": "float32",
                    "axes": "NCHW",
                    "shape": [batch, 3, size, size],
                    "byte_order": "little",
                    "size": len(input_bytes),
                }
            },
            "outputs": output_records,
            "expected": expected_rel,
            "tolerance": dict(TOLERANCE),
        }
        if case_tasks is not None:
            case_record["tasks"] = list(case_tasks)
        cases.append(case_record)
    cases_payload = {"schema_version": 1, "cases": cases}
    _write_json(os.path.join(root, "verification/cases.json"), cases_payload)

    graph = _graph_for(manifest, task_type, detection_empty, tuple(symbolic_output_positions))
    _write_bytes(os.path.join(root, "graphs/model.onnx"), graph)
    _write_json(os.path.join(root, "manifest.json"), manifest)
    rewrite_checksums(root)
    return {
        "root": root,
        "task_type": task_type,
        "entry": entry_name,
        "output_name": output_names[0],
        "output_names": output_names,
        "classes": (
            list(CLASSES) if task_type in ("classification", "detection", "segmentation") else None
        ),
        "heads": (
            [(name, list(classes)) for name, classes in MULTI_HEADS]
            if task_type == "multi_task_classification"
            else None
        ),
        "detection_empty": bool(detection_empty),
        "images": images,
        "cases": cases,
        "case_ids": [case["id"] for case in cases],
        "manifest": manifest,
    }
