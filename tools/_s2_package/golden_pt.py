# -*- coding: utf-8 -*-
"""PT 侧独立黄金参考：合成非方图样例、预处理张量、raw 与期望结果（五类）。

期望值只来自这里的 PT 参考链（现成 ``PreprocessPipeline`` + 模型 eval 前向 +
本文件独立实现的图外解码），绝不由被测 runtime 或未来包期望反生成，也不 import
``dvx_runtime``。运行端只用包内 PNG、input/raw 张量与 expected.json 做比对。
样例全部为新生成合成图（无第三方图片/数据）。五类解码各自按已批准契约实现：
``softmax_topk``、``embedding_identity``、``yolo_ltrb_nms``、
``semantic_argmax_nearest``、``routed_softmax_topk``（含多任务逐图路由 case 与
同权重显式高阈值空检测辅助配置）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from . import BuildError

#: 合成非方图样例：横/竖奇数尺寸，通道与缩放可辨（仅新生成，无第三方图片）
SYNTHETIC_IMAGES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("img_00", (23, 37)),
    ("img_01", (31, 19)),
    ("img_02", (17, 29)),
    ("img_03", (41, 27)),
    ("img_04", (13, 53)),
)

#: 4 个用例：B=1、B=2、B=3、B=4（至少 B=1 与一个异形 B>1；覆盖全部 5 张图）
REFERENCE_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("b1_00", ("img_00",)),
    ("b2_00", ("img_01", "img_02")),
    ("b3_00", ("img_03", "img_04", "img_00")),
    ("b4_00", ("img_01", "img_02", "img_03", "img_04")),
)

#: 多任务用例：全头（tasks 缺省）、混合路由、部分头与某头无请求（tasks 逐样本）
REFERENCE_CASES_MULTI_TASK: tuple[tuple[str, tuple[str, ...], tuple[str, ...] | None], ...] = (
    ("b1_00", ("img_00",), None),
    ("b2_00", ("img_01", "img_02"), None),
    ("b3_routed", ("img_03", "img_04", "img_00"), ("logo", "licence", "logo")),
    (
        "b4_routed",
        ("img_01", "img_02", "img_03", "img_04"),
        ("licence", "licence", "logo", "logo"),
    ),
    ("b1_logo_only", ("img_02",), ("logo",)),
)

TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}

_ALLOWED_TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
    "multi_task_classification",
    "retrieval",
)


def _synthetic_rgb(height: int, width: int, index: int) -> np.ndarray:
    """确定性 RGB 合成图：彩条/棋盘/渐变组合，横竖奇偶与通道均可辨。"""
    ys = np.arange(height, dtype=np.int64)[:, None]
    xs = np.arange(width, dtype=np.int64)[None, :]
    red = (xs * (7 + 2 * index) + ys * 13 + 11 + 40 * index) % 256
    green = (ys * (5 + index) + xs * 3 + 29 + 17 * index) % 256
    blue = (((xs // 3 + ys // 2 + 5 * index) % 2) * 190 + ((xs * 11 + ys * 7 + index) % 61)) % 256
    # 顶部一条亮色色带 + 左下角棋盘，确保 resize/归一化后仍可辨
    red[:2, :] = 250 - 30 * index
    green[:2, :] = 20 + 40 * index
    blue[:2, :] = 120
    red[height // 2 :, : width // 3] = 15
    green[height // 2 :, : width // 3] = 235
    blue[height // 2 :, : width // 3] = 90 + 20 * index
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


def write_synthetic_images(staging_root: str) -> list[dict]:
    """在 staging 内写 5 张合成 PNG（RGB 语义），返回文件记录。"""
    images_dir = os.path.join(staging_root, "verification", "images")
    os.makedirs(images_dir, exist_ok=True)
    records: list[dict] = []
    for index, (image_id, (height, width)) in enumerate(SYNTHETIC_IMAGES):
        rgb = _synthetic_rgb(height, width, index)
        relative = f"verification/images/{image_id}.png"
        absolute = os.path.join(staging_root, relative)
        # cv2.imwrite 以 BGR 写出；写入前翻转使 PNG 内 RGB 语义为 rgb
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(absolute, bgr):
            raise BuildError(
                "failed to write a synthetic verification PNG",
                stage="reference",
                field=relative,
                expected="writable staging directory",
                actual="cv2.imwrite returned False",
            )
        readback = cv2.imread(absolute, cv2.IMREAD_COLOR)
        if readback is None or readback.shape[:2] != (height, width):
            raise BuildError(
                "synthetic PNG readback does not match the generated sample",
                stage="reference",
                field=relative,
                expected=[height, width],
                actual=(readback.shape[:2] if readback is not None else None),
            )
        with open(absolute, "rb") as handle:
            data = handle.read()
        records.append(
            {
                "id": image_id,
                "path": relative,
                "abs_path": absolute,
                "height": height,
                "width": width,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    return records


def _float32_le_bytes(array: np.ndarray) -> bytes:
    array = np.ascontiguousarray(array, dtype=np.float32)
    return array.astype("<f4", copy=False).tobytes(order="C")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite_array(value: np.ndarray, *, field: str, label: str) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=np.float32)
    if not bool(np.isfinite(array).all()):
        raise BuildError(
            f"PT {label} contains non-finite values",
            stage="reference",
            field=field,
            expected="all finite float32 values",
            actual="non-finite values present",
        )
    return array


# ---------------------------------------------------------------------------
# PT 独立解码：分类 / 检索（切片 1 行为保持不变）
# ---------------------------------------------------------------------------
def _reference_classification(raw: np.ndarray, classes: Sequence[str]) -> list[dict]:
    """PT 独立 softmax_topk 参考（torch softmax + 稳定次键排序）。"""
    batch, class_count = int(raw.shape[0]), int(raw.shape[1])
    if class_count != len(classes):
        raise BuildError(
            "PT logits width does not match the class table",
            stage="reference",
            field="classes",
            expected=len(classes),
            actual=class_count,
        )
    if not bool(np.isfinite(raw).all()):
        raise BuildError(
            "PT logits contain non-finite values", stage="reference", field="raw.output"
        )
    probs_tensor = torch.softmax(
        torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)), dim=-1
    )
    probs = probs_tensor.detach().to("cpu").numpy().astype(np.float32)
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    results: list[dict] = []
    for sample in range(batch):
        row = probs[sample]
        probs_list = [float(value) for value in row]
        if any(not (0.0 <= p <= 1.0) for p in probs_list):
            raise BuildError(
                "PT softmax produced a probability outside [0, 1]",
                stage="reference",
                field="raw.output",
            )
        total = math.fsum(probs_list)
        if abs(total - 1.0) > allowed:
            raise BuildError(
                "PT softmax probabilities do not sum to 1 within tolerance",
                stage="reference",
                field="expected.result.probs",
                expected=f"|sum - 1| <= {allowed}",
                actual=total,
            )
        order = sorted(range(class_count), key=lambda i: (-probs_list[i], i))[: min(5, class_count)]
        topk = [
            {"id": int(class_id), "name": classes[class_id], "score": probs_list[class_id]}
            for class_id in order
        ]
        results.append({"probs": probs_list, "topk": topk})
    return results


def _reference_retrieval(raw: np.ndarray, *, feature_space: str, embedding_dim: int) -> list[dict]:
    """PT 独立 embedding_identity 参考（只校验有限/维度/单位范数，不二次归一化）。"""
    batch, width = int(raw.shape[0]), int(raw.shape[1])
    if width != embedding_dim:
        raise BuildError(
            "PT embedding width does not match the declared embedding_dim",
            stage="reference",
            field="raw.embedding",
            expected=embedding_dim,
            actual=width,
        )
    if not bool(np.isfinite(raw).all()):
        raise BuildError(
            "PT embedding contains non-finite values", stage="reference", field="raw.embedding"
        )
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    results: list[dict] = []
    for sample in range(batch):
        vector = [float(value) for value in raw[sample]]
        norm = math.sqrt(math.fsum(value * value for value in vector))
        if abs(norm - 1.0) > allowed:
            raise BuildError(
                "PT embedding is not unit L2 norm within tolerance",
                stage="reference",
                field="expected.result.embedding",
                expected=f"|norm - 1| <= {allowed}",
                actual=norm,
                hint="fixed-seed initialization with the approved embedding_model must output normalized vectors",
            )
        results.append({"embedding": vector, "feature_space": feature_space})
    return results


# ---------------------------------------------------------------------------
# PT 独立解码：检测 yolo_ltrb_nms（契约 §3 检测规则）
# ---------------------------------------------------------------------------
def _iota_box_nms_filter(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    levels: np.ndarray,
    flats: np.ndarray,
    *,
    iou_threshold: float,
    max_detections: int,
) -> list[int]:
    """降分贪心 NMS（同分按层号再展平下标升序；连续面积不加 1；分母 +1e-8）。"""
    zero = np.float32(0.0)
    eps = np.float32(1e-8)
    threshold = np.float32(iou_threshold)
    # 类别偏移：FP32 label*(max_coord+1)，max_coord 取当前单图全部保留候选四坐标最大值
    max_coord = np.float32(np.max(boxes))
    offsets = (labels.astype(np.float32) * (max_coord + np.float32(1.0))).astype(np.float32)
    shifted = (boxes + offsets[:, None]).astype(np.float32, copy=False)
    # lexsort 以最后一个键为主键：(-score, level, flat)
    order = np.lexsort((flats, levels, -scores))
    suppressed = np.zeros(scores.size, dtype=bool)
    selected: list[int] = []
    for position in order:
        index = int(position)
        if suppressed[index]:
            continue
        selected.append(index)
        if len(selected) >= max_detections:
            break
        box = shifted[index]
        area1 = np.maximum(zero, box[2] - box[0]) * np.maximum(zero, box[3] - box[1])
        area2 = np.maximum(zero, shifted[:, 2] - shifted[:, 0]) * np.maximum(
            zero, shifted[:, 3] - shifted[:, 1]
        )
        left_top = np.maximum(box[:2][None, :], shifted[:, :2])
        right_bottom = np.minimum(box[2:][None, :], shifted[:, 2:])
        width_height = np.maximum(zero, right_bottom - left_top)
        intersection = width_height[:, 0] * width_height[:, 1]
        union = area1 + area2 - intersection + eps
        ious = (intersection / union).astype(np.float32, copy=False)
        suppressed |= (ious > threshold).astype(bool)
    return selected


def _reference_detection(
    raws: Mapping[str, np.ndarray],
    *,
    params: Mapping[str, Any],
    classes: Sequence[str],
    original_hws: Sequence[Sequence[int]],
    size: int,
) -> list[dict]:
    """PT 独立 yolo_ltrb_nms 参考（sigmoid、每层 topk、裁剪、max_coord 类偏移、NMS、还原）。"""
    strides = list(params["strides"])
    cls_names = list(params["cls_outputs"])
    reg_names = list(params["reg_outputs"])
    if len(strides) != len(cls_names) or len(strides) != len(reg_names) or not strides:
        raise BuildError(
            "ability to decode detection requires one cls/reg output per stride",
            stage="reference",
            field="postprocess.params",
            expected="matching strides/cls_outputs/reg_outputs",
            actual={"strides": strides, "cls": cls_names, "reg": reg_names},
        )
    class_count = len(classes)
    if class_count < 1:
        raise BuildError(
            "detection decoding requires a non-empty class table",
            stage="reference",
            field="classes",
            expected="non-empty class list",
            actual=classes,
        )
    score_threshold = np.float32(params["score_threshold"])
    iou_threshold = float(params["iou_threshold"])
    max_detections = int(params["max_detections"])
    topk_per_level = int(params["topk_per_level"])
    grid_offset = np.float32(params["grid_offset"])
    batch_size: int | None = None
    for level, stride in enumerate(strides):
        expected_grid = int(size) // int(stride)
        for branch, names, channels, label in (
            ("cls", cls_names, class_count, "cls"),
            ("reg", reg_names, 4, "reg"),
        ):
            name = names[level]
            if name not in raws:
                raise BuildError(
                    f"PT detection raw output {label} is missing",
                    stage="reference",
                    field=f"raw.{name}",
                    expected=sorted(raws),
                    actual=name,
                )
            array = raws[name]
            if (
                not isinstance(array, np.ndarray)
                or array.ndim != 4
                or array.dtype != np.float32
                or int(array.shape[1]) != channels
                or int(array.shape[2]) != expected_grid
                or int(array.shape[3]) != expected_grid
            ):
                raise BuildError(
                    "PT detection raw output shape does not match the route layout",
                    stage="reference",
                    field=f"raw.{name}",
                    expected=[batch_size or "B", channels, expected_grid, expected_grid],
                    actual=(
                        list(array.shape) if isinstance(array, np.ndarray) else type(array).__name__
                    ),
                )
            _finite_array(array, field=f"raw.{name}", label=f"detection raw {name}")
            if batch_size is None:
                batch_size = int(array.shape[0])
            elif int(array.shape[0]) != batch_size:
                raise BuildError(
                    "PT detection raw outputs disagree on batch size",
                    stage="reference",
                    field=f"raw.{name}",
                    expected=batch_size,
                    actual=int(array.shape[0]),
                )
    if batch_size is None or len(original_hws) != batch_size:
        raise BuildError(
            "PT detection requires exactly one original (H, W) per sample",
            stage="reference",
            field="original_hw",
            expected=batch_size or "batch size",
            actual=len(original_hws),
        )
    results: list[dict] = []
    for sample in range(batch_size):
        height, width = int(original_hws[sample][0]), int(original_hws[sample][1])
        boxes_parts: list[np.ndarray] = []
        scores_parts: list[np.ndarray] = []
        labels_parts: list[np.ndarray] = []
        levels_parts: list[np.ndarray] = []
        flats_parts: list[np.ndarray] = []
        for level, stride in enumerate(strides):
            cls = np.ascontiguousarray(raws[cls_names[level]][sample], dtype=np.float32)
            reg = np.ascontiguousarray(raws[reg_names[level]][sample], dtype=np.float32)
            grid_h, grid_w = int(cls.shape[1]), int(cls.shape[2])
            # sigmoid（torch float32，与训练/PT 前向一致），再按 (y*w+x)*C+c 展平
            probabilities = (
                torch.sigmoid(torch.from_numpy(cls)).detach().to("cpu").numpy().astype(np.float32)
            )
            scores = probabilities.reshape(class_count, grid_h * grid_w).T.reshape(-1)
            flat_scores = torch.from_numpy(scores)
            topk = min(topk_per_level, int(scores.size))
            if topk <= 0:
                continue
            selected = torch.argsort(-flat_scores, stable=True)[:topk]
            selected = selected[flat_scores[selected] >= torch.as_tensor(score_threshold)]
            if selected.numel() == 0:
                continue
            flat = selected.to(torch.int64)
            labels = flat % class_count
            locations = flat // class_count
            y = locations // grid_w
            x = locations % grid_w
            stride_f = np.float32(stride)
            reg_flat = reg.reshape(4, grid_h * grid_w)
            loc_np = locations.numpy()
            x_np = x.numpy()
            y_np = y.numpy()
            cx = (x_np.astype(np.float32) + grid_offset) * stride_f
            cy = (y_np.astype(np.float32) + grid_offset) * stride_f
            left = reg_flat[0][loc_np] * stride_f
            top = reg_flat[1][loc_np] * stride_f
            right = reg_flat[2][loc_np] * stride_f
            bottom = reg_flat[3][loc_np] * stride_f
            boxes = np.stack([cx - left, cy - top, cx + right, cy + bottom], axis=1).astype(
                np.float32, copy=False
            )
            boxes = np.clip(boxes, np.float32(0.0), np.float32(size)).astype(np.float32, copy=False)
            boxes_parts.append(boxes)
            scores_parts.append(scores[selected.numpy()].astype(np.float32, copy=False))
            labels_parts.append(labels.numpy().astype(np.int64, copy=False))
            levels_parts.append(np.full(int(selected.numel()), level, dtype=np.int64))
            flats_parts.append(flat.numpy().astype(np.int64, copy=False))
        if not boxes_parts:
            results.append({"boxes": [], "scores": [], "labels": []})
            continue
        boxes_all = np.concatenate(boxes_parts, axis=0).astype(np.float32, copy=False)
        scores_all = np.concatenate(scores_parts, axis=0).astype(np.float32, copy=False)
        labels_all = np.concatenate(labels_parts, axis=0).astype(np.int64, copy=False)
        levels_all = np.concatenate(levels_parts, axis=0)
        flats_all = np.concatenate(flats_parts, axis=0)
        chosen = _iota_box_nms_filter(
            boxes_all,
            scores_all,
            labels_all,
            levels_all,
            flats_all,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        if not chosen:
            results.append({"boxes": [], "scores": [], "labels": []})
            continue
        chosen_arr = np.asarray(chosen, dtype=np.int64)
        chosen_boxes = boxes_all[chosen_arr].astype(np.float32, copy=False).copy()
        # 未偏移框减零偏移、除 scale_hw=(S/H, S/W)，再裁到 [0, W-1] / [0, H-1]
        scale_h = np.float32(size / height)
        scale_w = np.float32(size / width)
        chosen_boxes[:, 0] = chosen_boxes[:, 0] / scale_w
        chosen_boxes[:, 2] = chosen_boxes[:, 2] / scale_w
        chosen_boxes[:, 1] = chosen_boxes[:, 1] / scale_h
        chosen_boxes[:, 3] = chosen_boxes[:, 3] / scale_h
        max_x = np.float32(max(width - 1, 0))
        max_y = np.float32(max(height - 1, 0))
        chosen_boxes[:, 0] = np.clip(chosen_boxes[:, 0], np.float32(0.0), max_x)
        chosen_boxes[:, 2] = np.clip(chosen_boxes[:, 2], np.float32(0.0), max_x)
        chosen_boxes[:, 1] = np.clip(chosen_boxes[:, 1], np.float32(0.0), max_y)
        chosen_boxes[:, 3] = np.clip(chosen_boxes[:, 3], np.float32(0.0), max_y)
        if not bool(np.isfinite(chosen_boxes).all()):
            raise BuildError(
                "PT decoded detection boxes contain non-finite values",
                stage="reference",
                field="expected.result.boxes",
            )
        results.append(
            {
                "boxes": [[float(value) for value in row] for row in chosen_boxes],
                "scores": [float(value) for value in scores_all[chosen_arr]],
                "labels": [int(value) for value in labels_all[chosen_arr]],
            }
        )
    return results


# ---------------------------------------------------------------------------
# PT 独立解码：分割 semantic_argmax_nearest
# ---------------------------------------------------------------------------
def _reference_segmentation(
    raw: np.ndarray,
    *,
    classes: Sequence[str],
    original_hws: Sequence[Sequence[int]],
    size: int,
) -> list[dict]:
    """PT 独立 semantic_argmax_nearest 参考（argmax 最小 ID，再 nearest 回原图）。"""
    if not isinstance(raw, np.ndarray) or raw.ndim != 4 or raw.dtype != np.float32:
        raise BuildError(
            "PT segmentation raw logits must be float32 [B, C, S, S]",
            stage="reference",
            field="raw.output",
            expected="float32 ndarray [B, C, S, S]",
            actual=f"dtype={getattr(raw, 'dtype', None)}, shape={getattr(raw, 'shape', None)}",
        )
    batch, class_count, height, width = (int(value) for value in raw.shape)
    if class_count != len(classes):
        raise BuildError(
            "PT segmentation logits channels do not match the class table",
            stage="reference",
            field="raw.output",
            expected=len(classes),
            actual=class_count,
        )
    if height != int(size) or width != int(size):
        raise BuildError(
            "PT segmentation logits spatial shape must equal the declared S x S",
            stage="reference",
            field="raw.output",
            expected=[batch, class_count, int(size), int(size)],
            actual=list(raw.shape),
        )
    if len(original_hws) != batch:
        raise BuildError(
            "PT segmentation requires exactly one original (H, W) per sample",
            stage="reference",
            field="original_hw",
            expected=batch,
            actual=len(original_hws),
        )
    _finite_array(raw, field="raw.output", label="segmentation logits")
    # torch.argmax 对并列返回最小下标（最小类别 ID）；不先缩放 logits
    class_map = torch.argmax(
        torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)), dim=1
    ).numpy()
    results: list[dict] = []
    for sample in range(batch):
        original_h, original_w = int(original_hws[sample][0]), int(original_hws[sample][1])
        rows = (np.arange(original_h, dtype=np.int64) * int(size)) // original_h
        cols = (np.arange(original_w, dtype=np.int64) * int(size)) // original_w
        mask = class_map[sample][rows][:, cols]
        results.append({"mask": [[int(value) for value in row] for row in mask]})
    return results


# ---------------------------------------------------------------------------
# PT 独立解码：多任务 routed_softmax_topk
# ---------------------------------------------------------------------------
def _softmax_topk_row(
    logits: np.ndarray,
    classes: Sequence[str],
    *,
    field: str,
) -> dict:
    """单个头的稳定 softmax/K（降分再升 ID），与分类同一规则但独立实现。"""
    if not bool(np.isfinite(logits).all()):
        raise BuildError(
            "PT multi-task logits contain non-finite values",
            stage="reference",
            field=field,
        )
    class_count = len(classes)
    if int(logits.shape[0]) != class_count:
        raise BuildError(
            "PT multi-task head logits width does not match its class table",
            stage="reference",
            field=field,
            expected=class_count,
            actual=int(logits.shape[0]),
        )
    probs_tensor = torch.softmax(
        torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32)), dim=-1
    )
    probs = probs_tensor.detach().to("cpu").numpy().astype(np.float32)
    probs_list = [float(value) for value in probs]
    if any(not (0.0 <= p <= 1.0) for p in probs_list):
        raise BuildError(
            "PT softmax produced a probability outside [0, 1]",
            stage="reference",
            field=field,
        )
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    total = math.fsum(probs_list)
    if abs(total - 1.0) > allowed:
        raise BuildError(
            "PT softmax probabilities do not sum to 1 within tolerance",
            stage="reference",
            field=field,
            expected=f"|sum - 1| <= {allowed}",
            actual=total,
        )
    order = sorted(range(class_count), key=lambda i: (-probs_list[i], i))[: min(5, class_count)]
    topk = [
        {"id": int(class_id), "name": classes[class_id], "score": probs_list[class_id]}
        for class_id in order
    ]
    return {"probs": probs_list, "topk": topk}


def _reference_multi_task(
    raws: Mapping[str, np.ndarray],
    *,
    heads: Sequence[tuple[str, Sequence[str]]],
    tasks: Sequence[str] | None,
) -> list[dict]:
    """PT 独立 routed_softmax_topk 参考（全头/逐图选头，不补空虚拟头）。"""
    if not heads:
        raise BuildError(
            "PT multi-task decoding requires ordered head class tables",
            stage="reference",
            field="heads",
            expected="non-empty [(name, classes)]",
            actual=heads,
        )
    head_order = [name for name, _ in heads]
    class_by_head = {name: list(classes) for name, classes in heads}
    batch_size: int | None = None
    for name in head_order:
        if name not in raws:
            raise BuildError(
                "PT multi-task raw head output is missing",
                stage="reference",
                field=f"raw.{name}",
                expected=sorted(raws),
                actual=name,
            )
        array = raws[name]
        if not isinstance(array, np.ndarray) or array.ndim != 2 or array.dtype != np.float32:
            raise BuildError(
                "PT multi-task raw logits must be float32 [B, C]",
                stage="reference",
                field=f"raw.{name}",
                expected="float32 ndarray [B, C]",
                actual=f"dtype={getattr(array, 'dtype', None)}, shape={getattr(array, 'shape', None)}",
            )
        if int(array.shape[1]) != len(class_by_head[name]):
            raise BuildError(
                "PT multi-task head logits width does not match its class table",
                stage="reference",
                field=f"raw.{name}",
                expected=len(class_by_head[name]),
                actual=int(array.shape[1]),
            )
        _finite_array(array, field=f"raw.{name}", label=f"multi-task raw {name}")
        if batch_size is None:
            batch_size = int(array.shape[0])
        elif int(array.shape[0]) != batch_size:
            raise BuildError(
                "PT multi-task head outputs disagree on batch size",
                stage="reference",
                field=f"raw.{name}",
                expected=batch_size,
                actual=int(array.shape[0]),
            )
    if batch_size is None:  # pragma: no cover - heads 非空已保证
        batch_size = 0
    if tasks is not None:
        if len(tasks) != batch_size:
            raise BuildError(
                "PT multi-task tasks length must equal the batch size",
                stage="reference",
                field="tasks",
                expected=batch_size,
                actual=len(tasks),
            )
        unknown = fixed_unknown = [name for name in tasks if name not in class_by_head]
        del fixed_unknown
        if unknown:
            raise BuildError(
                "PT multi-task tasks contains unknown head names",
                stage="reference",
                field="tasks",
                expected=head_order,
                actual=unknown[:8],
            )
    results: list[dict] = []
    for sample in range(batch_size):
        selected = head_order if tasks is None else [tasks[sample]]
        items: list[dict] = []
        for name in selected:
            decoded = _softmax_topk_row(
                raws[name][sample],
                class_by_head[name],
                field=f"raw.{name}[{sample}]",
            )
            items.append({"name": name, **decoded})
        results.append({"heads": items})
    return results


# ---------------------------------------------------------------------------
# PT 前向：按任务取得 raw（与 ONNX 输出同名），并验证 PT 逐样本路由子集
# ---------------------------------------------------------------------------
def _close_arrays(actual: np.ndarray, reference: np.ndarray) -> bool:
    if actual.shape != reference.shape:
        return False
    if not bool(np.isfinite(actual).all()) or not bool(np.isfinite(reference).all()):
        return False
    delta = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    limit = TOLERANCE["atol"] + TOLERANCE["rtol"] * np.abs(reference.astype(np.float64))
    return bool(np.all(delta <= limit))


def _pt_raw(
    model: Any,
    batch: torch.Tensor,
    *,
    task_type: str,
    classes: Sequence[str] | None,
    heads: Sequence[tuple[str, Sequence[str]]] | None,
    layout: Sequence[Mapping[str, Any]],
    image_size: int,
    tasks: Sequence[str] | None,
) -> dict[str, np.ndarray]:
    """跑 PT eval 前向并按输出布局校验 raw 形状，返回 ``{output_name: f32 ndarray}``。"""
    with torch.no_grad():
        outputs = model(batch)
    layout_names = [str(spec["name"]) for spec in layout]
    if task_type in ("classification", "retrieval"):
        if not isinstance(outputs, torch.Tensor):
            raise BuildError(
                "approved route must return a single Tensor raw output",
                stage="reference",
                field="raw",
                expected="torch.Tensor",
                actual=type(outputs).__name__,
            )
        if outputs.dtype != torch.float32:
            raise BuildError(
                "PT raw output must be float32",
                stage="reference",
                field="raw",
                expected="torch.float32",
                actual=str(outputs.dtype),
            )
        raw = outputs.detach().to("cpu").contiguous().numpy().astype(np.float32, copy=False)
        return {layout_names[0]: raw}
    if task_type == "segmentation":
        if not isinstance(outputs, torch.Tensor) or outputs.dtype != torch.float32:
            raise BuildError(
                "segmentation PT output must be a float32 Tensor",
                stage="reference",
                field="raw",
                expected="torch.Tensor float32 [B, C, S, S]",
                actual=(
                    f"{type(outputs).__name__} {getattr(outputs, 'dtype', None)}"
                    if not isinstance(outputs, torch.Tensor)
                    else str(outputs.dtype)
                ),
            )
        raw = outputs.detach().to("cpu").contiguous().numpy().astype(np.float32, copy=False)
        return {layout_names[0]: raw}
    if task_type == "detection":
        if not isinstance(outputs, Mapping) or set(outputs) != {"cls", "reg"}:
            raise BuildError(
                "detection PT output must be a {'cls': [...], 'reg': [...]} mapping",
                stage="reference",
                field="raw",
                expected={"cls": "list of level tensors", "reg": "list of level tensors"},
                actual=(
                    sorted(outputs) if isinstance(outputs, Mapping) else type(outputs).__name__
                ),
            )
        raws: dict[str, np.ndarray] = {}
        cls_levels = list(outputs["cls"])
        reg_levels = list(outputs["reg"])
        if len(cls_levels) != len(reg_levels) or not cls_levels:
            raise BuildError(
                "detection PT output must carry one cls/reg tensor per feature level",
                stage="reference",
                field="raw",
                expected="same non-empty level count for cls/reg",
                actual={"cls": len(cls_levels), "reg": len(reg_levels)},
            )
        for name, levels in (("cls", cls_levels), ("reg", reg_levels)):
            for level, tensor in enumerate(levels):
                output_name = layout[level if name == "cls" else len(cls_levels) + level]["name"]
                if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
                    raise BuildError(
                        "detection PT raw output must be a float32 Tensor",
                        stage="reference",
                        field=f"raw.{output_name}",
                        expected="torch.Tensor float32",
                        actual=(
                            f"{type(tensor).__name__} {getattr(tensor, 'dtype', None)}"
                            if not isinstance(tensor, torch.Tensor)
                            else str(tensor.dtype)
                        ),
                    )
                array = (
                    tensor.detach().to("cpu").contiguous().numpy().astype(np.float32, copy=False)
                )
                raws[output_name] = array
        # 布局顺序核对：cls_0..3 然后 reg_0..3
        expected_names = layout_names
        if expected_names[: len(cls_levels)] != [
            spec["name"] for spec in layout[: len(cls_levels)]
        ]:  # pragma: no cover - 布局由 writer 构造
            raise BuildError(
                "detection output layout does not match cls/reg level naming",
                stage="reference",
                field="layout",
                expected=expected_names,
                actual=layout_names,
            )
        return raws
    if task_type == "multi_task_classification":
        if not isinstance(outputs, Mapping) or list(outputs) != layout_names:
            raise BuildError(
                "multi-task PT output must be an ordered mapping of the declared heads",
                stage="reference",
                field="raw",
                expected=layout_names,
                actual=(list(outputs) if isinstance(outputs, Mapping) else type(outputs).__name__),
            )
        raws_mt: dict[str, np.ndarray] = {}
        for name, tensor in outputs.items():
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
                raise BuildError(
                    "multi-task PT raw head output must be a float32 Tensor",
                    stage="reference",
                    field=f"raw.{name}",
                    expected="torch.Tensor float32 [B, C_head]",
                    actual=(
                        f"{type(tensor).__name__} {getattr(tensor, 'dtype', None)}"
                        if not isinstance(tensor, torch.Tensor)
                        else str(tensor.dtype)
                    ),
                )
            raws_mt[name] = (
                tensor.detach().to("cpu").contiguous().numpy().astype(np.float32, copy=False)
            )
        if tasks is not None:
            # 另跑逐样本 task 序列验证子集：返回仅被请求头，且行取自全头 raw 的对应样本。
            with torch.no_grad():
                subset = model(batch, task=list(tasks))
            requested = sorted(set(tasks))
            if not isinstance(subset, Mapping) or sorted(subset) != requested:
                raise BuildError(
                    "PT routed forward returned heads that differ from the requested subset",
                    stage="reference",
                    field="raw",
                    expected=requested,
                    actual=(
                        sorted(subset) if isinstance(subset, Mapping) else type(subset).__name__
                    ),
                )
            for name in requested:
                indices = [index for index, item in enumerate(tasks) if item == name]
                subset_array = (
                    subset[name]
                    .detach()
                    .to("cpu")
                    .contiguous()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                reference = raws_mt[name][indices]
                if not _close_arrays(subset_array, reference):
                    raise BuildError(
                        "PT routed forward does not match the full-head raw rows for the selection",
                        stage="reference",
                        field=f"raw.{name}",
                        expected="full-head rows for the selected samples",
                        actual="mismatch beyond tolerance",
                    )
        return raws_mt
    raise BuildError(
        "PT reference is not defined for this task_type",
        stage="reference",
        field="task_type",
        expected=list(_ALLOWED_TASK_TYPES),
        actual=task_type,
    )


def _decode_task(
    task_type: str,
    raws: Mapping[str, np.ndarray],
    *,
    classes: Sequence[str] | None,
    heads: Sequence[tuple[str, Sequence[str]]] | None,
    postprocess_params: Mapping[str, Any],
    original_hws: Sequence[Sequence[int]],
    image_size: int,
    tasks: Sequence[str] | None,
) -> list[dict]:
    if task_type == "classification":
        if classes is None:
            raise BuildError("classification reference requires the class table", stage="reference")
        return _reference_classification(raws["output"], classes)
    if task_type == "retrieval":
        embedding_dim = int(postprocess_params["embedding_dim"])
        return _reference_retrieval(
            raws["embedding"],
            feature_space=str(postprocess_params["feature_space"]),
            embedding_dim=embedding_dim,
        )
    if task_type == "detection":
        if classes is None:
            raise BuildError("detection reference requires the class table", stage="reference")
        return _reference_detection(
            raws,
            params=postprocess_params,
            classes=classes,
            original_hws=original_hws,
            size=image_size,
        )
    if task_type == "segmentation":
        if classes is None:
            raise BuildError("segmentation reference requires the class table", stage="reference")
        return _reference_segmentation(
            raws["output"],
            classes=classes,
            original_hws=original_hws,
            size=image_size,
        )
    if task_type == "multi_task_classification":
        if not heads:
            raise BuildError(
                "multi-task reference requires ordered head class tables", stage="reference"
            )
        return _reference_multi_task(raws, heads=heads, tasks=tasks)
    raise BuildError(
        "PT reference decoding is not defined for this task_type",
        stage="reference",
        field="task_type",
        expected=list(_ALLOWED_TASK_TYPES),
        actual=task_type,
    )


def build_reference(
    staging_root: str,
    *,
    model: Any,
    preprocess: Any,
    task_type: str,
    classes: Sequence[str] | None,
    heads: Sequence[tuple[str, Sequence[str]]] | None,
    layout: Sequence[Mapping[str, Any]],
    postprocess_params: Mapping[str, Any],
    entry: str,
    image_size: int,
) -> dict:
    """生成合成图、PT 预处理/raw/期望结果与 cases 载荷（五类）。

    Returns:
        ``{"cases": payload, "case_count": int, "images": [...], "digests": {...}, "summary": [...]}``
    """
    from dvisionix.inference.preprocess import PreprocessPipeline

    if task_type not in _ALLOWED_TASK_TYPES:
        raise BuildError(
            "PT reference is not defined for this task_type",
            stage="reference",
            field="task_type",
            expected=list(_ALLOWED_TASK_TYPES),
            actual=task_type,
        )
    if not isinstance(layout, Sequence) or not layout:
        raise BuildError(
            "PT reference requires the declared output layout",
            stage="reference",
            field="layout",
            expected="non-empty output layout",
            actual=layout,
        )
    images = write_synthetic_images(staging_root)
    by_id = {item["id"]: item for item in images}
    try:
        pipeline = PreprocessPipeline(preprocess)
    except Exception as exc:
        raise BuildError(
            "failed to construct the PT preprocessing pipeline from the resolved spec",
            stage="reference",
            field="preprocess",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc
    resolved_size = int(getattr(preprocess, "image_size"))
    if resolved_size != int(image_size):
        raise BuildError(
            "PT preprocessing image_size differs from the declared fixed S",
            stage="reference",
            field="preprocess.image_size",
            expected=int(image_size),
            actual=resolved_size,
        )
    model.eval()
    cases: list[dict] = []
    summary: list[dict] = []
    digests: dict[str, str] = {}

    if task_type == "multi_task_classification":
        case_plan: list[tuple[str, tuple[str, ...], tuple[str, ...] | None]] = [
            (case_id, image_ids, list(tasks) if tasks is not None else None)
            for case_id, image_ids, tasks in REFERENCE_CASES_MULTI_TASK
        ]
    else:
        case_plan = [(case_id, image_ids, None) for case_id, image_ids in REFERENCE_CASES]

    for case_id, image_ids, tasks in case_plan:
        ordered = [by_id[image_id] for image_id in image_ids]
        tensors = []
        original_hws: list[list[int]] = []
        for image in ordered:
            try:
                tensor, meta = pipeline(image["abs_path"])
            except Exception as exc:
                raise BuildError(
                    "PT preprocessing pipeline failed on a synthetic sample",
                    stage="reference",
                    field=image["path"],
                    actual=f"{type(exc).__name__}: {exc}",
                ) from exc
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.float32
                or tuple(tensor.shape) != (1, 3, resolved_size, resolved_size)
            ):
                raise BuildError(
                    "PT preprocessing tensor shape/dtype does not match the approved route",
                    stage="reference",
                    field=image["path"],
                    expected=f"float32 (1, 3, {resolved_size}, {resolved_size})",
                    actual=(
                        tuple(tensor.shape)
                        if isinstance(tensor, torch.Tensor)
                        else type(tensor).__name__
                    ),
                )
            meta_hw = [int(meta.original_size[0]), int(meta.original_size[1])]
            if meta_hw != [image["height"], image["width"]]:
                raise BuildError(
                    "PT preprocessing metadata original_size differs from the decoded PNG",
                    stage="reference",
                    field=image["path"],
                    expected=[image["height"], image["width"]],
                    actual=meta_hw,
                )
            tensors.append(tensor[0].detach().to("cpu", dtype=torch.float32))
            original_hws.append(meta_hw)
        batch = torch.stack(tensors, dim=0).contiguous()
        input_np = batch.numpy().astype(np.float32, copy=False)
        if not bool(np.isfinite(input_np).all()):  # pragma: no cover - 防御
            raise BuildError(
                "PT preprocessed tensor contains non-finite values",
                stage="reference",
                field="inputs.image",
            )
        batch_size = len(ordered)
        raws = _pt_raw(
            model,
            batch,
            task_type=task_type,
            classes=classes,
            heads=heads,
            layout=layout,
            image_size=resolved_size,
            tasks=tasks,
        )
        # 每个声明输出必须是 [batch] + 布局形状尾部，且为有限 float32。
        for spec in layout:
            name = str(spec["name"])
            array = raws.get(name)
            expected_shape = [batch_size] + [int(value) for value in spec["shape_suffix"]]
            if not isinstance(array, np.ndarray) or list(array.shape) != expected_shape:
                raise BuildError(
                    "PT raw output shape does not match the declared output layout",
                    stage="reference",
                    field=f"raw.{name}",
                    expected=expected_shape,
                    actual=(
                        list(array.shape) if isinstance(array, np.ndarray) else type(array).__name__
                    ),
                )
            _finite_array(array, field=f"raw.{name}", label=f"raw {name}")
        if task_type == "segmentation" and classes is not None:
            if int(raws["output"].shape[1]) != len(classes):
                raise BuildError(
                    "PT segmentation logits channels do not match the class table",
                    stage="reference",
                    field="raw.output",
                    expected=len(classes),
                    actual=int(raws["output"].shape[1]),
                )
        decoded = _decode_task(
            task_type,
            raws,
            classes=classes,
            heads=heads,
            postprocess_params=postprocess_params,
            original_hws=original_hws,
            image_size=resolved_size,
            tasks=tasks,
        )
        if len(decoded) != batch_size:  # pragma: no cover - 各解码器按 batch 返回
            raise BuildError(
                "PT decoder result count differs from the batch size",
                stage="reference",
                field="expected",
                expected=batch_size,
                actual=len(decoded),
            )
        expected = [
            {
                "kind": "dvx_prediction",
                "schema_version": 1,
                "task_type": task_type,
                "entry": entry,
                "index": index,
                "original_hw": original_hws[index],
                "result": decoded[index],
            }
            for index in range(batch_size)
        ]

        case_root = f"verification/{case_id}"
        input_rel = f"{case_root}/input.f32le"
        expected_rel = f"{case_root}/expected.json"
        input_bytes = _float32_le_bytes(input_np)
        expected_bytes = (
            json.dumps(expected, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for relative, data in ((input_rel, input_bytes), (expected_rel, expected_bytes)):
            absolute = os.path.join(staging_root, relative)
            os.makedirs(os.path.dirname(absolute), exist_ok=True)
            with open(absolute, "wb") as handle:
                handle.write(data)
            digests[relative] = _sha256(data)

        outputs_record: dict[str, dict] = {}
        raw_digests: dict[str, str] = {}
        raw_summary: dict[str, dict] = {}
        for spec in layout:
            name = str(spec["name"])
            array = raws[name]
            raw_rel = f"{case_root}/raw/{name}.f32le"
            raw_bytes = _float32_le_bytes(array)
            absolute = os.path.join(staging_root, raw_rel)
            os.makedirs(os.path.dirname(absolute), exist_ok=True)
            with open(absolute, "wb") as handle:
                handle.write(raw_bytes)
            digests[raw_rel] = _sha256(raw_bytes)
            raw_digests[name] = digests[raw_rel]
            outputs_record[name] = {
                "path": raw_rel,
                "dtype": "float32",
                "axes": str(spec["axes"]),
                "shape": [batch_size] + [int(value) for value in spec["shape_suffix"]],
                "byte_order": "little",
                "size": len(raw_bytes),
            }
            raw_summary[name] = {
                "shape": [batch_size] + [int(value) for value in spec["shape_suffix"]],
                "min": float(array.min()),
                "max": float(array.max()),
                "finite": True,
            }
        case_record: dict[str, Any] = {
            "id": case_id,
            "images": [image["path"] for image in ordered],
            "batch_size": batch_size,
            "inputs": {
                "image": {
                    "path": input_rel,
                    "dtype": "float32",
                    "axes": "NCHW",
                    "shape": [batch_size, 3, resolved_size, resolved_size],
                    "byte_order": "little",
                    "size": len(input_bytes),
                }
            },
            "outputs": outputs_record,
            "expected": expected_rel,
            "tolerance": dict(TOLERANCE),
        }
        if tasks is not None:
            case_record["tasks"] = list(tasks)
        cases.append(case_record)
        summary.append(
            {
                "id": case_id,
                "batch_size": batch_size,
                "images": [image["path"] for image in ordered],
                "tasks": list(tasks) if tasks is not None else None,
                "input_shape": [batch_size, 3, resolved_size, resolved_size],
                "outputs": raw_summary,
                "input_sha256": _sha256(input_bytes),
                "raw_sha256": raw_digests,
                "expected_sha256": _sha256(expected_bytes),
            }
        )

    payload = {"schema_version": 1, "cases": cases}
    return {
        "cases": payload,
        "case_count": len(cases),
        "images": images,
        "digests": digests,
        "summary": summary,
    }


__all__ = [
    "REFERENCE_CASES",
    "REFERENCE_CASES_MULTI_TASK",
    "SYNTHETIC_IMAGES",
    "TOLERANCE",
    "build_reference",
    "write_synthetic_images",
]
