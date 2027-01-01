# -*- coding: utf-8 -*-
"""detection 图外解码：``yolo_ltrb_nms``（契约 §3 L63–71）。

规则逐条对应已批准契约：

- 每层 ``cls_i[B,C,h,w]`` 做 sigmoid；按 ``(y*w+x)*C+c`` 展平（位置主序、类别次序）；
  每层取 ``min(topk_per_level, h*w*C)`` 个候选（同分按展平下标升序），保留
  ``score >= score_threshold`` 的候选。
- 网格中心 ``((x+0.5)*s, (y+0.5)*s)``；``reg_i`` 的 l/t/r/b 直接乘 stride，**不再
  激活回归**（不加 relu/exp）；框为 ``(cx-l, cy-t, cx+r, cy+b)``。
- 合层后把框裁到 ``[0,S]``；若当前单图没有保留候选，直接返回三个空列表。
- ``max_coord`` = 当前单图裁剪后所有保留候选框全部四坐标的 FP32 最大值（不是 S、
  不是全批、不按类别取）；类别偏移为 FP32 ``label*(max_coord+1)``。
- 降分贪心 NMS：连续面积不额外 +1，IoU 分母 +1e-8，仅 ``IoU > iou_threshold`` 抑制，
  直到 ``max_detections``；同分按层号升序、再展平下标升序（不依赖 torch/topk 的
  任意并列顺序）。
- 最终对未偏移的框（已裁到 ``[0,S]``）横纵减零偏移、除 ``scale_hw=(S/H, S/W)``，
  再把 x 裁到 ``[0,W-1]``、y 裁到 ``[0,H-1]``，返回原图连续 xyxy 的
  ``boxes``/``scores``/``labels``。

实现只用 NumPy float32 运算，顺序与 PT/YOLO 解码一致，便于逐值对照；不 import
torch/torchvision/dvisionix。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._schema import fail

__all__ = ["decode_batch"]


def _entry_fail(message: str, *, field: str, expected: Any = None, actual: Any = None) -> None:
    fail(
        message,
        stage="postprocess",
        entry="predict",
        field=field,
        expected=expected,
        actual=actual,
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """float32 sigmoid（与 torch.sigmoid 同公式，避免任何 float64 提升）。"""
    values = np.asarray(values, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.float32(1.0) / (np.float32(1.0) + np.exp(-values))
    return result.astype(np.float32, copy=False)


def _box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """一个框对多个框的连续 IoU（float32，面积不加 1，分母 +1e-8）。"""
    zero = np.float32(0.0)
    eps = np.float32(1e-8)
    area1 = np.maximum(zero, box[2] - box[0]) * np.maximum(zero, box[3] - box[1])
    area2 = np.maximum(zero, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        zero, boxes[:, 3] - boxes[:, 1]
    )
    left_top = np.maximum(box[:2][None, :], boxes[:, :2])
    right_bottom = np.minimum(box[2:][None, :], boxes[:, 2:])
    width_height = np.maximum(zero, right_bottom - left_top)
    intersection = width_height[:, 0] * width_height[:, 1]
    union = area1 + area2 - intersection + eps
    return (intersection / union).astype(np.float32, copy=False)


def decode_batch(
    raw: Mapping[str, Any],
    *,
    params: dict,
    classes: Sequence[str] | None,
    first_index: int,
    original_hws: Sequence[Sequence[int]] | None,
    size: int,
) -> list[dict]:
    """把一批 YOLO 原始多尺度输出解成每样本的 ``{"boxes","scores","labels"}``。"""
    if classes is None:
        _entry_fail(
            "detection decoding requires the ordered class table",
            field="resources/classes.json",
            expected="non-empty class list",
            actual=None,
        )
    if not isinstance(raw, Mapping):
        _entry_fail(
            "detection raw outputs must be a mapping of declared output names",
            field="postprocess",
            expected="mapping of raw output arrays",
            actual=type(raw).__name__,
        )
    if not isinstance(original_hws, Sequence) or len(original_hws) == 0:
        _entry_fail(
            "detection decoding requires one original (H, W) per sample",
            field="original_hw",
            expected="list of [H, W] pairs",
            actual=(
                original_hws if isinstance(original_hws, Sequence) else type(original_hws).__name__
            ),
        )
    strides = params["strides"]
    cls_names = params["cls_outputs"]
    reg_names = params["reg_outputs"]
    if (
        not isinstance(strides, list)
        or not isinstance(cls_names, list)
        or not isinstance(reg_names, list)
    ):
        _entry_fail(
            "detection postprocess outputs/strides must be declared lists",
            field="postprocess.params",
            expected="lists of per-level output names and strides",
            actual={"strides": strides, "cls_outputs": cls_names, "reg_outputs": reg_names},
        )
    levels = len(strides)
    if len(cls_names) != levels or len(reg_names) != levels or levels < 1:
        _entry_fail(
            "detection postprocess must declare one cls/reg output per stride level",
            field="postprocess.params",
            expected=f"{levels} levels in cls_outputs/reg_outputs",
            actual={"cls_outputs": cls_names, "reg_outputs": reg_names, "strides": strides},
        )
    class_count = len(classes)
    score_threshold = np.float32(params["score_threshold"])
    iou_threshold = np.float32(params["iou_threshold"])
    iou_epsilon = np.float32(params["nms_iou_epsilon"])
    if iou_epsilon != np.float32(1e-8):  # pragma: no cover - 包校验已固定
        _entry_fail(
            "detection NMS epsilon must be 1e-8",
            field="postprocess.params.nms_iou_epsilon",
            expected=np.float32(1e-8),
            actual=params["nms_iou_epsilon"],
        )
    topk_per_level = int(params["topk_per_level"])
    max_detections = int(params["max_detections"])
    grid_offset = np.float32(params["grid_offset"])
    geometry = params["geometry"]
    offset_hw = geometry["offset_hw"]
    offset_w = np.float32(offset_hw[0])
    offset_h = np.float32(offset_hw[1])

    # 先在 batch 维核对每个声明的 raw 输出；不依赖字典顺序，按层号绑定。
    batch_size = None
    per_level: list[tuple[np.ndarray, np.ndarray, int]] = []
    for level in range(levels):
        stride = strides[level]
        if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
            _entry_fail(
                "detection stride must be a positive integer",
                field=f"postprocess.params.strides[{level}]",
                expected="positive int",
                actual=stride,
            )
        arrays: list[np.ndarray] = []
        for branch, names, channels in (
            ("cls", cls_names, class_count),
            ("reg", reg_names, 4),
        ):
            name = names[level]
            if name not in raw:
                _entry_fail(
                    "declared detection raw output is missing",
                    field=f"raw.{name}",
                    expected=sorted(raw),
                    actual=name,
                )
            array = raw[name]
            if not isinstance(array, np.ndarray) or array.dtype != np.float32 or array.ndim != 4:
                _entry_fail(
                    "detection raw output must be float32 [B, C, h, w]",
                    field=f"raw.{name}",
                    expected="float32 ndarray of shape [B, C, h, w]",
                    actual=f"dtype={getattr(array, 'dtype', None)}, shape={getattr(array, 'shape', None)}",
                )
            if array.shape[1] != channels:
                _entry_fail(
                    "detection raw output channel count does not match the route",
                    field=f"raw.{name}",
                    expected=channels,
                    actual=int(array.shape[1]),
                )
            if array.shape[2] != array.shape[3]:
                _entry_fail(
                    "detection raw grid must be square in v1 (fixed square input, no dynamic H/W)",
                    field=f"raw.{name}",
                    expected="square grid h == w",
                    actual=list(array.shape[2:]),
                )
            if array.shape[2] != size // stride or size % stride != 0:
                _entry_fail(
                    "detection raw grid size does not match S / stride",
                    field=f"raw.{name}",
                    expected=f"{size} / {stride}",
                    actual=list(array.shape[2:]),
                )
            if batch_size is None:
                batch_size = int(array.shape[0])
            elif int(array.shape[0]) != batch_size:
                _entry_fail(
                    "detection raw outputs disagree on batch size",
                    field=f"raw.{name}",
                    expected=batch_size,
                    actual=int(array.shape[0]),
                )
            arrays.append(array)
        per_level.append((arrays[0], arrays[1], int(stride)))

    if batch_size is None or len(original_hws) != batch_size:
        _entry_fail(
            "detection decoding requires exactly one original (H, W) per sample",
            field="original_hw",
            expected=batch_size if batch_size is not None else "batch size",
            actual=len(original_hws) if isinstance(original_hws, Sequence) else original_hws,
        )

    results: list[dict] = []
    for sample in range(batch_size):
        height, width = original_hws[sample]
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, (int, np.integer))
            or not isinstance(width, (int, np.integer))
            or int(height) <= 0
            or int(width) <= 0
        ):
            _entry_fail(
                "detection original_hw must be two positive integers",
                field="original_hw",
                expected="[H, W] positive ints",
                actual=[height, width],
            )
        height, width = int(height), int(width)

        boxes_parts: list[np.ndarray] = []
        scores_parts: list[np.ndarray] = []
        labels_parts: list[np.ndarray] = []
        level_parts: list[np.ndarray] = []
        flat_parts: list[np.ndarray] = []

        for level in range(levels):
            stride = per_level[level][2]
            cls = per_level[level][0][sample]
            reg = per_level[level][1][sample]
            h, w = int(cls.shape[1]), int(cls.shape[2])
            probabilities = _sigmoid(cls)
            # (y*w+x)*C+c：位置主序、类别次序
            scores = (
                probabilities.reshape(class_count, h * w)
                .T.reshape(-1)
                .astype(np.float32, copy=False)
            )
            total = int(scores.size)
            if total == 0 or class_count == 0:  # pragma: no cover - 包校验拒绝空类表
                continue
            topk = min(topk_per_level, total)
            # 同分按展平下标升序：稳定排序作用于既有下标顺序
            selected = np.argsort(-scores, kind="stable")[:topk]
            selected = selected[scores[selected] >= score_threshold]
            if selected.size == 0:
                continue
            flat = selected.astype(np.int64)
            labels = flat % class_count
            locations = flat // class_count
            y = locations // w
            x = locations % w
            reg_flat = reg.reshape(4, h * w)
            stride_f = np.float32(stride)
            cx = (x.astype(np.float32) + grid_offset) * stride_f
            cy = (y.astype(np.float32) + grid_offset) * stride_f
            left = reg_flat[0][locations] * stride_f
            top = reg_flat[1][locations] * stride_f
            right = reg_flat[2][locations] * stride_f
            bottom = reg_flat[3][locations] * stride_f
            boxes = np.stack([cx - left, cy - top, cx + right, cy + bottom], axis=1).astype(
                np.float32, copy=False
            )
            # 合层前逐层裁到 [0, S]（与 PT yolo_decode 的 clamp 等价）
            boxes = np.clip(boxes, np.float32(0.0), np.float32(size)).astype(np.float32, copy=False)
            boxes_parts.append(boxes)
            scores_parts.append(scores[selected])
            labels_parts.append(labels)
            level_parts.append(np.full(selected.size, level, dtype=np.int64))
            flat_parts.append(flat)

        if not boxes_parts:
            results.append({"boxes": [], "scores": [], "labels": []})
            continue

        boxes_all = np.concatenate(boxes_parts, axis=0)
        scores_all = np.concatenate(scores_parts, axis=0).astype(np.float32, copy=False)
        labels_all = np.concatenate(labels_parts, axis=0).astype(np.int64, copy=False)
        levels_all = np.concatenate(level_parts, axis=0)
        flats_all = np.concatenate(flat_parts, axis=0)

        # max_coord：当前单图全部保留候选框四坐标的 FP32 最大值
        max_coord = np.float32(np.max(boxes_all))
        offsets = (labels_all.astype(np.float32) * (max_coord + np.float32(1.0))).astype(
            np.float32, copy=False
        )
        shifted = (boxes_all + offsets[:, None]).astype(np.float32, copy=False)

        # 降分贪心；并列按层号升序、再展平下标升序
        order = np.lexsort((flats_all, levels_all, -scores_all))
        suppressed = np.zeros(scores_all.size, dtype=bool)
        selected_indices: list[int] = []
        for position in order:
            index = int(position)
            if suppressed[index]:
                continue
            selected_indices.append(index)
            if len(selected_indices) >= max_detections:
                break
            ious = _box_iou_one_to_many(shifted[index], shifted)
            suppressed |= (ious > iou_threshold).astype(bool)

        if not selected_indices:
            results.append({"boxes": [], "scores": [], "labels": []})
            continue

        chosen = np.asarray(selected_indices, dtype=np.int64)
        chosen_boxes = boxes_all[chosen].astype(np.float32, copy=False).copy()
        # 减零偏移（横纵各减 offset_hw），再除 scale_hw=(S/H, S/W)
        chosen_boxes[:, 0] = chosen_boxes[:, 0] - offset_w
        chosen_boxes[:, 2] = chosen_boxes[:, 2] - offset_w
        chosen_boxes[:, 1] = chosen_boxes[:, 1] - offset_h
        chosen_boxes[:, 3] = chosen_boxes[:, 3] - offset_h
        scale_h = np.float32(size / height)
        scale_w = np.float32(size / width)
        chosen_boxes[:, 0] = chosen_boxes[:, 0] / scale_w
        chosen_boxes[:, 2] = chosen_boxes[:, 2] / scale_w
        chosen_boxes[:, 1] = chosen_boxes[:, 1] / scale_h
        chosen_boxes[:, 3] = chosen_boxes[:, 3] / scale_h
        # 原图连续坐标，裁到 [0, W-1] / [0, H-1]
        max_x = np.float32(max(width - 1, 0))
        max_y = np.float32(max(height - 1, 0))
        chosen_boxes[:, 0] = np.clip(chosen_boxes[:, 0], np.float32(0.0), max_x)
        chosen_boxes[:, 2] = np.clip(chosen_boxes[:, 2], np.float32(0.0), max_x)
        chosen_boxes[:, 1] = np.clip(chosen_boxes[:, 1], np.float32(0.0), max_y)
        chosen_boxes[:, 3] = np.clip(chosen_boxes[:, 3], np.float32(0.0), max_y)
        if not bool(np.isfinite(chosen_boxes).all()):  # pragma: no cover - 防御
            _entry_fail(
                "decoded detection boxes contain non-finite values",
                field="result.boxes",
                expected="finite float32 boxes",
                actual="non-finite values present",
            )
        results.append(
            {
                "boxes": [[float(value) for value in row] for row in chosen_boxes],
                "scores": [float(value) for value in scores_all[chosen]],
                "labels": [int(value) for value in labels_all[chosen]],
            }
        )
    return results
