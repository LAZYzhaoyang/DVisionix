# -*- coding: utf-8 -*-
"""segmentation 图外解码：``semantic_argmax_nearest``（契约 §3 L67）。

- 输入是图 raw logits ``[B, C, S, S]``，类别表长度必须等于 C。
- 先按类 argmax（并列取最小类别 ID），**不先缩放 logits**；再按 PyTorch nearest
  的索引语义 ``floor(dst * src_size / dst_size)`` 逐轴把类别图还原到原图 ``H×W``。
- ``mask[y][x]`` 为类别 ID；不新增背景/void，不重映射类别；类别含义由类别表声明。
- 支持非方形原图（横纵轴独立还原）。
"""

from __future__ import annotations

from collections.abc import Sequence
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


def decode_batch(
    raw: np.ndarray,
    *,
    params: dict,
    classes: Sequence[str] | None,
    first_index: int,
    original_hws: Sequence[Sequence[int]] | None,
    size: int,
) -> list[dict]:
    """把一批语义分割 logits 解成每样本的 ``{"mask": [[...], ...]}``。"""
    if classes is None:
        _entry_fail(
            "semantic segmentation decoding requires the ordered class table",
            field="resources/classes.json",
            expected="non-empty class list",
            actual=None,
        )
    class_count = len(classes)
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.ndim != 4:
        _entry_fail(
            "segmentation raw logits must be float32 [B, C, S, S]",
            field="postprocess",
            expected="float32 ndarray of shape [B, C, S, S]",
            actual=f"dtype={getattr(raw, 'dtype', None)}, shape={getattr(raw, 'shape', None)}",
        )
    batch = int(raw.shape[0])
    if int(raw.shape[1]) != class_count:
        _entry_fail(
            "segmentation logits channels do not match the class table",
            field="raw.output",
            expected=class_count,
            actual=int(raw.shape[1]),
        )
    if int(raw.shape[2]) != size or int(raw.shape[3]) != size:
        _entry_fail(
            "segmentation logits spatial shape must equal the declared S×S",
            field="raw.output",
            expected=[batch, class_count, size, size],
            actual=list(raw.shape),
        )
    if not isinstance(original_hws, Sequence) or len(original_hws) != batch:
        _entry_fail(
            "segmentation decoding requires exactly one original (H, W) per sample",
            field="original_hw",
            expected=batch,
            actual=(
                len(original_hws)
                if isinstance(original_hws, Sequence)
                else type(original_hws).__name__
            ),
        )
    results: list[dict] = []
    for sample in range(batch):
        logits = raw[sample]
        if not bool(np.isfinite(logits).all()):
            _entry_fail(
                "segmentation logits contain non-finite values",
                field="raw.output",
                expected="all finite float32 logits",
                actual="non-finite values present",
            )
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
                "segmentation original_hw must be two positive integers",
                field="original_hw",
                expected="[H, W] positive ints",
                actual=[height, width],
            )
        height, width = int(height), int(width)
        # argmax 沿类别轴；np.argmax 对并列返回最小下标（最小类别 ID）
        class_map = np.argmax(logits, axis=0).astype(np.int64, copy=False)
        if class_map.min() < 0 or class_map.max() >= class_count:  # pragma: no cover - 防御
            _entry_fail(
                "argmax produced a class id outside the class table",
                field="result.mask",
                expected=f"0 <= id < {class_count}",
                actual=[int(class_map.min()), int(class_map.max())],
            )
        # PyTorch nearest（align_corners=False）索引：floor(dst * src / dst_size)，逐轴
        source_rows = (np.arange(height, dtype=np.int64) * size) // height
        source_cols = (np.arange(width, dtype=np.int64) * size) // width
        mask = class_map[source_rows][:, source_cols]
        results.append({"mask": [[int(value) for value in row] for row in mask]})
    return results
