# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX 样本引用类型 SampleRef（稳定公开引用投影，不是 v1 reader）。
"""Stable public sample reference type used by the v2 DVX view.

``SampleRef`` is a plain data record (image/label/box/segment paths and
metadata) shared by the v2 adapter and the public ``DVXDataset.refs``
projection.  It deliberately contains **no** v1 spec loading, scanning or
index-based split logic; the v1 reader and ``SplitResult`` were retired in
the single v2 switch (see ADR-0018).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

__all__ = ["SampleRef"]


@dataclass
class SampleRef:
    """One sample reference in the public v2 view (``DVXDataset.refs``).

    Args:
        image_path: Absolute media path.
        rel_path: Media URI relative to the spec root (posix style, with extension).
        task: Routed task name for multi-task classification; None otherwise.
        label: Record-level class label ID; None for detection/segmentation.
        boxes: Detection boxes ``(N, 4)`` float32 absolute pixel xyxy.
        labels: Detection box class IDs ``(N,)`` int64.
        segments: Segmentation class polygons, each ``(P, 2)`` float32.
        segment_labels: Polygon class IDs ``(M,)`` int64, aligned with ``segments``.
        ann_path: LabelMe JSON absolute path for direct LabelMe sources; None otherwise
            (JSONL/CSV/YOLO/converted annotations are inline in canonical records).
        image_size: ``(H, W)`` coordinate-space size; v2 always populates it from the
            verified canonical media record (v1 folder sources left it None).
        meta: Source-native metadata only (folder ``class_name``; LabelMe parse
            diagnostics).  User ``attributes`` are never copied into this mapping.
        ignore_segments: Void polygons (``ignore: true``) each ``(P, 2)`` float32;
            ``None`` when there is no void annotation.
    """

    image_path: str
    rel_path: str
    task: str | None = None
    label: int | None = None
    boxes: np.ndarray | None = None
    labels: np.ndarray | None = None
    segments: list[np.ndarray] | None = None
    segment_labels: np.ndarray | None = None
    ann_path: str | None = None
    image_size: tuple[int, int] | None = None
    meta: dict = field(default_factory=dict)
    ignore_segments: list[np.ndarray] | None = None
