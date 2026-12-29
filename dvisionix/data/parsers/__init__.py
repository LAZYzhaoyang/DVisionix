# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX 公开解析原语（LabelMe 单文件解析 + 多边形栅格化）。
"""Preserved public DVX parsing primitives.

- :func:`dvisionix.data.parsers.labelme.parse_labelme_file` - parse one
  LabelMe JSON with the preserved shape/ignore/void/pseudo-label semantics;
- :func:`polygons_to_mask` - deterministic polygon rasterization (later shapes
  overwrite earlier ones; int64 mask).

The v1 directory scanners (``scan_labelme``/``scan_folder_per_class``) were
retired with the v1 spec reader (ADR-0018); canonical records are produced by
:mod:`dvisionix.data.spec.v2.sources`.
"""

from .labelme import parse_labelme_file
from .rasterize import polygons_to_mask

__all__ = [
    "parse_labelme_file",
    "polygons_to_mask",
]
