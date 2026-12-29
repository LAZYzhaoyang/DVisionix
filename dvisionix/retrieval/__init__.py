# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 公开精确检索 Pipeline 出口（四函数；内部类/指标不额外公开）。
"""Public exact retrieval pipeline (S1-R R1)."""

from .pipeline import build_index, compare_embeddings, extract_embeddings, query_index

__all__ = [
    "build_index",
    "compare_embeddings",
    "extract_embeddings",
    "query_index",
]
