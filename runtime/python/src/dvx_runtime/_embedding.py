# -*- coding: utf-8 -*-
"""retrieval 图外解码：``embedding_identity``。

只验证有限性、维度与单位 L2 范数（按固定容差与 1 比较），原样返回向量与
``feature_space``；不重复归一化，不输出训练头、阈值或索引。余弦/排序在验收端。
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ._schema import TOLERANCE, fail


def decode_batch(
    raw: np.ndarray,
    *,
    params: dict,
    first_index: int,
    classes: Sequence[str] | None = None,
) -> list[dict]:
    """把一批 ``[B, D]`` embedding 解成每样本的 ``result``。"""
    del classes  # retrieval 不使用类别表
    embedding_dim = int(params["embedding_dim"])
    feature_space = params["feature_space"]
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.ndim != 2:
        fail(
            "retrieval raw embedding must be float32 [B, D]",
            stage="postprocess",
            field="postprocess",
            entry="embed",
            expected="float32 ndarray of shape [B, D]",
            actual=f"dtype={getattr(raw, 'dtype', None)}, shape={getattr(raw, 'shape', None)}",
        )
    if int(raw.shape[1]) != embedding_dim:
        fail(
            "embedding width does not match declared embedding_dim",
            stage="postprocess",
            field="postprocess.params.embedding_dim",
            entry="embed",
            expected=embedding_dim,
            actual=int(raw.shape[1]),
        )
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    results: list[dict] = []
    for offset in range(int(raw.shape[0])):
        sample_index = first_index + offset
        vector = np.asarray(raw[offset], dtype=np.float32)
        if not bool(np.isfinite(vector).all()):
            fail(
                "embedding contains non-finite values",
                stage="postprocess",
                field="raw.embedding",
                entry="embed",
                sample_index=sample_index,
                expected="all finite float32 values",
                actual="non-finite values present",
            )
        norm = math.sqrt(math.fsum(float(v) * float(v) for v in vector))
        if not math.isfinite(norm):
            fail(
                "embedding norm is not finite",
                stage="postprocess",
                field="embedding",
                entry="embed",
                sample_index=sample_index,
                expected=f"|L2 norm - 1.0| <= {allowed}",
                actual=norm,
            )
        if abs(norm - 1.0) > allowed:
            fail(
                "embedding is not unit L2 norm within tolerance",
                stage="postprocess",
                field="embedding",
                entry="embed",
                sample_index=sample_index,
                expected=f"|L2 norm - 1.0| <= {allowed}",
                actual=norm,
                hint="the graph must apply its own L2 normalization; runtime never renormalizes",
            )
        results.append({"embedding": [float(v) for v in vector], "feature_space": feature_space})
    return results
