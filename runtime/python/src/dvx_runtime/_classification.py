# -*- coding: utf-8 -*-
"""classification 图外解码：``softmax_topk``。

输入是图 raw logits ``[B, C]``；输出每样本的 ``result`` 对象。算法（契约 §3）：
按类减最大值稳定 softmax（float32）、``probs`` 为全表概率、``topk`` 为
``{id,name,score}`` 列表，降分再升 ID，K=min(5,C)。概率和按固定容差与 1 比较。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._errors import DVXRuntimeError
from ._schema import TOLERANCE, fail, is_finite_number


def softmax_topk_sample(
    logits: np.ndarray,
    *,
    params: dict,
    classes: Sequence[str],
    sample_index: int,
    field_prefix: str = "postprocess",
) -> dict:
    """把一个样本的 ``[C]`` logits 解成 ``{"probs": [...], "topk": [...]}``。

    供分类与多任务逐头使用（同一 softmax/topk/容差规则）；调用方负责先在
    batch 维度校验形状与类表长度。``field_prefix`` 用于多任务诊断定位。
    """
    class_count = int(len(classes))
    top_k_max = int(params["top_k_max"])
    k = min(top_k_max, class_count)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 1 or logits.shape[0] != class_count:
        fail(
            "class table length does not match logits width",
            stage="postprocess",
            field=f"{field_prefix}.logits",
            entry="predict",
            expected=class_count,
            actual=int(logits.shape[-1]) if logits.ndim else logits.shape,
            hint="classes table must list exactly C names in model output order",
        )
    if not bool(np.isfinite(logits).all()):
        fail(
            "logits contain non-finite values",
            stage="postprocess",
            field=f"{field_prefix}.logits",
            entry="predict",
            sample_index=sample_index,
            expected="all finite float32 logits",
            actual="non-finite values present",
        )
    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    denominator = np.sum(exponentials, dtype=np.float32)
    if not bool(np.isfinite(denominator)) or float(denominator) <= 0.0:
        fail(
            "softmax denominator is not finite and positive",
            stage="postprocess",
            field=f"{field_prefix}.logits",
            entry="predict",
            sample_index=sample_index,
            expected="finite positive normalizer",
            actual=float(denominator),
        )
    probs = (exponentials / denominator).astype(np.float32)
    if not bool(np.isfinite(probs).all()):
        fail(
            "probabilities contain non-finite values",
            stage="postprocess",
            field=f"{field_prefix}.probs",
            entry="predict",
            sample_index=sample_index,
            expected="all finite probabilities in [0, 1]",
            actual="non-finite values present",
        )
    probs_list = [float(value) for value in probs]
    for class_id, probability in enumerate(probs_list):
        if probability < 0.0 or probability > 1.0:
            fail(
                "probability is outside [0, 1]",
                stage="postprocess",
                field=f"{field_prefix}.probs[{class_id}]",
                entry="predict",
                sample_index=sample_index,
                expected="0.0 <= p <= 1.0",
                actual=probability,
            )
    probability_sum = float(np.sum(probs, dtype=np.float32))
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * 1.0
    if abs(probability_sum - 1.0) > allowed:
        fail(
            "probability sum deviates from 1 beyond tolerance",
            stage="postprocess",
            field=f"{field_prefix}.probs",
            entry="predict",
            sample_index=sample_index,
            expected=f"|sum(probs) - 1.0| <= {allowed}",
            actual=probability_sum,
        )
    order = sorted(range(class_count), key=lambda i: (-float(probs[i]), i))[:k]
    topk = [
        {"id": int(class_id), "name": classes[class_id], "score": float(probs[class_id])}
        for class_id in order
    ]
    for item in topk:
        # 名称与分数必须与表/概率一致（防内部构造漂移）
        if not is_finite_number(item["score"]):  # pragma: no cover - 防御
            raise DVXRuntimeError(
                "topk score is not a finite number",
                stage="postprocess",
                field=f"{field_prefix}.topk",
                entry="predict",
                sample_index=sample_index,
            )
    return {"probs": probs_list, "topk": topk}


def decode_batch(
    raw: np.ndarray,
    *,
    params: dict,
    classes: Sequence[str],
    first_index: int,
) -> list[dict]:
    """把一批 logits 解成每样本的 ``result``（``probs`` + ``topk``）。"""
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.ndim != 2:
        fail(
            "classification raw logits must be float32 [B, C]",
            stage="postprocess",
            field="postprocess",
            entry="predict",
            expected="float32 ndarray of shape [B, C]",
            actual=f"dtype={getattr(raw, 'dtype', None)}, shape={getattr(raw, 'shape', None)}",
        )
    batch, class_count = int(raw.shape[0]), int(raw.shape[1])
    if class_count != len(classes):
        fail(
            "class table length does not match logits width",
            stage="postprocess",
            field="resources/classes.json",
            entry="predict",
            expected=len(classes),
            actual=class_count,
            hint="classes.json must list exactly C names in model output order",
        )
    results: list[dict] = []
    for offset in range(batch):
        sample_index = first_index + offset
        results.append(
            softmax_topk_sample(
                raw[offset],
                params=params,
                classes=classes,
                sample_index=sample_index,
            )
        )
    return results


__all__ = ["decode_batch", "softmax_topk_sample"]
