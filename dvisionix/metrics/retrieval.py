# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 内部检索/验证/ReID 指标内核（不注册 METRICS、不由 metrics 包导出）。
"""Internal deterministic metric kernel for S1-R retrieval evaluation.

This module is a shared internal seam for the S1-R evaluator/pipeline.  It is
intentionally **not** re-exported by :mod:`dvisionix.metrics` and registers
nothing in ``METRICS``.  Callers pass already-preprocessed inputs:

- :func:`rank_gallery`: unique gallery IDs + cosine scores + exclude/self IDs;
  returns the deterministic candidate order (``(-score, sample_id)``), aligned
  scores and audit metadata.
- :func:`ranking_metrics`: already filtered/ordered per-query candidate IDs,
  explicit positives, the computable-query set, optional declared query IDs
  and K values; returns retrieval Recall@K/mAP and object cross-view ReID
  CMC@K/mAP, with explicit denominators and not-computable reasons.
- :func:`verification_metrics`: explicit positive/negative pair scores (labels
  ``1``/``0``; ignored pairs must already be removed) with optional held-out
  calibration scores/labels and target FAR; returns ROC-AUC (ties split 0.5)
  and calibrated TAR@FAR.  Thresholds are selected only on the calibration
  set; evaluation data never selects a threshold.

Determinism: gallery candidates sort by ``(-score, sample_id)``; aggregates
iterate sorted query IDs and use ``math.fsum`` (or exact ``Fraction`` for
threshold selection); mappings/sequences of IDs are treated as sets unless
order is semantically the ranking.  No NaN/inf is propagated: non-finite
inputs are rejected and missing denominators omit the numeric metric while
recording a reason and the original ID counts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from numbers import Integral, Real
from typing import Any, Optional

__all__ = ["rank_gallery", "ranking_metrics", "verification_metrics"]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _as_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} 必须是非空字符串，实际为 {value!r}")
    return value


def _as_unique_ids(values: Any, label: str) -> tuple[str, ...]:
    """Return validated unique non-empty string IDs preserving input order."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} 必须是字符串 ID 的可迭代对象，实际为 {type(values).__name__}")
    result: list[str] = []
    seen: set[str] = set()
    for index, raw in enumerate(values):
        item = _as_id(raw, f"{label}[{index}]")
        if item in seen:
            raise ValueError(f"{label} 含重复 ID: {item!r}")
        seen.add(item)
        result.append(item)
    return tuple(result)


def _as_id_set(values: Any, label: str) -> set[str]:
    return set(_as_unique_ids(values, label))


def _as_score(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} 必须是有限实数，实际为 {value!r}")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"{label} 必须是有限实数（不允许 NaN/inf），实际为 {value!r}")
    return score


def _as_ks(recall_at: Any) -> tuple[int, ...]:
    if isinstance(recall_at, (str, bytes)) or not isinstance(recall_at, Iterable):
        raise ValueError("recall_at 必须是正整数 K 的可迭代对象")
    ks: list[int] = []
    for index, raw in enumerate(recall_at):
        if isinstance(raw, bool) or not isinstance(raw, Integral) or int(raw) < 1:
            raise ValueError(f"recall_at[{index}] 必须是正整数，实际为 {raw!r}")
        ks.append(int(raw))
    if not ks:
        raise ValueError("recall_at 至少需要包含一个正整数 K")
    if len(set(ks)) != len(ks):
        raise ValueError(f"recall_at 不允许重复 K: {ks!r}")
    return tuple(sorted(ks))


def _recall_hit(ranking: Sequence[str], positive_set: frozenset[str], k: int) -> bool:
    """Whether at least one positive ID occurs in the first ``k`` candidates."""
    limit = min(int(k), len(ranking))
    return any(sample_id in positive_set for sample_id in ranking[:limit])


def _average_precision(ranking: Sequence[str], positive_set: frozenset[str]) -> Fraction:
    """AP = (1/|P|) * sum_i i / p_i over positive ranks ``p_i`` (1-based)."""
    positions = {sample_id: index + 1 for index, sample_id in enumerate(ranking)}
    positive_positions = sorted(positions[sample_id] for sample_id in positive_set)
    count = len(positive_positions)
    if count == 0:  # pragma: no cover - callers only call for positive queries
        raise ValueError("positive_set 为空时无法计算 AP")
    return (
        sum(
            (Fraction(index + 1, position) for index, position in enumerate(positive_positions)),
            Fraction(0),
        )
        / count
    )


# ---------------------------------------------------------------------------
# Public internal seam
# ---------------------------------------------------------------------------


def rank_gallery(
    gallery_ids: Sequence[str],
    scores: Mapping[str, Real],
    *,
    exclude_ids: Iterable[str] = (),
    self_id: Optional[str] = None,
) -> dict[str, Any]:
    """Rank unique gallery IDs deterministically from cosine scores.

    Args:
        gallery_ids: Unique non-empty gallery sample IDs (order is irrelevant).
        scores: Mapping ``sample_id -> cosine score``; keys must exactly equal
            ``gallery_ids`` and values must be finite real numbers.
        exclude_ids: IDs to remove entirely from candidate ranking (for example
            enabled ``ignore_pair`` counterparts).  IDs absent from the gallery
            are reported in ``unknown_excluded_ids`` instead of failing.
        self_id: Optional query sample ID removed when present in the gallery.

    Returns:
        JSON-safe mapping with ordered candidates and audit metadata:

        - ``sample_ids`` / ``scores``: ordered candidates and aligned scores.
        - ``gallery_count`` / ``candidate_count`` / ``excluded_count``.
        - ``excluded_ids``: sorted gallery IDs actually removed.
        - ``unknown_excluded_ids``: sorted requested exclude IDs not in gallery.
        - ``self_excluded``: whether ``self_id`` was present and removed.
        - ``tie_group_count``: adjacent equal-score groups of size >= 2.

        Candidates sort by ``(-score, sample_id)``; duplicate IDs are rejected,
        while distinct IDs (including identical content) are retained.
    """
    ids = _as_unique_ids(gallery_ids, "gallery_ids")
    id_set = set(ids)
    if not isinstance(scores, Mapping):
        raise ValueError(f"scores 必须是 {{sample_id: score}} 映射，实际为 {type(scores).__name__}")
    for key in scores:
        if not isinstance(key, str) or not key:
            raise ValueError(f"scores 的键必须是非空字符串 sample_id，实际为 {key!r}")
    missing = sorted(id_set - set(scores))
    extra = sorted(set(scores) - id_set)
    if missing or extra:
        raise ValueError(f"scores 键与 gallery_ids 不一致：缺少 {missing}，多余 {extra}")
    score_values = {
        sample_id: _as_score(scores[sample_id], f"scores[{sample_id!r}]") for sample_id in ids
    }

    if exclude_ids is None:
        excludes = set()
    elif isinstance(exclude_ids, (str, bytes)) or not isinstance(exclude_ids, Iterable):
        raise ValueError(
            f"exclude_ids 必须是字符串 ID 的可迭代对象，实际为 {type(exclude_ids).__name__}"
        )
    else:
        # Exclusions are set-like; repeated entries are harmless and deduplicated.
        excludes = {_as_id(raw, f"exclude_ids[{index}]") for index, raw in enumerate(exclude_ids)}
    self_value = None if self_id is None else _as_id(self_id, "self_id")
    actual_excluded = id_set & excludes
    if self_value is not None and self_value in id_set:
        actual_excluded.add(self_value)
    unknown_excluded = sorted(excludes - id_set)

    candidates = [
        (sample_id, score_values[sample_id])
        for sample_id in ids
        if sample_id not in actual_excluded
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))

    tie_groups = 0
    cursor = 0
    while cursor < len(candidates):
        end = cursor + 1
        while end < len(candidates) and candidates[end][1] == candidates[cursor][1]:
            end += 1
        if end - cursor > 1:
            tie_groups += 1
        cursor = end

    return {
        "sample_ids": [sample_id for sample_id, _score in candidates],
        "scores": [score for _sample_id, score in candidates],
        "gallery_count": len(ids),
        "candidate_count": len(candidates),
        "excluded_count": len(actual_excluded),
        "excluded_ids": sorted(actual_excluded),
        "unknown_excluded_ids": unknown_excluded,
        "self_excluded": self_value is not None and self_value in actual_excluded,
        "tie_group_count": tie_groups,
    }


def ranking_metrics(
    rankings: Mapping[str, Sequence[str]],
    positives: Mapping[str, Iterable[str]],
    *,
    computable_queries: Iterable[str],
    query_ids: Optional[Iterable[str]] = None,
    recall_at: Sequence[int] = (1, 5),
) -> dict[str, Any]:
    """Aggregate deterministic retrieval Recall@K/mAP and ReID CMC@K/mAP.

    Args:
        rankings: Per-query already filtered and ordered candidate IDs.  Keys
            must exactly equal ``computable_queries``; each ranking contains
            unique IDs (ignore/self exclusion is the caller's responsibility;
            use :func:`rank_gallery` for that).
        positives: Explicit positive candidate IDs per query.  Keys must equal
            ``computable_queries``; positive IDs must be unique and a subset of
            the query's ranking.  An empty set marks a computable no-positive
            query (kept for Recall, excluded from mAP/CMC).
        computable_queries: Queries whose identity/targets are computable
            (S1-D effective query set; excludes uncomputable queries).
        query_ids: Optional declared query ID set (superset of
            ``computable_queries``); defaults to ``computable_queries``.
            Declared-uncomputable IDs are retained in counts/``ids``.
        recall_at: Positive, unique K values (sorted internally).

    Returns:
        JSON-safe mapping with:

        - ``retrieval``: ``metrics`` (``recall@{K}``; ``mAP`` when at least one
          positive query), ``incomputable`` reasons for omitted keys, and
          ``denominators`` (Recall=computable queries incl. no-positive;
          mAP=positive queries).
        - ``reid``: ``metrics`` (``cmc@{K}``; ``mAP`` only over positive
          queries), ``incomputable`` reasons, and ``denominators`` (both
          positive queries).
        - ``counts`` and ``ids`` preserving declared/computable/uncomputable/
          positive/no-positive query counts and sorted ID lists, plus ranking
          and positive entry counts.
        - ``recall_at``: sorted K list used.

    Recall retains no-positive queries in its denominator and counts them as
    misses; mAP and object cross-view CMC/mAP use only queries with at least
    one positive.  Missing denominators omit the numeric key (never fake 0 or
    NaN) and record a reason.
    """
    ks = _as_ks(recall_at)
    computable_set = _as_id_set(computable_queries, "computable_queries")
    if query_ids is None:
        declared_set = set(computable_set)
    else:
        declared_set = _as_id_set(query_ids, "query_ids")
    if not computable_set <= declared_set:
        missing_declared = sorted(computable_set - declared_set)
        raise ValueError(f"computable_queries 必须包含于 query_ids；缺少声明: {missing_declared}")

    if not isinstance(rankings, Mapping) or not isinstance(positives, Mapping):
        raise ValueError("rankings 与 positives 必须是 {query_id: ...} 映射")
    for mapping, name in ((rankings, "rankings"), (positives, "positives")):
        for key in mapping:
            if not isinstance(key, str) or not key:
                raise ValueError(f"{name} 的键必须是非空字符串 query_id，实际为 {key!r}")
    rank_keys = set(rankings)
    pos_keys = set(positives)
    if rank_keys != computable_set:
        raise ValueError(
            "rankings 键必须与 computable_queries 完全一致："
            f"缺少 {sorted(computable_set - rank_keys)}，多余 {sorted(rank_keys - computable_set)}"
        )
    if pos_keys != computable_set:
        raise ValueError(
            "positives 键必须与 computable_queries 完全一致："
            f"缺少 {sorted(computable_set - pos_keys)}，多余 {sorted(pos_keys - computable_set)}"
        )

    rankings_norm: dict[str, tuple[str, ...]] = {}
    positives_norm: dict[str, frozenset[str]] = {}
    for query_id in sorted(computable_set):
        ranking = _as_unique_ids(rankings[query_id], f"rankings[{query_id!r}]")
        positive_ids = _as_unique_ids(positives[query_id], f"positives[{query_id!r}]")
        ranking_set = set(ranking)
        unranked = sorted(set(positive_ids) - ranking_set)
        if unranked:
            raise ValueError(
                f"positives[{query_id!r}] 含不在其排名中的 ID（应先完成排除与过滤）: {unranked}"
            )
        rankings_norm[query_id] = ranking
        positives_norm[query_id] = frozenset(positive_ids)

    computable_sorted = sorted(computable_set)
    declared_sorted = sorted(declared_set)
    uncomputable_sorted = sorted(declared_set - computable_set)
    positive_sorted = [q for q in computable_sorted if positives_norm[q]]
    no_positive_sorted = [q for q in computable_sorted if not positives_norm[q]]

    ap_by_query = {
        query_id: _average_precision(rankings_norm[query_id], positives_norm[query_id])
        for query_id in positive_sorted
    }

    retrieval_metrics: dict[str, float] = {}
    retrieval_incomputable: dict[str, str] = {}
    retrieval_denominators = {
        "recall": len(computable_sorted),
        "mAP": len(positive_sorted),
    }
    if not computable_sorted:
        for k in ks:
            retrieval_incomputable[f"recall@{k}"] = "no computable queries"
        retrieval_incomputable["mAP"] = "no computable queries"
    else:
        for k in ks:
            hits = sum(
                1
                for query_id in computable_sorted
                if _recall_hit(rankings_norm[query_id], positives_norm[query_id], k)
            )
            retrieval_metrics[f"recall@{k}"] = hits / len(computable_sorted)
        if not positive_sorted:
            retrieval_incomputable["mAP"] = "no positive queries"
        else:
            retrieval_metrics["mAP"] = float(
                sum((ap_by_query[query_id] for query_id in positive_sorted), Fraction(0))
                / len(positive_sorted)
            )

    reid_metrics: dict[str, float] = {}
    reid_incomputable: dict[str, str] = {}
    reid_denominators = {
        "cmc": len(positive_sorted),
        "mAP": len(positive_sorted),
    }
    if not computable_sorted:
        for k in ks:
            reid_incomputable[f"cmc@{k}"] = "no computable queries"
        reid_incomputable["mAP"] = "no computable queries"
    elif not positive_sorted:
        for k in ks:
            reid_incomputable[f"cmc@{k}"] = "no positive queries"
        reid_incomputable["mAP"] = "no positive queries"
    else:
        for k in ks:
            hits = sum(
                1
                for query_id in positive_sorted
                if _recall_hit(rankings_norm[query_id], positives_norm[query_id], k)
            )
            reid_metrics[f"cmc@{k}"] = hits / len(positive_sorted)
        reid_metrics["mAP"] = float(
            sum((ap_by_query[query_id] for query_id in positive_sorted), Fraction(0))
            / len(positive_sorted)
        )

    return {
        "retrieval": {
            "metrics": retrieval_metrics,
            "incomputable": retrieval_incomputable,
            "denominators": retrieval_denominators,
        },
        "reid": {
            "metrics": reid_metrics,
            "incomputable": reid_incomputable,
            "denominators": reid_denominators,
        },
        "counts": {
            "query_count": len(declared_set),
            "computable_query_count": len(computable_sorted),
            "uncomputable_query_count": len(uncomputable_sorted),
            "positive_query_count": len(positive_sorted),
            "no_positive_query_count": len(no_positive_sorted),
            "ranking_entry_count": sum(len(rankings_norm[q]) for q in computable_sorted),
            "positive_entry_count": sum(len(positives_norm[q]) for q in computable_sorted),
        },
        "ids": {
            "declared": declared_sorted,
            "computable": computable_sorted,
            "uncomputable": uncomputable_sorted,
            "positive": positive_sorted,
            "no_positive": no_positive_sorted,
        },
        "recall_at": list(ks),
    }


def _validate_verification_inputs(
    scores: Any, labels: Any, *, name: str
) -> tuple[list[float], list[int]]:
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Iterable):
        raise ValueError(f"{name}.scores 必须是有限实数的可迭代对象")
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
        raise ValueError(f"{name}.labels 必须是 0/1 的可迭代对象")
    score_list = list(scores)
    label_list = list(labels)
    if len(score_list) != len(label_list):
        raise ValueError(
            f"{name}.scores 与 {name}.labels 长度不一致：{len(score_list)} != {len(label_list)}"
        )
    out_scores: list[float] = []
    out_labels: list[int] = []
    for index, (score, label) in enumerate(zip(score_list, label_list)):
        out_scores.append(_as_score(score, f"{name}.scores[{index}]"))
        if isinstance(label, bool) or not isinstance(label, Integral):
            raise ValueError(
                f"{name}.labels[{index}] 只能是整数 0（负例）或 1（正例）；"
                f"ignore 必须由调用方先剔除，实际为 {label!r}"
            )
        value = int(label)
        if value not in (0, 1):
            raise ValueError(
                f"{name}.labels[{index}] 只能是 0（负例）或 1（正例）；"
                f"ignore 必须由调用方先剔除，实际为 {label!r}"
            )
        out_labels.append(value)
    return out_scores, out_labels


def _split_labels(
    scores: Sequence[float], labels: Sequence[int]
) -> tuple[list[float], list[float]]:
    positive = [score for score, label in zip(scores, labels) if label == 1]
    negative = [score for score, label in zip(scores, labels) if label == 0]
    return positive, negative


def _roc_auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney AUC with average-rank (0.5) tie handling."""
    combined = [(score, 1) for score in positive_scores] + [(score, 0) for score in negative_scores]
    combined.sort(key=lambda item: item[0])
    positive_count = len(positive_scores)
    negative_count = len(negative_scores)
    rank_sum = Fraction(0)
    cursor = 0
    while cursor < len(combined):
        end = cursor
        while end + 1 < len(combined) and combined[end + 1][0] == combined[cursor][0]:
            end += 1
        # 1-based average rank for equal scores.
        average_rank = Fraction((cursor + 1) + (end + 1), 2)
        positives_in_group = sum(label for _score, label in combined[cursor : end + 1])
        rank_sum += positives_in_group * average_rank
        cursor = end + 1
    auc = (rank_sum - Fraction(positive_count * (positive_count + 1), 2)) / (
        positive_count * negative_count
    )
    return float(auc)


def _choose_threshold(
    calibration_positive: Sequence[float],
    calibration_negative: Sequence[float],
    target_far: float,
) -> dict[str, Any]:
    """Select a cutoff on calibration data only (FAR <= target, max TAR).

    Candidate cutoffs are the unique calibration scores plus the JSON-safe
    reject-all sentinel.  ``score >= cutoff`` predicts positive.  Ties on
    calibration TAR/FAR are broken by preferring the higher cutoff
    (reject-all above every finite score); calibration fractions are compared
    exactly with :class:`fractions.Fraction`.
    """
    positive_count = len(calibration_positive)
    negative_count = len(calibration_negative)
    unique_scores = sorted(set(calibration_positive) | set(calibration_negative))
    # Treat the configured target as its decimal value (0.3 means 3/10), so an
    # empirical FAR of exactly 3/10 satisfies the target instead of losing to
    # the binary float representation of 0.3.
    target_far_fraction = Fraction(str(target_far))
    candidates: list[tuple[Fraction, Fraction, float, str, Optional[float]]] = []
    for cutoff in reversed(unique_scores):
        true_positive = sum(1 for score in calibration_positive if score >= cutoff)
        false_positive = sum(1 for score in calibration_negative if score >= cutoff)
        tar = Fraction(true_positive, positive_count)
        far = Fraction(false_positive, negative_count)
        if far <= target_far_fraction:
            candidates.append((tar, far, cutoff, "score", cutoff))
    # Reject-all: no sample reaches the cutoff; JSON-safe {"kind": "reject_all"}.
    candidates.append((Fraction(0), Fraction(0), float("inf"), "reject_all", None))
    best_tar, best_far, _order, kind, score = max(
        candidates, key=lambda item: (item[0], -item[1], item[2])
    )
    return {
        "kind": kind,
        "score": score,
        "rule": "score>=threshold",
        "selected_on": "calibration",
        "calibration_tar": float(best_tar),
        "calibration_far": float(best_far),
        "score_cutoff_count": len(unique_scores),
        "candidate_count": len(unique_scores) + 1,
        "reject_all_sentinel": True,
    }


def verification_metrics(
    scores: Sequence[Real],
    labels: Sequence[int],
    *,
    calibration_scores: Optional[Sequence[Real]] = None,
    calibration_labels: Optional[Sequence[int]] = None,
    far: Optional[Real] = None,
    eval_source: Optional[str] = None,
    calibration_source: Optional[str] = None,
) -> dict[str, Any]:
    """Compute verification ROC-AUC and calibrated TAR at a specified FAR.

    Args:
        scores: Evaluation pair scores (cosine similarity).
        labels: Evaluation pair labels: ``1`` positive, ``0`` negative.
            Ignored pairs must already be removed; any other label value
            (including ``-1``/``2``) is rejected instead of treated as negative.
        calibration_scores / calibration_labels: Optional independent
            calibration pairs with the same 0/1 label contract.  Must be
            provided together.  They should come from a held-out calibration
            set, never from the evaluation/test set.
        far: Optional target false-positive rate in ``[0, 1]``.  TAR@FAR is
            computed only when ``far``, calibration pairs (both classes) and
            evaluation pairs (both classes) are present.
        eval_source / calibration_source: Caller-supplied provenance labels
            (for example split/file/digest descriptions), reported verbatim.

    Returns:
        JSON-safe mapping with ``metrics`` (``roc_auc``; ``tar@far`` when
        computable), ``incomputable`` reasons for omitted keys, both sets of
        ``counts``/``denominators``, ``threshold`` (``{"kind": "score",
        "score": float}`` or ``{"kind": "reject_all", "score": None}``; only
        when TAR@FAR is computable), ``resolution`` and ``sources``.

        ROC-AUC uses all positive×negative pairs with tied scores credited 0.5.
        Missing positive or negative pairs omit the numeric metric and record
        a reason with the pair counts; no NaN/fake 0 is emitted.  The threshold
        is selected only on calibration pairs (FAR <= target, maximize TAR,
        exact tie-break); evaluation scores only apply the frozen cutoff.
    """
    eval_score_list, eval_label_list = _validate_verification_inputs(scores, labels, name="eval")
    has_cal_scores = calibration_scores is not None
    has_cal_labels = calibration_labels is not None
    if has_cal_scores != has_cal_labels:
        raise ValueError("calibration_scores 与 calibration_labels 必须同时提供或同时省略")
    calibration: Optional[tuple[list[float], list[int]]] = None
    if has_cal_scores:
        calibration = _validate_verification_inputs(
            calibration_scores, calibration_labels, name="calibration"
        )
    far_target: Optional[float] = None
    if far is not None:
        far_target = _as_score(far, "far")
        if far_target < 0.0 or far_target > 1.0:
            raise ValueError(f"far 必须在 [0, 1] 内，实际为 {far!r}")

    eval_positive, eval_negative = _split_labels(eval_score_list, eval_label_list)
    eval_p, eval_n = len(eval_positive), len(eval_negative)
    if calibration is not None:
        cal_positive_all, cal_negative_all = _split_labels(*calibration)
        cal_p, cal_n = len(cal_positive_all), len(cal_negative_all)
    else:
        cal_positive_all, cal_negative_all = [], []
        cal_p, cal_n = 0, 0

    metrics: dict[str, float] = {}
    incomputable: dict[str, str] = {}

    if eval_p == 0 and eval_n == 0:
        incomputable["roc_auc"] = "no positive or negative pairs"
    elif eval_p == 0:
        incomputable["roc_auc"] = "no positive pairs"
    elif eval_n == 0:
        incomputable["roc_auc"] = "no negative pairs"
    else:
        metrics["roc_auc"] = _roc_auc(eval_positive, eval_negative)

    threshold_payload: Optional[dict[str, Any]] = None
    if far_target is None:
        incomputable["tar@far"] = "far target not provided"
    elif calibration is None:
        incomputable["tar@far"] = "calibration data not provided"
    elif cal_p == 0 and cal_n == 0:
        incomputable["tar@far"] = "no calibration positive or negative pairs"
    elif cal_p == 0:
        incomputable["tar@far"] = "no calibration positive pairs"
    elif cal_n == 0:
        incomputable["tar@far"] = "no calibration negative pairs"
    elif eval_p == 0 and eval_n == 0:
        incomputable["tar@far"] = "no positive or negative pairs"
    elif eval_p == 0:
        incomputable["tar@far"] = "no positive pairs"
    elif eval_n == 0:
        incomputable["tar@far"] = "no negative pairs"
    else:
        selection = _choose_threshold(cal_positive_all, cal_negative_all, far_target)
        if selection["kind"] == "score":
            cutoff = float(selection["score"])
            eval_true_positive = sum(1 for score in eval_positive if score >= cutoff)
            eval_false_positive = sum(1 for score in eval_negative if score >= cutoff)
        else:
            eval_true_positive = 0
            eval_false_positive = 0
        eval_tar = eval_true_positive / eval_p
        eval_far = eval_false_positive / eval_n
        metrics["tar@far"] = eval_tar
        threshold_payload = {
            **selection,
            "calibration": {
                "positive": cal_p,
                "negative": cal_n,
                "tar": selection["calibration_tar"],
                "far": selection["calibration_far"],
            },
            "eval": {
                "positive": eval_p,
                "negative": eval_n,
                "tar": eval_tar,
                "far": eval_far,
                "predicted_positive": eval_true_positive + eval_false_positive,
            },
        }

    calibration_counts = (
        {"positive": cal_p, "negative": cal_n, "total": cal_p + cal_n}
        if calibration is not None
        else None
    )
    calibration_denominators = (
        {"tar": cal_p, "far": cal_n, "pairs": cal_p * cal_n} if calibration is not None else None
    )
    return {
        "metrics": metrics,
        "incomputable": incomputable,
        "counts": {
            "eval": {"positive": eval_p, "negative": eval_n, "total": eval_p + eval_n},
            "calibration": calibration_counts,
        },
        "denominators": {
            "eval": {"roc_auc_pairs": eval_p * eval_n, "tar": eval_p, "far": eval_n},
            "calibration": calibration_denominators,
        },
        "far_target": far_target,
        "threshold": threshold_payload,
        "resolution": {
            "pair_unit": "unordered_positive_negative_pair",
            "threshold_rule": "score>=threshold",
            "eval_pair_count": eval_p + eval_n,
            "calibration_pair_count": cal_p + cal_n,
            "score_cutoff_count": (
                (threshold_payload or {}).get("score_cutoff_count", 0) if threshold_payload else 0
            ),
            "reject_all_sentinel": True,
        },
        "sources": {"eval": eval_source, "calibration": calibration_source},
    }
