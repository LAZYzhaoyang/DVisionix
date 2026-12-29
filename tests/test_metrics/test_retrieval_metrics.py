# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 内部检索/验证/ReID 指标内核的手算、分母、并列、排除与校准测试。
"""S1-R internal metric kernel tests.

The module under test is an internal seam (not registered in ``METRICS`` and
not re-exported by ``dvisionix.metrics``).  Tests hand-check the approved
anchors and guard deterministic tie/exclusion/denominator/calibration behavior.
"""

import json
import random

import pytest

from dvisionix.metrics import retrieval as metrics

pytestmark = pytest.mark.unit


def _assert_json_safe(payload):
    """All DTO values must be finite and strict-JSON serializable."""
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)
    assert "NaN" not in text
    assert "Infinity" not in text


def _permuted(values, order):
    return [values[index] for index in order]


# ---------------------------------------------------------------------------
# rank_gallery
# ---------------------------------------------------------------------------


def test_rank_gallery_stable_tie_break_and_input_order_invariance():
    gallery = ["g_b", "g_a", "g_c", "g_d"]
    scores = {"g_b": 0.5, "g_a": 0.5, "g_c": 0.1, "g_d": 0.5}
    result = metrics.rank_gallery(gallery, scores)

    # Equal scores sort by sample_id ascending; distinct scores descending.
    assert result["sample_ids"] == ["g_a", "g_b", "g_d", "g_c"]
    assert result["scores"] == [0.5, 0.5, 0.5, 0.1]
    assert result["gallery_count"] == 4
    assert result["candidate_count"] == 4
    assert result["excluded_count"] == 0
    assert result["excluded_ids"] == []
    assert result["unknown_excluded_ids"] == []
    assert result["self_excluded"] is False
    assert result["tie_group_count"] == 1
    _assert_json_safe(result)

    # Any permutation of gallery IDs and score mapping insertion order is identical.
    for order in ([3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]):
        shuffled_ids = _permuted(gallery, order)
        shuffled_scores = {gallery[index]: scores[gallery[index]] for index in order}
        assert metrics.rank_gallery(shuffled_ids, shuffled_scores) == result


def test_rank_gallery_excludes_self_and_ignored_but_retains_negatives():
    gallery = ["q", "g_pos", "g_neg", "g_ignored"]
    scores = {"q": 1.0, "g_pos": 0.8, "g_neg": 0.7, "g_ignored": 0.9}
    result = metrics.rank_gallery(gallery, scores, exclude_ids=["g_ignored", "ghost"], self_id="q")

    # Ignored pair is absent entirely; self is absent; negative candidate remains.
    assert result["sample_ids"] == ["g_pos", "g_neg"]
    assert result["scores"] == [0.8, 0.7]
    assert result["candidate_count"] == 2
    assert result["excluded_count"] == 2
    assert result["excluded_ids"] == ["g_ignored", "q"]
    assert result["unknown_excluded_ids"] == ["ghost"]
    assert result["self_excluded"] is True
    assert result["gallery_count"] == 4

    # A self ID not present in the gallery is not reported as an exclusion error.
    no_self = metrics.rank_gallery(gallery, scores, self_id="not_in_gallery")
    assert no_self["self_excluded"] is False
    assert "not_in_gallery" not in no_self["excluded_ids"]
    assert no_self["unknown_excluded_ids"] == []
    assert no_self["candidate_count"] == 4


def test_rank_gallery_duplicate_content_distinct_ids_are_retained():
    gallery = ["dup_1", "dup_2", "neg"]
    scores = {"dup_1": 1.0, "dup_2": 1.0, "neg": 0.2}
    result = metrics.rank_gallery(gallery, scores)

    # Identical content/score with distinct IDs is not deduplicated; tie by ID.
    assert result["sample_ids"] == ["dup_1", "dup_2", "neg"]
    assert result["candidate_count"] == 3
    assert result["tie_group_count"] == 1


def test_rank_gallery_empty_and_unknown_exclude_inputs():
    result = metrics.rank_gallery([], {})
    assert result["sample_ids"] == []
    assert result["scores"] == []
    assert result["gallery_count"] == 0
    assert result["candidate_count"] == 0
    assert result["tie_group_count"] == 0

    dropped = metrics.rank_gallery(["a"], {"a": 0.1}, exclude_ids=["a", "a"])
    assert dropped["sample_ids"] == []
    assert dropped["excluded_ids"] == ["a"]
    assert dropped["excluded_count"] == 1


@pytest.mark.parametrize(
    "gallery,scores,match",
    [
        (["a", "a"], {"a": 0.1}, "重复 ID"),
        (["a", "b"], {"a": 0.1}, "缺少"),
        (["a"], {"a": 0.1, "b": 0.2}, "多余"),
        (["a"], {"a": float("nan")}, "有限实数"),
        (["a"], {"a": float("inf")}, "有限实数"),
        (["a"], {"a": True}, "有限实数"),
        ([""], {"": 0.1}, "非空字符串"),
        (["a"], {1: 0.1}, "键必须是非空字符串"),
    ],
)
def test_rank_gallery_rejects_invalid_inputs(gallery, scores, match):
    with pytest.raises(ValueError, match=match):
        metrics.rank_gallery(gallery, scores)


def test_rank_gallery_rejects_invalid_exclude_and_self_values():
    with pytest.raises(ValueError, match="exclude_ids"):
        metrics.rank_gallery(["a"], {"a": 0.1}, exclude_ids="a")
    with pytest.raises(ValueError, match="self_id"):
        metrics.rank_gallery(["a"], {"a": 0.1}, self_id="")


# ---------------------------------------------------------------------------
# ranking_metrics
# ---------------------------------------------------------------------------


def test_hand_calculated_relevance_0110_anchor():
    # After self/ignore exclusion, relevance is [0, 1, 1, 0].
    rankings = {"q": ["g1", "g2", "g3", "g4"]}
    positives = {"q": {"g2", "g3"}}
    result = metrics.ranking_metrics(
        rankings,
        positives,
        computable_queries=["q"],
        recall_at=[1, 2],
    )

    retrieval = result["retrieval"]
    assert retrieval["metrics"]["recall@1"] == 0.0
    assert retrieval["metrics"]["recall@2"] == 1.0
    assert retrieval["metrics"]["mAP"] == 7 / 12
    assert retrieval["denominators"] == {"recall": 1, "mAP": 1}
    assert retrieval["incomputable"] == {}

    reid = result["reid"]
    assert reid["metrics"]["cmc@1"] == 0.0
    assert reid["metrics"]["cmc@2"] == 1.0
    assert reid["metrics"]["mAP"] == 7 / 12
    assert reid["denominators"] == {"cmc": 1, "mAP": 1}
    assert reid["incomputable"] == {}

    assert result["counts"]["query_count"] == 1
    assert result["counts"]["computable_query_count"] == 1
    assert result["counts"]["positive_query_count"] == 1
    assert result["ids"] == {
        "declared": ["q"],
        "computable": ["q"],
        "uncomputable": [],
        "positive": ["q"],
        "no_positive": [],
    }
    _assert_json_safe(result)


def test_recall_and_cmc_denominators_differ_with_no_positive_query():
    rankings = {
        "q_hit": ["p", "n"],
        "q_no_positive": ["n1", "n2"],
    }
    positives = {"q_hit": {"p"}, "q_no_positive": set()}
    result = metrics.ranking_metrics(
        rankings,
        positives,
        computable_queries=["q_hit", "q_no_positive"],
        query_ids=["q_hit", "q_no_positive", "q_uncomputable"],
        recall_at=[1],
    )

    # Recall keeps the computable no-positive query (miss) in its denominator.
    assert result["retrieval"]["metrics"]["recall@1"] == 0.5
    assert result["retrieval"]["denominators"] == {"recall": 2, "mAP": 1}
    # CMC/mAP only use positive queries.
    assert result["reid"]["metrics"]["cmc@1"] == 1.0
    assert result["reid"]["metrics"]["mAP"] == 1.0
    assert result["reid"]["denominators"] == {"cmc": 1, "mAP": 1}

    assert result["counts"] == {
        "query_count": 3,
        "computable_query_count": 2,
        "uncomputable_query_count": 1,
        "positive_query_count": 1,
        "no_positive_query_count": 1,
        "ranking_entry_count": 4,
        "positive_entry_count": 1,
    }
    assert result["ids"] == {
        "declared": ["q_hit", "q_no_positive", "q_uncomputable"],
        "computable": ["q_hit", "q_no_positive"],
        "uncomputable": ["q_uncomputable"],
        "positive": ["q_hit"],
        "no_positive": ["q_no_positive"],
    }

    # No-positive query contributes only to Recall (0 hit), not to CMC/mAP.
    assert result["retrieval"]["metrics"]["recall@1"] < result["reid"]["metrics"]["cmc@1"]


def test_all_no_positive_recall_is_zero_but_map_and_cmc_are_incomputable():
    result = metrics.ranking_metrics(
        {"q1": ["n1"], "q2": []},
        {"q1": set(), "q2": set()},
        computable_queries=["q1", "q2"],
        recall_at=[1, 3],
    )

    assert result["retrieval"]["metrics"] == {"recall@1": 0.0, "recall@3": 0.0}
    assert result["retrieval"]["incomputable"] == {"mAP": "no positive queries"}
    assert result["retrieval"]["denominators"] == {"recall": 2, "mAP": 0}
    assert result["reid"]["metrics"] == {}
    assert result["reid"]["incomputable"] == {
        "cmc@1": "no positive queries",
        "cmc@3": "no positive queries",
        "mAP": "no positive queries",
    }
    assert result["reid"]["denominators"] == {"cmc": 0, "mAP": 0}
    assert result["counts"]["no_positive_query_count"] == 2
    _assert_json_safe(result)


def test_no_computable_queries_preserves_declared_uncomputable_counts():
    result = metrics.ranking_metrics(
        {},
        {},
        computable_queries=[],
        query_ids=["u2", "u1"],
        recall_at=[1, 2],
    )

    assert result["retrieval"]["metrics"] == {}
    assert result["retrieval"]["incomputable"] == {
        "recall@1": "no computable queries",
        "recall@2": "no computable queries",
        "mAP": "no computable queries",
    }
    assert result["retrieval"]["denominators"] == {"recall": 0, "mAP": 0}
    assert result["reid"]["metrics"] == {}
    assert result["reid"]["incomputable"] == {
        "cmc@1": "no computable queries",
        "cmc@2": "no computable queries",
        "mAP": "no computable queries",
    }
    assert result["counts"] == {
        "query_count": 2,
        "computable_query_count": 0,
        "uncomputable_query_count": 2,
        "positive_query_count": 0,
        "no_positive_query_count": 0,
        "ranking_entry_count": 0,
        "positive_entry_count": 0,
    }
    assert result["ids"] == {
        "declared": ["u1", "u2"],
        "computable": [],
        "uncomputable": ["u1", "u2"],
        "positive": [],
        "no_positive": [],
    }
    _assert_json_safe(result)


def test_ranking_metrics_ignore_exclusion_changes_ranking_but_not_positive_identity():
    # Ignored high-score candidate must be removed before ranking: it is neither
    # a ranked negative nor a denominator entry.
    gallery = ["q", "ignored", "pos", "neg"]
    scores = {"q": 1.0, "ignored": 0.99, "pos": 0.8, "neg": 0.7}
    ranked_without_ignore = metrics.rank_gallery(
        gallery, scores, exclude_ids=["ignored"], self_id="q"
    )
    ranked_with_ignore = metrics.rank_gallery(gallery, scores, self_id="q")

    assert ranked_without_ignore["sample_ids"] == ["pos", "neg"]
    assert ranked_with_ignore["sample_ids"] == ["ignored", "pos", "neg"]

    without_ignore = metrics.ranking_metrics(
        {"q": ranked_without_ignore["sample_ids"]},
        {"q": {"pos"}},
        computable_queries=["q"],
        recall_at=[1],
    )
    with_ignore = metrics.ranking_metrics(
        {"q": ranked_with_ignore["sample_ids"]},
        {"q": {"pos"}},
        computable_queries=["q"],
        recall_at=[1],
    )
    assert without_ignore["retrieval"]["metrics"]["recall@1"] == 1.0
    assert with_ignore["retrieval"]["metrics"]["recall@1"] == 0.0
    assert without_ignore["counts"]["ranking_entry_count"] == 2
    assert with_ignore["counts"]["ranking_entry_count"] == 3

    # A negative (non-ignored) candidate is ranked and still affects Recall.
    high_negative = metrics.ranking_metrics(
        {"q": ["neg", "pos"]}, {"q": {"pos"}}, computable_queries=["q"], recall_at=[1]
    )
    assert high_negative["retrieval"]["metrics"]["recall@1"] == 0.0
    assert high_negative["retrieval"]["metrics"]["mAP"] == pytest.approx(0.5)


def test_duplicate_ids_in_ranking_are_counted_separately():
    rankings = {"q": ["dup_1", "dup_2", "neg"]}
    positives = {"q": {"dup_2"}}
    result = metrics.ranking_metrics(
        rankings, positives, computable_queries=["q"], recall_at=[1, 2]
    )

    assert result["retrieval"]["metrics"]["recall@1"] == 0.0
    assert result["retrieval"]["metrics"]["recall@2"] == 1.0
    assert result["retrieval"]["metrics"]["mAP"] == pytest.approx(0.5)
    assert result["counts"]["ranking_entry_count"] == 3

    both_positive = metrics.ranking_metrics(
        rankings, {"q": {"dup_1", "dup_2"}}, computable_queries=["q"], recall_at=[1]
    )
    assert both_positive["retrieval"]["metrics"]["recall@1"] == 1.0
    # AP = (1/1 + 2/2) / 2 = 1.0; duplicate IDs are not coalesced.
    assert both_positive["retrieval"]["metrics"]["mAP"] == pytest.approx(1.0)


def test_ranking_metrics_reorder_and_chunk_invariance():
    gallery = ["p1", "p2", "n1", "n2", "ign", "q_self"]
    scores_by_query = {
        "q1": {"p1": 0.9, "p2": 0.7, "n1": 0.8, "n2": 0.1, "ign": 0.99, "q_self": 1.0},
        "q2": {"p1": 0.4, "p2": 0.3, "n1": 0.8, "n2": 0.7, "ign": 0.6, "q_self": 0.2},
        "q3": {"p1": 0.1, "p2": 0.2, "n1": 0.3, "n2": 0.4, "ign": 0.5, "q_self": 0.6},
        "q4": {"p1": 0.5, "p2": 0.6, "n1": 0.7, "n2": 0.8, "ign": 0.9, "q_self": 0.1},
    }
    positives_by_query = {"q1": {"p1"}, "q2": {"p2"}, "q3": set(), "q4": {"p1", "p2"}}
    self_by_query = {"q1": "q_self", "q2": "q_self", "q3": "q_self", "q4": "q_self"}
    exclude = ["ign"]

    def _rank(order):
        rankings = {}
        positives = {}
        for query in order:
            ranked = metrics.rank_gallery(
                gallery,
                scores_by_query[query],
                exclude_ids=exclude,
                self_id=self_by_query[query],
            )
            rankings[query] = ranked["sample_ids"]
            candidates = set(ranked["sample_ids"])
            positives[query] = positives_by_query[query] & candidates
        return rankings, positives

    baseline_rankings, baseline_positives = _rank(["q1", "q2", "q3", "q4"])
    baseline = metrics.ranking_metrics(
        baseline_rankings,
        baseline_positives,
        computable_queries=["q1", "q2", "q3", "q4"],
        recall_at=[1, 2],
    )

    # Reordered mapping insertion order / positives iteration / K order.
    reordered_positives = {
        query: list(reversed(sorted(values)))
        for query, values in reversed(list(baseline_positives.items()))
    }
    reordered = metrics.ranking_metrics(
        dict(reversed(list(baseline_rankings.items()))),
        reordered_positives,
        computable_queries=["q4", "q1", "q3", "q2"],
        query_ids=["q4", "q3", "q2", "q1"],
        recall_at=[2, 1],
    )
    assert reordered == baseline

    # Different chunking/order when accumulating per-query rankings gives same DTO.
    chunks = [["q3", "q1"], ["q4"], ["q2"]]
    chunk_rankings = {}
    chunk_positives = {}
    for chunk in chunks:
        r, p = _rank(chunk)
        chunk_rankings.update(r)
        chunk_positives.update(p)
    chunked = metrics.ranking_metrics(
        chunk_rankings,
        chunk_positives,
        computable_queries=["q1", "q2", "q3", "q4"],
        query_ids=["q1", "q2", "q3", "q4"],
        recall_at=[1, 2],
    )
    assert chunked == baseline
    _assert_json_safe(baseline)


@pytest.mark.parametrize(
    "rankings,positives,kwargs,match",
    [
        (
            {"q": ["a", "a"]},
            {"q": set()},
            {"computable_queries": ["q"], "recall_at": [1]},
            "重复 ID",
        ),
        (
            {"q": ["a"]},
            {"q": ["a", "a"]},
            {"computable_queries": ["q"], "recall_at": [1]},
            "重复 ID",
        ),
        (
            {"q": ["a"]},
            {"q": {"missing"}},
            {"computable_queries": ["q"], "recall_at": [1]},
            "不在其排名中",
        ),
        (
            {"q": ["a"]},
            {"q": set()},
            {"computable_queries": ["q"], "recall_at": [0]},
            "正整数",
        ),
        (
            {"q": ["a"]},
            {"q": set()},
            {"computable_queries": ["q"], "recall_at": [1, 1]},
            "不允许重复",
        ),
        (
            {"q": ["a"]},
            {"q": set()},
            {"computable_queries": ["q"], "query_ids": ["other"], "recall_at": [1]},
            "必须包含于 query_ids",
        ),
        (
            {"q": ["a"]},
            {"q": set()},
            {"computable_queries": ["q", "r"], "recall_at": [1]},
            "rankings 键",
        ),
        (
            {"q": ["a"]},
            {"q": set()},
            {"computable_queries": ["q"], "query_ids": ["q", "q"], "recall_at": [1]},
            "重复 ID",
        ),
    ],
)
def test_ranking_metrics_rejects_inconsistent_ids(rankings, positives, kwargs, match):
    with pytest.raises(ValueError, match=match):
        metrics.ranking_metrics(rankings, positives, **kwargs)


# ---------------------------------------------------------------------------
# verification_metrics
# ---------------------------------------------------------------------------


def test_verification_roc_auc_hand_calculated_with_ties():
    # Pairs: 0.9>0.8, 0.9>0.1, 0.4<0.8, 0.4>0.1 => 3/4 = 0.75.
    result = metrics.verification_metrics(
        [0.9, 0.4, 0.8, 0.1],
        [1, 1, 0, 0],
        eval_source="eval:test",
    )
    assert result["metrics"] == {"roc_auc": 0.75}
    assert result["denominators"]["eval"] == {"roc_auc_pairs": 4, "tar": 2, "far": 2}
    assert result["counts"]["eval"] == {"positive": 2, "negative": 2, "total": 4}
    assert result["sources"] == {"eval": "eval:test", "calibration": None}
    _assert_json_safe(result)

    # Ties get 0.5 credit.
    tie = metrics.verification_metrics([0.5, 0.5], [1, 0])
    assert tie["metrics"]["roc_auc"] == 0.5

    # One tie pair plus three wins: (0.5 + 1 + 1 + 1) / 4 = 0.875.
    mixed = metrics.verification_metrics([0.5, 0.9, 0.5, 0.1], [1, 1, 0, 0])
    assert mixed["metrics"]["roc_auc"] == 0.875

    # Order of pairs does not matter for the tie-aware AUC.
    assert metrics.verification_metrics([0.1, 0.5, 0.9, 0.5], [0, 1, 1, 0]) == mixed


def test_verification_missing_positive_or_negative_is_incomputable():
    only_negative = metrics.verification_metrics([0.9, 0.8], [0, 0])
    assert only_negative["metrics"] == {}
    assert only_negative["incomputable"]["roc_auc"] == "no positive pairs"
    assert only_negative["incomputable"]["tar@far"] == "far target not provided"
    assert only_negative["denominators"]["eval"]["roc_auc_pairs"] == 0
    _assert_json_safe(only_negative)

    only_positive = metrics.verification_metrics([0.9, 0.8], [1, 1])
    assert only_positive["metrics"] == {}
    assert only_positive["incomputable"]["roc_auc"] == "no negative pairs"

    empty = metrics.verification_metrics([], [])
    assert empty["metrics"] == {}
    assert empty["incomputable"]["roc_auc"] == "no positive or negative pairs"
    assert empty["incomputable"]["tar@far"] == "far target not provided"


def test_verification_tar_at_far_calibrated_boundary_inclusive():
    # Calibration: pos [0.6, 0.5], neg [0.5, 0.4], target FAR 0.5.
    # Cutoff 0.6: TAR 0.5, FAR 0.0; cutoff 0.5: TAR 1.0, FAR 0.5 (valid);
    # cutoff 0.4: TAR 1.0, FAR 1.0 (invalid). Best = cutoff 0.5.
    result = metrics.verification_metrics(
        [0.5, 0.5, 0.2],
        [1, 0, 0],
        calibration_scores=[0.6, 0.5, 0.5, 0.4],
        calibration_labels=[1, 1, 0, 0],
        far=0.5,
        eval_source="eval:test",
        calibration_source="cal:train",
    )

    # Eval pos 0.5 ties neg 0.5, and beats neg 0.2 => AUC = (0.5 + 1) / 2 = 0.75.
    assert result["metrics"] == {"roc_auc": pytest.approx(0.75), "tar@far": 1.0}
    threshold = result["threshold"]
    assert threshold["kind"] == "score"
    assert threshold["score"] == 0.5
    assert threshold["rule"] == "score>=threshold"
    assert threshold["selected_on"] == "calibration"
    assert threshold["calibration"] == {"positive": 2, "negative": 2, "tar": 1.0, "far": 0.5}
    # Eval positives/negatives exactly at 0.5 count as predicted positive (>=).
    assert threshold["eval"] == {
        "positive": 1,
        "negative": 2,
        "tar": 1.0,
        "far": 0.5,
        "predicted_positive": 2,
    }
    assert result["denominators"] == {
        "eval": {"roc_auc_pairs": 2, "tar": 1, "far": 2},
        "calibration": {"tar": 2, "far": 2, "pairs": 4},
    }
    assert result["counts"]["calibration"] == {"positive": 2, "negative": 2, "total": 4}
    assert result["sources"] == {"eval": "eval:test", "calibration": "cal:train"}
    assert result["far_target"] == 0.5
    assert result["resolution"]["score_cutoff_count"] == 3
    assert result["resolution"]["calibration_pair_count"] == 4
    assert result["resolution"]["eval_pair_count"] == 3
    _assert_json_safe(result)


def test_verification_reject_all_sentinel_is_json_safe():
    # Calibration pos 0.1 is always below negative 0.9; target FAR 0.0 cannot
    # accept any positive prediction.  Reject-all wins the deterministic tie.
    result = metrics.verification_metrics(
        [0.2, 0.8],
        [1, 0],
        calibration_scores=[0.1, 0.9],
        calibration_labels=[1, 0],
        far=0.0,
    )

    threshold = result["threshold"]
    assert threshold["kind"] == "reject_all"
    assert threshold["score"] is None
    assert threshold["calibration"] == {"positive": 1, "negative": 1, "tar": 0.0, "far": 0.0}
    assert threshold["eval"] == {
        "positive": 1,
        "negative": 1,
        "tar": 0.0,
        "far": 0.0,
        "predicted_positive": 0,
    }
    assert result["metrics"]["tar@far"] == 0.0
    assert result["resolution"]["reject_all_sentinel"] is True
    _assert_json_safe(result)

    # Target FAR 1.0 accepts the lowest finite cutoff (all calibration positive).
    all_positive = metrics.verification_metrics(
        [0.2, 0.8],
        [1, 0],
        calibration_scores=[0.1, 0.9],
        calibration_labels=[1, 0],
        far=1.0,
    )
    assert all_positive["threshold"]["kind"] == "score"
    assert all_positive["threshold"]["score"] == 0.1
    assert all_positive["metrics"]["tar@far"] == 1.0
    assert all_positive["threshold"]["eval"]["far"] == 1.0


def test_verification_far_target_decimal_boundary_is_inclusive():
    # Calibration: positives [0.95, 0.6], negatives [0.8, 0.7, 0.6, 0.5, 0.4,
    # 0.3, 0.2, 0.1, 0.05, 0.01].  Cutoff 0.6 gives TAR 1.0 and FAR 3/10,
    # exactly the decimal target 0.3; cutoff 0.7 gives TAR 0.5 / FAR 0.2.
    result = metrics.verification_metrics(
        [0.6, 0.6, 0.1],
        [1, 0, 0],
        calibration_scores=[0.95, 0.6, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01],
        calibration_labels=[1, 1] + [0] * 10,
        far=0.3,
    )
    threshold = result["threshold"]
    assert threshold["kind"] == "score"
    assert threshold["score"] == 0.6
    assert threshold["calibration"] == {"positive": 2, "negative": 10, "tar": 1.0, "far": 0.3}
    assert threshold["eval"] == {
        "positive": 1,
        "negative": 2,
        "tar": 1.0,
        "far": 0.5,
        "predicted_positive": 2,
    }


def test_verification_threshold_is_selected_on_calibration_only():
    calibration = {
        "calibration_scores": [0.8, 0.5, 0.4],
        "calibration_labels": [1, 0, 0],
        "far": 0.5,
    }
    # Calibration: cutoff 0.8 -> TAR 1, FAR 0; cutoff 0.5 -> TAR 1, FAR 0.5;
    # cutoff 0.4 -> FAR 1.0 invalid. Tie TAR/FAR picks highest cutoff 0.8.
    eval_a = metrics.verification_metrics([0.9, 0.1], [1, 0], **calibration)
    eval_b = metrics.verification_metrics([0.2, 0.8], [1, 0], **calibration)
    assert eval_a["threshold"]["kind"] == "score"
    assert eval_a["threshold"]["score"] == 0.8
    assert eval_b["threshold"]["score"] == 0.8
    assert eval_a["threshold"]["eval"]["tar"] == 1.0
    assert eval_a["threshold"]["eval"]["far"] == 0.0
    assert eval_b["threshold"]["eval"]["tar"] == 0.0
    assert eval_b["threshold"]["eval"]["far"] == 1.0
    assert eval_a["threshold"]["calibration"] == eval_b["threshold"]["calibration"]


def test_verification_without_calibration_or_far_never_uses_eval_thresholds():
    no_calibration = metrics.verification_metrics([0.9, 0.1], [1, 0], far=0.1)
    assert no_calibration["threshold"] is None
    assert no_calibration["metrics"] == {"roc_auc": 1.0}
    assert no_calibration["incomputable"]["tar@far"] == "calibration data not provided"
    assert no_calibration["counts"]["calibration"] is None
    assert no_calibration["denominators"]["calibration"] is None
    assert no_calibration["resolution"]["calibration_pair_count"] == 0

    no_far = metrics.verification_metrics(
        [0.9, 0.1],
        [1, 0],
        calibration_scores=[0.8, 0.2],
        calibration_labels=[1, 0],
    )
    assert no_far["threshold"] is None
    assert no_far["metrics"] == {"roc_auc": 1.0}
    assert no_far["incomputable"]["tar@far"] == "far target not provided"
    assert no_far["counts"]["calibration"] == {"positive": 1, "negative": 1, "total": 2}
    assert no_far["denominators"]["calibration"] == {"tar": 1, "far": 1, "pairs": 1}


def test_verification_calibration_needs_both_classes():
    no_neg = metrics.verification_metrics(
        [0.9, 0.1],
        [1, 0],
        calibration_scores=[0.8, 0.7],
        calibration_labels=[1, 1],
        far=0.2,
    )
    assert no_neg["threshold"] is None
    assert no_neg["incomputable"]["tar@far"] == "no calibration negative pairs"
    assert no_neg["metrics"] == {"roc_auc": 1.0}

    no_pos = metrics.verification_metrics(
        [0.9, 0.1],
        [1, 0],
        calibration_scores=[0.3, 0.2],
        calibration_labels=[0, 0],
        far=0.2,
    )
    assert no_pos["incomputable"]["tar@far"] == "no calibration positive pairs"


def test_verification_rejects_ignore_and_invalid_inputs():
    with pytest.raises(ValueError, match="ignore 必须由调用方先剔除"):
        metrics.verification_metrics([0.9, 0.8, 0.7], [1, 0, -1])
    with pytest.raises(ValueError, match="ignore 必须由调用方先剔除"):
        metrics.verification_metrics([0.9, 0.8], [1, 2])
    with pytest.raises(ValueError, match="只能是整数 0"):
        metrics.verification_metrics([0.9], [True])
    with pytest.raises(ValueError, match="长度不一致"):
        metrics.verification_metrics([0.9], [1, 0])
    with pytest.raises(ValueError, match="有限实数"):
        metrics.verification_metrics([float("nan")], [1])
    with pytest.raises(ValueError, match="同时提供"):
        metrics.verification_metrics(
            [0.9], [1], calibration_scores=[0.5], calibration_labels=None, far=0.1
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        metrics.verification_metrics([0.9], [1], far=1.5)

    # After the caller removes ignored pairs, they are absent from counts/denominators.
    filtered = metrics.verification_metrics([0.9, 0.8], [1, 0])
    assert filtered["counts"]["eval"] == {"positive": 1, "negative": 1, "total": 2}
    assert filtered["denominators"]["eval"] == {"roc_auc_pairs": 1, "tar": 1, "far": 1}


def test_verification_chunk_and_order_invariance():
    pairs = [(0.95, 1), (0.75, 1), (0.8, 0), (0.55, 0), (0.5, 1), (0.6, 0), (0.2, 0)]
    calibration_pairs = [(0.8, 1), (0.6, 1), (0.5, 0), (0.3, 0)]
    baseline = metrics.verification_metrics(
        [score for score, _label in pairs],
        [label for _score, label in pairs],
        calibration_scores=[score for score, _label in calibration_pairs],
        calibration_labels=[label for _score, label in calibration_pairs],
        far=0.5,
        eval_source="eval:test",
        calibration_source="cal:train",
    )
    rng = random.Random(20261229)
    for _ in range(5):
        shuffled_eval = list(pairs)
        shuffled_cal = list(calibration_pairs)
        rng.shuffle(shuffled_eval)
        rng.shuffle(shuffled_cal)
        candidate = metrics.verification_metrics(
            [score for score, _label in shuffled_eval],
            [label for _score, label in shuffled_eval],
            calibration_scores=[score for score, _label in shuffled_cal],
            calibration_labels=[label for _score, label in shuffled_cal],
            far=0.5,
            eval_source="eval:test",
            calibration_source="cal:train",
        )
        assert candidate == baseline

    # Splitting pairs into chunks and concatenating in a different order is equal.
    eval_chunks = [pairs[:2], pairs[2:5], pairs[5:]]
    cal_chunks = [calibration_pairs[:1], calibration_pairs[1:3], calibration_pairs[3:]]
    merged_eval = [pair for chunk in reversed(eval_chunks) for pair in chunk]
    merged_cal = [pair for chunk in (cal_chunks[2], cal_chunks[0], cal_chunks[1]) for pair in chunk]
    chunked = metrics.verification_metrics(
        [score for score, _label in merged_eval],
        [label for _score, label in merged_eval],
        calibration_scores=[score for score, _label in merged_cal],
        calibration_labels=[label for _score, label in merged_cal],
        far=0.5,
        eval_source="eval:test",
        calibration_source="cal:train",
    )
    assert chunked == baseline
    _assert_json_safe(baseline)
