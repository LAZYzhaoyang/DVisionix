# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 真实 evaluator/三套指标/校准独立性与候选 helper 手算回归。
"""S1-R real evaluator metrics, calibration and hand-anchor tests."""

from __future__ import annotations

import copy

import pytest
import torch

from dvisionix.assembly import evaluate_from_config
from dvisionix.data.spec.v2 import generate_partition_manifest
from dvisionix.errors import ConfigError
from dvisionix.extensions import EvaluationProtocol
from dvisionix.models import build_model
from dvisionix.training.tasks.retrieval import (
    RetrievalRecordEvaluator,
    _build_retrieval_ranking_inputs,
)
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.integration


def _write_primary(base, *, pair_relations=True):
    root = base / "data"
    specs = [
        ("t1", "T", (11, 22, 33)),
        ("v1", "V", (44, 55, 66)),
        ("e1", "E", (77, 88, 99)),
        ("e2", "E", (88, 99, 110)),
        ("f1", "F", (111, 122, 133)),
        ("f2", "F", (122, 133, 144)),
    ]
    rows = []
    for sid, ident, color in specs:
        write_image(root / f"{sid}.png", size=(32, 32), color=color)
        rows.append(
            {
                "sample_id": sid,
                "media": {"uri": f"{sid}.png"},
                "identity": {"namespace": "primary", "id": ident},
            }
        )
    write_jsonl(base / "records.jsonl", rows)
    write_jsonl(
        base / "relations.jsonl",
        [
            {"type": "positive_pair", "left": "e1", "right": "e2"},
            {"type": "positive_pair", "left": "f1", "right": "f2"},
            {"type": "negative_pair", "left": "e1", "right": "f1"},
            {"type": "negative_pair", "left": "e2", "right": "f2"},
        ],
    )
    write_jsonl(base / "query.jsonl", [{"sample_id": "e1"}, {"sample_id": "f1"}])
    write_jsonl(
        base / "gallery.jsonl",
        [{"sample_id": item} for item in ("e1", "e2", "f1", "f2")],
    )
    protocol = {
        "query": "query.jsonl",
        "gallery": "gallery.jsonl",
        "positive_rule": "same_identity",
        "exclude_self": True,
        "eval_split": "test",
        "no_positive": "report",
    }
    if pair_relations is not None:
        protocol["pair_relations"] = bool(pair_relations)
    spec = write_yaml(
        base / "dvx_dataset.yaml",
        {
            "version": 2,
            "name": "primary",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
                "relations": "relations.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {
                "annotations": ["identity"],
                "relations": ["positive_pair", "negative_pair"],
            },
            "identities": {"namespace": "primary"},
            "splits": {"type": "manifest", "path": "splits.json"},
            "protocols": {"retrieval": protocol},
        },
    )
    manifest = generate_partition_manifest(
        spec,
        {
            "train": ["t1"],
            "val": ["v1"],
            "test": ["e1", "e2", "f1", "f2"],
        },
    )
    write_yaml(base / "splits.json", manifest.to_dict())
    return spec


def _write_calibration(base, *, pair_relations=True):
    root = base / "data"
    rows = []
    for sid, ident, color in [
        ("k1", "CA", (5, 10, 15)),
        ("k2", "CA", (15, 20, 25)),
        ("k3", "CA", (25, 30, 35)),
        ("k4", "CB", (35, 40, 45)),
        ("k5", "CB", (45, 50, 55)),
        ("k6", "CB", (55, 60, 65)),
    ]:
        write_image(root / f"{sid}.png", size=(32, 32), color=color)
        rows.append(
            {
                "sample_id": sid,
                "media": {"uri": f"{sid}.png"},
                "identity": {"namespace": "calibration", "id": ident},
            }
        )
    write_jsonl(base / "records.jsonl", rows)
    write_jsonl(
        base / "relations.jsonl",
        [
            {"type": "positive_pair", "left": "k1", "right": "k2"},
            {"type": "positive_pair", "left": "k4", "right": "k5"},
            {"type": "negative_pair", "left": "k1", "right": "k4"},
            {"type": "negative_pair", "left": "k2", "right": "k5"},
            {"type": "ignore_pair", "left": "k3", "right": "k6"},
        ],
    )
    payload = {
        "version": 2,
        "name": "calibration",
        "root": "data",
        "source": {
            "format": "jsonl",
            "layout": "manifest",
            "manifest": "records.jsonl",
            "relations": "relations.jsonl",
        },
        "media": {"type": "image"},
        "semantics": {
            "annotations": ["identity"],
            "relations": ["positive_pair", "negative_pair", "ignore_pair"],
        },
        "identities": {"namespace": "calibration"},
        "splits": {"type": "manifest", "path": "splits.json"},
    }
    if pair_relations is not None:
        calibration_ids = [f"k{index}" for index in range(1, 7)]
        write_jsonl(base / "query.jsonl", [{"sample_id": item} for item in calibration_ids])
        write_jsonl(base / "gallery.jsonl", [{"sample_id": item} for item in calibration_ids])
        payload["protocols"] = {
            "retrieval": {
                "query": "query.jsonl",
                "gallery": "gallery.jsonl",
                "positive_rule": "same_identity",
                "exclude_self": True,
                "eval_split": "val",
                "no_positive": "report",
                "pair_relations": bool(pair_relations),
            }
        }
    spec = write_yaml(base / "dvx_dataset.yaml", payload)
    manifest = generate_partition_manifest(spec, {"val": ["k1", "k2", "k3", "k4", "k5", "k6"]})
    write_yaml(base / "splits.json", manifest.to_dict())
    return spec


def _config(primary_spec, calibration_spec=None, *, far=0.5):
    task = {"feature_space": "metrics_fs", "similarity": "cosine", "recall_at": [1, 2]}
    if far is not None:
        task["far"] = far
    if calibration_spec is not None:
        task["calibration_spec"] = str(calibration_spec)
        task["calibration_split"] = "val"
    return {
        "task_type": "retrieval",
        "experiment_name": "metrics",
        "model": {
            "type": "embedding_model",
            "backbone": {
                "type": "mobilenetv3_backbone",
                "in_channels": 3,
                "features_only": True,
                "width_mult": 0.125,
            },
            "pooling": [
                {"type": "select_level", "index": 5},
                {"type": "global_avg_pool"},
            ],
            "projection": {"type": "linear_projection", "out_features": 4},
            "normalize": {"type": "l2_normalize"},
            "head": {"type": "cls_head"},
            "num_classes": 2,
        },
        "task": task,
        "data": {"dataset": "dvx", "spec": str(primary_spec), "image_size": 32},
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "device": "cpu",
            "num_workers": 0,
            "seed": 7,
        },
    }


def _checkpoint(cfg, path):
    model = build_model(copy.deepcopy(cfg["model"]))
    torch.save(model.state_dict(), path)


def test_evaluate_three_metrics_calibration_and_batch_invariance(tmp_path):
    primary = _write_primary(tmp_path / "primary")
    calibration = _write_calibration(tmp_path / "calibration")
    cfg = _config(primary, calibration)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)

    report = evaluate_from_config(copy.deepcopy(cfg), str(ckpt), split="test")
    assert report.sample_count == 4
    assert set(report.sample_ids) == {"e1", "e2", "f1", "f2"}
    for key in (
        "retrieval.recall@1",
        "retrieval.recall@2",
        "retrieval.mAP",
        "reid.cmc@1",
        "reid.cmc@2",
        "reid.mAP",
        "verification.roc_auc",
        "verification.tar@far",
    ):
        assert key in report.metrics, key
        assert isinstance(report.metrics[key], float)
    assert report.metadata["protocol_summary_preserved"] is True
    assert report.metadata["v2_protocol_report"]["query_count"] == 2
    assert report.metadata["verification"]["counts"]["eval"] == {
        "positive": 2,
        "negative": 2,
        "total": 4,
    }
    assert report.metadata["verification"]["counts"]["calibration"] == {
        "positive": 2,
        "negative": 2,
        "total": 4,
    }
    assert report.metadata["verification"]["threshold"]["selected_on"] == "calibration"
    calibration_meta = report.metadata["calibration"]
    assert calibration_meta["pair_relations"] is True
    assert calibration_meta["sample_count"] == 6
    assert calibration_meta["identity_overlap"] == [] and calibration_meta["media_overlap"] == []
    assert calibration_meta["scored_pairs"] == 4
    assert calibration_meta["ignored_pairs_excluded"] == 1
    assert report.protocol is not None
    assert report.protocol.model_id.startswith("EmbeddingModel:")
    assert report.protocol.preprocessing_id.startswith("retrieval-preprocess:")
    assert report.coverage["candidate_selection"]["self_excluded_count"] == 2

    report_b1 = evaluate_from_config(
        copy.deepcopy(cfg), str(ckpt), split="test", cfg_options=["training.batch_size=1"]
    )
    report_b3 = evaluate_from_config(
        copy.deepcopy(cfg), str(ckpt), split="test", cfg_options=["training.batch_size=3"]
    )
    assert report_b1.sample_ids == report_b3.sample_ids == report.sample_ids
    assert report_b1.metrics == report_b3.metrics == report.metrics


def test_calibration_overlap_and_no_calibration_tar_incomputable(tmp_path):
    primary = _write_primary(tmp_path / "primary")
    calibration = _write_calibration(tmp_path / "calibration")
    cfg = _config(primary, calibration)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)

    overlap_cfg = copy.deepcopy(cfg)
    overlap_cfg["task"]["calibration_spec"] = str(primary)
    overlap_cfg["task"]["calibration_split"] = "val"
    with pytest.raises(ConfigError, match="身份重叠"):
        evaluate_from_config(overlap_cfg, str(ckpt), split="test")
    missing_cfg = copy.deepcopy(cfg)
    missing_cfg["task"]["calibration_spec"] = str(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="校准|v2 spec"):
        evaluate_from_config(missing_cfg, str(ckpt), split="test")

    no_cal_cfg = _config(primary, None, far=0.5)
    report = evaluate_from_config(copy.deepcopy(no_cal_cfg), str(ckpt), split="test")
    assert "verification.roc_auc" in report.metrics
    assert "verification.tar@far" not in report.metrics
    assert report.metadata["verification"]["incomputable"]["tar@far"]
    # val is not the TAR application split; far must not be applied there.
    val_report = evaluate_from_config(copy.deepcopy(cfg), str(ckpt), split="val")
    assert "verification.tar@far" not in val_report.metrics
    assert val_report.metadata["far_scope"] == "not_applicable_non_test_split"


def test_hand_calculated_relevance_0110_and_no_label_leak():
    # Query q vs four gallery items with cosine scores 0.8/0.7/0.6/0.5; positives g2,g3.
    # Relevance order is [0,1,1,0] -> Recall@1=0, Recall@2=1, mAP=(1/2+2/3)/2=7/12.
    records = [
        {
            "sample_id": "q",
            "embedding": [1.0, 0.0],
            "identity": {"namespace": "x", "id": "A"},
            "split": "test",
            "media_sha256": "q",
        },
        {
            "sample_id": "g1",
            "embedding": [0.8, 0.6],
            "identity": {"namespace": "x", "id": "B"},
            "split": "test",
            "media_sha256": "g1",
        },
        {
            "sample_id": "g2",
            "embedding": [0.7, 0.714142842854285],
            "identity": {"namespace": "x", "id": "A"},
            "split": "test",
            "media_sha256": "g2",
        },
        {
            "sample_id": "g3",
            "embedding": [0.6, 0.8],
            "identity": {"namespace": "x", "id": "A"},
            "split": "test",
            "media_sha256": "g3",
        },
        {
            "sample_id": "g4",
            "embedding": [0.5, 0.8660254037844386],
            "identity": {"namespace": "x", "id": "B"},
            "split": "test",
            "media_sha256": "g4",
        },
    ]
    context = {
        "schema_version": 1,
        "task_type": "retrieval",
        "mode": "fixed_query_gallery",
        "split": "test",
        "feature_space": "fs",
        "similarity": "cosine",
        "recall_at": [1, 2],
        "threshold": None,
        "far": None,
        "preprocessing": {"descriptor": {}, "fingerprint": "fp"},
        "data": {"relations": [], "fingerprints": {"dataset": "ds"}},
        "protocol": {
            "id": "v2-fixed-query-gallery/v1",
            "query_ids": ["q"],
            "gallery_ids": ["g1", "g2", "g3", "g4"],
        },
        "protocol_id": "v2-fixed-query-gallery/v1",
    }

    class _Dataset:
        sample_ids = ("q", "g1", "g2", "g3", "g4")
        split = "test"

        @property
        def retrieval_context(self):
            return copy.deepcopy(context)

    evaluator = RetrievalRecordEvaluator(task=None, dataset=_Dataset())
    evaluator.reset(EvaluationProtocol(split="test", protocol_id="p"))
    evaluator.update(records)
    report = evaluator.finalize()
    assert report.metrics["retrieval.recall@1"] == pytest.approx(0.0)
    assert report.metrics["retrieval.recall@2"] == pytest.approx(1.0)
    assert report.metrics["retrieval.mAP"] == pytest.approx(7.0 / 12.0)
    assert report.metrics["reid.cmc@1"] == pytest.approx(0.0)
    assert report.metrics["reid.cmc@2"] == pytest.approx(1.0)
    assert report.metrics["reid.mAP"] == pytest.approx(7.0 / 12.0)
    assert report.metadata["retrieval"]["counts"]["query_count"] == 1
    assert report.metadata["retrieval"]["counts"]["positive_query_count"] == 1
    # Self-exclusion is applied even though q is not in the declared gallery.
    assert report.metadata["candidate_selection"]["self_excluded_count"] == 0


def test_candidate_helper_excludes_self_and_ignore_but_keeps_negative():
    records = [
        {"sample_id": "q", "embedding": [1.0, 0.0], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g1", "embedding": [0.9, 0.1], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g2", "embedding": [0.8, 0.2], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g3", "embedding": [0.7, 0.3], "identity": {"namespace": "x", "id": "B"}},
        {"sample_id": "g4", "embedding": [0.6, 0.4], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "q_no_id", "embedding": [0.5, 0.5], "identity": None},
        {"sample_id": "q_np", "embedding": [0.4, 0.6], "identity": {"namespace": "x", "id": "C"}},
    ]
    context = {
        "protocol": {
            "query_ids": ["q", "q_no_id", "q_np"],
            "gallery_ids": ["q", "g1", "g2", "g3", "g4"],
            "pair_relations": True,
        },
        "data": {
            "relations": [
                {"type": "ignore_pair", "left": "q", "right": "g1"},
                {"type": "negative_pair", "left": "q", "right": "g4"},
                {"type": "positive_pair", "left": "q", "right": "g3"},
            ]
        },
    }
    selected = _build_retrieval_ranking_inputs(records, context)
    assert selected["computable_queries"] == ["q", "q_np"]
    assert "q_no_id" not in selected["computable_queries"]
    assert selected["excluded_by_query"]["q"] == ["g1"]
    assert selected["candidate_sets"]["q"] == ["g2", "g3", "g4"]  # negative g4 retained
    assert selected["positives_by_query"]["q"] == ["g2", "g3"]
    assert selected["positives_by_query"]["q_np"] == []
    assert selected["selection"]["self_excluded_count"] == 1
    assert selected["selection"]["ignore_excluded_entries"] == 1
    assert selected["selection"]["no_positive_query_count"] == 1
    assert selected["selection"]["uncomputable_query_count"] == 1


@pytest.mark.parametrize("switch", [False, None], ids=["false", "missing"])
def test_candidate_helper_pair_relations_disabled_ignores_relations(switch):
    records = [
        {"sample_id": "q", "embedding": [1.0, 0.0], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g1", "embedding": [0.9, 0.1], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g2", "embedding": [0.8, 0.2], "identity": {"namespace": "x", "id": "A"}},
        {"sample_id": "g3", "embedding": [0.7, 0.3], "identity": {"namespace": "x", "id": "B"}},
        {"sample_id": "g4", "embedding": [0.6, 0.4], "identity": {"namespace": "x", "id": "A"}},
    ]
    protocol = {
        "query_ids": ["q"],
        "gallery_ids": ["q", "g1", "g2", "g3", "g4"],
    }
    if switch is not None:
        protocol["pair_relations"] = switch
    context = {
        "protocol": protocol,
        "data": {
            "relations": [
                {"type": "ignore_pair", "left": "q", "right": "g1"},
                {"type": "negative_pair", "left": "q", "right": "g4"},
                {"type": "positive_pair", "left": "q", "right": "g3"},
            ]
        },
    }
    selected = _build_retrieval_ranking_inputs(records, context)
    assert selected["excluded_by_query"]["q"] == []
    assert selected["candidate_sets"]["q"] == ["g1", "g2", "g3", "g4"]
    assert selected["positives_by_query"]["q"] == ["g1", "g2", "g4"]
    assert selected["selection"]["ignore_excluded_entries"] == 0
    assert selected["selection"]["relation_applicable"] == {
        "positive_pair": 0,
        "negative_pair": 0,
        "ignore_pair": 0,
    }


@pytest.mark.parametrize("switch", [False, None], ids=["false", "missing"])
def test_evaluate_pair_relations_disabled_omits_verification_and_keeps_d_report(tmp_path, switch):
    primary = _write_primary(tmp_path / "primary", pair_relations=switch)
    cfg = _config(primary, None, far=None)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)
    report = evaluate_from_config(copy.deepcopy(cfg), str(ckpt), split="test")
    assert "verification.roc_auc" not in report.metrics
    assert "verification.tar@far" not in report.metrics
    assert "retrieval.mAP" in report.metrics and "reid.mAP" in report.metrics
    assert report.metadata["pair_relations"] is False
    assert report.metadata["candidate_selection"]["relation_applicable"] == {
        "positive_pair": 0,
        "negative_pair": 0,
        "ignore_pair": 0,
    }
    reason = report.metadata["verification"]["incomputable"]["roc_auc"]
    assert reason
    assert report.coverage["pair_relations"] is False
    assert report.coverage["verification_incomputable"]["roc_auc"] == reason
    assert report.coverage["verification_counts"]["eval"] == {
        "positive": 0,
        "negative": 0,
        "total": 0,
    }
    assert report.coverage["verification_denominators"]["eval"]["roc_auc_pairs"] == 0
    assert report.metadata["protocol_summary_preserved"] is True
    d_report = report.metadata["v2_protocol_report"]
    assert d_report["pair_relations"] is False
    assert d_report["pair_relation_report"]["enabled"] is False
    assert d_report["effective_query_count"] == 2
    assert d_report["pair_relation_report"]["corrections"] == {
        "positive_added": 0,
        "negative_removed": 0,
        "ignore_removed": 0,
    }


@pytest.mark.parametrize("switch", [False, None], ids=["false", "missing-protocol"])
def test_calibration_pair_relations_disabled_omits_tar_with_reason(tmp_path, switch):
    primary = _write_primary(tmp_path / "primary")
    calibration = _write_calibration(tmp_path / "calibration", pair_relations=switch)
    cfg = _config(primary, calibration, far=0.5)
    ckpt = tmp_path / "model.pt"
    _checkpoint(cfg, ckpt)
    report = evaluate_from_config(copy.deepcopy(cfg), str(ckpt), split="test")
    assert "verification.roc_auc" in report.metrics
    assert "verification.tar@far" not in report.metrics
    assert "calibration" in report.metadata["verification"]["incomputable"]["tar@far"]
    cal_meta = report.metadata["calibration"]
    assert cal_meta["pair_relations"] is False
    assert cal_meta["pair_counts"] == {
        "positive_pair": 0,
        "negative_pair": 0,
        "ignore_pair": 0,
    }
    assert "pair_relations" in cal_meta["verification_unavailable_reason"]
    assert report.metadata["verification"]["counts"]["calibration"] == {
        "positive": 0,
        "negative": 0,
        "total": 0,
    }


def test_pair_relations_true_hand_calculated_verification():
    records = [
        {
            "sample_id": "q",
            "embedding": [1.0, 0.0],
            "identity": {"namespace": "x", "id": "A"},
            "split": "test",
            "media_sha256": "q",
        },
        {
            "sample_id": "g1",
            "embedding": [0.8, 0.6],
            "identity": {"namespace": "x", "id": "A"},
            "split": "test",
            "media_sha256": "g1",
        },
        {
            "sample_id": "g2",
            "embedding": [0.6, 0.8],
            "identity": {"namespace": "x", "id": "B"},
            "split": "test",
            "media_sha256": "g2",
        },
    ]
    context = {
        "schema_version": 1,
        "task_type": "retrieval",
        "mode": "fixed_query_gallery",
        "split": "test",
        "feature_space": "fs",
        "similarity": "cosine",
        "recall_at": [1],
        "threshold": None,
        "far": None,
        "preprocessing": {"descriptor": {}, "fingerprint": "fp"},
        "data": {
            "relations": [
                {"type": "positive_pair", "left": "q", "right": "g1"},
                {"type": "negative_pair", "left": "q", "right": "g2"},
            ],
            "fingerprints": {"dataset": "ds"},
        },
        "protocol": {
            "id": "v2-fixed-query-gallery/v1",
            "query_ids": ["q"],
            "gallery_ids": ["g1", "g2"],
            "pair_relations": True,
        },
        "protocol_id": "v2-fixed-query-gallery/v1",
    }

    class _Dataset:
        sample_ids = ("q", "g1", "g2")
        split = "test"

        @property
        def retrieval_context(self):
            return copy.deepcopy(context)

    evaluator = RetrievalRecordEvaluator(task=None, dataset=_Dataset())
    evaluator.reset(EvaluationProtocol(split="test", protocol_id="p"))
    evaluator.update(records)
    report = evaluator.finalize()
    # query q -> positive g1 (cosine 0.8) outranks negative g2 (cosine 0.6).
    assert report.metrics["retrieval.recall@1"] == pytest.approx(1.0)
    assert report.metrics["verification.roc_auc"] == pytest.approx(1.0)
    assert report.metadata["verification"]["counts"]["eval"] == {
        "positive": 1,
        "negative": 1,
        "total": 2,
    }
    assert report.metadata["verification"]["counts"]["calibration"] is None
    assert "verification.tar@far" not in report.metrics
