# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 内置 retrieval 任务：身份映射/训练/验证记录/协议/恢复/独立复评回归。
"""S1-R trusted built-in retrieval task tests (synthetic v2 identity data only)."""

import copy
import math
from pathlib import Path

import pytest
import torch

from dvisionix import assembly, extensions
from dvisionix.assembly import evaluate_from_config, train_from_config
from dvisionix.config.schema import TASK_TYPES
from dvisionix.data.spec.v2 import generate_partition_manifest
from dvisionix.errors import ConfigError, ExtensionError
from dvisionix.models import build_model
from dvisionix.registry import TASKS
from dvisionix.training.tasks.retrieval import (
    V2_FIXED_QUERY_GALLERY_PROTOCOL,
    VAL_LEAVE_SELF_OUT_PROTOCOL,
    build_retrieval_dataset,
)
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.integration

#: Keep a memory of the expected static mappings (must never be extended for retrieval).
_STATIC_TASK_TYPES = (
    "classification",
    "detection",
    "segmentation",
    "multi_task_classification",
    "simclr",
)


def _make_case(
    base,
    *,
    train_ids=(("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B")),
    val_ids=(("c1", "C"), ("c2", "C"), ("c3", "C"), ("d1", "D"), ("d2", "D")),
    test_ids=(("e1", "E"), ("e2", "E"), ("f1", "F"), ("f2", "F"), ("g1", "G")),
    query_ids=("e1", "f1"),
    gallery_ids=("e1", "e2", "f1", "f2"),
    protocol=True,
    relations=(),
    pair_relations=False,
):
    root = base / "data"
    rows = []
    all_ids = list(train_ids) + list(val_ids) + list(test_ids)
    for index, (sample_id, identity) in enumerate(all_ids):
        color = ((index + 1) * 37 % 256, (index + 2) * 53 % 256, (index + 3) * 71 % 256)
        write_image(root / f"{sample_id}.png", size=(32, 32), color=color)
        rows.append(
            {
                "sample_id": sample_id,
                "media": {"uri": f"{sample_id}.png"},
                "identity": {"namespace": "obj", "id": identity},
            }
        )
    write_jsonl(base / "records.jsonl", rows)
    payload = {
        "version": 2,
        "name": "s1r_synth",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity"]},
        "identities": {"namespace": "obj"},
        "splits": {"type": "manifest", "path": "splits.json"},
    }
    if protocol:
        write_jsonl(base / "query.jsonl", [{"sample_id": item} for item in query_ids])
        write_jsonl(base / "gallery.jsonl", [{"sample_id": item} for item in gallery_ids])
        payload["protocols"] = {
            "retrieval": {
                "query": "query.jsonl",
                "gallery": "gallery.jsonl",
                "positive_rule": "same_identity",
                "exclude_self": True,
                "eval_split": "test",
                "no_positive": "report",
            }
        }
    if relations:
        write_jsonl(
            base / "relations.jsonl",
            [{"type": kind, "left": left, "right": right} for kind, left, right in relations],
        )
        payload["source"]["relations"] = "relations.jsonl"
        payload["semantics"]["relations"] = sorted({kind for kind, _, _ in relations})
    if protocol and pair_relations:
        payload["protocols"]["retrieval"]["pair_relations"] = True
    spec_path = write_yaml(base / "dvx_dataset.yaml", payload)
    splits = {
        "train": [sample_id for sample_id, _ in train_ids],
        "test": [sample_id for sample_id, _ in test_ids],
    }
    if val_ids:
        splits["val"] = [sample_id for sample_id, _ in val_ids]
    manifest = generate_partition_manifest(spec_path, splits)
    write_yaml(base / "splits.json", manifest.to_dict())
    return {
        "base": base,
        "spec": spec_path,
        "train_ids": [item[0] for item in train_ids],
        "val_ids": [item[0] for item in val_ids] if val_ids else [],
        "test_ids": [item[0] for item in test_ids],
        "query_ids": list(query_ids),
        "gallery_ids": list(gallery_ids),
    }


def _config(case, *, num_classes=2, head=True, batch_size=2):
    model = {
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
    }
    if head:
        model["head"] = {"type": "cls_head"}
        model["num_classes"] = num_classes
    return {
        "task_type": "retrieval",
        "experiment_name": "s1r_task_test",
        "model": model,
        "task": {
            "feature_space": "s1r_sync_v1",
            "similarity": "cosine",
            "recall_at": [1, 2],
        },
        "data": {
            "dataset": "dvx",
            "spec": str(case["spec"]),
            "image_size": 32,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": batch_size,
            "device": "cpu",
            "num_workers": 0,
            "seed": 7,
            "optimizer": {"type": "adam", "lr": 0.001},
            "scheduler": {"type": "cosine"},
            "amp": False,
            "export_best_onnx": False,
            "early_stopping": {"enabled": False},
        },
        "checkpoint": {
            "save_best_only": False,
            "save_last": True,
            "monitor": "val_loss",
            "mode": "min",
        },
    }


_MISSING = object()


def _mutate(cfg, path, value=_MISSING):
    cfg = copy.deepcopy(cfg)
    target = cfg
    parts = path.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    if value is _MISSING:
        target.pop(parts[-1], None)
    else:
        target[parts[-1]] = value
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("s1r-trained")
    case = _make_case(base / "case")
    cfg = _config(case)
    result = train_from_config(copy.deepcopy(cfg), work_dir=str(base / "work"))
    return {
        "base": base,
        "case": case,
        "cfg": cfg,
        "result": result,
        "work_dir": result["work_dir"],
        "last": str(Path(result["work_dir"]) / "checkpoints" / "last.pt"),
    }


def test_builtin_descriptor_is_lazy_reserved_and_not_external():
    import dvisionix.training.tasks.retrieval as retrieval_task

    assert TASK_TYPES == _STATIC_TASK_TYPES
    assert assembly._TASK_MAPPING == {
        "classification": "ClassificationTask",
        "detection": "DetectionTask",
        "segmentation": "SegmentationTask",
        "multi_task_classification": "MultiTaskClassificationTask",
        "simclr": "SimCLRTask",
    }
    assert "retrieval" not in TASKS
    assert "retrieval" not in extensions._TASKS
    assert extensions._get_descriptor("retrieval") is None
    assert "retrieval" in extensions._builtin_task_names()
    assert not extensions._is_extension_task("retrieval")

    descriptor = retrieval_task.build_retrieval_descriptor()
    assert descriptor.name == "retrieval"
    assert descriptor.class_policy.mode == "none"
    assert descriptor.required_annotations == ("identity",)
    assert descriptor.sampling_policy.supports_ddp is False
    assert "make_evaluator" in descriptor.actions.names()

    external = extensions.TaskDescriptor(
        name="retrieval",
        actions=extensions.TaskActions(training_step=lambda *args: {"loss": 0.0}),
        class_policy=extensions.ClassPolicy.none(),
        batch_policy=extensions.BatchPolicy(count=lambda batch: 1),
    )
    with pytest.raises(ExtensionError, match="内置"):
        extensions.register_task(external)
    assert "retrieval" not in extensions._TASKS


def test_train_retrieval_exposes_private_val_seam_without_extension_sidecar(trained):
    result = trained["result"]
    task = result["trainer"].task
    work_dir = Path(trained["work_dir"])

    assert result["extensions_path"] is None
    assert result["plugin_sources"] == ()
    assert task.is_extension_task is False
    assert task.is_builtin_task is True
    assert not (work_dir / "extensions.json").exists()
    assert result["trainer"].global_step == 2  # 4 train samples / batch_size 2 -> 2 steps
    assert len(result["trainer"].val_loader) == 3  # 5 val samples -> last batch of 1
    assert len(result["trainer"].history) == 1
    assert math.isfinite(result["trainer"].history[0]["train_loss"])
    assert result["trainer"].optimizer is not None
    assert result["trainer"].optimizer.state  # actual optimizer steps happened
    assert (work_dir / "checkpoints" / "last.pt").is_file()

    seam = task.retrieval_seam
    records = seam["records"]
    context = seam["context"]
    assert len(records) == 5  # val has 5 samples, last batch of 1 must not be dropped
    assert [record["sample_id"] for record in records] == list(trained["case"]["val_ids"])
    assert {record["identity"]["id"] for record in records} == {"C", "D"}
    assert all(len(record["embedding"]) == 4 for record in records)
    assert all(all(math.isfinite(value) for value in record["embedding"]) for record in records)
    assert all(record["split"] == "val" for record in records)
    assert all(record["media_sha256"] for record in records)
    assert "label" not in records[0]

    assert context["schema_version"] == 1
    assert context["mode"] == "derived_leave_self_out"
    assert context["split"] == "val"
    assert context["record_count"] == 5
    assert context["embedding_dim"] == 4
    assert context["expected_sample_count"] == 5
    assert context["protocol_id"] == VAL_LEAVE_SELF_OUT_PROTOCOL
    protocol = context["protocol"]
    assert protocol["id"] == VAL_LEAVE_SELF_OUT_PROTOCOL
    assert protocol["eval_split"] == "val"
    assert protocol["exclude_self"] is True
    assert protocol["positive_rule"] == "same_identity"
    assert protocol["derived_report"]["identity_base_only"] is True
    assert protocol["derived_report"]["query_count"] == 5
    assert protocol["derived_report"]["effective_query_count"] == 5
    assert protocol["derived_report"]["positive_query_count"] == 5
    assert set(protocol["query_ids"]) == set(trained["case"]["val_ids"])
    assert set(protocol["gallery_ids"]) == set(trained["case"]["val_ids"])
    assert not (set(protocol["gallery_ids"]) & set(trained["case"]["test_ids"]))
    assert context["preprocessing"]["descriptor"]["resize"]["interpolation"] == "INTER_LINEAR"
    assert context["preprocessing"]["descriptor"]["crop"] is None
    assert len(context["preprocessing"]["fingerprint"]) == 64
    assert context["data"]["fingerprints"]["dataset"]
    assert context["data"]["split"] == "val"
    assert context["evaluation_protocol"]["protocol_id"] == VAL_LEAVE_SELF_OUT_PROTOCOL
    assert context["evaluation_protocol"]["preprocessing_id"] == (
        "retrieval-preprocess:" + context["preprocessing"]["fingerprint"]
    )
    assert result["model"].num_classes == 2  # unseen val identities never extend the head

    val_dataset = task._retrieval_runtime["datasets"]["val"]
    sample = val_dataset[0]
    assert "label" not in sample  # val identities never receive a fake CE label

    report = result["trainer"].evaluate(result["model"])
    assert report.sample_count == 5
    assert set(report.sample_ids) == set(trained["case"]["val_ids"])
    assert report.metadata["private_seam"]["record_count"] == 5
    assert report.coverage["sample_ids_match_expected"] is True


def test_dataset_views_use_sorted_train_labels_and_fixed_test_protocol(trained):
    cfg = trained["cfg"]
    train_ds = build_retrieval_dataset(cfg, "train")
    assert train_ds.identity_map == {("obj", "A"): 0, ("obj", "B"): 1}
    assert train_ds.identity_count == 2
    assert [item["id"] for item in train_ds.identity_keys] == ["A", "B"]
    assert train_ds[0]["label"] == 0 and train_ds[2]["label"] == 1
    assert train_ds.canonical.data_semantics.annotations == ("identity",)
    assert train_ds.retrieval_context["mode"] == "train"

    val_ds = build_retrieval_dataset(cfg, "val")
    assert val_ds.sample_ids == tuple(trained["case"]["val_ids"])
    assert "label" not in val_ds[0]
    val_context = val_ds.retrieval_context
    assert val_context["protocol"]["id"] == VAL_LEAVE_SELF_OUT_PROTOCOL
    assert val_context["protocol"]["v2_protocol_report"] is None
    assert val_context["protocol"]["derived_report"]["effective_query_count"] == 5
    assert set(val_context["protocol"]["query_ids"]) == set(trained["case"]["val_ids"])

    test_ds = build_retrieval_dataset(cfg, "test")
    expected = set(trained["case"]["query_ids"]) | set(trained["case"]["gallery_ids"])
    assert set(test_ds.sample_ids) == expected
    assert "g1" not in test_ds.sample_ids  # only declared Query/Gallery IDs are evaluated
    test_context = test_ds.retrieval_context
    assert test_context["protocol"]["id"] == V2_FIXED_QUERY_GALLERY_PROTOCOL
    assert test_context["protocol"]["eval_split"] == "test"
    assert test_context["protocol"]["query_ids"] == sorted(trained["case"]["query_ids"])
    assert test_context["protocol"]["gallery_ids"] == sorted(trained["case"]["gallery_ids"])
    assert test_context["protocol"]["v2_protocol_report"]["query_count"] == 2
    assert (
        test_context["preprocessing"]["fingerprint"] == val_context["preprocessing"]["fingerprint"]
    )
    with pytest.raises(ConfigError, match="只支持 train/val/test"):
        build_retrieval_dataset(cfg, "hidden")


def test_retrieval_config_errors_and_identity_mismatch_stop_before_model(tmp_path, monkeypatch):
    case = _make_case(tmp_path / "case")
    cfg = _config(case)
    work = tmp_path / "must-not-exist"
    with pytest.raises(ConfigError, match="export_best_onnx"):
        train_from_config(_mutate(cfg, "training.export_best_onnx", True), work_dir=str(work))
    assert not work.exists()

    # Identity count mismatch is detected from the train view before build_model is reached.
    called = {"build_model": 0}
    import dvisionix.assembly as assembly_module

    def _fail_build_model(_model_cfg):
        called["build_model"] += 1
        raise AssertionError("build_model must not run for a train-identity mismatch")

    monkeypatch.setattr(assembly_module, "build_model", _fail_build_model)
    with pytest.raises(ConfigError, match="train 唯一身份数"):
        train_from_config(_mutate(cfg, "model.num_classes", 3), work_dir=str(tmp_path / "run"))
    assert called["build_model"] == 0


def test_missing_val_never_falls_back_to_test_and_test_requires_protocol(tmp_path, monkeypatch):
    case = _make_case(tmp_path / "case", val_ids=(), protocol=False)
    cfg = _config(case)
    called = {"build_model": 0}

    def _fail_build_model(_model_cfg):
        called["build_model"] += 1
        raise AssertionError("build_model must not run when the val split is missing")

    monkeypatch.setattr(assembly, "build_model", _fail_build_model)
    with pytest.raises(ConfigError, match="val"):
        train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "train"))
    assert called["build_model"] == 0

    # test split exists, but no fixed protocol is declared and no val fallback is allowed.
    with pytest.raises(ConfigError, match="固定 Query/Gallery|protocols.retrieval"):
        evaluate_from_config(copy.deepcopy(cfg), str(tmp_path / "missing.pt"), split="test")
    assert called["build_model"] == 0


def test_same_config_resume_uses_builtin_checkpoint_without_sidecar(trained):
    cfg = trained["cfg"]
    result = train_from_config(
        copy.deepcopy(cfg),
        work_dir=str(trained["base"] / "resume"),
        resume=trained["last"],
    )
    assert result["resume_from"] == trained["last"]
    assert result["trainer"].current_epoch == 1
    assert result["trainer"].global_step == trained["result"]["trainer"].global_step
    assert result["extensions_path"] is None
    assert not (Path(result["work_dir"]) / "extensions.json").exists()


def test_independent_evaluate_val_test_protocols_and_reject_split_train(trained):
    cfg = trained["cfg"]
    last = trained["last"]
    training_context = trained["result"]["trainer"].task.retrieval_seam["context"]

    val_report = evaluate_from_config(copy.deepcopy(cfg), last, split="val", trusted=True)
    assert val_report.sample_count == 5
    assert set(val_report.sample_ids) == set(trained["case"]["val_ids"])
    assert val_report.protocol is not None
    assert val_report.protocol.split == "val"
    assert val_report.protocol.protocol_id == VAL_LEAVE_SELF_OUT_PROTOCOL
    assert val_report.protocol.preprocessing_id == (
        "retrieval-preprocess:" + training_context["preprocessing"]["fingerprint"]
    )
    assert (
        val_report.protocol.data_fingerprint == training_context["data"]["fingerprints"]["dataset"]
    )
    assert val_report.metadata["private_seam"]["context"]["protocol"]["id"] == (
        VAL_LEAVE_SELF_OUT_PROTOCOL
    )

    test_report = evaluate_from_config(copy.deepcopy(cfg), last, split="test", trusted=True)
    expected_test = set(trained["case"]["query_ids"]) | set(trained["case"]["gallery_ids"])
    assert test_report.sample_count == len(expected_test) == 4
    assert set(test_report.sample_ids) == expected_test
    assert "g1" not in test_report.sample_ids
    assert test_report.protocol is not None
    assert test_report.protocol.split == "test"
    assert test_report.protocol.protocol_id == V2_FIXED_QUERY_GALLERY_PROTOCOL
    test_context = test_report.metadata["private_seam"]["context"]
    assert test_context["protocol"]["eval_split"] == "test"
    assert test_context["protocol"]["v2_protocol_report"]["query_count"] == 2

    with pytest.raises(ConfigError, match="train"):
        evaluate_from_config(copy.deepcopy(cfg), last, split="train", trusted=True)
    with pytest.raises(ConfigError, match="只支持 train/val/test"):
        evaluate_from_config(copy.deepcopy(cfg), last, split="hidden", trusted=True)


def test_evaluate_val_does_not_fallback_to_test_when_val_missing(tmp_path):
    case = _make_case(tmp_path / "case", val_ids=())
    cfg = _config(case)
    with pytest.raises(ConfigError, match="val"):
        evaluate_from_config(copy.deepcopy(cfg), str(tmp_path / "missing.pt"), split="val")


def test_headless_evaluate_uses_shared_entry_with_saved_vector_weights(tmp_path):
    case = _make_case(
        tmp_path / "case",
        relations=(
            ("positive_pair", "e1", "e2"),
            ("negative_pair", "e1", "f1"),
        ),
        pair_relations=True,
    )
    cfg = _config(case, head=False)
    vector_model = build_model(copy.deepcopy(cfg["model"]))
    checkpoint = tmp_path / "vector.pt"
    torch.save(vector_model.state_dict(), checkpoint)

    report = evaluate_from_config(copy.deepcopy(cfg), str(checkpoint), split="test")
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
    ):
        assert key in report.metrics, key
    assert "verification.tar@far" not in report.metrics
    assert report.protocol is not None
    assert report.protocol.protocol_id == V2_FIXED_QUERY_GALLERY_PROTOCOL
    assert report.metadata["pair_relations"] is True
    assert report.metadata["v2_protocol_report"]["pair_relations"] is True
    assert report.metadata["protocol_summary_preserved"] is True
    assert report.coverage["sample_ids_match_expected"] is True
    assert report.coverage["retrieval_denominators"] == {"recall": 2, "mAP": 2}
    assert report.coverage["reid_denominators"] == {"cmc": 2, "mAP": 2}
    assert report.coverage["verification_denominators"]["eval"]["roc_auc_pairs"] == 1
    assert report.coverage["pair_relations"] is True


def test_headless_training_is_still_rejected_before_workdir(tmp_path):
    case = _make_case(tmp_path / "case")
    cfg = _config(case, head=False)
    work = tmp_path / "must-not-exist"
    with pytest.raises(ConfigError, match="model.head"):
        train_from_config(copy.deepcopy(cfg), work_dir=str(work))
    assert not work.exists()


def test_headless_evaluate_rejects_supervised_objective(tmp_path):
    case = _make_case(tmp_path / "case")
    cfg = _config(case, head=False)
    cfg["task"]["objective"] = {"type": "supervised"}
    with pytest.raises(ConfigError, match="objective"):
        evaluate_from_config(copy.deepcopy(cfg), str(tmp_path / "missing.pt"), split="test")


def test_headless_evaluate_rejects_supervised_loss(tmp_path):
    case = _make_case(tmp_path / "case")
    cfg = _config(case, head=False)
    cfg["loss"] = {"type": "cross_entropy"}
    with pytest.raises(ConfigError, match="顶层 loss"):
        evaluate_from_config(copy.deepcopy(cfg), str(tmp_path / "missing.pt"), split="test")
