# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R R2：identity_batch 采样、batch-hard 度量/联合目标、显式 ignore 与恢复一致性。
"""S1-R R2 retrieval tests (synthetic v2 identity data only).

R2 adds ``task.sampler`` (fixed P×K identity batches) and
``task.objective`` (supervised/metric/joint) on top of the trusted built-in
retrieval task.  These tests cover the sampler diagnostics/conservation,
hand-calculated batch-hard losses, direct objective/head invariants, and small
CPU end-to-end training/evaluation/extraction without changing R1 semantics.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dvisionix.assembly import evaluate_from_config, train_from_config
from dvisionix.data.spec.v2 import generate_partition_manifest
from dvisionix.errors import ConfigError, ExtensionError
from dvisionix.models import build_model
from dvisionix.retrieval import extract_embeddings
from dvisionix.training import builder as training_builder
from dvisionix.training.callbacks import Callback
from dvisionix.training.tasks.retrieval import (
    IdentityBatchSampler,
    _batch_hard_metric_loss,
    _retrieval_options,
    _training_step,
    build_retrieval_dataset,
)
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.integration


def _make_case(
    base,
    *,
    train_ids=None,
    val_ids=None,
    test_ids=None,
    protocol=True,
    pair_relations=False,
    relations=(),
):
    if train_ids is None:
        train_ids = (
            ("a1", "A"),
            ("a2", "A"),
            ("a3", "A"),
            ("a4", "A"),
            ("a5", "A"),
            ("b1", "B"),
            ("b2", "B"),
            ("b3", "B"),
            ("b4", "B"),
            ("c1", "C"),
            ("c2", "C"),
            ("e1", "E"),
        )
    if val_ids is None:
        val_ids = (("v1", "V"), ("v2", "V"), ("v3", "W"))
    if test_ids is None:
        test_ids = (("t1", "T"), ("t2", "T"), ("u1", "U"), ("u2", "U"))
    query_ids = tuple(item[0] for item in test_ids[:1]) + tuple(item[0] for item in test_ids[2:3])
    gallery_ids = tuple(item[0] for item in test_ids)

    root = base / "data"
    rows = []
    all_items = list(train_ids) + list(val_ids) + list(test_ids)
    for index, (sample_id, identity) in enumerate(all_items):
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
        "name": "s1r_r2_synth",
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
        "train": [item[0] for item in train_ids],
        "val": [item[0] for item in val_ids],
        "test": [item[0] for item in test_ids],
    }
    manifest = generate_partition_manifest(spec_path, splits)
    write_yaml(base / "splits.json", manifest.to_dict())
    return {
        "base": base,
        "spec": spec_path,
        "train_ids": [item[0] for item in train_ids],
        "val_ids": [item[0] for item in val_ids],
        "test_ids": [item[0] for item in test_ids],
        "train_identities": sorted({identity for _, identity in train_ids}),
        "query_ids": list(query_ids) if protocol else [],
        "gallery_ids": list(gallery_ids) if protocol else [],
    }


def _config(
    case,
    *,
    head=True,
    num_classes=None,
    batch_size=2,
    num_epochs=1,
    objective=None,
    sampler=None,
    seed=7,
):
    if num_classes is None:
        num_classes = len(case["train_identities"])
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
    task = {
        "feature_space": "s1r_r2_fs",
        "similarity": "cosine",
        "recall_at": [1, 2],
    }
    if objective is not None:
        task["objective"] = copy.deepcopy(objective)
    if sampler is not None:
        task["sampler"] = copy.deepcopy(sampler)
    return {
        "task_type": "retrieval",
        "experiment_name": "s1r_r2_test",
        "model": model,
        "task": task,
        "data": {"dataset": "dvx", "spec": str(case["spec"]), "image_size": 32},
        "training": {
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "device": "cpu",
            "num_workers": 0,
            "seed": seed,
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


def _sampler_args():
    sample_ids = [
        "e1",
        "b4",
        "a2",
        "c1",
        "a5",
        "b1",
        "a1",
        "b3",
        "a4",
        "b2",
        "a3",
        "c2",
    ]
    identities = {"A": 0, "B": 1, "C": 2, "E": 3}
    labels = [identities[item[0].upper()] for item in sample_ids]
    identity_keys = {label: ("obj", identity) for identity, label in identities.items()}
    return sample_ids, labels, identity_keys


def _batch_labels(sample_ids, labels, batch_indices):
    return [labels[index] for index in batch_indices], [
        sample_ids[index] for index in batch_indices
    ]


def test_identity_batch_sampler_reports_tail_and_preserves_conservation():
    sample_ids, labels, identity_keys = _sampler_args()
    sampler = IdentityBatchSampler(
        sample_ids=sample_ids,
        labels=labels,
        identity_keys=identity_keys,
        identities_per_batch=2,
        samples_per_identity=2,
        seed=7,
    )
    assert len(sampler) == 2
    assert sampler.batch_count == 2

    report = sampler.epoch_report(0)
    assert report["epoch"] == 0
    assert report["batch_count"] == 2
    assert report["total_samples"] == 12
    assert report["used_sample_count"] == 8
    assert report["unused_sample_count"] == 4
    assert report["conservation"] == {
        "used_plus_unused_equals_total": True,
        "samples_used_once": True,
    }
    assert report["insufficient_identities"] == [
        {
            "identity": {"namespace": "obj", "id": "E"},
            "sample_count": 1,
            "sample_ids": ["e1"],
        }
    ]
    assert len(report["partial_remainders"]) == 1
    partial = report["partial_remainders"][0]
    assert partial["identity"] == {"namespace": "obj", "id": "A"}
    assert len(partial["sample_ids"]) == 1
    leftover = report["leftover_complete_groups"]
    assert len(leftover) == 1 and len(leftover[0]["groups"]) == 1
    assert len(leftover[0]["groups"][0]) == 2
    assert set(report["unused_sample_ids"]) == (
        set(report["partial_remainders"][0]["sample_ids"])
        | set(report["insufficient_identities"][0]["sample_ids"])
        | set(leftover[0]["groups"][0])
    )

    batches = list(sampler)
    assert batches == [
        [sample_ids.index(sample_id) for sample_id in batch] for batch in report["batch_sample_ids"]
    ]
    flattened = [sample_id for batch in report["batch_sample_ids"] for sample_id in batch]
    assert len(flattened) == len(set(flattened)) == 8
    assert set(flattened) == set(report["used_sample_ids"])
    for batch_indices, batch_identities in zip(batches, report["batch_identities"]):
        batch_labels, batch_sample_ids = _batch_labels(sample_ids, labels, batch_indices)
        assert len(batch_labels) == 4
        assert sorted(set(batch_sample_ids)) == sorted(batch_sample_ids)
        counts = {label: batch_labels.count(label) for label in set(batch_labels)}
        assert len(counts) == 2 and set(counts.values()) == {2}
        assert len(batch_identities) == 2
        assert len({item["id"] for item in batch_identities}) == 2
    assert sampler.epoch_report(0) == report
    assert list(sampler) == batches

    sampler.set_epoch(1)
    batches_epoch_1 = list(sampler)
    report_epoch_1 = sampler.epoch_report()
    assert report_epoch_1["epoch"] == 1
    assert report_epoch_1["batch_count"] == 2
    assert report_epoch_1["total_samples"] == 12
    assert report_epoch_1["used_sample_count"] == 8
    assert len(batches_epoch_1) == len(batches) == 2
    assert report_epoch_1["conservation"]["used_plus_unused_equals_total"] is True


def test_identity_batch_sampler_is_stable_across_input_order_and_varies_by_epoch():
    sample_ids, labels, identity_keys = _sampler_args()
    first = IdentityBatchSampler(
        sample_ids=sample_ids,
        labels=labels,
        identity_keys=identity_keys,
        identities_per_batch=2,
        samples_per_identity=2,
        seed=11,
    )
    order = list(range(len(sample_ids)))[::-1]
    second = IdentityBatchSampler(
        sample_ids=[sample_ids[index] for index in order],
        labels=[labels[index] for index in order],
        identity_keys=identity_keys,
        identities_per_batch=2,
        samples_per_identity=2,
        seed=11,
    )
    reports = []
    for epoch in range(3):
        first.set_epoch(epoch)
        second.set_epoch(epoch)
        first_report = first.epoch_report()
        second_report = second.epoch_report()
        assert first_report == second_report
        assert first_report["epoch"] == epoch
        assert first_report["batch_count"] == 2
        reports.append(first_report["batch_sample_ids"])
    assert len({tuple(tuple(batch) for batch in report) for report in reports}) > 1

    other = IdentityBatchSampler(
        sample_ids=sample_ids,
        labels=labels,
        identity_keys=identity_keys,
        identities_per_batch=2,
        samples_per_identity=2,
        seed=12,
    )
    assert other.epoch_report(0)["batch_sample_ids"] != first.epoch_report(0)["batch_sample_ids"]


def test_identity_batch_sampler_supports_non_divisible_identity_counts():
    identity_keys = {index: ("obj", f"I{index}") for index in range(4)}
    sample_ids = [f"i{index}-{sample}" for index in range(4) for sample in range(4)]
    labels = [index for index in range(4) for _ in range(4)]
    sampler = IdentityBatchSampler(
        sample_ids=sample_ids,
        labels=labels,
        identity_keys=identity_keys,
        identities_per_batch=3,
        samples_per_identity=2,
        seed=3,
    )
    report = sampler.epoch_report(0)
    assert len(sampler) == 2
    assert report["batch_count"] == 2
    assert report["used_sample_count"] == 12
    assert report["unused_sample_count"] == 4
    assert sum(len(row["groups"]) for row in report["leftover_complete_groups"]) == 2
    assert report["conservation"]["used_plus_unused_equals_total"] is True
    for batch in list(sampler):
        batch_labels = [labels[index] for index in batch]
        assert len(batch) == 6
        assert len(set(batch_labels)) == 3
        assert {batch_labels.count(label) for label in set(batch_labels)} == {2}


def test_identity_batch_sampler_rejects_invalid_configuration_and_epochs():
    sample_ids, labels, identity_keys = _sampler_args()
    with pytest.raises(ConfigError, match=">= 2"):
        IdentityBatchSampler(
            sample_ids=sample_ids,
            labels=labels,
            identity_keys=identity_keys,
            identities_per_batch=1,
            samples_per_identity=2,
        )
    with pytest.raises(ConfigError, match=">= 2"):
        IdentityBatchSampler(
            sample_ids=sample_ids,
            labels=labels,
            identity_keys=identity_keys,
            identities_per_batch=2,
            samples_per_identity=1,
        )
    with pytest.raises(ConfigError, match="至少需要"):
        IdentityBatchSampler(
            sample_ids=["a1", "a2", "b1"],
            labels=[0, 0, 1],
            identity_keys={0: ("obj", "A"), 1: ("obj", "B")},
            identities_per_batch=2,
            samples_per_identity=2,
        )
    with pytest.raises(ConfigError, match="唯一"):
        IdentityBatchSampler(
            sample_ids=["a1", "a1", "a2", "a3"],
            labels=[0, 0, 0, 0],
            identity_keys={0: ("obj", "A")},
            identities_per_batch=2,
            samples_per_identity=2,
        )
    with pytest.raises(ConfigError, match="数量"):
        IdentityBatchSampler(
            sample_ids=sample_ids,
            labels=labels[:-1],
            identity_keys=identity_keys,
            identities_per_batch=2,
            samples_per_identity=2,
        )
    with pytest.raises(ConfigError, match="身份标识"):
        IdentityBatchSampler(
            sample_ids=sample_ids,
            labels=[99] * len(sample_ids),
            identity_keys=identity_keys,
            identities_per_batch=2,
            samples_per_identity=2,
        )
    with pytest.raises(ConfigError, match="整数"):
        IdentityBatchSampler(
            sample_ids=sample_ids,
            labels=[str(label) for label in labels],
            identity_keys=identity_keys,
            identities_per_batch=2,
            samples_per_identity=2,
        )
    sampler = IdentityBatchSampler(
        sample_ids=sample_ids,
        labels=labels,
        identity_keys=identity_keys,
        identities_per_batch=2,
        samples_per_identity=2,
    )
    for bad_epoch in (-1, True, 1.5, "1"):
        with pytest.raises(ConfigError, match="非负整数"):
            sampler.set_epoch(bad_epoch)
        with pytest.raises(ConfigError, match="非负整数"):
            sampler.epoch_report(bad_epoch)


def test_batch_hard_metric_loss_hand_calculated_valid_active_and_zero():
    labels = [0, 0, 1, 1]
    ids = ["a1", "a2", "b1", "b2"]
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    active = _batch_hard_metric_loss(embeddings, labels, ids, margin=0.2)
    assert active["stats"] == {
        "anchors": 4,
        "valid_anchors": 4,
        "active_anchors": 4,
        "missing_positive": 0,
        "missing_negative": 0,
        "margin": 0.2,
        "ignored_pairs_in_batch": 0,
    }
    assert active["loss"].item() == pytest.approx(1.2)

    zero_embeddings = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True
    )
    zero = _batch_hard_metric_loss(zero_embeddings, labels, ids, margin=0.5)
    assert zero["stats"]["valid_anchors"] == 4
    assert zero["stats"]["active_anchors"] == 0
    assert zero["loss"].item() == 0.0
    assert zero["loss"].requires_grad is True

    missing = _batch_hard_metric_loss(
        active["loss"].new_tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]]),
        [0, 1, 2, 2],
        ["x0", "x1", "x2", "x3"],
        margin=0.2,
    )
    assert missing["stats"]["missing_positive"] == 2
    assert missing["stats"]["missing_negative"] == 0
    assert missing["stats"]["valid_anchors"] == 2

    with pytest.raises(ExtensionError, match="valid_anchors"):
        _batch_hard_metric_loss(
            zero_embeddings,
            [0, 0, 0, 0],
            ids,
            margin=0.2,
        )
    with pytest.raises(ExtensionError, match="margin"):
        _batch_hard_metric_loss(zero_embeddings, labels, ids, margin=2.1)
    with pytest.raises(ExtensionError, match="零向量"):
        _batch_hard_metric_loss(torch.zeros((4, 2)), labels, ids, margin=0.2)


def test_batch_hard_metric_loss_uses_ignore_pairs_and_stable_ties():
    labels = [0, 0, 1, 1]
    ids = ["a1", "a2", "b1", "b2"]
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    ignored = _batch_hard_metric_loss(
        embeddings, labels, ids, margin=0.2, ignore_pairs={"a2": ("b1",)}
    )
    assert ignored["stats"]["ignored_pairs_in_batch"] == 1
    assert ignored["stats"]["valid_anchors"] == 4
    assert ignored["stats"]["missing_positive"] == 0
    assert ignored["loss"].item() == pytest.approx(0.7)

    same_identity_ignore = _batch_hard_metric_loss(
        embeddings, labels, ids, margin=0.2, ignore_pairs={"a1": ("a2",)}
    )
    assert same_identity_ignore["stats"]["ignored_pairs_in_batch"] == 1
    assert same_identity_ignore["stats"]["valid_anchors"] == 2
    assert same_identity_ignore["stats"]["missing_positive"] == 2
    assert same_identity_ignore["loss"].item() == pytest.approx(1.2)

    with pytest.raises(ExtensionError, match="valid_anchors"):
        _batch_hard_metric_loss(
            embeddings,
            labels,
            ids,
            margin=0.2,
            ignore_pairs={"a1": ("a2",), "b1": ("b2",)},
        )

    tie_embeddings = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], requires_grad=True
    )
    tie = _batch_hard_metric_loss(
        tie_embeddings,
        [0, 0, 1, 2],
        ["anchor", "positive", "neg_b", "neg_a"],
        margin=2.0,
    )
    # Only the two label-0 anchors are valid. Both see two equidistant negatives;
    # the smaller stable sample_id ("neg_a", index 3) must be selected.
    assert tie["stats"]["valid_anchors"] == 2
    assert tie["loss"].item() == pytest.approx(1.0)
    tie["loss"].backward()
    assert tie_embeddings.grad[3].abs().sum().item() > 0.0
    assert tie_embeddings.grad[2].abs().sum().item() == 0.0


class _Recorder(Callback):
    def __init__(self):
        self.initial_state = None
        self.epochs = []
        self.reports = {}
        self.train_batches = {}
        self.val_batches = {}

    def on_train_begin(self, trainer):
        self.initial_state = {
            key: value.detach().cpu().clone() for key, value in trainer.model.state_dict().items()
        }

    def on_epoch_begin(self, trainer, epoch):
        self.epochs.append(epoch)
        sampler = getattr(trainer.train_loader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "epoch_report"):
            self.reports[epoch] = sampler.epoch_report()
        self.train_batches[epoch] = []
        self.val_batches[epoch] = []

    def on_batch_begin(self, trainer, batch_idx, mode, batch=None):
        if batch is None or trainer.current_epoch not in self.train_batches:
            return
        if mode == "train":
            self.train_batches[trainer.current_epoch].append(list(batch["sample_id"]))
        else:
            self.val_batches[trainer.current_epoch].append(list(batch["sample_id"]))


class _StopAfter(Callback):
    def __init__(self, epoch):
        self.target_epoch = epoch

    def on_epoch_end(self, trainer, epoch, logs):
        if epoch == self.target_epoch:
            trainer.stop_training = True


def _patch_callbacks(monkeypatch, recorder, *, stop_after=None):
    original = training_builder.build_callbacks

    def patched(cfg, work_dir=None):
        callbacks = original(cfg, work_dir)
        callbacks.append(recorder)
        if stop_after is not None:
            callbacks.append(_StopAfter(stop_after))
        return callbacks

    monkeypatch.setattr(training_builder, "build_callbacks", patched)


def _direct_task(cfg, *, ignore_pairs=None):
    dataset = SimpleNamespace(training_ignore_pairs=ignore_pairs or {})
    return SimpleNamespace(
        _cfg=cfg,
        _retrieval_runtime={"datasets": {"train": dataset}},
        to_device=lambda value, device: value,
    )


def _count_calls(model):
    calls = {"encode": 0, "head": 0}
    original_encode = model._encode

    def encode(images):
        calls["encode"] += 1
        return original_encode(images)

    model._encode = encode
    if model.head is not None:
        model.head.register_forward_hook(
            lambda _module, _inputs, _output: calls.__setitem__("head", calls["head"] + 1)
        )
    return calls


def _direct_batch(labels, sample_ids):
    return {
        "image": torch.randn(len(sample_ids), 3, 32, 32),
        "label": torch.tensor(labels, dtype=torch.long),
        "sample_id": list(sample_ids),
    }


def test_direct_training_step_objectives_and_single_forward():
    cfg_metric = _config(
        {
            "spec": "unused.yaml",
            "train_identities": ["A", "B"],
        },
        head=True,
        objective={"type": "metric", "margin": 0.2},
    )
    torch.manual_seed(0)
    model = build_model(copy.deepcopy(cfg_metric["model"]))
    calls = _count_calls(model)
    task = _direct_task(cfg_metric)
    batch = _direct_batch([0, 0, 1, 1], ["a1", "a2", "b1", "b2"])
    metric = _training_step(task, model, batch, "cpu")
    assert set(metric) == {
        "loss",
        "metric_loss",
        "valid_anchors",
        "active_anchors",
        "missing_positive",
        "missing_negative",
    }
    assert calls == {"encode": 1, "head": 0}
    assert metric["loss"].item() == metric["metric_loss"].item()
    assert task._last_objective_stats["objective"] == "metric"

    cfg_joint = _config(
        {"spec": "unused.yaml", "train_identities": ["A", "B"]},
        head=True,
        objective={"type": "joint", "margin": 0.2, "metric_weight": 0.25},
    )
    torch.manual_seed(0)
    joint_model = build_model(copy.deepcopy(cfg_joint["model"]))
    joint_calls = _count_calls(joint_model)
    joint_task = _direct_task(cfg_joint)
    joint = _training_step(joint_task, joint_model, batch, "cpu")
    assert set(joint) == {
        "loss",
        "ce_loss",
        "metric_loss",
        "acc",
        "valid_anchors",
        "active_anchors",
        "missing_positive",
        "missing_negative",
    }
    assert joint_calls == {"encode": 1, "head": 1}
    assert joint["loss"].item() == pytest.approx(
        joint["ce_loss"].item() + 0.25 * joint["metric_loss"].item()
    )
    assert joint_calls["encode"] == 1 and joint_calls["head"] == 1
    assert all(
        value.shape == torch.Size([]) for value in (joint["loss"], joint["ce_loss"], joint["acc"])
    )
    joint["loss"].backward()
    graded = [
        parameter.grad for parameter in joint_model.parameters() if parameter.grad is not None
    ]
    assert graded and all(torch.isfinite(grad).all() for grad in graded)
    assert any(bool((grad != 0).any()) for grad in graded)

    invalid_batch = _direct_batch([0, 0, 0, 0], ["a1", "a2", "b1", "b2"])
    joint_model.zero_grad(set_to_none=True)
    joint_calls = _count_calls(joint_model)
    with pytest.raises(ExtensionError, match="没有合法有效锚点"):
        _training_step(joint_task, joint_model, invalid_batch, "cpu")
    assert joint_calls["encode"] == 1
    assert joint_calls["head"] == 0

    cfg_supervised = _config(
        {"spec": "unused.yaml", "train_identities": ["A", "B"]},
        head=True,
        objective=None,
    )
    supervised_model = build_model(copy.deepcopy(cfg_supervised["model"]))
    supervised_calls = _count_calls(supervised_model)
    supervised_task = _direct_task(cfg_supervised)
    supervised = _training_step(supervised_task, supervised_model, batch, "cpu")
    assert set(supervised) == {"loss", "acc"}
    assert supervised_calls == {"encode": 1, "head": 1}


def test_dataset_ignore_pairs_require_enabled_protocol_and_train_endpoints(tmp_path):
    relations = (
        ("ignore_pair", "a1", "a2"),
        ("ignore_pair", "a3", "v1"),
        ("ignore_pair", "v1", "v2"),
        ("positive_pair", "a1", "a3"),
        ("negative_pair", "a1", "b1"),
    )
    enabled_case = _make_case(
        tmp_path / "enabled",
        protocol=True,
        pair_relations=True,
        relations=relations,
    )
    disabled_case = _make_case(
        tmp_path / "disabled",
        protocol=True,
        pair_relations=False,
        relations=relations,
    )
    no_protocol_case = _make_case(
        tmp_path / "no-protocol",
        protocol=False,
        relations=relations,
    )
    for case in (enabled_case, disabled_case, no_protocol_case):
        cfg = _config(case, head=True)
        train_dataset = build_retrieval_dataset(cfg, "train")
        val_dataset = build_retrieval_dataset(cfg, "val")
        assert train_dataset.training_relation_report["relation_types"] == [
            "ignore_pair",
            "negative_pair",
            "positive_pair",
        ]
        assert val_dataset.training_ignore_pairs == {}
        if case is enabled_case:
            assert train_dataset.training_ignore_pairs == {
                "a1": ("a2",),
                "a2": ("a1",),
            }
            report = train_dataset.training_relation_report
            assert report["pair_relations"] is True
            assert report["pair_relations_source"] == "protocols.retrieval.pair_relations"
            assert report["ignore_pairs_in_train"] == [["a1", "a2"]]
            assert report["ignored_relations_outside_train"] == 2
            assert train_dataset.retrieval_context["pair_relations"] is True
            assert (
                train_dataset.retrieval_context["pair_relations_source"]
                == "protocols.retrieval.pair_relations"
            )
        elif case is disabled_case:
            assert train_dataset.training_ignore_pairs == {}
            report = train_dataset.training_relation_report
            assert report["pair_relations"] is False
            assert report["pair_relations_source"] == "protocols.retrieval.pair_relations"
            assert report["ignored_relations_outside_train"] == 0
            assert train_dataset.retrieval_context["pair_relations"] is False
        else:
            assert train_dataset.training_ignore_pairs == {}
            report = train_dataset.training_relation_report
            assert report["pair_relations"] is False
            assert report["pair_relations_source"] == "missing_protocol"
            assert report["ignored_relations_outside_train"] == 0


def test_metric_headless_training_sampler_loader_eval_extract_and_checks(tmp_path, monkeypatch):
    case = _make_case(tmp_path / "case")
    sampler = {
        "type": "identity_batch",
        "identities_per_batch": 2,
        "samples_per_identity": 2,
    }
    cfg = _config(
        case,
        head=False,
        batch_size=2,
        num_epochs=2,
        objective={"type": "metric", "margin": 0.2},
        sampler=sampler,
    )
    recorder = _Recorder()
    _patch_callbacks(monkeypatch, recorder)
    result = train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "work"))
    trainer = result["trainer"]
    task = trainer.task
    work_dir = result["work_dir"]
    last = str(Path(work_dir) / "checkpoints" / "last.pt")

    assert result["model"].head is None
    assert len(trainer.train_loader) == 2
    assert trainer.train_loader.batch_sampler.__class__.__name__ == "IdentityBatchSampler"
    assert len(trainer.train_loader.batch_sampler) == 2
    assert len(trainer.val_loader) == 2  # 3 val samples at batch_size=2, last batch kept
    assert trainer.global_step == 4  # 2 fixed batches × 2 epochs
    assert len(trainer.history) == 2
    for epoch in (0, 1):
        assert recorder.epochs[epoch] == epoch
        report = recorder.reports[epoch]
        assert report["batch_count"] == 2
        assert len(recorder.train_batches[epoch]) == 2
        assert [len(batch) for batch in recorder.train_batches[epoch]] == [4, 4]
        assert [len(batch) for batch in recorder.val_batches[epoch]] == [2, 1]
        assert recorder.train_batches[epoch] == report["batch_sample_ids"]
        used = {sample_id for batch in recorder.train_batches[epoch] for sample_id in batch}
        assert used == set(report["used_sample_ids"])
        assert used.isdisjoint(report["unused_sample_ids"])
        for batch in recorder.train_batches[epoch]:
            assert len(set(batch)) == 4
    assert trainer.history[0]["train_valid_anchors"] == 4.0
    assert trainer.history[0]["train_missing_positive"] == 0.0
    assert trainer.history[0]["train_missing_negative"] == 0.0
    assert all(math.isfinite(trainer.history[epoch]["train_loss"]) for epoch in (0, 1))
    assert trainer.optimizer is not None and trainer.optimizer.state
    changed = [
        key
        for key, value in trainer.model.state_dict().items()
        if recorder.initial_state[key].shape == value.shape
        and not torch.equal(recorder.initial_state[key].cpu(), value.detach().cpu())
    ]
    assert changed
    train_dataset = task._retrieval_runtime["datasets"]["train"]
    assert train_dataset.retrieval_context["objective"]["type"] == "metric"
    assert train_dataset.retrieval_context["sampler"] == sampler
    assert task._last_objective_stats["objective"] == "metric"

    val_report = evaluate_from_config(copy.deepcopy(cfg), last, split="val", trusted=True)
    assert val_report.sample_count == 3
    assert set(val_report.sample_ids) == set(case["val_ids"])
    expected_metrics = {
        "retrieval.recall@1",
        "retrieval.recall@2",
        "retrieval.mAP",
        "reid.cmc@1",
        "reid.cmc@2",
        "reid.mAP",
    }
    assert expected_metrics == set(val_report.metrics)
    assert "verification.tar@far" not in val_report.metrics
    assert val_report.coverage["sample_ids_match_expected"] is True
    assert val_report.coverage["retrieval_denominators"] == {"recall": 3, "mAP": 2}

    extracted = extract_embeddings(cfg, checkpoint=last, split="val", trusted=True)
    assert extracted["kind"] == "retrieval_embeddings"
    assert extracted["provenance"]["entry"] == "embed"
    assert [item["sample_id"] for item in extracted["records"]] == case["val_ids"]
    assert extracted["provenance"]["embedding_dim"] == 4
    assert extracted["provenance"]["model_weights_sha256"]


def test_metric_training_applies_ignore_pair_only_when_protocol_enabled(tmp_path):
    case = _make_case(
        tmp_path / "case",
        train_ids=(("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B"), ("c1", "C"), ("c2", "C")),
        protocol=True,
        pair_relations=True,
        relations=(("ignore_pair", "a1", "a2"),),
    )
    cfg = _config(
        case,
        head=False,
        objective={"type": "metric", "margin": 0.2},
        sampler={
            "type": "identity_batch",
            "identities_per_batch": 3,
            "samples_per_identity": 2,
        },
    )
    result = train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "work"))
    trainer = result["trainer"]
    assert len(trainer.train_loader) == 1
    assert trainer.global_step == 1
    stats = trainer.history[0]
    assert stats["train_valid_anchors"] == 4.0
    assert stats["train_missing_positive"] == 2.0
    assert stats["train_missing_negative"] == 0.0
    assert trainer.task._last_objective_stats["ignored_pairs_in_batch"] == 1
    train_dataset = trainer.task._retrieval_runtime["datasets"]["train"]
    assert train_dataset.training_ignore_pairs == {"a1": ("a2",), "a2": ("a1",)}

    # The same relation with the protocol switch off must not change training labels.
    disabled_case = _make_case(
        tmp_path / "disabled",
        train_ids=(("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B"), ("c1", "C"), ("c2", "C")),
        protocol=True,
        pair_relations=False,
        relations=(("ignore_pair", "a1", "a2"),),
    )
    disabled_cfg = copy.deepcopy(cfg)
    disabled_cfg["data"]["spec"] = str(disabled_case["spec"])
    disabled = train_from_config(disabled_cfg, work_dir=str(tmp_path / "disabled-work"))
    disabled_stats = disabled["trainer"].history[0]
    assert disabled_stats["train_valid_anchors"] == 6.0
    assert disabled_stats["train_missing_positive"] == 0.0


def test_joint_training_integration_and_resume_matches_continuous(tmp_path, monkeypatch):
    case = _make_case(tmp_path / "case")
    sampler = {
        "type": "identity_batch",
        "identities_per_batch": 2,
        "samples_per_identity": 2,
    }
    cfg = _config(
        case,
        head=True,
        batch_size=2,
        num_epochs=2,
        objective={"type": "joint", "margin": 0.2, "metric_weight": 0.5},
        sampler=sampler,
    )
    continuous_recorder = _Recorder()
    _patch_callbacks(monkeypatch, continuous_recorder)
    continuous = train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "continuous"))
    continuous_trainer = continuous["trainer"]
    assert len(continuous_trainer.train_loader) == 2
    assert continuous_trainer.global_step == 4
    assert continuous_recorder.epochs == [0, 1]
    assert len(continuous_trainer.history) == 2
    for epoch in (0, 1):
        history = continuous_trainer.history[epoch]
        assert math.isfinite(history["train_loss"])
        assert math.isfinite(history["train_ce_loss"])
        assert math.isfinite(history["train_metric_loss"])
        assert history["train_loss"] == pytest.approx(
            history["train_ce_loss"] + 0.5 * history["train_metric_loss"]
        )
        assert history["train_valid_anchors"] == 4.0
        assert (
            continuous_recorder.train_batches[epoch]
            == continuous_recorder.reports[epoch]["batch_sample_ids"]
        )
    assert continuous_trainer.optimizer is not None and continuous_trainer.optimizer.state
    assert continuous_recorder.initial_state is not None

    # Interrupt after epoch 0, then resume the same config/checkpoint.  The
    # callback patch only adds a stop flag; checkpoint metadata and config hash
    # are exactly those of the continuous run.
    interrupted_recorder = _Recorder()
    _patch_callbacks(monkeypatch, interrupted_recorder, stop_after=0)
    interrupted = train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "interrupted"))
    assert interrupted["trainer"].current_epoch == 0
    assert interrupted["trainer"].global_step == 2
    interrupted_last = Path(interrupted["work_dir"]) / "checkpoints" / "last.pt"
    assert interrupted_last.is_file()
    assert interrupted_recorder.reports[0] == continuous_recorder.reports[0]

    resumed_recorder = _Recorder()
    _patch_callbacks(monkeypatch, resumed_recorder)
    resumed = train_from_config(
        copy.deepcopy(cfg),
        work_dir=str(tmp_path / "resumed"),
        resume=str(interrupted_last),
    )
    resumed_trainer = resumed["trainer"]
    assert resumed["resume_from"] == str(interrupted_last)
    assert resumed_trainer.current_epoch == 1
    assert resumed_recorder.epochs == [1]
    assert resumed_trainer.global_step == 4
    assert resumed_trainer.history[1]["train_loss"] == pytest.approx(
        continuous_trainer.history[1]["train_loss"]
    )
    for epoch in (0, 1):
        expected = continuous_recorder.reports[epoch]
        actual = (
            interrupted_recorder.reports[epoch] if epoch == 0 else resumed_recorder.reports[epoch]
        )
        assert actual["batch_sample_ids"] == expected["batch_sample_ids"]
        assert actual["batch_identities"] == expected["batch_identities"]
        assert actual["batch_count"] == expected["batch_count"]
        assert actual["unused_sample_ids"] == expected["unused_sample_ids"]
        expected_batches = (
            interrupted_recorder.train_batches[epoch]
            if epoch == 0
            else resumed_recorder.train_batches[epoch]
        )
        assert expected_batches == continuous_recorder.train_batches[epoch]
    continuous_state = continuous_trainer.model.state_dict()
    resumed_state = resumed_trainer.model.state_dict()
    assert continuous_state.keys() == resumed_state.keys()
    for key in continuous_state:
        assert torch.allclose(continuous_state[key], resumed_state[key], atol=1e-7, rtol=0)
    assert continuous_trainer.global_step == resumed_trainer.global_step


def test_metric_config_with_head_is_valid_but_unused(tmp_path, monkeypatch):
    case = _make_case(tmp_path / "case")
    cfg = _config(
        case,
        head=True,
        objective={"type": "metric", "margin": 0.2},
        sampler={
            "type": "identity_batch",
            "identities_per_batch": 2,
            "samples_per_identity": 2,
        },
    )
    options = _retrieval_options(cfg)
    assert options["objective"]["type"] == "metric"
    assert options["objective"]["margin"] == 0.2
    assert options["sampler"]["identities_per_batch"] == 2
    recorder = _Recorder()
    _patch_callbacks(monkeypatch, recorder)
    result = train_from_config(copy.deepcopy(cfg), work_dir=str(tmp_path / "work"))
    assert result["model"].head is not None
    assert len(result["trainer"].train_loader) == 2
    assert result["trainer"].global_step == 2
    assert math.isfinite(result["trainer"].history[0]["train_loss"])
    assert result["trainer"].history[0]["train_valid_anchors"] == 4.0
    state = result["trainer"].model.state_dict()
    head_keys = [key for key in state if key.startswith("head.")]
    assert head_keys
    for key in head_keys:
        assert torch.equal(recorder.initial_state[key], state[key].detach().cpu())
    changed_non_head = [
        key
        for key, value in state.items()
        if not key.startswith("head.")
        and not torch.equal(recorder.initial_state[key], value.detach().cpu())
    ]
    assert changed_non_head
