# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R embedding_model 配置 schema 与 retrieval 配置早拒矩阵。
"""S1-R config schema/validator tests (no dataset or model access)."""

import copy

import pytest

from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.training.tasks.retrieval import (
    _retrieval_options,
    validate_retrieval_config,
)

pytestmark = pytest.mark.unit


def _base():
    return {
        "task_type": "retrieval",
        "experiment_name": "s1r_config",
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
        "task": {
            "feature_space": "fs_semantic",
            "similarity": "cosine",
            "recall_at": [1, 5],
        },
        "data": {
            "dataset": "dvx",
            "spec": "/nonexistent/dvx_dataset.yaml",
            "image_size": 32,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "strategy": "auto",
            "devices": None,
            "amp": False,
            "export_best_onnx": False,
        },
    }


def _options(**mutations):
    cfg = copy.deepcopy(_base())
    for path, value in mutations.items():
        target = cfg
        parts = path.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        if value is _DELETE:
            target.pop(parts[-1], None)
        else:
            target[parts[-1]] = value
    return _retrieval_options(cfg)


_DELETE = object()


def test_embedding_model_schema_accepts_supervised_and_headless():
    supervised = _base()
    assert Config(supervised).validate_schema("retrieval", allowed_task_types=("retrieval",)) == []
    headless = copy.deepcopy(_base())
    headless["model"].pop("head")
    headless["model"].pop("num_classes")
    assert Config(headless).validate_schema("retrieval", allowed_task_types=("retrieval",)) == []


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"model.normalize": _DELETE}, "normalize 缺失"),
        ({"model.projection": _DELETE}, "projection 缺失"),
        ({"model.pooling": []}, "非空列表|必须是组件配置字典或非空列表"),
        ({"model.pooling": {"type": "not_registered"}}, "未注册"),
        ({"model.pooling": {"type": "mobilenetv3_backbone"}}, "属于 'backbones'"),
        ({"model.head": _DELETE, "model.num_classes": 2}, "需要同时提供 model.head"),
        ({"model.head.num_classes": 3}, "不一致"),
        (
            {"model.head": {"type": "cls_head"}, "model.num_classes": _DELETE},
            "缺少类别数",
        ),
        ({"model.pooling": {"type": "global_avg_pool", "extra": 1}}, "不是合法配置键"),
    ],
)
def test_embedding_model_schema_rejects_invalid_structure(mutation, match):
    cfg = copy.deepcopy(_base())
    for key, value in mutation.items():
        target = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        if value is _DELETE:
            target.pop(parts[-1], None)
        else:
            target[parts[-1]] = value
    with pytest.raises((ConfigError, ValueError), match=match):
        Config(cfg).validate_schema("retrieval", allowed_task_types=("retrieval",))


def test_retrieval_config_accepts_head_declared_classes_without_model_num_classes():
    cfg = copy.deepcopy(_base())
    cfg["model"].pop("num_classes")
    cfg["model"]["head"]["num_classes"] = 2
    options = _retrieval_options(cfg)
    assert options["expected_num_classes"] == 2


def test_retrieval_export_entry_is_zero_warning_and_structural_only():
    cfg = copy.deepcopy(_base())
    cfg["export"] = {"entry": "embed"}
    assert Config(cfg).validate_schema("retrieval", allowed_task_types=("retrieval",)) == []
    # Only structural registration; retrieval training still rejects auto export.
    assert _retrieval_options(cfg)["training"]["export_best_onnx"] is False
    for export, match in (
        ({}, "缺少 entry"),
        ({"entry": "logits"}, "embed"),
        ({"entry": "embed", "extra": 1}, "不支持键"),
        ("embed", "必须是字典"),
    ):
        bad = copy.deepcopy(_base())
        bad["export"] = export
        with pytest.raises((ConfigError, ValueError), match=match):
            Config(bad).validate_schema("retrieval", allowed_task_types=("retrieval",))
    # Non-retrieval tasks keep the old unknown-top-level warning/ignore behavior.
    old_task = {
        "task_type": "classification",
        "model": {"type": "linear_classifier", "num_classes": 2},
        "export": {"entry": "embed"},
    }
    warnings = Config(old_task).validate_schema("classification")
    assert any("export" in warning and "未知顶层" in warning for warning in warnings)


def test_embedding_model_does_not_loosen_other_models():
    cfg = Config(
        {
            "task_type": "classification",
            "model": {
                "type": "chain_model",
                "stages": [
                    {"role": "operator", "type": "conv2d", "in_channels": 3, "out_channels": 4}
                ],
                "pooling": {"type": "global_avg_pool"},
            },
        }
    )
    with pytest.raises((ConfigError, ValueError)):
        cfg.validate_schema("classification")


def test_retrieval_config_valid_defaults_and_data_root_compat():
    options = _options()
    assert options["feature_space"] == "fs_semantic"
    assert options["similarity"] == "cosine"
    assert options["recall_at"] == [1, 5]
    assert options["preprocessing"]["descriptor"]["crop"] is None
    assert options["preprocessing"]["descriptor"]["resize"]["interpolation"] == "INTER_LINEAR"
    # existing base.yaml carries data.root; it is inert for dvx and accepted
    options = _options(**{"data.root": "./data"})
    assert options["data"]["dataset"] == "dvx"
    assert _retrieval_options(
        {**_base(), "task": {"feature_space": "fs", "similarity": "cosine", "recall_at": None}}
    )["recall_at"] == [1, 5]


def test_preprocessing_fingerprint_tracks_full_descriptor_and_inputs():
    base = _options()
    changed_mean = _options(**{"data.mean": [0.1, 0.2, 0.3], "data.std": [0.4, 0.5, 0.6]})
    changed_size = _options(**{"data.image_size": 48})
    fingerprints = {
        base["preprocessing"]["fingerprint"],
        changed_mean["preprocessing"]["fingerprint"],
        changed_size["preprocessing"]["fingerprint"],
    }
    assert len(fingerprints) == 3
    descriptor = base["preprocessing"]["descriptor"]
    assert descriptor["decode"]["bgr_to_rgb"] is True
    assert descriptor["color"] == "RGB"
    assert descriptor["resize"]["interpolation"] == "INTER_LINEAR"
    assert descriptor["resize"]["aspect_ratio"] == "stretch"
    assert descriptor["resize"]["antialias"] is False
    assert descriptor["crop"] is None and descriptor["pad"] is None
    assert descriptor["normalization"]["scale"] == "1/255"
    assert descriptor["layout"] == "CHW" and descriptor["output_dtype"] == "float32"
    assert changed_mean["preprocessing"]["descriptor"]["normalization"]["mean"] == [0.1, 0.2, 0.3]
    assert changed_size["preprocessing"]["descriptor"]["resize"]["height"] == 48


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"task.feature_space": ""}, "feature_space"),
        ({"task.feature_space": _DELETE}, "feature_space"),
        ({"task.similarity": "l2"}, "similarity"),
        ({"task.similarity": _DELETE}, "similarity"),
        ({"task.recall_at": [1, 1]}, "不能重复"),
        ({"task.recall_at": [0]}, "正整数"),
        ({"task.recall_at": ["1"]}, "正整数"),
        ({"task.recall_at": []}, "非空正整数列表"),
        ({"task.threshold": "x"}, "有限数值"),
        ({"task.objective": {"type": "supervised", "margin": 0.2}}, "不适用/未知字段"),
        ({"task.objective": "supervised"}, "objective 必须"),
        ({"task.calibration_split": "cal"}, "calibration_split"),
        ({"task.unknown": 1}, "不支持的键"),
        ({"task.plugin": "evil"}, "不支持的键"),
    ],
)
def test_retrieval_task_keys_reject_unsupported_and_unknown(mutation, match):
    with pytest.raises(ConfigError, match=match):
        _options(**mutation)


def test_retrieval_calibration_config_validation_and_far_defaults():
    options = _options(**{"task.far": 0.25})
    assert options["far"] == 0.25
    assert options["calibration_spec"] is None
    options = _options(
        **{
            "task.far": 0.25,
            "task.calibration_spec": "/nonexistent/cal.yaml",
            "task.calibration_split": "val",
        }
    )
    assert options["calibration_spec"] == "/nonexistent/cal.yaml"
    assert options["calibration_split"] == "val"
    for mutation, match in (
        ({"task.far": -0.1}, "far"),
        ({"task.far": 1.1}, "far"),
        ({"task.far": "0.1"}, "有限数值"),
        ({"task.calibration_spec": "/x.yaml"}, "同时提供"),
        ({"task.calibration_split": "val"}, "同时提供"),
        ({"task.calibration_spec": "", "task.calibration_split": "val"}, "calibration_spec"),
        (
            {"task.calibration_spec": "/x.yaml", "task.calibration_split": "cal"},
            "calibration_split",
        ),
    ):
        with pytest.raises(ConfigError, match=match):
            _options(**mutation)


def test_headless_pipeline_options_allowed_but_training_requires_head():
    headless = copy.deepcopy(_base())
    headless["model"].pop("head")
    headless["model"].pop("num_classes")
    options = _retrieval_options(headless, require_supervised=False)
    assert options["expected_num_classes"] is None
    with pytest.raises(ConfigError, match="model.head"):
        _retrieval_options(headless, require_supervised=True)


def test_retrieval_accepts_explicit_supervised_objective():
    options = _options(**{"task.objective": {"type": "supervised"}})
    assert options["task"]["objective"] == "supervised"


def test_retrieval_r2_objective_and_sampler_defaults_and_explicit_forms():
    default = _options()
    assert default["objective"] == {
        "type": "supervised",
        "margin": None,
        "metric_weight": None,
        "explicit": False,
    }
    assert default["sampler"] is None
    assert default["task"]["objective"] == "supervised"

    metric = _options(**{"task.objective": {"type": "metric"}})
    assert metric["objective"] == {
        "type": "metric",
        "margin": 0.2,
        "metric_weight": None,
        "explicit": True,
    }
    assert metric["task"]["objective"] == "metric"

    joint = _options(
        **{
            "task.objective": {
                "type": "joint",
                "margin": 0,
                "metric_weight": 2,
            }
        }
    )
    assert joint["objective"] == {
        "type": "joint",
        "margin": 0.0,
        "metric_weight": 2.0,
        "explicit": True,
    }
    assert joint["task"]["objective"] == "joint"

    sampler = {
        "type": "identity_batch",
        "identities_per_batch": 4,
        "samples_per_identity": 2,
    }
    sampled = _options(**{"task.sampler": sampler})
    assert sampled["sampler"] == sampler
    assert sampled["sampler"] is not sampler
    assert sampled["task"]["objective"] == "supervised"

    explicit_defaults = _options(**{"task.objective": None, "task.sampler": None})
    assert explicit_defaults["objective"]["type"] == "supervised"
    assert explicit_defaults["sampler"] is None


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"task.sampler": "identity_batch"}, "task.sampler 必须是映射"),
        (
            {"task.sampler": {"type": "identity_batch", "identities_per_batch": 2}},
            "缺少 samples_per_identity",
        ),
        (
            {
                "task.sampler": {
                    "type": "identity_batch",
                    "identities_per_batch": 2,
                    "samples_per_identity": 2,
                    "extra": 1,
                }
            },
            "不支持的键",
        ),
        (
            {
                "task.sampler": {
                    "type": "random",
                    "identities_per_batch": 2,
                    "samples_per_identity": 2,
                }
            },
            "不受支持",
        ),
        (
            {
                "task.sampler": {
                    "type": "identity_batch",
                    "identities_per_batch": 1,
                    "samples_per_identity": 2,
                }
            },
            ">= 2",
        ),
        (
            {
                "task.sampler": {
                    "type": "identity_batch",
                    "identities_per_batch": 2,
                    "samples_per_identity": True,
                }
            },
            ">= 2",
        ),
        (
            {
                "task.sampler": {
                    "type": "identity_batch",
                    "identities_per_batch": 2.0,
                    "samples_per_identity": 2,
                }
            },
            ">= 2",
        ),
        ({"task.objective": ["metric"]}, "task.objective 必须是"),
        ({"task.objective": {}}, "缺少 type"),
        ({"task.objective": {"type": "triplet"}}, "不受支持"),
        (
            {"task.objective": {"type": "supervised", "metric_weight": 1.0}},
            "不适用/未知字段",
        ),
        (
            {"task.objective": {"type": "metric", "metric_weight": 1.0}},
            "不适用/未知字段",
        ),
        (
            {"task.objective": {"type": "joint", "unknown": 1}},
            "不适用/未知字段",
        ),
        (
            {"task.objective": {"type": "metric", "margin": "0.2"}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "metric", "margin": True}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "metric", "margin": float("nan")}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "metric", "margin": -0.1}},
            "margin 必须在",
        ),
        (
            {"task.objective": {"type": "metric", "margin": 2.1}},
            "margin 必须在",
        ),
        (
            {"task.objective": {"type": "joint", "metric_weight": "1"}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "joint", "metric_weight": True}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "joint", "metric_weight": float("inf")}},
            "有限数值",
        ),
        (
            {"task.objective": {"type": "joint", "metric_weight": 0}},
            "> 0",
        ),
        (
            {"task.objective": {"type": "joint", "metric_weight": -1}},
            "> 0",
        ),
    ],
)
def test_retrieval_r2_rejects_invalid_objective_and_sampler(mutation, match):
    with pytest.raises(ConfigError, match=match):
        _options(**mutation)


def test_retrieval_r2_metric_allows_headless_while_supervised_joint_require_head():
    headless = copy.deepcopy(_base())
    headless["model"].pop("head")
    headless["model"].pop("num_classes")
    metric = _retrieval_options(
        {**headless, "task": {**headless["task"], "objective": {"type": "metric"}}}
    )
    assert metric["expected_num_classes"] is None
    assert metric["objective"]["type"] == "metric"

    for objective_type in ("supervised", "joint"):
        cfg = copy.deepcopy(headless)
        cfg["task"]["objective"] = {"type": objective_type}
        with pytest.raises(ConfigError, match="objective"):
            _retrieval_options(cfg, require_supervised=False)
    with pytest.raises(ConfigError, match="model.head"):
        _retrieval_options(headless)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"model.type": "linear_classifier"}, "model.type: embedding_model"),
        ({"model.head": _DELETE}, "model.head"),
        ({"model.num_classes": _DELETE}, "类别数"),
        ({"model.num_classes": 0}, "正整数"),
        ({"model.head.num_classes": 3}, "不一致"),
        ({"data.dataset": "custom"}, "data.dataset: dvx"),
        ({"data.spec": _DELETE}, "data.spec"),
        ({"data.image_size": _DELETE}, "显式提供 data.image_size"),
        ({"data.image_size": 0}, "正整数"),
        ({"data.mean": [1, 2]}, "长度应为 3"),
        ({"data.std": [0, 1, 1]}, "正数"),
        ({"data.split": "train"}, "不支持键"),
        ({"data.synthetic": True}, "不支持键"),
        ({"training.amp": True}, "amp"),
        ({"training.strategy": "ddp"}, "strategy"),
        ({"training.strategy": "mystery"}, "strategy"),
        ({"training.devices": [0]}, "devices"),
        ({"training.export_best_onnx": True}, "export_best_onnx"),
        ({"loss": {"type": "cross_entropy"}}, "顶层 loss"),
        ({"metrics": [{"type": "accuracy"}]}, "顶层 metrics"),
    ],
)
def test_retrieval_rejects_bad_model_data_training_before_io(mutation, match):
    with pytest.raises(ConfigError, match=match):
        _options(**mutation)


def test_retrieval_config_validator_does_not_read_spec_or_register_tasks():
    cfg = _base()  # data.spec points to a nonexistent path; validation must not open it
    validate_retrieval_config(Config(cfg))
