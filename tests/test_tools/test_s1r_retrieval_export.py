# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 向量 ONNX 导出：embed 计划、sidecar/预处理同源、trusted 与旧 infer 拒绝。
"""S1-R retrieval ONNX export tests (headless vector model)."""

from __future__ import annotations

import copy
import functools
import json

import numpy as np
import pytest
import torch
import yaml

from dvisionix.assembly import _resolve_tool_task
from dvisionix.config import Config
from dvisionix.errors import CheckpointError, ConfigError
from dvisionix.models import MODELS, EmbeddingModel, build_model
from dvisionix.training.tasks.retrieval import build_preprocessing_spec
from tests.fixtures.isolated_models import IsolatedSimpleCNN
from tools import export as export_tool

pytestmark = pytest.mark.integration


class _ExportSubclassEmbeddingModel(EmbeddingModel):
    """Registered subclass used to verify registry-target (not literal) detection."""


def _remove_model_alias(alias):
    MODELS._registry.pop(alias, None)
    MODELS._roles.pop(alias, None)


def _config(tmp_path, *, export_entry="embed"):
    cfg = {
        "task_type": "retrieval",
        "experiment_name": "export",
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
        },
        "task": {"feature_space": "export_fs", "similarity": "cosine", "recall_at": [1, 2]},
        "data": {
            "dataset": "dvx",
            "spec": str(tmp_path / "unused_spec.yaml"),
            "image_size": 32,
            "mean": [0.1, 0.2, 0.3],
            "std": [0.4, 0.5, 0.6],
        },
        "training": {"num_epochs": 1, "batch_size": 2, "device": "cpu"},
    }
    if export_entry is not None:
        cfg["export"] = {"entry": export_entry}
    return cfg


def _write_config(tmp_path, cfg, name="config.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(path)


def _state(path, *, tweak=False):
    model = build_model({k: v for k, v in _config(path.parent)["model"].items()})
    state = model.state_dict()
    if tweak:
        first = next(iter(state))
        state[first] = state[first] + 0.001
    torch.save(state, path)
    return state


def test_retrieval_export_uses_embed_plan_and_same_preprocessing(tmp_path):
    cfg = _config(tmp_path)
    config_path = _write_config(tmp_path, cfg)
    ckpt = tmp_path / "model.pt"
    torch.save(
        {k: v for k, v in build_model(copy.deepcopy(cfg["model"])).state_dict().items()}, ckpt
    )
    out = tmp_path / "embed.onnx"
    export_tool.main(
        [
            "--config",
            config_path,
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
            "--dynamic-batch",
            "--device",
            "cpu",
        ]
    )
    assert out.is_file() and (tmp_path / "embed.onnx.json").is_file()
    sidecar = json.loads((tmp_path / "embed.onnx.json").read_text(encoding="utf-8"))
    assert sidecar["input_names"] == ["image"]
    assert sidecar["output_names"] == ["embedding"]
    extra = sidecar["extra"]
    assert extra["entry"] == "embed"
    assert extra["feature_space"] == "export_fs"
    assert extra["embedding_dim"] == 4
    assert extra["similarity"] == "cosine" and extra["normalization"] == "l2"
    assert extra["model_weights_sha256"]
    assert (
        extra["preprocessing"]["fingerprint"]
        == build_preprocessing_spec(32, (0.1, 0.2, 0.3), (0.4, 0.5, 0.6))["fingerprint"]
    )
    assert sidecar["preprocess"]["extra"]["fingerprint"] == extra["preprocessing"]["fingerprint"]
    # No training class scores, threshold or index are exported.
    assert "threshold" not in extra and "index" not in extra and "class_scores" not in extra
    assert "logits" not in sidecar["output_names"]


def test_metric_headless_config_with_sampler_exports_embed(tmp_path):
    cfg = _config(tmp_path)
    cfg["task"]["objective"] = {"type": "metric", "margin": 0.2}
    cfg["task"]["sampler"] = {
        "type": "identity_batch",
        "identities_per_batch": 2,
        "samples_per_identity": 2,
    }
    config_path = _write_config(tmp_path, cfg, name="metric-config.yaml")
    checkpoint = tmp_path / "metric.pt"
    torch.save(
        {k: v for k, v in build_model(copy.deepcopy(cfg["model"])).state_dict().items()},
        checkpoint,
    )
    output = tmp_path / "metric.onnx"
    export_tool.main(
        [
            "--config",
            config_path,
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ]
    )
    assert output.is_file() and (tmp_path / "metric.onnx.json").is_file()
    sidecar = json.loads((tmp_path / "metric.onnx.json").read_text(encoding="utf-8"))
    assert sidecar["input_names"] == ["image"]
    assert sidecar["output_names"] == ["embedding"]
    assert sidecar["extra"]["entry"] == "embed"
    assert sidecar["extra"]["embedding_dim"] == 4


def test_retrieval_export_reads_trusted_full_checkpoint_and_infer_stays_rejected(tmp_path):
    cfg = _config(tmp_path)
    config_path = _write_config(tmp_path, cfg)
    state = build_model(copy.deepcopy(cfg["model"])).state_dict()
    ckpt = tmp_path / "trainer.pt"
    torch.save(
        {
            "model_state_dict": state,
            "schema_version": 2,
            "optimizer_state_dict": {},
            "rng_state": {"cpu": np.random.RandomState(0).get_state()},
        },
        ckpt,
    )
    out = tmp_path / "trusted.onnx"
    # Full Trainer checkpoint carries numpy RNG -> unsafe load must fail before export.
    with pytest.raises(CheckpointError, match="--trusted"):
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(ckpt),
                "--output",
                str(out),
            ]
        )
    assert not out.exists() and not (tmp_path / "trusted.onnx.json").exists()
    export_tool.main(
        [
            "--config",
            config_path,
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
            "--trusted",
        ]
    )
    assert out.is_file()
    # Old infer stays unchanged: retrieval is not silently routed through it.
    with pytest.raises(ConfigError, match="retrieval"):
        _resolve_tool_task("retrieval", tool="infer")


def test_retrieval_export_rejects_missing_or_wrong_entry_before_checkpoint(tmp_path):
    cfg = _config(tmp_path, export_entry=None)
    config_path = _write_config(tmp_path, cfg)
    out = tmp_path / "bad.onnx"
    missing_ckpt = tmp_path / "missing.pt"
    with pytest.raises(ConfigError, match="export.entry"):
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(missing_ckpt),
                "--output",
                str(out),
            ]
        )
    assert not out.exists()
    wrong = _config(tmp_path, export_entry="logits")
    wrong_path = _write_config(tmp_path, wrong, "wrong.yaml")
    with pytest.raises(ConfigError, match="embed"):
        export_tool.main(
            [
                "--config",
                wrong_path,
                "--checkpoint",
                str(missing_ckpt),
                "--output",
                str(out),
            ]
        )


def _invalid_embedding_export_plan(tmp_path, case):
    cfg = _config(tmp_path)
    cfg.pop("export", None)
    if case == "Retrieval":
        cfg["task_type"] = "Retrieval"
    elif case == "missing-task-type":
        cfg.pop("task_type")
    elif case == "classification":
        cfg["task_type"] = "classification"
    elif case == "Retrieval-with-plan":
        cfg["task_type"] = "Retrieval"
        cfg["export"] = {"entry": "embed"}
    elif case == "missing-task-type-with-plan":
        cfg.pop("task_type")
        cfg["export"] = {"entry": "embed"}
    elif case == "missing-export":
        pass
    elif case == "wrong-export":
        cfg["export"] = {"entry": "logits"}
    elif case == "extra-export-key":
        cfg["export"] = {"entry": "embed", "threshold": 0.5}
    else:  # pragma: no cover - defensive test helper
        raise AssertionError(case)
    return cfg


@pytest.mark.parametrize(
    "case",
    [
        "Retrieval",
        "missing-task-type",
        "classification",
        "Retrieval-with-plan",
        "missing-task-type-with-plan",
        "missing-export",
        "wrong-export",
        "extra-export-key",
    ],
)
@pytest.mark.parametrize("checkpoint_state", ["missing", "existing-invalid"])
def test_embedding_model_export_rejects_noncanonical_plan_before_model(
    tmp_path, monkeypatch, case, checkpoint_state
):
    cfg = _invalid_embedding_export_plan(tmp_path, case)
    config_path = _write_config(tmp_path, cfg, name=f"{case}.yaml")
    checkpoint = tmp_path / "model.pt"
    if checkpoint_state == "existing-invalid":
        checkpoint.write_bytes(b"not a checkpoint")
    output = tmp_path / "bad.onnx"

    def _must_not_run(*args, **kwargs):
        raise AssertionError("embedding_model validation must precede model/checkpoint IO")

    monkeypatch.setattr(export_tool, "build_model", _must_not_run)
    monkeypatch.setattr(export_tool, "load_checkpoint", _must_not_run)
    with pytest.raises(ConfigError, match="embedding_model|export|retrieval"):
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
    assert not (tmp_path / "bad.onnx.json").exists()


@pytest.mark.parametrize("variant", ["Retrieval", "RETRIEVAL", " retrieval "])
def test_retrieval_variants_are_not_generic_tool_aliases(variant):
    with pytest.raises(ConfigError, match="retrieval"):
        _resolve_tool_task(variant, tool="export", allow_missing=True)


@pytest.mark.parametrize("task_type", ["classification", None])
def test_non_embedding_model_generic_export_remains_unchanged(tmp_path, task_type):
    cfg = {
        "model": {"type": "isolated_simple_cnn", "num_classes": 2},
        "data": {"image_size": 32},
    }
    if task_type is not None:
        cfg["task_type"] = task_type
    config_path = _write_config(tmp_path, cfg, name=f"legacy-{task_type}.yaml")
    checkpoint = tmp_path / "legacy.pt"
    torch.save(IsolatedSimpleCNN(num_classes=2).state_dict(), checkpoint)
    output = tmp_path / "legacy.onnx"
    export_tool.main(
        [
            "--config",
            config_path,
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ]
    )
    assert output.is_file() and (tmp_path / "legacy.onnx.json").is_file()
    sidecar = json.loads((tmp_path / "legacy.onnx.json").read_text(encoding="utf-8"))
    assert sidecar["input_names"] == ["input"]
    assert sidecar["output_names"] == ["output"]
    assert "entry" not in sidecar["extra"]
    assert "provenance" not in sidecar["extra"]


@pytest.mark.parametrize("checkpoint_state", ["missing", "existing-invalid"])
@pytest.mark.parametrize(
    "selector_kind",
    [
        "dynamic-alias",
        "partial-alias",
        "subclass-alias",
        "class-name-key",
        "native-type-key",
        "underscore-name-alias",
        "legacy-name-alias",
        "type-name-collision",
    ],
)
def test_embedding_model_registry_selectors_reject_before_model(
    tmp_path, monkeypatch, selector_kind, checkpoint_state
):
    alias = None
    selector_key = "type"
    if selector_kind == "dynamic-alias":
        alias = "_task32_export_alias"
        MODELS.register(EmbeddingModel, name=alias)
        selector = alias
    elif selector_kind == "partial-alias":
        alias = "_task32_export_partial_alias"
        MODELS.register(functools.partial(EmbeddingModel), name=alias)
        selector = alias
    elif selector_kind == "subclass-alias":
        alias = "_task32_export_subclass"
        MODELS.register(_ExportSubclassEmbeddingModel, name=alias)
        selector = alias
    elif selector_kind == "class-name-key":
        selector = "EmbeddingModel"
    elif selector_kind == "native-type-key":
        selector = "embedding_model"
    elif selector_kind == "underscore-name-alias":
        alias = "_task32_export_underscore_alias"
        MODELS.register(EmbeddingModel, name=alias)
        selector = alias
        selector_key = "_name_"
    elif selector_kind == "legacy-name-alias":
        alias = "_task32_export_legacy_alias"
        MODELS.register(EmbeddingModel, name=alias)
        selector = alias
        selector_key = "name"
    elif selector_kind == "type-name-collision":
        alias = "_task32_export_collision"
        MODELS.register(EmbeddingModel, name=alias)
        selector = alias
    else:  # pragma: no cover - defensive test helper
        raise AssertionError(selector_kind)
    try:
        cfg = _config(tmp_path)
        cfg.pop("task_type", None)
        cfg.pop("export", None)
        cfg["model"].pop("type", None)
        cfg["model"][selector_key] = selector
        if selector_kind == "type-name-collision":
            # Legacy `name` collides with an old model name; `type` must win.
            cfg["model"]["name"] = "isolated_simple_cnn"
        config_path = _write_config(tmp_path, cfg, name=f"{selector_kind}.yaml")
        checkpoint = tmp_path / "model.pt"
        if checkpoint_state == "existing-invalid":
            checkpoint.write_bytes(b"not a checkpoint")
        output = tmp_path / "bad.onnx"

        def _must_not_run(*args, **kwargs):
            raise AssertionError("registry-aware guard must precede model/checkpoint IO")

        monkeypatch.setattr(export_tool, "build_model", _must_not_run)
        monkeypatch.setattr(export_tool, "load_checkpoint", _must_not_run)
        with pytest.raises(ConfigError, match="embedding_model|export"):
            export_tool.main(
                [
                    "--config",
                    config_path,
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output),
                ]
            )
        assert not output.exists()
        assert not (tmp_path / "bad.onnx.json").exists()
    finally:
        if alias is not None:
            _remove_model_alias(alias)


@pytest.mark.parametrize("checkpoint_state", ["missing", "existing-invalid"])
def test_embedding_model_registry_guard_accepts_callable_class_selector(
    tmp_path, monkeypatch, checkpoint_state
):
    cfg = _config(tmp_path)
    cfg.pop("task_type", None)
    cfg.pop("export", None)
    cfg["model"]["type"] = EmbeddingModel
    config_path = tmp_path / "class-object.yaml"
    config_path.write_text("unused: true\n", encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    if checkpoint_state == "existing-invalid":
        checkpoint.write_bytes(b"not a checkpoint")
    output = tmp_path / "bad.onnx"

    def _must_not_run(*args, **kwargs):
        raise AssertionError("class-object guard must precede model/checkpoint IO")

    monkeypatch.setattr(
        export_tool.Config,
        "from_yaml",
        classmethod(lambda cls, _path: Config(copy.deepcopy(cfg))),
    )
    monkeypatch.setattr(export_tool, "build_model", _must_not_run)
    monkeypatch.setattr(export_tool, "load_checkpoint", _must_not_run)
    with pytest.raises(ConfigError, match="embedding_model|export"):
        export_tool.main(
            [
                "--config",
                str(config_path),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
    assert not (tmp_path / "bad.onnx.json").exists()


def test_export_type_selector_wins_over_colliding_embedding_name(tmp_path):
    alias = "_task32_collision_name"
    MODELS.register(EmbeddingModel, name=alias)
    try:
        cfg = {
            "task_type": "classification",
            "model": {
                "type": "isolated_simple_cnn",
                "num_classes": 2,
                "in_channels": 3,
                "name": alias,
            },
            "data": {"image_size": 32},
        }
        config_path = _write_config(tmp_path, cfg, name="collision.yaml")
        checkpoint = tmp_path / "legacy.pt"
        torch.save(IsolatedSimpleCNN(num_classes=2).state_dict(), checkpoint)
        output = tmp_path / "legacy.onnx"
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
        assert output.is_file() and (tmp_path / "legacy.onnx.json").is_file()
        sidecar = json.loads((tmp_path / "legacy.onnx.json").read_text(encoding="utf-8"))
        assert "entry" not in sidecar["extra"]
        assert "provenance" not in sidecar["extra"]
    finally:
        _remove_model_alias(alias)


def test_registered_non_embedding_alias_stays_generic_export(tmp_path):
    alias = "_task32_old_model_alias"
    MODELS.register(IsolatedSimpleCNN, name=alias)
    try:
        cfg = {
            "model": {"type": alias, "num_classes": 2, "in_channels": 3},
            "data": {"image_size": 32},
        }
        config_path = _write_config(tmp_path, cfg, name="old-alias.yaml")
        checkpoint = tmp_path / "legacy.pt"
        torch.save(IsolatedSimpleCNN(num_classes=2).state_dict(), checkpoint)
        output = tmp_path / "legacy.onnx"
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
        assert output.is_file() and (tmp_path / "legacy.onnx.json").is_file()
        sidecar = json.loads((tmp_path / "legacy.onnx.json").read_text(encoding="utf-8"))
        assert "entry" not in sidecar["extra"]
        assert "provenance" not in sidecar["extra"]
    finally:
        _remove_model_alias(alias)


def test_export_rejects_actual_embedding_model_from_opaque_builder(tmp_path, monkeypatch):
    cfg = {
        "model": {"type": "isolated_simple_cnn", "num_classes": 2, "in_channels": 3},
        "data": {"image_size": 32},
    }
    config_path = _write_config(tmp_path, cfg, name="opaque-builder.yaml")
    actual_embedding_model = build_model(copy.deepcopy(_config(tmp_path)["model"]))
    output = tmp_path / "bad.onnx"

    def _must_not_run(*args, **kwargs):
        raise AssertionError("actual-model embedding guard must precede checkpoint IO")

    monkeypatch.setattr(export_tool, "build_model", lambda _cfg: actual_embedding_model)
    monkeypatch.setattr(export_tool, "load_checkpoint", _must_not_run)
    with pytest.raises(ConfigError, match="embedding_model|export"):
        export_tool.main(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
    assert not (tmp_path / "bad.onnx.json").exists()
