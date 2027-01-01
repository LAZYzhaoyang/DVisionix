# -*- coding: utf-8 -*-
"""S2 构包器 export_plan：权重信任边界、能力/检索前置与 legacy provenance。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.test_tools._s2_support import (
    CLASSIFICATION_CONFIG,
    write_retrieval_config,
)
from tools._s2_package import BuildError, export_plan, profiles, writer
from tools._s2_package.profiles import ROUTES, route_for

pytestmark = pytest.mark.unit


def classification_setup():
    cfg = profiles.load_config(CLASSIFICATION_CONFIG)
    profile, count = route_for(cfg)
    model = export_plan.build_route_model(cfg, profile)
    return cfg, profile, count, model


def _state_dict(model):
    state = {}
    for key, value in model.state_dict().items():
        state[key] = value.detach().clone()
    return state


def _fresh_model():
    return classification_setup()[3]


def _save(tmp_path, payload, name="model.pt"):
    path = Path(tmp_path) / name
    torch.save(payload, path)
    return str(path)


# ---------------------------------------------------------------------------
# load_weights：纯 state_dict 与显式 --trusted 的信任边界
# ---------------------------------------------------------------------------
def test_pure_state_dict_is_accepted_without_trusted(tmp_path):
    source = _state_dict(_fresh_model())
    path = _save(tmp_path, source)
    model = _fresh_model()
    weight_source = export_plan.load_weights(model, path, trusted=False)
    assert weight_source == "state_dict"
    loaded = model.state_dict()
    assert set(loaded) == set(source)
    for key, value in source.items():
        assert torch.equal(loaded[key], value)


def test_trainer_wrapper_is_rejected_untrusted_and_accepted_trusted(tmp_path):
    source = _state_dict(_fresh_model())
    path = _save(tmp_path, {"model_state_dict": source, "optimizer": {}, "epoch": 3})

    model = _fresh_model()
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(model, path, trusted=False)
    exc = excinfo.value
    assert exc.stage == "checkpoint"
    assert exc.field == "--checkpoint"
    assert exc.expected == "pure mapping str -> Tensor"
    assert "model_state_dict" in exc.actual
    assert "--trusted" in (exc.hint or "")
    assert "pure tensor state_dict" in exc.message

    model = _fresh_model()
    assert export_plan.load_weights(model, path, trusted=True) == "trainer_checkpoint"
    loaded = model.state_dict()
    for key, value in source.items():
        assert torch.equal(loaded[key], value)


def test_trusted_pure_state_dict_still_reports_state_dict(tmp_path):
    source = _state_dict(_fresh_model())
    path = _save(tmp_path, source)
    model = _fresh_model()
    assert export_plan.load_weights(model, path, trusted=True) == "state_dict"


def test_mismatched_state_dict_fails_strict_load(tmp_path):
    source = _state_dict(_fresh_model())
    source.pop(next(iter(source)))
    path = _save(tmp_path, source)
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), path, trusted=False)
    exc = excinfo.value
    assert exc.stage == "checkpoint"
    assert "does not match the model structure" in exc.message
    assert exc.expected and "Missing key(s)" in str(exc.actual)


def test_non_mapping_checkpoints_are_rejected_in_both_modes(tmp_path):
    path = _save(tmp_path, [1, 2, 3], "list.pt")
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), path, trusted=False)
    assert excinfo.value.stage == "checkpoint"
    assert "not a pure tensor state_dict" in excinfo.value.message

    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), path, trusted=True)
    assert excinfo.value.stage == "checkpoint"
    assert "trusted checkpoint must be a pure state_dict" in excinfo.value.message


def test_trusted_wrapper_with_non_tensor_state_is_rejected(tmp_path):
    path = _save(tmp_path, {"model_state_dict": {"weight": 1}})
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), path, trusted=True)
    exc = excinfo.value
    assert exc.field == "--checkpoint.model_state_dict"
    assert "model_state_dict must be a pure tensor mapping" in exc.message


def test_ddp_and_compile_prefixes_are_stripped(tmp_path):
    source = _state_dict(_fresh_model())
    prefixed = {"module." + key: value for key, value in source.items()}
    path = _save(tmp_path, prefixed)
    model = _fresh_model()
    assert export_plan.load_weights(model, path, trusted=False) == "state_dict"
    for key, value in source.items():
        assert torch.equal(model.state_dict()[key], value)


def test_checkpoint_argument_errors(tmp_path):
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), "", trusted=False)
    assert excinfo.value.stage == "args"
    assert excinfo.value.field == "--checkpoint"

    missing = str(tmp_path / "missing.pt")
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(_fresh_model(), missing, trusted=False)
    assert excinfo.value.stage == "checkpoint"
    assert "does not exist" in excinfo.value.message


# ---------------------------------------------------------------------------
# validate_capabilities / retrieval_extra
# ---------------------------------------------------------------------------
def test_classification_capabilities_are_resolved():
    cfg, profile, count, _ = classification_setup()
    assert count == 4
    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 32, 32)
    assert image_size == 32
    assert preprocess.task_type == "classification"
    assert isinstance(normalize, dict)
    assert preprocess.image_size == 32


def test_retrieval_capabilities_and_legacy_provenance(tmp_path):
    cfg = profiles.load_config(write_retrieval_config(tmp_path))
    profile, count = route_for(cfg)
    assert count == 0
    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 32, 32)
    assert preprocess.task_type == "retrieval"
    assert image_size == 32

    model = export_plan.build_route_model(cfg, profile)
    extra = export_plan.retrieval_extra(cfg, model, preprocess)
    assert extra["entry"] == "embed"
    assert extra["feature_space"] == "unit_test_embedding_v1"
    assert extra["embedding_dim"] == 8
    assert extra["similarity"] == "cosine"
    assert extra["normalization"] == "l2"
    provenance = extra["provenance"]
    assert extra["model_id"] == provenance["model_id"]
    assert (
        provenance["model_id"] == f"{provenance['model_type']}:{provenance['model_weights_sha256']}"
    )
    assert provenance["embedding_dim"] == 8
    assert provenance["preprocessing"]["fingerprint"]

    writer.validate_legacy_provenance(
        provenance,
        model_type=provenance["model_type"],
        structure_sha256=provenance["model_structure_sha256"],
        weights_sha256=provenance["model_weights_sha256"],
        weights_scope=writer.MODEL_WEIGHTS_SCOPE,
        feature_space=extra["feature_space"],
        embedding_dim=8,
        preprocessing=preprocess.extra,
        expected_descriptor_size=image_size,
    )


def test_embedding_model_cannot_bypass_the_retrieval_plan(tmp_path):
    cfg = profiles.load_config(write_retrieval_config(tmp_path))
    with pytest.raises(BuildError) as excinfo:
        export_plan.validate_capabilities(cfg, ROUTES["classification"])
    exc = excinfo.value
    assert exc.stage == "capabilities"
    assert exc.field == "task_type"
    assert exc.expected == "task_type: retrieval with export.entry: embed"
    assert "embedding_model" in exc.message


def test_retrieval_preconditions_are_not_bypassed(tmp_path):
    text = Path(write_retrieval_config(tmp_path)).read_text(encoding="utf-8")
    text = text.replace("  feature_space: unit_test_embedding_v1\n", "")
    path = write_retrieval_config(tmp_path, "no-feature.yaml", text=text)
    cfg = profiles.load_config(path)
    profile, _ = route_for(cfg)
    with pytest.raises(BuildError) as excinfo:
        export_plan.validate_capabilities(cfg, profile)
    exc = excinfo.value
    assert exc.stage == "capabilities"
    assert exc.field == "task"
    assert "retrieval export preconditions are not satisfied" in exc.message
    assert "ConfigError" in str(exc.actual)
    assert "feature_space" in str(exc.actual)
