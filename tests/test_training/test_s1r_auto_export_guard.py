# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: task-31 embedding_model 禁止训练自动导出绕过（前置门控与 export_best_onnx 防御）。
"""EmbeddingModel must never use the generic training auto-export path."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dvisionix import assembly, extensions
from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.models import MODELS, EmbeddingModel, build_model
from tests.fixtures.isolated_models import IsolatedSimpleCNN

pytestmark = pytest.mark.integration

_MISSING = object()
_PAIR_PLUGIN = Path(__file__).resolve().parents[1] / "fixtures" / "s1t_pair_plugin.py"


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def _must_not_run(*args, **kwargs):
    raise AssertionError("embedding auto-export guard must stop before this stage")


def _embedding_model_cfg():
    return {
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


def _train_cfg(task_type="classification", *, model=None, export_best_onnx=True):
    cfg = {
        "model": model if model is not None else _embedding_model_cfg(),
        "data": {"image_size": 32},
        "training": {"num_epochs": 1, "export_best_onnx": export_best_onnx},
    }
    if task_type is not _MISSING:
        cfg["task_type"] = task_type
    return cfg


def _forbid_after_guard(monkeypatch):
    for name in (
        "_resolve_task_descriptor",
        "_validate_config_for_run",
        "_task_capability_error",
        "_check_extension_runtime_preconditions",
        "resolve_work_dir",
        "find_checkpoint",
        "build_data",
        "build_model",
        "_build_extension_loaders",
    ):
        monkeypatch.setattr(assembly, name, _must_not_run)


@pytest.mark.parametrize(
    "task_type",
    ["classification", "retrieval", "unknown_task", _MISSING],
    ids=["builtin-classification", "builtin-retrieval", "unknown", "missing-task-type"],
)
def test_train_rejects_embedding_auto_export_before_preparation(tmp_path, monkeypatch, task_type):
    cfg = _train_cfg(task_type)
    _forbid_after_guard(monkeypatch)
    work = tmp_path / "must-not-be-created"
    with pytest.raises(ConfigError, match="export_best_onnx"):
        assembly.train_from_config(cfg, work_dir=str(work))
    assert not work.exists()


def test_train_rejects_embedding_auto_export_before_external_capability(tmp_path, monkeypatch):
    # pair_task is a real external task with empty model/data capability lists;
    # its registered actions would fail capability/data checks if reached.
    cfg = _train_cfg("pair_task")
    _forbid_after_guard(monkeypatch)
    work = tmp_path / "must-not-be-created"
    with pytest.raises(ConfigError, match="export_best_onnx"):
        assembly.train_from_config(cfg, plugins=[str(_PAIR_PLUGIN)], work_dir=str(work))
    assert extensions._get_descriptor("pair_task") is not None
    assert not work.exists()


@pytest.mark.parametrize(
    "selector_update",
    [
        pytest.param({"type": "embedding_model"}, id="registered-alias"),
        pytest.param({"type": "EmbeddingModel"}, id="class-name-key"),
        pytest.param({"_name_": "embedding_model"}, id="legacy-underscore"),
        pytest.param({"name": "embedding_model"}, id="legacy-name"),
        pytest.param({"type": EmbeddingModel}, id="callable-class"),
    ],
)
def test_train_guard_resolves_model_aliases_and_class_names(tmp_path, monkeypatch, selector_update):
    model = _embedding_model_cfg()
    model.pop("type")
    model.update(selector_update)
    cfg = _train_cfg("classification", model=model)
    _forbid_after_guard(monkeypatch)
    with pytest.raises(ConfigError, match="export_best_onnx"):
        assembly.train_from_config(cfg, work_dir=str(tmp_path / "must-not-be-created"))


def test_train_guard_resolves_newly_registered_embedding_alias(tmp_path, monkeypatch):
    alias = "_task31_embedding_alias"
    MODELS.register(EmbeddingModel, name=alias)
    try:
        model = _embedding_model_cfg()
        model["type"] = alias
        cfg = _train_cfg("classification", model=model)
        _forbid_after_guard(monkeypatch)
        with pytest.raises(ConfigError, match="export_best_onnx"):
            assembly.train_from_config(cfg, work_dir=str(tmp_path / "must-not-be-created"))
    finally:
        MODELS._registry.pop(alias, None)
        MODELS._roles.pop(alias, None)


def test_export_best_onnx_direct_rejects_embedding_model_config(tmp_path, monkeypatch):
    work = tmp_path / "direct-config"
    (work / "checkpoints").mkdir(parents=True)
    (work / "checkpoints" / "best.pt").write_bytes(b"unused")
    cfg = Config(
        {
            "task_type": "classification",
            "model": _embedding_model_cfg(),
            "data": {"image_size": 32},
            "training": {"export_best_onnx": True},
        }
    )
    monkeypatch.setattr(assembly, "build_model", _must_not_run)
    with pytest.raises(ConfigError, match="export_best_onnx"):
        assembly.export_best_onnx(cfg, str(work))
    assert not (work / "best.onnx").exists()
    assert not (work / "best.onnx.json").exists()


def test_export_best_onnx_direct_rejects_actual_embedding_model_instance(tmp_path, monkeypatch):
    work = tmp_path / "direct-actual-model"
    (work / "checkpoints").mkdir(parents=True)
    (work / "checkpoints" / "best.pt").write_bytes(b"unused")
    actual_embedding_model = build_model(_embedding_model_cfg())
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": 2, "in_channels": 3},
            "data": {"image_size": 32},
            "training": {"export_best_onnx": True},
        }
    )
    monkeypatch.setattr(assembly, "build_model", lambda _cfg: actual_embedding_model)
    with pytest.raises(ConfigError, match="export_best_onnx"):
        assembly.export_best_onnx(cfg, str(work))
    assert not (work / "best.onnx").exists()
    assert not (work / "best.onnx.json").exists()


def test_export_best_onnx_old_model_positive(tmp_path):
    pytest.importorskip("onnx")
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": 2, "in_channels": 3},
            "data": {"image_size": 32},
            "training": {"export_best_onnx": True},
        }
    )
    (tmp_path / "checkpoints").mkdir(parents=True)
    torch.save(
        {"model_state_dict": IsolatedSimpleCNN(num_classes=2, in_channels=3).state_dict()},
        tmp_path / "checkpoints" / "best.pt",
    )
    out = assembly.export_best_onnx(cfg, str(tmp_path))
    assert out is not None and Path(out).is_file()
    assert Path(out + ".json").is_file()
