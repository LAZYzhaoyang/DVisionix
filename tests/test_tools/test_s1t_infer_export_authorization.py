# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T P2 回归：infer/export 在 checkpoint/model 准备前拒绝未授权/未知扩展任务，保留既有内置任务矩阵。
"""Shared infer/export task-authorization gate tests (task-23)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch
import yaml

from dvisionix import extensions
from dvisionix.assembly import _resolve_tool_task
from dvisionix.errors import ConfigError
from tests.fixtures.isolated_models import IsolatedSimpleCNN
from tools import export as export_tool
from tools import infer as infer_tool

pytestmark = pytest.mark.unit

_NUM_CLASSES = 3
_IMAGE_SIZE = 32


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def _write_config(tmp_path, *, task_type="pair_task", include_task_type=True):
    payload = {
        "model": {"type": "isolated_simple_cnn", "num_classes": _NUM_CLASSES},
        "data": {"image_size": _IMAGE_SIZE},
    }
    if include_task_type:
        payload["task_type"] = task_type
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return str(path)


def _write_checkpoint(tmp_path, name="model.pt"):
    path = tmp_path / name
    torch.save(IsolatedSimpleCNN(num_classes=_NUM_CLASSES).state_dict(), path)
    return str(path)


def _must_not_run(*args, **kwargs):
    raise AssertionError("checkpoint/model/prediction preparation must not run")


@pytest.mark.parametrize("checkpoint_state", ["missing", "existing-invalid"])
def test_infer_rejects_unknown_task_before_checkpoint_and_model(
    tmp_path, monkeypatch, checkpoint_state
):
    config = _write_config(tmp_path, task_type="pair_task")
    checkpoint = tmp_path / "checkpoint.pt"
    if checkpoint_state == "existing-invalid":
        checkpoint.write_bytes(b"not a checkpoint")
    output = tmp_path / "infer_out"
    monkeypatch.setattr(infer_tool, "build_model", _must_not_run)
    monkeypatch.setattr(infer_tool, "build_predictor_from_checkpoint", _must_not_run)
    with pytest.raises(ConfigError, match="pair_task") as excinfo:
        infer_tool.main(
            [
                "--config",
                config,
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(tmp_path / "missing_input.png"),
                "--output",
                str(output),
            ]
        )
    assert "plugin" in str(excinfo.value)
    assert not output.exists()


def test_infer_task_type_override_unknown_rejected_before_checkpoint(tmp_path, monkeypatch):
    config = _write_config(tmp_path, task_type="classification")
    output = tmp_path / "infer_out"
    monkeypatch.setattr(infer_tool, "build_model", _must_not_run)
    with pytest.raises(ConfigError, match="pair_task"):
        infer_tool.main(
            [
                "--config",
                config,
                "--task-type",
                "pair_task",
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--input",
                str(tmp_path / "missing_input.png"),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_infer_known_alias_keeps_existing_precheckpoint_order(tmp_path):
    # ``maskformer`` is a pre-existing task-alias/preprocess name (not in training
    # TASK_TYPES); infer's existing flow must still reach the checkpoint check first.
    config = _write_config(tmp_path, task_type="maskformer")
    with pytest.raises(FileNotFoundError, match="checkpoint 不存在"):
        infer_tool.main(
            [
                "--config",
                config,
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--input",
                str(tmp_path / "missing_input.png"),
                "--output",
                str(tmp_path / "out"),
            ]
        )


@pytest.mark.parametrize("checkpoint_state", ["missing", "existing-invalid"])
def test_export_rejects_unknown_task_before_checkpoint_and_model(
    tmp_path, monkeypatch, checkpoint_state
):
    config = _write_config(tmp_path, task_type="pair_task")
    checkpoint = tmp_path / "checkpoint.pt"
    if checkpoint_state == "existing-invalid":
        checkpoint.write_bytes(b"not a checkpoint")
    output = tmp_path / "exported.onnx"
    monkeypatch.setattr(export_tool, "build_model", _must_not_run)
    monkeypatch.setattr(export_tool, "load_checkpoint", _must_not_run)
    with pytest.raises(ConfigError, match="pair_task") as excinfo:
        export_tool.main(
            [
                "--config",
                config,
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output),
            ]
        )
    assert "plugin" in str(excinfo.value)
    assert not output.exists()
    assert not (tmp_path / "exported.onnx.json").exists()


def test_shared_tool_task_recognition_keeps_tool_alias_matrix():
    # Pre-existing built-in/alias names must not be replaced by training TASK_TYPES.
    for name in (
        "classification",
        "simclr",
        "multi_task_classification",
        "maskformer",
        "multi_label",
    ):
        assert _resolve_tool_task(name, tool="export", allow_missing=True) is None
    assert _resolve_tool_task("maskformer", tool="infer") is None
    assert _resolve_tool_task("simclr", tool="infer") is None
    assert _resolve_tool_task(None, tool="export", allow_missing=True) is None
    with pytest.raises(ConfigError, match="缺少 task_type"):
        _resolve_tool_task(None, tool="infer")


def test_infer_builtin_classification_normal_path(tmp_path):
    config = _write_config(tmp_path, task_type="classification")
    checkpoint = _write_checkpoint(tmp_path)
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    cv2.imwrite(
        str(input_dir / "image.png"),
        np.random.default_rng(0).integers(0, 255, (_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8),
    )
    output = tmp_path / "infer_out"
    infer_tool.main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--input",
            str(input_dir),
            "--output",
            str(output),
            "--device",
            "cpu",
        ]
    )
    payload = json.loads((output / "image.json").read_text(encoding="utf-8"))
    assert payload["task_type"] == "classification"


def test_export_builtin_without_task_type_normal_path(tmp_path):
    config = _write_config(tmp_path, include_task_type=False)
    checkpoint = _write_checkpoint(tmp_path)
    output = tmp_path / "model.onnx"
    export_tool.main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--output",
            str(output),
            "--device",
            "cpu",
        ]
    )
    assert output.is_file()
    sidecar = json.loads((tmp_path / "model.onnx.json").read_text(encoding="utf-8"))
    assert sidecar["preprocess"] is None
