# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: task-23 回归：内置 build_trainer fallback 不变；扩展 legacy resume_from 空值/类型解析明确。
"""Built-in resume_from fallback + extension legacy value parsing tests."""

from __future__ import annotations

import pytest

from dvisionix.assembly import _legacy_training_resume_from
from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.training import builder

pytestmark = pytest.mark.unit


def test_builtin_builder_legacy_resume_from_fallback_preserved(monkeypatch):
    captured = []

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(builder, "Trainer", _FakeTrainer)
    legacy = Config(
        {
            "training": {"num_epochs": 1, "resume_from": "/tmp/legacy.pt"},
            "checkpoint": {},
        }
    )
    builder.build_trainer(legacy, task=object(), train_loader=None, val_loader=None)
    assert captured[-1]["resume_from"] == "/tmp/legacy.pt"

    builder.build_trainer(
        legacy,
        task=object(),
        train_loader=None,
        val_loader=None,
        resume_from="/tmp/explicit.pt",
    )
    assert captured[-1]["resume_from"] == "/tmp/explicit.pt"

    no_resume = Config({"training": {"num_epochs": 1}, "checkpoint": {}})
    builder.build_trainer(no_resume, task=object(), train_loader=None, val_loader=None)
    assert captured[-1]["resume_from"] is None


def test_legacy_resume_from_value_parsing():
    assert _legacy_training_resume_from(Config({"training": {}})) is None
    assert _legacy_training_resume_from(Config({"training": {"resume_from": None}})) is None
    assert (
        _legacy_training_resume_from(Config({"training": {"resume_from": " /tmp/ckpt.pt "}}))
        == " /tmp/ckpt.pt "
    )
    for bad in ("", "   ", False, True, 0, 3, []):
        with pytest.raises(ConfigError, match="training.resume_from"):
            _legacy_training_resume_from(Config({"training": {"resume_from": bad}}))
