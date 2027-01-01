# -*- coding: utf-8 -*-
"""dvx-runtime 测试夹具：独立生成的合法包 + 测试用辅助函数。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _package_fixture as package_fixture  # noqa: E402


def build_package(tmp_path, task_type: str = "classification", name: str = "pkg"):
    root = str(tmp_path / name)
    package_fixture.make_package(root, task_type)
    return root


@pytest.fixture
def classification_package(tmp_path):
    return package_fixture.make_package(str(tmp_path / "classification"), "classification")


@pytest.fixture
def retrieval_package(tmp_path):
    return package_fixture.make_package(str(tmp_path / "retrieval"), "retrieval")


@pytest.fixture(
    params=[
        "classification",
        "detection",
        "segmentation",
        "multi_task_classification",
        "retrieval",
    ]
)
def any_package(request, tmp_path):
    return package_fixture.make_package(str(tmp_path / request.param), request.param)


@pytest.fixture
def multi_task_package(tmp_path):
    return package_fixture.make_package(str(tmp_path / "multi_task"), "multi_task_classification")


@pytest.fixture
def detection_package(tmp_path):
    return package_fixture.make_package(str(tmp_path / "detection"), "detection")


@pytest.fixture
def empty_detection_package(tmp_path):
    return package_fixture.make_package(
        str(tmp_path / "detection-empty"), "detection", detection_empty=True
    )
