# -*- coding: utf-8 -*-
# 用途: 隔离夹具自检（AC-08）：注册作用域、异常清理、子进程可见性与不覆盖生产键。
"""隔离夹具自检（AC-08 / ADR-0016）。

不验证 toy 正式注册本身，只验证测试夹具的隔离与清理契约：

- 夹具类定义在 ``tests/`` 下，不来自正式模型模块；
- 注册只新增独立键，不覆盖注册表已有条目；
- 作用域退出 / 用例失败 / 子进程异常时都清理且不残留；
- 干净解释器（未运行 pytest）中不存在夹具注册名；
- 重复注册/注销循环后注册表快照保持不变。
"""

import os
import subprocess
import sys

import pytest

from dvisionix.registry import HEADS, MODELS

from tests.fixtures.isolated_models import (  # isort:skip
    ISOLATED_HEAD_KEYS,
    ISOLATED_MODEL_KEYS,
    IsolatedDetHead,
    IsolatedGridDetectionModel,
    IsolatedSimpleCNN,
    IsolatedSimpleSegmentationModel,
    isolated_model_registry,
    register_isolated_models,
    unregister_isolated_models,
)

pytestmark = pytest.mark.unit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _isolated_keys_present() -> bool:
    """当前进程是否残留任一夹具注册键。"""
    return any(key in MODELS for key in ISOLATED_MODEL_KEYS) or any(
        key in HEADS for key in ISOLATED_HEAD_KEYS
    )


def test_autouse_fixture_registers_isolated_models():
    """conftest 的 autouse fixture 在用例执行时已注册夹具键。"""
    for key in ISOLATED_MODEL_KEYS:
        assert key in MODELS
    for key in ISOLATED_HEAD_KEYS:
        assert key in HEADS


def test_fixture_classes_are_distinct_test_objects():
    """夹具类必须定义在测试夹具模块中，而不是正式库对象。"""
    expected = {
        "IsolatedSimpleCNN": IsolatedSimpleCNN,
        "IsolatedSimpleSegmentationModel": IsolatedSimpleSegmentationModel,
        "IsolatedGridDetectionModel": IsolatedGridDetectionModel,
        "IsolatedDetHead": IsolatedDetHead,
    }
    for name, cls in expected.items():
        assert cls.__module__ == "tests.fixtures.isolated_models"
        assert cls.__name__ == name
        assert cls.__module__.startswith("tests.")


def test_fixture_module_lives_inside_tests_tree():
    """夹具文件位于 tests/ 下，不进入 wheel/sdist 的生产包内容。"""
    fixture_file = os.path.abspath(sys.modules[IsolatedSimpleCNN.__module__].__file__)
    tests_root = os.path.join(ROOT, "tests")
    assert os.path.commonpath([fixture_file, tests_root]) == tests_root


def test_registration_does_not_replace_existing_registry_entries():
    """注册夹具只新增 ``isolated_*`` 键，现有条目的对象身份不变。"""
    unregister_isolated_models()
    models_before = dict(MODELS._registry)
    heads_before = dict(HEADS._registry)
    try:
        added = register_isolated_models()
        assert len(added) == len(ISOLATED_MODEL_KEYS) + len(ISOLATED_HEAD_KEYS)
        for key in ISOLATED_MODEL_KEYS:
            assert MODELS.get(key).__module__ == "tests.fixtures.isolated_models"
        for key in ISOLATED_HEAD_KEYS:
            assert HEADS.get(key).__module__ == "tests.fixtures.isolated_models"
        assert {k: v for k, v in MODELS._registry.items() if k not in ISOLATED_MODEL_KEYS} == (
            models_before
        )
        assert {k: v for k, v in HEADS._registry.items() if k not in ISOLATED_HEAD_KEYS} == (
            heads_before
        )
    finally:
        unregister_isolated_models()
    assert not _isolated_keys_present()


def test_context_manager_cleans_up_on_body_exception():
    """作用域内抛异常时，已注册的夹具键必须被清理。"""
    unregister_isolated_models()
    with pytest.raises(RuntimeError, match="boom"):
        with isolated_model_registry():
            assert all(key in MODELS for key in ISOLATED_MODEL_KEYS)
            assert all(key in HEADS for key in ISOLATED_HEAD_KEYS)
            raise RuntimeError("boom")
    assert not _isolated_keys_present()


def test_registration_failure_rolls_back_partial_entries():
    """后段注册失败时，前面已登记的夹具键必须回滚，且不删除冲突条目。"""
    from dvisionix.errors import RegistryError

    unregister_isolated_models()
    sentinel = type("_SentinelHead", (), {})
    HEADS.register(sentinel, name="isolated_det_head")
    try:
        with pytest.raises(RegistryError, match="isolated_det_head"):
            register_isolated_models()
        assert all(key not in MODELS for key in ISOLATED_MODEL_KEYS)
        assert HEADS.get("isolated_det_head") is sentinel
    finally:
        HEADS._registry.pop("isolated_det_head", None)
        unregister_isolated_models()
    assert not _isolated_keys_present()


def test_repeated_register_unregister_cycles_restore_registry_snapshot():
    """重复注册/注销循环后，MODELS/HEADS 快照与初始状态一致。"""
    unregister_isolated_models()
    models_before = dict(MODELS._registry)
    heads_before = dict(HEADS._registry)
    try:
        for _ in range(3):
            register_isolated_models()
            assert all(key in MODELS for key in ISOLATED_MODEL_KEYS)
            assert all(key in HEADS for key in ISOLATED_HEAD_KEYS)
            unregister_isolated_models()
            assert dict(MODELS._registry) == models_before
            assert dict(HEADS._registry) == heads_before
    finally:
        unregister_isolated_models()


def test_clean_interpreter_has_no_fixture_registration():
    """未运行 pytest 的干净解释器导入正式库后不存在夹具注册名。"""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "from dvisionix.registry import HEADS, MODELS\n"
        "import dvisionix.models, dvisionix.training, dvisionix.metrics\n"
        "from tests.fixtures.isolated_models import ISOLATED_HEAD_KEYS, ISOLATED_MODEL_KEYS\n"
        "leaked = [k for k in ISOLATED_MODEL_KEYS if k in MODELS]\n"
        "leaked += [k for k in ISOLATED_HEAD_KEYS if k in HEADS]\n"
        "assert not leaked, leaked\n"
        "print('clean')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "clean" in proc.stdout


def test_subprocess_failure_path_leaves_no_fixture_keys():
    """子进程中作用域内抛异常后，夹具注册键在进程内被清理。"""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "from dvisionix.registry import HEADS, MODELS\n"
        "from tests.fixtures.isolated_models import (\n"
        "    ISOLATED_HEAD_KEYS, ISOLATED_MODEL_KEYS, isolated_model_registry\n"
        ")\n"
        "try:\n"
        "    with isolated_model_registry():\n"
        "        assert all(k in MODELS for k in ISOLATED_MODEL_KEYS)\n"
        "        raise RuntimeError('boom')\n"
        "except RuntimeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected RuntimeError')\n"
        "leaked = [k for k in ISOLATED_MODEL_KEYS if k in MODELS]\n"
        "leaked += [k for k in ISOLATED_HEAD_KEYS if k in HEADS]\n"
        "assert not leaked, leaked\n"
        "print('clean-after-failure')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "clean-after-failure" in proc.stdout
