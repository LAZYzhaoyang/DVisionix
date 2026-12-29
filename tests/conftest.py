# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: pytest 全局配置：统一仓库路径常量，避免各测试文件重复计算。
"""pytest 全局配置。

本文件做三件事：

1. 把仓库根目录放入 ``sys.path``，使 ``tools`` / ``tests`` 可作为包被导入
   （此前各测试文件各自用 ``os.path.dirname`` 层层回溯计算路径）。
2. 提供仓库路径 fixture。
3. 为每个用例临时注册测试专用模型/头夹具（``tests/fixtures/isolated_models.py``），
   并在用例结束（含失败）时清理，避免污染正式注册表（AC-08 / ADR-0016）。

marker 注册在 ``pyproject.toml`` 的 ``[tool.pytest.ini_options]`` 中，
并启用 ``--strict-markers``：使用未注册的 marker 会直接报错，避免拼写错误被静默忽略。
"""

import os
import sys

import pytest

#: 仓库根目录（tests/conftest.py 的上两级）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def repo_root() -> str:
    """仓库根目录绝对路径。"""
    return ROOT


@pytest.fixture(scope="session")
def configs_root() -> str:
    """官方配置根目录（仓库根 ``configs/``）绝对路径。"""
    return os.path.join(ROOT, "configs")


@pytest.fixture(autouse=True)
def isolated_test_models():
    """每个用例内临时注册隔离夹具；无论用例成败都清理并核对注册表基线。"""
    from dvisionix.registry import HEADS, MODELS
    from tests.fixtures.isolated_models import (
        ISOLATED_HEAD_KEYS,
        ISOLATED_MODEL_KEYS,
        register_isolated_models,
        unregister_isolated_models,
    )

    models_before = dict(MODELS._registry)
    heads_before = dict(HEADS._registry)
    # ownership token：只移除本 fixture 本次新增的夹具键；外部（module/session
    # fixture 或插件）已预注册的同一夹具对象由外部负责清理（审查 P3-1）。
    added = register_isolated_models()
    try:
        yield
    finally:
        unregister_isolated_models(added)
        # 只校验夹具键不残留；MODELS/HEADS 若在用例期间合法懒加载新增了其它键，
        # 不把新增键误判为泄漏（审查 P3-2）。已有条目的对象身份必须保持不变。
        leaked = [key for key in ISOLATED_MODEL_KEYS if key in MODELS and key not in models_before]
        leaked += [key for key in ISOLATED_HEAD_KEYS if key in HEADS and key not in heads_before]
        assert not leaked, f"测试夹具注册泄漏到全局注册表：{leaked}"
        for key, obj in models_before.items():
            assert MODELS._registry.get(key) is obj, f"用例期间已有 MODELS 条目被替换/删除：{key!r}"
        for key, obj in heads_before.items():
            assert HEADS._registry.get(key) is obj, f"用例期间已有 HEADS 条目被替换/删除：{key!r}"
