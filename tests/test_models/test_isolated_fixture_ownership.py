# -*- coding: utf-8 -*-
# 用途: 隔离夹具 ownership 守卫（审查 P3-1）：module 级预注册的同一夹具对象
#       不得被函数级 autouse fixture 误删，也不得触发快照误报。
"""隔离夹具预注册 ownership 守卫（审查 P3-1）。"""

import pytest

from dvisionix.registry import HEADS, MODELS
from tests.fixtures.isolated_models import (
    ISOLATED_HEAD_KEYS,
    ISOLATED_MODEL_KEYS,
    isolated_model_registry,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", autouse=True)
def _pre_registered_fixture_models():
    """在函数级 conftest autouse 之前由外层作用域注册同一组夹具对象。"""
    with isolated_model_registry():
        assert all(key in MODELS for key in ISOLATED_MODEL_KEYS)
        assert all(key in HEADS for key in ISOLATED_HEAD_KEYS)
        yield
    assert all(key not in MODELS for key in ISOLATED_MODEL_KEYS)
    assert all(key not in HEADS for key in ISOLATED_HEAD_KEYS)


def test_outer_registration_survives_first_test_teardown():
    """第一个用例结束后的函数级 teardown 不得删除外层作用域拥有的夹具键。"""
    assert all(key in MODELS for key in ISOLATED_MODEL_KEYS)
    assert all(key in HEADS for key in ISOLATED_HEAD_KEYS)


def test_outer_registration_still_present_for_next_test():
    """前一个用例的 teardown 未误清理，下一个用例仍看到外层注册。"""
    assert all(key in MODELS for key in ISOLATED_MODEL_KEYS)
    assert all(key in HEADS for key in ISOLATED_HEAD_KEYS)
