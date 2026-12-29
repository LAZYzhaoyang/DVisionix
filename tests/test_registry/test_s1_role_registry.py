# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M 可选角色/受控守卫与旧 Registry 语义隔离测试。
"""S1-M Registry 角色/递归守卫：仅受控上下文生效，旧调用与异常保持。"""

import pytest

from dvisionix.errors import RegistryError
from dvisionix.registry import Registry, controlled_build

pytestmark = pytest.mark.unit


def test_registry_role_is_optional_and_entries_can_override():
    plain = Registry("plain")
    assert plain.role is None
    assert plain.role_of("x") is None

    reg = Registry("demo", role="operator")
    assert reg.role == "operator"

    @reg.register()
    class A:
        pass

    @reg.register(name="b", role="adapter")
    class B:
        pass

    assert reg.role_of("A") == "operator"
    assert reg.role_of("b") == "adapter"


def test_invalid_role_is_rejected_for_registry_and_register():
    with pytest.raises(RegistryError, match="未知 role"):
        Registry("bad", role="not-a-role")
    reg = Registry("ok", role="operator")
    with pytest.raises(RegistryError, match="未知 role"):
        reg.register(lambda: None, name="fn", role="not-a-role")


def test_old_registry_build_semantics_remain_without_role():
    reg = Registry("t", role="operator")

    @reg.register()
    class Legacy:
        def __init__(self, name=None, value=0):
            self.name = name
            self.value = value

    assert reg.build({"type": "Legacy", "name": "ok", "value": 3}).value == 3
    with pytest.warns(DeprecationWarning, match="name"):
        obj = reg.build({"name": "Legacy", "value": 4})
    assert obj.value == 4
    with pytest.raises(RegistryError, match="already registered"):
        reg.register(Legacy)
    with pytest.raises(RegistryError, match="not registered"):
        reg.build({"type": "Missing"})


def test_controlled_guard_only_blocks_upward_builds_in_active_context():
    high = Registry("high", role="layer")
    low = Registry("low", role="head")

    @low.register()
    class Low:
        pass

    @high.register()
    class CallsLow:
        def __init__(self):
            self.low = low.build({"type": "Low"})

    # 旧路径（无受控上下文）保持原行为。
    obj = high.build({"type": "CallsLow"})
    assert isinstance(obj.low, Low)

    with controlled_build(role="layer", path="ctx"):
        with pytest.raises(RegistryError) as excinfo:
            high.build({"type": "CallsLow"})
    message = str(excinfo.value)
    assert "ctx" in message
    assert "反向依赖" in message
    assert "role='layer'" in message and "role='head'" in message


def test_controlled_guard_allows_downward_build_and_checks_recursion():
    high = Registry("high", role="head")
    low = Registry("low", role="layer")

    @low.register()
    class Low:
        pass

    @high.register()
    class CallsLow:
        def __init__(self):
            self.low = low.build({"type": "Low"})

    with controlled_build(role="head", path="ctx"):
        obj = high.build({"type": "CallsLow"})
    assert isinstance(obj.low, Low)

    rec = Registry("rec", role="layer")

    @rec.register()
    class Recursive:
        def __init__(self):
            rec.build({"type": "Recursive"})

    with controlled_build(role="layer", path="rec-ctx"):
        with pytest.raises(RegistryError) as excinfo:
            rec.build({"type": "Recursive"})
    message = str(excinfo.value)
    assert "rec-ctx" in message
    assert "构造递归" in message


def test_constructor_errors_are_still_not_wrapped_in_controlled_build():
    reg = Registry("t", role="operator")

    @reg.register()
    class Needs:
        def __init__(self):
            raise ValueError("ctor boom")

    with controlled_build(role="operator", path="ctx"):
        with pytest.raises(ValueError, match="ctor boom"):
            reg.build({"type": "Needs"})
