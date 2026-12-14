# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-053 回归测试：RegistryError 接线、异常族统一捕获与导出 ExportError。
"""BUG-053 回归测试：异常族接线（``RegistryError`` / ``ExportError``）。

背景：

- ``errors.py`` 声明了完整异常族，但 ``RegistryError`` 与 ``ExportError`` 从未被 raise；
- ``Registry`` 的失败路径抛裸 ``KeyError`` / ``TypeError`` / ``ValueError``，调用方
  无法用 ``except DVisionixError`` 统一兜底，CLI 退出码契约难以保证。

修复后的契约：

- ``Registry.get`` / ``register`` / ``build`` / ``build_from_cfg`` 的所有自身错误
  路径改抛 ``RegistryError``（含原文案 + hint：可用注册名 / 拼写建议 / 修复方式），
  不再抛裸 ``KeyError`` / ``TypeError`` / ``ValueError``；
- 目标组件构造函数抛出的参数错误**不包装**（契约 ``C-REG-04``：构造错误由组件类抛出）；
- 调用方 ``except DVisionixError`` 可同时捕获注册表/导出错误；
- 导出模块的实际执行/校验失败抛 ``ExportError``（同时保持与既有
  ``RuntimeError``/``ConfigError``/``ValueError``/``NotImplementedError`` 测试契约的兼容）。
"""

import functools
import json

import pytest

# 显式导入以完成注册（惰性导入契约）
import dvisionix.metrics  # noqa: F401
import dvisionix.models  # noqa: F401
import dvisionix.training  # noqa: F401
from dvisionix.errors import (  # noqa: E402
    DVisionixError,
    ExportError,
    RegistryError,
)
from dvisionix.registry import MODELS, Registry, build_from_cfg  # noqa: E402

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 异常族声明/层次
# ---------------------------------------------------------------------------


def test_errors_family_hierarchy_and_str():
    """RegistryError / ExportError 必须继承 DVisionixError，并支持 hint 输出。"""
    assert issubclass(RegistryError, DVisionixError)
    assert issubclass(ExportError, DVisionixError)
    error = RegistryError("发生了什么", hint="应该怎么办")
    assert isinstance(error, DVisionixError)
    assert str(error) == "发生了什么\n提示：应该怎么办"
    assert error.message == "发生了什么"
    assert error.hint == "应该怎么办"
    # 无 hint 时只输出 message
    assert str(RegistryError("只有消息")) == "只有消息"


def test_errors_all_exports_used_classes():
    import dvisionix.errors as errors

    assert "RegistryError" in errors.__all__
    assert "ExportError" in errors.__all__
    assert getattr(errors, "RegistryError") is RegistryError
    assert getattr(errors, "ExportError") is ExportError


# ---------------------------------------------------------------------------
# Registry：所有自身错误路径抛 RegistryError（修复前为裸异常）
# ---------------------------------------------------------------------------


def _registry_with_models():
    reg = Registry("demo")

    @reg.register(name="alpha")
    class Alpha:
        pass

    @reg.register(name="beta")
    class Beta:
        def __init__(self, a):
            self.a = a

    return reg, Alpha, Beta


def test_missing_key_get_raises_registry_error_with_available_and_suggestion():
    reg, _alpha, _beta = _registry_with_models()

    with pytest.raises(RegistryError) as excinfo:
        reg.get("alfa")  # 拼写近似 alpha

    error = excinfo.value
    assert isinstance(error, DVisionixError)
    assert not isinstance(error, KeyError), "不得再抛裸 KeyError"
    message = str(error)
    hint = error.hint or ""
    assert "alpha" in message and "beta" in message  # 原文案保留可用列表
    assert "alpha" in hint  # hint 给出可用注册名
    assert "是否想用" in hint and "alpha" in hint  # 拼写建议
    assert "import" in hint or "type" in hint  # 修复提示


def test_missing_key_build_raises_registry_error_with_available_hint():
    reg, _alpha, _beta = _registry_with_models()

    with pytest.raises(RegistryError) as excinfo:
        reg.build({"type": "no_such_component"})

    error = excinfo.value
    assert not isinstance(error, KeyError)
    assert "no_such_component" in str(error)
    assert "alpha" in (error.hint or "")
    assert "Registry" in str(error) or "registry" in str(error)


def test_build_without_selector_raises_registry_error():
    reg, _alpha, _beta = _registry_with_models()

    with pytest.raises(RegistryError) as excinfo:
        reg.build({"a": 1})

    error = excinfo.value
    assert not isinstance(error, KeyError)
    assert "type" in str(error)
    assert "type" in (error.hint or "")


def test_build_non_dict_cfg_raises_registry_error():
    reg, _alpha, _beta = _registry_with_models()

    with pytest.raises(RegistryError) as excinfo:
        reg.build(["not", "a", "dict"])  # type: ignore[arg-type]

    error = excinfo.value
    assert not isinstance(error, TypeError)
    assert "dict" in str(error)
    assert "配置字典" in (error.hint or "")


def test_build_invalid_type_selector_raises_registry_error():
    reg, _alpha, _beta = _registry_with_models()

    with pytest.raises(RegistryError) as excinfo:
        reg.build({"type": 123})

    error = excinfo.value
    assert not isinstance(error, TypeError)
    assert "str or callable" in str(error)
    assert "type" in (error.hint or "")


def test_duplicate_register_raises_registry_error_and_force_overrides():
    reg, Alpha, _beta = _registry_with_models()

    class Replacement:
        pass

    with pytest.raises(RegistryError) as excinfo:
        reg.register(Replacement, name="alpha")
    error = excinfo.value
    assert not isinstance(error, KeyError)
    assert "alpha" in str(error)
    assert "force=True" in (error.hint or "")
    assert reg.get("alpha") is Alpha  # 未被覆盖

    reg.register(Replacement, name="alpha", force=True)
    assert reg.get("alpha") is Replacement


def test_register_without_inferable_name_raises_registry_error():
    reg = Registry("demo")
    with pytest.raises(RegistryError) as excinfo:
        reg.register(object())  # type: ignore[arg-type]
    error = excinfo.value
    assert not isinstance(error, ValueError)
    assert "name" in (error.hint or "")
    assert "name=" in (error.hint or "") or "__name__" in (error.hint or "")


def test_register_non_string_name_raises_registry_error():
    reg = Registry("demo")

    class Item:
        pass

    with pytest.raises(RegistryError) as excinfo:
        reg.register(Item, name=123)  # type: ignore[arg-type]
    assert not isinstance(excinfo.value, TypeError)
    assert "name" in (excinfo.value.hint or "")


def test_build_from_cfg_unknown_raises_registry_error():
    with pytest.raises(RegistryError) as excinfo:
        build_from_cfg({"type": "definitely_not_registered"}, MODELS)
    error = excinfo.value
    assert isinstance(error, DVisionixError)
    assert "definitely_not_registered" in str(error)
    assert error.hint


def test_global_registry_unknown_key_unified_catchable():
    """调用方 ``except DVisionixError`` 可统一捕获注册表错误。"""
    caught = []
    try:
        MODELS.build({"type": "no_such_model"})
    except DVisionixError as exc:
        caught.append(exc)
    assert len(caught) == 1
    assert isinstance(caught[0], RegistryError)


def test_constructor_argument_error_is_not_wrapped():
    """契约 C-REG-04：build 只转发参数，目标类构造错误原样抛出（不包装为 RegistryError）。"""
    reg, _alpha, Beta = _registry_with_models()

    with pytest.raises(TypeError) as excinfo:
        reg.build({"type": "beta"})  # Beta 缺少必填参数 a
    assert not isinstance(excinfo.value, RegistryError)
    assert "a" in str(excinfo.value)


def test_register_decorator_and_direct_call_still_work():
    reg = Registry("demo")

    @reg.register()
    class Foo:
        pass

    class Bar:
        pass

    reg.register(Bar, name="bar")
    assert reg.get("Foo") is Foo
    assert reg.get("bar") is Bar
    assert isinstance(reg.build({"type": "Foo"}), Foo)
    # 装饰器与直接调用走同一套 name 校验
    assert isinstance(reg.get("bar"), type)


def test_cli_check_dataset_catches_registry_error_and_returns_one(tmp_path, capsys):
    """CLI 统一捕获：未知预设经 RegistryError → check_dataset 打印错误并返回退出码 1。"""
    from tools import check_dataset

    capsys.readouterr()
    code = check_dataset.main(
        ["--preset", "definitely_not_a_preset", "--preset-root", str(tmp_path), "--json"]
    )
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert code == 1
    assert payload["ok"] is False
    assert any("definitely_not_a_preset" in item for item in payload["errors"]), payload


def test_register_partial_with_explicit_name_supported():
    """可调用对象无 __name__ 时显式 name 仍可注册（不误触发 name 校验）。"""
    reg = Registry("demo")

    def make(a, b=2):
        return (a, b)

    reg.register(functools.partial(make, b=5), name="partial_maker")
    assert reg.build({"type": "partial_maker", "a": 1}) == (1, 5)
