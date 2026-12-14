# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 组件注册表（Registry）
"""
组件注册表（Registry）

提供统一的组件注册 / 构建机制，使模型、数据集、变换、任务、
损失、指标等组件可以“注册即可用”，并支持从配置字典构建实例。

使用方式::

    from dvisionix.registry import MODELS

    @MODELS.register()
    class MyModel(...):
        ...

    model = MODELS.build({"type": "MyModel", "num_classes": 10})
"""

import difflib
import warnings
from typing import Any, Callable, Dict, Iterable, Optional

from dvisionix import errors as _errors

# 说明：``registry`` 与 ``errors`` 同属基础设施层，``errors`` 是所有层的共同底座；
# 注册表抛 ``RegistryError`` 才能让调用方用 ``except DVisionixError`` 统一捕获（BUG-053）。
# 别名让 ``raise RegistryError(...)`` 保持可静态识别（tools/gen_docs_inventory.py 按
# ``raise <Name>`` 统计异常使用次数），同时避免同层 import 的 R2 误报。
RegistryError = _errors.RegistryError


def _closest_name(key: str, candidates: Iterable[str]) -> Optional[str]:
    """返回与 ``key`` 拼写最接近的已注册名（报错 hint 用）；无相近项返回 None。"""
    matches = difflib.get_close_matches(str(key), sorted(set(candidates)), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _format_available(names: Iterable[str], limit: int = 60) -> str:
    """把已注册名格式化为可读列表（过长时截断并加省略号；空表返回 ``<无>``）。"""
    ordered = sorted(set(names))
    if not ordered:
        return "<无>"
    shown = ", ".join(ordered[:limit])
    return shown + (" ..." if len(ordered) > limit else "")


class Registry:
    """简单而通用的组件注册表。

    Args:
        name: 注册表名称（仅用于报错提示）。
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: Dict[str, Callable[..., Any]] = {}

    @property
    def name(self) -> str:
        """注册表名称。"""
        return self._name

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def __len__(self) -> int:
        return len(self._registry)

    def keys(self) -> Iterable[str]:
        """已注册的组件名列表（排序）。"""
        return self._registry.keys()

    def get(self, key: str) -> Callable[..., Any]:
        """按名称获取已注册组件；未注册时抛出 ``RegistryError``（含可用名与拼写建议）。"""
        if key not in self._registry:
            available = sorted(self._registry.keys())
            hint = f"registry {self._name!r} 已注册: {_format_available(available)}"
            suggestion = _closest_name(str(key), available)
            if suggestion:
                hint = f"是否想用 {suggestion!r}？" + hint
            hint += "；请检查配置里的 type 拼写，或先 import 对应子模块完成注册"
            raise RegistryError(
                f'"{key}" is not registered in registry "{self._name}". ' f"Available: {available}",
                hint=hint,
            )
        return self._registry[key]

    def register(
        self,
        obj: Optional[Callable[..., Any]] = None,
        *,
        name: Optional[str] = None,
        force: bool = False,
    ) -> Callable[..., Any]:
        """注册一个类/函数。可作为装饰器或直接调用。

        Examples:
            >>> @MODELS.register()
            ... class A: ...
            >>> @MODELS.register(name="B")
            ... class B: ...
            >>> MODELS.register(SomeClass)
        """

        def _do_register(target: Callable[..., Any]) -> Callable[..., Any]:
            key = name if name is not None else getattr(target, "__name__", None)
            if not isinstance(key, str) or not key.strip():
                raise RegistryError(
                    f"Cannot infer a valid name for the registered object "
                    f"(name={name!r}, registry={self._name!r}).",
                    hint="请显式传 name：@REG.register(name='my_component')；"
                    "或确保被注册类/函数有非空 __name__",
                )
            if key in self._registry and not force:
                raise RegistryError(
                    f'"{key}" is already registered in registry "{self._name}".',
                    hint=f"registry {self._name!r} 已有同名注册 {key!r}；请换一个 name，"
                    "或确认可安全覆盖时传 force=True",
                )
            self._registry[key] = target
            return target

        if obj is not None:
            return _do_register(obj)
        return _do_register

    def build(self, cfg: Dict[str, Any], **default_kwargs: Any) -> Any:
        """从配置字典构建实例。

        选择注册表条目的字段优先级：

        1. ``type`` —— **标准且推荐**，值可以是注册名（str）或可调用对象；
        2. ``_name_`` —— 显式别名，语义等同 ``type``；用于配置中已存在构造参数
           ``name``、又想明确表达「选择哪个组件」时；
        3. ``name`` —— **兼容旧用法**：仅当上面两者都不存在、且该值确实是已注册名时才
           作为注册名，同时发出 ``DeprecationWarning`` 提示迁移到 ``type``。

        除被选中的键之外，其余字段一律原样作为构造参数传给构建目标。因此
        ``{"type": "timm_backbone", "name": "resnet18"}`` 里的 ``name`` 会正常传给
        ``TimmBackbone(name=...)``，不会被当作注册名消耗掉（这正是 v1.0.0 的行为，
        也是 ``dvisionix/config/defaults/*.yaml`` 一直依赖的约定）。

        ``default_kwargs`` 会被配置覆盖。
        """
        if not isinstance(cfg, dict):
            raise RegistryError(
                f"cfg must be a dict, got {type(cfg)}",
                hint=f"registry {self._name!r}.build 需要配置字典，"
                "例如 {'type': '<已注册名>', ...}（或 build_from_cfg(cfg, registry)）",
            )
        cfg = dict(cfg)

        obj_type = cfg.pop("type", None)
        if obj_type is None:
            obj_type = cfg.pop("_name_", None)
        if obj_type is None and "name" in cfg:
            # 兼容路径：只有当 name 的值确实是本注册表的键（或可调用对象）时，
            # 才把它当作选择器消费；否则原样留给构造函数。
            candidate = cfg["name"]
            if callable(candidate) or (isinstance(candidate, str) and candidate in self):
                obj_type = cfg.pop("name")
                warnings.warn(
                    f'registry "{self._name}": 使用 "name" 作为注册表键已废弃，'
                    f'请改为 "type": {obj_type!r}；'
                    f'若确实想传构造参数，请同时用 "type" 显式指定组件。',
                    DeprecationWarning,
                    stacklevel=2,
                )
        if obj_type is None:
            raise RegistryError(
                'cfg must contain a "type" field '
                '(legacy "name" and explicit "_name_" are also accepted)',
                hint=f"registry {self._name!r} 的配置必须写 type（旧写法 _name_ 或"
                "已注册名形式的 name 仍兼容）；例如 {type: <已注册名>, ...}。"
                f"已注册: {_format_available(self._registry.keys())}",
            )
        if isinstance(obj_type, str):
            builder = self.get(obj_type)
        elif callable(obj_type):
            builder = obj_type
        else:
            raise RegistryError(
                f"cfg[type] must be str or callable, got {type(obj_type)}",
                hint="type 需为已注册名字符串，或可直接调用的类/函数对象（例如 type: simple_cnn）",
            )

        kwargs = dict(default_kwargs)
        kwargs.update(cfg)
        return builder(**kwargs)

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, items={sorted(self._registry.keys())})"


def build_from_cfg(cfg: Dict[str, Any], registry: Registry, **default_kwargs: Any) -> Any:
    """从配置字典和指定注册表构建实例的便捷函数。"""
    return registry.build(cfg, **default_kwargs)


# 全局注册表（各组件模块在导入时向其注册）
MODELS = Registry("models")
BACKBONES = Registry("backbones")
LAYERS = Registry("layers")
NECKS = Registry("necks")
HEADS = Registry("heads")
DATASETS = Registry("datasets")
TRANSFORMS = Registry("transforms")
TASKS = Registry("tasks")
LOSSES = Registry("losses")
METRICS = Registry("metrics")

__all__ = [
    "Registry",
    "build_from_cfg",
    "MODELS",
    "BACKBONES",
    "LAYERS",
    "NECKS",
    "HEADS",
    "DATASETS",
    "TRANSFORMS",
    "TASKS",
    "LOSSES",
    "METRICS",
]
