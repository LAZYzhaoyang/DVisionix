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
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

# 基础设施层内 registry 依赖 errors 异常族：``errors`` 是所有层的共同底座，注册表抛
# ``RegistryError`` 才能让调用方用 ``except DVisionixError`` 统一捕获（BUG-053）。
# 同层跨模块 import 已按 DR-MODEL-01 在 docs/architecture/layers.yaml 登记 R2 例外。
# 直接导入后 ``from dvisionix.registry import RegistryError`` 仍可用（兼容旧调用方）。
from .errors import RegistryError

#: 新受控装配链使用的逻辑角色 -> 机器层级（数字越小越上层）。
#: 旧 Registry 调用在未启用 ``controlled_build`` 时不读取本表，语义保持不变。
ROLE_LEVELS: Dict[str, int] = {
    "model": 0,
    "component": 1,
    "backbone": 1,
    "neck": 1,
    "head": 1,
    "classifier": 1,
    "detector": 1,
    "segmenter": 1,
    "adapter": 1,
    "block": 2,
    "layer": 2,
    "operator": 2,
    "shared": 3,
    "spec": 3,
    "infrastructure": 4,
}


class _ControlledBuildState:
    """一次受控构建的状态（ContextVar 隔离，不污染旧路径）。"""

    def __init__(self, root_role: str, path: str) -> None:
        self.root_role = root_role
        self.path = path
        self.stack: List[Dict[str, Any]] = []


_CONTROLLED_BUILD: ContextVar[Optional[_ControlledBuildState]] = ContextVar(
    "dvisionix_controlled_build", default=None
)


def _validate_role(role: Any, *, where: str) -> Optional[str]:
    """校验可选角色；``None`` 表示不声明。未知角色明确报错（不猜测层级）。"""
    if role is None:
        return None
    if not isinstance(role, str) or role not in ROLE_LEVELS:
        raise RegistryError(
            f"{where}: 未知 role={role!r}",
            hint=f"可用 role: {sorted(ROLE_LEVELS)}；role 仅用于新受控构建链，"
            "不声明时保持旧 Registry 行为",
        )
    return role


@contextmanager
def controlled_build(role: str = "model", path: str = "build") -> Iterator[_ControlledBuildState]:
    """启用新受控构建链的角色/递归守卫。

    只有显式进入本上下文后，``Registry.build`` 才会核对:

    - 目标条目 role 的机器层级不得高于当前构建者（禁止反向/向上依赖）；
    - 同一 builder 或同一 registry/key 不得出现在当前构造栈中（构造递归）。

    旧 ``MODELS.build`` / ``build_model`` / 检测器装配等路径从不进入本上下文，
    因而其异常类型、消息和合法组合保持原样。
    """
    validated = _validate_role(role, where="controlled_build")
    assert validated is not None
    state = _ControlledBuildState(validated, path)
    token = _CONTROLLED_BUILD.set(state)
    try:
        yield state
    finally:
        _CONTROLLED_BUILD.reset(token)


def current_controlled_build() -> Optional[_ControlledBuildState]:
    """返回当前受控构建状态；不在受控上下文时返回 ``None``。"""
    return _CONTROLLED_BUILD.get()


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

    def __init__(self, name: str, *, role: Optional[str] = None) -> None:
        self._name = name
        self._registry: Dict[str, Callable[..., Any]] = {}
        self._role = _validate_role(role, where=f"Registry({name!r})")
        self._roles: Dict[str, Optional[str]] = {}

    @property
    def name(self) -> str:
        """注册表名称。"""
        return self._name

    @property
    def role(self) -> Optional[str]:
        """注册表默认逻辑角色（未声明时为 ``None``）。"""
        return self._role

    def role_of(self, key: str) -> Optional[str]:
        """条目逻辑角色：显式 ``register(role=...)`` 优先，否则注册表默认角色。"""
        return self._roles.get(key, self._role)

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
        role: Optional[str] = None,
    ) -> Callable[..., Any]:
        """注册一个类/函数。可作为装饰器或直接调用。

        Examples:
            >>> @MODELS.register()
            ... class A: ...
            >>> @MODELS.register(name="B")
            ... class B: ...
            >>> MODELS.register(SomeClass)
        """
        validated_role = _validate_role(role, where=f"Registry({self._name!r}).register")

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
            self._roles[key] = validated_role if validated_role is not None else self._role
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
                hint="type 需为已注册名字符串，或可直接调用的类/函数对象"
                "（例如 type: linear_classifier）",
            )

        kwargs = dict(default_kwargs)
        kwargs.update(cfg)

        state = _CONTROLLED_BUILD.get()
        frame: Optional[Dict[str, Any]] = None
        if state is not None:
            target_role = (
                self._roles.get(obj_type, self._role) if isinstance(obj_type, str) else self._role
            )
            source_role = state.stack[-1]["role"] if state.stack else state.root_role
            if target_role is not None and source_role is not None:
                source_level = ROLE_LEVELS[source_role]
                target_level = ROLE_LEVELS[target_role]
                if target_level < source_level:
                    raise RegistryError(
                        f"{state.path}: 受控构建拒绝反向依赖：当前 role={source_role!r}"
                        f"（level {source_level}）不能构建 {self._name}:{obj_type!r}"
                        f"（role={target_role!r}, level {target_level}）",
                        hint="请按 Model -> Component -> Block/Layer/Operator 方向构建；"
                        "旧装配路径未启用该守卫，新受控装配请检查阶段 role/type 或构造函数依赖",
                    )
            entry_key = (self._name, obj_type if isinstance(obj_type, str) else None)
            for existing in state.stack:
                if existing["builder_id"] == id(builder) or (
                    entry_key[1] is not None and existing["entry"] == entry_key
                ):
                    raise RegistryError(
                        f"{state.path}: 检测到构造递归：{self._name}:{obj_type!r} "
                        "在当前构造栈中重复出现",
                        hint="配置或构造器互相递归构建；新受控装配不支持环，"
                        "请拆分为线性 stages 或显式工厂函数",
                    )
            frame = {
                "role": target_role or source_role,
                "entry": entry_key,
                "builder_id": id(builder),
            }
            state.stack.append(frame)
        try:
            return builder(**kwargs)
        finally:
            if state is not None and frame is not None:
                state.stack.pop()

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, items={sorted(self._registry.keys())})"


def build_from_cfg(cfg: Dict[str, Any], registry: Registry, **default_kwargs: Any) -> Any:
    """从配置字典和指定注册表构建实例的便捷函数。"""
    return registry.build(cfg, **default_kwargs)


# 全局注册表（各组件模块在导入时向其注册）
# 只有模型/组件相关注册表声明默认 role；其余注册表保持 role-less 旧语义。
MODELS = Registry("models", role="model")
BACKBONES = Registry("backbones", role="backbone")
LAYERS = Registry("layers", role="layer")
NECKS = Registry("necks", role="neck")
HEADS = Registry("heads", role="head")
DATASETS = Registry("datasets")
TRANSFORMS = Registry("transforms")
TASKS = Registry("tasks")
LOSSES = Registry("losses", role="component")
METRICS = Registry("metrics")

__all__ = [
    "Registry",
    "build_from_cfg",
    "ROLE_LEVELS",
    "controlled_build",
    "current_controlled_build",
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
