# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M 受控组合（原生算子/组合/适配器/顺序链/共享双塔）
"""S1-M 受控组合。

本模块位于装配层（level 0），复用既有 ``LAYERS`` / ``MODELS`` 注册表，
不新增注册表，也不实现通用 DAG、命名图、拓扑排序或多实例调用表。

新装配的严格行为:

- 仅在 ``chain_model`` / ``shared_tower_model`` 与新增组合的构建路径启用
  角色/递归守卫（``controlled_build``）；旧装配器不进入该上下文。
- ``chain_model`` 只做顺序 stages；连接检查失败（adapter_required /
  incompatible / unverified）即构造期失败，不自动插适配器。
- 只有唯一上游明确给出通道时，才在顶层顺序阶段自动注入
  ``in_channels`` / ``in_channels_list`` / ``in_features`` 并记录来源。
- ``shared_tower_model`` 的两个输入使用同一编码器与同一共享层实例；不声明
  任务、预测或导出能力。

可运行合成配置样例见 ``tests/fixtures/s1_m/*.yaml``（非任务模型，不进入
可训练官方配置自动发现门禁；由本模块的专属测试加载并真实前向）。
"""

import copy
import inspect
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..errors import ConfigError
from ..registry import (
    BACKBONES,
    HEADS,
    LAYERS,
    MODELS,
    NECKS,
    Registry,
    controlled_build,
    current_controlled_build,
)
from .base import BaseModel
from .spec import (
    ANY,
    UNKNOWN,
    ConnectionStatus,
    FeatureSpec,
    ModuleSpec,
    PortSpec,
    TensorSpec,
    check_connection,
    describe_module,
)

#: 受控阶段 role -> 注册表。新阶段只允许这些逻辑角色（model 不作为 stage，
#: 避免嵌套模型/配置环；完整 DAG 不在本轮范围）。
_STAGE_ROLE_REGISTRIES: Dict[str, Registry] = {
    "backbone": BACKBONES,
    "neck": NECKS,
    "head": HEADS,
    "operator": LAYERS,
    "layer": LAYERS,
    "block": LAYERS,
    "adapter": LAYERS,
}
_SEARCH_REGISTRIES = (LAYERS, BACKBONES, NECKS, HEADS)
_INJECTABLE_PARAMS = ("in_channels", "in_channels_list", "in_features")


def _signature_params(target: Any) -> Dict[str, inspect.Parameter]:
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):  # pragma: no cover - 内建/包装对象
        return {}
    return {
        name: param
        for name, param in parameters.items()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def _required_missing(target: Any, cfg: Dict[str, Any]) -> List[str]:
    missing = []
    for name, param in _signature_params(target).items():
        if param.default is inspect.Parameter.empty and name not in cfg:
            missing.append(name)
    return missing


def _unknown_params(target: Any, cfg: Dict[str, Any], *, path: str) -> List[str]:
    params = _signature_params(target)
    if not params:
        return []
    allowed = set(params) | {"type"}
    return [key for key in cfg if key not in allowed]


def _resolve_node(
    node: Any,
    *,
    path: str,
    require_role: bool,
) -> Tuple[Registry, str, str, str]:
    """解析新节点配置 -> (registry, type_name, entry_role, role)。"""
    if not isinstance(node, dict):
        raise ConfigError(
            f"{path} 必须是组件配置字典（当前 {type(node).__name__}）",
            hint="新阶段写法: {role: <stage role>, type: <注册名>, ...}",
        )
    type_name = node.get("type")
    if not isinstance(type_name, str) or not type_name.strip():
        raise ConfigError(
            f"{path} 缺少合法的 type（当前 {type_name!r}）",
            hint="每个新阶段必须显式写 type；_name_/name 兼容选择器不用于受控装配",
        )
    role = node.get("role")
    if require_role and (not isinstance(role, str) or not role.strip()):
        raise ConfigError(
            f"{path} 缺少合法的 role（当前 {role!r}）",
            hint=f"chain_model 的每个 stage 必须写 role/type；可用 role: {sorted(_STAGE_ROLE_REGISTRIES)}",
        )
    if role is not None:
        if not isinstance(role, str) or role not in _STAGE_ROLE_REGISTRIES:
            raise ConfigError(
                f"{path} 的 role={role!r} 不适用于受控阶段",
                hint=f"可用 role: {sorted(_STAGE_ROLE_REGISTRIES)}；model 不能作为 stage",
            )
        registry = _STAGE_ROLE_REGISTRIES[role]
        if type_name not in registry:
            raise ConfigError(
                f"{path} 在 role={role!r} 对应的注册表 {registry.name!r} 中找不到 {type_name!r}",
                hint=f"该 role 的可用键示例: {sorted(registry.keys())[:12]}",
            )
        entry_role = registry.role_of(type_name)
        if entry_role is not None and entry_role != role:
            raise ConfigError(
                f"{path}: role={role!r} 与 {type_name!r} 的注册角色 {entry_role!r} 不一致",
                hint="新阶段 role 必须匹配注册条目的角色（如 operator/block/adapter/backbone/neck/head/layer）",
            )
        return registry, type_name, entry_role or role, role

    # role 未声明（仅组合内部/shared_tower 可选）：按 type 搜索唯一注册表。
    candidates = [reg for reg in _SEARCH_REGISTRIES if type_name in reg]
    if not candidates:
        raise ConfigError(
            f"{path} 引用了未注册的受控组件: {type_name!r}",
            hint="请检查 type 拼写，或补充 role；可用注册表: LAYERS/BACKBONES/NECKS/HEADS",
        )
    if len(candidates) > 1:
        raise ConfigError(
            f"{path} 的 type={type_name!r} 同时存在于多个注册表，无法唯一解析",
            hint="请显式写 role 指定目标组件层",
        )
    registry = candidates[0]
    entry_role = registry.role_of(type_name)
    return registry, type_name, entry_role or "unknown", entry_role or "unknown"


def _inject_kwargs(
    cfg: Dict[str, Any],
    target: Any,
    *,
    prev_spec: Optional[FeatureSpec],
    allow_injection: bool,
    path: str,
    source_path: Optional[str],
    provenance: Dict[str, Dict[str, str]],
) -> None:
    if not allow_injection or prev_spec is None:
        return
    params = _signature_params(target)
    injected: Dict[str, str] = {}
    channels = prev_spec.channels
    if isinstance(channels, int):
        for key in ("in_channels", "in_features"):
            if key in params and key not in cfg:
                cfg[key] = channels
                injected[key] = source_path or "<previous>"
    elif isinstance(channels, tuple):
        if "in_channels_list" in params and "in_channels_list" not in cfg:
            cfg["in_channels_list"] = list(channels)
            injected["in_channels_list"] = source_path or "<previous>"
    if injected:
        provenance[path] = injected


def _root_input_spec(port: Optional[PortSpec]) -> FeatureSpec:
    """新装配入口的输入特征（图像）声明；仅用于形状/步幅推导，不猜测通道。"""
    channels: Any = ANY
    if port is not None and isinstance(port.spec.channels, int):
        channels = port.spec.channels
    source = "image"
    if port is not None and isinstance(port.spec.source, str) and port.spec.source != ANY:
        source = port.spec.source
    return FeatureSpec(
        semantic="image",
        channels=channels,
        stride=1,
        source=source,
        num_levels=1,
        value_semantics=port.spec.value_semantics if port is not None else None,
    )


def _derive_outputs(
    module: nn.Module,
    *,
    spec: ModuleSpec,
    input_spec: FeatureSpec,
    input_name: Optional[str],
    path: str,
) -> Dict[str, FeatureSpec]:
    hook = getattr(module, "derive_output_specs", None)
    if callable(hook):
        mapping = {input_name or "input": input_spec}
        try:
            result = hook(dict(mapping))
        except ConfigError as exc:
            prefix = f"{path}: "
            if exc.message.startswith(prefix):
                raise
            raise ConfigError(prefix + exc.message, hint=exc.hint) from exc
        except Exception as exc:  # pragma: no cover - 防御自定义实现
            raise ConfigError(
                f"{path}: {type(module).__name__}.derive_output_specs() 失败: {exc}",
                hint="derive_output_specs(inputs) 必须返回 {端口名: FeatureSpec} 映射",
            ) from exc
        if not isinstance(result, Mapping):
            raise ConfigError(
                f"{path}: derive_output_specs() 必须返回映射，当前 {type(result).__name__}",
                hint="返回 {输出端口名: FeatureSpec}",
            )
        outputs: Dict[str, FeatureSpec] = {}
        for name, value in result.items():
            if isinstance(value, PortSpec):
                outputs[name] = value.spec
            elif isinstance(value, FeatureSpec):
                outputs[name] = value
            else:
                raise ConfigError(
                    f"{path}: derive_output_specs()[{name!r}] 必须是 FeatureSpec/PortSpec",
                    hint="返回 {输出端口名: FeatureSpec}",
                )
        return outputs
    return {name: port.spec for name, port in spec.outputs.items()}


@dataclass
class _NodeBuild:
    module: nn.Module
    spec: ModuleSpec
    input_name: Optional[str]
    input_spec: Optional[FeatureSpec]
    output_spec: Optional[FeatureSpec]


def _build_node(
    node: Any,
    *,
    path: str,
    require_role: bool,
    prev_spec: Optional[FeatureSpec],
    allow_injection: bool,
    check_input_connection: bool,
    provenance: Dict[str, Dict[str, str]],
    source_path: Optional[str] = None,
) -> _NodeBuild:
    """构建一个新阶段并完成声明/连接/输出规格推导。调用方负责受控上下文。"""
    if isinstance(node, nn.Module):
        module = node
        spec = describe_module(module)
        if len(spec.inputs) > 1:
            raise ConfigError(
                f"{path}: 顺序阶段只支持单一输入端口，当前声明 {sorted(spec.inputs)}",
                hint="顺序链不支持多输入 DAG；请使用单个输入或显式包装模块",
            )
        input_name = next(iter(spec.inputs), None)
        input_spec = spec.inputs[input_name].spec if input_name is not None else None
    else:
        registry, type_name, entry_role, role = _resolve_node(
            node, path=path, require_role=require_role
        )
        cfg = {key: value for key, value in node.items() if key != "role"}
        target = registry.get(type_name)
        if check_input_connection and prev_spec is None:
            raise ConfigError(
                f"{path}: 缺少上游规格，无法验证连接",
                hint="非首阶段必须能解析上游输出规格；不得把未验证当作兼容",
            )
        _inject_kwargs(
            cfg,
            target,
            prev_spec=prev_spec,
            allow_injection=allow_injection,
            path=path,
            source_path=source_path,
            provenance=provenance,
        )
        unknown = _unknown_params(target, cfg, path=path)
        if unknown:
            raise ConfigError(
                f"{path}.{unknown[0]} 不是合法配置键（组件 {type_name!r} 的构造签名不支持）",
                hint=f"合法键: {sorted(set(_signature_params(target)) | {'type', 'role'})}",
            )
        missing = _required_missing(target, cfg)
        if missing:
            raise ConfigError(
                f"{path}: 缺少必需构造参数 {missing}（组件 {type_name!r}, role={role!r}）",
                hint="补齐参数；输入通道/维度仅在唯一上游可确定时可自动注入，"
                "并需显式声明其余规格",
            )
        state = None
        try:
            from ..registry import current_controlled_build

            state = current_controlled_build()
        except Exception:  # pragma: no cover
            state = None
        if state is not None:
            state.path = path
        module = registry.build(cfg)
        spec = describe_module(module)
        if len(spec.inputs) > 1:
            raise ConfigError(
                f"{path}: 顺序阶段只支持单一输入端口，当前声明 {sorted(spec.inputs)}",
                hint="顺序链不支持多输入 DAG；请使用单个输入或显式包装模块",
            )
        input_name = next(iter(spec.inputs), None)
        input_spec = spec.inputs[input_name].spec if input_name is not None else None

    target_input = spec.inputs.get(input_name) if input_name is not None else None
    if check_input_connection:
        if target_input is None:
            raise ConfigError(
                f"{path}: 目标未声明输入端口规格，连接状态为 unverified（不得当作兼容）",
                hint="为目标组件补充 module_spec()/旧属性声明，或使用带明确规格的新组件",
            )
        result = check_connection(
            prev_spec,
            target_input.spec,
            source_path=source_path or "<previous>",
            target_path=path,
        )
        if result.status != ConnectionStatus.COMPATIBLE:
            raise ConfigError(
                f"{path}: 连接检查未通过 ({result.status})：{result.reason}",
                hint=(
                    f"actual={result.actual or '<未声明>'}, expected={result.expected or '<未声明>'}；"
                    + (result.hint or "请显式补适配器或修正声明")
                ),
            )
    if check_input_connection:
        derive_input = prev_spec
    else:
        derive_input = _root_input_spec(target_input)
    assert derive_input is not None
    if input_name is not None:
        derive_input = (
            prev_spec
            if prev_spec is not None
            else FeatureSpec(
                semantic=derive_input.semantic,
                channels=derive_input.channels,
                stride=derive_input.stride,
                source=derive_input.source,
                value_semantics=derive_input.value_semantics,
                num_levels=1,
            )
        )
    outputs = _derive_outputs(
        module,
        spec=spec,
        input_spec=derive_input,
        input_name=input_name,
        path=path,
    )
    if len(outputs) > 1:
        raise ConfigError(
            f"{path}: 模块声明多个输出端口 {sorted(outputs)}，顺序链只支持单一输出",
            hint="显式 select 或包装为单输出组件；本轮不做命名图/多输出路由",
        )
    output_spec = next(iter(outputs.values())) if outputs else None
    return _NodeBuild(
        module=module,
        spec=spec,
        input_name=input_name,
        input_spec=input_spec,
        output_spec=output_spec,
    )


class _ControlledBase(BaseModel):
    """新模型共用：不声明任务能力。"""

    supported_tasks: Tuple[str, ...] = ()
    task_type = None


@LAYERS.register(role="operator")
@LAYERS.register(name="conv2d", role="operator")
class NativeConv2d(nn.Module):
    """最小原生 Conv2d 包装（受控 LAYERS 条目）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=bias,
        )

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="operator",
            inputs={
                "input": PortSpec(
                    "input",
                    FeatureSpec(
                        semantic=ANY,
                        channels=self.in_channels,
                        stride=ANY,
                        num_levels=ANY,
                    ),
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map",
                    channels=self.out_channels,
                    stride=None,
                    num_levels=1,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        out_stride: Any = None
        if isinstance(source.stride, int):
            out_stride = source.stride * self.stride
        return {
            "output": FeatureSpec(
                semantic="feature_map",
                channels=self.out_channels,
                stride=out_stride,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
                num_levels=1,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@LAYERS.register(role="operator")
@LAYERS.register(name="linear", role="operator")
class NativeLinear(nn.Module):
    """最小原生 Linear 包装（feature_vector -> feature_vector）。"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(int(in_features), int(out_features), bias=bias)

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="operator",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_vector",
                    channels=self.linear.in_features,
                    stride=ANY,
                    normalization=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=self.linear.out_features,
                    normalization=None,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        return {
            "output": FeatureSpec(
                semantic="feature_vector",
                channels=self.linear.out_features,
                source=source.source,
                space=source.space,
                normalization=None,
                value_semantics=None,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@LAYERS.register(role="operator")
@LAYERS.register(name="batch_norm2d", role="operator")
class NativeBatchNorm2d(nn.Module):
    """最小原生 BatchNorm2d 包装。"""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(
            int(num_features),
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="operator",
            inputs={
                "input": FeatureSpec(
                    semantic=ANY,
                    channels=self.batch_norm.num_features,
                    stride=ANY,
                    num_levels=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map",
                    channels=self.batch_norm.num_features,
                    stride=None,
                    num_levels=1,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        return {
            "output": FeatureSpec(
                semantic="feature_map",
                channels=self.batch_norm.num_features,
                stride=source.stride if isinstance(source.stride, int) else None,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
                num_levels=1,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.batch_norm(x)


class _Activation(nn.Module):
    """无参数激活的共同规格/前向实现。"""

    _act_name = "relu"

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="operator",
            inputs={"input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
            outputs={"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        return {"output": _first_input(inputs)}


@LAYERS.register(role="operator")
@LAYERS.register(name="relu", role="operator")
class NativeRelu(_Activation):
    _act_name = "relu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x)


@LAYERS.register(role="operator")
@LAYERS.register(name="gelu", role="operator")
class NativeGelu(_Activation):
    _act_name = "gelu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


@LAYERS.register(role="operator")
@LAYERS.register(name="flatten", role="operator")
class NativeFlatten(nn.Module):
    """最小原生 Flatten 包装（默认从 dim 1 展平）。"""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = int(start_dim)
        self.end_dim = int(end_dim)

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="operator",
            inputs={"input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector", channels=None, source=None, normalization=None
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        channels = None
        if (
            isinstance(source.channels, int)
            and source.grid is not None
            and self.start_dim == 1
            and self.end_dim == -1
        ):
            channels = source.channels * source.grid[0] * source.grid[1]
        return {
            "output": FeatureSpec(
                semantic="feature_vector",
                channels=channels,
                source=source.source,
                space=source.space,
                normalization=None,
                value_semantics=source.value_semantics,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(x, self.start_dim, self.end_dim)


def _first_input(inputs: Mapping[str, FeatureSpec]) -> FeatureSpec:
    if not inputs:
        return FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)
    return next(iter(inputs.values()))


@contextmanager
def _build_scope(role: str, path: str):
    """组合构造器：已有受控上下文时复用（保留递归栈），否则新建。"""
    state = current_controlled_build()
    if state is not None:
        yield state
        return
    with controlled_build(role=role, path=path) as state:
        yield state


def _build_composition_child(
    cfg: Any,
    *,
    path: str,
    prev_spec: Optional[FeatureSpec],
    allow_injection: bool,
    provenance: Dict[str, Dict[str, str]],
    source_path: Optional[str],
) -> _NodeBuild:
    # 组合内部不在 chain 顶层自动注入；子阶段必须自己声明通道/输入维度。
    return _build_node(
        cfg,
        path=path,
        require_role=False,
        prev_spec=prev_spec,
        allow_injection=allow_injection,
        check_input_connection=prev_spec is not None,
        provenance=provenance,
        source_path=source_path,
    )


@LAYERS.register(role="block")
@LAYERS.register(name="identity", role="block")
class Identity(nn.Module):
    """恒等组合。"""

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="block",
            inputs={"input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
            outputs={"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        return {"output": _first_input(inputs)}

    def forward(self, x: Any) -> Any:
        return x


@LAYERS.register(role="block")
@LAYERS.register(name="sequential", role="block")
class Sequential(nn.Module):
    """顺序组合；子阶段接受模块实例或受控配置字典。"""

    def __init__(self, stages: Sequence[Any]) -> None:
        super().__init__()
        if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)) or not stages:
            raise ConfigError(
                "Sequential.stages 必须是非空列表",
                hint="stages: [{role: operator, type: conv2d, ...}, ...]",
            )
        provenance: Dict[str, Dict[str, str]] = {}
        modules: List[nn.Module] = []
        current: Optional[FeatureSpec] = None
        first_input: Optional[FeatureSpec] = None
        with _build_scope("block", "sequential") as state:
            for index, stage in enumerate(stages):
                path = f"stages[{index}]"
                state.path = path
                built = _build_composition_child(
                    stage,
                    path=path,
                    prev_spec=current,
                    allow_injection=False,
                    provenance=provenance,
                    source_path=f"stages[{index - 1}]" if index > 0 else None,
                )
                if index == 0 and built.input_spec is not None:
                    first_input = built.input_spec
                if built.output_spec is None:
                    if index < len(stages) - 1:
                        raise ConfigError(
                            f"{path}: 阶段未声明输出规格，无法连接下一阶段",
                            hint="补充 module_spec()/derive_output_specs() 或放在最后",
                        )
                    if built.output_spec is None and callable(
                        getattr(built.module, "derive_output_specs", None)
                    ):
                        derive_input = current or _root_input_spec(
                            PortSpec(built.input_name or "input", built.input_spec)
                            if built.input_spec is not None
                            else None
                        )
                        outs = _derive_outputs(
                            built.module,
                            spec=built.spec,
                            input_spec=derive_input,
                            input_name=built.input_name,
                            path=path,
                        )
                        built.output_spec = next(iter(outs.values())) if outs else None
                current = built.output_spec
                modules.append(built.module)
        self.stages = nn.ModuleList(modules)
        self._input_spec = first_input
        self._output_spec = current
        self.provenance = provenance

    def module_spec(self) -> ModuleSpec:
        inputs = (
            {"input": self._input_spec}
            if self._input_spec is not None
            else {"input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)}
        )
        outputs = (
            {"output": self._output_spec}
            if self._output_spec is not None
            else {"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)}
        )
        return ModuleSpec(role="block", inputs=inputs, outputs=outputs)

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        current = _first_input(inputs)
        for stage in self.stages:
            spec = describe_module(stage)
            if len(spec.inputs) > 1:
                raise ConfigError(
                    f"Sequential 子阶段 {type(stage).__name__} 声明多个输入端口",
                    hint="顺序组合不支持多输入 DAG",
                )
            input_name = next(iter(spec.inputs), None)
            target = spec.inputs[input_name].spec if input_name is not None else None
            if target is not None:
                result = check_connection(
                    current, target, source_path="previous", target_path="input"
                )
                if result.status != ConnectionStatus.COMPATIBLE:
                    raise ConfigError(
                        f"Sequential 连接失败 ({result.status}): {result.reason}",
                        hint=result.hint or "检查子阶段规格",
                    )
            outputs = _derive_outputs(
                stage,
                spec=spec,
                input_spec=current,
                input_name=input_name,
                path=type(stage).__name__,
            )
            if len(outputs) != 1:
                raise ConfigError(
                    f"Sequential 子阶段 {type(stage).__name__} 必须声明单一输出端口",
                    hint="当前输出端口: " + str(sorted(outputs)),
                )
            current = next(iter(outputs.values()))
        return {"output": current}

    def forward(self, x: Any) -> Any:
        for stage in self.stages:
            x = stage(x)
        return x


@LAYERS.register(role="block")
@LAYERS.register(name="repeat", role="block")
class Repeat(nn.Module):
    """重复同一模块结构；默认每份参数独立（逐个构建/深拷贝）。"""

    def __init__(self, module: Any, num_repeats: int) -> None:
        super().__init__()
        if not isinstance(num_repeats, int) or isinstance(num_repeats, bool) or num_repeats < 1:
            raise ConfigError(
                f"Repeat.num_repeats 必须是 >=1 的整数（当前 {num_repeats!r}）",
                hint="例如 num_repeats: 2",
            )
        self.num_repeats = num_repeats
        modules: List[nn.Module] = []
        provenance: Dict[str, Dict[str, str]] = {}
        with _build_scope("block", "repeat"):
            for index in range(num_repeats):
                path = f"modules[{index}]"
                if isinstance(module, nn.Module):
                    # 深拷贝确保各份参数独立，而不是共享同一个模块实例。
                    modules.append(copy.deepcopy(module))
                else:
                    built = _build_composition_child(
                        module,
                        path=path,
                        prev_spec=None,
                        allow_injection=False,
                        provenance=provenance,
                        source_path=None,
                    )
                    modules.append(built.module)
        self.modules_list = nn.ModuleList(modules)
        self.module_template = None
        self.provenance = provenance

    def _first_spec(self) -> ModuleSpec:
        return describe_module(self.modules_list[0])

    def module_spec(self) -> ModuleSpec:
        first = self._first_spec()
        last = describe_module(self.modules_list[-1])
        return ModuleSpec(
            role="block",
            inputs=dict(first.inputs),
            outputs=dict(last.outputs),
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        current = _first_input(inputs)
        for index, child in enumerate(self.modules_list):
            spec = describe_module(child)
            if len(spec.inputs) > 1:
                raise ConfigError(
                    f"Repeat 子模块[{index}] 声明多个输入端口",
                    hint="repeat 只支持单输入模块",
                )
            input_name = next(iter(spec.inputs), None)
            target = spec.inputs[input_name].spec if input_name is not None else None
            if target is not None:
                result = check_connection(
                    current, target, source_path="previous", target_path=f"modules[{index}]"
                )
                if result.status != ConnectionStatus.COMPATIBLE:
                    raise ConfigError(
                        f"Repeat 连接失败 ({result.status}): {result.reason}",
                        hint=result.hint or "检查被重复模块的规格",
                    )
            outputs = _derive_outputs(
                child,
                spec=spec,
                input_spec=current,
                input_name=input_name,
                path=f"modules[{index}]",
            )
            if len(outputs) != 1:
                raise ConfigError(
                    f"Repeat 子模块[{index}] 必须声明单一输出端口",
                    hint="输出端口: " + str(sorted(outputs)),
                )
            current = next(iter(outputs.values()))
        return {"output": current}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for child in self.modules_list:
            x = child(x)
        return x


@LAYERS.register(role="block")
@LAYERS.register(name="residual", role="block")
class Residual(nn.Module):
    """残差组合：output = input + branch(input)，不做 PyTorch 广播。"""

    def __init__(self, branch: Any) -> None:
        super().__init__()
        provenance: Dict[str, Dict[str, str]] = {}
        with _build_scope("block", "residual"):
            built = _build_composition_child(
                branch,
                path="branch",
                prev_spec=None,
                allow_injection=False,
                provenance=provenance,
                source_path=None,
            )
        self.branch = built.module
        self._branch_input_spec = built.input_spec
        self._branch_output_spec = built.output_spec
        self.provenance = provenance

    def module_spec(self) -> ModuleSpec:
        input_spec = self._branch_input_spec or FeatureSpec(
            semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY
        )
        output_spec = self._branch_output_spec or input_spec
        return ModuleSpec(
            role="block",
            inputs={"input": input_spec},
            outputs={"output": output_spec},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        spec = describe_module(self.branch)
        if len(spec.inputs) > 1:
            raise ConfigError("Residual.branch 声明多个输入端口", hint="只支持单输入分支")
        input_name = next(iter(spec.inputs), None)
        target = spec.inputs[input_name].spec if input_name is not None else None
        if target is not None:
            res = check_connection(source, target, source_path="input", target_path="branch.input")
            if res.status != ConnectionStatus.COMPATIBLE:
                raise ConfigError(
                    f"Residual 输入与分支输入不兼容 ({res.status}): {res.reason}",
                    hint=res.hint or "残差分支必须接受与主输入一致的规格",
                )
        outs = _derive_outputs(
            self.branch,
            spec=spec,
            input_spec=source,
            input_name=input_name,
            path="branch",
        )
        if len(outs) != 1:
            raise ConfigError("Residual.branch 必须声明单一输出端口", hint="不允许隐式多输出")
        branch_out = next(iter(outs.values()))
        res = check_connection(source, branch_out, source_path="input", target_path="branch.output")
        if res.status != ConnectionStatus.COMPATIBLE:
            raise ConfigError(
                f"Residual 分支输出与主输入不匹配 ({res.status}): {res.reason}",
                hint=res.hint or "残差要求分支输出与输入通道/步幅/语义一致，不隐式投影",
            )
        return {"output": source}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch(x)
        if tuple(out.shape) != tuple(x.shape):
            raise ValueError(
                f"Residual 要求分支输出与输入形状完全一致，input={tuple(x.shape)}, "
                f"branch={tuple(out.shape)}；拒绝广播"
            )
        return x + out


@LAYERS.register(role="block")
@LAYERS.register(name="parallel", role="block")
class Parallel(nn.Module):
    """并行分支组合：返回按 branches 顺序排列的输出列表。"""

    def __init__(self, branches: Sequence[Any]) -> None:
        super().__init__()
        if not isinstance(branches, Sequence) or isinstance(branches, (str, bytes)) or not branches:
            raise ConfigError(
                "Parallel.branches 必须是非空列表",
                hint="branches: [{role: block, type: sequential, stages: [...]}, ...]",
            )
        provenance: Dict[str, Dict[str, str]] = {}
        modules: List[nn.Module] = []
        with _build_scope("block", "parallel"):
            for index, branch in enumerate(branches):
                path = f"branches[{index}]"
                built = _build_composition_child(
                    branch,
                    path=path,
                    prev_spec=None,
                    allow_injection=False,
                    provenance=provenance,
                    source_path=None,
                )
                modules.append(built.module)
        self.branches = nn.ModuleList(modules)
        self.provenance = provenance

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="block",
            inputs={"input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
            outputs={
                "output": FeatureSpec(
                    semantic="feature_sequence",
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        items: List[FeatureSpec] = []
        for index, branch in enumerate(self.branches):
            spec = describe_module(branch)
            if len(spec.inputs) > 1:
                raise ConfigError(
                    f"Parallel.branches[{index}] 声明多个输入端口",
                    hint="并行分支只支持单输入",
                )
            input_name = next(iter(spec.inputs), None)
            target = spec.inputs[input_name].spec if input_name is not None else None
            if target is not None:
                res = check_connection(
                    source,
                    target,
                    source_path="input",
                    target_path=f"branches[{index}].input",
                )
                if res.status != ConnectionStatus.COMPATIBLE:
                    raise ConfigError(
                        f"Parallel.branches[{index}] 输入不兼容 ({res.status}): {res.reason}",
                        hint=res.hint or "并行分支必须接受同一输入规格",
                    )
            outs = _derive_outputs(
                branch,
                spec=spec,
                input_spec=source,
                input_name=input_name,
                path=f"branches[{index}]",
            )
            if len(outs) != 1:
                raise ConfigError(
                    f"Parallel.branches[{index}] 必须声明单一输出端口",
                    hint="不允许隐式多输出",
                )
            items.append(next(iter(outs.values())))
        return {
            "output": FeatureSpec(
                semantic="feature_sequence",
                channels=ANY,
                stride=ANY,
                num_levels=ANY,
                source=ANY,
                space=ANY,
                normalization=ANY,
                value_semantics=ANY,
                items=tuple(items),
            )
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [branch(x) for branch in self.branches]


def _sequence_items(inputs: Mapping[str, FeatureSpec]) -> Tuple[FeatureSpec, ...]:
    source = _first_input(inputs)
    return tuple(source.items)


_SEMANTIC_DEFAULT_AXES: Dict[str, Tuple[str, ...]] = {
    "feature_map": ("B", "C", "H", "W"),
    "image": ("B", "C", "H", "W"),
    "feature_vector": ("B", "C"),
    "spatial_tokens": ("B", "N", "C"),
}


def _feature_axes(spec: FeatureSpec, *, path: str) -> Tuple[str, ...]:
    """返回 FeatureSpec 的轴布局；信息不足时拒绝而不猜测。"""
    if spec.tensor is not None and spec.tensor.axes:
        axes = tuple(str(axis) for axis in spec.tensor.axes)
    else:
        axes = _SEMANTIC_DEFAULT_AXES.get(str(spec.semantic))
        if axes is None:
            raise ConfigError(
                f"{path}: 无法从 semantic={spec.semantic!r} 推导轴布局（unverified）；"
                "Concat 需要显式 axes 或已知语义",
                hint="为分支补充带 axes 的 TensorSpec，或使用已知 feature_map/feature_vector/"
                "spatial_tokens 语义；不猜测 rank",
            )
    if spec.tensor is not None and spec.tensor.shape and len(spec.tensor.shape) != len(axes):
        raise ConfigError(
            f"{path}: TensorSpec shape 秩 {len(spec.tensor.shape)} 与 axes "
            f"{len(axes)} 不一致（unverified）",
            hint="shape 与 axes 必须同秩；无法推导时拒绝而非猜测",
        )
    return axes


def _merge_concat_ranges(items: Sequence[FeatureSpec]) -> Any:
    """仅在所有分支范围完整声明时给出并集范围；否则返回未知 None。"""
    ranges = [item.value_range for item in items]
    if any(r is None for r in ranges):
        return None
    if any(
        not isinstance(r, (tuple, list)) or len(r) != 2 for r in ranges
    ):  # pragma: no cover - 防御非法外部 FeatureSpec
        return None
    lows = [r[0] for r in ranges]
    highs = [r[1] for r in ranges]
    lo = None if any(v is None for v in lows) else min(lows)
    hi = None if any(v is None for v in highs) else max(highs)
    return (lo, hi)


def _concat_tensor_specs(
    items: Sequence[FeatureSpec],
    *,
    axes: Tuple[str, ...],
    normalized_dim: int,
    path: str,
) -> Optional[TensorSpec]:
    """为 Concat 推导 TensorSpec；缺少完整张量证据时返回 None 或拒绝。"""
    if not all(item.tensor is not None for item in items):
        return None
    tensors = [item.tensor for item in items if item.tensor is not None]
    if any(tensor.axes and tuple(tensor.axes) != axes for tensor in tensors):
        # 静态轴布局不同无法在无适配器情况下合并。
        raise ConfigError(
            f"{path}: Concat 分支 TensorSpec axes 不一致，无法推导输出（unverified）",
            hint="显式统一 axes 或插入 transpose/reshape 适配器",
        )

    # dtype：只有所有分支给出相同确定 dtype 时才声明输出 dtype；否则未知。
    dt_list = [tuple(tensor.dtype) for tensor in tensors]
    if all(dt and set(dt) == set(dt_list[0]) for dt in dt_list):
        dtype_out = dt_list[0]
    elif all(dt for dt in dt_list) and len(set(dt_list)) > 1:
        raise ConfigError(
            f"{path}: Concat 分支 TensorSpec dtype 不一致（incompatible）",
            hint="显式 cast 到一致 dtype；不按类型提升猜测",
        )
    else:
        dtype_out = ()

    # shape：完整秩且各分支提供 rank 时按轴更新；否则保留未知。
    if all(tensor.shape and len(tensor.shape) == len(axes) for tensor in tensors):
        out_shape = []
        for axis_index in range(len(axes)):
            dims = [tensor.shape[axis_index] for tensor in tensors]
            if axis_index == normalized_dim:
                if all(d is not None for d in dims):
                    out_shape.append(sum(int(d) for d in dims))
                else:
                    out_shape.append(None)
            else:
                known = [int(d) for d in dims if d is not None]
                if len(known) != len(dims):
                    out_shape.append(None)
                elif len(set(known)) != 1:
                    raise ConfigError(
                        f"{path}: Concat 分支非拼接轴 {axis_index} shape 不一致 "
                        f"(actual={tuple(tensor.shape for tensor in tensors)}, axes={axes})",
                        hint="非拼接轴必须完全一致；不广播、不 reshape",
                    )
                else:
                    out_shape.append(known[0])
        shape_out: Tuple[Any, ...] = tuple(out_shape)
    else:
        shape_out = ()

    # value_range：全部分支已知时取并集；否则不声明（未知）。
    ranges = [tensor.value_range for tensor in tensors]
    if all(r is not None for r in ranges):
        if any(not isinstance(r, (tuple, list)) or len(r) != 2 for r in ranges):
            return None  # pragma: no cover - 防御非法外部 TensorSpec
        lows = [r[0] for r in ranges]
        highs = [r[1] for r in ranges]
        range_out: Optional[Tuple[Any, Any]] = (
            None if any(v is None for v in lows) else min(lows),
            None if any(v is None for v in highs) else max(highs),
        )
    else:
        range_out = None

    rules = [tensor.spatial_rule for tensor in tensors]
    rule_out = rules[0] if all(r == rules[0] for r in rules) else None
    return TensorSpec(
        axes=axes if all(tensor.axes for tensor in tensors) else (),
        dtype=dtype_out,
        shape=shape_out,
        value_range=range_out,
        divisible_by=(),
        spatial_rule=rule_out,
    )


def _check_sequence_consistency(
    items: Sequence[FeatureSpec],
    *,
    path: str,
    allow_channel_diff: bool,
    check_grid: bool,
) -> None:
    if len(items) < 2:
        raise ConfigError(
            f"{path}: 需要至少两个分支/层级，当前 {len(items)}",
            hint="使用 parallel 或显式传入多分支/多层级规格",
        )
    if not items:
        return
    first = items[0]
    if first.semantic in (None, UNKNOWN):
        raise ConfigError(
            f"{path}: 分支 semantic 未声明，按 unverified 拒绝（不猜测）",
            hint="为分支组件补充 module_spec()/derive_output_specs()",
        )
    for index, item in enumerate(items[1:], start=1):
        if item.semantic != first.semantic:
            raise ConfigError(
                f"{path}: 分支[{index}] 来源语义不同 "
                f"(actual={item.semantic!r}, expected={first.semantic!r})",
                hint="不同语义/来源的特征不能静默合并；先显式适配到一致语义",
            )
        for name in (
            "source",
            "space",
            "order",
            "prefix",
            "normalization",
            "value_semantics",
        ):
            a = getattr(first, name)
            b = getattr(item, name)
            if a != b:
                raise ConfigError(
                    f"{path}: 分支[{index}] 的 {name} 来源/元数据不一致 "
                    f"(actual={b!r}, expected={a!r})",
                    hint="Concat/Add 要求相同来源、空间、顺序与值语义；不要按形状相同合并",
                )
        if first.semantic == "feature_map":
            if first.stride is None or item.stride is None or first.stride != item.stride:
                raise ConfigError(
                    f"{path}: 分支[{index}] stride 不一致或未声明 "
                    f"(actual={item.stride!r}, expected={first.stride!r})",
                    hint="不同尺度/未声明步幅的特征不能被静默合并",
                )
        if (
            check_grid
            and first.grid is not None
            and item.grid is not None
            and first.grid != item.grid
        ):
            raise ConfigError(
                f"{path}: 分支[{index}] 网格不一致 "
                f"(actual={item.grid!r}, expected={first.grid!r})",
                hint="Add 要求完全相同的空间网格；不使用广播",
            )
        if not allow_channel_diff and first.channels != item.channels:
            raise ConfigError(
                f"{path}: 分支[{index}] 通道数不一致 "
                f"(actual={item.channels!r}, expected={first.channels!r})",
                hint=f"{path} 要求该轴通道一致；Concat 仅在通道轴允许不同，"
                "非通道轴/Add 需先投影适配或改用正确的 Concat 轴",
            )


@LAYERS.register(role="block")
@LAYERS.register(name="select", role="block")
class Select(nn.Module):
    """从分支序列/映射中选择一个输出（按 key/index）。"""

    def __init__(self, key: Any) -> None:
        super().__init__()
        if isinstance(key, bool) or not isinstance(key, (int, str)):
            raise ConfigError(
                f"Select.key 必须是整数索引或非空字符串（当前 {key!r}）",
                hint="例如 key: 0 或 key: query",
            )
        if isinstance(key, str) and not key.strip():
            raise ConfigError("Select.key 不能是空字符串", hint="提供非空分支键")
        if isinstance(key, int) and key < 0:
            raise ConfigError(
                f"Select.key 索引必须 >=0（当前 {key}）",
                hint="使用非负索引选择已有分支",
            )
        self.key = key

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="block",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_sequence",
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                )
            },
            outputs={"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        if not source.items:
            return {
                "output": FeatureSpec(
                    semantic=ANY,
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            }
        try:
            index = int(self.key)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"Select.key={self.key!r} 无法用于有序分支（需要整数索引）",
                hint="Select 对有序分支使用整数索引；映射输入请在 forward 传 dict",
            ) from exc
        if index < 0 or index >= len(source.items):
            raise ConfigError(
                f"Select.key={self.key!r} 越界（分支数 {len(source.items)}）",
                hint="索引必须在 [0, 分支数) 内；越界不做裁剪",
            )
        return {"output": source.items[index]}

    def forward(self, x: Any) -> torch.Tensor:
        if isinstance(x, Mapping):
            if self.key not in x:
                raise ValueError(
                    f"Select.key={self.key!r} 不在映射输入中，可用键: {sorted(map(str, x))}"
                )
            return x[self.key]
        if isinstance(x, (list, tuple)):
            try:
                index = int(self.key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Select.key={self.key!r} 不是整数索引，不能用于有序输入") from exc
            if index < 0 or index >= len(x):
                raise IndexError(f"Select.key={self.key!r} 越界，输入长度 {len(x)}")
            return x[index]
        raise TypeError(
            f"Select 需要序列或映射输入，当前 {type(x).__name__}；不与张量广播/自动重塑"
        )


@LAYERS.register(role="block")
@LAYERS.register(name="add", role="block")
class Add(nn.Module):
    """对多个分支逐个元素相加；严格检查形状一致，拒绝广播。"""

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="block",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_sequence",
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        items = _sequence_items(inputs)
        if not items:
            return {
                "output": FeatureSpec(
                    semantic=ANY,
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            }
        _check_sequence_consistency(items, path="add", allow_channel_diff=False, check_grid=True)
        return {"output": items[0]}

    def forward(self, x: Any) -> torch.Tensor:
        if not isinstance(x, (list, tuple)):
            raise TypeError(
                f"Add 需要分支序列输入（list/tuple），当前 {type(x).__name__}；不自动广播"
            )
        if len(x) < 2:
            raise ValueError(f"Add 至少需要两个分支，当前 {len(x)}")
        first = x[0]
        expected = tuple(first.shape)
        for index, tensor in enumerate(x[1:], start=1):
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"Add 分支[{index}] 形状不一致，拒绝广播: "
                    f"actual={tuple(tensor.shape)}, expected={expected}"
                )
        out = first
        for tensor in x[1:]:
            out = out + tensor
        return out


@LAYERS.register(role="block")
@LAYERS.register(name="concat", role="block")
class Concat(nn.Module):
    """按 dim 拼接多个分支；要求来源/语义/非拼接轴一致，不做自动 reshape/广播。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise ConfigError(
                f"Concat.dim 必须是整数（当前 {dim!r}）",
                hint="例如 dim: 1 或 dim: -1",
            )
        self.dim = dim

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="block",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_sequence",
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={"output": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)},
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        items = _sequence_items(inputs)
        if not items:
            return {
                "output": FeatureSpec(
                    semantic=ANY,
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            }
        # 先校验语义/来源/步幅等组合约束；通道是否可不同取决于最终拼接轴。
        _check_sequence_consistency(
            items,
            path="concat",
            allow_channel_diff=True,
            check_grid=False,
        )
        first = items[0]
        axes = _feature_axes(first, path="concat")
        for index, item in enumerate(items[1:], start=1):
            other_axes = _feature_axes(item, path=f"concat[{index}]")
            if other_axes != axes:
                raise ConfigError(
                    f"concat: 分支[{index}] axes 不一致 "
                    f"(actual={other_axes!r}, expected={axes!r})；无法推导输出（unverified）",
                    hint="统一 axes 或显式 transpose/reshape 适配器；不按 rank 猜轴",
                )
        rank = len(axes)
        normalized_dim = self.dim if self.dim >= 0 else self.dim + rank
        if normalized_dim < 0 or normalized_dim >= rank:
            raise ConfigError(
                f"concat: Concat.dim={self.dim} 超出 rank={rank} 的轴范围",
                hint=f"合法 dim 为 [0, {rank - 1}] 或 [{-(rank)}, -1]",
            )
        axis = str(axes[normalized_dim]).upper()
        if axis == "N":
            raise ConfigError(
                "concat: Token 序列轴（N）拼接无法从 FeatureSpec 推导 grid/prefix/order"
                "（unverified）",
                hint="Token 序列拼接需显式适配器/专用容器；本轮不猜测",
            )
        if axis not in ("B", "C", "H", "W"):
            raise ConfigError(
                f"concat: 无法从 FeatureSpec 推导轴 {axes[normalized_dim]!r} 的拼接结果"
                "（unverified）",
                hint="为分支补充带可识别轴名（B/C/H/W）的 TensorSpec，或显式适配器",
            )

        if axis != "C":
            _check_sequence_consistency(
                items,
                path="concat",
                allow_channel_diff=False,
                check_grid=False,
            )

        grids = [item.grid for item in items]
        if axis in ("H", "W"):
            if any(grid is None for grid in grids):
                raise ConfigError(
                    f"concat: Concat(dim={self.dim}) 无法从缺失 grid 推导输出 grid（unverified）",
                    hint="为所有分支显式声明 grid；不按 rank/shape 猜测",
                )
            if axis == "H":
                widths = {grid[1] for grid in grids}
                if len(widths) != 1:
                    raise ConfigError(
                        "concat: 分支 W 非拼接轴 grid 不一致 " f"(actual={tuple(grids)})",
                        hint="非拼接轴必须一致；不广播/不自动 resize",
                    )
                grid_out: Any = (sum(grid[0] for grid in grids), grids[0][1])
            else:
                heights = {grid[0] for grid in grids}
                if len(heights) != 1:
                    raise ConfigError(
                        "concat: 分支 H 非拼接轴 grid 不一致 " f"(actual={tuple(grids)})",
                        hint="非拼接轴必须一致；不广播/不自动 resize",
                    )
                grid_out = (grids[0][0], sum(grid[1] for grid in grids))
        else:
            known_grids = [grid for grid in grids if grid is not None]
            if not known_grids:
                grid_out = None
            elif len(known_grids) != len(grids):
                raise ConfigError(
                    "concat: 分支 grid 部分未声明，无法证明非拼接轴一致（unverified）",
                    hint="为所有分支声明 grid，或全部保持不约束；不允许混合未知",
                )
            elif any(grid != known_grids[0] for grid in known_grids):
                raise ConfigError(
                    f"concat: 非拼接轴 grid 不一致 (actual={tuple(known_grids)})",
                    hint="Concat 需要非拼接轴一致；不广播/不自动 resize",
                )
            else:
                grid_out = known_grids[0]

        if axis == "C":
            if not all(
                isinstance(item.channels, int) and not isinstance(item.channels, bool)
                for item in items
            ):
                raise ConfigError(
                    "concat: 通道轴拼接无法推导总和（channels 未完整声明，unverified）",
                    hint="为所有分支声明整数 channels，或显式使用投影/适配器",
                )
            channels_out: Any = sum(item.channels for item in items)
        else:
            channels_out = first.channels

        tensor_out = _concat_tensor_specs(
            items,
            axes=axes,
            normalized_dim=normalized_dim,
            path="concat",
        )
        return {
            "output": FeatureSpec(
                semantic=first.semantic,
                channels=channels_out,
                stride=first.stride,
                grid=grid_out,
                prefix=first.prefix,
                order=first.order,
                source=first.source,
                normalization=first.normalization,
                space=first.space,
                value_semantics=first.value_semantics,
                value_range=_merge_concat_ranges(items),
                tensor=tensor_out,
                num_levels=first.num_levels,
            )
        }

    def forward(self, x: Any) -> torch.Tensor:
        if not isinstance(x, (list, tuple)):
            raise TypeError(
                f"Concat 需要分支序列输入（list/tuple），当前 {type(x).__name__}；不自动重塑"
            )
        if len(x) < 2:
            raise ValueError(f"Concat 至少需要两个分支，当前 {len(x)}")
        first = x[0]
        rank = first.dim()
        normalized_dim = self.dim if self.dim >= 0 else self.dim + rank
        if normalized_dim < 0 or normalized_dim >= rank:
            raise ValueError(f"Concat.dim={self.dim} 超出张量维度 rank={rank}")
        expected = list(first.shape)
        for index, tensor in enumerate(x[1:], start=1):
            if tensor.dim() != rank:
                raise ValueError(
                    f"Concat 分支[{index}] rank 不一致: actual={tensor.dim()}, expected={rank}"
                )
            for axis, (a, b) in enumerate(zip(expected, tensor.shape)):
                if axis == normalized_dim:
                    continue
                if int(a) != int(b):
                    raise ValueError(
                        f"Concat 分支[{index}] 非拼接轴 {axis} 尺寸不一致，拒绝广播: "
                        f"actual={tuple(tensor.shape)}, expected={tuple(first.shape)}, dim={self.dim}"
                    )
        return torch.cat(tuple(x), dim=normalized_dim)


@LAYERS.register(role="adapter")
@LAYERS.register(name="select_level", role="adapter")
class SelectLevel(nn.Module):
    """从多级特征序列中选择 index 对应层级（不静默丢层）。"""

    def __init__(self, index: int) -> None:
        super().__init__()
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ConfigError(
                f"SelectLevel.index 必须是 >=0 的整数（当前 {index!r}）",
                hint="例如 index: 1；越界在构建/前向明确报错",
            )
        self.index = index

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="adapter",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_map",
                    channels=ANY,
                    stride=ANY,
                    num_levels=ANY,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map",
                    channels=None,
                    stride=None,
                    num_levels=1,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        levels = None
        if isinstance(source.channels, tuple):
            levels = len(source.channels)
        elif isinstance(source.num_levels, int):
            levels = source.num_levels
        if levels is not None and self.index >= levels:
            raise ConfigError(
                f"SelectLevel.index={self.index} 越界（输入层级数 {levels}）",
                hint="选择已有层级；禁止静默丢层或回退到最后一层",
            )
        if isinstance(source.channels, tuple):
            channels = source.channels[self.index]
        elif isinstance(source.channels, int) and self.index == 0:
            channels = source.channels
        else:
            channels = None
        if isinstance(source.stride, tuple):
            stride = source.stride[self.index]
        elif isinstance(source.stride, int) and self.index == 0:
            stride = source.stride
        else:
            stride = None
        return {
            "output": FeatureSpec(
                semantic="feature_map",
                channels=channels,
                stride=stride,
                grid=None,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
                num_levels=1,
            )
        }

    def forward(self, x: Any) -> torch.Tensor:
        if not isinstance(x, (list, tuple)):
            raise TypeError(f"SelectLevel 需要多级特征序列（list/tuple），当前 {type(x).__name__}")
        if self.index >= len(x):
            raise IndexError(f"SelectLevel.index={self.index} 越界，输入层级数 {len(x)}")
        return x[self.index]


@LAYERS.register(role="adapter")
@LAYERS.register(name="token_to_feature_map", role="adapter")
class TokenToFeatureMap(nn.Module):
    """将 spatial tokens 转为特征图；必须显式提供 grid/prefix/order。

    ``grid`` 是 ``(H, W)``；``prefix`` 是 token 序列开头要跳过的特殊 token 数
    （CLS/register tokens）；``order`` 为 ``"row_major"``（按 h,w 排列）或
    ``"col_major"``（按 w,h 排列）。不根据 token 数开方猜测 grid。
    """

    def __init__(self, grid: Any, prefix: int, order: str) -> None:
        super().__init__()
        if (
            not isinstance(grid, (tuple, list))
            or len(grid) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in grid)
        ):
            raise ConfigError(
                f"TokenToFeatureMap.grid 必须是正的 (H, W) 整数二元组（当前 {grid!r}）",
                hint="例如 grid: [4, 4]；不得用 token 数 sqrt 猜测",
            )
        if not isinstance(prefix, int) or isinstance(prefix, bool) or prefix < 0:
            raise ConfigError(
                f"TokenToFeatureMap.prefix 必须是 >=0 的整数（当前 {prefix!r}）",
                hint="prefix 是开头特殊 token 数；没有特殊 token 时显式写 0",
            )
        if order not in ("row_major", "col_major"):
            raise ConfigError(
                f"TokenToFeatureMap.order 必须是 'row_major' 或 'col_major'（当前 {order!r}）",
                hint="不按相同形状猜测 token 排列顺序",
            )
        self.grid = (int(grid[0]), int(grid[1]))
        self.prefix = int(prefix)
        self.order = order

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="adapter",
            inputs={
                "input": FeatureSpec(
                    semantic="spatial_tokens",
                    channels=ANY,
                    stride=ANY,
                    grid=self.grid,
                    prefix=self.prefix,
                    order=self.order,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map",
                    channels=None,
                    stride=None,
                    grid=self.grid,
                    num_levels=1,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        if source.grid is None:
            raise ConfigError(
                "TokenToFeatureMap 输入缺少 grid 声明，按 unverified 拒绝（不按 sqrt(N) 猜测）",
                hint="在上游声明 grid/prefix/order；不得省略",
            )
        if source.grid != self.grid:
            raise ConfigError(
                f"TokenToFeatureMap grid 不一致: actual={source.grid!r}, expected={self.grid!r}",
                hint="修正 grid 或先做显式的空间重排",
            )
        if source.prefix is None or source.order is None:
            raise ConfigError(
                "TokenToFeatureMap 输入缺少 prefix/order 声明，按 unverified 拒绝",
                hint="显式声明 token 前缀数与排列顺序",
            )
        if source.prefix != self.prefix or source.order != self.order:
            raise ConfigError(
                "TokenToFeatureMap prefix/order 与输入声明不一致: "
                f"actual=({source.prefix!r}, {source.order!r}), "
                f"expected=({self.prefix!r}, {self.order!r})",
                hint="保持 token 布局声明一致；不猜测顺序",
            )
        channels = source.channels if isinstance(source.channels, int) else source.channels
        return {
            "output": FeatureSpec(
                semantic="feature_map",
                channels=channels,
                stride=source.stride if isinstance(source.stride, int) else None,
                grid=self.grid,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
                num_levels=1,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"TokenToFeatureMap 期望 3D tokens (B,N,C)，当前 shape={tuple(x.shape)}"
            )
        batch, num_tokens, channels = x.shape
        h, w = self.grid
        expected_tokens = h * w
        if num_tokens < self.prefix or num_tokens - self.prefix != expected_tokens:
            raise ValueError(
                f"Token 数量与 grid 不匹配: N={num_tokens}, prefix={self.prefix}, "
                f"grid={self.grid} (需要 N-prefix={expected_tokens})；不按 sqrt(N) 猜测"
            )
        tokens = x[:, self.prefix :, :]
        if self.order == "row_major":
            grid_tokens = tokens.reshape(batch, h, w, channels)
            return grid_tokens.permute(0, 3, 1, 2).contiguous()
        grid_tokens = tokens.reshape(batch, w, h, channels)
        return grid_tokens.permute(0, 3, 2, 1).contiguous()


@LAYERS.register(role="adapter")
@LAYERS.register(name="global_avg_pool", role="adapter")
class GlobalAvgPool(nn.Module):
    """单级特征图 -> 全局平均池化向量；多级输入须先 select_level。"""

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="adapter",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_map",
                    channels=ANY,
                    stride=ANY,
                    num_levels=1,
                    source=ANY,
                    space=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=None,
                    normalization=None,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        if source.num_levels not in (1, None, ANY):
            raise ConfigError(
                f"GlobalAvgPool 只接受单级特征图，当前 num_levels={source.num_levels!r}",
                hint="先显式 select_level(index)，不静默丢弃其他层级",
            )
        channels = source.channels
        if isinstance(channels, tuple):
            raise ConfigError(
                "GlobalAvgPool 只接受单级特征图（channels 为元组）",
                hint="先显式 select_level(index)",
            )
        return {
            "output": FeatureSpec(
                semantic="feature_vector",
                channels=channels,
                grid=None,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"GlobalAvgPool 期望 4D 特征图 (B,C,H,W)，当前 shape={tuple(x.shape)}")
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


@LAYERS.register(role="adapter")
@LAYERS.register(name="linear_projection", role="adapter")
class LinearProjection(nn.Module):
    """向量的显式线性投影（feature_vector -> feature_vector）。"""

    def __init__(self, out_features: int, in_features: int, bias: bool = True) -> None:
        super().__init__()
        if (
            not isinstance(out_features, int)
            or isinstance(out_features, bool)
            or out_features < 1
            or not isinstance(in_features, int)
            or isinstance(in_features, bool)
            or in_features < 1
        ):
            raise ConfigError(
                f"LinearProjection 的 in_features/out_features 必须是正整数 "
                f"(in_features={in_features!r}, out_features={out_features!r})",
                hint="例如 {type: linear_projection, out_features: 4, in_features: 8}；"
                "链式构建时 in_features 可在唯一上游通道确定时省略",
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="adapter",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_vector",
                    channels=self.in_features,
                    stride=ANY,
                    normalization=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=self.out_features,
                    normalization=None,
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        return {
            "output": FeatureSpec(
                semantic="feature_vector",
                channels=self.out_features,
                source=source.source,
                space=source.space,
                normalization=None,
                value_semantics=source.value_semantics,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@LAYERS.register(role="adapter")
@LAYERS.register(name="l2_normalize", role="adapter")
class L2Normalize(nn.Module):
    """显式 L2 归一化；不改变通道数/来源元数据，只声明 normalization='l2'。"""

    def __init__(self, dim: int = -1, eps: float = 1e-12) -> None:
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise ConfigError(f"L2Normalize.dim 必须是整数（当前 {dim!r}）", hint="例如 dim: -1")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
            raise ConfigError(f"L2Normalize.eps 必须是正数（当前 {eps!r}）", hint="例如 eps: 1e-12")
        self.dim = int(dim)
        self.eps = float(eps)

    def module_spec(self) -> ModuleSpec:
        return ModuleSpec(
            role="adapter",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_vector",
                    channels=ANY,
                    stride=ANY,
                    normalization=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=ANY,
                    normalization="l2",
                )
            },
        )

    def derive_output_specs(self, inputs: Mapping[str, FeatureSpec]) -> Dict[str, FeatureSpec]:
        source = _first_input(inputs)
        return {
            "output": FeatureSpec(
                semantic=source.semantic,
                channels=source.channels,
                stride=source.stride,
                grid=source.grid,
                source=source.source,
                normalization="l2",
                space=source.space,
                value_semantics=source.value_semantics,
            )
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=self.dim, eps=self.eps)


@MODELS.register()
@MODELS.register(name="chain_model")
class ChainModel(_ControlledBase):
    """受控顺序链模型：``stages`` 逐阶段连接，仅做顺序必须兼容的连接。"""

    def __init__(self, stages: Sequence[Any]) -> None:
        super().__init__()
        if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)) or not stages:
            raise ConfigError(
                "chain_model.stages 必须是非空列表",
                hint="stages: [{role: operator, type: conv2d, ...}, ...]",
            )
        provenance: Dict[str, Dict[str, str]] = {}
        modules: List[nn.Module] = []
        stage_specs: List[ModuleSpec] = []
        output_specs: List[Optional[FeatureSpec]] = []
        current: Optional[FeatureSpec] = None
        with _build_scope("model", "model") as state:
            for index, node in enumerate(stages):
                path = f"model.stages[{index}]"
                state.path = path
                built = _build_node(
                    node,
                    path=path,
                    require_role=True,
                    prev_spec=current,
                    allow_injection=(index > 0),
                    check_input_connection=(index > 0),
                    provenance=provenance,
                    source_path=f"model.stages[{index - 1}]" if index > 0 else None,
                )
                if index > 0 and current is None:
                    raise ConfigError(
                        f"{path}: 上一阶段未声明输出规格，无法建立已验证连接",
                        hint="补充阶段输出声明；未验证不得当作兼容",
                    )
                if built.output_spec is None and index < len(stages) - 1:
                    raise ConfigError(
                        f"{path}: 阶段未声明输出规格，无法连接下一阶段",
                        hint="补充 module_spec()/derive_output_specs()，或将该阶段放在末尾",
                    )
                modules.append(built.module)
                stage_specs.append(built.spec)
                output_specs.append(built.output_spec)
                current = built.output_spec
        self.stages = nn.ModuleList(modules)
        self.stage_specs = tuple(stage_specs)
        self.output_specs = tuple(output_specs)
        self._spec_provenance = provenance
        self._output_spec = output_specs[-1] if output_specs else None

    @property
    def spec_provenance(self) -> Dict[str, Dict[str, str]]:
        """自动注入参数及其唯一来源（路径 -> {参数: 来源路径}）。"""
        return {path: dict(items) for path, items in self._spec_provenance.items()}

    def forward(self, x: torch.Tensor, **kwargs: Any) -> Any:
        for stage in self.stages:
            x = stage(x)
        return x


@MODELS.register()
@MODELS.register(name="shared_tower_model")
class SharedTowerModel(_ControlledBase):
    """固定 query/reference 双输入共享编码器与共享层模型。

    两个输入经**同一个** encoder 实例与同一组共享 stages；返回按输入名命名的
    字典。默认输入名为 ``("query", "reference")``，可通过 ``inputs`` 改为其它
    两个唯一名称。本模型不声明任务、预测或导出能力。
    """

    def __init__(
        self,
        encoder: Any,
        stages: Optional[Sequence[Any]] = None,
        inputs: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if inputs is None:
            names: Tuple[str, ...] = ("query", "reference")
        elif (
            not isinstance(inputs, Sequence)
            or isinstance(inputs, (str, bytes))
            or len(inputs) != 2
            or any(not isinstance(name, str) or not name.strip() for name in inputs)
            or len(set(inputs)) != 2
        ):
            raise ConfigError(
                f"shared_tower_model.inputs 必须是两个唯一非空输入名（当前 {inputs!r}）",
                hint="默认 query/reference；也可写 [source, target] 等两个唯一名称",
            )
        else:
            names = tuple(inputs)
        self.inputs = names
        self.input_names = names
        if stages is not None and (
            not isinstance(stages, Sequence) or isinstance(stages, (str, bytes))
        ):
            raise ConfigError(
                f"shared_tower_model.stages 必须是列表或 null（当前 {type(stages).__name__}）",
                hint="可选共享层列表；省略/null 表示只有共享 encoder",
            )
        shared_stage_cfgs = list(stages) if stages else []
        provenance: Dict[str, Dict[str, str]] = {}
        with _build_scope("model", "model") as state:
            state.path = "model.encoder"
            encoded = _build_node(
                encoder,
                path="model.encoder",
                require_role=False,
                prev_spec=None,
                allow_injection=False,
                check_input_connection=False,
                provenance=provenance,
                source_path=None,
            )
            encoder_output = encoded.output_spec
            shared_modules: List[nn.Module] = []
            stage_specs: List[ModuleSpec] = []
            current = encoder_output
            for index, stage in enumerate(shared_stage_cfgs):
                path = f"model.stages[{index}]"
                state.path = path
                if current is None:
                    raise ConfigError(
                        f"{path}: 共享层缺少上游输出规格（encoder）",
                        hint="为 encoder 补充输出声明；未验证不得当作兼容",
                    )
                built = _build_node(
                    stage,
                    path=path,
                    require_role=False,
                    prev_spec=current,
                    allow_injection=True,
                    check_input_connection=True,
                    provenance=provenance,
                    source_path="model.encoder" if index == 0 else f"model.stages[{index - 1}]",
                )
                shared_modules.append(built.module)
                stage_specs.append(built.spec)
                current = built.output_spec
            self.encoder = encoded.module
            self.stages = nn.ModuleList(shared_modules)
            self.stage_specs = (encoded.spec, *stage_specs)
            self._input_spec = encoded.input_spec
            self._branch_output_spec = current
            self._spec_provenance = provenance

    @property
    def spec_provenance(self) -> Dict[str, Dict[str, str]]:
        return {path: dict(items) for path, items in self._spec_provenance.items()}

    def _run_branch(self, x: torch.Tensor) -> Any:
        x = self.encoder(x)
        for stage in self.stages:
            x = stage(x)
        return x

    def forward(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        values: Dict[str, Any] = {}
        if args:
            if len(args) == 1 and isinstance(args[0], Mapping):
                for name in self.inputs:
                    if name in args[0]:
                        values[name] = args[0][name]
            elif len(args) == len(self.inputs):
                for name, value in zip(self.inputs, args):
                    values[name] = value
            else:
                raise ValueError(
                    f"SharedTowerModel 需要 {len(self.inputs)} 个输入 "
                    f"{self.inputs} 或一个映射；收到 {len(args)} 个位置参数"
                )
        for name in self.inputs:
            if name not in values and name in kwargs:
                values[name] = kwargs[name]
        missing = [name for name in self.inputs if name not in values or values[name] is None]
        if missing:
            raise ValueError(f"SharedTowerModel 缺少必需输入 {missing}；期望输入名: {self.inputs}")
        return {name: self._run_branch(values[name]) for name in self.inputs}


__all__ = [
    "NativeConv2d",
    "NativeLinear",
    "NativeBatchNorm2d",
    "NativeRelu",
    "NativeGelu",
    "NativeFlatten",
    "Identity",
    "Sequential",
    "Repeat",
    "Residual",
    "Parallel",
    "Select",
    "Add",
    "Concat",
    "SelectLevel",
    "TokenToFeatureMap",
    "GlobalAvgPool",
    "LinearProjection",
    "L2Normalize",
    "ChainModel",
    "SharedTowerModel",
]
