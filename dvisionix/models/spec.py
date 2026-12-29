# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 试验性模型规格与端口兼容性检查（S1-M）
"""试验性模型规格（S1-M）。

本模块只描述组件的输入/输出能力，不执行前向、不注册新组件、不替代旧装配器。
旧属性（``out_channels`` / ``out_strides`` / ``num_features`` / ``out_indices`` /
``features_only`` / ``input_style`` / ``needs_batch`` / ``supported_tasks``）
按声明值精确映射；未声明的值保持 ``None`` / ``"unknown"``，连接检查返回
``unverified``，绝不猜测。

四态结果（``ConnectionResult.status``）::

    compatible        已证明兼容
    adapter_required  需要显式适配器（不会自动插入）
    incompatible      不兼容（含来源/目标路径、实际值、期望值与修复提示）
    unverified        信息不足或未声明（不得当作 compatible）

明确通配符 ``"*"``（``ANY``）表示组件显式声明“接受任意值”；它和“未声明”
（``None`` / ``"unknown"``）严格区分。
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from ..errors import ConfigError

ANY = "*"
UNKNOWN = "unknown"

ChannelSpec = Union[int, Tuple[int, ...], str]
StrideSpec = Union[int, Tuple[int, ...], str]


class ConnectionStatus:
    """连接检查四态常量（普通字符串，便于日志/断言直接比较）。"""

    COMPATIBLE = "compatible"
    ADAPTER_REQUIRED = "adapter_required"
    INCOMPATIBLE = "incompatible"
    UNVERIFIED = "unverified"

    ALL = (COMPATIBLE, ADAPTER_REQUIRED, INCOMPATIBLE, UNVERIFIED)


@dataclass(frozen=True)
class TensorSpec:
    """张量级声明（轴、dtype、形状、取值范围、整除约束、空间规则）。"""

    axes: Tuple[str, ...] = ("B", "C", "H", "W")
    dtype: Tuple[str, ...] = ("float32",)
    shape: Tuple[Optional[int], ...] = ()
    value_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    divisible_by: Tuple[int, ...] = ()
    spatial_rule: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.axes, str):
            object.__setattr__(self, "axes", tuple(self.axes.split()))
        else:
            object.__setattr__(self, "axes", tuple(self.axes))
        if isinstance(self.dtype, str):
            object.__setattr__(self, "dtype", (self.dtype,))
        else:
            object.__setattr__(self, "dtype", tuple(self.dtype))
        object.__setattr__(self, "shape", tuple(self.shape))
        if isinstance(self.divisible_by, int):
            object.__setattr__(self, "divisible_by", (self.divisible_by,))
        else:
            object.__setattr__(self, "divisible_by", tuple(self.divisible_by))
        if self.value_range is not None:
            object.__setattr__(self, "value_range", tuple(self.value_range))


def _normalize_level_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


@dataclass(frozen=True)
class FeatureSpec:
    """特征端口规格。

    Args:
        semantic: ``"feature_map"`` / ``"feature_vector"`` / ``"spatial_tokens"`` /
            ``"feature_sequence"`` / ``"image"`` / ``"unknown"``，或显式通配符 ``"*"``。
        channels: 单级通道数（int）、多级通道元组，或显式通配符 ``"*"``。
            ``None`` 表示未声明（未知），不是通配符。
        stride: 特征步幅（int/tuple/``"*"``），``None`` 表示未声明。
        grid: Token/特征图的 ``(H, W)`` 网格；``None`` 表示未声明。
        prefix: Token 序列开头的特殊 token 数；``None`` 表示未声明。
        order: Token 排列顺序（``"row_major"`` / ``"col_major"``）；``None`` 未声明。
        source: 来源（如 ``"image"``）。
        normalization: 向量归一化（如 ``"l2"``）。
        space: 坐标/特征空间标识。
        value_semantics: 值语义（如 ``"raw_score"`` / ``"probability"``）。
        tensor: 可选张量级声明。
        num_levels: 特征层数（int/``"*"``），未声明为 ``None``。
        items: 有序分支/层级规格（用于 ``feature_sequence``）。
    """

    semantic: str = UNKNOWN
    channels: Optional[ChannelSpec] = None
    stride: Optional[StrideSpec] = None
    grid: Optional[Tuple[int, int]] = None
    prefix: Optional[int] = None
    order: Optional[str] = None
    source: Optional[str] = None
    normalization: Optional[str] = None
    space: Optional[str] = None
    value_semantics: Optional[str] = None
    value_range: Optional[Tuple[Optional[float], Optional[float]]] = None
    tensor: Optional[TensorSpec] = None
    num_levels: Optional[Any] = None
    items: Tuple["FeatureSpec", ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", _normalize_level_value(self.channels))
        object.__setattr__(self, "stride", _normalize_level_value(self.stride))
        if self.grid is not None:
            if (
                not isinstance(self.grid, (tuple, list))
                or len(self.grid) != 2
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in self.grid
                )
            ):
                raise ConfigError(
                    f"FeatureSpec.grid 必须是正的 (H, W) 整数二元组，当前: {self.grid!r}",
                    hint="示例 grid=(4, 4)；缺失时保持 None，不按 sqrt(N) 猜测",
                )
            object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "items", tuple(self.items))
        if self.value_range is not None:
            object.__setattr__(self, "value_range", tuple(self.value_range))
        # num_levels 只在 channels/stride 明确给出层级数时可精确派生；
        # 两边长度冲突时不猜测，保留 None 交给连接检查报告。
        if self.num_levels is None:
            lengths = []
            if isinstance(self.channels, tuple):
                lengths.append(len(self.channels))
            if isinstance(self.stride, tuple):
                lengths.append(len(self.stride))
            if len(lengths) == 1 or (lengths and all(n == lengths[0] for n in lengths)):
                if lengths:
                    object.__setattr__(self, "num_levels", lengths[0])
            elif self.semantic in ("feature_map", "spatial_tokens", "feature_sequence") and (
                isinstance(self.channels, int) or isinstance(self.stride, int)
            ):
                object.__setattr__(self, "num_levels", 1)


@dataclass(frozen=True)
class PortSpec:
    """一个输入/输出端口。"""

    name: str
    spec: FeatureSpec
    required: bool = True
    many: bool = False
    order: Optional[Tuple[str, ...]] = None
    conditions: Tuple[str, ...] = ()
    default: Any = None
    group: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.spec, PortSpec):
            object.__setattr__(self, "spec", self.spec.spec)
        elif not isinstance(self.spec, FeatureSpec):
            raise ConfigError(
                f"PortSpec {self.name!r} 的 spec 必须是 FeatureSpec，当前 {type(self.spec).__name__}",
                hint="PortSpec(name='input', spec=FeatureSpec(...))",
            )
        if self.order is not None:
            object.__setattr__(self, "order", tuple(self.order))
        object.__setattr__(self, "conditions", tuple(self.conditions))


def _normalize_port(name: str, value: Any) -> PortSpec:
    if isinstance(value, PortSpec):
        if value.name == name:
            return value
        return PortSpec(
            name=name,
            spec=value.spec,
            required=value.required,
            many=value.many,
            order=value.order,
            conditions=value.conditions,
            default=value.default,
            group=value.group,
        )
    if isinstance(value, FeatureSpec):
        return PortSpec(name=name, spec=value)
    if isinstance(value, Mapping):
        data = dict(value)
        data.setdefault("name", name)
        data.setdefault("spec", FeatureSpec())
        return PortSpec(**data)
    raise ConfigError(
        f"端口 {name!r} 必须是 PortSpec/FeatureSpec（当前 {type(value).__name__}）",
        hint="例如 PortSpec(name='input', spec=FeatureSpec(semantic='feature_map'))",
    )


@dataclass(frozen=True)
class ModuleSpec:
    """组件能力声明；所有字段均可选。"""

    role: str = UNKNOWN
    inputs: Mapping[str, PortSpec] = field(default_factory=dict)
    outputs: Mapping[str, PortSpec] = field(default_factory=dict)
    mode: Optional[str] = None
    features_only: Optional[bool] = None
    out_indices: Optional[Tuple[int, ...]] = None
    input_style: Optional[str] = None
    needs_batch: Optional[bool] = None
    supported_tasks: Tuple[str, ...] = ()
    capabilities: Tuple[str, ...] = ()
    shared: Optional[bool] = None
    stateful: Optional[bool] = None
    legacy: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "inputs",
            {name: _normalize_port(name, value) for name, value in dict(self.inputs).items()},
        )
        object.__setattr__(
            self,
            "outputs",
            {name: _normalize_port(name, value) for name, value in dict(self.outputs).items()},
        )
        if self.out_indices is not None:
            object.__setattr__(self, "out_indices", tuple(self.out_indices))
        if isinstance(self.supported_tasks, str):
            object.__setattr__(self, "supported_tasks", (self.supported_tasks,))
        else:
            object.__setattr__(self, "supported_tasks", tuple(self.supported_tasks))
        if isinstance(self.capabilities, str):
            object.__setattr__(self, "capabilities", (self.capabilities,))
        else:
            object.__setattr__(self, "capabilities", tuple(self.capabilities))
        object.__setattr__(self, "legacy", dict(self.legacy))

    def port(self, name: str, *, output: bool = False) -> PortSpec:
        ports = self.outputs if output else self.inputs
        if name not in ports:
            side = "输出" if output else "输入"
            raise ConfigError(
                f"模块没有声明的{side}端口 {name!r}",
                hint=f"已声明{side}端口: {sorted(ports)}",
            )
        return ports[name]


@dataclass(frozen=True)
class ConnectionResult:
    """``check_connection`` 的结构化结果。"""

    status: str
    source_path: str
    target_path: str
    reason: str
    actual: str = ""
    expected: str = ""
    hint: str = ""

    @property
    def compatible(self) -> bool:
        return self.status == ConnectionStatus.COMPATIBLE

    @property
    def adapter_required(self) -> bool:
        return self.status == ConnectionStatus.ADAPTER_REQUIRED

    @property
    def incompatible(self) -> bool:
        return self.status == ConnectionStatus.INCOMPATIBLE

    @property
    def unverified(self) -> bool:
        return self.status == ConnectionStatus.UNVERIFIED

    def __str__(self) -> str:
        text = f"[{self.status}] {self.source_path} -> {self.target_path}: {self.reason}"
        if self.actual or self.expected:
            text += f" (actual={self.actual or '<未声明>'}, expected={self.expected or '<未声明>'})"
        if self.hint:
            text += f"\n提示：{self.hint}"
        return text


_SEMANTIC_ALIASES = {"*": ANY, "any": ANY, "": UNKNOWN, None: UNKNOWN}


def _semantic(value: Optional[str]) -> str:
    if value is None:
        return UNKNOWN
    return _SEMANTIC_ALIASES.get(value, value)


def _coerce_feature_spec(value: Any, *, role: str) -> FeatureSpec:
    if isinstance(value, FeatureSpec):
        return value
    if isinstance(value, PortSpec):
        return value.spec
    if isinstance(value, TensorSpec):
        return FeatureSpec(semantic=UNKNOWN, tensor=value)
    raise TypeError(f"{role} 必须是 FeatureSpec/PortSpec/TensorSpec，当前 {type(value).__name__}")


def _fmt(value: Any) -> str:
    if value is None:
        return "<未声明>"
    if value == ANY:
        return "*"
    if isinstance(value, str):
        return value
    return repr(value)


def _value_equal(a: Any, b: Any) -> bool:
    return a == b


def _result(
    status: str,
    source_path: str,
    target_path: str,
    reason: str,
    *,
    actual: Any = None,
    expected: Any = None,
    hint: str = "",
) -> ConnectionResult:
    return ConnectionResult(
        status=status,
        source_path=source_path,
        target_path=target_path,
        reason=reason,
        actual=_fmt(actual) if (actual is not None or expected is not None) else "",
        expected=_fmt(expected) if (actual is not None or expected is not None) else "",
        hint=hint,
    )


def _meta_value(value: Any) -> Any:
    """规范化可选元数据字段：None=不约束字段；"unknown"=显式未知；"*"/"any"=通配。"""
    if value is None:
        return None
    if isinstance(value, str):
        if value == UNKNOWN:
            return UNKNOWN
        if value in ("*", "any"):
            return ANY
    return value


def _optional_meta_result(
    name: str,
    src: Any,
    dst: Any,
    *,
    source_path: str,
    target_path: str,
    mismatch_status: str,
    mismatch_reason: str,
    hint: str = "",
) -> Optional[ConnectionResult]:
    """可选元数据方向性检查。

    - 目标 None/ANY：无目标约束（None 不是“缺失证据”，见 C-MOD-23 兼容的
      可选字段语义；目标显式 ``"unknown"`` 则不同）；
    - 目标显式 ``"unknown"``：unverified；
    - 目标已声明、来源 None/``"unknown"``/通配通配：unverified；
    - 双方已知且不一致：按调用方给定 mismatch_status 定位。
    """
    s = _meta_value(src)
    d = _meta_value(dst)
    if d is None or d == ANY:
        return None
    if d == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 目标显式声明为 unknown，无法验证",
            actual=s,
            expected=d,
            hint=hint or f"目标 {name} 需给出确定声明，或改写为不加约束/显式通配符",
        )
    if s is None or s == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源未声明或为 unknown，无法验证目标约束",
            actual=s,
            expected=d,
            hint=hint or f"补齐来源 {name} 声明或显式适配器；未知状态不得当作兼容",
        )
    if s == ANY:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源只声明通配，不能证明满足目标 {d!r}",
            actual=s,
            expected=d,
            hint=hint or f"来源通配不是输出保证；请给出确定 {name} 或显式适配器",
        )
    if s != d:
        return _result(
            mismatch_status,
            source_path,
            target_path,
            mismatch_reason,
            actual=s,
            expected=d,
            hint=hint,
        )
    return None


def _check_range(
    name: str,
    src: Any,
    dst: Any,
    *,
    source_path: str,
    target_path: str,
) -> Optional[ConnectionResult]:
    """值域方向性检查：源保证范围必须是目标可接受范围的子集。"""
    s = _meta_value(src)
    d = _meta_value(dst)
    if d is None or d == ANY:
        return None
    if d == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 目标显式声明为 unknown，无法验证",
            actual=s,
            expected=d,
            hint="目标值域需给出确定范围或保持不约束",
        )
    if isinstance(d, (tuple, list)) and len(d) == 2 and d[0] is None and d[1] is None:
        # 目标显式声明“无界”范围：等价于不对值域施加约束。
        return None
    if s is None or s == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源未声明或为 unknown，无法验证目标范围",
            actual=s,
            expected=d,
            hint="补齐来源值域声明；未知状态不得当作兼容",
        )
    if s == ANY:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源只声明通配，无法证明目标范围",
            actual=s,
            expected=d,
            hint="来源通配不是值域保证；请给出确定范围或显式适配器",
        )
    if (
        not isinstance(s, (tuple, list))
        or len(s) != 2
        or not isinstance(d, (tuple, list))
        or len(d) != 2
    ):
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 声明格式无法验证（需要 (lower, upper) 二元组）",
            actual=s,
            expected=d,
            hint="使用 (lower, upper)，边界可为 None 表示无界",
        )
    s_lo, s_hi = s[0], s[1]
    t_lo, t_hi = d[0], d[1]
    violations = []
    unknown = []
    if t_lo is not None:
        if s_lo is None:
            unknown.append("lower")
        elif s_lo < t_lo:
            violations.append("lower")
    if t_hi is not None:
        if s_hi is None:
            unknown.append("upper")
        elif s_hi > t_hi:
            violations.append("upper")
    if violations:
        return _result(
            ConnectionStatus.INCOMPATIBLE,
            source_path,
            target_path,
            f"{name} 来源范围不是目标可接受范围的子集",
            actual=s,
            expected=d,
            hint="目标要求 source_range ⊆ target_range；请显式裁剪/变换或修正范围",
        )
    if unknown:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源范围缺少 {unknown} 边界证据，无法证明子集关系",
            actual=s,
            expected=d,
            hint="补齐来源范围边界；无界来源不能证明满足有界目标",
        )
    return None


def _compare_exact(
    name: str,
    src: Any,
    dst: Any,
    *,
    source_path: str,
    target_path: str,
    mismatch_status: str,
    mismatch_reason: str,
    hint: str = "",
    required: bool = True,
) -> Optional[ConnectionResult]:
    """比较单个字段。返回结果或 ``None`` 表示通过。"""
    s_norm = _meta_value(src)
    d_norm = _meta_value(dst)
    if dst == ANY:
        return None
    if d_norm == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 目标显式声明为 unknown，无法验证",
            actual=src,
            expected=dst,
            hint=hint,
        )
    if dst is None:
        if not required:
            return None
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 目标未声明，无法证明兼容",
            actual=src,
            expected=dst,
            hint=hint,
        )
    if src == ANY:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源只声明通配，不能证明满足目标 {dst!r}",
            actual=src,
            expected=dst,
            hint=hint or f"来源通配不是值保证；请给出确定 {name} 或显式适配器",
        )
    if s_norm == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源显式声明为 unknown，无法验证",
            actual=src,
            expected=dst,
            hint=hint,
        )
    if src is None:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{name} 来源未声明，无法证明兼容",
            actual=src,
            expected=dst,
            hint=hint,
        )
    if not _value_equal(src, dst):
        return _result(
            mismatch_status,
            source_path,
            target_path,
            mismatch_reason,
            actual=src,
            expected=dst,
            hint=hint,
        )
    return None


def _compare_multi_level(
    src: FeatureSpec,
    dst: FeatureSpec,
    *,
    source_path: str,
    target_path: str,
    check_stride: bool,
    check_levels: bool,
) -> list:
    results = []
    if check_levels:
        r = _compare_exact(
            "num_levels",
            src.num_levels,
            dst.num_levels,
            source_path=source_path,
            target_path=target_path,
            mismatch_status=ConnectionStatus.INCOMPATIBLE,
            mismatch_reason="特征层数不一致（禁止静默丢层）",
            hint="显式使用 select_level 选择层级，或补充声明的层数",
        )
        if r:
            results.append(r)
    r = _compare_exact(
        "channels",
        src.channels,
        dst.channels,
        source_path=source_path,
        target_path=target_path,
        mismatch_status=ConnectionStatus.ADAPTER_REQUIRED,
        mismatch_reason="通道数不一致，需要显式投影/适配器",
        hint="使用显式 linear_projection/conv 适配器，或提供匹配通道",
    )
    if r:
        results.append(r)
    if check_stride:
        r = _compare_exact(
            "stride",
            src.stride,
            dst.stride,
            source_path=source_path,
            target_path=target_path,
            mismatch_status=ConnectionStatus.INCOMPATIBLE,
            mismatch_reason="同层数特征的步幅不一致，不能静默连接",
            hint="检查骨干/头声明的 strides 与 out_strides；或先显式调整空间分辨率",
        )
        if r:
            results.append(r)
    return results


def _relevant_divisibility_axes(axes: Tuple[str, ...]) -> Tuple[int, ...]:
    """divisible_by 的静态证明轴：优先 H/W；无则非 batch/token 轴。"""
    spatial = tuple(i for i, name in enumerate(axes) if name in ("H", "W"))
    if spatial:
        return spatial
    return tuple(i for i, name in enumerate(axes) if name not in ("B", "N"))


def _check_divisible_by(
    st: TensorSpec,
    dt: TensorSpec,
    *,
    source_path: str,
    target_path: str,
) -> Optional[ConnectionResult]:
    """方向性整除证明：目标有声明时必须由来源声明/静态 shape 证明。"""
    if not dt.divisible_by:
        return None
    tdiv = tuple(dt.divisible_by)
    if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in tdiv):
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            "目标 divisible_by 声明非法，无法验证",
            actual=st.divisible_by,
            expected=dt.divisible_by,
            hint="divisible_by 需为正整数元组；无法验证时不放行",
        )
    if all(d == 1 for d in tdiv):
        return None
    sdiv = tuple(
        d for d in st.divisible_by if isinstance(d, int) and not isinstance(d, bool) and d > 0
    )
    axes = tuple(st.axes)
    relevant = _relevant_divisibility_axes(axes)
    if relevant:
        if len(tdiv) == 1:
            req = [tdiv[0]] * len(relevant)
        elif len(tdiv) == len(relevant):
            req = list(tdiv)
        else:
            # 多个目标因子同时适用于所有相关轴；用最小公倍数合并。
            req = [math.lcm(*tdiv)] * len(relevant)
    else:
        req = [math.lcm(*tdiv)]

    # 静态 shape 若已固定，可直接证明或证伪（shape 与 axes 秩必须一致）。
    static_fail = False
    static_all_known = False
    if relevant and st.shape and len(st.shape) == len(axes):
        static_all_known = True
        for pos, axis_index in enumerate(relevant):
            dim = st.shape[axis_index]
            if dim is None:
                static_all_known = False
            elif int(dim) % req[pos] != 0:
                static_fail = True
    if static_fail:
        return _result(
            ConnectionStatus.INCOMPATIBLE,
            source_path,
            target_path,
            "来源静态 shape 不满足目标整除约束",
            actual=st.shape,
            expected=dt.divisible_by,
            hint="静态形状已可证明不整除；显式 reshape/pad/crop 或修正声明",
        )
    if static_all_known:
        return None

    # 来源显式整除声明：更强/等价保证可证明目标要求。
    proof: Optional[bool] = None
    if relevant:
        if len(sdiv) == 1:
            guarantee = [sdiv[0]] * len(relevant)
        elif len(sdiv) == len(relevant):
            guarantee = list(sdiv)
        else:
            guarantee = None
        if guarantee is not None:
            proof = all(g % r == 0 for g, r in zip(guarantee, req))
    elif sdiv:
        total = math.lcm(*sdiv)
        proof = all(total % t == 0 for t in tdiv)
    if proof:
        return None
    return _result(
        ConnectionStatus.UNVERIFIED,
        source_path,
        target_path,
        "目标整除约束缺少可证明的来源声明/静态 shape",
        actual=(st.divisible_by, st.shape),
        expected=dt.divisible_by,
        hint="补齐来源 divisible_by 或确定 shape；弱声明/未知 shape 不得当作兼容",
    )


def _check_tensor(src: FeatureSpec, dst: FeatureSpec, source_path: str, target_path: str) -> list:
    """检查 TensorSpec（只返回非 compatible 结果列表）。"""
    if dst.tensor is None:
        return []
    if src.tensor is None:
        return [
            _result(
                ConnectionStatus.UNVERIFIED,
                source_path,
                target_path,
                "目标声明了 TensorSpec，但来源未声明张量级规格",
                actual=None,
                expected=dst.tensor,
                hint="在上游补充 TensorSpec，或显式适配器；未知张量规格不得当作兼容",
            )
        ]
    st, dt = src.tensor, dst.tensor
    results = []

    if dt.axes:
        if not st.axes:
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "目标声明了 axes，但来源 axes 未声明",
                    actual=st.axes,
                    expected=dt.axes,
                    hint="补充来源 axes；不按形状猜测轴布局",
                )
            )
        elif tuple(st.axes) != tuple(dt.axes):
            results.append(
                _result(
                    ConnectionStatus.INCOMPATIBLE,
                    source_path,
                    target_path,
                    "张量轴布局不一致",
                    actual=st.axes,
                    expected=dt.axes,
                    hint="显式使用 transpose/reshape 适配器，不按相同形状猜测语义",
                )
            )

    if dt.dtype:
        d_dtype = tuple(_meta_value(v) for v in dt.dtype)
        s_dtype = tuple(_meta_value(v) for v in st.dtype)
        if any(v == UNKNOWN for v in d_dtype):
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "目标 dtype 显式声明为 unknown，无法验证",
                    actual=st.dtype,
                    expected=dt.dtype,
                    hint="目标 dtype 需给出可接受集合或保持不约束",
                )
            )
        elif any(v == ANY for v in d_dtype):
            pass
        elif not s_dtype:
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "目标声明了 dtype 集合，但来源 dtype 未声明",
                    actual=st.dtype,
                    expected=dt.dtype,
                    hint="补齐来源 dtype；未知不得当作兼容",
                )
            )
        elif any(v == UNKNOWN for v in s_dtype):
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "来源 dtype 显式声明为 unknown，无法验证",
                    actual=st.dtype,
                    expected=dt.dtype,
                    hint="补齐来源 dtype；未知不得当作兼容",
                )
            )
        elif any(v == ANY for v in s_dtype):
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "来源 dtype 只声明通配，不能证明目标 dtype 集合",
                    actual=st.dtype,
                    expected=dt.dtype,
                    hint="来源通配不是 dtype 保证；请声明确定 dtype 集合",
                )
            )
        elif not set(s_dtype) <= set(d_dtype):
            results.append(
                _result(
                    ConnectionStatus.INCOMPATIBLE,
                    source_path,
                    target_path,
                    "来源 dtype 集合不满足目标可接受集合",
                    actual=st.dtype,
                    expected=dt.dtype,
                    hint="目标要求 source_dtype ⊆ accepted_dtype；显式 cast 或修正声明",
                )
            )

    if dt.shape:
        if not st.shape:
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "目标声明了固定/动态 shape，但来源 shape 未声明",
                    actual=st.shape,
                    expected=dt.shape,
                    hint="补齐来源 shape/动态维度；未知不得当作兼容",
                )
            )
        elif len(st.shape) != len(dt.shape):
            results.append(
                _result(
                    ConnectionStatus.INCOMPATIBLE,
                    source_path,
                    target_path,
                    "张量形状秩不一致",
                    actual=st.shape,
                    expected=dt.shape,
                    hint="显式 reshape/适配器；rank 不一致不能仅按已知维度匹配",
                )
            )
        else:
            for index, (s_dim, d_dim) in enumerate(zip(st.shape, dt.shape)):
                if d_dim is None:
                    continue  # 目标动态维度：接受任意该轴尺寸
                if s_dim is None:
                    results.append(
                        _result(
                            ConnectionStatus.UNVERIFIED,
                            source_path,
                            target_path,
                            f"目标 shape[{index}]={d_dim} 已声明，但来源该维度未知",
                            actual=st.shape,
                            expected=dt.shape,
                            hint="补齐来源该维度；未知维度不能证明满足目标固定维度",
                        )
                    )
                elif int(s_dim) != int(d_dim):
                    results.append(
                        _result(
                            ConnectionStatus.INCOMPATIBLE,
                            source_path,
                            target_path,
                            f"张量 shape[{index}] 不一致",
                            actual=st.shape,
                            expected=dt.shape,
                            hint="显式使用 reshape/插值/分块适配器",
                        )
                    )

    range_result = _check_range(
        "tensor.value_range",
        st.value_range,
        dt.value_range,
        source_path=source_path,
        target_path=target_path,
    )
    if range_result is not None:
        results.append(range_result)
    div_result = _check_divisible_by(st, dt, source_path=source_path, target_path=target_path)
    if div_result is not None:
        results.append(div_result)
    rule_result = _optional_meta_result(
        "tensor.spatial_rule",
        st.spatial_rule,
        dt.spatial_rule,
        source_path=source_path,
        target_path=target_path,
        mismatch_status=ConnectionStatus.INCOMPATIBLE,
        mismatch_reason="spatial_rule 不一致",
        hint="显式使用对应空间取整适配器，不按相同形状猜测规则",
    )
    if rule_result is not None:
        results.append(rule_result)
    return results


def _check_value_semantics(
    src: FeatureSpec, dst: FeatureSpec, source_path: str, target_path: str
) -> Optional[ConnectionResult]:
    s = _meta_value(src.value_semantics)
    d = _meta_value(dst.value_semantics)
    if d is None or d == ANY:
        return None
    if d == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            "目标 value_semantics 显式声明为 unknown，无法验证",
            actual=s,
            expected=d,
            hint="给出确定值语义，或保持该字段不约束；unknown 不是兼容值",
        )
    if s is None or s == UNKNOWN:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            "目标声明了 value_semantics，但来源未声明或为 unknown",
            actual=s,
            expected=d,
            hint="在上游输出声明 raw_score 或 probability；不要用形状相同替代语义",
        )
    if s == ANY:
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            "来源 value_semantics 只声明通配，不能证明目标值语义",
            actual=s,
            expected=d,
            hint="来源通配不是值语义保证；请给出确定声明",
        )
    if s != d:
        pair = {s, d}
        if pair == {"probability", "raw_score"}:
            reason = "probability 与 raw_score 值语义不一致，禁止直接连接"
            hint = "保持原始分数端口；需要概率时在明确后处理/损失步骤转换，不在此静默适配"
        else:
            reason = "value_semantics 不一致"
            hint = "补充显式值域转换模块，或改为一致的值语义声明"
        return _result(
            ConnectionStatus.INCOMPATIBLE,
            source_path,
            target_path,
            reason,
            actual=s,
            expected=d,
            hint=hint,
        )
    return None


def _check_normalization(
    src: FeatureSpec, dst: FeatureSpec, source_path: str, target_path: str
) -> Optional[ConnectionResult]:
    return _optional_meta_result(
        "normalization",
        src.normalization,
        dst.normalization,
        source_path=source_path,
        target_path=target_path,
        mismatch_status=ConnectionStatus.ADAPTER_REQUIRED,
        mismatch_reason="normalization 不一致，需要显式归一化适配器",
        hint="插入 l2_normalize(dim=..., eps=...)；不会自动归一化",
    )


def _check_feature_metadata(
    src: FeatureSpec, dst: FeatureSpec, source_path: str, target_path: str
) -> list:
    results = []
    for name, mismatch_reason, hint in (
        (
            "source",
            "FeatureSpec.source 来源不一致",
            "不同来源特征必须显式适配；来源相同才可直连",
        ),
        (
            "space",
            "FeatureSpec.space 空间不一致",
            "不同坐标/特征空间必须显式适配；空间相同才可直连",
        ),
    ):
        r = _optional_meta_result(
            name,
            getattr(src, name),
            getattr(dst, name),
            source_path=source_path,
            target_path=target_path,
            mismatch_status=ConnectionStatus.INCOMPATIBLE,
            mismatch_reason=mismatch_reason,
            hint=hint,
        )
        if r is not None:
            results.append(r)

    grid_result = _optional_meta_result(
        "grid",
        src.grid,
        dst.grid,
        source_path=source_path,
        target_path=target_path,
        mismatch_status=ConnectionStatus.INCOMPATIBLE,
        mismatch_reason="特征图网格不一致",
        hint="显式调整分辨率/插值，或补充 grid 声明；Token 场景不得按 sqrt(N) 猜测",
    )
    if grid_result is not None:
        results.append(grid_result)

    range_result = _check_range(
        "value_range",
        src.value_range,
        dst.value_range,
        source_path=source_path,
        target_path=target_path,
    )
    if range_result is not None:
        results.append(range_result)

    if dst.items:
        if not src.items:
            results.append(
                _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "目标声明了 items 有序分支/层级规格，但来源 items 未声明",
                    actual=src.items,
                    expected=dst.items,
                    hint="补齐来源 items；没有分支规格证据时不得当作兼容",
                )
            )
        elif len(src.items) != len(dst.items):
            results.append(
                _result(
                    ConnectionStatus.INCOMPATIBLE,
                    source_path,
                    target_path,
                    "feature_sequence 分支数不一致",
                    actual=len(src.items),
                    expected=len(dst.items),
                    hint="显式 select(key) 或补齐分支",
                )
            )
        else:
            for index, (s_item, d_item) in enumerate(zip(src.items, dst.items)):
                item_result = check_connection(
                    s_item,
                    d_item,
                    source_path=f"{source_path}[{index}]",
                    target_path=f"{target_path}[{index}]",
                )
                if not item_result.compatible:
                    results.append(item_result)
    return results


def _pick_result(results: list) -> Optional[ConnectionResult]:
    """按 incompatible > unverified > adapter_required 选取最严重结果。"""
    for wanted in (
        ConnectionStatus.INCOMPATIBLE,
        ConnectionStatus.UNVERIFIED,
        ConnectionStatus.ADAPTER_REQUIRED,
    ):
        for item in results:
            if item.status == wanted:
                return item
    return None


def check_connection(
    source: Any,
    target: Any,
    *,
    source_path: str,
    target_path: str,
) -> ConnectionResult:
    """检查 source 输出能否直接连接到 target 输入。

    Args:
        source: 上游端口/特征规格（``FeatureSpec`` / ``PortSpec`` / ``TensorSpec``）。
        target: 下游端口/特征规格。
        source_path / target_path: 报错与结果中的可定位路径。

    Returns:
        ``ConnectionResult``；``status`` 为四态之一。未知/未声明永远不返回
        ``compatible``（显式通配符 ``"*"`` 除外）。
    """
    src = _coerce_feature_spec(source, role="source")
    dst = _coerce_feature_spec(target, role="target")
    src_sem = _semantic(src.semantic)
    dst_sem = _semantic(dst.semantic)

    if src_sem == UNKNOWN or dst_sem == UNKNOWN:
        missing = src if src_sem == UNKNOWN else dst
        side = "来源" if src_sem == UNKNOWN else "目标"
        return _result(
            ConnectionStatus.UNVERIFIED,
            source_path,
            target_path,
            f"{side}的 semantic 未声明，无法验证连接",
            actual=missing.semantic,
            expected=src_sem if src_sem == UNKNOWN else dst_sem,
            hint="为非任务/自定义组件补充 module_spec() 或在端口显式声明 FeatureSpec",
        )

    pre_results = [
        r
        for r in (
            _check_value_semantics(src, dst, source_path, target_path),
            _check_normalization(src, dst, source_path, target_path),
            *_check_feature_metadata(src, dst, source_path, target_path),
            *_check_tensor(src, dst, source_path, target_path),
        )
        if r is not None
    ]
    pre_result = _pick_result(pre_results)
    if pre_result is not None and pre_result.status in (
        ConnectionStatus.INCOMPATIBLE,
        ConnectionStatus.UNVERIFIED,
    ):
        return pre_result
    results = []

    if src_sem != dst_sem and src_sem != ANY and dst_sem != ANY:
        if src_sem == "spatial_tokens" and dst_sem == "feature_map":
            if src.grid is None:
                return _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "Token 来源缺少 grid 声明，无法安全转换为特征图（不按 sqrt(N) 猜测）",
                    actual=src.grid,
                    expected=dst.grid,
                    hint="补充 grid/prefix/order 声明，或显式插入带确定 grid 的 token_to_feature_map",
                )
            if dst.grid not in (None, ANY) and src.grid != dst.grid:
                return _result(
                    ConnectionStatus.INCOMPATIBLE,
                    source_path,
                    target_path,
                    "Token grid 与目标特征图网格不一致",
                    actual=src.grid,
                    expected=dst.grid,
                    hint="插值/裁剪或修正 grid，不静默 reshape",
                )
            if src.prefix is None or src.order is None:
                return _result(
                    ConnectionStatus.UNVERIFIED,
                    source_path,
                    target_path,
                    "Token 来源缺少 prefix/order 声明，无法安全转换为特征图",
                    actual=(src.prefix, src.order),
                    expected=("<prefix>", "row_major|col_major"),
                    hint="补充 grid/prefix/order 声明，或显式插入完整参数的 token_to_feature_map",
                )
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "spatial_tokens -> feature_map 需要显式 token_to_feature_map 适配器",
                actual="spatial_tokens",
                expected="feature_map",
                hint="插入 token_to_feature_map(grid=..., prefix=..., order=...)；不会自动插入",
            )
        if src_sem == "feature_map" and dst_sem == "feature_vector":
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "feature_map -> feature_vector 需要显式池化/展平适配",
                actual="feature_map",
                expected="feature_vector",
                hint="插入 global_avg_pool（多级先 select_level）或 flatten；不会自动插入",
            )
        if src_sem == "feature_sequence" and dst_sem == "feature_vector":
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "feature_sequence -> feature_vector 需要显式 select/池化适配",
                actual="feature_sequence",
                expected="feature_vector",
                hint="先用 select(key) 或 select_level(index) 选择分支/层级，再接 global_avg_pool",
            )
        if src_sem == "feature_sequence" and dst_sem == "feature_map":
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "feature_sequence -> feature_map 需要显式 select/index 选择",
                actual="feature_sequence",
                expected="feature_map",
                hint="插入 select(key) 或 select_level(index)",
            )
        if src_sem == "feature_map" and dst_sem == "feature_sequence":
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "feature_map -> feature_sequence 需要显式并行/分层组合",
                actual="feature_map",
                expected="feature_sequence",
                hint="使用 parallel(branches) 显式构造分支序列",
            )
        if src_sem == "feature_vector" and dst_sem == "feature_map":
            return _result(
                ConnectionStatus.ADAPTER_REQUIRED,
                source_path,
                target_path,
                "feature_vector -> feature_map 需要显式 reshape/投影适配器",
                actual="feature_vector",
                expected="feature_map",
                hint="补充显式适配器并声明目标空间尺寸；不会按形状自动 reshape",
            )
        return _result(
            ConnectionStatus.INCOMPATIBLE,
            source_path,
            target_path,
            f"特征语义不一致: {src_sem!r} -> {dst_sem!r}",
            actual=src_sem,
            expected=dst_sem,
            hint="形状相同不能替代语义；请显式使用对应适配器或修正端口声明",
        )

    # 字段核对以“目标已知语义”优先；semantic=ANY 只跳过语义分支，不跳过其它明示字段。
    if dst_sem in ("feature_map", "spatial_tokens", "feature_sequence"):
        results.extend(
            _compare_multi_level(
                src,
                dst,
                source_path=source_path,
                target_path=target_path,
                check_stride=(dst_sem == "feature_map"),
                check_levels=(dst_sem == "feature_map"),
            )
        )
        if dst_sem == "spatial_tokens":
            if dst.prefix not in (None, ANY):
                r = _compare_exact(
                    "prefix",
                    src.prefix,
                    dst.prefix,
                    source_path=source_path,
                    target_path=target_path,
                    mismatch_status=ConnectionStatus.INCOMPATIBLE,
                    mismatch_reason="Token prefix 数不一致",
                    hint="显式声明 prefix（开头特殊 token 数）",
                )
                if r:
                    results.append(r)
            if dst.order not in (None, ANY):
                r = _compare_exact(
                    "order",
                    src.order,
                    dst.order,
                    source_path=source_path,
                    target_path=target_path,
                    mismatch_status=ConnectionStatus.INCOMPATIBLE,
                    mismatch_reason="Token order 不一致",
                    hint="显式声明 row_major/col_major，或插入 transpose 适配器",
                )
                if r:
                    results.append(r)
    else:
        # 具名语义不一致已在上面返回；此处为相同具名语义或任一侧 semantic=ANY，
        # 通道数按目标声明核对；显式 stride/levels/prefix/order 由下方通配块统一核对。
        r = _compare_exact(
            "channels",
            src.channels,
            dst.channels,
            source_path=source_path,
            target_path=target_path,
            mismatch_status=ConnectionStatus.ADAPTER_REQUIRED,
            mismatch_reason="通道数不一致，需要显式投影/适配器",
            hint="使用 linear_projection/conv 适配器，或不声明为兼容",
        )
        if r:
            results.append(r)

    # semantic=ANY 只表示语义分支通配，不覆盖任一侧显式声明的 stride/levels/prefix/order。
    if src_sem == ANY or dst_sem == ANY:
        for name, reason, hint in (
            (
                "stride",
                "同层数特征的步幅不一致，不能静默连接",
                "检查骨干/头声明的 strides 与 out_strides；或先显式调整空间分辨率",
            ),
            (
                "num_levels",
                "特征层数不一致（禁止静默丢层）",
                "显式使用 select_level 选择层级，或补充声明的层数",
            ),
            (
                "prefix",
                "Token prefix 数不一致",
                "显式声明 prefix（开头特殊 token 数）",
            ),
            (
                "order",
                "Token order 不一致",
                "显式声明 row_major/col_major，或插入 transpose 适配器",
            ),
        ):
            # Token 布局字段是 prefix/order/grid；num_levels/stride 不是其明示约束。
            if dst_sem == "spatial_tokens" and name in ("stride", "num_levels"):
                continue
            target_value = getattr(dst, name)
            if target_value in (None, ANY):
                continue
            r = _compare_exact(
                name,
                getattr(src, name),
                target_value,
                source_path=source_path,
                target_path=target_path,
                mismatch_status=ConnectionStatus.INCOMPATIBLE,
                mismatch_reason=reason,
                hint=hint,
            )
            if r:
                results.append(r)

    results.extend(pre_results)
    if not results:
        return _result(
            ConnectionStatus.COMPATIBLE,
            source_path,
            target_path,
            "端口规格兼容",
        )
    picked = _pick_result(results)
    return picked if picked is not None else results[0]  # pragma: no cover


def _safe_getattr(module: Any, name: str) -> Any:
    try:
        return getattr(module, name, None)
    except Exception:  # pragma: no cover - 自定义 property 失败时不猜测
        return None


def _legacy_role(module: Any) -> Optional[str]:
    """从全局注册表精确查找类角色（仅 spec 描述用，不改变任何注册/构建语义）。"""
    from ..registry import BACKBONES, HEADS, LAYERS, LOSSES, MODELS, NECKS

    cls = type(module)
    for registry in (MODELS, BACKBONES, NECKS, HEADS, LAYERS, LOSSES):
        role = registry.role
        if role is None:
            continue
        for key in registry.keys():
            if registry.get(key) is cls:
                return registry.role_of(key)
    return None


def _channel_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _legacy_module_spec(module: Any) -> ModuleSpec:
    features_only = _safe_getattr(module, "features_only")
    out_channels = _safe_getattr(module, "out_channels")
    out_strides = _safe_getattr(module, "out_strides")
    num_features = _safe_getattr(module, "num_features")
    out_indices = _safe_getattr(module, "out_indices")
    input_style = _safe_getattr(module, "input_style")
    needs_batch = _safe_getattr(module, "needs_batch")
    supported_tasks = _safe_getattr(module, "supported_tasks")
    in_channels = _safe_getattr(module, "in_channels")
    in_channels_list = _safe_getattr(module, "in_channels_list")
    strides = _safe_getattr(module, "strides")

    inputs: Dict[str, PortSpec] = {}
    outputs: Dict[str, PortSpec] = {}

    if input_style == "multi_scale":
        channels = _channel_value(in_channels_list)
        if channels is None and in_channels is not None:
            channels = in_channels
        stride_val = _channel_value(strides) if strides is not None else None
        inputs["input"] = PortSpec(
            name="input",
            spec=FeatureSpec(
                semantic="feature_map",
                channels=channels,
                stride=stride_val,
                source="image",
            ),
        )
    elif in_channels is not None:
        # 未声明 input_style 时不猜测单尺度输入的语义；只映射已声明通道。
        inputs["input"] = PortSpec(
            name="input",
            spec=FeatureSpec(
                semantic=UNKNOWN,
                channels=_channel_value(in_channels),
            ),
        )

    if features_only is True:
        channels = _channel_value(out_channels)
        stride_val = _channel_value(out_strides) if out_strides is not None else None
        outputs["features"] = PortSpec(
            name="features",
            spec=FeatureSpec(
                semantic="feature_map",
                channels=channels,
                stride=stride_val,
                source="image",
            ),
        )
    elif features_only is False:
        outputs["output"] = PortSpec(
            name="output",
            spec=FeatureSpec(
                semantic="feature_vector",
                channels=num_features,
                source="image",
            ),
        )
    elif num_features is not None:
        # 旧属性 num_features 明确声明输出向量维度；features_only 未给出时仍可映射。
        outputs["output"] = PortSpec(
            name="output",
            spec=FeatureSpec(
                semantic="feature_vector",
                channels=num_features,
                source="image",
            ),
        )

    legacy_attrs = {}
    for name, value in (
        ("features_only", features_only),
        ("out_channels", out_channels),
        ("out_strides", out_strides),
        ("num_features", num_features),
        ("out_indices", out_indices),
        ("input_style", input_style),
        ("needs_batch", needs_batch),
        ("supported_tasks", supported_tasks),
        ("in_channels", in_channels),
        ("in_channels_list", in_channels_list),
        ("strides", strides),
    ):
        if value is not None:
            legacy_attrs[name] = value

    return ModuleSpec(
        role=UNKNOWN,
        inputs=inputs,
        outputs=outputs,
        features_only=features_only,
        out_indices=tuple(out_indices) if isinstance(out_indices, (list, tuple)) else None,
        input_style=input_style,
        needs_batch=needs_batch,
        supported_tasks=(
            tuple(supported_tasks)
            if isinstance(supported_tasks, (list, tuple))
            else (supported_tasks,) if isinstance(supported_tasks, str) else ()
        ),
        legacy=legacy_attrs,
    )


def _merge_feature_spec(explicit: FeatureSpec, legacy: FeatureSpec) -> FeatureSpec:
    """把显式声明中缺失的字段用旧属性补齐；两者都声明且冲突时报错。"""
    fields = (
        "semantic",
        "channels",
        "stride",
        "grid",
        "prefix",
        "order",
        "source",
        "normalization",
        "space",
        "value_semantics",
        "value_range",
        "tensor",
        "num_levels",
    )
    merged: Dict[str, Any] = {}
    for name in fields:
        exp = getattr(explicit, name)
        old = getattr(legacy, name)
        if name == "semantic":
            exp_norm = _semantic(exp)
            old_norm = _semantic(old)
            if exp_norm not in (UNKNOWN, ANY) and old_norm not in (UNKNOWN, ANY):
                if exp_norm != old_norm:
                    raise ConfigError(
                        f"module_spec().outputs 的 semantic={exp!r} 与旧属性映射 {old!r} 冲突",
                        hint="显式 module_spec 与旧属性声明必须一致；请删除冲突声明或同步旧属性",
                    )
            merged[name] = exp_norm if exp_norm != UNKNOWN else old_norm
            continue
        if exp in (None, (), UNKNOWN):
            merged[name] = old
        elif old in (None, (), UNKNOWN, ANY) or exp == ANY:
            merged[name] = exp
        else:
            if exp != old:
                raise ConfigError(
                    f"module_spec() 的 {name}={exp!r} 与旧属性映射 {old!r} 冲突",
                    hint="显式 module_spec 与旧属性（out_channels/out_strides/input_style 等）必须一致；"
                    "不得用新声明掩盖旧声明",
                )
            merged[name] = exp
    return FeatureSpec(**merged, items=explicit.items)


def describe_module(module: Any) -> ModuleSpec:
    """描述组件的输入/输出规格。

    优先使用组件可选实现的 ``module_spec()``；随后按旧属性精确映射。
    若同时存在显式声明与旧属性且冲突，抛 :class:`ConfigError` 并指出属性/端口。

    缺失值保持 ``None`` / ``"unknown"``；不会根据类名、权重形状或 dry-run
    猜测通道、步幅、Token 网格或语义。
    """
    legacy = _legacy_module_spec(module)
    legacy_role = _legacy_role(module) or UNKNOWN
    legacy = ModuleSpec(
        role=legacy_role if legacy_role != UNKNOWN else legacy.role,
        inputs=legacy.inputs,
        outputs=legacy.outputs,
        mode=legacy.mode,
        features_only=legacy.features_only,
        out_indices=legacy.out_indices,
        input_style=legacy.input_style,
        needs_batch=legacy.needs_batch,
        supported_tasks=legacy.supported_tasks,
        capabilities=legacy.capabilities,
        shared=legacy.shared,
        stateful=legacy.stateful,
        legacy=legacy.legacy,
    )
    hook = getattr(module, "module_spec", None)
    if not callable(hook):
        return legacy
    explicit = hook()
    if not isinstance(explicit, ModuleSpec):
        raise ConfigError(
            f"{type(module).__name__}.module_spec() 必须返回 ModuleSpec，当前 {type(explicit).__name__}",
            hint="返回 ModuleSpec(role=..., inputs={...}, outputs={...})；未声明的字段保持缺省",
        )
    merged_role = explicit.role if explicit.role not in (None, UNKNOWN) else legacy.role

    for name in (
        "features_only",
        "out_indices",
        "input_style",
        "needs_batch",
    ):
        exp = getattr(explicit, name)
        old = getattr(legacy, name)
        if exp is not None and old is not None and exp != old:
            raise ConfigError(
                f"module_spec().{name}={exp!r} 与旧属性 {getattr(module, name, None)!r} 冲突",
                hint="显式声明必须与旧属性一致；请同步旧属性或 module_spec()",
            )
    if explicit.supported_tasks and legacy.supported_tasks:
        if set(explicit.supported_tasks) != set(legacy.supported_tasks):
            raise ConfigError(
                f"module_spec().supported_tasks={explicit.supported_tasks!r} 与旧属性 "
                f"{legacy.supported_tasks!r} 冲突",
                hint="supported_tasks 必须与旧属性一致",
            )

    def _merge_ports(
        explicit_ports: Mapping[str, PortSpec],
        legacy_ports: Mapping[str, PortSpec],
        *,
        side: str,
    ) -> Dict[str, PortSpec]:
        merged_ports: Dict[str, PortSpec] = {}
        if not explicit_ports:
            return dict(legacy_ports)
        legacy_single = len(legacy_ports) == 1
        for name, port in explicit_ports.items():
            match = legacy_ports.get(name)
            if match is None and legacy_single:
                match = next(iter(legacy_ports.values()))
            if match is None:
                merged_ports[name] = port
                continue
            spec = _merge_feature_spec(port.spec, match.spec)
            merged_ports[name] = PortSpec(
                name=name,
                spec=spec,
                required=port.required,
                many=port.many,
                order=port.order,
                conditions=port.conditions,
                default=port.default,
                group=port.group,
            )
        # 显式只声明了部分端口时保留未冲突的旧端口？旧属性只对应一个逻辑端口；
        # 若显式已给出命名端口，以显式为准，避免凭空复制旧端口。
        _ = side
        return merged_ports

    merged_inputs = _merge_ports(explicit.inputs, legacy.inputs, side="input")
    merged_outputs = _merge_ports(explicit.outputs, legacy.outputs, side="output")
    return ModuleSpec(
        role=merged_role,
        inputs=merged_inputs,
        outputs=merged_outputs,
        mode=explicit.mode if explicit.mode is not None else legacy.mode,
        features_only=(
            explicit.features_only if explicit.features_only is not None else legacy.features_only
        ),
        out_indices=(
            explicit.out_indices if explicit.out_indices is not None else legacy.out_indices
        ),
        input_style=(
            explicit.input_style if explicit.input_style is not None else legacy.input_style
        ),
        needs_batch=(
            explicit.needs_batch if explicit.needs_batch is not None else legacy.needs_batch
        ),
        supported_tasks=explicit.supported_tasks or legacy.supported_tasks,
        capabilities=explicit.capabilities or legacy.capabilities,
        shared=explicit.shared if explicit.shared is not None else legacy.shared,
        stateful=explicit.stateful if explicit.stateful is not None else legacy.stateful,
        legacy=legacy.legacy,
    )


__all__ = [
    "ANY",
    "UNKNOWN",
    "ConnectionStatus",
    "TensorSpec",
    "FeatureSpec",
    "PortSpec",
    "ModuleSpec",
    "ConnectionResult",
    "describe_module",
    "check_connection",
]
