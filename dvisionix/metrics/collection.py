# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 指标组合容器。
"""指标组合容器。

MetricCollection 把多个原子指标组合在一起，把 reset/update 广播给每个成员，
compute 汇总为一个 dict。支持以下成员写法（可混用）：

- BaseMetric 实例：直接使用。
- 配置字典：如 {"type": "f1_score", "average": "macro", "num_classes": 10}，走 METRICS 构建。
- 字符串：如 "accuracy"，等价于 {"type": "accuracy"}（无参构建）。

``metrics`` 参数（构造参数或 ``tools/train.py`` 的 YAML ``metrics:``）的完整语义见
:func:`normalize_metric_specs`：list 形式逐项构建；单 dict 含 ``type``/``_name_``
时是单条指标；不含选择键的 dict 是 ``{指标名: 参数}`` 映射形式（参数会保留）。

同时保留向后兼容的旧签名 MetricCollection(task_type="classification", num_classes=10)，
内部转为对应任务的预设组合。
"""

from typing import Any, Dict, List, Mapping, Optional, Union

from ..errors import ConfigError
from ..registry import METRICS
from .base import BaseMetric

MetricSpec = Union[BaseMetric, Dict[str, Any], str]

#: 指标配置里用于选择注册表条目的键。出现任一个即表示「这是一条指标配置」，
#: 而不是「{指标名: 参数}」映射形式。
_SELECTOR_KEYS = ("type", "_name_")


def _mapping_to_metric_specs(mapping: Mapping[Any, Any]) -> List[Dict[str, Any]]:
    """把 ``{指标名: 参数}`` 映射展开为逐条指标配置（保留参数）。

    例：``{"top_k_accuracy": {"k": 2}, "accuracy": None}`` →
    ``[{"type": "top_k_accuracy", "k": 2}, {"type": "accuracy"}]``。
    """
    specs: List[Dict[str, Any]] = []
    for name, params in mapping.items():
        if not isinstance(name, str) or not name:
            raise ConfigError(
                f"metrics 配置的指标名必须是注册名字符串（当前为 {name!r}）",
                hint="映射形式应写 {指标名: 参数}，如 metrics: {accuracy: {}}；"
                '单条指标请显式加 "type"，如 metrics: {type: accuracy}',
            )
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            raise ConfigError(
                f"metrics.{name} 的参数必须是字典或 null（当前为 {type(params).__name__}）",
                hint=f"映射形式只接受参数映射，如 metrics: {{{name}: {{...}}}}；"
                f'若想用注册名字符串，请写成 list 形式 metrics: ["{name}"]',
            )
        params = dict(params)
        conflict = [key for key in _SELECTOR_KEYS if key in params]
        if conflict:
            raise ConfigError(
                f"metrics 映射形式里不能重复指定选择键 {conflict}（指标名 {name!r}）",
                hint='映射形式的键已经是指标注册名，参数里不要再写 "type"；'
                "单条指标请直接用 metrics: {type: ..., ...} 形式",
            )
        specs.append({"type": name, **params})
    return specs


def normalize_metric_specs(metrics: Any) -> List[MetricSpec]:
    """把 ``metrics`` 配置规整为逐条指标 spec 列表（构造 MetricCollection 的唯一入口）。

    支持的形式（YAML ``metrics:`` 与编程式 ``Task(metrics=...)`` 语义一致）：

    ================================  ==================================================
    配置形式                           语义
    ================================  ==================================================
    ``list`` / ``tuple``              逐项构建；每项可以是实例 / 注册名字符串 /
                                      ``{type: ...}`` 单条配置 / ``{指标名: 参数}`` 映射
    ``dict`` 含 ``type`` / ``_name_`` 单条指标配置（如 ``{type: f1_score, average: macro}``）
    ``dict`` 不含选择键               ``{指标名: 参数}`` 映射形式，逐项转
                                      ``{"type": 指标名, **参数}``（参数**不丢弃**）
    ``str``                            单条指标（等价 ``{type: 字符串}``；不会被逐字符迭代）
    ``BaseMetric`` 实例                直接作为唯一成员
    其它类型                           ``ConfigError``（带修复 hint）
    ================================  ==================================================

    空 list / 空映射表示「显式不启用任何指标」（返回空列表）；任务默认预设请写
    ``metrics: null`` 或省略该键。

    Raises:
        ConfigError: 配置形态不受支持，或映射形式的参数非法。
    """
    if isinstance(metrics, (BaseMetric, str)):
        return [metrics]
    if isinstance(metrics, Mapping):
        if any(key in metrics for key in _SELECTOR_KEYS):
            return [dict(metrics)]
        return _mapping_to_metric_specs(metrics)
    if isinstance(metrics, (list, tuple)):
        specs: List[MetricSpec] = []
        for index, item in enumerate(metrics):
            if isinstance(item, (list, tuple)):
                raise ConfigError(
                    f"metrics[{index}] 不能是嵌套 list（当前为 {type(item).__name__}）",
                    hint="list 形式每项写一条指标（实例 / 注册名字符串 / 配置字典）；"
                    "映射形式可直接作为一项，如 metrics: [{accuracy: {}}]",
                )
            try:
                specs.extend(normalize_metric_specs(item))
            except ConfigError as exc:
                raise ConfigError(
                    f"metrics[{index}] 非法：{exc.message}",
                    hint=exc.hint,
                ) from exc
        return specs
    raise ConfigError(
        f"metrics 配置类型非法：{type(metrics).__name__}",
        hint='metrics 支持：指标列表（[{"type": "accuracy"}, ...]）、单条指标字典'
        '（{"type": "accuracy"}）、{指标名: 参数} 映射（{"accuracy": {}}）或注册名字符串；'
        "不写 metrics（或写 null）表示使用任务默认预设",
    )


def build_single_metric(spec: MetricSpec) -> BaseMetric:
    """从实例 / 配置字典 / 字符串构建单个指标。"""
    if isinstance(spec, BaseMetric):
        return spec
    if isinstance(spec, str):
        return METRICS.build({"type": spec})
    if isinstance(spec, dict):
        return METRICS.build(dict(spec))
    raise TypeError(f"Unsupported metric spec: {type(spec)}")


class MetricCollection:
    """指标组合容器（把 reset/update/compute 广播给成员并汇总）。

    Args:
        metrics: 指标成员配置；支持 list / 单 dict / 映射 dict / 字符串 / 单个实例，
            语义见 :func:`normalize_metric_specs`。
        task_type: 向后兼容参数，给定时取该任务预设组合（忽略 metrics）。
        num_classes: 预设组合所需类别数。
        **kwargs: 传给预设组合的其它参数。
    """

    def __init__(
        self,
        metrics: Any = None,
        *,
        task_type: Optional[str] = None,
        num_classes: Optional[int] = None,
        **kwargs: Any,
    ):
        if task_type is not None:
            from .presets import get_preset_metrics

            preset = get_preset_metrics(task_type, num_classes=num_classes, **kwargs)
            self.metrics: List[BaseMetric] = list(preset.metrics)
        else:
            if metrics is None:
                raise ValueError(
                    "MetricCollection 需要 metrics 列表或 task_type。"
                    "（任务默认预设请用 task_type= / get_preset_metrics；"
                    "显式不启用指标请传空列表）"
                )
            self.metrics = [build_single_metric(spec) for spec in normalize_metric_specs(metrics)]
        self._check_unique_names()
        self.reset()

    def _check_unique_names(self) -> None:
        """校验成员名唯一。

        ``compute()`` 是按成员名合并字典的，重名成员的键会互相覆盖 ——
        结果里只剩最后一个，而且不会有任何提示（ADR-0009）。
        """
        names = [getattr(m, "name", None) or type(m).__name__ for m in self.metrics]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"MetricCollection 中存在重复的指标名 {duplicates}："
                f"汇总时这些键会互相覆盖，请给成员设置不同的 name。"
            )

    def add(self, spec: MetricSpec) -> "MetricCollection":
        """追加一个指标成员，返回自身以支持链式调用。"""
        self.metrics.append(build_single_metric(spec))
        self._check_unique_names()
        return self

    def reset(self) -> None:
        """重置容器内全部指标。"""
        for m in self.metrics:
            m.reset()

    def update(self, *args: Any, **kwargs: Any) -> None:
        """把同一批输入广播给每个成员的 update。"""
        for m in self.metrics:
            m.update(*args, **kwargs)

    def compute(self) -> Dict[str, Any]:
        """汇总所有成员结果为一个 dict。

        成员返回 dict 则合并其键；返回标量/列表则以成员 name 为键。
        """
        result: Dict[str, Any] = {}
        for m in self.metrics:
            value = m.compute()
            if isinstance(value, dict):
                result.update(value)
            else:
                result[m.name] = value
        return result

    def __len__(self) -> int:
        return len(self.metrics)

    def __iter__(self):
        return iter(self.metrics)

    def __repr__(self) -> str:
        names = [m.name for m in self.metrics]
        return f"MetricCollection({names})"


__all__ = ["MetricCollection", "build_single_metric", "normalize_metric_specs", "MetricSpec"]
