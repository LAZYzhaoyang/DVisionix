# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 归一化参数解析（data.mean/std 的唯一入口，供训练 / 导出 / 推理共用）。
"""归一化参数解析（``data.mean/std`` 的单一事实来源）。

训练 transforms、导出 sidecar 与推理预处理必须使用同一组 RGB 均值/标准差；此前
只有导出 sidecar 读取未接线、训练不消费的 ``data.mean/std``（`BUG-045`）。本模块
提供唯一解析入口：

- ``None`` 表示未配置 → 回退 ImageNet 默认值（历史行为不变）；
- 显式配置必须是长度为 3 的有限数值序列，``std`` 必须为正；
- 解析结果为普通 float 三元组，可直接传给 ``ImageNormalize`` / ``SimCLRTransforms``。
"""

from typing import Any, Tuple

from ...errors import ConfigError
from ..sample import IMAGENET_MEAN, IMAGENET_STD


def _parse_triplet(value: Any, field: str, *, positive: bool = False) -> Tuple[float, float, float]:
    """把配置的均值/标准差解析为长度 3 的有限 float 元组。"""
    try:
        items = list(value)
    except TypeError as exc:
        raise ConfigError(
            f"{field} 必须是长度为 3 的数值序列，实际为 {value!r}",
            hint="例如 mean: [0.485, 0.456, 0.406]（RGB 顺序的 3 个数值）",
        ) from exc
    if len(items) != 3:
        raise ConfigError(
            f"{field} 长度应为 3，实际为 {len(items)}（{value!r}）",
            hint="按 RGB 顺序给出 3 个数值，例如 [0.485, 0.456, 0.406]",
        )
    parsed = []
    for item in items:
        if isinstance(item, bool):
            raise ConfigError(
                f"{field} 只能是数值，实际包含布尔值 {item!r}",
                hint="按 RGB 顺序给出 3 个数值，例如 [0.485, 0.456, 0.406]",
            )
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{field} 只能包含数值，实际为 {item!r}",
                hint="按 RGB 顺序给出 3 个数值，例如 [0.485, 0.456, 0.406]",
            ) from exc
        if not (-float("inf") < number < float("inf")):
            raise ConfigError(
                f"{field} 必须是有限数，实际为 {item!r}",
                hint="请检查配置中的 data.mean / data.std",
            )
        if positive and number <= 0:
            raise ConfigError(
                f"{field} 必须为正数，实际为 {item!r}",
                hint="标准差不能为 0 或负数，否则归一化会除零/翻转符号",
            )
        parsed.append(number)
    return (parsed[0], parsed[1], parsed[2])


def resolve_normalization(
    mean: Any = None, std: Any = None
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """解析训练 / 导出 / 推理共用的归一化参数（单一事实来源）。

    Args:
        mean: 配置的 ``data.mean``（RGB 顺序）；``None`` 表示未配置。
        std: 配置的 ``data.std``（RGB 顺序）；``None`` 表示未配置。

    Returns:
        ``(mean, std)``：两个长度为 3 的 float 元组。未配置的字段回退 ImageNet
        默认值（``mean=(0.485, 0.456, 0.406)``、``std=(0.229, 0.224, 0.225)``）。

    Raises:
        ConfigError: 显式配置不是长度为 3 的有限数值序列，或标准差非正。
    """
    resolved_mean = (
        tuple(float(item) for item in IMAGENET_MEAN)
        if mean is None
        else _parse_triplet(mean, "mean")
    )
    resolved_std = (
        tuple(float(item) for item in IMAGENET_STD)
        if std is None
        else _parse_triplet(std, "std", positive=True)
    )
    return resolved_mean, resolved_std


__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "resolve_normalization"]
