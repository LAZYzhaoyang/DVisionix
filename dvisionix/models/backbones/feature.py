# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 内置骨干基类：stage 列表 + dry-run 通道推导 + features_only 多尺度输出。
"""内置骨干基类：stage 列表 + dry-run 通道推导 + features_only 多尺度输出。"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ...registry import BACKBONES
from ..base import BaseModel


def _derive_out_strides(input_size: int, spatial_sizes: Sequence[int]) -> Optional[List[int]]:
    """由各 stage 输出空间尺寸推导相对输入图像的累计 stride。

    只用 dry-run 实测尺寸推导，不信任配置里手写的 stride：累计 stride ``s`` 必须能
    唯一确定（``size == ceil(input_size / s)``，即 ``(size - 1) * s < input_size <= size * s``）。
    任何一层无法唯一确定（下采样比例非整数、上采样、尺寸被截断等）时整体返回 ``None``，
    禁止猜测 —— 未识别 stride 时由消费方显式降级（`C-MOD-10` / `DR-MODEL-06`）。

    Args:
        input_size: dry-run 输入的空间边长。
        spatial_sizes: 每个 stage 输出特征图的空间边长（顺序与 stage 一致）。

    Returns:
        每个 stage 相对输入的累计 stride 列表；无法唯一推导时为 ``None``。
    """
    strides: List[int] = []
    for size in spatial_sizes:
        if size <= 0 or size > input_size:
            return None
        stride = max(1, round(input_size / size))
        if not (size - 1) * stride < input_size <= size * stride:
            return None
        strides.append(int(stride))
    return strides


def _validate_out_indices(out_indices: Sequence[int], num_stages: int) -> List[int]:
    """校验 ``out_indices`` 在有效范围内，返回普通 list。

    v1.0.0 用 ``i % num_stages`` 静默取模：``out_indices=[5]`` 配 3 个 stage 会
    悄悄变成 ``[2]``，配置写错却没有任何提示，选出来的特征层与预期完全不同
    （ADR-0009「out_indices 越界禁止静默取模」）。
    """
    indices = [int(i) for i in out_indices]
    if not indices:
        raise ValueError("out_indices 不能为空；如需全部 stage 请传 None。")
    invalid = [i for i in indices if not 0 <= i < num_stages]
    if invalid:
        raise ValueError(
            f"out_indices 越界 {invalid}：有效范围是 0..{num_stages - 1}"
            f"（当前骨干共 {num_stages} 个 stage）。"
        )
    return indices


@BACKBONES.register()
@BACKBONES.register(name="feature_backbone_base")
class FeatureBackboneBase(BaseModel):
    """内置骨干通用实现：给定 stage 列表，自动推导 out_channels / num_features。

    - features_only=False（默认）: 输出全局池化特征向量 (B, num_features)，适合分类头。
    - features_only=True: 输出多尺度特征图列表，并暴露 out_channels / out_strides，
      供 FPN / 检测头 / 分割头使用。
    """

    def __init__(
        self,
        stages: Sequence[nn.Module],
        in_channels: int = 3,
        input_size: int = 32,
        features_only: bool = False,
        out_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if not stages:
            raise ValueError("至少需要一个 stage。")
        self.features_only = features_only
        self.stages = nn.ModuleList(stages)
        num_stages = len(self.stages)
        if out_indices is None:
            out_indices = list(range(num_stages))
        self.out_indices = _validate_out_indices(out_indices, num_stages)
        stage_channels, stage_sizes = self._infer_meta(in_channels, input_size)
        self.out_channels = [stage_channels[i] for i in self.out_indices]
        self.num_features = stage_channels[-1]
        stage_strides = _derive_out_strides(input_size, stage_sizes)
        self._out_strides = (
            [stage_strides[i] for i in self.out_indices] if stage_strides is not None else None
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    @property
    def out_strides(self) -> Optional[List[int]]:
        """每个输出特征图层相对输入图像的累计 stride（与 ``out_indices`` 对齐）。

        只读元数据；由 dry-run 实测 stage 输出尺寸推导，无法唯一推导时为 ``None``
        （如 timm / 自定义骨干），消费方必须显式降级而不是猜测（`DR-MODEL-06`）。
        """
        return self._out_strides

    @torch.no_grad()
    def _infer_meta(self, in_channels: int, input_size: int) -> Tuple[List[int], List[int]]:
        """dry-run 推导各 stage 输出通道数与空间边长（供 out_channels / out_strides）。"""
        was_training = self.training
        self.eval()
        x = torch.zeros(1, in_channels, input_size, input_size)
        channels: List[int] = []
        spatial_sizes: List[int] = []
        for stage in self.stages:
            x = stage(x)
            if x.dim() != 4:
                raise ValueError(f"每个 stage 应输出 4D 特征图，实际 {x.dim()}D。")
            channels.append(int(x.shape[1]))
            spatial_sizes.append(int(x.shape[2]))
        if was_training:
            self.train()
        return channels, spatial_sizes

    def forward(self, x: torch.Tensor, **kwargs):
        """骨干前向：features_only=True 返回多尺度特征列表；否则返回全局池化特征 (B, C)。"""
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        if self.features_only:
            return [feats[i] for i in self.out_indices]
        return torch.flatten(self.global_pool(feats[-1]), 1)


__all__ = ["FeatureBackboneBase"]
