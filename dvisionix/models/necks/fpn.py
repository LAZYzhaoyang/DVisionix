# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: FPN（Feature Pyramid Network）颈部。
"""FPN（Feature Pyramid Network）颈部。

将骨干网络的多尺度特征图融合为统一通道数的金字塔特征，供检测/分割头复用。
"""

import torch.nn as nn
import torch.nn.functional as F

from ...registry import NECKS
from ..base import BaseModel
from ..spec import ANY, FeatureSpec, ModuleSpec


@NECKS.register()
@NECKS.register(name="fpn")
class FPN(BaseModel):
    """Feature Pyramid Network。

    Args:
        in_channels: 各层级输入通道数列表，例如 [256, 512, 1024, 2048]。
        out_channels: 融合后的统一通道数。
        num_outs: 输出特征层数（可大于输入层数，额外层用 3x3 卷积下采样得到）。

    输入: List[Tensor]（自底向上，从高分辨率到低分辨率）。
    输出: List[Tensor]，长度为 num_outs，通道数均为 out_channels。
    """

    def __init__(self, in_channels, out_channels=256, num_outs=None):
        super().__init__()
        if not isinstance(in_channels, list) or len(in_channels) < 1:
            raise TypeError(
                f"FPN 需要非空的 in_channels 列表，当前为 {type(in_channels).__name__}: "
                f"{in_channels!r}"
            )
        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self.num_outs = num_outs or len(in_channels)

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for c in in_channels:
            self.lateral_convs.append(nn.Conv2d(c, out_channels, kernel_size=1, bias=True))
            self.fpn_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True)
            )

        self.extra_convs = nn.ModuleList()
        for _ in range(self.num_outs - len(in_channels)):
            self.extra_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True)
            )

    def module_spec(self) -> ModuleSpec:
        """S1-M 可选规格：FPN 接受多级特征图，输出统一通道的多级特征图。

        只供新的受控链/`spec` 使用；旧装配器与 forward 行为不变。输出步幅由
        ``derive_output_specs`` 从输入步幅推导，静态声明中保持未知（不猜测）。
        """
        return ModuleSpec(
            role="neck",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_map",
                    channels=tuple(int(c) for c in self.in_channels),
                    stride=ANY,
                    num_levels=len(self.in_channels),
                    source=ANY,
                    normalization=ANY,
                    value_semantics=ANY,
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map",
                    channels=(int(self.out_channels),) * self.num_outs,
                    stride=None,
                    num_levels=self.num_outs,
                )
            },
        )

    def derive_output_specs(self, inputs) -> dict:
        source = (
            next(iter(inputs.values()))
            if inputs
            else FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)
        )
        stride = source.stride
        levels = None
        if isinstance(stride, tuple) and len(stride) == len(self.in_channels):
            levels = list(stride)
        elif isinstance(stride, int) and len(self.in_channels) == 1:
            levels = [stride]
        out_stride = None
        if levels is not None:
            if len(levels) >= self.num_outs:
                out_stride = tuple(levels[: self.num_outs])
            else:
                extra = []
                last = levels[-1]
                for _ in range(self.num_outs - len(levels)):
                    last = last * 2
                    extra.append(last)
                out_stride = tuple(levels + extra)
        return {
            "output": FeatureSpec(
                semantic="feature_map",
                channels=(int(self.out_channels),) * self.num_outs,
                stride=out_stride,
                source=source.source,
                space=source.space,
                normalization=source.normalization,
                value_semantics=source.value_semantics,
                num_levels=self.num_outs,
            )
        }

    def forward(self, inputs):
        """FPN 前向：多尺度特征 -> 自顶向下融合后的多尺度特征列表。"""
        if not isinstance(inputs, (list, tuple)):
            raise TypeError(f"FPN expects a list of feature maps, got {type(inputs).__name__}")
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]

        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        if self.extra_convs:
            x = outs[-1]
            for conv in self.extra_convs:
                x = conv(x)
                outs.append(x)
        return outs[: self.num_outs]
