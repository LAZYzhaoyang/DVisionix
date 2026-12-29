# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: PANet（FPN + 自底向上路径增强）。
"""PANet（FPN + 自底向上路径增强）。

在 FPN 的 top-down 融合之上，增加 bottom-up 路径，利于小目标与大目标间信息传递。

自底向上路径**按相邻层实际 shape 自适应**（`BUG-022`）：骨干/`out_indices` 可能选出
stride 相同的相邻层（如每 block 一个 stage 的骨干），此时不能再无条件 stride-2 下采样。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...errors import ConfigError
from ...registry import NECKS
from ..base import BaseModel
from ..spec import ANY, FeatureSpec, ModuleSpec


def _resize_for_fusion(prev: torch.Tensor, target_hw) -> torch.Tensor:
    """把 ``prev`` 对齐到 ``target_hw`` 以便与同层特征相加（自底向上路径）。

    相邻层空间比例（由实际张量 shape 计算，不信任配置 stride）：

    - 1:1（同 stride）-> 直接返回（调用方追加直连，不引入下采样卷积）；
    - 2:1（正常金字塔）-> stride-2 卷积（调用方处理，本函数不覆盖）；
    - 其它（非整数倍/上采样/截断）-> 最近邻插值到目标尺寸。

    该函数只处理「其它比例」分支；1:1 与 2:1 由 :meth:`PANet.forward` 直接处理，
    便于区分是否使用 ``downsample_convs``。
    """
    return F.interpolate(prev, size=target_hw, mode="nearest")


@NECKS.register()
@NECKS.register(name="panet")
class PANet(BaseModel):
    """PANet 颈部：输入多尺度特征列表（自底向上、高分辨率到低分辨率）。

    自底向上路径的形状规则（`BUG-022`）：

    - 相邻层 stride 相同（shape 1:1）-> **跳过** stride-2 下采样卷积，直接相加
      （通道已由 ``fpn_convs`` 统一为 ``out_channels``）；
    - 相邻层空间尺寸 2:1（正常 stride 翻倍）-> 原 stride-2 卷积下采样；
    - 其它比例 -> 最近邻插值对齐到目标层尺寸后相加。

    注意：同 stride 分支会跳过对应的 ``downsample_convs[i]``，该卷积参数在该组合下
    不被使用（构建期无法从 ``in_channels`` 得知 stride，故不做条件构建，保持
    state_dict 与历史 checkpoint 兼容；DDP 下若命中请启用
    ``training.find_unused_parameters``）。
    """

    def __init__(self, in_channels, out_channels=256, num_outs=None):
        super().__init__()
        if not isinstance(in_channels, list) or len(in_channels) < 1:
            raise TypeError(
                f"PANet 需要非空的 in_channels 列表，当前为 {type(in_channels).__name__}: "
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

        self.downsample_convs = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True)
            )

        self.extra_convs = nn.ModuleList()
        for _ in range(self.num_outs - len(in_channels)):
            self.extra_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=True)
            )

    def module_spec(self) -> ModuleSpec:
        """S1-M 可选规格：PANet 接受多级特征图，输出统一通道的多级特征图。

        只供新的受控链/`spec` 使用；旧装配器与 forward 行为不变。输出步幅由
        ``derive_output_specs`` 从输入步幅推导（额外层按 stride-2 卷积翻倍）。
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

    def _validate_inputs(self, inputs) -> None:
        """校验层数与非空，以及每层通道数（构建期已记录 ``in_channels``）。"""
        if len(inputs) != len(self.in_channels):
            raise ConfigError(
                f"PANet 期望 {len(self.in_channels)} 层输入特征（in_channels={self.in_channels}），"
                f"实际收到 {len(inputs)} 层",
                hint="检查 backbone.out_indices 与 neck.in_channels 层数是否对应；"
                "禁止静默丢弃多余层或复用不足层",
            )
        for i, (feat, expected_c) in enumerate(zip(inputs, self.in_channels)):
            if feat.dim() != 4:
                raise ValueError(
                    f"PANet 第 {i} 层输入应为 4D 特征图 (B, C, H, W)，实际 {feat.dim()}D"
                )
            if int(feat.shape[1]) != int(expected_c):
                raise ConfigError(
                    f"PANet 第 {i} 层输入通道数 {int(feat.shape[1])} 与 in_channels[{i}]="
                    f"{int(expected_c)} 不一致",
                    hint="neck.in_channels 必须与上游 backbone/neck 实际输出通道逐层一致",
                )

    def forward(self, inputs):
        """PANet 前向：多尺度特征 -> FPN + 自底向上路径增强的特征列表。"""
        if not isinstance(inputs, (list, tuple)):
            raise TypeError(f"PANet expects a list of feature maps, got {type(inputs).__name__}")
        inputs = list(inputs)
        self._validate_inputs(inputs)
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]

        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        # 自底向上路径：按相邻层实际 shape 自适应（BUG-022）
        for i in range(1, len(outs)):
            prev, cur = outs[i - 1], outs[i]
            prev_hw, cur_hw = prev.shape[-2:], cur.shape[-2:]
            if prev_hw == cur_hw:
                # 同 stride：跳过 stride-2 卷积，直接相加（通道已由 fpn_convs 统一）
                fused = cur + prev
            elif prev_hw[0] == 2 * cur_hw[0] and prev_hw[1] == 2 * cur_hw[1]:
                # 正常金字塔：stride-2 下采样卷积
                fused = cur + self.downsample_convs[i - 1](prev)
            else:
                # 其它比例：最近邻插值对齐到目标层尺寸
                fused = cur + _resize_for_fusion(prev, cur_hw)
            outs[i] = fused

        if self.extra_convs:
            x = outs[-1]
            for conv in self.extra_convs:
                x = conv(x)
                outs.append(x)
        return outs[: self.num_outs]


__all__ = ["PANet"]
