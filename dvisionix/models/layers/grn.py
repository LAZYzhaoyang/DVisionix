# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: GRN（全局响应归一化，ConvNeXtV2）层。
"""GRN（全局响应归一化，ConvNeXtV2）层。"""

import torch
import torch.nn as nn

from ...registry import LAYERS


@LAYERS.register()
@LAYERS.register(name="grn")
class GRN(nn.Module):
    """全局响应归一化（ConvNeXtV2）：官方 ``out = x + gamma * (x * Nx) + beta``。

    官方公式（``facebookresearch/ConvNeXt-V2``）::

        Gx = ||x||_2 over spatial dims          # (B, 1, ..., C)
        Nx = Gx / (Gx.mean(over channels) + eps)
        out = x + gamma * (x * Nx) + beta

    ``gamma`` / ``beta`` 是 **per-channel** 参数、零初始化，因此初始时 GRN 是恒等映射
    （残差块不会退化）。旧实现写成 ``out = x * (gamma * Nx + beta)``：缺 identity 项、
    ``beta`` 乘性而非加性，零初始化时支路输出恒 0 → ConvNeXtV2 残差块退化为恒等
    （`BUG-017`）。

    Input: channels_last (B, H, W, C) 或 token 布局 (B, N, C)（默认），
    或 ``channels_first=True`` 时的 (B, C, H, W)；输出形状与输入一致。
    """

    def __init__(self, dim: int, channels_first: bool = False, eps: float = 1e-6):
        super().__init__()
        self.channels_first = channels_first
        self.eps = eps
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GRN 全局响应归一化：输出形状与输入一致（零初始化时严格恒等）。"""
        if self.channels_first:
            # (B, C, H, W)：在空间维求 per-channel L2 范数，再按通道均值归一化
            gx = x.norm(p=2, dim=tuple(range(2, x.dim())), keepdim=True)  # (B, C, 1, 1)
            nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)  # (B, C, 1, 1)
            view = (1, -1) + (1,) * (x.dim() - 2)
            return x + self.gamma.view(view) * (x * nx) + self.beta.view(view)

        # channels_last / token 布局 (B, ..., C)：在除 batch/channel 外的维求 L2 范数
        gx = x.norm(p=2, dim=tuple(range(1, x.dim() - 1)), keepdim=True)  # (B, 1, ..., C)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)  # (B, 1, ..., C)
        return x + self.gamma * (x * nx) + self.beta


__all__ = ["GRN"]
