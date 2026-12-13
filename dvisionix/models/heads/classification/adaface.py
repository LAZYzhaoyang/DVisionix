# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: AdaFace 度量学习头（自适应 margin，随特征范数调节）。
"""AdaFace 度量学习头（自适应 margin，随特征范数调节）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....registry import HEADS
from ...base import BaseModel


@HEADS.register()
@HEADS.register(name="adaface")
@HEADS.register(name="adaface_head")
class AdaFaceHead(BaseModel):
    """AdaFace：margin 随特征范数自适应（低质量样本用小 margin）。

    自适应 margin 依赖批内特征范数的均值/标准差：``N>=2`` 用无偏 std（官方公式），
    ``N<2`` 无法估计批内方差，按 ``std=0`` 回退（margin 为常数 ``0.5m``），
    保证前向/反向有限（`BUG-025`）。
    """

    def __init__(self, in_channels, num_classes, s: float = 30.0, m: float = 0.4, t: float = 1.0):
        super().__init__(task_type="classification")
        self.num_classes = num_classes
        self.s = float(s)
        self.m = float(m)
        self.t = float(t)
        self.weight = nn.Parameter(torch.empty(num_classes, in_channels))
        nn.init.xavier_normal_(self.weight)

    def forward(self, x, labels=None):
        """AdaFace 前向：特征 -> 加自适应间隔的余弦 logits (B, num_classes)。"""
        w_norm = F.normalize(self.weight, dim=1)
        x_norm = F.normalize(x, dim=1)
        # fp16 下 1.0-1e-7 舍入成 1.0，clamp 保护失效 → acos 反传 -inf → 梯度 NaN。
        cos = torch.mm(x_norm, w_norm.t())
        if cos.dtype in (torch.float16, torch.bfloat16):
            cos = cos.float()  # 半精度下 1e-4 级余量才可表示
        cos = cos.clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        if labels is not None and self.training:
            # 特征范数 -> 自适应 margin 系数（相对 batch 均值）。
            # N>=2 用无偏 std，保持官方 AdaFace 口径；N<2 时无偏 std 自由度为 0 → NaN，
            # 回退为 std=0（批内方差不可估计），margin 退化成常数 m*sigmoid(0)=0.5m。
            # 零方差（N>=2 但范数全相等）由分母 `+ 1e-6` 保护，不除零（`BUG-025`）。
            norms = torch.norm(x, dim=1).clamp(min=1e-6)
            norm_std = (
                norms.std()
                if norms.numel() >= 2
                else torch.zeros((), dtype=norms.dtype, device=norms.device)
            )
            theta = torch.acos(cos)
            m_adapt = self.m * torch.sigmoid((norms - norms.mean()) / (norm_std + 1e-6) * self.t)
            one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
            target_cos = torch.cos(theta + m_adapt[:, None] * one_hot)
            cos = cos * (1 - one_hot) + target_cos * one_hot
        return cos * self.s


__all__ = ["AdaFaceHead"]
