# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分类任务损失：CrossEntropy（含 label smoothing）与 FocalLoss。
"""分类任务损失：CrossEntropy（含 label smoothing）与 FocalLoss。"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...registry import LOSSES
from .base import BaseLoss


@LOSSES.register()
@LOSSES.register(name="cross_entropy")
class CrossEntropy(BaseLoss):
    """分类 / 分割通用的交叉熵损失（支持 ignore_index 与 label_smoothing）。"""

    name = "cross_entropy"

    def __init__(
        self,
        weight: float = 1.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__(weight)
        self.ignore_index = ignore_index
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            reduction=reduction,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """交叉熵损失：logits + targets -> 标量损失（支持 label_smoothing / ignore_index）。"""
        return self.criterion(logits, targets)


@LOSSES.register()
@LOSSES.register(name="focal")
class FocalLoss(BaseLoss):
    """Focal Loss：缓解类别不平衡，降低易分样本权重。

    支持 2D ``(B, C)`` 与 ND ``(B, C, ...)``（分割）输入。
    """

    name = "focal"

    def __init__(
        self,
        weight: float = 1.0,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__(weight)
        self.alpha = alpha
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """Focal 损失：缓解类别不平衡（难易样本加权）。"""
        num_classes = logits.shape[1]
        if logits.dim() > 2:
            logits = logits.permute(0, *range(2, logits.dim()), 1).reshape(-1, num_classes)
            targets = targets.reshape(-1)

        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        logits = logits[valid]
        targets = targets[valid]

        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = F.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        mod = (1.0 - pt).pow(self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            mod = mod * alpha_t
        loss = mod * ce
        return loss.mean() if self.reduction == "mean" else loss.sum()


@LOSSES.register()
@LOSSES.register(name="binary_cross_entropy")
class BinaryCrossEntropy(BaseLoss):
    """多标签分类损失（BCE with logits，逐标签二分类）。"""

    name = "binary_cross_entropy"

    def __init__(self, weight: float = 1.0, reduction: str = "mean"):
        super().__init__(weight)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """二元交叉熵损失：logits + 0/1 targets。"""
        return F.binary_cross_entropy_with_logits(logits, targets.float(), reduction=self.reduction)


@LOSSES.register()
@LOSSES.register(name="circle_loss")
class CircleLoss(BaseLoss):
    """Circle Loss：对目标类 / 非目标类相似度分别施加自适应 margin（Sun et al. 2020）。

    官方公式（Eq.4；分类场景每个样本一个正类）::

        alpha_p = relu(o_p - cos_p).detach() * gamma，alpha_n = relu(cos_n - o_n).detach() * gamma
        L = mean(softplus(logsumexp_n(alpha_n * (cos_n - delta_n))
                          + logsumexp_p(-alpha_p * (cos_p - delta_p))))

    其中 ``o_p = 1 + m``、``o_n = -m``、``delta_p = 1 - m``、``delta_n = m``。两个要点
    （`BUG-020`）：``alpha`` 必须 **detach** 成常数（自适应权重不对相似度求导）；正类不参与
    负类 ``logsumexp``（旧实现把正类当成相似度 0 的伪负类，并把两个 softplus 拆开相加）。

    输入契约：``logits`` 必须是**余弦相似度**（``normalize(feature) @ normalize(weight).T``，
    取值 [-1, 1]）。若调用方拿到的是 ``s * cos``（例如 ``CircleLossHead`` 默认 ``s=30.0``
    的缩放余弦），必须显式传 ``scale=s``；``scale=None`` 时对越界输入直接报错，不再用
    ``max(|logits|)`` 之类的启发式猜缩放（避免把 30*cos 静默当余弦训练）。

    Args:
        gamma: 缩放系数（乘在 detach 后的 alpha 上）。
        margin: 余弦空间的 circle margin ``m``。
        weight: 组合权重。
        scale: 可选正数。``None``（默认）表示 ``logits`` 已是余弦相似度；传 ``s`` 表示
            ``logits = s * cos``，模块内部先除以 ``s`` 还原余弦；必须为正数。
    """

    def __init__(
        self,
        gamma: float = 80.0,
        margin: float = 0.25,
        weight: float = 1.0,
        scale: Optional[float] = None,
    ):
        super().__init__(weight)
        self.gamma = float(gamma)
        self.m = float(margin)
        self.scale = None if scale is None else float(scale)
        if self.scale is not None and self.scale <= 0.0:
            raise ValueError(f"CircleLoss.scale 必须是正数，实际 {scale}")
        self.o_p = 1.0 + margin
        self.o_n = -margin
        self.delta_p = 1.0 - margin
        self.delta_n = margin

    def _cosine(self, logits: torch.Tensor) -> torch.Tensor:
        """把输入还原为余弦相似度（显式 scale，或校验输入范围），不做启发式缩放。"""
        if self.scale is not None:
            return logits / self.scale
        max_abs = float(logits.detach().abs().max())
        if max_abs > 1.0 + 1e-3:
            raise ValueError(
                "CircleLoss 期望余弦相似度输入（|cos| <= 1），但输入最大绝对值 "
                f"{max_abs:.4f}。若 logits 是 head 输出的 s*cos（CircleLossHead 默认 "
                "s=30.0），请设置 scale=<head.s>；旧实现的 max(|logits|) 启发式缩放已移除。"
            )
        return logits

    def _alpha_terms(self, cos: torch.Tensor, one_hot: torch.Tensor):
        """官方 Circle Loss 的自适应系数 (cos_p, alpha_p, alpha_n)，alpha 已 detach。"""
        cos_p = (cos * one_hot).sum(dim=1)  # (N,)
        alpha_p = (self.o_p - cos_p).clamp_min(min=0.0).detach() * self.gamma  # (N,)
        alpha_n = (cos - self.o_n).clamp_min(min=0.0).detach() * self.gamma  # (N, C)
        return cos_p, alpha_p, alpha_n

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> torch.Tensor:
        """Circle 损失：余弦相似度（或 scale 缩放后的余弦）+ 类标签 -> 标量损失。"""
        cos = self._cosine(logits)
        num_classes = cos.shape[1]
        if num_classes < 2:
            raise ValueError(f"CircleLoss 至少需要 2 个类（负类集合非空），实际 {num_classes}")
        one_hot = F.one_hot(targets, num_classes=num_classes).to(cos.dtype)
        cos_p, alpha_p, alpha_n = self._alpha_terms(cos, one_hot)
        logit_p = -alpha_p * (cos_p - self.delta_p)  # (N,)
        logit_n = alpha_n * (cos - self.delta_n)  # (N, C)
        # 正类不是负样本：官方负类集合排除目标类，避免把相似度 0 的伪负类计入 logsumexp。
        logit_n = logit_n.masked_fill(one_hot.bool(), float("-inf"))
        return F.softplus(torch.logsumexp(logit_n, dim=1) + logit_p).mean()


@LOSSES.register()
@LOSSES.register(name="info_nce")
class InfoNCELoss(BaseLoss):
    """InfoNCE 对比损失（SimCLR 风格）：双视角 z1/z2，对角线为正样本对。"""

    def __init__(self, temperature: float = 0.1, weight: float = 1.0):
        super().__init__(weight)
        self.temperature = float(temperature)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor, **kwargs) -> torch.Tensor:
        """InfoNCE 对比损失：特征对 -> 对比学习损失。"""
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        sim = z1 @ z2.t() / self.temperature  # (B, B)
        labels = torch.arange(sim.shape[0], device=sim.device)
        return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2


__all__ = [
    "CrossEntropy",
    "FocalLoss",
    "BinaryCrossEntropy",
    "DistillationLoss",
    "CircleLoss",
    "InfoNCELoss",
]


@LOSSES.register()
@LOSSES.register(name="feature_distill")
class FeatureDistillLoss(BaseLoss):
    """特征蒸馏损失：student / teacher 中间特征对齐（MSE，可选 L2 归一化）。

    支持单特征张量或多层特征列表（列表逐层求和）。配合 DistillCallback 的
    ``feature_extractor``（teacher 特征缓存）与自定义 Task 使用。
    """

    def __init__(self, weight: float = 1.0, normalize: bool = True, reduction: str = "mean"):
        super().__init__(weight)
        self.normalize = bool(normalize)
        self.reduction = reduction

    def _one(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            s = F.normalize(s.flatten(1), dim=1)
            t = F.normalize(t.flatten(1), dim=1)
        return F.mse_loss(s, t, reduction=self.reduction)

    def forward(self, student_feats, teacher_feats, **kwargs) -> torch.Tensor:
        """特征蒸馏损失：student/teacher 特征对齐（支持单张量或列表）。"""
        if isinstance(student_feats, (list, tuple)):
            return sum(self._one(s, t) for s, t in zip(student_feats, teacher_feats))
        return self._one(student_feats, teacher_feats)


@LOSSES.register()
@LOSSES.register(name="distillation")
class DistillationLoss(BaseLoss):
    """知识蒸馏损失：CE(硬标签) + alpha * KL(学生, 教师 soft targets)。

    用法：自定义 Task 的 training_step 中调用
    ``compute_loss(self.loss, student_logits, labels, teacher_logits=teacher_out)``。
    """

    name = "distillation"

    def __init__(self, weight: float = 1.0, alpha: float = 0.5, temperature: float = 4.0):
        super().__init__(weight)
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def forward(self, logits, targets, teacher_logits=None, **kwargs):
        """知识蒸馏损失：CE 硬标签 + alpha * KL 软标签。"""
        t = self.temperature
        ce = F.cross_entropy(logits, targets)
        if teacher_logits is None:
            return ce
        kd = F.kl_div(
            F.log_softmax(logits / t, dim=-1),
            F.softmax(teacher_logits / t, dim=-1),
            reduction="batchmean",
        ) * (t * t)
        return (1.0 - self.alpha) * ce + self.alpha * kd
