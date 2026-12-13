# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分类任务的原子指标。
"""分类任务的原子指标。

提供可自由组合的分类指标：Accuracy / TopKAccuracy / Precision / Recall / F1Score。
每个指标独立累积状态，遵循 BaseMetric 的 update/compute/reset 接口。
"""

import warnings
from typing import Optional

import numpy as np
import torch

from ..registry import METRICS
from .base import BaseMetric


def _to_preds(logits: torch.Tensor) -> torch.Tensor:
    """将 logits/概率 (B, C) 或 (B,) 转为预测类别索引 (B,)。"""
    if logits.dim() > 1:
        return logits.argmax(dim=1)
    return (logits > 0.5).long()


class _ConfusionMatrixMetric(BaseMetric):
    """基于混淆矩阵的指标基类（供 Precision/Recall/F1 复用）。

    类空间语义（`BUG-037`）：

    - ``num_classes`` 显式给定：类别数是**固定契约**。标签/预测越界（``>=num_classes``）
      直接抛 ``ValueError``（不静默过滤），避免「配错类别数 → 指标静默偏乐观」；
    - ``num_classes=None``：类空间按 batch 动态推断。后续 batch 出现更大类别时
      **扩展**混淆矩阵（保留旧计数、新增行列补零）并在整个生命周期只告警一次，
      保持训练不中断。行/列下标恒为 ``[真实类, 预测类]``。
    - 负标签（``targets < 0``，ignore 约定）仍按历史语义过滤，不计入统计。

    Args:
        num_classes: 类别数（None 时随 batch 动态扩展类空间）。
        average: 平均方式 'macro' / 'micro' / 'weighted' / 'none'。
        name: 指标名称。
    """

    def __init__(
        self, num_classes: Optional[int] = None, average: str = "macro", name: str = "metric"
    ):
        #: 显式给定类别数 → 固定契约（越界报错）；None → 动态扩展。
        self._fixed_num_classes = num_classes is not None
        self.num_classes = None if num_classes is None else int(num_classes)
        #: 类空间扩展告警只发一次（否则逐 batch 刷屏）
        self._growth_warned = False
        self.average = average
        super().__init__(name)

    def reset(self) -> None:
        """重置混淆矩阵状态（保留已经扩展出的类空间）。"""
        self.confusion_matrix = (
            np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
            if self.num_classes is not None
            else None
        )

    def _grow_confusion_matrix(self, required: int) -> None:
        """把混淆矩阵扩展到 ``required x required``（旧计数保留、新增行列补零）。"""
        current = 0 if self.confusion_matrix is None else self.confusion_matrix.shape[0]
        if required <= current:
            return
        grown = np.zeros((required, required), dtype=np.int64)
        if self.confusion_matrix is not None and current > 0:
            grown[:current, :current] = self.confusion_matrix
            if not self._growth_warned:
                warnings.warn(
                    f"{type(self).__name__}(num_classes=None) 的类空间从 {current} 扩展到 "
                    f"{required}：混淆矩阵已保留旧计数并按需补零扩展（BUG-037）；"
                    "如需固定类别数请在指标配置里显式给出 num_classes",
                    UserWarning,
                    stacklevel=3,
                )
                self._growth_warned = True
        self.confusion_matrix = grown
        self.num_classes = required

    def _validate_fixed_class_range(self, preds_np: np.ndarray, targets_np: np.ndarray) -> None:
        """固定 ``num_classes`` 时校验标签/预测类别范围（越界明确报错）。"""
        if targets_np.size:
            max_label = int(targets_np.max())
            if max_label >= self.num_classes:
                raise ValueError(
                    f"{type(self).__name__}(num_classes={self.num_classes}) 收到越界标签 "
                    f"max(targets)={max_label}：标签必须满足 0 <= label < num_classes。"
                    "请把 num_classes 设为真实类别数（或设为 None 让指标按 batch 自动推断）"
                )
        if preds_np.size:
            max_pred = int(preds_np.max())
            if max_pred >= self.num_classes:
                raise ValueError(
                    f"{type(self).__name__}(num_classes={self.num_classes}) 收到越界预测 "
                    f"max(preds)={max_pred}：模型 logits 的类别数大于 num_classes。"
                    "请确认模型输出类别数与指标 num_classes 一致（或设 None 自动推断）"
                )

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批 (logits, targets) 到混淆矩阵。"""
        preds = _to_preds(logits)
        preds_np = preds.cpu().numpy()
        targets_np = targets.cpu().numpy()

        if self._fixed_num_classes:
            self._validate_fixed_class_range(preds_np, targets_np)
            if self.confusion_matrix is None:  # pragma: no cover - reset 后常态矩阵已建
                self.confusion_matrix = np.zeros(
                    (self.num_classes, self.num_classes), dtype=np.int64
                )
        else:
            required = int(max(preds_np.max(initial=0), targets_np.max(initial=0))) + 1
            self._grow_confusion_matrix(required)

        # 负标签是 ignore 约定，按历史语义过滤；上界在固定/动态路径都已保证。
        valid = (targets_np >= 0) & (targets_np < self.num_classes)
        hist = np.bincount(
            self.num_classes * targets_np[valid].astype(np.int64)
            + preds_np[valid].astype(np.int64),
            minlength=self.num_classes**2,
        ).reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += hist

    def _prf_per_class(self):
        cm = self.confusion_matrix
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(tp),
            where=(precision + recall) != 0,
        )
        return precision, recall, f1, tp, fp, fn

    def _reduce(self, per_class: np.ndarray, kind: str):
        if self.confusion_matrix is None:
            return 0.0
        if self.average == "none":
            return per_class.tolist()
        if self.average == "macro":
            return float(per_class.mean()) if per_class.size else 0.0
        if self.average == "weighted":
            weights = self.confusion_matrix.sum(axis=1).astype(np.float64)
            total = weights.sum()
            if total == 0:
                return 0.0
            return float((per_class * (weights / total)).sum())
        if self.average == "micro":
            precision, recall, f1, tp, fp, fn = self._prf_per_class()
            total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
            if kind == "precision":
                return float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
            if kind == "recall":
                return float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
            p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        raise ValueError(f"Unknown average: {self.average!r}")


@METRICS.register()
@METRICS.register(name="accuracy")
class Accuracy(BaseMetric):
    """Top-1 准确率。"""

    def __init__(self, name: str = "accuracy"):
        super().__init__(name)

    def reset(self) -> None:
        """清零正确数与总数。"""
        self.correct = 0
        self.total = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批预测的正确数。"""
        preds = _to_preds(logits)
        self.correct += int((preds == targets).sum().item())
        self.total += int(targets.numel())

    def compute(self) -> float:
        """返回准确率 correct / total。"""
        return self.correct / self.total if self.total else 0.0


@METRICS.register()
@METRICS.register(name="top_k_accuracy")
class TopKAccuracy(BaseMetric):
    """Top-K 准确率（要求输入为 (B, C) logits）。"""

    def __init__(self, k: int = 5, name: Optional[str] = None):
        self.k = k
        super().__init__(name or f"top{k}_acc")

    def reset(self) -> None:
        """清零命中数与总数。"""
        self.correct = 0
        self.total = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批 Top-K 命中数。"""
        if logits.dim() < 2:
            raise ValueError("TopKAccuracy 需要 (B, C) 形状的 logits。")
        k = min(self.k, logits.size(1))
        topk = logits.topk(k, dim=1).indices
        match = (topk == targets.unsqueeze(1)).any(dim=1)
        self.correct += int(match.sum().item())
        self.total += int(targets.numel())

    def compute(self) -> float:
        """返回 Top-K 准确率。"""
        return self.correct / self.total if self.total else 0.0


@METRICS.register()
@METRICS.register(name="precision")
class Precision(_ConfusionMatrixMetric):
    """精确率（Precision）。"""

    def __init__(
        self, num_classes: Optional[int] = None, average: str = "macro", name: str = "precision"
    ):
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self):
        """按 average 方式返回精确率。"""
        if self.confusion_matrix is None:
            return 0.0
        precision, _, _, _, _, _ = self._prf_per_class()
        return self._reduce(precision, "precision")


@METRICS.register()
@METRICS.register(name="recall")
class Recall(_ConfusionMatrixMetric):
    """召回率（Recall）。"""

    def __init__(
        self, num_classes: Optional[int] = None, average: str = "macro", name: str = "recall"
    ):
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self):
        """按 average 方式返回召回率。"""
        if self.confusion_matrix is None:
            return 0.0
        _, recall, _, _, _, _ = self._prf_per_class()
        return self._reduce(recall, "recall")


@METRICS.register()
@METRICS.register(name="f1_score")
class F1Score(_ConfusionMatrixMetric):
    """F1 分数。"""

    def __init__(self, num_classes: Optional[int] = None, average: str = "macro", name: str = "f1"):
        super().__init__(num_classes=num_classes, average=average, name=name)

    def compute(self):
        """按 average 方式返回 F1 分数。"""
        if self.confusion_matrix is None:
            return 0.0
        _, _, f1, _, _, _ = self._prf_per_class()
        return self._reduce(f1, "f1")


__all__ = ["Accuracy", "TopKAccuracy", "Precision", "Recall", "F1Score"]
