# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 多标签分类专用指标（MultiLabelAccuracy / Precision / Recall / F1Score / AveragePrecision）。
"""多标签分类专用指标（每样本多热 targets）。

背景（``BUG-041``）：``MultiLabelTask`` 的 targets 是 ``(B, K)`` 多热矩阵，单标签分类
指标（``Accuracy`` / ``Precision`` / ``Recall`` / ``F1Score`` / ``TopKAccuracy``，基于
``argmax`` 或 ``(num_classes, num_classes)`` 混淆矩阵）无法消费多热 targets —— 轻则广播
错算、重则 ``IndexError`` / ``ValueError``。本模块提供多标签专用指标并注册到 ``METRICS``：

- ``MultiLabelAccuracy``（``multi_label_accuracy``）：默认 exact-match / subset accuracy
  （整样本全部标签正确），``mode="hamming"`` 为逐标签准确率；
- ``MultiLabelPrecision`` / ``MultiLabelRecall`` / ``MultiLabelF1Score``
  （``multi_label_precision`` / ``multi_label_recall`` / ``multi_label_f1``）：
  按标签累积 TP/FP/FN，支持 ``average = micro / macro / weighted / none``；
- ``MultiLabelAveragePrecision``（``multi_label_map``）：逐类 101-point 插值 AP 与宏平均
  mAP（``average="none"`` 返回逐类列表）。

输入契约：``update(logits, targets)``，两者均为 ``(B, K)`` 张量；``targets`` 是 0/1
多热标签。``from_logits=True``（默认，匹配 ``MultiLabelTask`` 的 ``BCEWithLogits`` 损失）
时用 ``sigmoid(logits)`` 得概率并按 ``>= threshold``（默认 0.5）二值化；``from_logits=False``
时输入已视为概率/分数。多标签没有 ignore 类别，所有 K 个标签平等参与统计。
"""

import math
from typing import List, Optional

import numpy as np
import torch

from ..registry import METRICS
from .base import BaseMetric

#: ``average`` 支持值（与单标签分类指标保持一致）
_AVERAGES = ("micro", "macro", "weighted", "none")


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise ValueError(f"threshold 必须是 [0, 1] 内的数值（当前为 {threshold!r}）")
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"threshold 必须在 [0, 1] 内（当前为 {threshold!r}）")
    return value


def _validate_from_logits(from_logits: bool) -> bool:
    if not isinstance(from_logits, bool):
        raise ValueError(f"from_logits 必须是布尔值（当前为 {from_logits!r}）")
    return from_logits


def _validate_num_classes(num_classes: Optional[int]) -> Optional[int]:
    if num_classes is None:
        return None
    if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
        raise ValueError(f"num_classes 必须是正整数或 None（当前为 {num_classes!r}）")
    value = int(num_classes)
    if value <= 0:
        raise ValueError(f"num_classes 必须是正整数或 None（当前为 {num_classes!r}）")
    return value


class _MultiLabelMetric(BaseMetric):
    """多标签指标基类：统一 ``(logits, targets)`` 形状校验与标签数 K 管理。

    Args:
        num_classes: 标签数 K。显式给定为固定契约（batch 的 K 不一致直接报错）；
            ``None`` 时由首个 batch 的 ``(B, K)`` 推断，此后 K 必须保持一致。
        from_logits: True（默认）表示输入是未归一化 logits（内部 sigmoid 转概率）；
            False 表示输入已是概率/分数。
        name: 指标名称。
    """

    def __init__(
        self,
        num_classes: Optional[int] = None,
        from_logits: bool = True,
        name: str = "multi_label_metric",
    ):
        self.num_classes = _validate_num_classes(num_classes)
        self.from_logits = _validate_from_logits(from_logits)
        #: num_classes=None 时由首个 batch 推断出的 K（reset 保留，与分类指标类空间语义一致）
        self._observed_classes: Optional[int] = None
        super().__init__(name)

    def _effective_num_classes(self) -> Optional[int]:
        return self.num_classes if self.num_classes is not None else self._observed_classes

    def _check_shape(self, logits: torch.Tensor, targets: torch.Tensor) -> int:
        """校验 (B, K) 多热输入并返回标签数 K；错误信息给出修复方向。"""
        if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise TypeError(
                f"{type(self).__name__} 需要 (logits, targets) 均为 torch.Tensor（当前 "
                f"{type(logits).__name__} / {type(targets).__name__}）"
            )
        if logits.dim() != 2 or targets.dim() != 2:
            raise ValueError(
                f"{type(self).__name__} 需要 (B, K) 二维输入；当前 logits={tuple(logits.shape)}，"
                f"targets={tuple(targets.shape)}。多标签 targets 是每样本 K 维 0/1 多热矩阵，"
                "不是 (B,) 单标签类别索引"
            )
        if logits.shape != targets.shape:
            raise ValueError(
                f"{type(self).__name__} 的 logits 与 targets 形状必须一致；当前 "
                f"logits={tuple(logits.shape)}，targets={tuple(targets.shape)}"
            )
        k = int(logits.shape[1])
        if k <= 0:
            raise ValueError(f"{type(self).__name__} 需要 K>=1 的多标签输出（当前 K={k}）")
        expected = self._effective_num_classes()
        if expected is None:
            self._observed_classes = k
        elif k != expected:
            raise ValueError(
                f"{type(self).__name__} 收到的多标签维度 K={k} 与"
                f"{'固定的 num_classes' if self.num_classes is not None else '已推断的标签数'}"
                f"={expected} 不一致；多标签 targets 形状应为 (B, K) 且评估期间 K 固定"
            )
        return k

    def _to_binary(self, logits, targets, threshold: float):
        """返回 (preds, targets_bin, K)，均为 (B, K) bool numpy 数组。"""
        k = self._check_shape(logits, targets)
        logits_f = logits.detach().float()
        probs = torch.sigmoid(logits_f) if self.from_logits else logits_f
        preds = (probs >= threshold).cpu().numpy().astype(bool)
        target_bin = (targets.detach().float() > 0.5).cpu().numpy().astype(bool)
        return preds, target_bin, k

    def _to_scores(self, logits, targets):
        """返回 (scores, targets_bin, K)，供排序类指标（AP）使用。"""
        k = self._check_shape(logits, targets)
        logits_f = logits.detach().float()
        scores = torch.sigmoid(logits_f) if self.from_logits else logits_f
        target_bin = (targets.detach().float() > 0.5).cpu().numpy().astype(bool)
        return scores.cpu().numpy(), target_bin, k


@METRICS.register()
@METRICS.register(name="multi_label_accuracy")
class MultiLabelAccuracy(_MultiLabelMetric):
    """多标签准确率。

    Args:
        num_classes: 标签数 K（None 时按首个 batch 推断）。
        threshold: 概率阈值（默认 0.5；``from_logits=True`` 时对 sigmoid 后的概率生效）。
        from_logits: 输入是否为原始 logits。
        mode: ``"exact"``（默认，别名 ``"subset"``）为 exact-match / subset accuracy
            （整样本 K 个标签全部正确才计 1）；``"hamming"`` 为逐标签准确率
            （正确标签位 / 全部标签位）。
        name: 指标名，默认 ``"ml_accuracy"``。
    """

    def __init__(
        self,
        num_classes: Optional[int] = None,
        threshold: float = 0.5,
        from_logits: bool = True,
        mode: str = "exact",
        name: Optional[str] = None,
    ):
        if mode == "subset":
            mode = "exact"
        if mode not in ("exact", "hamming"):
            raise ValueError(f"mode 只支持 'exact'/'subset'/'hamming'（当前为 {mode!r}）")
        self.threshold = _validate_threshold(threshold)
        self.mode = mode
        super().__init__(
            num_classes=num_classes, from_logits=from_logits, name=name or "ml_accuracy"
        )

    def reset(self) -> None:
        """清零正确计数与总数。"""
        self._correct_samples = 0
        self._total_samples = 0
        self._correct_labels = 0
        self._total_labels = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批多标签预测与多热目标。"""
        preds, target_bin, _ = self._to_binary(logits, targets, self.threshold)
        match = preds == target_bin
        self._correct_samples += int(match.all(axis=1).sum())
        self._total_samples += int(preds.shape[0])
        self._correct_labels += int(match.sum())
        self._total_labels += int(match.size)

    def compute(self) -> float:
        """返回 exact-match 或 hamming 准确率。"""
        if self.mode == "exact":
            return self._correct_samples / self._total_samples if self._total_samples else 0.0
        return self._correct_labels / self._total_labels if self._total_labels else 0.0


class _MultiLabelPRFMetric(_MultiLabelMetric):
    """多标签 Precision / Recall / F1Score 公共基类（逐标签累积 TP / FP / FN）。"""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        average: str = "macro",
        threshold: float = 0.5,
        from_logits: bool = True,
        name: str = "multi_label_prf",
    ):
        if average not in _AVERAGES:
            raise ValueError(
                f"Unknown average: {average!r}；可选值 {list(_AVERAGES)}（none 返回逐类列表）"
            )
        self.average = average
        self.threshold = _validate_threshold(threshold)
        super().__init__(num_classes=num_classes, from_logits=from_logits, name=name)

    def reset(self) -> None:
        """重置逐类 TP/FP/FN 计数（保留已确定的 K）。"""
        k = self._effective_num_classes()
        if k is None:
            self._tp = None
            self._fp = None
            self._fn = None
        else:
            self._tp = np.zeros(k, dtype=np.int64)
            self._fp = np.zeros(k, dtype=np.int64)
            self._fn = np.zeros(k, dtype=np.int64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批多标签预测与多热目标到逐标签 TP/FP/FN。"""
        preds, target_bin, k = self._to_binary(logits, targets, self.threshold)
        if self._tp is None:
            self._tp = np.zeros(k, dtype=np.int64)
            self._fp = np.zeros(k, dtype=np.int64)
            self._fn = np.zeros(k, dtype=np.int64)
        self._tp += (preds & target_bin).sum(axis=0, dtype=np.int64)
        self._fp += (preds & ~target_bin).sum(axis=0, dtype=np.int64)
        self._fn += (~preds & target_bin).sum(axis=0, dtype=np.int64)

    def _prf_per_class(self):
        tp = self._tp.astype(np.float64)
        fp = self._fp.astype(np.float64)
        fn = self._fn.astype(np.float64)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1_denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)
        return precision, recall, f1

    def _reduce(self, per_class: np.ndarray, kind: str):
        """按 average 归约。

        ``macro`` / ``weighted`` 只在「有预测或有 GT」的活跃标签（``TP+FP+FN>0``）上
        聚合，避免从未出现过的标签以 0 稀释均值；``none`` 返回长度 K 的逐类列表
        （未定义类为 0.0）；``micro`` 用全局 TP/FP/FN 汇总。
        """
        if self._tp is None:
            return 0.0
        tp, fp, fn = self._tp, self._fp, self._fn
        if self.average == "none":
            return per_class.tolist()
        if self.average == "micro":
            total_tp = int(tp.sum())
            total_fp = int(fp.sum())
            total_fn = int(fn.sum())
            if kind == "precision":
                denom = total_tp + total_fp
                return float(total_tp / denom) if denom > 0 else 0.0
            if kind == "recall":
                denom = total_tp + total_fn
                return float(total_tp / denom) if denom > 0 else 0.0
            denom = 2 * total_tp + total_fp + total_fn
            return float(2 * total_tp / denom) if denom > 0 else 0.0
        active = (tp + fp + fn) > 0
        if self.average == "macro":
            return float(per_class[active].mean()) if np.any(active) else 0.0
        # weighted：权重为各标签的 GT 支持数（TP+FN）
        support = (tp + fn).astype(np.float64)
        total_support = float(support.sum())
        if total_support <= 0:
            return 0.0
        return float((per_class * (support / total_support)).sum())


@METRICS.register()
@METRICS.register(name="multi_label_precision")
class MultiLabelPrecision(_MultiLabelPRFMetric):
    """多标签精确率（逐标签 TP/(TP+FP) 后按 average 归约）。"""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        average: str = "macro",
        threshold: float = 0.5,
        from_logits: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(
            num_classes=num_classes,
            average=average,
            threshold=threshold,
            from_logits=from_logits,
            name=name or "ml_precision",
        )

    def compute(self):
        """按 average 方式返回多标签精确率。"""
        if self._tp is None:
            return 0.0
        precision, _, _ = self._prf_per_class()
        return self._reduce(precision, "precision")


@METRICS.register()
@METRICS.register(name="multi_label_recall")
class MultiLabelRecall(_MultiLabelPRFMetric):
    """多标签召回率（逐标签 TP/(TP+FN) 后按 average 归约）。"""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        average: str = "macro",
        threshold: float = 0.5,
        from_logits: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(
            num_classes=num_classes,
            average=average,
            threshold=threshold,
            from_logits=from_logits,
            name=name or "ml_recall",
        )

    def compute(self):
        """按 average 方式返回多标签召回率。"""
        if self._tp is None:
            return 0.0
        _, recall, _ = self._prf_per_class()
        return self._reduce(recall, "recall")


@METRICS.register()
@METRICS.register(name="multi_label_f1")
class MultiLabelF1Score(_MultiLabelPRFMetric):
    """多标签 F1 分数（逐标签 ``2TP/(2TP+FP+FN)`` 后按 average 归约）。"""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        average: str = "macro",
        threshold: float = 0.5,
        from_logits: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(
            num_classes=num_classes,
            average=average,
            threshold=threshold,
            from_logits=from_logits,
            name=name or "ml_f1",
        )

    def compute(self):
        """按 average 方式返回多标签 F1 分数。"""
        if self._tp is None:
            return 0.0
        _, _, f1 = self._prf_per_class()
        return self._reduce(f1, "f1")


@METRICS.register()
@METRICS.register(name="multi_label_map")
class MultiLabelAveragePrecision(_MultiLabelMetric):
    """多标签逐类 Average Precision 与宏平均 mAP（101-point 插值）。

    逐类按预测分数降序累积 TP/FP，用 101 点 recall 阈值做 precision 插值后取均值；
    ``average="macro"`` 返回**有正样本 GT** 的标签 AP 均值（无正样本的标签不参与，
    与检测 mAP 只统计有 GT 的类一致）；``average="none"`` 返回长度 K 的列表，
    无正样本 GT 的标签为 ``nan``。
    """

    def __init__(
        self,
        num_classes: Optional[int] = None,
        average: str = "macro",
        from_logits: bool = True,
        recall_thresholds=None,
        name: Optional[str] = None,
    ):
        if average not in ("macro", "none"):
            raise ValueError(f"average 只支持 'macro'/'none'（当前为 {average!r}）")
        self.average = average
        if recall_thresholds is None:
            thresholds = np.linspace(0, 1.0, 101).tolist()
        else:
            thresholds = [float(v) for v in recall_thresholds]
            if not thresholds:
                raise ValueError("recall_thresholds 不能为空")
        self.recall_thresholds = thresholds
        super().__init__(num_classes=num_classes, from_logits=from_logits, name=name or "ml_map")

    def reset(self) -> None:
        """重置逐标签分数/目标缓存（保留已确定的 K）。"""
        k = self._effective_num_classes()
        if k is None:
            self._scores: Optional[List[List[float]]] = None
            self._targets: Optional[List[List[int]]] = None
        else:
            self._scores = [[] for _ in range(k)]
            self._targets = [[] for _ in range(k)]

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """累积一批多标签分数与多热目标。"""
        scores, target_bin, k = self._to_scores(logits, targets)
        if self._scores is None or self._targets is None:
            self._scores = [[] for _ in range(k)]
            self._targets = [[] for _ in range(k)]
        for c in range(k):
            self._scores[c].extend(scores[:, c].tolist())
            self._targets[c].extend(target_bin[:, c].astype(int).tolist())

    def compute(self):
        """返回宏平均 mAP 或逐类 AP 列表。"""
        k = self._effective_num_classes()
        if self._scores is None or self._targets is None or k is None:
            return 0.0
        if all(len(scores) == 0 for scores in self._scores):
            return [0.0] * k if self.average == "none" else 0.0

        per_class: List[float] = []
        for c in range(k):
            scores = np.asarray(self._scores[c], dtype=np.float64)
            labels = np.asarray(self._targets[c], dtype=bool)
            n_pos = int(labels.sum())
            if n_pos == 0:
                per_class.append(float("nan"))
                continue
            order = np.argsort(-scores, kind="stable")
            sorted_labels = labels[order]
            tp = np.cumsum(sorted_labels, dtype=np.float64)
            precision = tp / np.arange(1, len(sorted_labels) + 1, dtype=np.float64)
            recall = tp / float(n_pos)
            ap_sum = 0.0
            for r in self.recall_thresholds:
                mask = recall >= r
                ap_sum += float(precision[mask].max()) if mask.any() else 0.0
            per_class.append(ap_sum / len(self.recall_thresholds))

        if self.average == "none":
            return per_class
        valid = [ap for ap in per_class if not math.isnan(ap)]
        return float(np.mean(valid)) if valid else 0.0


__all__ = [
    "MultiLabelAccuracy",
    "MultiLabelPrecision",
    "MultiLabelRecall",
    "MultiLabelF1Score",
    "MultiLabelAveragePrecision",
]
