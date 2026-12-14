# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 多标签分类任务（MultiLabelTask）。
"""多标签分类任务（MultiLabelTask）。"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...errors import ConfigError
from ...metrics import (
    MultiLabelAccuracy,
    MultiLabelAveragePrecision,
    MultiLabelF1Score,
    MultiLabelMetrics,
    MultiLabelPrecision,
    MultiLabelRecall,
    get_preset_metrics,
)
from ...models.losses import BinaryCrossEntropy, compute_loss
from .base import BaseTask, _merge_legacy_hyperparams

#: 多标签任务可接受的指标类（新增多标签指标时同步登记）
_MULTILABEL_METRIC_TYPES = (
    MultiLabelAccuracy,
    MultiLabelPrecision,
    MultiLabelRecall,
    MultiLabelF1Score,
    MultiLabelAveragePrecision,
    MultiLabelMetrics,
)

#: 错误提示中列出的可用多标签指标（注册名 + 类名）
_MULTILABEL_METRIC_HINT = (
    "multi_label_accuracy / multi_label_precision / multi_label_recall / "
    "multi_label_f1 / multi_label_map（类名 MultiLabelAccuracy / MultiLabelPrecision / "
    "MultiLabelRecall / MultiLabelF1Score / MultiLabelAveragePrecision；"
    "或预设 multi_label_metrics / get_preset_metrics('multi_label', num_classes=...)）"
)


class MultiLabelTask(BaseTask):
    """多标签分类任务：模型输出逐标签 logits，配合 BCEWithLogits 损失。

    输入：batch["image"] (B, C, H, W)、batch["label"] (B, K) 0/1 张量。

    指标（``BUG-041``）：未显式配置 ``metrics`` 时默认使用多标签专用预设
    （``get_preset_metrics("multi_label", num_classes)``：exact-match accuracy / macro
    precision / recall / f1 / mAP）；显式配置单标签分类指标（accuracy / precision /
    f1_score / top_k_accuracy / classification_metrics 等基于 argmax 或单标签混淆矩阵
    的内置指标）会在**构建期**抛 ``ConfigError`` 并列出可用多标签指标，避免把多热
    targets 错算或抛 IndexError。自定义指标只要继承 ``BaseMetric`` 并实现
    ``update(logits, targets)`` 接收 (B, K) 多热 targets 即可通过校验。
    """

    task_type = "multi_label"
    accepted_model_tasks = ("classification",)
    accepted_data_types = ("multi_label",)
    required_batch_fields = ("image", "label")

    @classmethod
    def build_transforms(cls, train: bool, image_size: int, mean=None, std=None):
        """返回多标签任务的预设变换（复用 ``ClassificationTransforms``）。

        ``mean`` / ``std`` 为配置 ``data.mean/std`` 解析后的归一化参数；``None``
        时回退 ImageNet 默认值（`BUG-045`）。
        """
        from ...data.transforms import ClassificationTransforms, resolve_normalization

        resolved_mean, resolved_std = resolve_normalization(mean, std)
        return ClassificationTransforms(
            train=train, image_size=image_size, mean=resolved_mean, std=resolved_std
        )

    def __init__(
        self,
        num_classes: Optional[int] = None,
        learning_rate: Optional[float] = None,
        weight_decay: Optional[float] = None,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        scheduler_cfg: Optional[Dict[str, Any]] = None,
        loss: Any = None,
        metrics: Any = None,
    ):
        super().__init__(optimizer_cfg, scheduler_cfg, loss=loss, metrics=metrics)
        self.num_classes = num_classes
        self.optimizer_cfg = _merge_legacy_hyperparams(
            self.optimizer_cfg, learning_rate, weight_decay
        )
        if self.loss is None:
            self.loss = BinaryCrossEntropy()
        if self.metrics is None:
            self.metrics = get_preset_metrics("multi_label", num_classes)
        else:
            self._validate_multilabel_metrics()

    def _validate_multilabel_metrics(self) -> None:
        """构建期拒绝不兼容的内置单标签/非多标签指标（``BUG-041``）。

        规则：``dvisionix.metrics`` 包内置指标中，只有多标签专用指标（及其预设
        ``MultiLabelMetrics``）被接受；其余内置指标（Accuracy / Precision / Recall /
        F1Score / TopKAccuracy / ClassificationMetrics / 分割、检测、全景指标等）
        直接抛 ``ConfigError`` 并列出可用多标签指标。用户自定义指标（模块不在
        ``dvisionix.metrics`` 下）放行，由调用方保证兼容 (B, K) 多热 targets。
        """
        if self.metrics is None:
            return
        rejected = []
        for metric in self.metrics:
            if isinstance(metric, _MULTILABEL_METRIC_TYPES):
                continue
            if type(metric).__module__.startswith("dvisionix.metrics"):
                rejected.append(metric)
        if not rejected:
            return
        names = [
            f"{type(m).__name__}(name={getattr(m, 'name', type(m).__name__)!r})" for m in rejected
        ]
        raise ConfigError(
            f"MultiLabelTask 不支持非多标签指标 {names}：多标签 targets 是 (B, K) 多热矩阵，"
            "基于 argmax 或单标签混淆矩阵的指标会广播错算或抛 IndexError",
            hint=f"请改用多标签专用指标：{_MULTILABEL_METRIC_HINT}；"
            "不写 metrics（或写 null）即使用多标签默认预设；"
            "自定义多标签指标请继承 BaseMetric 并实现 update(logits, targets) 接收 (B, K) 多热 targets",
        )

    def training_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步训练：多标签 BCE 损失。"""
        images = self.to_device(batch["image"], device)
        labels = self.to_device(batch["label"], device).float()
        logits = model(images)
        loss, extras = compute_loss(self.loss, logits, labels)
        return {"loss": loss, **extras}

    def validation_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步验证：多标签指标更新。"""
        images = self.to_device(batch["image"], device)
        labels = self.to_device(batch["label"], device).float()
        with torch.no_grad():
            logits = model(images)
            loss, extras = compute_loss(self.loss, logits, labels)
        return {"loss": loss, "preds": logits, "targets": labels, **extras}

    def update_metrics(self, preds: Any, targets: Any) -> None:
        """用 (preds, targets) 更新多标签指标。"""
        if self.metrics is not None:
            self.metrics.update(preds, targets)


__all__ = ["MultiLabelTask"]
