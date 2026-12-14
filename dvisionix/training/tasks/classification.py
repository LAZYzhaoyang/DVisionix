# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分类任务组件。
"""分类任务组件。"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...metrics import get_preset_metrics
from ...models.losses import CrossEntropy, compute_loss
from .base import BaseTask, _merge_legacy_hyperparams


class ClassificationTask(BaseTask):
    """图像分类任务。

    输入：batch["image"] (B, C, H, W)、batch["label"] (B,)。
    默认损失：CrossEntropy；默认指标：accuracy / precision / recall / f1。
    """

    task_type = "classification"
    accepted_model_tasks = ("classification",)
    accepted_data_types = ("classification",)
    required_batch_fields = ("image", "label")

    @classmethod
    def build_transforms(cls, train: bool, image_size: int, mean=None, std=None):
        """返回分类任务的预设变换（``ClassificationTransforms``）。

        ``mean`` / ``std`` 为配置 ``data.mean/std`` 解析后的归一化参数；``None``
        时回退 ImageNet 默认值（`BUG-045`：训练实际消费配置的归一化）。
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
        loss_function: Optional[nn.Module] = None,
        metrics: Any = None,
    ):
        super().__init__(optimizer_cfg, scheduler_cfg, loss=loss, metrics=metrics)
        self.num_classes = num_classes
        self.optimizer_cfg = _merge_legacy_hyperparams(
            self.optimizer_cfg, learning_rate, weight_decay
        )
        if loss_function is not None and self.loss is None:
            self.loss = loss_function
        if self.loss is None:
            self.loss = CrossEntropy()
        if self.metrics is None:
            self.metrics = get_preset_metrics("classification", num_classes)

    def training_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步训练：模型前向 + 分类损失，返回 {loss, ...}。

        **必须把 labels 一并传给模型**：ArcFace / CosFace / SphereFace / AdaFace /
        CurricularFace 等 margin 头只有在拿到 labels 时才施加角度间隔（它们内部还会
        再用 ``self.training`` 做二次判断，所以推理/验证路径不受影响）。此前只传
        images，这些头静默退化成 NormFace。
        """
        images = self.to_device(batch["image"], device)
        labels = self.to_device(batch["label"], device)
        logits = model(images, labels=labels)
        loss, extras = compute_loss(self.loss, logits, labels)
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean()
        return {"loss": loss, "acc": acc, **extras}

    def validation_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步验证：模型前向 + 指标更新，返回 {preds, targets, loss, ...}。"""
        images = self.to_device(batch["image"], device)
        labels = self.to_device(batch["label"], device)
        with torch.no_grad():
            logits = model(images)
            loss, extras = compute_loss(self.loss, logits, labels)
        return {"loss": loss, "preds": logits, "targets": labels, **extras}


__all__ = ["ClassificationTask"]
