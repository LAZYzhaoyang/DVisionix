# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分割任务组件。
"""分割任务组件。"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...metrics import get_preset_metrics
from ...models.losses import CrossEntropy, compute_loss
from .base import BaseTask, _merge_legacy_hyperparams


class SegmentationTask(BaseTask):
    """语义分割任务。

    输入：batch["image"] (B, C, H, W)、batch["mask"] (B, H, W) long。
    默认损失：CrossEntropy(ignore_index=ignore_index)；默认指标：mIoU / pixel_accuracy。

    ``exclude_background=True`` 时默认指标预设排除 0 号背景类（``__background__``），
    只对前景类聚合 mIoU / 像素准确率；默认 False 保持历史口径（``BUG-014``）。
    显式传入 ``metrics`` 时以调用方配置为准，本参数不再生效。
    """

    task_type = "segmentation"
    accepted_model_tasks = ("segmentation",)
    accepted_data_types = ("segmentation",)
    required_batch_fields = ("image", "mask")

    @classmethod
    def build_transforms(cls, train: bool, image_size: int, mean=None, std=None):
        """返回分割任务的预设变换（``SegmentationTransforms``）。

        ``mean`` / ``std`` 为配置 ``data.mean/std`` 解析后的归一化参数；``None``
        时回退 ImageNet 默认值（`BUG-045`）。
        """
        from ...data.transforms import SegmentationTransforms, resolve_normalization

        resolved_mean, resolved_std = resolve_normalization(mean, std)
        return SegmentationTransforms(
            train=train, image_size=image_size, mean=resolved_mean, std=resolved_std
        )

    def __init__(
        self,
        num_classes: int,
        learning_rate: Optional[float] = None,
        weight_decay: Optional[float] = None,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        scheduler_cfg: Optional[Dict[str, Any]] = None,
        loss: Any = None,
        metrics: Any = None,
        ignore_index: int = 255,
        exclude_background: bool = False,
    ):
        super().__init__(optimizer_cfg, scheduler_cfg, loss=loss, metrics=metrics)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.exclude_background = exclude_background
        self.optimizer_cfg = _merge_legacy_hyperparams(
            self.optimizer_cfg, learning_rate, weight_decay
        )
        if self.loss is None:
            self.loss = CrossEntropy(ignore_index=ignore_index)
        if self.metrics is None:
            self.metrics = get_preset_metrics(
                "segmentation",
                num_classes,
                ignore_index=ignore_index,
                exclude_background=exclude_background,
            )

    def training_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步训练：分割损失。"""
        images = self.to_device(batch["image"], device)
        masks = self.to_device(batch["mask"], device)
        logits = model(images)
        loss, extras = compute_loss(self.loss, logits, masks)
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            valid = masks != self.ignore_index
            acc = (
                (preds[valid] == masks[valid]).float().mean()
                if valid.sum() > 0
                else torch.tensor(0.0, device=device)
            )
        return {"loss": loss, "acc": acc, **extras}

    def validation_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步验证：分割指标更新。"""
        images = self.to_device(batch["image"], device)
        masks = self.to_device(batch["mask"], device)
        with torch.no_grad():
            logits = model(images)
            loss, extras = compute_loss(self.loss, logits, masks)
        return {"loss": loss, "preds": logits, "targets": masks, **extras}


__all__ = ["SegmentationTask"]
