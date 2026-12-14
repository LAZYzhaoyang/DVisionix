# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 线性评估任务：冻结 backbone，仅训练线性分类头（自监督表征质量评估）。
"""线性评估任务：冻结 backbone，仅训练线性分类头（自监督表征质量评估）。"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...metrics import get_preset_metrics
from ...models.losses import CrossEntropy, compute_loss
from ..optim import build_optimizer, build_scheduler
from .base import BaseTask, _merge_legacy_hyperparams


class LinearEvalTask(BaseTask):
    """线性评估：冻结模型 backbone（eval 模式 + 不更新），仅训练任务持有的线性头。

    特征默认 L2 归一化（线性评估惯例）。``configure_optimizers`` 时按 ``backbone.num_features``
    惰性构建线性头，优化器只含线性头参数。

    默认损失 ``CrossEntropy``；默认指标与 ``ClassificationTask`` 一致，取
    ``get_preset_metrics("classification", num_classes)``（accuracy / precision /
    recall / f1）。这不是可选项：官方模板 ``configs/classification/linear_eval.yaml``
    的 ``checkpoint.monitor`` 是 ``val_accuracy``，任务若不产出该键，best.pt /
    ``best_metrics.csv`` 会静默永不产出（`BUG-036`、`DR-TRAIN-03`）。显式给出的
    ``metrics`` 覆盖默认预设。
    """

    task_type = "linear_eval"
    accepted_model_tasks = ("classification",)
    accepted_data_types = ("classification",)
    required_batch_fields = ("image", "label")

    @classmethod
    def build_transforms(cls, train: bool, image_size: int, mean=None, std=None):
        """返回线性评估的预设变换（复用 ``ClassificationTransforms``）。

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
        num_classes: int,
        feature_norm: bool = True,
        learning_rate: Optional[float] = None,
        weight_decay: Optional[float] = None,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        scheduler_cfg: Optional[Dict[str, Any]] = None,
        loss: Any = None,
        metrics: Any = None,
        **kwargs,
    ):
        super().__init__(optimizer_cfg, scheduler_cfg, loss=loss, metrics=metrics)
        self.num_classes = int(num_classes)
        self.feature_norm = bool(feature_norm)
        self.optimizer_cfg = _merge_legacy_hyperparams(
            self.optimizer_cfg, learning_rate, weight_decay
        )
        if self.loss is None:
            self.loss = CrossEntropy()
        # 默认指标必须与 ClassificationTask 一致（DR-TRAIN-03）：LinearEvalTask 的
        # monitor 键通常是 val_accuracy，没有指标就没有该键 → best 静默永不产出
        # （BUG-036）。显式 metrics（含空列表）优先，不覆盖调用方意图。
        if self.metrics is None:
            self.metrics = get_preset_metrics("classification", self.num_classes)
        self.linear: Optional[nn.Linear] = None
        #: 头尚未构建时先缓存 checkpoint 里的权重，构建后立刻套用
        self._pending_linear_state: Optional[Dict[str, torch.Tensor]] = None

    def _freeze_backbone(self, model: nn.Module) -> None:
        for p in model.backbone.parameters():
            p.requires_grad = False
        model.eval()  # 冻结 BN 统计

    def configure_optimizers(self, model: nn.Module) -> Dict[str, Any]:
        """惰性构建线性头并返回仅含线性头参数的优化器。"""
        self._freeze_backbone(model)
        in_features = getattr(model.backbone, "num_features", None)
        if in_features is None:
            raise ValueError("LinearEvalTask 需要 backbone 暴露 num_features")
        # 线性头必须与 backbone **同设备同 dtype**：模型已被 Trainer 搬到 self.device，
        # 若这里仍按默认 CPU/fp32 建头，CUDA 上会直接抛
        # "Expected all tensors to be on the same device, but found cpu and cuda:0"。
        reference = next(model.parameters(), None)
        if reference is None:
            raise ValueError("LinearEvalTask 需要模型至少有一个参数")
        self.linear = nn.Linear(
            in_features,
            self.num_classes,
            device=reference.device,
            dtype=reference.dtype if reference.dtype.is_floating_point else None,
        )
        if self._pending_linear_state is not None:
            self.linear.load_state_dict(self._pending_linear_state)
            self._pending_linear_state = None
        optimizer = build_optimizer(self.optimizer_cfg, self.linear.parameters())
        # BUG-035：透传 Trainer 写入的调度器上下文（one_cycle 总步数推导）
        context = dict(getattr(self, "scheduler_context", None) or {})
        scheduler, monitor = build_scheduler(self.scheduler_cfg, optimizer, **context)
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": monitor}

    def _features(self, model: nn.Module, image: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = model.backbone(image)
        if self.linear is not None and self.linear.weight.device != feats.device:
            # 兜底：模型被手动搬设备、或 checkpoint 恢复导致不一致时同步一次
            self.linear.to(feats.device)
        if self.feature_norm:
            feats = F.normalize(feats, dim=1)
        return feats

    def state_dict(self) -> Dict[str, Any]:
        """把线性头纳入 checkpoint（由 Trainer 的 ``task_state_dict`` 存取）。

        线性头是 Task 持有的参数，不在 ``model.state_dict()`` 内。不实现本方法时
        断点续训会**重新随机初始化**线性头，却仍然加载旧头的 Adam 动量，
        训练结果静默错误且无从察觉。
        """
        if self.linear is None:
            return {}
        return {"linear": self.linear.state_dict()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """恢复线性头权重；头尚未构建时先缓存，等 ``configure_optimizers`` 套用。"""
        weights = (state or {}).get("linear")
        if weights is None:
            return
        if self.linear is None:
            self._pending_linear_state = weights
            return
        self.linear.load_state_dict(weights)

    def training_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步训练：冻结 backbone，仅训练线性头。"""
        self._freeze_backbone(model)
        feats = self._features(model, self.to_device(batch["image"], device))
        logits = self.linear(feats)
        labels = self.to_device(batch["label"], device)
        loss, extras = compute_loss(self.loss, logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        return {"loss": loss, "acc": acc, **extras}

    def validation_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步验证：线性头评估。"""
        self._freeze_backbone(model)
        feats = self._features(model, self.to_device(batch["image"], device))
        logits = self.linear(feats)
        labels = self.to_device(batch["label"], device)
        loss, extras = compute_loss(self.loss, logits, labels)
        return {"loss": loss, "preds": logits, "targets": labels, **extras}


__all__ = ["LinearEvalTask"]
