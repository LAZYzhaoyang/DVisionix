# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: Task 基类（任务组件）。
"""Task 基类（任务组件）。

任务逻辑（训练步 / 验证步 / 优化器与调度器 / 损失 / 指标）完全由 Task 承载，
Trainer 只负责执行循环。自定义任务继承 ``BaseTask`` 并实现
``training_step`` / ``validation_step`` 即可；optimizer / scheduler / loss / metrics
均可配置化注入。
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, Optional

import torch
import torch.nn as nn

from ...metrics import MetricCollection
from ...models.losses import build_losses
from ...utils import move_to_device
from ..optim import build_optimizer, build_scheduler


def _unwrap_model(model: Any) -> Any:
    """剥掉 DDP / ``torch.compile`` 的包装，返回任务真正需要的模型对象。

    ``Trainer.fit`` 传给任务的是**包装后**的模型：DDP 的 ``DistributedDataParallel``
    （内层在 ``.module``）与 ``torch.compile`` 的 ``OptimizedModule``（内层在
    ``._orig_mod``）。包装层只代理前向；模型自定义方法/类属性（``decode``、
    ``needs_batch``、``task_names``、``num_classes`` 等）不会被转发，直接访问会抛
    ``AttributeError`` 或静默取到错误默认值 —— 前者让 DDP 验证步直接崩溃
    （`DR-MODEL-03` 的 decode 在 DDP 下失效，见 ``BUG-001``），后者会让需要 batch
    的检测器丢掉训练上下文。

    本工具放在 ``tasks.base`` 而不是 ``trainer``：``trainer`` 在模块级 import 了
    ``tasks``，任务反向 import trainer 会形成循环依赖。
    """
    seen: set[int] = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        inner = getattr(model, "module", None) or getattr(model, "_orig_mod", None)
        if inner is None or inner is model:
            break
        model = inner
    return model


def _merge_legacy_hyperparams(
    optimizer_cfg: Dict[str, Any],
    learning_rate: Optional[float],
    weight_decay: Optional[float],
) -> Dict[str, Any]:
    """兼容旧 API：learning_rate / weight_decay 直接写入 optimizer_cfg。"""
    cfg = dict(optimizer_cfg)
    if learning_rate is not None:
        cfg["lr"] = learning_rate
    if weight_decay is not None:
        cfg["weight_decay"] = weight_decay
    return cfg


class BaseTask(ABC):
    """所有训练任务的基类。

    Args:
        optimizer_cfg: 优化器配置，如 ``{"type": "adamw", "lr": 1e-3}``。
        scheduler_cfg: 调度器配置，如 ``{"type": "cosine", "T_max": 100}``。
        loss: 损失模块（BaseLoss / LossComposer / 配置 dict / list）。
        metrics: MetricCollection 实例或指标配置；None 时按任务取预设。

    自定义任务示例::

        class MyTask(BaseTask):
            def training_step(self, model, batch, device):
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                loss, extras = compute_loss(self.loss, model(x), y)
                return {"loss": loss, **extras}

            def validation_step(self, model, batch, device):
                with torch.no_grad():
                    x = batch["x"].to(device)
                    y = batch["y"].to(device)
                    logits = model(x)
                    loss, extras = compute_loss(self.loss, logits, y)
                return {"loss": loss, "preds": logits, "targets": y, **extras}
    """

    #: 是否对 CPU→GPU 搬运使用 non_blocking。
    #: 由 Trainer 在 fit() 里按配置写入；只有配合 ``DataLoader(pin_memory=True)``
    #: 的锁页内存才能真正与计算重叠，CPU 上无收益也无副作用。
    non_blocking: bool = False

    # ------------------------------------------------------------------
    # 任务契约（P2-2）：由 Task 声明自己需要的模型能力 / 数据类型 / batch 字段
    # ------------------------------------------------------------------
    #: 任务类型名，用于日志与错误信息（如 ``"classification"``）。
    task_type: ClassVar[str] = ""
    #: 任务可接受的模型任务能力集合；空元组表示"未声明"（自定义任务应显式声明）。
    accepted_model_tasks: ClassVar[tuple[str, ...]] = ()
    #: 任务可接受的数据集 ``data_type`` 集合（对应 ``dvx_dataset.yaml`` 的 data_type）。
    accepted_data_types: ClassVar[tuple[str, ...]] = ()
    #: 训练 batch 必须携带的字段，首个训练 batch 会据此校验一次。
    required_batch_fields: ClassVar[tuple[str, ...]] = ("image",)

    @classmethod
    def build_transforms(cls, train: bool, image_size: int, mean=None, std=None):
        """返回该任务的预设 ``TransformPipeline``；默认 ``None`` 表示不提供。

        约定：子类在**函数内部** import 变换类，避免
        ``data.transforms -> training.tasks`` 的循环依赖。

        Args:
            train: True 构建训练期增广，False 构建验证/推理期确定性变换。
            image_size: 目标图像边长（像素）。
            mean: 归一化均值（RGB 顺序）；``None`` 时用 ImageNet 默认值。
            std: 归一化标准差（RGB 顺序）；``None`` 时用 ImageNet 默认值。
        """
        return None

    def to_device(self, value: Any, device: torch.device) -> Any:
        """把 batch（或其一部分）搬到设备上，遵循 ``self.non_blocking``。"""
        return move_to_device(value, device, non_blocking=self.non_blocking)

    def __init__(
        self,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        scheduler_cfg: Optional[Dict[str, Any]] = None,
        loss: Any = None,
        metrics: Any = None,
    ) -> None:
        self.optimizer_cfg: Dict[str, Any] = (
            dict(optimizer_cfg) if optimizer_cfg else {"type": "adam", "lr": 1e-3}
        )
        self.scheduler_cfg: Dict[str, Any] = (
            dict(scheduler_cfg)
            if scheduler_cfg
            else {"type": "reduce_on_plateau", "monitor": "val_loss"}
        )
        #: 调度器构建上下文（由 ``Trainer.fit`` 在 ``configure_optimizers`` 之前写入）：
        #: ``{"epochs": int, "steps_per_epoch": int}``。``one_cycle`` 等按 optimizer step
        #: 调度的 scheduler 用它推导总步数（`BUG-035`）；直接调用
        #: ``configure_optimizers`` 且未提供上下文时需在 ``scheduler_cfg`` 显式给
        #: ``total_steps``（或 ``epochs`` + ``steps_per_epoch``）。
        self.scheduler_context: Dict[str, Any] = {}
        self.loss = build_losses(loss)
        self.metrics: Optional[MetricCollection] = None
        if metrics is not None:
            if isinstance(metrics, MetricCollection):
                self.metrics = metrics
            else:
                self.metrics = MetricCollection(metrics=metrics)
        self.reset_metrics()

    # ------------------------------------------------------------------
    # 指标
    # ------------------------------------------------------------------
    def reset_metrics(self) -> None:
        """重置任务内指标状态。"""
        if self.metrics is not None:
            self.metrics.reset()

    def update_metrics(self, preds: Any, targets: Any) -> None:
        """喂入一个 batch 的预测与目标更新指标。任务可按需覆盖。"""
        if self.metrics is not None:
            self.metrics.update(preds, targets)

    def on_validation_epoch_end(self) -> Dict[str, float]:
        """验证 epoch 结束：compute 并 reset 指标，返回指标 dict。"""
        if self.metrics is None:
            return {}
        result = self.metrics.compute()
        self.metrics.reset()
        return result

    # ------------------------------------------------------------------
    # 训练/验证步（子类必须实现）
    # ------------------------------------------------------------------
    @abstractmethod
    def training_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步训练逻辑。必须返回含 ``loss`` 的字典。"""
        raise NotImplementedError

    @abstractmethod
    def validation_step(
        self, model: nn.Module, batch: Dict[str, Any], device: torch.device
    ) -> Dict[str, Any]:
        """单步验证逻辑。建议返回 ``{"loss": ..., "preds": ..., "targets": ...}``。"""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 优化器 / 调度器（可覆盖；默认按配置构建）
    # ------------------------------------------------------------------
    def configure_optimizers(self, model: nn.Module) -> Dict[str, Any]:
        """按 ``optimizer_cfg`` / ``scheduler_cfg`` 构建优化器与调度器。

        ``scheduler_context``（若由 Trainer 写入）会透传给 ``build_scheduler``，
        供 ``one_cycle`` 推导总优化步数；自定义任务重写本方法时应保持同样透传
        （`BUG-035`）。
        """
        optimizer = build_optimizer(self.optimizer_cfg, model.parameters())
        context = dict(getattr(self, "scheduler_context", None) or {})
        scheduler, monitor = build_scheduler(self.scheduler_cfg, optimizer, **context)
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": monitor}


__all__ = ["BaseTask"]
