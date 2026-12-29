# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: Task 组件化测试：配置驱动构建 / optimizer/scheduler/loss/metrics 注入。
"""Task 组件化测试：配置驱动构建 / optimizer/scheduler/loss/metrics 注入。"""

import torch
from torch.utils.data import DataLoader

from dvisionix.metrics import MetricCollection
from dvisionix.models.losses import CrossEntropy, FocalLoss
from dvisionix.training import (
    OPTIMIZERS,
    SCHEDULERS,
    ClassificationTask,
    DetectionTask,
    SegmentationTask,
    build_optimizer,
    build_scheduler,
    build_task,
)
from tests.fixtures.isolated_models import IsolatedSimpleCNN


class _TinyDS(torch.utils.data.Dataset):
    def __init__(self, n=8, num_classes=3):
        self.n, self.nc = n, num_classes

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"image": torch.randn(3, 32, 32), "label": torch.randint(0, self.nc, ())}


def test_build_task_from_config_classification():
    task = build_task(
        {
            "type": "ClassificationTask",
            "num_classes": 4,
            "optimizer_cfg": {"type": "adamw", "lr": 1e-3, "weight_decay": 0.01},
            "scheduler_cfg": {"type": "cosine", "T_max": 50},
            "loss": {"type": "focal", "gamma": 2.0},
        }
    )
    assert isinstance(task, ClassificationTask)
    assert isinstance(task.loss, FocalLoss)
    opt_cfg = task.configure_optimizers(IsolatedSimpleCNN(num_classes=4))
    assert isinstance(opt_cfg["optimizer"], torch.optim.AdamW)
    assert isinstance(opt_cfg["lr_scheduler"], torch.optim.lr_scheduler.CosineAnnealingLR)
    assert task.metrics is not None and len(task.metrics) == 4  # acc/p/r/f1


def test_build_task_from_config_detection():
    task = build_task({"type": "DetectionTask", "num_classes": 3})
    assert isinstance(task, DetectionTask)
    assert task.metrics is not None


def test_build_task_from_config_segmentation():
    task = build_task({"type": "SegmentationTask", "num_classes": 5})
    assert isinstance(task, SegmentationTask)
    assert isinstance(task.loss, CrossEntropy)
    assert task.metrics is not None and len(task.metrics) == 2  # mIoU/pixel_acc


def test_custom_metrics_injection():
    metrics = MetricCollection(
        [
            {"type": "accuracy"},
            {"type": "top_k_accuracy", "k": 2},
        ]
    )
    task = ClassificationTask(num_classes=3, metrics=metrics)
    assert task.metrics is not None and len(task.metrics) == 2


def test_optimizer_and_scheduler_registries():
    assert "adamw" in OPTIMIZERS and "sgd" in OPTIMIZERS
    assert "cosine" in SCHEDULERS and "reduce_on_plateau" in SCHEDULERS
    model = IsolatedSimpleCNN(num_classes=3)
    opt = build_optimizer({"type": "sgd", "lr": 0.1, "momentum": 0.9}, model.parameters())
    assert isinstance(opt, torch.optim.SGD)
    sched, monitor = build_scheduler({"type": "cosine", "T_max": 10}, opt)
    assert monitor is None
    sched2, monitor2 = build_scheduler({"type": "reduce_on_plateau", "monitor": "val_loss"}, opt)
    assert monitor2 == "val_loss"


def test_validation_metrics_integration():
    """Trainer 验证循环应产出任务指标（accuracy 等）。

    契约（ADR-0009）：epoch 级指标以 ``val_`` 前缀并入 history，
    与 ``val_loss`` 命名一致；不再出现裸 ``accuracy`` 列 ——
    v1.0.0 那列裸名来自 fit() 在 ``_evaluate`` 之外**重复调用**
    ``on_validation_epoch_end()``，第二次是在已 reset 的累加器上算出的全 0。
    """
    from dvisionix.training import Trainer
    from tests.fixtures.isolated_models import IsolatedSimpleCNN

    train_ds = _TinyDS(n=8, num_classes=3)
    val_ds = _TinyDS(n=6, num_classes=3)
    train_loader = DataLoader(train_ds, batch_size=2)
    val_loader = DataLoader(val_ds, batch_size=2)

    task = ClassificationTask(num_classes=3)
    trainer = Trainer(task, train_loader, val_loader, max_epochs=1, device="cpu", log_interval=999)
    result = trainer.fit(IsolatedSimpleCNN(num_classes=3))
    last_epoch = result["history"][-1]
    assert "train_loss" in last_epoch and "val_loss" in last_epoch
    assert "val_accuracy" in last_epoch  # MetricCollection 指标（带 val_ 前缀）
    assert "accuracy" not in last_epoch, "epoch 级指标不应再以裸名出现"
    assert last_epoch["val_accuracy"] > 0.0, "指标被算成 0 说明被重复计算（二次调用）"
    assert "history" in result and len(result["history"]) == 1
