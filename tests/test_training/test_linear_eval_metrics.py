# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-036 回归测试：LinearEvalTask 默认 accuracy 指标 + monitor 产出 best。
"""BUG-036 回归测试：``LinearEvalTask`` 默认指标与 ``monitor=val_accuracy`` 产物。

修复前的行为（`docs/todo/bugs.md` BUG-036）：

``configs/classification/linear_eval.yaml`` 写 ``checkpoint.monitor: val_accuracy``，
但 ``LinearEvalTask`` 不给默认指标（``metrics=None``）→ epoch 日志里永远没有
``val_accuracy`` 键 → ``ModelCheckpoint`` / ``best_metrics.csv`` 静默永不产出
（违反 ``DR-TRAIN-03``：monitor 键必须真实存在）。

修复后：``LinearEvalTask`` 与 ``ClassificationTask`` 一致，``metrics=None`` 时使用
``get_preset_metrics("classification", num_classes)``（accuracy/precision/recall/f1），
因此 ``val_accuracy`` 真实存在，``best.pt`` / ``best_metrics.csv`` 正常产出。
"""

import os
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from dvisionix.models import build_model
from dvisionix.training import ClassificationTask, LinearEvalTask, Trainer
from tools import train as train_tool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NUM_CLASSES = 3


class _DS(torch.utils.data.Dataset):
    def __init__(self, n: int = 8):
        gen = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 32, 32, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"image": self.images[i], "label": self.labels[i]}


def _linear_backbone_model(num_classes: int = NUM_CLASSES):
    return build_model(
        {
            "type": "linear_classifier",
            "num_classes": num_classes,
            "backbone": {
                "type": "sequential_backbone",
                "features_only": False,
                "stages": [
                    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
                    {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
                ],
            },
            "head": {"type": "cls_head", "num_classes": num_classes},
        }
    )


# ---------------------------------------------------------------------------
# 默认指标
# ---------------------------------------------------------------------------
class TestLinearEvalDefaultMetrics:
    @pytest.mark.unit
    def test_default_metrics_include_accuracy(self):
        """``LinearEvalTask`` 必须给出包含 accuracy 的默认 MetricCollection。"""
        task = LinearEvalTask(num_classes=5)
        assert task.metrics is not None, "LinearEvalTask 缺少默认指标（BUG-036）"
        names = [metric.name for metric in task.metrics]
        assert "accuracy" in names

    @pytest.mark.unit
    def test_default_metrics_match_classification_task(self):
        """默认指标与 ClassificationTask 一致（同一套分类预设，monitor 键可复用）。"""
        linear = LinearEvalTask(num_classes=NUM_CLASSES)
        classification = ClassificationTask(num_classes=NUM_CLASSES)
        assert [m.name for m in linear.metrics] == [m.name for m in classification.metrics]
        assert [m.name for m in linear.metrics] == ["accuracy", "precision", "recall", "f1"]

    @pytest.mark.unit
    def test_explicit_metrics_override_default(self):
        """显式 metrics 仍覆盖默认预设（默认行为兼容，不叠加）。"""
        task = LinearEvalTask(num_classes=NUM_CLASSES, metrics=[{"type": "accuracy"}])
        assert [m.name for m in task.metrics] == ["accuracy"]

    @pytest.mark.integration
    def test_validation_epoch_end_produces_val_accuracy(self):
        """训练 1 epoch 后 epoch 日志必须含 ``val_accuracy``（monitor 键真实存在）。"""
        loader = DataLoader(_DS(), batch_size=4)
        task = LinearEvalTask(num_classes=NUM_CLASSES)
        trainer = Trainer(task, loader, loader, max_epochs=1, device="cpu", log_interval=999)
        history = trainer.fit(_linear_backbone_model())["history"]
        assert len(history) == 1
        assert "val_accuracy" in history[0]
        assert "val_f1" in history[0]


# ---------------------------------------------------------------------------
# 官方配置端到端：monitor=val_accuracy → best.pt / best_metrics.csv
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.slow
def test_official_linear_eval_config_produces_best_checkpoint(tmp_path, monkeypatch):
    """实跑 ``configs/classification/linear_eval.yaml`` 1 epoch：

    - ``history.csv`` 含 ``val_accuracy``；
    - ``checkpoints/best.pt`` 存在（monitor=val_accuracy 有真实键）；
    - ``best_metrics.csv`` 含 ``val_accuracy`` 列且该行**非空**。

    配置里的 ``pretrained_backbone`` 是占位路径，用 ``--cfg-options`` 置空后按
    官方配置的其余内容（模型 / 数据 / 训练 / checkpoint）完整跑通，避免复制配置漂移。
    """
    config_path = os.path.join(ROOT, "configs", "classification", "linear_eval.yaml")
    work_dir = str(tmp_path / "run")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tools/train.py",
            "--config",
            config_path,
            "--work-dir",
            work_dir,
            "--force",
            "--cfg-options",
            "model.pretrained_backbone=null",
            "training.num_epochs=1",
        ],
    )
    train_tool.main()

    histories = sorted(Path(work_dir).rglob("history.csv"))
    assert histories, "训练结束但未产出 history.csv"
    header = histories[0].read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "val_accuracy" in header

    best_metrics = sorted(Path(work_dir).rglob("best_metrics.csv"))
    assert best_metrics, "monitor=val_accuracy 但未产出 best_metrics.csv（BUG-036）"
    rows = best_metrics[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2, f"best_metrics.csv 应为表头 + 1 行，实际 {len(rows)} 行"
    columns = rows[0].split(",")
    values = rows[1].split(",")
    assert "val_accuracy" in columns
    accuracy_value = values[columns.index("val_accuracy")]
    assert accuracy_value != "", "best_metrics.csv 的 val_accuracy 为空"

    assert list(Path(work_dir).rglob("checkpoints/best.pt")), "未产出 checkpoints/best.pt"
