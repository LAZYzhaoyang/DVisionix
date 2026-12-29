# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-028 回归：resume 合并 history、best_epoch 使用绝对 epoch。
"""BUG-028：``--resume`` 续训后 history/best 产物语义回归。

修复前（open）：checkpoint 不含训练历史；续训后 ``Trainer.history`` 只有续训后的行，
``_write_history_csv`` 把 ``history.csv`` 覆盖成「仅续训后行」，
``_write_best_metrics_csv`` 的 ``best_epoch`` 是续训后 history 的**相对下标**
→ 训练产物无法追溯（``DR-ART-02`` / ``DR-ART-03``）。

修复后（本文件锁定）：
- checkpoint 持久化 ``history`` / ``history_epochs``，``load_checkpoint`` 恢复到 Trainer；
- 续训结束时 ``history.csv`` 写出「前 + 后」全部行，第一行指标与 resume 前一致；
- ``best_metrics.csv`` 的 ``best_epoch`` 是 **绝对 epoch**（不是续训 session 的相对下标）；
- 旧 checkpoint（无新字段）resume 不崩溃，行为保持向后兼容。
"""

import csv
import os

import pytest
import torch
from torch.utils.data import DataLoader

from dvisionix.training import Callback, ClassificationTask, ModelCheckpoint, Trainer
from tests.fixtures.isolated_models import IsolatedSimpleCNN

NUM_CLASSES = 3
IMAGE_SIZE = 32


class _DS(torch.utils.data.Dataset):
    """确定性小数据集：8 个样本 / 4 个 batch，CPU 上秒级完成。"""

    def __init__(self, n: int = 8):
        gen = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


def _model() -> IsolatedSimpleCNN:
    return IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)


def _callbacks(work_dir: str, monitor: str = "val_loss"):
    return [
        ModelCheckpoint(
            save_dir=os.path.join(work_dir, "checkpoints"),
            monitor=monitor,
            mode="min",
            save_best_only=True,
        )
    ]


def _trainer(work_dir, max_epochs, resume_from=None, callbacks=None) -> Trainer:
    loader = DataLoader(_DS(), batch_size=2)
    return Trainer(
        ClassificationTask(num_classes=NUM_CLASSES),
        loader,
        loader,
        work_dir=work_dir,
        device="cpu",
        max_epochs=max_epochs,
        seed=0,
        log_interval=999,
        resume_from=resume_from,
        callbacks=_callbacks(work_dir) if callbacks is None else callbacks,
    )


def _read_csv(path) -> list:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class _MonitorInjector(Callback):
    """按**绝对 epoch** 向 epoch 日志注入确定性的 monitor 值。

    用于把 best epoch 精确锁定在「续训前」的历史里：修复前续训会丢掉这段历史，
    best_epoch 只能退化成续训 session 的相对下标 0。
    """

    def __init__(self, values):
        self.values = dict(values)

    def on_epoch_end(self, trainer, epoch, logs):
        if epoch in self.values:
            logs["val_synthetic"] = float(self.values[epoch])


@pytest.mark.integration
def test_resume_writes_merged_history_and_absolute_best_epoch(tmp_path):
    """DoD：训 1 epoch → 从 last.pt resume 再训 1 epoch，history 行数=前+后。"""
    work_dir = str(tmp_path)

    first = _trainer(work_dir, max_epochs=1)
    first.fit(_model())
    assert len(first.history) == 1, "第一个 session 应产出 1 行 history"
    history_before = [dict(row) for row in first.history]

    last_path = os.path.join(work_dir, "checkpoints", "last.pt")
    assert os.path.exists(last_path)
    raw = torch.load(last_path, map_location="cpu", weights_only=False)
    assert raw.get("history") == history_before, "checkpoint 未持久化训练历史（BUG-028）"
    assert raw.get("history_epochs") == [0], "checkpoint 未持久化 history 各行的绝对 epoch"

    resumed = _trainer(work_dir, max_epochs=2, resume_from=last_path)
    result = resumed.fit(_model())
    assert result["current_epoch"] == 1, "resume 后应只跑第二个 epoch"

    # 1) 内存 history = 前 + 后，且第一行指标与 resume 前逐键一致
    assert len(resumed.history) == 2, "续训后 history 只剩 session 内行（BUG-028）"
    assert resumed.history[0] == history_before[0]

    # 2) history.csv 行数 = 前 + 后，第一行指标与 resume 前一致
    rows = _read_csv(os.path.join(work_dir, "history.csv"))
    assert len(rows) == 2, f"history.csv 行数应为前+后=2，实际 {len(rows)}（BUG-028）"
    assert float(rows[0]["val_loss"]) == history_before[0]["val_loss"]

    # 3) best_metrics.csv 的 best_epoch 是绝对 epoch，并指向 history 中真实的 best 行
    values = [float(row["val_loss"]) for row in resumed.history]
    expected_best = values.index(min(values))
    best_rows = _read_csv(os.path.join(work_dir, "best_metrics.csv"))
    assert len(best_rows) == 1, "best_metrics.csv 必须是单行"
    assert int(best_rows[0]["best_epoch"]) == expected_best
    assert float(best_rows[0]["val_loss"]) == values[expected_best]


@pytest.mark.integration
def test_best_epoch_is_absolute_epoch_not_session_relative(tmp_path):
    """best 落在续训前的 history 里时，best_epoch 必须是绝对 epoch（1），不是 0。

    第一次 session 训 2 个 epoch（best 在绝对 epoch 1），再从 last.pt resume 训第 3 个
    epoch（更差）。修复前首训历史被丢弃，best_epoch 会退化成续训行的相对下标 0；
    修复后应为绝对 epoch 1 且 best 行的指标来自续训前。
    """
    work_dir = str(tmp_path)
    monitor = "val_synthetic"
    values = {0: 3.0, 1: 0.5, 2: 3.0}
    callbacks = [_MonitorInjector(values)] + _callbacks(work_dir, monitor=monitor)

    first = _trainer(work_dir, max_epochs=2, callbacks=callbacks)
    first.fit(_model())
    assert len(first.history) == 2
    assert min(row[monitor] for row in first.history) == 0.5

    last_path = os.path.join(work_dir, "checkpoints", "last.pt")
    resumed = _trainer(work_dir, max_epochs=3, resume_from=last_path, callbacks=callbacks)
    resumed.fit(_model())

    assert len(resumed.history) == 3, "续训后 history 应包含首训 2 行 + 续训 1 行"
    rows = _read_csv(os.path.join(work_dir, "history.csv"))
    assert len(rows) == 3
    best_rows = _read_csv(os.path.join(work_dir, "best_metrics.csv"))
    assert (
        int(best_rows[0]["best_epoch"]) == 1
    ), "best_epoch 必须是绝对 epoch 1，而不是续训 session 的相对下标 0（BUG-028）"
    assert float(best_rows[0][monitor]) == 0.5


@pytest.mark.integration
def test_resume_from_legacy_checkpoint_without_history_fields(tmp_path):
    """兼容性：旧 checkpoint（无 history 字段）resume 不崩溃，行为向后兼容。"""
    work_dir = str(tmp_path)

    first = _trainer(work_dir, max_epochs=1)
    first.fit(_model())
    last_path = os.path.join(work_dir, "checkpoints", "last.pt")

    raw = torch.load(last_path, map_location="cpu", weights_only=False)
    for key in ("history", "history_epochs"):
        raw.pop(key, None)
    raw["schema_version"] = 1  # 模拟 v2.0.2 之前的旧格式
    legacy_path = os.path.join(work_dir, "legacy.pt")
    torch.save(raw, legacy_path)

    resumed = _trainer(work_dir, max_epochs=2, resume_from=legacy_path)
    result = resumed.fit(_model())

    # 旧 checkpoint 没有可恢复的历史：只能写出续训 session 的行（与修复前一致）
    assert result["current_epoch"] == 1
    assert len(resumed.history) == 1
    rows = _read_csv(os.path.join(work_dir, "history.csv"))
    assert len(rows) == 1
    # 续训 session 的第一行是绝对 epoch 1，因此 best_epoch 仍应为 1 而非 0
    best_rows = _read_csv(os.path.join(work_dir, "best_metrics.csv"))
    assert int(best_rows[0]["best_epoch"]) == 1
