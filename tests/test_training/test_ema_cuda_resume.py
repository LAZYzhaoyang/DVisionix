# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: EMA + GPU + resume 端到端回归（BUG-004）。
"""EMA + GPU + 断点续训的设备一致性端到端回归（BUG-004）。

真实链路：GPU 训练时保存的 checkpoint 里，EMA 影子权重随 ``torch.save`` 写入磁盘；
续训时 ``Trainer.load_checkpoint`` 一律 ``torch.load(map_location="cpu")`` → 影子回到
CPU，而模型被搬到 CUDA。v2.0.1 的 ``EMA.on_train_begin`` 直接拿 CPU 影子与 GPU
模型张量配对，首个训练 batch 的 ``shadow.mul_().add_(value)`` 直接 device mismatch，
GPU 续训不可用。

本用例跑通「训练 1 epoch → 存盘 → resume 再训 1 epoch（2 个 batch）」：
修复前在 resume 后的首个 batch 抛 RuntimeError；修复后应正常结束并导出
设备无关的 ``ema_last.pt``（`DR-TRAIN-05`，`BUG-004`）。
"""

import os

import pytest
import torch
from torch.utils.data import DataLoader

from dvisionix.training import EMA, ClassificationTask, Trainer
from tests.fixtures.isolated_models import IsolatedSimpleCNN

_CUDA_AVAILABLE = torch.cuda.is_available()
NUM_CLASSES = 3


class _DS(torch.utils.data.Dataset):
    """确定性小数据集：4 个样本 / 2 个 batch，GPU 上秒级完成。"""

    def __init__(self, n: int = 4):
        gen = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 32, 32, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


@pytest.mark.cuda
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="需要 CUDA 设备验证 EMA+resume 设备一致性")
def test_ema_gpu_resume_runs_batches_after_cpu_checkpoint(tmp_path):
    """BUG-004：EMA + GPU + resume 后继续训练不得崩溃。"""
    device = "cuda:0"
    loader = DataLoader(_DS(), batch_size=2)
    work_dir = str(tmp_path)
    ckpt_path = os.path.join(work_dir, "last.pt")

    # 第一次训练：建立 EMA 影子并保存完整 checkpoint（含 callbacks_state_dict.EMA）
    first_ema = EMA(decay=0.9, save_final=True)
    first = Trainer(
        ClassificationTask(num_classes=NUM_CLASSES),
        loader,
        loader,
        work_dir=work_dir,
        device=device,
        max_epochs=1,
        seed=0,
        log_interval=999,
        callbacks=[first_ema],
    )
    first.fit(IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3))
    first.save_checkpoint(ckpt_path)

    # 模拟 resume 的真实加载路径：checkpoint 被 map_location="cpu" 读回，
    # 所以 EMA 影子（以及模型权重）在内存里都是 CPU 张量。
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    shadow_state = raw["callbacks_state_dict"]["EMA"]["shadow"]
    assert shadow_state, "checkpoint 未包含 EMA 影子状态"
    assert all(t.device.type == "cpu" for t in shadow_state.values())
    assert any("weight" in key for key in shadow_state)

    # 第二次训练：resume 到 GPU，跑第二个 epoch 的 2 个 batch。
    resumed_ema = EMA(decay=0.9, save_final=True)
    resumed = Trainer(
        ClassificationTask(num_classes=NUM_CLASSES),
        loader,
        loader,
        work_dir=work_dir,
        device=device,
        max_epochs=2,
        seed=0,
        log_interval=999,
        resume_from=ckpt_path,
        callbacks=[resumed_ema],
    )
    result = resumed.fit(IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3))

    # 从 epoch 0 的 checkpoint 续训 → 只跑 epoch 1（2 个 train/val batch）
    assert result["current_epoch"] == 1, "resume 后应只跑第二个 epoch"
    # 第一个 epoch 的 2 步保存在 checkpoint 里，resume 后本 epoch 再跑 2 步
    assert result["global_step"] == 4, "resume 后的 epoch 应完整跑完 2 个训练 batch"
    assert resumed_ema._pairs, "续训后 EMA 引用对应非空"
    for shadow, value in resumed_ema._pairs:
        assert shadow.device == value.device, "EMA 影子与模型张量设备必须一致"
        assert shadow.dtype == torch.float32

    # save_final 导出的产物必须是 CPU 张量（与会话设备无关）
    ema_path = os.path.join(work_dir, "ema_last.pt")
    assert os.path.exists(ema_path)
    exported = torch.load(ema_path, map_location="cpu", weights_only=True)
    assert exported and all(value.device.type == "cpu" for value in exported.values())
