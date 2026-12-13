# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-024 回归：Mask2Former 在 CPU gloo 2-rank DDP 下训 2 epoch 不报未使用参数。
"""BUG-024 回归：Mask2Former 在 CPU gloo 2-rank DDP 下训练 2 epoch。

历史缺陷：head 只消费 PixelDecoder 最细层，其余层参数没有梯度。单卡训练只是白算
参数；多卡 DDP 在默认 ``find_unused_parameters=False`` 下第二个迭代直接抛
「Expected to have finished reduction ... unused parameters」中断（单卡永远测不出来）。

本文件用 CPU + gloo 起两个进程（无需 GPU，CI 可长期运行），真实走
``Trainer(strategy="ddp")`` + ``MaskFormerTask`` 训练 2 个 epoch，断言：

1. 不抛 unused-parameters 错误，训练正常结束；
2. 每个 epoch 的 ``train_loss`` 有限；
3. 训练过程中**每一个模型参数**都拿到过梯度（反向证明没有死参数）。
"""

import math
import os
import socket
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp

from dvisionix.training import MaskFormerTask, Trainer

pytestmark = pytest.mark.ddp

WORLD_SIZE = 2
NUM_SAMPLES = 8
BATCH_SIZE = 2
NUM_CLASSES = 3
IMAGE_SIZE = 64

#: 三层小骨干：stride 2 + 2 + 2 → 64x64 输入得到 32/16/8 三档特征。
_BACKBONE = {
    "type": "sequential_backbone",
    "stages": [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
    ],
    "features_only": True,
}


def _build_model():
    """轻量 Mask2Former full 模式分割模型（输出 dict，供 MaskFormerTask 消费）。"""
    from dvisionix.models import build_model

    return build_model(
        {
            "type": "segmentation_model",
            "num_classes": NUM_CLASSES,
            "backbone": dict(_BACKBONE),
            "head": {
                "type": "mask2former_head",
                "num_classes": NUM_CLASSES,
                "d_model": 16,
                "num_queries": 4,
                "num_decoder_layers": 2,
                "num_heads": 2,
                "dropout": 0.0,
            },
        }
    )


class _FixedSegDataset(torch.utils.data.Dataset):
    """确定性分割数据集：每张图一个纯色类别掩码，loss 可复现。"""

    def __init__(self, n: int = NUM_SAMPLES, image_size: int = IMAGE_SIZE):
        generator = torch.Generator().manual_seed(1234)
        self.images = torch.randn(n, 3, image_size, image_size, generator=generator)
        self.masks = torch.stack(
            [
                torch.full((image_size, image_size), index % NUM_CLASSES, dtype=torch.long)
                for index in range(n)
            ]
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index):
        return {"image": self.images[index], "mask": self.masks[index]}


def _distributed_environment_usable() -> tuple:
    """预检：新的 Python 进程能否加载 torch 及其分布式后端（否则 skip 并给原因）。"""
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=180
        )
    except Exception as exc:  # pragma: no cover - 子进程启动失败
        return False, f"探测进程启动失败: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit {proc.returncode}"
        return False, f"子进程无法加载 torch 分布式后端: {tail}"
    return True, ""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程：真实 DDP 包装 + MaskFormerTask 训练 2 epoch，回传 loss/梯度覆盖。"""
    hooks = []
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        torch.manual_seed(0)
        model = _build_model()

        # 逐个参数登记反向 hook：记录训练过程中哪些参数真正拿到过梯度。
        # 死参数（BUG-024）永远不会出现在 used 里。
        used = set()
        for name, param in model.named_parameters():
            hooks.append(param.register_hook(lambda grad, _name=name: used.add(_name)))

        loader = torch.utils.data.DataLoader(
            _FixedSegDataset(), batch_size=BATCH_SIZE, shuffle=False
        )
        task = MaskFormerTask(num_classes=NUM_CLASSES)
        trainer = Trainer(
            task,
            loader,
            None,  # 无验证集：本用例只验证训练路径，避免 mask mAP 引入无关开销
            max_epochs=2,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
        )
        assert trainer.is_distributed and trainer.world_size == world_size
        result = trainer.fit(model)

        history = result["history"]
        assert len(history) == 2, f"应训练 2 个 epoch，实际 history={len(history)}"

        unused = sorted(set(dict(model.named_parameters())) - used)
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "train_loss": [float(epoch["train_loss"]) for epoch in history],
                "unused_params": unused,
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        for hook in hooks:
            hook.remove()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def gloo_ready():
    """确保本环境能真正跑起 CPU gloo 子进程，否则给出明确原因后跳过。"""
    ok, reason = _distributed_environment_usable()
    if not ok:
        pytest.skip(reason)


def _run_two_processes() -> dict:
    """启动两个 gloo 进程，取回 rank0 的结果。"""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(_worker, args=(WORLD_SIZE, port, queue), nprocs=WORLD_SIZE, join=True)
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传任何结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    assert not queue.empty(), "子进程未回传结果（疑似死锁）"
    result = queue.get()
    assert result["ok"], f"子进程失败：{result.get('error')}\n{result.get('tb', '')}"
    return result


def test_ddp_mask2former_trains_two_epochs_without_unused_parameters(gloo_ready):
    """BUG-024 验收：2-rank DDP 训练 2 epoch 不报 unused parameters，且 loss 有限。

    修复前会在第二个训练迭代抛「Expected to have finished reduction in the prior
    iteration ... unused parameters」；修复后训练正常完成，所有参数都有梯度。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    result = _run_two_processes()
    assert result["unused_params"] == [], (
        "DDP 训练中有参数从未拿到梯度（会是死参数，"
        f"find_unused_parameters=False 下会中断）：{result['unused_params']}"
    )
    assert result["train_loss"], "没有采集到 train_loss"
    for epoch, loss in enumerate(result["train_loss"]):
        assert math.isfinite(loss), f"epoch {epoch} 的 train_loss 非有限：{loss}"
