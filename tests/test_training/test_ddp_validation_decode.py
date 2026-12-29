# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DDP 包装模型下检测 / MaskFormer 验证步 decode 的回归测试（BUG-001）。
"""DDP 包装模型下检测 / MaskFormer 验证步 decode 的回归测试（BUG-001）。

``Trainer.fit`` 传给任务的是包装后的模型（DDP 的 ``DistributedDataParallel``，
``torch.compile`` 的 ``OptimizedModule``）。包装层只代理前向，**不转发**
``decode`` 这类模型自定义方法 —— 于是 ``DetectionTask.validation_step`` /
``MaskFormerTask.validation_step`` 里的 ``model.decode(...)`` 在 DDP 下抛
``AttributeError``，检测 / MaskFormer 的多卡训练在第一个验证 epoch 直接崩溃。

本文件两层防护（对应用 ``DR-MODEL-03`` / ``DR-TRAIN-14`` 的验收要求）：

1. 单元测试：用带 ``.module`` 的**假包装**（无需真 DDP）传入 ``validation_step``，
   断言不抛错、且 decode 确实作用在**未包装**的真实模型上；
2. CPU gloo 双进程用例：真实 ``DistributedDataParallel`` 包装 + ``validation_step``，
   断言检测与 MaskFormer 两条验证路径都不抛异常（单卡不触发，必须多进程回归）。
"""

import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dvisionix.models import build_model
from dvisionix.training import DetectionTask, MaskFormerTask
from tests.fixtures.isolated_models import IsolatedGridDetectionModel

WORLD_SIZE = 2
NUM_CLASSES = 3

#: MaskFormer 用的轻量骨干（与 tests/test_models/test_v08_phase_b.py 同款配置）。
_BACKBONE = {
    "type": "sequential_backbone",
    "stages": [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
    ],
    "features_only": True,
}


class _DDPFakeWrapper(torch.nn.Module):
    """最小包装：模拟 DDP / compile 只代理前向、不转发自定义方法的语义。"""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def _detection_batch(num_classes: int = NUM_CLASSES, image_size: int = 64, bs: int = 2):
    """构造检测 batch（像素 xyxy 框 + 类别）；与 test_detection.py 的约定一致。"""
    samples = [
        {
            "image": torch.randn(3, image_size, image_size),
            "boxes": torch.tensor([[5.0, 5.0, 25.0, 25.0], [30.0, 30.0, 50.0, 50.0]]),
            "labels": torch.tensor([i % num_classes, (i + 1) % num_classes]),
        }
        for i in range(bs)
    ]
    return {
        "image": torch.stack([s["image"] for s in samples]),
        "boxes": [s["boxes"] for s in samples],
        "labels": [s["labels"] for s in samples],
    }


def _maskformer_batch(num_classes: int = NUM_CLASSES, image_size: int = 64, bs: int = 2):
    """构造 MaskFormer 验证 batch（语义 mask 退化路径）。"""
    return {
        "image": torch.randn(bs, 3, image_size, image_size),
        "mask": torch.randint(0, num_classes, (bs, image_size, image_size)),
    }


def _maskformer_model(num_classes: int = NUM_CLASSES):
    """构建 MaskFormerHead full 模式的轻量分割模型（output 为 dict + decode）。"""
    return build_model(
        {
            "type": "segmentation_model",
            "num_classes": num_classes,
            "backbone": _BACKBONE,
            "head": {
                "type": "maskformer_head",
                "num_classes": num_classes,
                "d_model": 32,
                "num_queries": 8,
                "output_mode": "full",
            },
        }
    )


class _DecodeTrackingMixin:
    """统计真实模型 ``decode`` 被调用次数的 mixin（断言没被包装层挡掉）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decode_calls = 0

    def decode(self, *args, **kwargs):
        self.decode_calls += 1
        return super().decode(*args, **kwargs)


class _TrackingDetectionModel(_DecodeTrackingMixin, IsolatedGridDetectionModel):
    """带 decode 计数的检测模型。"""


# ---------------------------------------------------------------------------
# 单元测试：假包装（无需真 DDP）
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_detection_validation_step_uses_unwrapped_decode():
    """检测验证步必须剥掉包装再 decode，而不是对包装层直接取属性。"""
    model = _TrackingDetectionModel(num_classes=NUM_CLASSES)
    task = DetectionTask(num_classes=NUM_CLASSES)

    # 双层包装（compile 套 DDP）也要能一路剥到真实模型
    wrapped = _DDPFakeWrapper(_DDPFakeWrapper(model))
    out = task.validation_step(wrapped, _detection_batch(), torch.device("cpu"))

    assert model.decode_calls == 1, "decode 应只作用在未包装的真实模型上"
    assert isinstance(out["preds"], tuple) and len(out["preds"]) == 3
    assert len(out["preds"][0]) == 2, "每张图都应有 decode 结果"
    assert len(out["targets"][0]) == 2


@pytest.mark.unit
def test_maskformer_validation_step_uses_unwrapped_decode():
    """MaskFormer 验证步必须剥掉包装再 decode。"""
    model = _maskformer_model()
    calls = []
    original_decode = model.decode

    def _tracked_decode(*args, **kwargs):
        calls.append(1)
        return original_decode(*args, **kwargs)

    model.decode = _tracked_decode
    task = MaskFormerTask(num_classes=NUM_CLASSES)
    out = task.validation_step(_DDPFakeWrapper(model), _maskformer_batch(), torch.device("cpu"))

    assert calls, "decode 应只作用在未包装的真实模型上"
    assert isinstance(out["preds"], tuple) and len(out["preds"]) == 3
    assert len(out["preds"][0]) == 2
    assert len(out["targets"][0]) == 2


@pytest.mark.unit
def test_detection_training_step_reads_needs_batch_from_unwrapped_model():
    """needs_batch 是类属性，包装层不转发；训练步必须从真实模型读取。

    否则 DINO 这类去噪检测器在 DDP 下会静默丢掉 batch 上下文（前向退化为无 GT）。
    """

    class _NeedsBatchModel(IsolatedGridDetectionModel):
        needs_batch = True

        def __init__(self):
            super().__init__(num_classes=NUM_CLASSES)
            self.seen_batch = None

        def forward(self, x, batch=None, **kwargs):
            self.seen_batch = batch
            return super().forward(x)

    model = _NeedsBatchModel()
    task = DetectionTask(num_classes=NUM_CLASSES)
    # 与真实训练循环一致：batch 里的张量已在 device 上（这里就是 CPU）
    task.training_step(_DDPFakeWrapper(model), _detection_batch(), torch.device("cpu"))

    assert model.seen_batch is not None, "needs_batch 模型在包装后必须仍收到 batch"


# ---------------------------------------------------------------------------
# CPU gloo 双进程：真实 DistributedDataParallel
# ---------------------------------------------------------------------------
def _distributed_environment_usable() -> tuple:
    """预检子进程能否加载 torch 分布式后端（与 test_ddp_cpu.py 同款探测）。"""
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception as exc:  # pragma: no cover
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


def _gloo_worker(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程：用真实 DDP 包装模型，跑检测 / MaskFormer 的验证步。"""
    try:
        from tests.fixtures.isolated_models import (
            register_isolated_models,
            unregister_isolated_models,
        )

        register_isolated_models()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        torch.manual_seed(0)
        device = torch.device("cpu")

        det_model = torch.nn.parallel.DistributedDataParallel(
            IsolatedGridDetectionModel(num_classes=NUM_CLASSES)
        )
        det_out = DetectionTask(num_classes=NUM_CLASSES).validation_step(
            det_model, _detection_batch(), device
        )
        assert isinstance(det_out["preds"], tuple) and len(det_out["preds"]) == 3
        assert len(det_out["preds"][0]) == 2

        seg_model = torch.nn.parallel.DistributedDataParallel(_maskformer_model())
        seg_out = MaskFormerTask(num_classes=NUM_CLASSES).validation_step(
            seg_model, _maskformer_batch(), device
        )
        assert isinstance(seg_out["preds"], tuple) and len(seg_out["preds"]) == 3
        assert len(seg_out["preds"][0]) == 2

        if rank == 0:
            queue.put({"ok": True})
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        unregister_isolated_models()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def gloo_ready():
    """确保本环境能真正跑起 CPU gloo 子进程，否则给出明确原因后跳过。"""
    ok, reason = _distributed_environment_usable()
    if not ok:
        pytest.skip(reason)


def _run_two_processes() -> dict:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(_gloo_worker, args=(WORLD_SIZE, port, queue), nprocs=WORLD_SIZE, join=True)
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


@pytest.mark.ddp
def test_distributed_validation_step_decodes_wrapped_models(gloo_ready):
    """真实 DDP 下检测 / MaskFormer 验证步不抛 AttributeError。"""
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")
    result = _run_two_processes()
    assert result["ok"]
