# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-034 回归：EMA 仅在 optimizer step 后更新（适配梯度累积）。
"""BUG-034 回归：EMA 只在真正发生 optimizer step 后更新（适配梯度累积）。

修复前：``EMA.on_batch_end`` 在**每个训练 micro-batch** 更新影子权重。配合
``accumulate_grad_batches=2`` 时，一个优化步包含 2 个 micro-batch → 影子被更新 2 次，
等效衰减变成 ``decay^2``，EMA 窗口随累积配置漂移。

修复后：``Trainer`` 在每个训练 batch 暴露 ``optimizer_stepped``（窗口内 False、
窗口末/尾窗真正 ``optimizer.step()`` 后 True），EMA 只在 True 时更新：
- ``accumulate_grad_batches=1``：每 batch 一步，行为与修复前一致；
- 累积窗口内的 micro-batch 不更新；尾窗不足 accum 也在最后一个 batch 更新一次；
- 更新次数 == optimizer step 数 == ``trainer.global_step`` 增量；验证不更新 EMA。
"""

import os
import socket
import subprocess
import sys

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from dvisionix.training import EMA, ClassificationTask, Trainer
from tests.fixtures.isolated_models import IsolatedSimpleCNN

NUM_CLASSES = 3
IMAGE_SIZE = 32
BATCH_SIZE = 2
NUM_SAMPLES = 10  # 5 个训练 batch / epoch：5 = 2+2+1（accum=2 时 3 个优化步）
NUM_VAL_SAMPLES = 4
DECAY = 0.9
_COSINE_CFG = {"type": "cosine", "T_max": 100}


class _DS(Dataset):
    """确定性小数据集（分类），避免数据随机性干扰 EMA 计数断言。"""

    def __init__(self, n: int, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


def _task() -> ClassificationTask:
    return ClassificationTask(
        num_classes=NUM_CLASSES,
        optimizer_cfg={"type": "adam", "lr": 1e-2},
        scheduler_cfg=dict(_COSINE_CFG),
    )


class _TrackingEMA(EMA):
    """记录 EMA 在每个 train batch 后是否真正更新、以及与参考公式对拍所需的状态。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.shadow_updates = 0
        self.stepped_flags = []
        self.batch_params = []
        self.initial_shadow = {}
        self._last_shadow = {}

    def on_train_begin(self, trainer):
        super().on_train_begin(trainer)
        self.initial_shadow = {k: v.detach().clone() for k, v in self.shadow.items()}
        self._last_shadow = {k: v.detach().clone() for k, v in self.shadow.items()}

    def on_batch_end(self, trainer, batch_idx, logs, mode, batch=None):
        super().on_batch_end(trainer, batch_idx, logs, mode, batch)
        if mode != "train":
            return
        stepped = bool(getattr(trainer, "optimizer_stepped", True))
        self.stepped_flags.append(stepped)
        changed = any(
            not torch.equal(self.shadow[key], self._last_shadow[key]) for key in self.shadow
        )
        if changed:
            self.shadow_updates += 1
        self._last_shadow = {k: v.detach().clone() for k, v in self.shadow.items()}
        state = trainer.model.state_dict()
        self.batch_params.append({key: state[key].detach().clone().float() for key in self.shadow})


def _expected_steps(total_batches: int, accum: int) -> int:
    return (total_batches + accum - 1) // accum


def _expected_stepped_flags(total_batches: int, accum: int) -> list:
    return [((idx + 1) % accum == 0 or (idx + 1) == total_batches) for idx in range(total_batches)]


def _reference_shadow(ema: _TrackingEMA, decay: float) -> dict:
    """按「只有 optimizer step 后才更新」的参考公式重放影子权重。"""
    expected = {key: value.clone() for key, value in ema.initial_shadow.items()}
    weight = 1.0 - decay
    for stepped, params in zip(ema.stepped_flags, ema.batch_params):
        if not stepped:
            continue
        for key in expected:
            expected[key] = decay * expected[key] + weight * params[key]
    return expected


@pytest.mark.unit
def test_ema_updates_only_when_optimizer_stepped_flag_is_true():
    """EMA 钩子契约：``optimizer_stepped`` 为 False 时不更新；缺属性时保持旧行为。"""
    model = torch.nn.Linear(4, 4)
    ema = EMA(decay=DECAY, swap_for_validation=False)

    class _FakeTrainer:
        def __init__(self, model, stepped=True):
            self.model = model
            self.current_epoch = 0
            self.work_dir = None
            self.optimizer_stepped = stepped

    trainer = _FakeTrainer(model, stepped=False)
    ema.on_train_begin(trainer)
    saved = {k: v.clone() for k, v in ema.shadow.items()}

    with torch.no_grad():
        model.weight.add_(2.0)
    ema.on_batch_end(trainer, 0, {}, "train")  # 累积窗口内：不更新
    for key, value in saved.items():
        assert torch.equal(ema.shadow[key], value), f"{key} 在非 optimizer step 的 batch 被更新"

    trainer.optimizer_stepped = True
    ema.on_batch_end(trainer, 1, {}, "train")  # 窗口末：更新一次
    assert any(not torch.equal(ema.shadow[key], saved[key]) for key in saved)

    # 兼容无 optimizer_stepped 属性的旧 Trainer / 测试替身：默认按每 batch 更新
    class _LegacyTrainer:
        def __init__(self, model):
            self.model = model
            self.current_epoch = 0
            self.work_dir = None

    legacy = EMA(decay=DECAY, swap_for_validation=False)
    legacy_trainer = _LegacyTrainer(model)
    legacy.on_train_begin(legacy_trainer)
    legacy_before = {k: v.clone() for k, v in legacy.shadow.items()}
    with torch.no_grad():
        model.weight.add_(1.0)
    legacy.on_batch_end(legacy_trainer, 0, {}, "train")
    assert any(not torch.equal(legacy.shadow[k], legacy_before[k]) for k in legacy_before)


@pytest.mark.integration
@pytest.mark.parametrize("accum", [1, 2, 3, 5])
def test_ema_update_count_equals_optimizer_steps(tmp_path, accum):
    """DoD：accum=2 等配置下 EMA 更新次数 == optimizer step 数（不是 micro-batch 数）。"""
    train_loader = DataLoader(_DS(NUM_SAMPLES), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(_DS(NUM_VAL_SAMPLES, seed=1), batch_size=BATCH_SIZE, shuffle=False)
    total_batches = len(train_loader)
    expected_steps = _expected_steps(total_batches, accum)

    ema = _TrackingEMA(decay=DECAY, swap_for_validation=False)
    model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
    trainer = Trainer(
        _task(),
        train_loader,
        val_loader,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        accumulate_grad_batches=accum,
        work_dir=str(tmp_path),
        callbacks=[ema],
    )
    trainer.fit(model)

    # 1) 优化步数 = ceil(batches / accum)（尾窗不足也触发一次 step）
    assert total_batches == 5
    assert trainer.global_step == expected_steps
    # 2) optimizer_stepped 标记只在窗口末/尾窗为 True
    assert ema.stepped_flags == _expected_stepped_flags(total_batches, accum)
    # 3) EMA 影子只在 True 的 batch 真正变化：更新次数 == optimizer step 数
    assert ema.shadow_updates == expected_steps, (
        f"accum={accum}：EMA 更新 {ema.shadow_updates} 次，期望 {expected_steps} 次"
        f"（修复前会按 micro-batch 更新 {total_batches} 次，等效 decay^{accum}）"
    )
    # 4) 影子值等于「每个优化步更新一次」的参考公式（不是 decay^accum）
    reference = _reference_shadow(ema, DECAY)
    for key, expected in reference.items():
        assert torch.allclose(
            ema.shadow[key], expected, atol=1e-5, rtol=1e-5
        ), f"accum={accum}：{key} 的影子值不符合每优化步一次的参考公式"

    # 5) 验证不更新 EMA：独立 validate() 后影子与更新计数不变
    before = {k: v.clone() for k, v in ema.shadow.items()}
    updates_before = ema.shadow_updates
    trainer.validate(model)
    assert ema.shadow_updates == updates_before, "验证 batch 不应更新 EMA"
    for key, value in before.items():
        assert torch.equal(ema.shadow[key], value), f"验证后 {key} 的影子被改变"


@pytest.mark.integration
def test_accum_1_ema_matches_per_step_reference(tmp_path):
    """回归：无梯度累积时每 batch 一步，EMA 更新次数与逐 batch 参考公式一致。"""
    train_loader = DataLoader(_DS(NUM_SAMPLES), batch_size=BATCH_SIZE, shuffle=False)
    ema = _TrackingEMA(decay=0.99, swap_for_validation=False)
    trainer = Trainer(
        _task(),
        train_loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        accumulate_grad_batches=1,
        work_dir=str(tmp_path),
        callbacks=[ema],
    )
    trainer.fit(IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3))

    assert trainer.global_step == len(train_loader) == 5
    assert ema.stepped_flags == [True] * 5
    assert ema.shadow_updates == 5
    reference = _reference_shadow(ema, 0.99)
    for key, expected in reference.items():
        assert torch.allclose(ema.shadow[key], expected, atol=1e-5, rtol=1e-5), key


# ---------------------------------------------------------------------------
# CPU gloo 2 rank：DDP + 梯度累积下 EMA 仍在优化步后更新且各 rank 一致
# ---------------------------------------------------------------------------
WORLD_SIZE = 2
DDP_NUM_SAMPLES = 16
DDP_BATCH_SIZE = 2  # 每 rank 8 样本 → 4 batch；accum=2 → 2 个优化步
DDP_ACCUM = 2


class _DDPDS(Dataset):
    def __init__(self, n: int = DDP_NUM_SAMPLES):
        gen = torch.Generator().manual_seed(11)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


def _ddp_environment_usable() -> bool:
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=180
        )
    except Exception:  # pragma: no cover
        return False
    return proc.returncode == 0


@pytest.fixture(scope="module")
def gloo_ready():
    if not _ddp_environment_usable():
        pytest.skip("当前环境无法启动 torch gloo 子进程，跳过 DDP EMA 累积用例")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, queue) -> None:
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
        import torch.distributed as dist

        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        torch.manual_seed(0)
        loader = DataLoader(_DDPDS(), batch_size=DDP_BATCH_SIZE, shuffle=True)
        ema = _TrackingEMA(decay=DECAY, swap_for_validation=False)
        trainer = Trainer(
            _task(),
            loader,
            None,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            accumulate_grad_batches=DDP_ACCUM,
            callbacks=[ema],
        )
        model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
        trainer.fit(model)
        # 只比较参数影子（DDP 不保证最后一个 batch 之后的浮点 BN buffer 在各 rank 已同步，
        # 那是 DDP buffer 语义而非 EMA 累积问题）；参数经 all-reduce 后各 rank 一致。
        param_keys = {name for name, _ in trainer.model.named_parameters()}
        checksum = float(
            sum(v.double().sum().item() for k, v in ema.shadow.items() if k in param_keys)
        )
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "global_step": int(trainer.global_step),
                "shadow_updates": int(ema.shadow_updates),
                "stepped_flags": list(ema.stepped_flags),
                "shadow_keys": len(ema.shadow),
                "checksum": checksum,
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover
        import traceback

        queue.put(
            {
                "ok": False,
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc(),
            }
        )
    finally:
        unregister_isolated_models()
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.ddp
def test_ddp_ema_updates_on_optimizer_steps_only(gloo_ready):
    """DDP + accum=2：各 rank EMA 仍只在 optimizer step 后更新，且影子一致。"""
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        torch.multiprocessing.spawn(
            _ddp_worker, args=(WORLD_SIZE, port, queue), nprocs=WORLD_SIZE, join=True
        )
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        result = queue.get(timeout=180)
        assert result[
            "ok"
        ], f"rank{result.get('rank')} 失败：{result.get('error')}\n{result.get('tb', '')}"
        results[result["rank"]] = result
    assert set(results) == {0, 1}
    r0, r1 = results[0], results[1]
    for result in (r0, r1):
        assert result["global_step"] == 2
        assert result["stepped_flags"] == [False, True, False, True]
        assert (
            result["shadow_updates"] == 2
        ), f"rank {result['rank']}：EMA 更新 {result['shadow_updates']} 次，应等于 2 个优化步"
        assert result["shadow_keys"] > 0
    assert r0["checksum"] == pytest.approx(
        r1["checksum"], abs=1e-6
    ), "各 rank 的 EMA 参数影子不一致"
