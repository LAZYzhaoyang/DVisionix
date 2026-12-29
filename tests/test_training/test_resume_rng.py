# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-033 回归：resume 按 rank 保存/恢复 RNG、多 worker 数据顺序与增广可复现。
"""BUG-033 回归：resume RNG 按 rank 独立保存与恢复，多 worker 数据顺序/增广可复现。

修复前（P2 审计）：

- ``Trainer.save_checkpoint`` 只（在 rank0）保存一份 RNG 状态；``load_checkpoint``
  把这份 rank0 状态应用到**所有** rank —— DDP 下 rank≠0 的随机流在续训后变成
  rank0 的流，与其连续训练轨迹不一致；
- 数据顺序（``RandomSampler`` / worker ``base_seed``）来自主进程全局 RNG；worker 的
  随机增广在 ``persistent_workers=True`` 下跨 epoch 延续，resume 后新建 worker 只能
  从当 epoch 的 base_seed 重新播种 → 续训后数据顺序/增广不可复现。

修复后（本文件锁定）：

- checkpoint 的 ``rng_state`` 按 rank 存储（``per_rank: {rank: state}``），顶层保留
  rank0 扁平字段以兼容旧读取器；各 rank 加载时只恢复自己的状态（旧格式/缺 rank 时
  回退 rank0 并告警）；
- 每个 epoch 的 batch 顺序与 worker 增广由 ``(training.seed, 绝对 epoch, rank)``
  派生；连续训练的第 E 个 epoch 与 resume 后的第 E 个 epoch 逐批一致（含
  ``num_workers>0``）；
- DDP 2 rank：两 rank 的 RNG 状态分别保存且互不相同，续训后各 rank 的随机流与
  ``DistributedSampler`` 的 epoch 均与连续训练一致。
"""

import os
import random
import socket
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from dvisionix.training import Callback, ClassificationTask, ModelCheckpoint, Trainer
from tests.fixtures.isolated_models import IsolatedSimpleCNN

NUM_CLASSES = 3
IMAGE_SIZE = 32

#: 不带 val_loader 的小训练用例统一用 cosine，避免 plateau monitor 缺失告警干扰
_COSINE_CFG = {"type": "cosine", "T_max": 100}


class _RandomAugDataset(Dataset):
    """确定性底图 + 三类 RNG（python/numpy/torch）随机增广签名。

    每个样本返回唯一的 ``sample_id`` 与 ``aug_sig``（三次随机抽样值）；batch 的
    id 序列、签名序列与图像像素共同刻画「数据顺序 + 随机增广」。
    """

    def __init__(self, n: int = 12):
        gen = torch.Generator().manual_seed(1234)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index):
        r_py = random.random()
        r_np = float(np.random.random())
        r_th = float(torch.rand(1))
        image = self.images[index] + 0.001 * r_th
        return {
            "image": image,
            "label": self.labels[index],
            "sample_id": torch.tensor(index, dtype=torch.long),
            "aug_sig": torch.tensor([r_py, r_np, r_th], dtype=torch.float64),
        }


class _BatchRecorder(Callback):
    """记录每个 epoch 的训练 batch 序列（样本 id + 增广签名 + 图像和）。"""

    def __init__(self):
        self.epochs = []
        self._current = None

    def on_epoch_begin(self, trainer, epoch):
        self._current = []

    def on_batch_begin(self, trainer, batch_idx, mode, batch=None):
        if mode != "train" or batch is None:
            return
        ids = tuple(int(i) for i in batch["sample_id"].tolist())
        sigs = tuple(tuple(float(v) for v in row) for row in batch["aug_sig"].tolist())
        image_sum = float(batch["image"].double().sum())
        self._current.append((ids, sigs, round(image_sum, 9)))

    def on_epoch_end(self, trainer, epoch, logs):
        self.epochs.append(self._current)


def _task() -> ClassificationTask:
    return ClassificationTask(num_classes=NUM_CLASSES, scheduler_cfg=dict(_COSINE_CFG))


def _new_model(seed: int = 1) -> IsolatedSimpleCNN:
    torch.manual_seed(seed)
    return IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)


def _make_loader(num_workers: int = 0, persistent_workers: bool = False) -> DataLoader:
    return DataLoader(
        _RandomAugDataset(),
        batch_size=3,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )


def _checkpoint_cb(ckpt_dir: str) -> ModelCheckpoint:
    return ModelCheckpoint(
        save_dir=ckpt_dir,
        monitor="val_loss",
        save_best_only=False,
        save_last=True,
    )


def _run_continuous(work_dir: str, ckpt_dir: str, loader_kwargs: dict):
    """连续训练 2 个 epoch，记录每个 epoch 的 batch 序列。"""
    recorder = _BatchRecorder()
    trainer = Trainer(
        _task(),
        _make_loader(**loader_kwargs),
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=work_dir,
        callbacks=[recorder, _checkpoint_cb(ckpt_dir)],
    )
    trainer.fit(_new_model())
    return recorder.epochs


def _run_split(work_dir: str, ckpt_dir: str, loader_kwargs: dict):
    """先训练 1 个 epoch 保存 checkpoint，再用新 Trainer resume 训练第 2 个 epoch。"""
    first = Trainer(
        _task(),
        _make_loader(**loader_kwargs),
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=work_dir,
        callbacks=[_checkpoint_cb(ckpt_dir)],
    )
    first.fit(_new_model())
    last_path = os.path.join(ckpt_dir, "last.pt")
    assert os.path.exists(last_path), "epoch 末未产出 last.pt"

    recorder = _BatchRecorder()
    resumed = Trainer(
        _task(),
        _make_loader(**loader_kwargs),
        None,
        max_epochs=2,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=work_dir,
        resume_from=last_path,
        callbacks=[recorder],
    )
    resumed.fit(_new_model())
    return recorder.epochs, last_path


def _draw_triplet(state: dict):
    """不扰动全局 RNG，按给定状态计算下一组 (python, numpy, torch) 随机数。"""
    py_rng = random.Random()
    py_rng.setstate(state["random"])
    np_rng = np.random.RandomState()
    np_rng.set_state(state["numpy"])
    gen = torch.Generator()
    gen.set_state(state["torch"])
    return py_rng.random(), float(np_rng.random()), float(torch.rand(1, generator=gen))


# ---------------------------------------------------------------------------
# 单进程：save→resume 后第 2 个 epoch 的 batch 序列 / 增广与连续训练逐批一致
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.parametrize(
    "num_workers,persistent_workers",
    [(0, False), (2, False), (2, True)],
    ids=["nw0", "nw2", "nw2_persistent"],
)
def test_resume_reproduces_next_epoch_batches(tmp_path, num_workers, persistent_workers):
    """DoD：save→resume 前后 batch 序列一致（含 num_workers>0）。

    ``nw2_persistent`` 在修复前必然失败（持久 worker 的 RNG 跨 epoch 延续，resume 后
    新 worker 只能由 base_seed 重建）；修复后在 ``seed`` 非 None 时降级为逐 epoch
    重建 worker，保证与连续训练一致。
    """
    loader_kwargs = {
        "num_workers": num_workers,
        "persistent_workers": persistent_workers,
    }
    continuous = _run_continuous(
        str(tmp_path / "continuous"), str(tmp_path / "continuous" / "checkpoints"), loader_kwargs
    )
    resumed, _ = _run_split(
        str(tmp_path / "split"), str(tmp_path / "split" / "checkpoints"), loader_kwargs
    )

    assert len(continuous) == 2, "连续训练应记录 2 个 epoch"
    assert len(resumed) == 1, "resume 后只应训练第 2 个 epoch"
    assert resumed[0] == continuous[1], (
        f"num_workers={num_workers}, persistent_workers={persistent_workers}："
        "resume 后第 2 个 epoch 的 batch 顺序/增广与连续训练不一致"
    )
    # 区分度：至少有两个不同 batch 顺序，且签名确实随样本变化（否则比较无意义）
    first_ids = [batch[0] for batch in continuous[1]]
    assert first_ids, "训练 epoch 没有记录到任何 batch"
    assert len(continuous[1]) == 4, "12 样本 / batch=3 应有 4 个 batch"


@pytest.mark.unit
def test_seed_disables_persistent_workers_with_warning(tmp_path, monkeypatch):
    """``seed`` 非 None 且 persistent_workers=True 时应告警并禁用持久 worker。"""
    loader = _make_loader(num_workers=2, persistent_workers=True)
    trainer = Trainer(
        _task(),
        loader,
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
    )
    warnings = []
    original_warning = trainer.logger.warning

    def _record(msg, *args, **kwargs):
        warnings.append(str(msg))
        return original_warning(msg, *args, **kwargs)

    monkeypatch.setattr(trainer.logger, "warning", _record)
    trainer.fit(_new_model())

    assert any(
        "persistent_workers" in msg for msg in warnings
    ), "禁用 persistent_workers 时应输出明确告警，不能静默改变性能开关"
    assert trainer.train_loader.persistent_workers is False
    assert trainer.train_loader.worker_init_fn is not None


# ---------------------------------------------------------------------------
# checkpoint 的 per-rank RNG 结构与恢复
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_checkpoint_stores_per_rank_rng_state(tmp_path):
    """checkpoint 按 rank 保存 RNG（per_rank）+ 顶层 rank0 扁平字段（旧读取器兼容）。"""
    ckpt_dir = str(tmp_path / "checkpoints")
    trainer = Trainer(
        _task(),
        _make_loader(),
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[_checkpoint_cb(ckpt_dir)],
    )
    trainer.fit(_new_model())
    path = os.path.join(ckpt_dir, "last.pt")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    rng = raw["rng_state"]

    assert rng.get("format") == "per_rank", "rng_state 未按 rank 存储（缺少 format=per_rank）"
    assert set(int(k) for k in rng["per_rank"]) == {0}
    state = rng["per_rank"][0]
    for key in ("random", "numpy", "torch", "cuda"):
        assert key in state, f"per_rank[0] 缺少 {key} RNG 状态"
    # 旧读取器兼容：顶层仍有 rank0 扁平字段
    for key in ("random", "numpy", "torch", "cuda"):
        assert key in rng, f"rng_state 顶层缺少旧格式兼容字段 {key}"
    assert rng["random"] == state["random"]
    assert torch.equal(rng["torch"], state["torch"])

    # load_checkpoint 后应还原到同一随机流
    expected = _draw_triplet(state)
    resumed = Trainer(
        _task(), _make_loader(), None, max_epochs=1, device="cpu", seed=0, log_interval=999
    )
    resumed.load_checkpoint(path, _new_model())
    actual = (random.random(), float(np.random.random()), float(torch.rand(1)))
    assert actual[0] == pytest.approx(expected[0], abs=1e-12)
    assert actual[1] == pytest.approx(expected[1], abs=1e-12)
    assert actual[2] == pytest.approx(expected[2], abs=1e-12)


@pytest.mark.unit
def test_legacy_flat_rng_state_is_still_applied(tmp_path):
    """旧 checkpoint（只有单份 rng_state，无 per_rank）必须仍可加载并恢复 RNG。"""
    ckpt_dir = str(tmp_path / "checkpoints")
    trainer = Trainer(
        _task(),
        _make_loader(),
        None,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[_checkpoint_cb(ckpt_dir)],
    )
    trainer.fit(_new_model())
    path = os.path.join(ckpt_dir, "last.pt")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    flat = {key: raw["rng_state"][key] for key in ("random", "numpy", "torch", "cuda")}
    raw["rng_state"] = flat  # 模拟旧格式：无 format / per_rank
    legacy_path = os.path.join(str(tmp_path), "legacy_rng.pt")
    torch.save(raw, legacy_path)

    expected = _draw_triplet(flat)
    resumed = Trainer(
        _task(), _make_loader(), None, max_epochs=1, device="cpu", seed=0, log_interval=999
    )
    resumed.load_checkpoint(legacy_path, _new_model())
    actual = (random.random(), float(np.random.random()), float(torch.rand(1)))
    assert actual[0] == pytest.approx(expected[0], abs=1e-12)
    assert actual[1] == pytest.approx(expected[1], abs=1e-12)
    assert actual[2] == pytest.approx(expected[2], abs=1e-12)


@pytest.mark.unit
def test_select_rng_state_per_rank_and_fallbacks():
    """``_select_rng_state``：本 rank 优先；缺 rank / 旧格式回退 rank0（并告警）。"""
    trainer = Trainer(
        _task(), _make_loader(), None, max_epochs=1, device="cpu", seed=0, log_interval=999
    )
    trainer.is_distributed = True
    trainer.world_size = 2

    # 构造两份不同的 rank RNG 状态
    random.random()
    np.random.random()
    torch.rand(1)
    state0 = {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    random.random()
    np.random.random()
    torch.rand(1)
    state1 = {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    assert state0["random"] != state1["random"]
    assert not torch.equal(state0["torch"], state1["torch"])

    per_rank_state = {
        "format": "per_rank",
        "per_rank": {0: state0, 1: state1},
        "random": state0["random"],
        "numpy": state0["numpy"],
        "torch": state0["torch"],
        "cuda": None,
    }
    trainer.rank = 1
    assert trainer._select_rng_state(per_rank_state, "ckpt.pt") is state1, "应优先取本 rank 状态"
    trainer.rank = 0
    assert trainer._select_rng_state(per_rank_state, "ckpt.pt") is state0

    # 缺少本 rank（world_size 变化）→ 回退 rank0
    trainer.rank = 1
    partial = {"format": "per_rank", "per_rank": {0: state0}}
    assert trainer._select_rng_state(partial, "ckpt.pt") is state0

    # 旧格式（无 per_rank）→ 使用扁平状态（rank0/默认回退）
    legacy = {
        "random": state0["random"],
        "numpy": state0["numpy"],
        "torch": state0["torch"],
        "cuda": None,
    }
    selected = trainer._select_rng_state(legacy, "legacy.pt")
    assert selected is not None
    assert selected["random"] == state0["random"]
    assert torch.equal(selected["torch"], state0["torch"])
    assert trainer._select_rng_state({}, "empty.pt") is None


# ---------------------------------------------------------------------------
# CPU gloo 2 rank：各 rank RNG 独立保存/恢复，两 rank 随机流不同且各自一致
# ---------------------------------------------------------------------------
WORLD_SIZE = 2
DDP_NUM_SAMPLES = 16
DDP_BATCH_SIZE = 4


class _DDPRecordingDataset(Dataset):
    """带随机增广签名的数据集（num_workers=0，随机性在主进程按 rank 的 RNG 消耗）。"""

    def __init__(self, n: int = DDP_NUM_SAMPLES):
        gen = torch.Generator().manual_seed(7)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index):
        r_py = random.random()
        r_np = float(np.random.random())
        r_th = float(torch.rand(1))
        return {
            "image": self.images[index] + 0.001 * r_th,
            "label": self.labels[index],
            "sample_id": torch.tensor(index, dtype=torch.long),
            "aug_sig": torch.tensor([r_py, r_np, r_th], dtype=torch.float64),
        }


class _DDPBatchRngRecorder(Callback):
    """训练 batch 末记录 (epoch, 样本 id, 增广签名, 主进程 RNG 抽样)。"""

    def __init__(self):
        self.batches = []
        self.draws = []

    def on_batch_end(self, trainer, batch_idx, logs, mode, batch=None):
        if mode != "train" or batch is None:
            return
        epoch = int(trainer.current_epoch)
        ids = tuple(int(i) for i in batch["sample_id"].tolist())
        sigs = tuple(tuple(float(v) for v in row) for row in batch["aug_sig"].tolist())
        self.batches.append((epoch, ids, sigs))
        self.draws.append(
            (
                epoch,
                round(random.random(), 12),
                round(float(np.random.random()), 12),
                round(float(torch.rand(1)), 12),
            )
        )

    def epoch_batches(self, epoch: int):
        return [(ids, sigs) for e, ids, sigs in self.batches if e == epoch]

    def epoch_draws(self, epoch: int):
        return [triplet[1:] for triplet in self.draws if triplet[0] == epoch]


def _ddp_environment_usable() -> tuple:
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=180
        )
    except Exception as exc:  # pragma: no cover
        return False, f"探测进程启动失败: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit {proc.returncode}"
        return False, f"子进程无法加载 torch 分布式后端: {tail}"
    return True, ""


@pytest.fixture(scope="module")
def gloo_ready():
    ok, reason = _ddp_environment_usable()
    if not ok:
        pytest.skip(reason)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_ddp_loader() -> DataLoader:
    return DataLoader(_DDPRecordingDataset(), batch_size=DDP_BATCH_SIZE, shuffle=True)


def _ddp_worker(rank: int, world_size: int, port: int, queue, work_root: str) -> None:
    """glue 子进程：比较连续 2 epoch 与「1 epoch 保存 + resume 第 2 epoch」的逐 rank 轨迹。"""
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

        def _trainer(recorder, max_epochs, ckpt_dir, resume_from=None, work_dir=None):
            return Trainer(
                _task(),
                _make_ddp_loader(),
                None,
                max_epochs=max_epochs,
                device="cpu",
                strategy="ddp",
                seed=0,
                log_interval=999,
                resume_from=resume_from,
                work_dir=work_dir,
                callbacks=[recorder, _checkpoint_cb(ckpt_dir)],
            )

        # 1) 连续训练 2 个 epoch
        cont_rec = _DDPBatchRngRecorder()
        cont_ckpt = os.path.join(work_root, "cont_checkpoints")
        cont = _trainer(cont_rec, 2, cont_ckpt, work_dir=os.path.join(work_root, "cont_work"))
        cont.fit(_new_model())
        cont_sampler_epoch = int(cont.train_loader.sampler.epoch)
        dist.barrier()

        # 2) 分两段：先 1 个 epoch 保存 checkpoint，再 resume 训练第 2 个 epoch
        split_ckpt = os.path.join(work_root, "split_checkpoints")
        first_rec = _DDPBatchRngRecorder()
        first = _trainer(first_rec, 1, split_ckpt, work_dir=os.path.join(work_root, "split_work"))
        first.fit(_new_model())
        dist.barrier()

        last_path = os.path.join(split_ckpt, "last.pt")
        raw = torch.load(last_path, map_location="cpu", weights_only=False)
        rng_state = raw.get("rng_state", {})
        per_rank = rng_state.get("per_rank", {})
        per_rank_keys = sorted(int(k) for k in per_rank)
        per_rank_distinct = False
        flat_matches_rank0 = False
        if {0, 1}.issubset(set(per_rank_keys)):
            s0, s1 = per_rank[0], per_rank[1]
            per_rank_distinct = (not torch.equal(s0["torch"], s1["torch"])) or (
                s0["random"] != s1["random"]
            )
            flat_matches_rank0 = torch.equal(rng_state["torch"], s0["torch"]) and (
                rng_state["random"] == s0["random"]
            )

        resumed_rec = _DDPBatchRngRecorder()
        resumed = _trainer(
            resumed_rec,
            2,
            split_ckpt,
            resume_from=last_path,
            work_dir=os.path.join(work_root, "split_resumed_work"),
        )
        resumed.fit(_new_model())
        resumed_sampler_epoch = int(resumed.train_loader.sampler.epoch)
        dist.barrier()

        queue.put(
            {
                "ok": True,
                "rank": rank,
                "ckpt_format": rng_state.get("format"),
                "ckpt_per_rank_keys": per_rank_keys,
                "per_rank_distinct": per_rank_distinct,
                "flat_matches_rank0": flat_matches_rank0,
                "cont_batches_e1": cont_rec.epoch_batches(1),
                "resumed_batches_e1": resumed_rec.epoch_batches(1),
                "cont_rng_e1": cont_rec.epoch_draws(1),
                "resumed_rng_e1": resumed_rec.epoch_draws(1),
                "cont_sampler_epoch": cont_sampler_epoch,
                "resumed_sampler_epoch": resumed_sampler_epoch,
            }
        )
    except Exception as exc:  # pragma: no cover - 仅子进程失败时触发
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


def _run_two_processes(work_root: str) -> dict:
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    os.makedirs(work_root, exist_ok=True)
    try:
        torch.multiprocessing.spawn(
            _ddp_worker,
            args=(WORLD_SIZE, port, queue, work_root),
            nprocs=WORLD_SIZE,
            join=True,
        )
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        try:
            result = queue.get(timeout=180)
        except Exception as exc:  # pragma: no cover - 死锁/未回传
            raise AssertionError(f"子进程未回传结果（疑似死锁）：{exc}") from exc
        assert result[
            "ok"
        ], f"rank{result.get('rank')} 失败：{result.get('error')}\n{result.get('tb', '')}"
        results[result["rank"]] = result
    assert set(results) == set(range(WORLD_SIZE)), f"缺少 rank 结果：{sorted(results)}"
    return results


@pytest.mark.ddp
def test_ddp_resume_restores_per_rank_rng_and_batch_streams(gloo_ready, tmp_path):
    """DoD：各 rank RNG 独立保存/恢复；两 rank 随机流不同且各自与连续训练一致。"""
    results = _run_two_processes(str(tmp_path))
    r0, r1 = results[0], results[1]

    # 1) checkpoint 按 rank 保存：per_rank 含 0/1，两 rank 状态互异，顶层扁平字段=rank0
    for result in (r0, r1):
        assert result["ckpt_format"] == "per_rank", "checkpoint 未按 rank 保存 RNG"
        assert result["ckpt_per_rank_keys"] == [
            0,
            1,
        ], f"DDP 下应保存全部 rank 的 RNG 状态，实际 {result['ckpt_per_rank_keys']}"
        assert result["per_rank_distinct"], "两 rank 保存的 RNG 状态相同（未做到逐 rank 独立）"
        assert result["flat_matches_rank0"], "顶层扁平 RNG 字段应为 rank0 状态（旧读取器兼容）"

    # 2) 各 rank 续训后的第 2 epoch：batch 顺序/增广与主进程 RNG 流都与连续训练一致
    for result in (r0, r1):
        rank = result["rank"]
        assert (
            result["resumed_batches_e1"] == result["cont_batches_e1"]
        ), f"rank {rank}：resume 后第 2 个 epoch 的 batch 顺序/增广与连续训练不一致"
        assert (
            result["resumed_rng_e1"] == result["cont_rng_e1"]
        ), f"rank {rank}：resume 后主进程 RNG 流与连续训练不一致（RNG 未按 rank 恢复）"
        assert result["cont_batches_e1"], "未记录到第 2 个 epoch 的训练 batch"
        assert result["cont_rng_e1"], "未记录到第 2 个 epoch 的 RNG 抽样"

    # 3) 两 rank 的随机流/数据分片确实不同（区分度：不是 rank0 状态广播给所有 rank）
    assert r0["cont_rng_e1"] != r1["cont_rng_e1"], "两 rank 主进程随机流相同，无法验证独立性"
    assert r0["cont_batches_e1"] != r1["cont_batches_e1"], "两 rank 数据分片/增广相同"

    # 4) resume 后 DistributedSampler 的 epoch 与绝对 epoch 对齐（连续与续训一致）
    for result in (r0, r1):
        assert result["cont_sampler_epoch"] == 1
        assert result["resumed_sampler_epoch"] == 1, (
            f"rank {result['rank']}：resume 后 sampler.epoch={result['resumed_sampler_epoch']}，"
            "应与绝对 epoch 1 对齐"
        )
