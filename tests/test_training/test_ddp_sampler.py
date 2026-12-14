# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-032 回归：DDP DistributedSampler drop_last，避免 padding 复制样本导致指标口径偏移。
"""BUG-032 回归：DDP 采样器不得 padding 复制样本（train/val 均不可重复 image_id）。

历史缺陷：``Trainer._make_distributed_loader`` 构造 ``DistributedSampler`` 时未传
``drop_last=True``（默认 False）。样本数不能被 ``world_size`` 整除时，采样器会
padding 重复样本凑齐长度：重复样本既进入训练梯度，也被验证统计重复计票 →
``val_loss`` 等指标口径偏移（与 P0 `BUG-002` 的「全局按样本加权」口径冲突）。

修复后：train / val 的 ``DistributedSampler`` 都传 ``drop_last=True``；配合 DataLoader
``drop_last=True``（保证各 rank 批数一致、避免 all_gather 死锁），每个 epoch 各 rank
只处理 ``floor(N/world_size)`` 内的样本，且可能再按 ``batch_size`` 丢弃尾部余数：

- 无重复：任一 epoch 内全局收集到的样本 ``image_id`` 唯一；
- 覆盖取舍：验证集只覆盖「能被整除进 batch 的子集」，尾样本可能不参与本期验证；
  ``val_loss`` 是按实际覆盖样本数加权的全局均值（不重复加权），与单进程全量口径的
  差异仅来自被丢弃的尾样本（数据集长度可整除时两者一致，见 ``test_ddp_cpu.py``）。
"""

import os
import socket
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dvisionix.training import Callback, ClassificationTask, Trainer  # noqa: E402

WORLD_SIZE = 2
NUM_CLASSES = 3
#: 7 个样本、每 rank 2 个 batch 容量：不能被 world_size=2 整除，且 padding 后的
#: 重复样本会落进 DataLoader 保留的 batch 中（旧实现确定性出现重复 image_id）。
NUM_SAMPLES = 7
BATCH_SIZE = 2
#: 标签刻意非均匀（含重复标签），让「重复计票 / 丢尾样本」会改变 val_loss 数值。
LABELS = [0, 1, 2, 1, 1, 0, 2]


class _IdDataset(torch.utils.data.Dataset):
    """带唯一 ``image_id`` 的确定性数据集（长度可被 world_size 整除与否由 n 控制）。"""

    def __init__(self, n: int = NUM_SAMPLES, labels=None):
        source = labels if labels is not None else LABELS[:n]
        self.labels = (
            source.clone().long()
            if torch.is_tensor(source)
            else torch.tensor(source, dtype=torch.long)
        )
        self.images = torch.zeros(n, 3, 8, 8)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "image": self.images[index],
            "label": self.labels[index],
            "image_id": int(index),
        }


class _ConstantModel(torch.nn.Module):
    """恒定 logits 模型（logits[0] = 1 + dummy），使逐样本 loss 只依赖标签。"""

    task_type = "classification"

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, labels=None):
        logits = torch.zeros(x.shape[0], self.num_classes, device=x.device)
        logits[:, 0] = 1.0 + self.dummy
        return logits


class _IdRecordingTask(ClassificationTask):
    """分类任务 + 在 rank0 的 ``update_metrics`` 记录 all_gather 合并后的样本 id。"""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__(num_classes=num_classes)
        self.seen_ids = []

    def reset_metrics(self):
        self.seen_ids = []
        super().reset_metrics()

    def validation_step(self, model, batch, device):
        out = super().validation_step(model, batch, device)
        ids = batch["image_id"]
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids)
        out["preds"] = (out["preds"], ids)
        return out

    def update_metrics(self, preds, targets):
        logits, ids = preds
        self.seen_ids.extend(int(v) for v in ids.detach().cpu().tolist())
        super().update_metrics(logits, targets)


class _TrainBatchIdRecorder(Callback):
    """记录每个 rank 实际参与训练 batch 的样本 id。"""

    def __init__(self):
        self.train_ids = []

    def on_batch_begin(self, trainer, batch_idx, mode, batch=None):
        if mode != "train" or batch is None or "image_id" not in batch:
            return
        ids = batch["image_id"]
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        self.train_ids.extend(int(v) for v in values)


def _make_trainer(loader: DataLoader, rank: int = 0, world_size: int = WORLD_SIZE) -> Trainer:
    """构造仅用于调用 ``_make_distributed_loader`` 的 Trainer（不初始化进程组）。"""
    trainer = Trainer(
        ClassificationTask(num_classes=NUM_CLASSES),
        loader,
        loader,
        max_epochs=1,
        device="cpu",
        log_interval=999,
    )
    trainer.is_distributed = True
    trainer.rank = rank
    trainer.world_size = world_size
    return trainer


# ---------------------------------------------------------------------------
# 单元测试：直接检查重建后的 DistributedSampler / DataLoader 行为
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_val_loader_drops_tail_instead_of_padding_for_nondivisible_dataset():
    """5 样本 / 2 rank：不得 padding 复制样本；每 rank 2 个、全局 4 个唯一 id。"""
    n, batch_size = 5, 1
    all_ids = []
    lengths = []
    samplers = []
    for rank in range(WORLD_SIZE):
        dataset = _IdDataset(n)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        made = _make_trainer(loader, rank=rank)._make_distributed_loader(loader, shuffle=False)
        samplers.append(made.sampler)
        lengths.append(len(made))
        for batch in made:
            all_ids.extend(batch["image_id"].tolist())

    assert len(all_ids) == len(set(all_ids)), f"出现重复 image_id（padding 复制样本）：{all_ids}"
    assert sorted(all_ids) == [0, 1, 2, 3], "非整除尾样本应被丢弃，不得以重复样本补齐"
    assert lengths == [2, 2], "各 rank 批数必须一致（避免 all_gather 死锁）"
    assert all(
        sampler.drop_last is True for sampler in samplers
    ), "DistributedSampler 必须 drop_last=True（BUG-032）"


@pytest.mark.unit
@pytest.mark.parametrize("shuffle", [False, True])
def test_loader_no_duplicate_ids_when_padding_would_enter_kept_batches(shuffle):
    """7 样本 / batch=2：旧实现 padding 的重复样本会进入保留 batch，修复后必须唯一。"""
    all_ids = []
    lengths = []
    samplers = []
    for rank in range(WORLD_SIZE):
        dataset = _IdDataset(NUM_SAMPLES)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        made = _make_trainer(loader, rank=rank)._make_distributed_loader(loader, shuffle=shuffle)
        samplers.append(made.sampler)
        lengths.append(len(made))
        for batch in made:
            all_ids.extend(batch["image_id"].tolist())

    assert len(all_ids) == len(
        set(all_ids)
    ), f"shuffle={shuffle}：全局收集出现重复 image_id：{all_ids}"
    assert lengths[0] == lengths[1], "各 rank 批数必须一致"
    # floor(7/2)=3 样本/rank；batch=2 + DataLoader drop_last=True → 每 rank 保留 1 个 batch
    assert lengths == [1, 1]
    assert len(all_ids) == WORLD_SIZE * lengths[0] * BATCH_SIZE == 4
    assert all(
        sampler.drop_last is True for sampler in samplers
    ), "DistributedSampler 必须 drop_last=True（BUG-032）"


# ---------------------------------------------------------------------------
# CPU gloo 2 进程：真实 Trainer.fit + all_gather 统计
# ---------------------------------------------------------------------------
def _gloo_environment_usable() -> bool:
    probe = "import torch, torch.distributed as d; assert d.is_gloo_available()"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=180
        )
    except Exception:  # pragma: no cover - 环境异常
        return False
    return proc.returncode == 0


@pytest.fixture(scope="module")
def gloo_ready():
    if not _gloo_environment_usable():
        pytest.skip("当前环境无法启动 torch gloo 子进程，跳过 DDP 采样器用例")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程：非整除数据集（7 样本 / 2 rank / batch=2）上跑 1 epoch DDP。"""
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        torch.manual_seed(0)

        labels = torch.tensor(LABELS, dtype=torch.long)
        train_loader = DataLoader(_IdDataset(NUM_SAMPLES, labels), batch_size=BATCH_SIZE)
        val_loader = DataLoader(_IdDataset(NUM_SAMPLES, labels), batch_size=BATCH_SIZE)
        task = _IdRecordingTask(NUM_CLASSES)
        recorder = _TrainBatchIdRecorder()
        model = _ConstantModel(NUM_CLASSES)
        trainer = Trainer(
            task,
            train_loader,
            val_loader,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            callbacks=[recorder],
        )
        assert trainer.is_distributed and trainer.world_size == world_size
        trainer.fit(model)

        # 收集两个 rank 实际参与训练的样本 id（用于断言跨 rank 无重复）
        gathered_train = [None] * world_size
        dist.all_gather_object(gathered_train, list(recorder.train_ids))
        train_ids = [int(i) for part in gathered_train for i in part]

        train_sampler = getattr(trainer.train_loader, "sampler", None)
        val_sampler = getattr(trainer.val_loader, "sampler", None)
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "train_ids": train_ids,
                "val_ids": [int(i) for i in task.seen_ids],
                "val_loss": float(trainer.history[-1]["val_loss"]),
                "train_sampler_drop_last": bool(getattr(train_sampler, "drop_last", False)),
                "val_sampler_drop_last": bool(getattr(val_sampler, "drop_last", False)),
                "model_dummy": float(model.dummy.detach()),
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅失败时触发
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
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_two_processes() -> dict:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(_worker, args=(WORLD_SIZE, port, queue), nprocs=WORLD_SIZE, join=True)
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        try:
            result = queue.get(timeout=120)
        except Exception as exc:  # pragma: no cover - 死锁/未回传
            raise AssertionError(f"子进程未回传结果（疑似死锁）：{exc}") from exc
        assert result[
            "ok"
        ], f"rank{result['rank']} 失败：{result.get('error')}\n{result.get('tb', '')}"
        results[result["rank"]] = result
    assert set(results) == set(range(WORLD_SIZE))
    return results


@pytest.mark.ddp
def test_ddp_fit_collects_unique_sample_ids_for_train_and_val(gloo_ready):
    """BUG-032 核心：非整除样本数下 train/val 收集到的 image_id 均无重复。

    7 样本 / 2 rank / batch=2：
    - 旧实现 padding 后每 rank 4 样本 → train/val 各 2 个 batch；重复样本进入保留
      batch（rank1 的 2 号 batch 含 padding 副本），全局出现重复 image_id；
    - 修复后每 rank 仅 3 样本，DataLoader drop_last=True 保留 1 个 batch（2 样本），
      全局 4 个唯一样本；尾样本 4/5/6 本期不参与（覆盖取舍见模块 docstring）。
    """
    results = _run_two_processes()

    # 1) val：全局 all_gather 后的样本 id 唯一，且精确覆盖 {0,1,2,3}
    val_ids = results[0]["val_ids"]
    assert len(val_ids) == len(set(val_ids)), f"val 出现重复 image_id（重复计票）：{val_ids}"
    assert sorted(val_ids) == [
        0,
        1,
        2,
        3,
    ], f"val 覆盖应来自未 padding 的前 4 个样本，实际 {sorted(val_ids)}"

    # 2) train：各 rank 实际参与梯度更新的样本 id 跨 rank 唯一
    train_ids = results[0]["train_ids"]
    assert len(train_ids) == len(set(train_ids)), f"train 出现重复 image_id：{train_ids}"
    assert len(train_ids) == 4, f"train 全局应只处理 4 个唯一样本，实际 {train_ids}"
    assert all(0 <= i < NUM_SAMPLES for i in train_ids)

    # 3) sampler 必须 drop_last=True（train / val 两侧）
    assert results[0]["train_sampler_drop_last"] is True
    assert results[0]["val_sampler_drop_last"] is True

    # 4) BUG-002 口径：全局 val_loss 必须按实际覆盖样本数加权（不重复加权）。
    assert results[0]["val_loss"] == pytest.approx(results[1]["val_loss"], abs=1e-6)
    labels = torch.tensor(LABELS, dtype=torch.long)
    dummy = results[0]["model_dummy"]
    logits = torch.zeros(NUM_SAMPLES, NUM_CLASSES)
    logits[:, 0] = 1.0 + dummy
    per_sample = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    expected_loss = float(per_sample[sorted(val_ids)].mean())
    assert results[0]["val_loss"] == pytest.approx(expected_loss, abs=1e-5), (
        f"全局 val_loss {results[0]['val_loss']} != 覆盖样本 {sorted(val_ids)} 的加权均值 "
        f"{expected_loss}"
    )
