# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: CPU gloo 双进程 DDP 一致性测试（无需 GPU，可在 CI 长期运行）。
"""CPU gloo 双进程 DDP 一致性测试。

ADR-0009 的验收要求：**单进程与双进程的全局指标必须在 1e-6 内一致**。

用 CPU + gloo 后端起两个进程，因此任何机器（含无 GPU 的 CI）都能长期运行；
需要真实 2+ GPU 的 NCCL 冒烟见 `tests/test_training/test_ddp_smoke.py`，
需要 2+ GPU 的机器（本机无 GPU 时自动跳过）。

本文件覆盖 ADR-0009 的 D5（DDP 聚合拍平嵌套结构）与 D8（`validate()` 缺
DDP 分支，只统计 rank0 分片）：两者都会让多卡下的评估结果静默错误。
"""

import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dvisionix.training import Callback, ClassificationTask, Trainer

pytestmark = pytest.mark.ddp

WORLD_SIZE = 2
NUM_SAMPLES = 8
BATCH_SIZE = 4
NUM_CLASSES = 3


def _distributed_environment_usable() -> tuple:
    """预检：新的 Python 进程能否加载 torch 及其分布式后端。

    Windows 上若未激活 conda 环境，``Library\\bin`` 不在 PATH，子进程 import torch
    会以 ``DLL load failed while importing _C`` 失败。这不是本项目的缺陷，但会让
    mp.spawn 冒出难以理解的错误 —— 因此这里先探测，探测失败就 skip 并给出明确指引。
    """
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


class _FixedDataset(torch.utils.data.Dataset):
    """确定性数据集：标签为 ``i % NUM_CLASSES``，使指标完全可预测。"""

    def __init__(self, n: int = NUM_SAMPLES):
        self.images = torch.zeros(n, 3, 8, 8)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


class _ConstantModel(torch.nn.Module):
    """恒定 logits 模型：argmax 恒为类别 0，使指标与随机初始化、样本划分都无关。

    这样「单进程 vs 双进程」的差异只可能来自聚合逻辑本身，而不是训练带来的权重漂移。
    """

    #: 声明模型能力供 Trainer.fit 的三级契约校验通过（check_task_model）。
    task_type = "classification"

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, labels=None):
        # labels 仅用于兼容 ClassificationTask.training_step 的 margin-head 前向约定；
        # 常量模型忽略它。
        logits = torch.zeros(x.shape[0], self.num_classes, device=x.device)
        logits[:, 0] = 1.0 + self.dummy
        return logits


class _LRRecorder(Callback):
    """记录每个 epoch 末（scheduler step + 广播之后）的 param group lr。"""

    def __init__(self):
        self.lrs = []

    def on_epoch_end(self, trainer, epoch, logs):
        self.lrs.append(float(trainer.optimizer.param_groups[0]["lr"]))


class _RankDependentMetricTask(ClassificationTask):
    """验证结束时返回随 rank 方向相反的指标，用于制造 rank 间 monitor 差异。

    旧实现（scheduler 各 rank 独立 step）下：rank0 的指标持续"改善"，rank1 的
    持续"恶化"，ReduceLROnPlateau 会在 rank1 上降低 LR 而 rank0 不降 → LR 与权重
    静默分叉。修复后只有 rank0 step 并广播 LR，各 rank 必须保持一致。
    """

    def __init__(self, rank: int, scheduler_cfg: dict):
        super().__init__(num_classes=NUM_CLASSES, scheduler_cfg=scheduler_cfg)
        self._rank = int(rank)
        self._epochs = 0

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()  # 正常 compute+reset 分类指标，返回值不用
        self._epochs += 1
        sign = 1.0 if self._rank else -1.0
        return {"rank_marker": sign * float(self._epochs)}


def _expected_accuracy() -> float:
    """常量模型下的期望准确率 = 标签为 0 的样本占比。"""
    labels = torch.arange(NUM_SAMPLES) % NUM_CLASSES
    return float((labels == 0).float().mean())


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _validate_single_process() -> dict:
    """单进程基线：不初始化进程组，直接对全部 8 个样本做一次 validate。

    显式 ``device="cpu"``：本机有 GPU，若走 auto 会让基线落在 CUDA 上，
    与 CPU gloo 分片的浮点结果产生无意义的差异（本用例只比较聚合口径）。
    """
    dataset = _FixedDataset()
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE)
    task = ClassificationTask(num_classes=NUM_CLASSES)
    trainer = Trainer(task, loader, loader, max_epochs=1, device="cpu", log_interval=999)
    with torch.no_grad():
        return trainer.validate(_ConstantModel())


def _worker(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程：每个 rank 只持有数据分片，由 all_gather 汇总成全局指标。"""
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        dataset = _FixedDataset()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

        task = ClassificationTask(num_classes=NUM_CLASSES)
        trainer = Trainer(task, loader, loader, max_epochs=1, strategy="ddp", log_interval=999)
        assert trainer.is_distributed, "Trainer 未进入分布式模式"
        assert trainer.world_size == world_size

        with torch.no_grad():
            metrics = trainer.validate(_ConstantModel())

        if rank == 0:
            queue.put(
                {
                    "ok": True,
                    "metrics": dict(metrics),
                    "world_size": trainer.world_size,
                    "gather": trainer.gather_report(),
                }
            )

        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_scalar_loss(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程（BUG-002）：各 rank 用本地分片验证，回传 loss。

    数据集 8 个样本、每 rank 4 个（batch_size=4 → 每 rank 1 个 batch），
    两个 rank 的标签组成不同，因此**本地分片 loss 不等于全局 loss**。
    """
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        dataset = _FixedDataset()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

        task = ClassificationTask(num_classes=NUM_CLASSES)
        trainer = Trainer(
            task, loader, loader, max_epochs=1, device="cpu", strategy="ddp", log_interval=999
        )
        assert trainer.is_distributed and trainer.world_size == world_size

        with torch.no_grad():
            metrics = trainer.validate(_ConstantModel())

        queue.put({"ok": True, "rank": rank, "metrics": dict(metrics)})
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_fit_history(rank: int, world_size: int, port: int, queue) -> None:
    """glue 子进程（BUG-002，fit 路径）：训练 1 epoch 后回传 history 里的 `val_loss`。

    与 ``_worker_scalar_loss`` 的数据/分片相同，但走 ``fit`` 的
    ``_run_epoch("val")`` → ``epoch_logs`` → ``history`` 链路，验证写进
    history.csv 的 `val_loss` 也是全局值。
    """
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        dataset = _FixedDataset()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

        task = ClassificationTask(num_classes=NUM_CLASSES)
        trainer = Trainer(
            task,
            loader,
            loader,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
        )
        trainer.fit(_ConstantModel())

        assert trainer.history, "fit 没有产出 history"
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "val_loss": float(trainer.history[0]["val_loss"]),
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_scheduler_lr(rank: int, world_size: int, port: int, queue, monitor: str) -> None:
    """glue 子进程（BUG-003）：训练 2 个 epoch，回传每个 epoch 末的 lr 与最终参数。

    ``monitor="rank_marker"`` 时用 ``_RankDependentMetricTask`` 制造 rank 间 monitor
    差异（旧实现会分叉）；``monitor="val_loss"`` 时用全局 val_loss（指标一致场景）。
    """
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        dataset = _FixedDataset()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=True
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

        current_rank = dist.get_rank()
        plateau_cfg = {
            "type": "reduce_on_plateau",
            "mode": "min",
            "factor": 0.5,
            "patience": 0,
        }
        if monitor == "rank_marker":
            plateau_cfg["monitor"] = "val_rank_marker"
            task = _RankDependentMetricTask(current_rank, plateau_cfg)
        else:
            plateau_cfg["monitor"] = "val_loss"
            task = ClassificationTask(num_classes=NUM_CLASSES, scheduler_cfg=plateau_cfg)

        recorder = _LRRecorder()
        model = _ConstantModel()
        trainer = Trainer(
            task,
            loader,
            loader,
            max_epochs=2,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            callbacks=[recorder],
        )
        trainer.fit(model)

        queue.put(
            {
                "ok": True,
                "rank": current_rank,
                "lrs": list(recorder.lrs),
                "param": float(model.dummy.detach()),
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
        import traceback

        queue.put(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def gloo_ready():
    """确保本环境能真正跑起 CPU gloo 子进程，否则给出明确原因后跳过。"""
    ok, reason = _distributed_environment_usable()
    if not ok:
        pytest.skip(reason)


def _run_two_processes() -> dict:
    """启动两个 gloo 进程并取回 rank0 的结果。"""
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


def _run_two_processes_with(worker, extra_args=()) -> dict:
    """启动两个 gloo 进程，取回**每个** rank 的结果（按 rank 索引）。

    用于比较 rank0 / rank1 的标量是否一致（BUG-002 验收要求两者相同）。
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(
            worker,
            args=(WORLD_SIZE, port, queue) + tuple(extra_args),
            nprocs=WORLD_SIZE,
            join=True,
        )
    except Exception as exc:
        if queue.empty():
            raise AssertionError(
                f"双进程启动失败且未回传任何结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        try:
            result = queue.get(timeout=120)
        except Exception as exc:  # pragma: no cover - 死锁/未回传
            raise AssertionError(f"子进程未回传结果（疑似死锁）：{exc}") from exc
        assert result["ok"], f"rank 失败：{result.get('error')}\n{result.get('tb', '')}"
        results[result["rank"]] = result
    assert set(results) == set(range(WORLD_SIZE)), f"缺少 rank 结果：{sorted(results)}"
    return results


def test_distributed_validate_matches_single_process(gloo_ready):
    """双进程 gloo 的全局指标必须与单进程在 1e-6 内一致。"""
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    single = _validate_single_process()
    assert "accuracy" in single, f"单进程 validate 未返回 accuracy: {sorted(single)}"
    expected = _expected_accuracy()
    assert single["accuracy"] == pytest.approx(
        expected, abs=1e-6
    ), f"单进程基线异常：{single['accuracy']} != {expected}"

    result = _run_two_processes()
    metrics = result["metrics"]
    assert result["world_size"] == WORLD_SIZE
    assert metrics["accuracy"] == pytest.approx(
        single["accuracy"], abs=1e-6
    ), f"双进程全局指标 {metrics['accuracy']} 与单进程 {single['accuracy']} 不一致"
    assert metrics["accuracy"] == pytest.approx(expected, abs=1e-6)

    # 评估通信必须可度量（ADR-0009「记录通信耗时和样本数」）
    gather = result["gather"]
    assert gather["calls"] >= 1
    assert gather["ms_total"] > 0.0
    assert gather["local_samples"] > 0
    assert gather["ms_per_sample"] is not None


def test_distributed_metric_uses_all_ranks_not_rank0_only(gloo_ready):
    """回归 D8：全局指标必须覆盖所有 rank，而不是只统计 rank0 的分片。

    数据集标签为 [0,1,2,0,1,2,0,1]，类别 0 占 3/8。
    rank0 的分片（前 4 个）里类别 0 只有 1 个（1/4 = 0.25）。
    若只算 rank0，准确率会退化成 0.25；正确的全局值是 0.375。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    result = _run_two_processes()
    accuracy = result["metrics"]["accuracy"]

    # rank0 分片（前 BATCH_SIZE 个样本）上类别 0 的占比 —— 若只统计 rank0 就会得到它
    rank0_labels = torch.arange(NUM_SAMPLES)[:BATCH_SIZE] % NUM_CLASSES
    rank0_only = float((rank0_labels == 0).float().mean())
    global_expected = _expected_accuracy()

    assert rank0_only != pytest.approx(global_expected, abs=1e-6), "测试数据未构成区分度"
    assert accuracy != pytest.approx(
        rank0_only, abs=1e-6
    ), f"全局指标 {accuracy} 与 rank0 分片指标 {rank0_only} 相同，说明 all_gather 未生效"
    assert accuracy == pytest.approx(global_expected, abs=1e-6)


def _per_sample_losses() -> torch.Tensor:
    """常量模型下逐样本的交叉熵（用于构造「分片 vs 全局」的区分度基线）。"""
    labels = torch.arange(NUM_SAMPLES) % NUM_CLASSES
    with torch.no_grad():
        logits = _ConstantModel()(torch.zeros(NUM_SAMPLES, 3, 8, 8))
    return torch.nn.functional.cross_entropy(logits, labels, reduction="none")


def test_distributed_validation_loss_is_global(gloo_ready):
    """BUG-002：DDP 的 ``val_loss`` 必须是全局值，且各 rank 一致。

    数据集标签为 [0,1,2,0,1,2,0,1]，两个 rank 的分片（前/后 4 个）标签组成不同，
    常量模型对类别 0/1/2 的交叉熵不同 → 本地分片 loss 必然不等于全局 loss。
    修复前 rank0 只会得到自己分片的 loss；修复后所有 rank 都应得到与单进程
    （全量 8 样本按样本数加权）一致的值（``DR-TRAIN-13``，``BUG-002``）。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    single = _validate_single_process()
    assert "loss" in single, f"单进程 validate 未返回 loss: {sorted(single)}"

    result = _run_two_processes_with(_worker_scalar_loss)
    losses = {rank: float(result[rank]["metrics"]["loss"]) for rank in result}
    assert set(losses) == {0, 1}

    # 各 rank 必须拿到同一个全局值（scheduler/早停的 monitor 输入才一致）
    assert losses[0] == pytest.approx(
        losses[1], abs=1e-6
    ), f"rank0/rank1 的 val_loss 不一致：{losses}"
    # 必须与单进程全量口径一致
    assert losses[0] == pytest.approx(
        single["loss"], abs=1e-6
    ), f"2-rank 全局 val_loss {losses[0]} 与单进程 {single['loss']} 不一致"

    # 反向证明用例有区分度：rank0 分片 loss 与全局值必须不同，否则测试无法发现回归
    per_sample = _per_sample_losses()
    rank0_only = float(per_sample[:BATCH_SIZE].mean())
    global_mean = float(per_sample.mean())
    assert rank0_only != pytest.approx(global_mean, abs=1e-3), "测试数据未构成区分度"
    assert losses[0] != pytest.approx(
        rank0_only, abs=1e-6
    ), f"val_loss {losses[0]} 仍等于 rank0 分片值 {rank0_only}，说明标量未 all-reduce"


def test_fit_history_val_loss_is_global(gloo_ready):
    """BUG-002（fit 路径）：写进 history 的 `val_loss` 必须各 rank 一致。

    训练 1 epoch 后模型权重已被 DDP 同步（各 rank 参数相同），但验证集仍是
    每 rank 一个分片。修复前 ``epoch_logs["val_loss"]`` 是 rank 本地分片均值，
    rank0 写出的 history.csv / best / 早停都基于分片值；修复后应为全局值。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    result = _run_two_processes_with(_worker_fit_history)
    losses = {rank: float(result[rank]["val_loss"]) for rank in result}
    assert set(losses) == {0, 1}
    assert losses[0] == pytest.approx(
        losses[1], abs=1e-6
    ), f"fit 产出的 history val_loss 各 rank 不一致：{losses}"


def test_scheduler_lr_stays_in_sync_when_monitors_diverge(gloo_ready):
    """BUG-003：DDP 下 scheduler 只由 rank0 step，LR 必须广播到其它 rank。

    monitor 用随 rank 方向相反的 ``val_rank_marker``：旧实现里 rank0 指标持续改善、
    rank1 持续恶化，``ReduceLROnPlateau(patience=0)`` 只在 rank1 上降 LR →
    两个 rank 的 LR 序列与参数静默分叉。修复后 rank0 单独 step 并广播，必须一致。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    result = _run_two_processes_with(_worker_scheduler_lr, extra_args=("rank_marker",))
    rank0, rank1 = result[0], result[1]
    assert len(rank0["lrs"]) == 2 and len(rank1["lrs"]) == 2
    assert rank0["lrs"] == pytest.approx(
        rank1["lrs"], abs=1e-12
    ), f"各 rank 的 LR 序列分叉：rank0={rank0['lrs']} rank1={rank1['lrs']}"
    assert rank0["param"] == pytest.approx(
        rank1["param"], abs=1e-9
    ), "LR 分叉会让各 rank 的权重更新量不同，最终参数不一致"


def test_scheduler_lr_stays_in_sync_with_consistent_plateau_monitor(gloo_ready):
    """BUG-003（指标一致场景）：plateau 的 monitor=val_loss 在各 rank 上一致时不分叉。

    BUG-002 把 val_loss 变成全局值后，各 rank 看到同一个 plateau 输入；
    本用例锁定该组合行为：LR 序列一致且两个 epoch 都被 step 过。
    """
    if not dist.is_available():
        pytest.skip("torch.distributed 不可用")

    result = _run_two_processes_with(_worker_scheduler_lr, extra_args=("val_loss",))
    rank0, rank1 = result[0], result[1]
    assert len(rank0["lrs"]) == 2 and len(rank1["lrs"]) == 2
    assert rank0["lrs"] == pytest.approx(
        rank1["lrs"], abs=1e-12
    ), f"plateau(monitor=val_loss) 下 LR 序列分叉：rank0={rank0['lrs']} rank1={rank1['lrs']}"
    assert rank0["param"] == pytest.approx(rank1["param"], abs=1e-9)
