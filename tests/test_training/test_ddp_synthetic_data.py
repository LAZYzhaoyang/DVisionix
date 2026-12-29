# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-031 回归：DDP 下合成数据 PNG 仅 rank0 生成，非 rank0 等待且不并发写。
"""BUG-031 回归：DDP 下合成数据 PNG 仅由 rank0 生成，避免多 rank 并发写坏文件。

历史缺陷：``tools/train.py::build_synthetic_dataset`` 在每个 rank 上执行，所有 rank
在共享 ``work_dir/.cache/synthetic`` 下并发 ``cv2.imwrite`` 同一批 PNG（segmentation
的 mask 甚至无条件覆盖）→ 文件可能被截断成半张图，训练数据随机损坏。

修复后：

- rank0（或单进程）原子写全部 PNG（临时文件 + ``os.replace``），校验齐全后写就绪标记；
- 非 rank0 不写任何 PNG，轮询等待就绪标记（超时 / rank0 失败标记 → 清晰 ``RuntimeError``）；
- rank 判定同时覆盖 ``dist`` 进程组与 torchrun 在 ``init_process_group`` 之前注入的
  ``RANK``/``WORLD_SIZE``（``build_data`` 早于 ``Trainer`` 构造，此时进程组尚未初始化）。
"""

import hashlib
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

WORLD_SIZE = 2
IMAGE_SIZE = 32
NUM_CLASSES = 3
CACHE_N = 4
TRAIN_N = 8
VAL_N = 8
BATCH_SIZE = 4


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_environment_usable() -> bool:
    """预检新 Python 进程能否加载 torch + gloo（与 test_ddp_cpu 同一策略）。"""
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
        pytest.skip("当前环境无法启动 torch gloo 子进程，跳过 DDP 合成数据用例")


def _setup_worker_env(rank: int, world_size: int, port: int) -> None:
    """模拟 torchrun 在进程组初始化之前就注入的环境变量。"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)


def _track_imwrite(rank: int, delay: float = 0.02):
    """包装 ``cv2.imwrite``：记录写入次数，并让 rank0 放慢以拉大并发窗口。"""
    import cv2

    writes = []
    original = cv2.imwrite

    def tracking(path, image, *args, **kwargs):
        writes.append(os.path.basename(str(path)))
        if rank == 0 and delay:
            time.sleep(delay)
        return original(path, image, *args, **kwargs)

    cv2.imwrite = tracking
    return writes


def _racing_exists():
    """返回一个对 PNG 恒报「不存在」的 ``os.path.exists``（模拟 race 窗口）。

    旧实现靠 ``if not os.path.exists(path)`` 决定是否写图：rank1 若在 rank0 写完前
    检查就会自己写；这里让 rank1 必然落入写入分支，使「非 rank0 写盘」可确定性复现。
    ``os.path.isfile``（等待标记使用）不受影响。
    """
    original = os.path.exists

    def racing(path):
        if str(path).lower().endswith(".png"):
            return False
        return original(path)

    return original, racing


def _audit_datasets(datasets):
    """读取每个样本文件并校验可解码、形状正确；返回样本元数据与文件哈希摘要。"""
    import cv2

    samples = []
    files = []
    for split, dataset in datasets:
        for sample in dataset.samples:
            entry = {"split": split}
            for key in ("image", "mask"):
                if key not in sample:
                    continue
                path = sample[key]
                flag = cv2.IMREAD_UNCHANGED if key == "mask" else cv2.IMREAD_COLOR
                array = cv2.imread(path, flag)
                assert array is not None, f"{path} 无法被 cv2.imread 解码（文件损坏/缺失）"
                expected = (
                    (IMAGE_SIZE, IMAGE_SIZE) if key == "mask" else (IMAGE_SIZE, IMAGE_SIZE, 3)
                )
                assert array.shape == expected, f"{path} 形状 {array.shape} != {expected}"
                with open(path, "rb") as handle:
                    digest = hashlib.sha256(handle.read()).hexdigest()
                entry[key] = os.path.basename(path)
                files.append(
                    {
                        "name": os.path.basename(path),
                        "shape": list(array.shape),
                        "sha256": digest,
                    }
                )
            if "label" in sample:
                entry["label"] = int(sample["label"])
            if "boxes" in sample:
                entry["boxes"] = sample["boxes"].tolist()
            samples.append(entry)
    return samples, files


def _expected_file_count(task_type: str, splits: int = 2) -> int:
    per_sample = 2 if task_type == "segmentation" else 1
    return splits * CACHE_N * per_sample


def _worker_generation(rank, world_size, port, queue, cache_dir, task_type):
    """2 进程共享缓存目录并发构建 train/val 合成数据（不初始化进程组，模拟 build_data）。"""
    _setup_worker_env(rank, world_size, port)
    try:
        from tools import train as train_tool

        writes = _track_imwrite(rank)
        original_exists = None
        if rank != 0:
            original_exists, racing = _racing_exists()
            os.path.exists = racing
        try:
            # 不传新增的等待参数：使用默认值，确保用例在修复前也能走到「并发写」行为。
            train_ds = train_tool.build_synthetic_dataset(
                task_type, CACHE_N, NUM_CLASSES, IMAGE_SIZE, None, cache_dir, split="train"
            )
            val_ds = train_tool.build_synthetic_dataset(
                task_type, CACHE_N, NUM_CLASSES, IMAGE_SIZE, None, cache_dir, split="val"
            )
        finally:
            if original_exists is not None:
                os.path.exists = original_exists

        samples, files = _audit_datasets([("train", train_ds), ("val", val_ds)])
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "write_calls": len(writes),
                "samples": samples,
                "files": files,
            }
        )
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


def _worker_ddp_e2e(rank, world_size, port, queue, work_dir):
    """2 进程：先按 tools/train.py 顺序构建合成数据（进程组未初始化），再 gloo DDP 短训练。"""
    _setup_worker_env(rank, world_size, port)
    try:
        from dvisionix.config import Config
        from dvisionix.models import build_model
        from dvisionix.training import Trainer
        from tests.fixtures.isolated_models import register_isolated_models
        from tools import train as train_tool

        register_isolated_models()
        writes = _track_imwrite(rank)
        original_exists = None
        if rank != 0:
            original_exists, racing = _racing_exists()
            os.path.exists = racing
        try:
            cfg = Config(
                {
                    "task_type": "classification",
                    "experiment_name": "ddp_synthetic_bug031",
                    "model": {
                        "type": "isolated_simple_cnn",
                        "num_classes": 4,
                        "in_channels": 3,
                    },
                    "data": {
                        "dataset": "synthetic",
                        "image_size": IMAGE_SIZE,
                        "num_samples": TRAIN_N,
                        "val_samples": VAL_N,
                    },
                    "training": {
                        "num_epochs": 1,
                        "batch_size": BATCH_SIZE,
                        "num_workers": 0,
                        "device": "cpu",
                        "seed": 0,
                    },
                }
            )
            task = train_tool.build_task(train_tool.build_task_cfg(cfg))
            # 关键顺序与 tools/train.py 一致：build_data 发生在 Trainer/进程组初始化之前。
            train_loader, val_loader = train_tool.build_data(cfg, task, work_dir=work_dir)
        finally:
            if original_exists is not None:
                os.path.exists = original_exists

        samples, files = _audit_datasets(
            [("train", train_loader.dataset), ("val", val_loader.dataset)]
        )

        if not dist.is_initialized():
            dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        model = build_model({"type": "isolated_simple_cnn", "num_classes": 4, "in_channels": 3})
        trainer = Trainer(
            task,
            train_loader,
            val_loader,
            work_dir=work_dir,
            device="cpu",
            max_epochs=1,
            strategy="ddp",
            seed=0,
            log_interval=999,
        )
        trainer.fit(model)
        history = {key: float(value) for key, value in trainer.history[-1].items()}
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "write_calls": len(writes),
                "samples": samples,
                "files": files,
                "history": history,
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
        from tests.fixtures.isolated_models import unregister_isolated_models

        unregister_isolated_models()
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_rank0_failure(rank, world_size, port, queue, cache_dir):
    """rank0 写盘失败时，等待中的非 rank0 必须收到清晰错误而不是干等。"""
    _setup_worker_env(rank, world_size, port)
    error = ""
    try:
        import cv2

        from tools import train as train_tool

        if rank == 0:
            cv2.imwrite = lambda *args, **kwargs: False  # 模拟磁盘写失败（返回 False）
        train_tool.build_synthetic_dataset(
            "classification",
            2,
            NUM_CLASSES,
            IMAGE_SIZE,
            None,
            cache_dir,
            "train",
            wait_timeout=20.0,
            poll_interval=0.01,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    queue.put({"ok": True, "rank": rank, "error": error})


def _run_worker_pair(worker, extra_args=(), timeout: int = 180) -> dict:
    """启动 2 个 spawn 进程并取回每个 rank 的结果（按 rank 索引）。"""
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
                f"双进程启动失败且未回传结果：{type(exc).__name__}: {exc}"
            ) from exc
        raise
    results = {}
    for _ in range(WORLD_SIZE):
        try:
            result = queue.get(timeout=timeout)
        except Exception as exc:  # pragma: no cover - 死锁/未回传
            raise AssertionError(f"子进程未回传结果（疑似死锁）：{exc}") from exc
        results[result["rank"]] = result
    assert set(results) == set(range(WORLD_SIZE)), f"缺少 rank 结果：{sorted(results)}"
    return results


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
@pytest.mark.ddp
@pytest.mark.parametrize("task_type", ["classification", "segmentation"])
def test_only_rank0_writes_synthetic_pngs(task_type, tmp_path, gloo_ready):
    """非 rank0 不写任何 PNG；两 rank 得到同一批完整可读数据（BUG-031 核心）。"""
    cache_dir = str(tmp_path / "cache")
    results = _run_worker_pair(_worker_generation, (cache_dir, task_type))
    for rank in range(WORLD_SIZE):
        assert results[rank][
            "ok"
        ], f"rank{rank} 失败：{results[rank].get('error')}\n{results[rank].get('tb', '')}"

    expected = _expected_file_count(task_type)
    assert (
        results[1]["write_calls"] == 0
    ), f"非 rank0 写了 {results[1]['write_calls']} 次 PNG（并发写根因，BUG-031）"
    assert results[0]["write_calls"] == expected, "rank0 应原子写入全部图像/掩码"
    assert results[0]["samples"] == results[1]["samples"], "两 rank 构建的样本元数据不一致"
    assert results[0]["files"] == results[1]["files"], "两 rank 读到的图像内容/哈希不一致"
    assert len(results[0]["files"]) == expected

    # 没有临时文件残留（原子写完成后 temp 必须已被替换/清理）
    leftovers = sorted(name for name in os.listdir(cache_dir) if ".tmp" in name)
    assert leftovers == [], f"缓存目录存在临时文件残留：{leftovers}"


@pytest.mark.ddp
def test_ddp_two_process_synthetic_data_short_training(tmp_path, gloo_ready):
    """共享 work_dir 的 2 进程合成数据构建 + gloo DDP 1 epoch 短训练通过。"""
    work_dir = str(tmp_path / "run")
    os.makedirs(work_dir, exist_ok=True)
    results = _run_worker_pair(_worker_ddp_e2e, (work_dir,))
    for rank in range(WORLD_SIZE):
        assert results[rank][
            "ok"
        ], f"rank{rank} 失败：{results[rank].get('error')}\n{results[rank].get('tb', '')}"

    expected = TRAIN_N + VAL_N
    assert results[1]["write_calls"] == 0, "DDP 训练路径下非 rank0 也不得写合成数据 PNG"
    assert results[0]["write_calls"] == expected
    assert results[0]["samples"] == results[1]["samples"]
    assert results[0]["files"] == results[1]["files"]
    assert len(results[0]["files"]) == expected

    history0 = results[0]["history"]
    history1 = results[1]["history"]
    assert "val_loss" in history0, f"history 缺少 val_loss：{sorted(history0)}"
    assert np.isfinite(history0["val_loss"])
    assert history0["val_loss"] == pytest.approx(
        history1["val_loss"], abs=1e-6
    ), "两 rank 的全局 val_loss 不一致"
    assert os.path.isfile(os.path.join(work_dir, "history.csv")), "rank0 应写出 history.csv"


@pytest.mark.unit
def test_rank0_env_fallback_and_non_rank0_wait_timeout(tmp_path, monkeypatch):
    """进程组未初始化时按 RANK/WORLD_SIZE 判 rank；非 rank0 等不到 rank0 要超时报错。"""
    from tools import train as train_tool

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    assert train_tool._is_rank0_process() is True

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert train_tool._is_rank0_process() is False, "torchrun 环境变量下 rank1 不得被当作 rank0"
    assert train_tool._distributed_world_size() == 2

    monkeypatch.setenv("RANK", "0")
    assert train_tool._is_rank0_process() is True

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert train_tool._is_rank0_process() is True

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    cache_dir = tmp_path / "cache"
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="超时|rank0"):
        train_tool.build_synthetic_dataset(
            "classification",
            2,
            NUM_CLASSES,
            IMAGE_SIZE,
            None,
            str(cache_dir),
            "train",
            wait_timeout=0.15,
            poll_interval=0.01,
        )
    assert time.monotonic() - started >= 0.1, "非 rank0 应立即进入等待并在超时后报错"
    assert not list(cache_dir.glob("*.png")), "非 rank0 不得写任何 PNG"

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert train_tool._distributed_world_size() == 1


@pytest.mark.unit
def test_rank0_write_failure_raises_clear_error(tmp_path, monkeypatch):
    """``cv2.imwrite`` 返回 False 时不得静默通过，要抛清晰错误且不留半成品。"""
    import cv2

    from tools import train as train_tool

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)

    cache_dir = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="写入合成数据 PNG 失败|cv2.imwrite"):
        train_tool.build_synthetic_dataset(
            "classification", 1, NUM_CLASSES, IMAGE_SIZE, None, str(cache_dir), "train"
        )
    assert not list(cache_dir.glob("*.png")), "写失败不应留下目标 PNG"


@pytest.mark.ddp
def test_rank0_failure_propagates_to_waiting_rank(tmp_path, gloo_ready):
    """rank0 生成失败时，其它 rank 应立刻收到 rank0 的错误原因（不是干等到超时）。"""
    cache_dir = str(tmp_path / "cache")
    results = _run_worker_pair(_worker_rank0_failure, (cache_dir,))
    rank0_error = results[0]["error"]
    rank1_error = results[1]["error"]
    assert rank0_error, "rank0 写失败后必须抛出异常"
    assert "cv2.imwrite" in rank0_error or "写入合成数据" in rank0_error
    assert rank1_error, "rank1 必须因 rank0 失败而报错（而不是等到超时或静默成功）"
    assert "rank0" in rank1_error
    assert "超时" not in rank1_error, f"rank1 应立刻收到失败标记而非等到超时：{rank1_error}"
    assert not list((tmp_path / "cache").glob("*.png"))
