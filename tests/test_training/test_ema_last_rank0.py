# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-055 回归测试：ema_last.pt 仅 rank0 写盘（DDP 产物完整性）。
"""BUG-055 回归测试：``ema_last.pt`` 仅 rank0 写盘（DDP 产物完整性）。

历史缺陷：``EMA.on_train_end`` 在 ``save_final=True`` 时**所有 rank** 都
``torch.save(..., work_dir/ema_last.pt)``。DDP 多进程并发写同一路径 → 文件被截断/
交错损坏，内容不确定（``DR-ART-06``）。

本文件覆盖：

- 单测：非 rank0 跳过写盘并记录跳过日志；rank0/单进程默认照常写出；无
  ``trainer._is_rank0`` 的替身按 ``torch.distributed`` 状态判断；原子写盘失败时保留
  旧产物且不残留临时文件；
- 集成：真实单进程 Trainer + ``EMA(save_final=True)`` 产出纯 CPU float state_dict；
- ``@pytest.mark.ddp``：CPU gloo 2 进程真实训练，统计各 rank 的 ``torch.save`` 调用，
  断言仅 rank0 写盘；两 rank 在 ``fit`` 返回后都能加载完整、非空、键齐全的产物。
"""

import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dvisionix.training import EMA, ClassificationTask, Trainer  # noqa: E402
from tests.fixtures.isolated_models import IsolatedSimpleCNN  # noqa: E402

IMAGE_SIZE = 32
NUM_CLASSES = 3
EXPECTED_FLOAT_KEYS = ["fc.bias", "fc.weight", "running_mean"]


class _ModelWithBuffers(torch.nn.Module):
    """浮点参数 + 浮点 buffer + 整型 buffer：用于断言导出键完整且只含浮点张量。"""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)
        self.register_buffer("running_mean", torch.zeros(4))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return self.fc(x)


class _FakeLogger:
    """记录回调日志（代替 TrainingLogger）。"""

    def __init__(self):
        self.records = []

    def info(self, message):
        self.records.append(("info", str(message)))

    def warning(self, message):
        self.records.append(("warning", str(message)))

    def debug(self, message):
        self.records.append(("debug", str(message)))


class _FakeTrainer:
    """最小 trainer 替身：``rank0=None`` 时不提供 ``_is_rank0``（走回退判断）。"""

    def __init__(self, model, work_dir, *, rank0=None, distributed=False):
        self.model = model
        self.current_epoch = 0
        self.work_dir = work_dir
        self.is_distributed = bool(distributed)
        self.logger = _FakeLogger()
        if rank0 is not None:
            self._is_rank0 = lambda: bool(rank0)


def _prepare_ema(work_dir, *, rank0=None, distributed=False):
    """建立 EMA 影子并更新一步，返回 (ema, trainer, model)。"""
    model = _ModelWithBuffers()
    trainer = _FakeTrainer(model, work_dir, rank0=rank0, distributed=distributed)
    ema = EMA(decay=0.9, save_final=True)
    ema.on_train_begin(trainer)
    with torch.no_grad():
        model.fc.weight.add_(1.0)
    ema.on_batch_end(trainer, 0, {}, "train")
    return ema, trainer, model


# ---------------------------------------------------------------------------
# 单测：rank0 守卫与原子写盘
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_non_rank0_skips_write_and_logs(tmp_path):
    """非 rank0 不得写 ema_last.pt，并记录跳过日志（修复前会写盘 → 本用例失败）。"""
    ema, trainer, _ = _prepare_ema(str(tmp_path), rank0=False)

    ema.on_train_end(trainer)

    assert not (tmp_path / "ema_last.pt").exists(), "非 rank0 进程不得写 ema_last.pt"
    assert [p.name for p in tmp_path.iterdir()] == [], "跳过路径不应留下产物或临时文件"
    assert any(
        "rank0" in message for _, message in trainer.logger.records
    ), "非 rank0 跳过时必须记录说明日志"


@pytest.mark.unit
def test_rank0_writes_complete_cpu_float_state_dict(tmp_path):
    """rank0 照常写盘：键完整、纯 CPU float、内容等于 EMA 影子、无临时文件残留。"""
    ema, trainer, _ = _prepare_ema(str(tmp_path), rank0=True)

    ema.on_train_end(trainer)

    path = tmp_path / "ema_last.pt"
    assert path.exists()
    # weights_only=True：产物必须是纯张量 state_dict（无元信息 / 自定义对象）
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(state, dict) and state, "ema_last.pt 不应为空"
    assert sorted(state) == EXPECTED_FLOAT_KEYS, "导出键应只含浮点参数/buffer 且完整"
    assert all(
        torch.is_tensor(value) and value.dtype == torch.float32 and value.device.type == "cpu"
        for value in state.values()
    ), "导出值必须全是 CPU float32 张量（DR-ART-06）"
    assert all(bool(torch.isfinite(value).all()) for value in state.values())
    for key, value in ema.shadow.items():
        assert torch.equal(state[key], value.float().cpu()), f"{key} 导出内容与 EMA 影子不一致"
    assert [p.name for p in tmp_path.iterdir()] == ["ema_last.pt"], "成功写盘不应残留临时文件"
    assert any("已导出" in message for _, message in trainer.logger.records)


@pytest.mark.unit
def test_default_single_process_without_rank_attribute_writes(tmp_path):
    """没有 ``_is_rank0`` 的替身且未初始化进程组：按单进程默认写盘（旧行为不变）。"""
    ema, trainer, _ = _prepare_ema(str(tmp_path), rank0=None, distributed=False)

    ema.on_train_end(trainer)

    path = tmp_path / "ema_last.pt"
    assert path.exists(), "单进程/无 rank 属性的替身默认应写盘"
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert sorted(state) == EXPECTED_FLOAT_KEYS


@pytest.mark.unit
def test_fallback_uses_torch_distributed_rank(tmp_path, monkeypatch):
    """替身无 ``_is_rank0`` 时按 torch.distributed 状态判断：rank≠0 跳过、rank0 写。"""
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    ema1, trainer1, _ = _prepare_ema(str(tmp_path), rank0=None, distributed=False)
    ema1.on_train_end(trainer1)
    assert [p.name for p in tmp_path.iterdir()] == [], "rank1 替身不得写盘"
    assert any("rank0" in message for _, message in trainer1.logger.records)

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    ema0, trainer0, _ = _prepare_ema(str(tmp_path), rank0=None, distributed=False)
    ema0.on_train_end(trainer0)
    assert (tmp_path / "ema_last.pt").exists(), "rank0 替身应正常写盘"


@pytest.mark.unit
def test_atomic_write_preserves_previous_artifact_on_failure(tmp_path, monkeypatch):
    """写盘中断不得破坏已有产物或留下半文件（临时文件 + os.replace）。"""
    path = tmp_path / "ema_last.pt"
    path.write_bytes(b"PREVIOUS-COMPLETE-ARTIFACT")
    ema, trainer, _ = _prepare_ema(str(tmp_path), rank0=True)

    def _half_write_then_fail(obj, f, *args, **kwargs):
        with open(f, "wb") as handle:
            handle.write(b"HALF-WRITTEN")
        raise RuntimeError("simulated disk failure")

    monkeypatch.setattr(torch, "save", _half_write_then_fail)
    with pytest.raises(RuntimeError, match="simulated disk failure"):
        ema.on_train_end(trainer)

    assert path.read_bytes() == b"PREVIOUS-COMPLETE-ARTIFACT", "旧产物被半文件破坏"
    assert [p.name for p in tmp_path.iterdir()] == ["ema_last.pt"], "失败后残留临时文件"


# ---------------------------------------------------------------------------
# 单进程真实 Trainer 回归
# ---------------------------------------------------------------------------
class _DS(Dataset):
    """确定性小数据集（分类），避免随机性影响产物断言。"""

    def __init__(self, n: int = 8, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=gen)
        self.labels = torch.arange(n) % NUM_CLASSES

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


@pytest.mark.integration
def test_single_process_trainer_writes_loadable_ema_last(tmp_path):
    """单进程回归：真实 Trainer + save_final 产出可加载、键完整、内容为 EMA 影子的产物。"""
    loader = DataLoader(_DS(8), batch_size=2, shuffle=False)
    model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
    ema = EMA(decay=0.9, save_final=True)
    trainer = Trainer(
        ClassificationTask(num_classes=NUM_CLASSES),
        loader,
        loader,
        max_epochs=1,
        device="cpu",
        seed=0,
        log_interval=999,
        work_dir=str(tmp_path),
        callbacks=[ema],
    )
    trainer.fit(model)

    path = tmp_path / "ema_last.pt"
    assert path.exists(), "单进程训练结束后必须写出 ema_last.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = sorted(k for k, v in model.state_dict().items() if v.is_floating_point())
    assert state, "ema_last.pt 不应为空"
    assert sorted(state) == expected, "导出键必须覆盖全部浮点参数/buffer"
    assert all(
        torch.is_tensor(v) and v.dtype == torch.float32 and v.device.type == "cpu"
        for v in state.values()
    )
    for key, value in ema.shadow.items():
        assert torch.equal(state[key], value.float().cpu()), f"{key} 不是导出时的 EMA 影子"
    ema_entries = sorted(p.name for p in tmp_path.iterdir() if "ema_last" in p.name)
    assert ema_entries == ["ema_last.pt"], f"不应残留临时文件：{ema_entries}"


# ---------------------------------------------------------------------------
# CPU gloo 2 rank：DDP 下仅 rank0 写 ema_last.pt，产物完整可加载
# ---------------------------------------------------------------------------
WORLD_SIZE = 2
DDP_NUM_SAMPLES = 16
DDP_BATCH_SIZE = 4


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
        pytest.skip("当前环境无法启动 torch gloo 子进程，跳过 ema_last DDP 用例")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _strip_wrapper_prefix(key: str) -> str:
    """去掉 DDP/compile 包装前缀，便于与未包装模型的浮点键集合对账。"""
    for prefix in ("module.", "_orig_mod."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def _ddp_worker(rank: int, world_size: int, port: int, work_dir: str, queue) -> None:
    """glue 子进程：真实 DDP 训练 1 epoch，统计本 rank 的 torch.save 调用并校验产物。"""
    original_save = torch.save
    save_calls = []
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

        def _tracking_save(obj, f, *args, **kwargs):
            # 只统计落盘路径；torch.distributed 内部会用 BytesIO 调用 torch.save，不计数
            if isinstance(f, (str, os.PathLike)):
                save_calls.append(os.fspath(f))
            return original_save(obj, f, *args, **kwargs)

        torch.save = _tracking_save

        loader = DataLoader(_DS(DDP_NUM_SAMPLES), batch_size=DDP_BATCH_SIZE, shuffle=False)
        task = ClassificationTask(
            num_classes=NUM_CLASSES,
            optimizer_cfg={"type": "adam", "lr": 1e-2},
            scheduler_cfg={"type": "cosine", "T_max": 100},
        )
        ema = EMA(decay=0.9, save_final=True)
        model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
        trainer = Trainer(
            task,
            loader,
            loader,
            max_epochs=1,
            device="cpu",
            strategy="ddp",
            seed=0,
            log_interval=999,
            work_dir=work_dir,
            callbacks=[ema],
        )
        trainer.fit(model)
        torch.save = original_save  # 后续校验不再统计

        assert trainer.is_distributed and trainer.world_size == world_size
        ema_path = os.path.join(work_dir, "ema_last.pt")
        exists = os.path.exists(ema_path)
        state = None
        if exists:
            # weights_only=True：产物必须是纯张量 state_dict（无元信息 / 自定义对象）
            state = torch.load(ema_path, map_location="cpu", weights_only=True)
        unwrapped = getattr(trainer.model, "module", trainer.model)
        expected_keys = sorted(
            k for k, v in unwrapped.state_dict().items() if v.is_floating_point()
        )
        state_keys = sorted(state) if isinstance(state, dict) else []
        shadow_keys = sorted(ema.shadow)
        state_matches_shadow = None
        if rank == 0 and isinstance(state, dict):
            state_matches_shadow = all(
                key in state and torch.equal(state[key], value.float().cpu())
                for key, value in ema.shadow.items()
            )
        queue.put(
            {
                "ok": True,
                "rank": rank,
                "is_distributed": bool(trainer.is_distributed),
                "save_calls": list(save_calls),
                "state_keys": state_keys,
                "shadow_keys": shadow_keys,
                "expected_keys": expected_keys,
                "exists": bool(exists),
                "is_dict": isinstance(state, dict),
                "nonempty": bool(state),
                "keys_complete": sorted(_strip_wrapper_prefix(k) for k in state_keys)
                == expected_keys,
                "keys_match_shadow": state_keys == shadow_keys,
                "all_float32_cpu": bool(state)
                and all(
                    torch.is_tensor(v) and v.dtype == torch.float32 and v.device.type == "cpu"
                    for v in state.values()
                ),
                "all_finite": bool(state)
                and all(bool(torch.isfinite(v).all()) for v in state.values()),
                "state_matches_shadow": state_matches_shadow,
            }
        )
        dist.barrier()
    except Exception as exc:  # pragma: no cover - 仅在子进程失败时触发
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
        torch.save = original_save
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.ddp
@pytest.mark.integration
def test_ddp_only_rank0_writes_ema_last_and_file_is_loadable(gloo_ready, tmp_path):
    """DoD：CPU gloo 2 进程训练 save_final=true，仅 rank0 写盘，产物完整可加载。"""
    work_dir = str(tmp_path / "run")
    os.makedirs(work_dir, exist_ok=True)
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    try:
        torch.multiprocessing.spawn(
            _ddp_worker, args=(WORLD_SIZE, port, work_dir, queue), nprocs=WORLD_SIZE, join=True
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
        assert result["is_distributed"] is True
        assert result["exists"] is True, f"rank{result['rank']} 在 fit 返回后未看到 ema_last.pt"
        assert (
            result["is_dict"] is True and result["nonempty"] is True
        ), "ema_last.pt 为空或不是 dict"
        assert result["keys_complete"] is True, "导出键未覆盖全部浮点参数/buffer"
        assert result["keys_match_shadow"] is True, "导出键与 EMA 影子键集合不一致"
        assert result["all_float32_cpu"] is True, "导出值必须全是 CPU float32 张量"
        assert result["all_finite"] is True
    assert r0["state_keys"] == r1["state_keys"], "各 rank 看到的导出键集合不一致"

    # DoD：仅 rank0 写盘（修复前两个 rank 都会调用 torch.save 写同一路径）
    assert len(r0["save_calls"]) == 1, f"rank0 应只写盘一次，实际：{r0['save_calls']}"
    assert r1["save_calls"] == [], f"非 rank0 不得写 ema_last.pt，实际：{r1['save_calls']}"
    assert r0["state_matches_shadow"] is True, "rank0 产物内容与 EMA 影子不一致"

    # 父进程独立复核落盘文件：纯 weight state_dict、键完整、CPU float
    path = os.path.join(work_dir, "ema_last.pt")
    assert os.path.exists(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state and sorted(_strip_wrapper_prefix(k) for k in state) == r0["expected_keys"]
    assert all(
        torch.is_tensor(v) and v.dtype == torch.float32 and v.device.type == "cpu"
        for v in state.values()
    )
