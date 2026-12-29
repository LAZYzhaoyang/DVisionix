# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-029 回归：早停从磁盘 best.pt 恢复最优权重（DDP/compile 包装 + rank 同步）。
"""BUG-029：早停 ``restore_best_weights`` 从磁盘 ``best.pt`` 恢复最优权重的正确性。

修复前（open）：``_restore_from_disk`` 直接对 ``trainer.model`` 调
``load_state_dict(strip_wrapper_prefixes(model_state), strict=False)``：

- DDP（``module.``）/ ``torch.compile``（``_orig_mod.``）包装下，包装模型的
  ``state_dict`` 键带前缀，而磁盘 ``best.pt`` 是未包装键 → 所有键既 "unexpected"
  又 "missing"，``strict=False`` **静默一个张量都不加载**却返回成功；
- 早停决策只在 rank0，rank0 恢复后没有任何广播 → 各 rank 权重不一致。

修复后（本文件锁定）：
- 用未包装模型（``_unwrap_module``）恢复，两侧兼容包装前缀；
- ``strict=False`` 但校验键匹配覆盖率，过低时**明确报错**而不是静默；
- 加载后逐张量与来源一致；
- ``on_train_end`` 把 rank0 恢复后的权重广播给其它 rank（所有 rank 必然调用一次，
  集合通信顺序确定，不会 hang）。
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from dvisionix.training.callbacks import EarlyStopping
from dvisionix.training.trainer import CHECKPOINT_SCHEMA_VERSION, _unwrap_module
from tests.fixtures.isolated_models import IsolatedSimpleCNN

NUM_CLASSES = 3
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------
class _FakeDDP(torch.nn.Module):
    """模拟 DDP 包装：``state_dict`` 键带 ``module.`` 前缀。"""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.module = inner

    def forward(self, x):
        return self.module(x)


class _FakeCompile(torch.nn.Module):
    """模拟 ``torch.compile`` 包装：``state_dict`` 键带 ``_orig_mod.`` 前缀。"""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self._orig_mod = inner

    def forward(self, x):
        return self._orig_mod(x)


class _RecordingLogger:
    """只记录消息的 logger（``_log`` 只需要 info/warning/error/debug）。"""

    def __init__(self):
        self.records = []

    def _add(self, level, msg):
        self.records.append((level, str(msg)))

    def debug(self, msg):
        self._add("debug", msg)

    def info(self, msg):
        self._add("info", msg)

    def warning(self, msg):
        self._add("warning", msg)

    def error(self, msg):
        self._add("error", msg)

    def text(self, level=None):
        return "\n".join(m for lvl, m in self.records if level is None or lvl == level)


class _StubTrainer:
    """恢复逻辑只需要 work_dir / model / logger / stop_training / rank 信息。"""

    def __init__(self, work_dir, model):
        self.work_dir = work_dir
        self.model = model
        self.logger = _RecordingLogger()
        self.stop_training = False
        self.is_distributed = False

    def _is_rank0(self):
        return True


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _make_model(seed: int = 0) -> IsolatedSimpleCNN:
    torch.manual_seed(seed)
    return IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)


def _state_of(model: torch.nn.Module):
    return {k: v.detach().clone() for k, v in _unwrap_module(model).state_dict().items()}


def _write_best(work_dir: str, state) -> str:
    ckpt_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, "best.pt")
    torch.save({"schema_version": CHECKPOINT_SCHEMA_VERSION, "model_state_dict": state}, path)
    return path


def _mutate(model: torch.nn.Module, value: float = 1.0) -> None:
    with torch.no_grad():
        for param in model.parameters():
            param.add_(value)


def _assert_state_equal(actual, expected, message=""):
    assert set(actual) == set(expected), f"{message} 键集合不一致"
    for key, expected_value in expected.items():
        actual_value = actual[key].detach().cpu()
        expected_value = expected_value.detach().cpu()
        assert actual_value.shape == expected_value.shape, f"{message} {key} 形状不一致"
        assert torch.equal(
            actual_value, expected_value.to(actual_value.dtype)
        ), f"{message} {key} 与 best 权重不一致"


# ---------------------------------------------------------------------------
# 包装模型 + 磁盘 best.pt
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_restore_from_disk_under_ddp_wrapper(tmp_path):
    """DDP 包装下必须真正加载磁盘 best.pt（修复前 strict=False 静默零加载）。"""
    best = _state_of(_make_model(seed=0))
    _write_best(str(tmp_path), best)
    model = _FakeDDP(_make_model(seed=1))
    _mutate(model)
    before = _state_of(model)
    assert any(
        not torch.equal(before[k], best[k]) for k in best
    ), "测试未构造出与 best 不一致的初始权重"

    trainer = _StubTrainer(str(tmp_path), model)
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    assert cb._restore_from_disk(trainer) is True
    _assert_state_equal(_state_of(trainer.model), best, "DDP 包装恢复")


@pytest.mark.unit
def test_restore_from_disk_under_compile_wrapper(tmp_path):
    """torch.compile 包装下必须真正加载磁盘 best.pt。"""
    best = _state_of(_make_model(seed=0))
    _write_best(str(tmp_path), best)
    model = _FakeCompile(_make_model(seed=2))
    _mutate(model)

    trainer = _StubTrainer(str(tmp_path), model)
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    assert cb._restore_from_disk(trainer) is True
    _assert_state_equal(_state_of(trainer.model), best, "compile 包装恢复")


@pytest.mark.unit
def test_restore_from_disk_without_wrapper_regression(tmp_path):
    """无包装模型的既有行为回归：逐张量与 best 一致。"""
    best = _state_of(_make_model(seed=0))
    _write_best(str(tmp_path), best)
    model = _make_model(seed=3)
    _mutate(model)

    trainer = _StubTrainer(str(tmp_path), model)
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    assert cb._restore_from_disk(trainer) is True
    _assert_state_equal(_state_of(trainer.model), best, "无包装恢复")


@pytest.mark.unit
def test_restore_from_disk_reports_error_when_no_keys_match(tmp_path):
    """键完全对不上时必须明确报错返回 False，而不是 strict=False 静默成功。"""
    _write_best(str(tmp_path), {"totally.unrelated.weight": torch.zeros(3, 3)})
    model = _make_model(seed=4)
    before = _state_of(model)

    trainer = _StubTrainer(str(tmp_path), model)
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    assert cb._restore_from_disk(trainer) is False
    # 覆盖率过低时不得写入半套权重
    _assert_state_equal(_state_of(trainer.model), before, "低覆盖率恢复")

    errors = trainer.logger.text("error")
    assert "匹配" in errors and "覆盖率" in errors, f"未给出清晰错误：{errors!r}"


@pytest.mark.unit
def test_restore_snapshot_with_compile_wrapper(tmp_path):
    """内存快照路径同样按未包装模型逐张量恢复（早停触发时）。"""
    trainer = _StubTrainer(str(tmp_path), _FakeCompile(_make_model(seed=5)))
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)

    cb.on_epoch_end(trainer, 0, {"val_loss": 1.0})  # 首次改善 → 内存快照
    snapshot = _state_of(trainer.model)
    _mutate(trainer.model)
    cb.on_epoch_end(trainer, 1, {"val_loss": 2.0})  # 未改善触发早停 → 恢复快照

    assert trainer.stop_training is True
    _assert_state_equal(_state_of(trainer.model), snapshot, "compile 包装快照恢复")


@pytest.mark.unit
def test_on_train_end_is_noop_for_single_process():
    """单进程下 on_train_end 不广播、不抛错。"""
    trainer = _StubTrainer(None, _make_model(seed=6))
    cb = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
    cb.on_train_end(trainer)
    assert trainer.stop_training is False


# ---------------------------------------------------------------------------
# CPU gloo 2 进程：rank0 恢复后广播，各 rank 权重与 best.pt 逐一致且不 hang
# ---------------------------------------------------------------------------
_WORKER_SCRIPT = textwrap.dedent("""
    import json
    import os
    import sys

    import torch
    import torch.distributed as dist

    sys.path.insert(0, os.environ["DVX_REPO_ROOT"])

    from tests.fixtures.isolated_models import (
        IsolatedSimpleCNN,
        register_isolated_models,
        unregister_isolated_models,
    )
    from dvisionix.training.callbacks import EarlyStopping
    from dvisionix.training.trainer import _unwrap_module


    class _RecordingLogger:
        def debug(self, msg):
            pass

        def info(self, msg):
            pass

        def warning(self, msg):
            pass

        def error(self, msg):
            print(f"[rank{rank}] ERROR: {msg}", flush=True)


    class _MiniTrainer:
        def __init__(self, model, work_dir, rank):
            self.model = model
            self.work_dir = work_dir
            self.rank = rank
            self.is_distributed = True
            self.stop_training = False
            self.logger = _RecordingLogger()

        def _is_rank0(self):
            return self.rank == 0


    rank = int(os.environ["RANK"])
    work_dir = os.environ["DVX_WORK_DIR"]
    dist.init_process_group(
        "gloo",
        init_method=os.environ["DVX_INIT_FILE"],
        rank=rank,
        world_size=int(os.environ["WORLD_SIZE"]),
    )
    try:
        register_isolated_models()
        torch.manual_seed(0)
        model = IsolatedSimpleCNN(num_classes=3, in_channels=3)
        # 真实 DDP 包装：state_dict 键带 module. 前缀（BUG-029 的触发条件）
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        unwrapped = _unwrap_module(ddp_model)

        best_path = os.path.join(work_dir, "checkpoints", "best.pt")
        if rank == 0:
            os.makedirs(os.path.dirname(best_path), exist_ok=True)
            torch.save(
                {
                    "model_state_dict": {
                        k: v.detach().cpu().clone() for k, v in unwrapped.state_dict().items()
                    }
                },
                best_path,
            )
        dist.barrier()

        # 模拟「best.pt 之后又训了几个 epoch」：各 rank 都偏离 best（rank0 也必须真正恢复）
        with torch.no_grad():
            for param in unwrapped.parameters():
                param.add_(1.0)

        trainer = _MiniTrainer(ddp_model, work_dir, rank)
        early = EarlyStopping(monitor="val_loss", patience=1, restore_best_weights=True)
        # resume 场景：本进程没有内存快照，只能回退磁盘 best.pt
        early.best_weights = None
        early.best_value = 0.0
        early.wait = 0
        early.on_epoch_end(trainer, 0, {"val_loss": 1.0})   # rank0 触发早停并恢复
        early.on_train_end(trainer)                          # 所有 rank 参与广播

        best = torch.load(best_path, map_location="cpu", weights_only=False)["model_state_dict"]
        state = {k: v.detach().cpu() for k, v in _unwrap_module(ddp_model).state_dict().items()}
        matches = {
            key: bool(torch.equal(state[key].to(best[key].dtype), best[key])) for key in best
        }
        checksum = float(sum(float(p.detach().sum()) for p in unwrapped.parameters()))
        with open(
            os.path.join(work_dir, f"rank{rank}_restore.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(
                {
                    "rank": rank,
                    "matches": matches,
                    "all_match": all(matches.values()),
                    "checksum": checksum,
                },
                handle,
            )
        dist.barrier()
    finally:
        unregister_isolated_models()
        dist.destroy_process_group()
    """)


def _run_two_rank_restore(work_dir: str, init_file: str) -> None:
    """起两个 gloo 进程执行「rank0 从 best.pt 恢复 → 广播 → 各 rank 校验」。"""
    script_path = os.path.join(work_dir, "_ddp_restore_worker.py")
    os.makedirs(work_dir, exist_ok=True)
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write(_WORKER_SCRIPT)

    env_base = dict(os.environ)
    env_base.update(
        {
            "DVX_INIT_FILE": f"file://{init_file}",
            "DVX_WORK_DIR": work_dir,
            "DVX_REPO_ROOT": REPO_ROOT,
        }
    )
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env_base.pop(key, None)

    processes = []
    for rank in (0, 1):
        env = dict(env_base)
        env["RANK"] = str(rank)
        env["WORLD_SIZE"] = "2"
        processes.append(
            subprocess.Popen(
                [sys.executable, script_path],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=REPO_ROOT,
            )
        )
    for rank, process in enumerate(processes):
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            for other in processes:
                other.kill()
            raise AssertionError(f"rank{rank} 超时（疑似集合通信 hang）")
        assert process.returncode == 0, (
            f"rank{rank} 退出码 {process.returncode}\n"
            f"stdout:\n{stdout.decode('utf-8', 'replace')}\n"
            f"stderr:\n{stderr.decode('utf-8', 'replace')}"
        )


@pytest.mark.ddp
def test_two_rank_gloo_restore_syncs_all_ranks(tmp_path):
    """2-rank CPU gloo：rank0 从 best.pt 恢复后，各 rank 权重与 best 逐张量一致。"""
    work_dir = str(tmp_path / "run")
    _run_two_rank_restore(work_dir, os.path.join(work_dir, "gloo_init"))

    results = {}
    for rank in (0, 1):
        path = os.path.join(work_dir, f"rank{rank}_restore.json")
        assert os.path.exists(path), f"rank{rank} 未回传结果（疑似 hang）"
        with open(path, encoding="utf-8") as handle:
            results[rank] = json.load(handle)

    for rank, result in results.items():
        assert result["all_match"], f"rank{rank} 恢复后仍与 best.pt 不一致：{result['matches']}"
    assert results[0]["checksum"] == pytest.approx(
        results[1]["checksum"], abs=1e-9
    ), f"各 rank 权重未同步：rank0={results[0]['checksum']} rank1={results[1]['checksum']}"
