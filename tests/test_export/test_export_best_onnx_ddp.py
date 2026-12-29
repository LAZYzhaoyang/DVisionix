# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-010 回归测试：DDP 下 export_best_onnx 仅 rank0 写 ONNX/sidecar。
"""BUG-010 回归测试：DDP 下 ``export_best_onnx`` 仅 rank0 导出。

历史缺陷：``tools/train.py`` 训练结束后**所有 rank** 都调用 ``export_best_onnx``，
并发写同一个 ``best.onnx`` / ``best.onnx.json`` → 文件截断/损坏，导出产物不可用
（``DR-ART-07``）。

本文件覆盖：

- 单测：``torch.distributed`` 已初始化时，rank≠0 跳过导出（不调用 exporter、不写文件、
  返回 None），rank0 正常导出；未初始化（单进程）行为不变；
- ``@pytest.mark.slow`` 的 CPU gloo 2 进程用例：两个真实进程共享临时 work_dir 调用
  ``export_best_onnx``，断言只有 rank0 写出一份可被 onnxruntime 加载的 ONNX + sidecar。
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch = pytest.importorskip("torch")

from dvisionix.config import Config
from tests.fixtures.isolated_models import IsolatedSimpleCNN

IMAGE_SIZE = 32
NUM_CLASSES = 3


def _make_cfg() -> Config:
    return Config(
        {
            "task_type": "classification",
            "model": {
                "type": "isolated_simple_cnn",
                "num_classes": NUM_CLASSES,
                "in_channels": 3,
            },
            "data": {"image_size": IMAGE_SIZE},
        }
    )


def _write_best_checkpoint(work_dir: str) -> str:
    ckpt_dir = os.path.join(work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_pt = os.path.join(ckpt_dir, "best.pt")
    model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
    torch.save({"model_state_dict": model.state_dict()}, best_pt)
    return best_pt


def _patch_dist(monkeypatch, initialized: bool, rank: int = 0):
    """把 ``torch.distributed`` 伪装成 DDP 状态（不真正建进程组）。"""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)


# ---------------------------------------------------------------------------
# 单测：rank0 守卫
# ---------------------------------------------------------------------------


class TestRankGuardUnit:
    def test_is_rank0_process_semantics(self, monkeypatch):
        from tools import train as train_tool

        _patch_dist(monkeypatch, initialized=False)
        assert train_tool._is_rank0_process() is True
        _patch_dist(monkeypatch, initialized=True, rank=0)
        assert train_tool._is_rank0_process() is True
        _patch_dist(monkeypatch, initialized=True, rank=1)
        assert train_tool._is_rank0_process() is False

    def test_non_rank0_skips_export(self, tmp_path, monkeypatch):
        from tools import train as train_tool

        work_dir = str(tmp_path)
        _write_best_checkpoint(work_dir)
        _patch_dist(monkeypatch, initialized=True, rank=1)
        calls = []

        def _forbidden_build_exporter(*args, **kwargs):
            calls.append(1)
            raise RuntimeError("rank1 不得调用导出器")

        monkeypatch.setattr("dvisionix.export.build_exporter", _forbidden_build_exporter)

        logs = []

        class _Logger:
            def info(self, message):
                logs.append(message)

            def warning(self, message):  # pragma: no cover - 守卫分支不应告警
                logs.append(message)

        result = train_tool.export_best_onnx(_make_cfg(), work_dir, logger=_Logger())

        assert result is None
        assert calls == [], "rank≠0 进程不应调用 export_best_onnx 的导出路径"
        assert not os.path.exists(os.path.join(work_dir, "best.onnx"))
        assert not os.path.exists(os.path.join(work_dir, "best.onnx.json"))
        assert any("rank0" in message or "rank 0" in message for message in logs)

    def test_rank0_still_exports_when_ddp_initialized(self, tmp_path, monkeypatch):
        pytest.importorskip("onnx")
        from tools import train as train_tool

        work_dir = str(tmp_path)
        _write_best_checkpoint(work_dir)
        _patch_dist(monkeypatch, initialized=True, rank=0)

        out = train_tool.export_best_onnx(_make_cfg(), work_dir)

        assert out is not None
        assert out.endswith("best.onnx")
        assert os.path.exists(out)
        assert os.path.exists(out + ".json")

    def test_single_process_behaviour_unchanged(self, tmp_path, monkeypatch):
        pytest.importorskip("onnx")
        from tools import train as train_tool

        work_dir = str(tmp_path)
        _write_best_checkpoint(work_dir)
        _patch_dist(monkeypatch, initialized=False)

        out = train_tool.export_best_onnx(_make_cfg(), work_dir)
        assert out is not None and os.path.exists(out)


# ---------------------------------------------------------------------------
# CPU gloo 2 进程：共享 work_dir，只有 rank0 写出一份可用 ONNX
# ---------------------------------------------------------------------------

_WORKER_SCRIPT = textwrap.dedent("""
    import json
    import os
    import sys

    import torch
    import torch.distributed as dist

    # gloo 初始化（file:// 方式，不依赖网络端口）；file rendezvous 需显式 rank/world_size
    dist.init_process_group(
        "gloo",
        init_method=os.environ["DVX_INIT_FILE"],
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
    )

    sys.path.insert(0, os.environ["DVX_REPO_ROOT"])
    from dvisionix.config import Config
    from tests.fixtures.isolated_models import isolated_model_registry
    from tools import train as train_tool

    work_dir = os.environ["DVX_WORK_DIR"]
    with isolated_model_registry():
        cfg = Config(
            {
                "task_type": "classification",
                "model": {"type": "isolated_simple_cnn", "num_classes": 3, "in_channels": 3},
                "data": {"image_size": 32},
            }
        )
        result = train_tool.export_best_onnx(cfg, work_dir)
    with open(
        os.path.join(work_dir, f"rank{os.environ['RANK']}_result.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump({"rank": int(os.environ["RANK"]), "result": result}, handle)
    # 所有 rank 都调用了导出函数，barrier 保证 rank0 导出期间 rank1 不提前退出
    dist.barrier()
    dist.destroy_process_group()
    """)


def _run_ddp_export(work_dir: str, init_file: str) -> None:
    """起两个 gloo 进程，每个进程都调用 export_best_onnx。"""
    script_path = os.path.join(work_dir, "_ddp_export_worker.py")
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write(_WORKER_SCRIPT)

    env_base = dict(os.environ)
    env_base.update(
        {
            "DVX_INIT_FILE": f"file://{init_file}",
            "DVX_WORK_DIR": work_dir,
            "DVX_REPO_ROOT": ROOT,
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29517",
        }
    )
    env_base.pop("LOCAL_RANK", None)
    env_base.pop("RANK", None)
    env_base.pop("WORLD_SIZE", None)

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
                cwd=ROOT,
            )
        )
    for rank, process in enumerate(processes):
        stdout, stderr = process.communicate(timeout=180)
        assert process.returncode == 0, (
            f"rank{rank} 退出码 {process.returncode}\n"
            f"stdout:\n{stdout.decode('utf-8', 'replace')}\n"
            f"stderr:\n{stderr.decode('utf-8', 'replace')}"
        )


@pytest.mark.slow
@pytest.mark.ddp
def test_gloo_two_ranks_only_rank0_writes_onnx(tmp_path):
    """两 rank 共享 work_dir：rank1 跳过，rank0 写出一份可加载的 ONNX。"""
    onnx = pytest.importorskip("onnx")  # noqa: F841
    onnxruntime = pytest.importorskip("onnxruntime")

    work_dir = str(tmp_path / "run")
    os.makedirs(work_dir)
    _write_best_checkpoint(work_dir)
    _run_ddp_export(work_dir, os.path.join(work_dir, "gloo_init"))

    with open(os.path.join(work_dir, "rank0_result.json"), encoding="utf-8") as handle:
        rank0 = json.load(handle)
    with open(os.path.join(work_dir, "rank1_result.json"), encoding="utf-8") as handle:
        rank1 = json.load(handle)

    assert rank0["result"] is not None and rank0["result"].endswith("best.onnx")
    assert rank1["result"] is None, "rank1 必须跳过导出（返回 None）"

    onnx_path = os.path.join(work_dir, "best.onnx")
    sidecar_path = onnx_path + ".json"
    assert os.path.exists(onnx_path)
    assert os.path.exists(sidecar_path), "sidecar best.onnx.json 必须存在（DR-ART-07）"

    with open(sidecar_path, encoding="utf-8") as handle:
        sidecar = json.load(handle)
    assert sidecar["format"] == "onnx"
    assert sidecar["path"].endswith("best.onnx")

    # onnxruntime 能加载并做一次推理；数值与 PyTorch eval 对齐
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    feed = {input_name: torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).numpy()}
    ort_output = session.run(None, feed)[0]

    model = IsolatedSimpleCNN(num_classes=NUM_CLASSES, in_channels=3)
    state = torch.load(os.path.join(work_dir, "checkpoints", "best.pt"), map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    with torch.no_grad():
        torch_output = model(torch.from_numpy(feed[input_name])).numpy()
    assert ort_output.shape == torch_output.shape
    assert float(abs(ort_output - torch_output).max()) < 1e-4
