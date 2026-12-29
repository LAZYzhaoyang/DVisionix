# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T AC-01 pair_task 装配/评价/恢复/CLI 与显式插件边界测试（仓内 fixture）。
"""S1-T AC-01 pair_task: no image/num_classes, explicit plugin, train/eval/resume."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from dvisionix import extensions
from dvisionix.assembly import evaluate_from_config, train_from_config
from dvisionix.errors import CheckpointError, ExtensionError
from dvisionix.training import Trainer

pytestmark = pytest.mark.integration

PAIR_PLUGIN = Path(__file__).resolve().parents[1] / "fixtures" / "s1t_pair_plugin.py"
MODEL_CFG = {
    "type": "shared_tower_model",
    "encoder": {
        "role": "block",
        "type": "sequential",
        "stages": [
            {
                "role": "operator",
                "type": "conv2d",
                "in_channels": 3,
                "out_channels": 8,
                "kernel_size": 3,
                "padding": 1,
            },
            {"role": "operator", "type": "relu"},
        ],
    },
    "stages": [
        {"role": "adapter", "type": "global_avg_pool"},
        {"role": "adapter", "type": "linear_projection", "out_features": 4},
    ],
    "inputs": ["query", "reference"],
}


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def _write_pair_data(root: Path, *, train: int = 10, val: int = 7) -> Path:
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261229)
    for index in range(12):
        image = Image.new("RGB", (8, 8))
        pixels = image.load()
        for y in range(8):
            for x in range(8):
                pixels[x, y] = (
                    (index * 19 + x * 7) % 256,
                    (index * 23 + y * 11) % 256,
                    (index * 29 + x * 3 + y * 5) % 256,
                )
        image.save(images / f"img_{index:02d}.png")
    for split, count in (("train", train), ("val", val)):
        rows = []
        for index in range(count):
            left = (index * 3 + (0 if split == "train" else 1)) % 12
            right = (index * 5 + 4 + (0 if split == "train" else 1)) % 12
            relation = 1 if index % 2 == 0 else 0
            if relation == 0:
                right = (left + 1 + index % 3) % 12
            rows.append(
                {
                    "sample_id": f"{split}_{index:03d}",
                    "left": f"images/img_{left:02d}.png",
                    "right": f"images/img_{right:02d}.png",
                    "relation": relation,
                }
            )
        rng.shuffle(rows)
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
    return root


def _write_config(tmp_path: Path, data_root: Path, *, epochs: int = 2, batch_size: int = 4) -> Path:
    config = {
        "task_type": "pair_task",
        "experiment_name": "s1t_pair_unit",
        "model": MODEL_CFG,
        "data": {"dataset": "pair_custom", "root": str(data_root), "image_size": 8},
        "training": {
            "num_epochs": epochs,
            "batch_size": batch_size,
            "num_workers": 0,
            "seed": 42,
            "device": "cpu",
            "strategy": "none",
            "amp": False,
            "optimizer": {"type": "adam", "lr": 0.02, "weight_decay": 0.0},
            "scheduler": {"type": "cosine", "T_max": 2},
            "early_stopping": {"enabled": False},
            "log_interval": 99,
        },
        "checkpoint": {"save_best_only": True, "save_last": True},
    }
    path = tmp_path / "pair.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _find_run(base: Path) -> Path:
    runs = [p for p in (base / "s1t_pair_unit").iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    return runs[0]


def test_pair_task_python_train_validate_evaluate_invariance(tmp_path):
    data = _write_pair_data(tmp_path / "data")
    cfg = _write_config(tmp_path, data, epochs=2, batch_size=4)
    base = tmp_path / "runs"
    result = train_from_config(cfg, plugins=[PAIR_PLUGIN], work_dir=str(base), config_path=str(cfg))
    run = Path(result["work_dir"])
    assert run.parent.name == "s1t_pair_unit"
    assert result["extensions_path"] == str(run / "extensions.json")
    sidecar = json.loads((run / "extensions.json").read_text(encoding="utf-8"))
    assert sidecar["schema_version"] == 1
    assert sidecar["task"]["name"] == "pair_task"
    assert sidecar["task"]["class_policy"] == "none"
    assert [p["origin"] for p in sidecar["plugins"]] == [str(PAIR_PLUGIN.resolve())]
    assert sidecar["plugins"][0]["sha256"]
    assert "entry file provenance only" in sidecar["scope"]
    # no image/num_classes: adapter does not invent a class space.
    assert not hasattr(result["trainer"].task, "num_classes")
    assert result["trainer"].task.class_policy.mode == "none"

    trainer = result["trainer"]
    model = result["model"]
    assert isinstance(trainer, Trainer)
    # Trainer.validate signature/result unchanged; evaluator shared with evaluate.
    validate_metrics = trainer.validate(model)
    report_same = trainer.evaluate(model)
    assert isinstance(validate_metrics, dict)
    assert report_same.sample_count == 7
    assert report_same.metrics["accuracy"] == pytest.approx(validate_metrics["accuracy"])
    assert len(report_same.sample_ids) == len(set(report_same.sample_ids)) == 7
    assert report_same.protocol is not None and report_same.protocol.model_id

    checkpoint = run / "checkpoints" / "best.pt"
    # Full Trainer checkpoint requires explicit trusted for the new evaluate path.
    with pytest.raises(CheckpointError, match="trusted"):
        evaluate_from_config(cfg, str(checkpoint), plugins=[PAIR_PLUGIN], trusted=False)
    report = evaluate_from_config(cfg, str(checkpoint), plugins=[PAIR_PLUGIN], trusted=True)
    assert report.sample_count == 7 and len(report.sample_ids) == 7
    assert report.protocol is not None
    assert report.protocol.split == "val"
    assert report.protocol.data_fingerprint.startswith("sha256:")
    assert report.protocol.plugin_fingerprint
    assert report.protocol.preprocessing_id.startswith("extension-data:")

    # Batch-size change (4 -> 3, non-divisible tail) must not change full metrics/coverage.
    report_3 = evaluate_from_config(
        cfg,
        str(checkpoint),
        plugins=[PAIR_PLUGIN],
        trusted=True,
        cfg_options=["training.batch_size=3"],
    )
    assert report_3.metrics == pytest.approx(report.metrics)
    assert report_3.sample_count == report.sample_count == 7
    assert report_3.sample_ids == report.sample_ids
    assert report_3.protocol == report.protocol

    # Pure model state_dict works in safe mode without --trusted.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    state_path = tmp_path / "state.pt"
    torch.save(state, state_path)
    safe_report = evaluate_from_config(cfg, str(state_path), plugins=[PAIR_PLUGIN], trusted=False)
    assert safe_report.metrics == pytest.approx(report.metrics)
    assert safe_report.sample_count == report.sample_count


def test_pair_task_cli_train_and_evaluate_share_backend(tmp_path, monkeypatch, capsys):
    from tools import evaluate as evaluate_tool
    from tools import train as train_tool

    data = _write_pair_data(tmp_path / "data")
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=4)
    base = tmp_path / "runs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tools/train.py",
            "--config",
            str(cfg),
            "--plugin",
            str(PAIR_PLUGIN),
            "--work-dir",
            str(base),
        ],
    )
    train_tool.main()
    run = _find_run(base)
    assert (run / "extensions.json").is_file()
    checkpoint = run / "checkpoints" / "last.pt"
    capsys.readouterr()  # discard training CLI logs; evaluate stdout must be pure JSON
    code = evaluate_tool.main(
        [
            "--config",
            str(cfg),
            "--checkpoint",
            str(checkpoint),
            "--plugin",
            str(PAIR_PLUGIN),
            "--trusted",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_count"] == 7
    assert payload["protocol"]["split"] == "val"
    assert payload["protocol"]["extra"]["task_type"] == "pair_task"
    assert "accuracy" in payload["metrics"]


def test_extension_resume_requires_matching_original_sidecar(tmp_path):
    data = _write_pair_data(tmp_path / "data")
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=3)
    base = tmp_path / "runs"
    result = train_from_config(cfg, plugins=[PAIR_PLUGIN], work_dir=str(base), config_path=str(cfg))
    run = Path(result["work_dir"])
    checkpoint = run / "checkpoints" / "last.pt"
    # Same-run resume with explicit re-authorized plugin and matching sidecar is accepted.
    resumed = train_from_config(
        cfg,
        plugins=[PAIR_PLUGIN],
        work_dir=str(base),
        resume="auto",
        config_path=str(cfg),
    )
    assert resumed["resume_from"] == str(checkpoint)

    # Copy checkpoint into another run dir without its sidecar: target workdir's
    # valid sidecar must not be used as provenance for the selected checkpoint.
    copied = tmp_path / "copied_run" / "checkpoints" / "last.pt"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(checkpoint.read_bytes())
    target = tmp_path / "target_work"
    (target / "s1t_pair_unit").mkdir(parents=True)
    # put a misleading sidecar in the target workdir itself
    (target / "s1t_pair_unit" / "extensions.json").write_text(
        (run / "extensions.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ExtensionError, match="extensions.json"):
        train_from_config(
            cfg,
            plugins=[PAIR_PLUGIN],
            work_dir=str(target),
            resume=str(copied),
        )

    # Source/version/hash mismatch is rejected before reading training state.
    modified_plugin = tmp_path / "pair_plugin_modified.py"
    modified_plugin.write_text(
        PAIR_PLUGIN.read_text(encoding="utf-8") + "\n# modified entry file\n",
        encoding="utf-8",
    )
    extensions._reset_for_tests()
    with pytest.raises(ExtensionError, match="来源/版本不匹配"):
        train_from_config(
            cfg,
            plugins=[modified_plugin],
            work_dir=str(tmp_path / "third"),
            resume=str(checkpoint),
        )

    # Missing sidecar + corrupt checkpoint: provenance rejection happens before state load.
    extensions._reset_for_tests()
    corrupt = tmp_path / "no_sidecar" / "checkpoints" / "last.pt"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a torch checkpoint")
    with pytest.raises(ExtensionError, match="extensions.json"):
        train_from_config(
            cfg,
            plugins=[PAIR_PLUGIN],
            work_dir=str(tmp_path / "fourth"),
            resume=str(corrupt),
        )


def test_extension_ddp_rejected_before_build(tmp_path):
    data = _write_pair_data(tmp_path / "data")
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=2)
    with pytest.raises(ExtensionError, match="DDP"):
        train_from_config(
            cfg,
            plugins=[PAIR_PLUGIN],
            work_dir=str(tmp_path / "runs"),
            devices="0,1",
        )


def test_builtin_run_does_not_write_extensions_sidecar(tmp_path):
    cfg = {
        "task_type": "classification",
        "experiment_name": "s1t_builtin_sidecar",
        "model": {
            "type": "linear_classifier",
            "num_classes": 2,
            "backbone": {"type": "mobilenetv3_backbone", "features_only": False, "width_mult": 0.5},
        },
        "data": {"dataset": "synthetic", "image_size": 16, "num_samples": 8, "val_samples": 4},
        "training": {
            "num_epochs": 1,
            "batch_size": 4,
            "num_workers": 0,
            "device": "cpu",
            "strategy": "none",
            "seed": 42,
            "early_stopping": {"enabled": False},
            "log_interval": 99,
        },
        "checkpoint": {"save_best_only": True, "save_last": True},
    }
    base = tmp_path / "runs"
    result = train_from_config(cfg, work_dir=str(base))
    run = Path(result["work_dir"])
    assert result["extensions_path"] is None
    assert not (run / "extensions.json").exists()
    assert "extensions" not in {p.name for p in run.iterdir()}


def test_builtin_train_evaluate_unchanged_without_sidecar(tmp_path):
    config = (
        Path(__file__).resolve().parents[2] / "configs" / "classification" / "demo_synthetic.yaml"
    )
    options = ["training.num_epochs=1"]
    base = tmp_path / "builtin"
    result = train_from_config(
        str(config), work_dir=str(base), cfg_options=options, config_path=str(config)
    )
    assert result["extensions_path"] is None
    run = Path(result["work_dir"])
    assert not (run / "extensions.json").exists()

    # Full Trainer checkpoint still requires explicit trust on the new evaluate path.
    from dvisionix.errors import CheckpointError

    with pytest.raises(CheckpointError, match="trusted"):
        evaluate_from_config(
            str(config),
            str(run / "checkpoints" / "last.pt"),
            cfg_options=options,
            config_path=str(config),
        )
    report = evaluate_from_config(
        str(config),
        str(run / "checkpoints" / "last.pt"),
        trusted=True,
        cfg_options=options,
        work_dir=str(tmp_path / "eval"),
        config_path=str(config),
    )
    assert report.sample_count == 32
    assert report.metadata["evaluator"] == "builtin"
    assert report.metadata["task_type"] == "ClassificationTask"
    assert "accuracy" in report.metrics


def test_extension_evaluator_contract_errors_and_state_mismatch(tmp_path):
    data = _write_pair_data(tmp_path / "data", train=6, val=4)
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=2)
    result = train_from_config(
        cfg, plugins=[PAIR_PLUGIN], work_dir=str(tmp_path / "runs"), config_path=str(cfg)
    )
    checkpoint = str(Path(result["work_dir"]) / "checkpoints" / "last.pt")
    base_text = PAIR_PLUGIN.read_text(encoding="utf-8")
    make_evaluator_line = "def make_evaluator(task, protocol):\n    return PairEvaluator()"
    assert make_evaluator_line in base_text

    cases = {
        "wrong_type": "return {'accuracy': 0.5}",
        "count_mismatch": (
            "return EvaluationReport(metrics={'accuracy': 1.0}, sample_count=99, "
            "protocol=getattr(self, 'protocol', None))"
        ),
        "duplicate_ids": (
            "return EvaluationReport(metrics={'accuracy': 1.0}, sample_count=2, "
            "sample_ids=('dup', 'dup'), protocol=getattr(self, 'protocol', None))"
        ),
        "ids_count_mismatch": (
            "return EvaluationReport(metrics={'accuracy': 1.0}, sample_count=2, "
            "sample_ids=('only_one',), protocol=getattr(self, 'protocol', None))"
        ),
    }
    for name, body in cases.items():
        text = base_text.replace(
            make_evaluator_line,
            "class _BadEvaluator(PairEvaluator):\n"
            "    def finalize(self):\n"
            f"        {body}\n\n"
            + make_evaluator_line.replace("PairEvaluator()", "_BadEvaluator()"),
        )
        plugin = tmp_path / f"pair_plugin_{name}.py"
        plugin.write_text(text, encoding="utf-8")
        extensions._reset_for_tests()
        with pytest.raises(ExtensionError):
            evaluate_from_config(str(cfg), checkpoint, plugins=[plugin], trusted=True)
        assert extensions._get_descriptor("pair_task") is not None

    # validation_step without records must fail before the evaluator can update.
    no_records_text = base_text.replace(
        'return {"loss": loss, "acc": accuracy, "records": records}',
        'return {"loss": loss, "acc": accuracy}',
    )
    assert no_records_text != base_text
    plugin = tmp_path / "pair_plugin_no_records.py"
    plugin.write_text(no_records_text, encoding="utf-8")
    extensions._reset_for_tests()
    with pytest.raises(ExtensionError, match="records"):
        evaluate_from_config(str(cfg), checkpoint, plugins=[plugin], trusted=True)

    # Pure state dict with incompatible keys gives CheckpointError, not a raw KeyError.
    bad_state = tmp_path / "bad_state.pt"
    torch.save({"not_a_weight": torch.zeros(1)}, bad_state)
    extensions._reset_for_tests()
    with pytest.raises(CheckpointError, match="结构不匹配"):
        evaluate_from_config(str(cfg), str(bad_state), plugins=[PAIR_PLUGIN])


def test_extension_legacy_training_resume_from_is_gated_early(tmp_path, monkeypatch):
    import dvisionix.assembly as assembly_module
    from dvisionix.errors import ConfigError

    data = _write_pair_data(tmp_path / "data", train=6, val=4)
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=2)
    source = train_from_config(
        cfg, plugins=[PAIR_PLUGIN], work_dir=str(tmp_path / "source"), config_path=str(cfg)
    )
    source_run = Path(source["work_dir"])
    checkpoint = source_run / "checkpoints" / "last.pt"
    assert checkpoint.is_file() and (source_run / "extensions.json").is_file()

    def _legacy_config(resume_from, name):
        payload = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        payload["training"]["resume_from"] = str(resume_from)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return path

    def _boom(*args, **kwargs):
        raise AssertionError("extension resume gate must run before data/model/state preparation")

    monkeypatch.setattr(assembly_module, "_build_extension_loaders", _boom)
    monkeypatch.setattr(assembly_module, "build_model", _boom)
    monkeypatch.setattr(assembly_module, "build_trainer", _boom)

    # Valid checkpoint copied to a run without its provenance sidecar.
    detached_run = tmp_path / "detached"
    detached_ckpt = detached_run / "checkpoints" / "last.pt"
    detached_ckpt.parent.mkdir(parents=True)
    detached_ckpt.write_bytes(checkpoint.read_bytes())
    target = tmp_path / "target_missing"
    with pytest.raises(ExtensionError, match="extensions.json"):
        train_from_config(
            _legacy_config(detached_ckpt, "legacy_missing"),
            plugins=[PAIR_PLUGIN],
            work_dir=str(target),
        )
    assert not target.exists()

    # Source entry hash mismatch: original checkpoint/sidecar + modified plugin.
    modified_plugin = tmp_path / "pair_plugin_modified.py"
    modified_plugin.write_text(
        PAIR_PLUGIN.read_text(encoding="utf-8") + "\n# task-23 legacy resume mismatch\n",
        encoding="utf-8",
    )
    extensions._reset_for_tests()
    target = tmp_path / "target_mismatch"
    with pytest.raises(ExtensionError, match="来源/版本不匹配"):
        train_from_config(
            _legacy_config(checkpoint, "legacy_mismatch"),
            plugins=[modified_plugin],
            work_dir=str(target),
        )
    assert not target.exists()

    # supports_resume=false must reject the legacy fallback too.
    no_resume_plugin = tmp_path / "pair_plugin_no_resume.py"
    no_resume_plugin.write_text(
        PAIR_PLUGIN.read_text(encoding="utf-8").replace(
            "supports_resume=True", "supports_resume=False"
        ),
        encoding="utf-8",
    )
    extensions._reset_for_tests()
    target = tmp_path / "target_no_resume"
    with pytest.raises(ExtensionError, match="supports_resume"):
        train_from_config(
            _legacy_config(checkpoint, "legacy_no_resume"),
            plugins=[no_resume_plugin],
            work_dir=str(target),
        )
    assert not target.exists()

    # Empty legacy value must not silently fall through to build_trainer fallback.
    extensions._reset_for_tests()
    target = tmp_path / "target_empty"
    with pytest.raises(ConfigError, match="training.resume_from"):
        train_from_config(
            _legacy_config("", "legacy_empty"),
            plugins=[PAIR_PLUGIN],
            work_dir=str(target),
        )
    assert not target.exists()


def test_extension_legacy_resume_selection_precedence(tmp_path, monkeypatch):
    import dvisionix.assembly as assembly_module

    data = _write_pair_data(tmp_path / "data", train=6, val=4)
    cfg = _write_config(tmp_path, data, epochs=1, batch_size=2)
    source = train_from_config(
        cfg, plugins=[PAIR_PLUGIN], work_dir=str(tmp_path / "source"), config_path=str(cfg)
    )
    source_checkpoint = Path(source["work_dir"]) / "checkpoints" / "last.pt"

    def _copy_checkpoint(name):
        path = tmp_path / name / "checkpoints" / "last.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(source_checkpoint.read_bytes())
        return path

    legacy_path = _copy_checkpoint("legacy_run")
    explicit_path = _copy_checkpoint("explicit_run")
    top_resume_path = _copy_checkpoint("top_resume_run")

    def _boom(*args, **kwargs):
        raise AssertionError("resume selection should fail at the provenance gate")

    monkeypatch.setattr(assembly_module, "_build_extension_loaders", _boom)
    monkeypatch.setattr(assembly_module, "build_model", _boom)
    monkeypatch.setattr(assembly_module, "build_trainer", _boom)

    def _write_legacy_and_top(resume_from, top_resume, name):
        payload = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        payload["training"]["resume_from"] = str(resume_from)
        if top_resume is not None:
            payload["resume"] = str(top_resume)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return path

    # Explicit resume argument wins over legacy (and even an invalid legacy value).
    target = tmp_path / "target_arg"
    with pytest.raises(ExtensionError, match="extensions.json") as excinfo:
        train_from_config(
            _write_legacy_and_top("", None, "precedence_arg"),
            plugins=[PAIR_PLUGIN],
            resume=str(explicit_path),
            work_dir=str(target),
        )
    assert "explicit_run" in str(excinfo.value)
    assert not target.exists()

    # Top-level config resume wins over legacy/training.resume_from.
    target = tmp_path / "target_top"
    with pytest.raises(ExtensionError, match="extensions.json") as excinfo:
        train_from_config(
            _write_legacy_and_top("", top_resume_path, "precedence_top"),
            plugins=[PAIR_PLUGIN],
            work_dir=str(target),
        )
    assert "top_resume_run" in str(excinfo.value)
    assert not target.exists()

    # With no explicit/top-level resume, the legacy fallback is selected and gated.
    target = tmp_path / "target_legacy"
    with pytest.raises(ExtensionError, match="extensions.json") as excinfo:
        train_from_config(
            _write_legacy_and_top(legacy_path, None, "precedence_legacy"),
            plugins=[PAIR_PLUGIN],
            work_dir=str(target),
        )
    assert "legacy_run" in str(excinfo.value)
    assert not target.exists()

    # --force does not silently bypass the builder's legacy fallback; it is gated too.
    target = tmp_path / "target_force"
    with pytest.raises(ExtensionError, match="extensions.json") as excinfo:
        train_from_config(
            _write_legacy_and_top(legacy_path, explicit_path, "precedence_force"),
            plugins=[PAIR_PLUGIN],
            force=True,
            work_dir=str(target),
        )
    assert "legacy_run" in str(excinfo.value)
    assert not target.exists()
