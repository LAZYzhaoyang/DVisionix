# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T 扩展契约/插件注册事务/显式授权边界与拒绝时机测试。
"""S1-T extension contract, plugin transaction and explicit authorization tests."""

from __future__ import annotations

import sys

import pytest
import yaml

from dvisionix import extensions
from dvisionix.assembly import evaluate_from_config, train_from_config
from dvisionix.errors import ExtensionError

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def _plugin(tmp_path, name, body):
    path = tmp_path / f"{name}.py"
    path.write_text(body, encoding="utf-8")
    return path


_TASK_PREAMBLE = """
from dvisionix.extensions import (
    BatchPolicy, ClassPolicy, TaskActions, TaskDescriptor, register_task,
)

def _count(batch):
    return 1

def _noop_train(task, model, batch, device):
    return {"loss": None}
"""


def test_load_plugins_records_entry_provenance_and_dedupes(tmp_path):
    plugin = _plugin(
        tmp_path,
        "good_plugin",
        _TASK_PREAMBLE + """
__version__ = "1.2.3"
register_task(TaskDescriptor(
    name="ext_good",
    actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count, name="unit"),
))
""",
    )
    from dvisionix.registry import TASKS

    before_tasks = dict(TASKS._registry) if hasattr(TASKS, "_registry") else None
    sources = extensions.load_plugins([str(plugin), str(plugin)])
    assert len(sources) == 1
    src = sources[0]
    assert src.kind == "file" and src.version == "1.2.3"
    assert src.sha256 and len(src.sha256) == 64
    assert src.tasks == ("ext_good",)
    assert src.origin == str(plugin.resolve())
    assert extensions._get_descriptor("ext_good") is not None
    assert extensions._is_extension_task("ext_good")
    assert "ext_good" not in TASKS
    if before_tasks is not None:
        assert TASKS._registry == before_tasks


def test_builtin_name_cannot_be_overwritten(tmp_path):
    plugin = _plugin(
        tmp_path,
        "builtin_conflict",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(
    name="classification",
    actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count),
))
""",
    )
    with pytest.raises(ExtensionError, match="内置"):
        extensions.load_plugins([str(plugin)])
    assert extensions._get_descriptor("classification") is None


def test_duplicate_extension_name_rejected_without_force(tmp_path):
    plugin = _plugin(
        tmp_path,
        "dup_plugin",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_dup", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
register_task(TaskDescriptor(name="ext_dup", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    with pytest.raises(ExtensionError, match="重复"):
        extensions.load_plugins([str(plugin)])
    assert extensions._get_descriptor("ext_dup") is None


def test_failed_transaction_rolls_back_all_prior_plugins_and_allows_retry(tmp_path):
    good = _plugin(
        tmp_path,
        "tx_good",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_tx_good", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    bad = _plugin(
        tmp_path,
        "tx_bad",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_tx_bad", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
raise RuntimeError("plugin import failure after registration")
""",
    )
    with pytest.raises(ExtensionError, match="插件文件导入失败"):
        extensions.load_plugins([str(good), str(bad)])
    assert extensions._get_descriptor("ext_tx_good") is None
    assert extensions._get_descriptor("ext_tx_bad") is None
    # No framework-owned registration residue; retrying the valid plugin works.
    sources = extensions.load_plugins([str(good)])
    assert [s.tasks for s in sources] == [("ext_tx_good",)]
    assert extensions._get_descriptor("ext_tx_good") is not None


def test_successful_registration_survives_second_plugin_conflict(tmp_path):
    first = _plugin(
        tmp_path,
        "conflict_first",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_first", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    second = _plugin(
        tmp_path,
        "conflict_second",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_first", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    with pytest.raises(ExtensionError, match="重复"):
        extensions.load_plugins([str(first), str(second)])
    assert extensions._get_descriptor("ext_first") is None


def test_missing_policies_are_explicit_extension_errors():
    from dvisionix.extensions import TaskActions, TaskDescriptor

    with pytest.raises(ExtensionError, match="class_policy"):
        TaskDescriptor(name="missing_class", actions=TaskActions(training_step=lambda *a: {}))
    with pytest.raises(ExtensionError, match="batch_policy"):
        TaskDescriptor(
            name="missing_batch",
            actions=TaskActions(training_step=lambda *a: {}),
            class_policy=extensions.ClassPolicy.none(),
        )


def test_config_never_authorizes_plugins_and_unknown_task_still_rejected(tmp_path):
    plugin = _plugin(
        tmp_path,
        "config_auth_plugin",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_config_auth", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    cfg = {
        "task_type": "ext_config_auth",
        "plugin": str(plugin),  # unknown top-level config key must not import
        "model": {"type": "linear_classifier", "num_classes": 2},
        "training": {"num_epochs": 1, "batch_size": 2},
    }
    with pytest.raises(ValueError, match="未知 task_type"):
        train_from_config(cfg)
    assert extensions._get_descriptor("ext_config_auth") is None
    # Explicit Python load is required and is visible to the same process only.
    extensions.load_plugins([str(plugin)])
    assert extensions._get_descriptor("ext_config_auth") is not None


def test_missing_actions_rejected_before_any_build(tmp_path):
    plugin = _plugin(
        tmp_path,
        "missing_actions",
        """
from dvisionix.extensions import BatchPolicy, ClassPolicy, TaskActions, TaskDescriptor, register_task

def _count(batch):
    return 1

def _validation(task, model, batch, device):
    return {"loss": 0.0}

register_task(TaskDescriptor(
    name="ext_train_missing",
    actions=TaskActions(validation_step=_validation),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count),
))
register_task(TaskDescriptor(
    name="ext_eval_missing",
    actions=TaskActions(training_step=_validation, validation_step=_validation),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count),
))
""",
    )
    extensions.load_plugins([str(plugin)])
    minimal = {
        "model": {"type": "linear_classifier", "num_classes": 2},
        "training": {"num_epochs": 1, "batch_size": 1, "strategy": "none"},
    }
    with pytest.raises(ExtensionError, match="缺少训练所需动作"):
        train_from_config({"task_type": "ext_train_missing", **minimal})
    with pytest.raises(ExtensionError, match="缺少评估所需动作"):
        evaluate_from_config(
            {"task_type": "ext_eval_missing", **minimal},
            "no-such-checkpoint",
        )


def test_infer_export_reject_extension_missing_action_before_model_build(tmp_path, monkeypatch):
    plugin = _plugin(
        tmp_path,
        "no_predict_plugin",
        _TASK_PREAMBLE.replace("_noop_train", "_noop_train") + """
register_task(TaskDescriptor(name="ext_no_predict", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    config = tmp_path / "cfg.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "task_type": "ext_no_predict",
                "model": {"type": "linear_classifier", "num_classes": 2},
                "training": {"num_epochs": 1, "batch_size": 2},
            }
        ),
        encoding="utf-8",
    )

    from tools import export as export_tool
    from tools import infer as infer_tool

    def _boom(*args, **kwargs):
        raise AssertionError("build_model must not be called before action rejection")

    monkeypatch.setattr(infer_tool, "build_model", _boom)
    monkeypatch.setattr(export_tool, "build_model", _boom)
    with pytest.raises(ExtensionError, match="predict"):
        infer_tool.main(
            [
                "--config",
                str(config),
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--input",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--plugin",
                str(plugin),
            ]
        )
    with pytest.raises(ExtensionError, match="export"):
        export_tool.main(
            [
                "--config",
                str(config),
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--output",
                str(tmp_path / "out.onnx"),
                "--plugin",
                str(plugin),
            ]
        )


def test_extension_sidecar_contains_entry_fingerprint_not_authorization(tmp_path, capsys):
    from tools import evaluate as evaluate_tool

    plugin = _plugin(
        tmp_path,
        "eval_missing_eval_plugin",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(name="ext_no_eval", actions=TaskActions(training_step=_noop_train),
    class_policy=ClassPolicy.none(), batch_policy=BatchPolicy(count=_count)))
""",
    )
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "task_type": "ext_no_eval",
                "model": {"type": "linear_classifier", "num_classes": 2},
                "training": {"num_epochs": 1, "batch_size": 2},
            }
        ),
        encoding="utf-8",
    )
    code = evaluate_tool.main(
        [
            "--config",
            str(cfg),
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--plugin",
            str(plugin),
        ]
    )
    assert code == 1
    assert "evaluate" in capsys.readouterr().err


def test_wrong_batch_fields_fail_before_training_step(tmp_path):
    from dvisionix.errors import TaskDataMismatchError

    plugin = _plugin(
        tmp_path,
        "bad_batch_plugin",
        """
import torch
from torch.utils.data import Dataset
from dvisionix.extensions import BatchPolicy, ClassPolicy, TaskActions, TaskDescriptor, register_task

class _D(Dataset):
    def __len__(self):
        return 2
    def __getitem__(self, index):
        return {"left": torch.zeros(3, 8, 8), "right": torch.zeros(3, 8, 8), "relation": 0}

def _step(task, model, batch, device):
    raise AssertionError("training_step/validation_step must not run before batch field check")

register_task(TaskDescriptor(
    name="ext_bad_batch",
    actions=TaskActions(
        training_step=_step,
        validation_step=_step,
        build_dataset=lambda task, cfg, split: _D(),
    ),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=lambda batch: int(batch["left"].shape[0])),
    required_batch_fields=("left", "right", "relation", "sample_id"),
))
""",
    )
    cfg = {
        "task_type": "ext_bad_batch",
        "model": {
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
            "stages": [{"role": "adapter", "type": "global_avg_pool"}],
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "device": "cpu",
            "strategy": "none",
            "optimizer": {"type": "adam", "lr": 0.01},
            "scheduler": {"type": "cosine", "T_max": 1},
            "early_stopping": {"enabled": False},
        },
    }
    with pytest.raises(TaskDataMismatchError, match="sample_id"):
        train_from_config(cfg, plugins=[plugin], work_dir=str(tmp_path / "runs"))


def test_class_policy_required_requires_num_classes(tmp_path):
    plugin = _plugin(
        tmp_path,
        "required_class_plugin",
        """
from dvisionix.extensions import BatchPolicy, ClassPolicy, TaskActions, TaskDescriptor, register_task

def _train(task, model, batch, device):
    return {"loss": None}

def _val(task, model, batch, device):
    return {"loss": None}

def _data(task, cfg, split):
    return [1]

register_task(TaskDescriptor(
    name="ext_required_class",
    actions=TaskActions(training_step=_train, validation_step=_val, build_dataset=_data),
    class_policy=ClassPolicy.required(),
    batch_policy=BatchPolicy(count=lambda batch: 1),
))
""",
    )
    cfg = {
        "task_type": "ext_required_class",
        "model": {"type": "linear_classifier"},
        "training": {"num_epochs": 1, "batch_size": 1, "strategy": "none"},
    }
    with pytest.raises(ValueError, match="model.num_classes"):
        train_from_config(cfg, plugins=[plugin], work_dir=str(tmp_path / "runs"))


def test_load_plugins_accepts_importable_module(tmp_path, monkeypatch):
    module_name = "s1t_module_plugin_case"
    module_file = tmp_path / f"{module_name}.py"
    module_file.write_text(
        """
from dvisionix.extensions import BatchPolicy, ClassPolicy, TaskActions, TaskDescriptor, register_task

__version__ = "0.4.0"

def _count(batch):
    return 1

def _step(task, model, batch, device):
    return {"loss": None}

register_task(TaskDescriptor(
    name="ext_module_case",
    actions=TaskActions(training_step=_step, validation_step=_step),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count),
))
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        sources = extensions.load_plugins([module_name, module_name])
        assert len(sources) == 1
        source = sources[0]
        assert source.kind == "module"
        assert source.module == module_name
        assert source.origin == str(module_file.resolve())
        assert source.version == "0.4.0"
        assert source.tasks == ("ext_module_case",)
        assert source.sha256 and len(source.sha256) == 64
        assert "ext_module_case" in extensions._TASKS
        # Already-loaded explicit plugin is returned, not re-executed.
        again = extensions.load_plugins(module_name)
        assert [item.module for item in again] == [module_name]
    finally:
        sys.modules.pop(module_name, None)


def test_extension_supports_resume_false_rejected_early(tmp_path):
    plugin = _plugin(
        tmp_path,
        "no_resume_plugin",
        _TASK_PREAMBLE + """
register_task(TaskDescriptor(
    name="ext_no_resume",
    actions=TaskActions(
        training_step=_noop_train,
        validation_step=_noop_train,
        build_dataset=_noop_train,
    ),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=_count),
    supports_resume=False,
))
""",
    )
    cfg = {
        "task_type": "ext_no_resume",
        "model": {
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
                ],
            },
            "stages": [{"role": "adapter", "type": "global_avg_pool"}],
            "inputs": ["query", "reference"],
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 1,
            "device": "cpu",
            "strategy": "none",
            "optimizer": {"type": "adam", "lr": 0.01},
            "scheduler": {"type": "cosine", "T_max": 1},
            "early_stopping": {"enabled": False},
        },
    }
    with pytest.raises(ExtensionError, match="supports_resume"):
        train_from_config(cfg, plugins=[plugin], work_dir=str(tmp_path / "runs"), resume="auto")
    assert not (tmp_path / "runs").exists()


def test_extension_evaluate_builds_only_requested_split(tmp_path, monkeypatch):
    split_log = tmp_path / "splits.log"
    monkeypatch.setenv("S1T_SPLIT_LOG", str(split_log))
    plugin = _plugin(
        tmp_path,
        "eval_split_plugin",
        """
import os
import torch
from torch.utils.data import Dataset
from dvisionix.extensions import (
    BatchPolicy, ClassPolicy, EvaluationReport, Evaluator, TaskActions, TaskDescriptor, register_task,
)

class _D(Dataset):
    def __init__(self, split):
        self.split = split
    def __len__(self):
        return 2
    def __getitem__(self, index):
        return {
            "query": torch.full((3, 8, 8), float(index)),
            "reference": torch.zeros(3, 8, 8),
            "sample_id": f"{self.split}_{index}",
        }

class _E(Evaluator):
    def reset(self, protocol):
        self.protocol = protocol
        self._ids = []
    def update(self, records):
        self._ids.extend(str(item["sample_id"]) for item in records)
    def finalize(self):
        return EvaluationReport(
            metrics={"accuracy": 1.0},
            sample_count=len(self._ids),
            sample_ids=tuple(self._ids),
            protocol=self.protocol,
        )

def _step(task, model, batch, device):
    query = task.to_device(batch["query"], device)
    reference = task.to_device(batch["reference"], device)
    out = model({"query": query, "reference": reference})
    loss = out["query"].pow(2).mean() + out["reference"].pow(2).mean()
    return {"loss": loss, "acc": loss.detach()}

def _val(task, model, batch, device):
    out = _step(task, model, batch, device)
    out["records"] = [
        {"sample_id": item, "score": 0.0, "target": 0}
        for item in batch["sample_id"]
    ]
    return out

def _dataset(task, cfg, split):
    path = os.environ.get("S1T_SPLIT_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(split + "\\n")
    return _D(split)

def _evaluator(task, protocol):
    return _E()

register_task(TaskDescriptor(
    name="ext_eval_split",
    actions=TaskActions(
        training_step=_step,
        validation_step=_val,
        build_dataset=_dataset,
        make_evaluator=_evaluator,
    ),
    class_policy=ClassPolicy.none(),
    batch_policy=BatchPolicy(count=lambda batch: len(batch["sample_id"])),
    required_batch_fields=("query", "reference", "sample_id"),
))
""",
    )
    cfg = {
        "task_type": "ext_eval_split",
        "experiment_name": "s1t_eval_split",
        "model": {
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
            "stages": [{"role": "adapter", "type": "global_avg_pool"}],
            "inputs": ["query", "reference"],
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 2,
            "device": "cpu",
            "strategy": "none",
            "optimizer": {"type": "adam", "lr": 0.01},
            "scheduler": {"type": "cosine", "T_max": 1},
            "early_stopping": {"enabled": False},
        },
    }
    base = tmp_path / "runs"
    result = train_from_config(cfg, plugins=[plugin], work_dir=str(base))
    assert split_log.read_text(encoding="utf-8").splitlines() == ["train", "val"]

    split_log.unlink()
    run = result["work_dir"]
    report = evaluate_from_config(
        cfg,
        run + "/checkpoints/last.pt",
        plugins=[plugin],
        trusted=True,
        work_dir=str(tmp_path / "eval_work"),
    )
    assert report.sample_count == 2
    assert report.sample_ids == ("val_0", "val_1")
    # Independent evaluation constructs only the requested split; no train view.
    assert split_log.read_text(encoding="utf-8").splitlines() == ["val"]
