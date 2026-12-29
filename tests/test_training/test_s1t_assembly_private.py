# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T 共享装配私有辅助（loader/协议/来源/安全加载/类策略/入口 coercion）覆盖。
"""Direct unit coverage for shared assembly private branches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import SequentialSampler

import dvisionix.assembly as assembly
from dvisionix import extensions
from dvisionix.config import Config
from dvisionix.errors import CheckpointError, ConfigError, ExtensionError
from dvisionix.extensions import (
    BatchPolicy,
    ClassPolicy,
    SamplingPolicy,
    TaskActions,
    TaskDescriptor,
    register_task,
)

pytestmark = pytest.mark.unit


def _actions(**overrides):
    base = {
        "training_step": lambda task, model, batch, device: {"loss": None},
        "validation_step": lambda task, model, batch, device: {"loss": None},
        "build_dataset": lambda task, cfg, split: [0, 1],
        "make_evaluator": lambda task, protocol: None,
    }
    base.update(overrides)
    return TaskActions(**base)


def _descriptor(name="ext_private", **overrides):
    payload = {
        "name": name,
        "actions": _actions(),
        "class_policy": ClassPolicy.none(),
        "batch_policy": BatchPolicy(count=lambda batch: 1),
    }
    payload.update(overrides)
    return TaskDescriptor(**payload)


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def test_extension_loader_sampler_and_default_branches():
    cfg = Config({"training": {"batch_size": 2, "seed": 5}})
    dataset = list(range(4))
    sampler_desc = _descriptor(
        name="ext_sampler",
        sampling_policy=SamplingPolicy(
            sampler_factory=lambda ds, split, seed: SequentialSampler(ds), seed=3
        ),
    )
    loader = assembly._extension_loader(
        dataset, split="train", cfg=cfg, descriptor=sampler_desc, batch_size=2
    )
    assert len(loader) == 2
    default_desc = _descriptor(name="ext_default")
    loader2 = assembly._extension_loader(
        dataset, split="val", cfg=cfg, descriptor=default_desc, batch_size=2
    )
    assert len(loader2) == 2


def test_build_extension_loaders_error_branches():
    desc = _descriptor()

    class _Task:
        descriptor = desc

        def __init__(self, result):
            self.result = result

        def build_dataset(self, cfg, split):
            return self.result

    cfg = Config({"training": {"batch_size": 2}})
    with pytest.raises(ConfigError, match="batch_size"):
        assembly._build_extension_loaders(
            Config({"training": {"batch_size": 0}}), _Task([0, 1]), ("train",)
        )
    with pytest.raises(ExtensionError, match="返回 None"):
        assembly._build_extension_loaders(cfg, _Task(None), ("train",))
    with pytest.raises(ExtensionError, match="数据视图为空"):
        assembly._build_extension_loaders(cfg, _Task([]), ("train",))


def test_distributed_requested_branches(monkeypatch):
    cfg = Config({"training": {"strategy": "auto"}})
    assert assembly._distributed_requested(cfg, None, "ddp") is True
    assert assembly._distributed_requested(cfg, None, "none") is False
    assert assembly._distributed_requested(cfg, "0,1", "none") is True
    assert assembly._distributed_requested(cfg, "0,1", None) is True
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert assembly._distributed_requested(cfg, None, None) is True


def test_fingerprint_and_preprocessing_helpers():
    class _Semantics:
        fingerprints = SimpleNamespace(data="data-fp", splits="split-fp")

    dataset = SimpleNamespace(canonical=SimpleNamespace(data_semantics=_Semantics()))
    assert assembly._dataset_semantics(dataset) is dataset.canonical.data_semantics
    assert assembly._data_fingerprint(dataset) == "data=data-fp;splits=split-fp"

    direct = SimpleNamespace(
        data_semantics=SimpleNamespace(fingerprints=None), data_fingerprint="fp"
    )
    assert assembly._data_fingerprint(direct) == "fp"
    assert assembly._data_fingerprint(SimpleNamespace(fingerprint="old")) == "old"
    assert assembly._data_fingerprint(SimpleNamespace()) == "unreported"

    cfg = Config({"data": {"image_size": 8}})
    assert assembly._preprocessing_identifier(cfg, None) == "none"
    desc = _descriptor()
    assert assembly._preprocessing_identifier(cfg, desc).startswith("extension-data:")


def test_run_dir_and_source_lookup(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    ckpt = run / "checkpoints" / "last.pt"
    ckpt.write_bytes(b"x")
    assert assembly._run_dir_for_checkpoint(str(ckpt)) == run
    other = tmp_path / "other" / "last.pt"
    other.parent.mkdir()
    other.write_bytes(b"x")
    assert assembly._run_dir_for_checkpoint(str(other)) == other.parent

    desc = _descriptor(name="ext_unregistered")
    with pytest.raises(ExtensionError, match="缺少插件来源记录"):
        assembly._load_plugin_sources_for_task(desc, ())


def test_validate_extension_resume_errors(tmp_path):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    ckpt = run / "checkpoints" / "last.pt"
    ckpt.write_bytes(b"x")
    desc = _descriptor()
    source = extensions.PluginSource(
        spec="x",
        kind="python",
        module="x",
        origin=None,
        sha256=None,
        version="1",
        tasks=(desc.name,),
    )
    sidecar = run / "extensions.json"

    sidecar.write_text("{not json", encoding="utf-8")
    with pytest.raises(ExtensionError, match="无法读取"):
        assembly._validate_extension_resume(str(ckpt), desc, (source,))

    sidecar.write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(ExtensionError, match="schema_version"):
        assembly._validate_extension_resume(str(ckpt), desc, (source,))

    payload = assembly._extension_sidecar_payload(desc, (source,))
    payload["task"]["name"] = "other"
    sidecar.write_text(assembly.json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExtensionError, match="来源/版本不匹配"):
        assembly._validate_extension_resume(str(ckpt), desc, (source,))


def test_safe_load_eval_state_error_branches(tmp_path):
    with pytest.raises(CheckpointError, match="不存在"):
        assembly._safe_load_eval_state(str(tmp_path / "missing.pt"), trusted=True)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="以安全模式"):
        assembly._safe_load_eval_state(str(corrupt), trusted=False)
    with pytest.raises(CheckpointError, match="无法加载"):
        assembly._safe_load_eval_state(str(corrupt), trusted=True)

    non_dict = tmp_path / "non_dict.pt"
    torch.save([torch.zeros(1)], str(non_dict))
    with pytest.raises(CheckpointError, match="不是字典"):
        assembly._safe_load_eval_state(str(non_dict), trusted=True)

    non_tensor = tmp_path / "non_tensor.pt"
    torch.save({"a": [1]}, str(non_tensor))
    with pytest.raises(CheckpointError, match="不是纯 state_dict"):
        assembly._safe_load_eval_state(str(non_tensor), trusted=True)

    complete = tmp_path / "complete.pt"
    torch.save({"epoch": 0, "model_state_dict": {"w": torch.zeros(1)}}, str(complete))
    with pytest.raises(CheckpointError, match="显式 --trusted"):
        assembly._safe_load_eval_state(str(complete), trusted=False)

    pure = tmp_path / "pure.pt"
    torch.save({"w": torch.ones(2)}, str(pure))
    assert assembly._safe_load_eval_state(str(pure), trusted=False)["w"].tolist() == [1.0, 1.0]


def test_validate_extension_class_policy_branches():
    cfg = Config({"model": {"type": "linear_classifier", "num_classes": 2}})
    assert assembly._validate_extension_class_policy(None, cfg, object(), None) is None

    required = _descriptor(name="ext_required", class_policy=ClassPolicy.required())
    with pytest.raises(ExtensionError, match="没有整型 num_classes"):
        assembly._validate_extension_class_policy(required, cfg, SimpleNamespace(), None)
    with pytest.raises(ExtensionError, match="不一致"):
        assembly._validate_extension_class_policy(
            required, cfg, SimpleNamespace(num_classes=3), None
        )
    assembly._validate_extension_class_policy(required, cfg, SimpleNamespace(num_classes=2), None)

    per_task = _descriptor(name="ext_per_task", class_policy=ClassPolicy.per_task())
    with pytest.raises(ExtensionError, match="映射 num_classes"):
        assembly._validate_extension_class_policy(per_task, cfg, SimpleNamespace(), None)
    assembly._validate_extension_class_policy(
        per_task, cfg, SimpleNamespace(num_classes={"a": 1}), None
    )


def test_coerce_config_and_plugins(tmp_path):
    cfg = Config({"task_type": "classification", "training": {"num_epochs": 1}})
    assert assembly._coerce_config(cfg) is cfg
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("task_type: classification\n", encoding="utf-8")
    assert assembly._coerce_config(str(yaml_path)).task_type == "classification"
    mapping = {"task_type": "classification", "training": {"num_epochs": 1}}
    assert assembly._coerce_config(mapping, ["training.num_epochs=2"]).training.num_epochs == 2
    with pytest.raises(ConfigError, match="config 必须"):
        assembly._coerce_config(3)
    assert assembly._coerce_plugins(None) == ()
    assert assembly._coerce_plugins("a.py") == ("a.py",)
    assert assembly._coerce_plugins(["a.py", "b.py"]) == ("a.py", "b.py")


def test_builtin_eval_loader_error_branches():
    class _Task:
        def build_transforms(self, *args, **kwargs):
            return None

    non_dvx = Config({"data": {"dataset": "custom", "image_size": 8}})
    with pytest.raises(ConfigError, match="只支持 split"):
        assembly._builtin_eval_loader(non_dvx, _Task(), "test", None)
    dvx = Config({"data": {"dataset": "dvx", "image_size": 8}})
    with pytest.raises(ConfigError, match="data.spec"):
        assembly._builtin_eval_loader(dvx, _Task(), "test", None)


def test_extension_evaluate_rejects_configured_ddp_and_resume_true(tmp_path):
    register_task(_descriptor(name="ext_ddp_eval"))
    cfg = Config(
        {
            "task_type": "ext_ddp_eval",
            "model": {"type": "linear_classifier", "num_classes": 2},
            "training": {"num_epochs": 1, "batch_size": 1, "strategy": "ddp"},
        }
    )
    with pytest.raises(ExtensionError, match="仅支持单设备"):
        assembly.evaluate_from_config(cfg, str(tmp_path / "missing.pt"))

    train_cfg = Config(
        {
            "task_type": "ext_ddp_eval",
            "model": {"type": "linear_classifier", "num_classes": 2},
            "training": {"num_epochs": 1, "batch_size": 1, "strategy": "none"},
        }
    )
    with pytest.raises(FileNotFoundError, match="No previous run"):
        assembly.train_from_config(train_cfg, work_dir=str(tmp_path), resume=True)
