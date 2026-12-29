# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T 扩展值对象校验、直接注册与插件加载错误路径测试。
"""Unit coverage for the explicit extension vocabulary and loader errors."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dvisionix import extensions
from dvisionix.errors import ExtensionError

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_extensions():
    extensions._reset_for_tests()
    yield
    extensions._reset_for_tests()


def _actions(**overrides):
    defaults = {
        "training_step": lambda task, model, batch, device: {"loss": None},
        "validation_step": lambda task, model, batch, device: {"loss": None},
        "build_dataset": lambda task, cfg, split: None,
    }
    defaults.update(overrides)
    return extensions.TaskActions(**defaults)


def _descriptor(name="ext_value_case", **overrides):
    payload = {
        "name": name,
        "actions": _actions(),
        "class_policy": extensions.ClassPolicy.none(),
        "batch_policy": extensions.BatchPolicy(count=lambda batch: 1),
    }
    payload.update(overrides)
    return extensions.TaskDescriptor(**payload)


def test_class_policy_and_batch_policy_validation():
    assert extensions.ClassPolicy.none().requires_num_classes is False
    assert extensions.ClassPolicy.none().uses_class_supervision is False
    assert extensions.ClassPolicy.optional().uses_class_supervision is True
    assert extensions.ClassPolicy.required().requires_num_classes is True
    assert extensions.ClassPolicy.per_task().requires_num_classes is True
    with pytest.raises(ExtensionError, match="ClassPolicy.mode"):
        extensions.ClassPolicy("bogus")

    with pytest.raises(ExtensionError, match="BatchPolicy.count"):
        extensions.BatchPolicy(count=1)  # type: ignore[arg-type]
    with pytest.raises(ExtensionError, match="BatchPolicy.name"):
        extensions.BatchPolicy(count=lambda batch: 1, name="")
    policy = extensions.BatchPolicy(count=lambda batch: 3, name="unit")
    assert policy.sample_count({"anything": None}) == 3
    for bad in ("3", True, 0, -1, 1.5, None):
        with pytest.raises(ExtensionError, match="样本数非法"):
            extensions.BatchPolicy(count=lambda batch, bad=bad: bad).sample_count({})


def test_sampling_policy_validation():
    def factory(dataset, split, seed):
        return None

    with pytest.raises(ExtensionError, match="不能同时声明"):
        extensions.SamplingPolicy(sampler_factory=factory, batch_sampler_factory=factory)
    for field in ("sampler_factory", "batch_sampler_factory", "collate_fn"):
        with pytest.raises(ExtensionError, match=field):
            extensions.SamplingPolicy(**{field: 1})
    for field in ("shuffle", "drop_last"):
        with pytest.raises(ExtensionError, match="shuffle/drop_last"):
            extensions.SamplingPolicy(**{field: 1})
    with pytest.raises(ExtensionError, match="seed"):
        extensions.SamplingPolicy(seed=True)
    with pytest.raises(ExtensionError, match="supports_ddp"):
        extensions.SamplingPolicy(supports_ddp=1)
    policy = extensions.SamplingPolicy(seed=7, shuffle=False, drop_last=True, supports_ddp=True)
    assert policy.seed == 7 and policy.shuffle is False and policy.drop_last is True


def test_task_actions_and_descriptor_validation():
    actions = _actions(
        configure_optimizers=lambda task, model: None,
        build_transforms=lambda task, train, image_size: None,
        make_evaluator=lambda task, protocol: None,
        predict=lambda task, model, batch, device: None,
        export=lambda task, model, cfg: None,
    )
    assert actions.names() == (
        "training_step",
        "validation_step",
        "configure_optimizers",
        "build_dataset",
        "build_transforms",
        "make_evaluator",
        "predict",
        "export",
    )
    assert extensions.TaskActions().names() == ()

    valid = _descriptor()
    assert valid.name == "ext_value_case"

    cases = [
        {"name": ""},
        {"name": "   "},
        {"name": 1},
        {"actions": "not-actions"},
        {"class_policy": "not-policy"},
        {"batch_policy": "not-policy"},
        {"sampling_policy": "not-policy"},
        {"accepted_model_tasks": "classification"},
        {"accepted_model_tasks": ["classification"]},
        {"accepted_model_tasks": ("",)},
        {"required_batch_fields": ("x", 1)},
        {"required_annotations": ("x", 1)},
        {"config_validator": 1},
        {"version": ""},
        {"version": 1},
        {"description": 1},
        {"supports_ddp": 1},
        {"supports_resume": "yes"},
    ]
    for overrides in cases:
        with pytest.raises(ExtensionError):
            _descriptor(**overrides)
    with pytest.raises(ExtensionError, match="未声明任何动作"):
        extensions.TaskDescriptor(
            name="ext_no_actions",
            actions=extensions.TaskActions(),
            class_policy=extensions.ClassPolicy.none(),
            batch_policy=extensions.BatchPolicy(count=lambda batch: 1),
        )


def test_evaluation_types_validation_and_serialization():
    protocol = extensions.EvaluationProtocol(
        split="val",
        model_id="M:1",
        preprocessing_id="P:1",
        data_fingerprint="D:1",
        plugin_fingerprint="F:1",
        protocol_id="pid",
        extra={"task_type": "x"},
    )
    assert protocol.to_dict()["extra"] == {"task_type": "x"}
    report = extensions.EvaluationReport(
        metrics={"accuracy": 0.5}, sample_count=2, sample_ids=("a", "b"), protocol=protocol
    )
    assert report.to_dict()["protocol"]["split"] == "val"
    assert report.to_dict()["sample_ids"] == ["a", "b"]
    for bad in ({"accuracy": "x"}, {"accuracy": True}, [], 1):
        with pytest.raises(ExtensionError, match="metrics"):
            extensions.EvaluationReport(metrics=bad, sample_count=0)  # type: ignore[arg-type]
    for bad in (-1, True, 1.5, "1"):
        with pytest.raises(ExtensionError, match="sample_count"):
            extensions.EvaluationReport(metrics={}, sample_count=bad)  # type: ignore[arg-type]
    for bad in (["a"], ("a", 1), "a"):
        with pytest.raises(ExtensionError, match="sample_ids"):
            extensions.EvaluationReport(metrics={}, sample_count=0, sample_ids=bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        extensions.Evaluator()  # abstract lifecycle

    class _Evaluator(extensions.Evaluator):
        def reset(self, protocol):
            self.protocol = protocol

        def update(self, records):
            self.records = records

        def finalize(self):
            return extensions.EvaluationReport(metrics={}, sample_count=0)

    assert _Evaluator().reset(protocol) is None

    source = extensions.PluginSource(
        spec="x",
        kind="file",
        module="m",
        origin="/tmp/x.py",
        sha256="abc",
        version="1",
        tasks=("x",),
    )
    assert source.to_dict()["tasks"] == ["x"]
    assert source.to_dict()["origin"] == "/tmp/x.py"


def test_direct_register_task_and_provenance():
    with pytest.raises(ExtensionError, match="TaskDescriptor"):
        extensions.register_task({"name": "x"})  # type: ignore[arg-type]
    descriptor = _descriptor(name="ext_direct")
    assert extensions.register_task(descriptor) is descriptor
    assert extensions._get_descriptor("ext_direct") is descriptor
    assert extensions._is_extension_task("ext_direct") is True
    sources = extensions._sources_for_task("ext_direct")
    assert len(sources) == 1
    source = sources[0]
    assert source.kind == "python"
    assert source.origin == str(Path(__file__).resolve())
    assert source.version == descriptor.version
    assert extensions._all_loaded_sources() == (source,)
    with pytest.raises(ExtensionError, match="重复注册"):
        extensions.register_task(_descriptor(name="ext_direct"))
    with pytest.raises(ExtensionError, match="内置"):
        extensions.register_task(_descriptor(name="classification"))


def test_plugin_entry_errors_and_import_failures(tmp_path, monkeypatch):
    for bad in ("", "   "):
        with pytest.raises(ExtensionError, match="非空字符串"):
            extensions.load_plugins([bad])
    with pytest.raises(ExtensionError, match="非法插件模块名"):
        extensions.load_plugins(["bad module name!"])
    with pytest.raises(ExtensionError, match="插件模块不存在"):
        extensions.load_plugins(["definitely_missing_s1t_plugin_module"])
    with pytest.raises(ExtensionError, match="插件文件不存在"):
        extensions.load_plugins([str(tmp_path / "missing_plugin.py")])
    with pytest.raises(ExtensionError, match="非空字符串"):
        extensions.load_plugins([123])  # type: ignore[list-item]

    no_tasks = tmp_path / "no_task_plugin.py"
    no_tasks.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(ExtensionError, match="未注册任何扩展任务"):
        extensions.load_plugins([str(no_tasks)])
    assert not any(name.startswith("_dvisionix_plugin_") for name in sys.modules)

    module_name = "s1t_failing_module_plugin"
    failing = tmp_path / f"{module_name}.py"
    failing.write_text("raise RuntimeError('explode')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ExtensionError, match="插件模块导入失败"):
        extensions.load_plugins([module_name])
    assert module_name not in sys.modules

    invalid = tmp_path / "syntax_plugin.py"
    invalid.write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(ExtensionError, match="插件文件导入失败"):
        extensions.load_plugins([str(invalid)])


def test_task_capability_errors_for_all_operations():
    train_only = extensions.TaskDescriptor(
        name="ext_cap",
        actions=_actions(),
        class_policy=extensions.ClassPolicy.none(),
        batch_policy=extensions.BatchPolicy(count=lambda batch: 1),
    )
    extensions._task_capability_error(train_only, "train")
    with pytest.raises(ExtensionError, match="缺少评估所需动作"):
        extensions._task_capability_error(train_only, "evaluate")
    evaluator_descriptor = extensions.TaskDescriptor(
        name="ext_cap_eval",
        actions=_actions(make_evaluator=lambda task, protocol: None),
        class_policy=extensions.ClassPolicy.none(),
        batch_policy=extensions.BatchPolicy(count=lambda batch: 1),
    )
    extensions._task_capability_error(evaluator_descriptor, "evaluate")
    with pytest.raises(ExtensionError, match="未声明 predict"):
        extensions._task_capability_error(train_only, "predict")
    with pytest.raises(ExtensionError, match="未声明 export"):
        extensions._task_capability_error(train_only, "export")

    no_validation = extensions.TaskDescriptor(
        name="ext_cap_eval_missing",
        actions=extensions.TaskActions(training_step=_actions().training_step),
        class_policy=extensions.ClassPolicy.none(),
        batch_policy=extensions.BatchPolicy(count=lambda batch: 1),
    )
    with pytest.raises(ExtensionError, match="缺少评估所需动作"):
        extensions._task_capability_error(no_validation, "evaluate")
    # Config-derived built-in names are never visible as extension descriptors.
    assert extensions._get_descriptor("classification") is None
    assert extensions._is_extension_task("classification") is False
