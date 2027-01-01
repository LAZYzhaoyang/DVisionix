# -*- coding: utf-8 -*-
"""S2 构包器多任务路线（multi_task_classifier + mobilenetv3 + 有序 heads）。

覆盖：配置/模型签名、--classes 必填且为有序 heads/每头类表、权重信任边界、
PT 黄金数值（全头/逐图选头/部分头，独立于运行端/ORT）、真实导出→构包
（stub verify）、拒绝用例。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_tools._s2_support import (
    MULTI_TASK_CONFIG,
    staging_entries,
    write_json_payload,
    write_yaml_text,
)
from tools import build_model_package as builder
from tools._s2_package import BuildError, export_plan, golden_pt, profiles, writer
from tools._s2_package.profiles import require_implemented, route_for

pytestmark = pytest.mark.unit

HEADS = [("licence", ["ok", "bad", "none"]), ("logo", ["x", "y"])]
CLASSES_PAYLOAD = {
    "heads": [
        {"name": "licence", "classes": ["ok", "bad", "none"]},
        {"name": "logo", "classes": ["x", "y"]},
    ]
}

# 仅测试期生成在 tmp_path 的小分辨率多任务配置（不写入仓库 configs/）。
MULTI_TASK_TEST_YAML = """\
task_type: multi_task_classification
experiment_name: s2_builder_mt_test
model:
  type: multi_task_classifier
  backbone:
    type: mobilenetv3_backbone
    in_channels: 3
    features_only: false
    width_mult: 0.125
  heads:
    licence:
      type: cls_head
      num_classes: 3
    logo:
      type: cls_head
      num_classes: 2
data:
  dataset: synthetic
  image_size: 32
training:
  num_epochs: 1
  batch_size: 4
  device: cpu
  num_workers: 0
"""


def _test_config(tmp_path, text=None, name="mt.yaml"):
    return write_yaml_text(tmp_path, MULTI_TASK_TEST_YAML if text is None else text, name)


def _route_setup(tmp_path, seed=7, config_path=None):
    config = config_path or _test_config(tmp_path)
    cfg = profiles.load_config(config)
    profile, count = route_for(cfg)
    torch.manual_seed(seed)
    model = export_plan.build_route_model(cfg, profile)
    return cfg, profile, count, model


def _save_state_dict(tmp_path, model, name="mt.pt", *, wrapper=False):
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    payload = {"model_state_dict": state, "optimizer": {}, "epoch": 1} if wrapper else state
    path = tmp_path / name
    torch.save(payload, path)
    return str(path)


def _stub_runtime(monkeypatch):
    calls = []
    monkeypatch.setattr(
        builder,
        "_resolve_runtime_python",
        lambda expected_version: "/fake/clean-runtime/bin/python",
    )

    def fake_verify(runtime_python, package_dir, case_count):
        assert os.path.isfile(os.path.join(package_dir, "verification", "cases.json"))
        calls.append((runtime_python, package_dir, case_count))
        return {
            "kind": "dvx_verification",
            "schema_version": 1,
            "passed": True,
            "case_count": case_count,
        }

    monkeypatch.setattr(builder, "_run_runtime_verify", fake_verify)
    return calls


def _read_f32le(path, shape):
    return np.frombuffer(Path(path).read_bytes(), dtype="<f4").reshape(shape)


def _closed(actual, reference):
    return np.allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(reference, dtype=np.float64),
        atol=1e-5,
        rtol=1e-4,
    )


def _independent_softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    shifted = np.exp(values - values.max())
    return shifted / shifted.sum()


def _independent_topk(probs, classes):
    order = sorted(range(len(classes)), key=lambda i: (-probs[i], i))[: min(5, len(classes))]
    return order


# ---------------------------------------------------------------------------
# 路线与模型签名
# ---------------------------------------------------------------------------
def test_multi_task_route_profile_and_model_signature(tmp_path):
    # 官方 224 配置只做路线/签名识别；真实导出在 tmp_path 小分辨率配置上执行。
    official = profiles.load_config(MULTI_TASK_CONFIG)
    official_profile, official_count = route_for(official)
    assert official_profile.task_type == "multi_task_classification"
    assert official_count == 0
    assert official_profile.implemented is True
    require_implemented(official_profile)
    assert official_profile.entry == "predict"
    assert official_profile.classes_mode == "required"
    assert (
        official_profile.manifest_output_name,
        official_profile.manifest_output_axes,
        official_profile.manifest_output_semantic,
    ) == ("output", "NC", "logits")
    assert profiles.multi_task_heads(official) == [("licence", 3), ("logo", 2)]

    cfg, profile, count, model = _route_setup(tmp_path)
    assert profile.task_type == "multi_task_classification"
    assert count == 0
    assert profiles.multi_task_heads(cfg) == [("licence", 3), ("logo", 2)]
    assert type(model).__name__ == "MultiTaskClassifier"
    assert list(model.heads.keys()) == ["licence", "logo"]

    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 32, 32)
    assert image_size == 32
    assert preprocess.task_type == "multi_task_classification"
    assert isinstance(normalize, dict)
    pre = writer.build_preprocess_block(
        preprocess, task_type="multi_task_classification", image_size=32
    )
    assert pre["order"] == [
        "decode",
        "color_convert",
        "resize",
        "center_crop",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ]
    assert pre["params"]["crop"] == {
        "enabled": True,
        "identity": True,
        "size_hw": [32, 32],
        "type": "center_crop",
    }

    model.eval()
    with torch.no_grad():
        outputs = model(torch.zeros(2, 3, 32, 32))
    assert list(outputs) == ["licence", "logo"]
    assert tuple(outputs["licence"].shape) == (2, 3)
    assert tuple(outputs["logo"].shape) == (2, 2)
    assert all(tensor.dtype == torch.float32 for tensor in outputs.values())

    layout = writer.expected_output_layout(
        "multi_task_classification", image_size=32, heads=[("licence", 3), ("logo", 2)]
    )
    assert layout == [
        {
            "name": "licence",
            "path": "licence",
            "axes": "NC",
            "semantic": "logits",
            "shape_suffix": [3],
            "head": "licence",
        },
        {
            "name": "logo",
            "path": "logo",
            "axes": "NC",
            "semantic": "logits",
            "shape_suffix": [2],
            "head": "logo",
        },
    ]
    post = writer.build_postprocess_block(
        "multi_task_classification", heads=[("licence", 3), ("logo", 2)]
    )
    assert post["algorithm"] == "routed_softmax_topk"
    assert post["order"] == ["graph_raw", "route", "softmax", "topk", "assemble"]
    assert post["params"]["class_axis"] == -1
    assert post["params"]["head_order"] == ["licence", "logo"]
    assert post["params"]["head_outputs"] == {"licence": "licence", "logo": "logo"}
    assert post["params"]["tasks_given"] == "one_head_per_sample_positional"
    assert post["params"]["tasks_none"] == "all_heads_in_class_order"
    assert post["params"]["tie_break"] == "score_descending_then_id_ascending"
    assert post["params"]["unknown_head"] == "reject_before_inference"
    assert post["params"]["length_mismatch"] == "reject_before_inference"
    assert post["params"]["top_k_max"] == 5


@pytest.mark.parametrize(
    "mutate,field",
    [
        (lambda c: c["model"].__setitem__("type", "multi_task_model"), "model.type"),
        (
            lambda c: c["model"]["backbone"].__setitem__("type", "resnet_backbone"),
            "model.backbone.type",
        ),
        (
            lambda c: c["model"]["backbone"].__setitem__("in_channels", 4),
            "model.backbone.in_channels",
        ),
        (
            lambda c: c["model"]["heads"]["licence"].__setitem__("type", "mlp_head"),
            "model.heads.licence.type",
        ),
        (
            lambda c: c["model"]["heads"]["licence"].__setitem__("num_classes", 0),
            "model.heads.licence.num_classes",
        ),
        (
            lambda c: c["model"]["heads"]["licence"].__setitem__("num_classes", True),
            "model.heads.licence.num_classes",
        ),
        (lambda c: c["model"].__setitem__("heads", {}), "model.heads"),
        (lambda c: c["model"].__setitem__("heads", []), "model.heads"),
        (
            lambda c: c["model"].__setitem__(
                "heads",
                {
                    "bad-name": {"type": "cls_head", "num_classes": 2},
                    "logo": {"type": "cls_head", "num_classes": 2},
                },
            ),
            "model.heads",
        ),
    ],
)
def test_multi_task_route_rejects_unapproved_signatures(tmp_path, mutate, field):
    cfg = profiles.load_config(_test_config(tmp_path))
    mutate(cfg)
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = excinfo.value
    assert exc.stage == "route"
    assert exc.field == field


# ---------------------------------------------------------------------------
# 有序 heads 类表
# ---------------------------------------------------------------------------
def test_multi_task_classes_file_is_ordered_per_head(tmp_path):
    cfg = profiles.load_config(_test_config(tmp_path))
    profile, count = route_for(cfg)
    assert count == 0
    good = write_json_payload(tmp_path, CLASSES_PAYLOAD, "good.json")
    assert profiles.load_classes(good, profile=profile, cfg=cfg, class_count=0) == CLASSES_PAYLOAD

    wrong_order = {
        "heads": [
            {"name": "logo", "classes": ["x", "y"]},
            {"name": "licence", "classes": ["ok", "bad", "none"]},
        ]
    }
    flattened = {"classes": ["ok", "bad", "none"]}
    wrong_count = {
        "heads": [
            {"name": "licence", "classes": ["ok", "bad"]},
            {"name": "logo", "classes": ["x", "y"]},
        ]
    }
    duplicate = {
        "heads": [
            {"name": "licence", "classes": ["ok", "bad", "none"]},
            {"name": "licence", "classes": ["a", "b", "c"]},
        ]
    }
    unknown = {
        "heads": [
            {"name": "licence", "classes": ["ok", "bad", "none"]},
            {"name": "other", "classes": ["x", "y"]},
        ]
    }
    extra_key = {
        "heads": [
            {"name": "licence", "classes": ["ok", "bad", "none"], "extra": 1},
            {"name": "logo", "classes": ["x", "y"]},
        ]
    }
    empty_head_classes = {
        "heads": [
            {"name": "licence", "classes": []},
            {"name": "logo", "classes": ["x", "y"]},
        ]
    }
    partial_heads = {"heads": [{"name": "licence", "classes": ["ok", "bad", "none"]}]}
    extra_payload_key = dict(CLASSES_PAYLOAD, note="x")

    cases = [
        (None, "args", "--classes", "--classes is required"),
        (flattened, "classes", "", "must contain exactly {'heads'}"),
        ({"heads": []}, "classes", ".heads", "non-empty ordered list"),
        (wrong_order, "classes", ".heads", "must follow the declared model.heads order"),
        (partial_heads, "classes", ".heads", "must follow the declared model.heads order"),
        (wrong_count, "classes", ".heads[0].classes", "head class count does not match"),
        (duplicate, "classes", ".heads[1].name", "duplicate head name"),
        (unknown, "classes", ".heads[1].name", "not declared in model.heads"),
        (extra_key, "classes", ".heads[0]", "must contain exactly {'name','classes'}"),
        (empty_head_classes, "classes", ".heads[0].classes", "non-empty"),
        (extra_payload_key, "classes", "", "must contain exactly {'heads'}"),
    ]
    for index, (payload, stage, field, fragment) in enumerate(cases):
        path = str(tmp_path / f"bad-{index}.json") if payload is not None else None
        if payload is not None:
            write_json_payload(tmp_path, payload, f"bad-{index}.json")
        with pytest.raises(BuildError) as excinfo:
            profiles.load_classes(path, profile=profile, cfg=cfg, class_count=0)
        exc = excinfo.value
        assert exc.stage == stage, (index, exc)
        assert fragment in exc.message, (index, exc.message)
        if field is not None:
            if field == "--classes":
                assert exc.field == "--classes"
            else:
                assert exc.field == f"{path}{field}", (index, exc.field)


def test_multi_task_cli_requires_classes_before_any_work(tmp_path, capsys):
    config = _test_config(tmp_path)
    output = tmp_path / "out"
    exit_code = builder.main(
        [
            "--config",
            config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "[args]" in captured.err
    assert "--classes is required for this task route" in captured.err
    assert not os.path.lexists(output)
    assert staging_entries(str(tmp_path)) == []


def test_multi_task_weight_trust_boundary(tmp_path):
    _, _, _, model = _route_setup(tmp_path, seed=3)
    pure = _save_state_dict(tmp_path, model, "pure.pt")
    fresh = _route_setup(tmp_path, seed=4)[3]
    assert export_plan.load_weights(fresh, pure, trusted=False) == "state_dict"

    wrapper = _save_state_dict(tmp_path, model, "wrapper.pt", wrapper=True)
    fresh = _route_setup(tmp_path, seed=5)[3]
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(fresh, wrapper, trusted=False)
    exc = excinfo.value
    assert exc.stage == "checkpoint"
    assert exc.field == "--checkpoint"
    assert "--trusted" in (exc.hint or "")
    assert "pure tensor state_dict" in exc.message
    assert export_plan.load_weights(fresh, wrapper, trusted=True) == "trainer_checkpoint"


# ---------------------------------------------------------------------------
# PT 黄金参考：全头 / 逐图选头 / 部分头
# ---------------------------------------------------------------------------
def test_multi_task_reference_decode_numerics_and_routing():
    raws = {
        "licence": np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float32),
        "logo": np.array([[1.0, -1.0], [0.0, 0.0]], dtype=np.float32),
    }
    full = golden_pt._reference_multi_task(raws, heads=HEADS, tasks=None)
    assert [[item["name"] for item in sample["heads"]] for sample in full] == [
        ["licence", "logo"],
        ["licence", "logo"],
    ]
    licence_probs = full[0]["heads"][0]["probs"]
    expected_probs = _independent_softmax(raws["licence"][0])
    assert np.allclose(licence_probs, expected_probs, atol=1e-6, rtol=1e-5)
    assert sum(licence_probs) == pytest.approx(1.0, abs=1e-5)
    assert [item["id"] for item in full[0]["heads"][0]["topk"]] == [0, 1, 2]
    assert [item["name"] for item in full[0]["heads"][0]["topk"]] == ["ok", "bad", "none"]
    for item in full[0]["heads"][0]["topk"]:
        assert item["score"] == pytest.approx(licence_probs[item["id"]], abs=1e-7)
    # 并列分数：降分后按 id 升序；probs 不重排。
    tied = full[1]["heads"][1]
    assert tied["probs"] == pytest.approx([0.5, 0.5], abs=1e-7)
    assert [item["id"] for item in tied["topk"]] == [0, 1]

    routed = golden_pt._reference_multi_task(raws, heads=HEADS, tasks=["logo", "licence"])
    assert [[item["name"] for item in sample["heads"]] for sample in routed] == [
        ["logo"],
        ["licence"],
    ]
    assert routed[0]["heads"][0]["probs"] == pytest.approx(
        _independent_softmax(raws["logo"][0]), abs=1e-6
    )

    partial = golden_pt._reference_multi_task(raws, heads=HEADS, tasks=["licence", "licence"])
    assert [[item["name"] for item in sample["heads"]] for sample in partial] == [
        ["licence"],
        ["licence"],
    ]
    assert partial[0]["heads"][0]["probs"] == pytest.approx(
        _independent_softmax(raws["licence"][0]), abs=1e-6
    )

    for tasks, field in (
        (["logo"], "tasks"),
        (["logo", "unknown"], "tasks"),
        (["logo", "logo", "logo"], "tasks"),
    ):
        with pytest.raises(BuildError) as excinfo:
            golden_pt._reference_multi_task(raws, heads=HEADS, tasks=tasks)
        assert excinfo.value.stage == "reference"
        assert excinfo.value.field == field
    with pytest.raises(BuildError) as excinfo:
        golden_pt._reference_multi_task({"licence": raws["licence"]}, heads=HEADS, tasks=None)
    assert excinfo.value.field == "raw.logo"
    with pytest.raises(BuildError) as excinfo:
        golden_pt._reference_multi_task(raws, heads=[], tasks=None)
    assert excinfo.value.field == "heads"


# ---------------------------------------------------------------------------
# 真实导出 -> 构包（stub verify）
# ---------------------------------------------------------------------------
def test_multi_task_chain_preserves_head_order_and_all_routing_cases(tmp_path, monkeypatch, capsys):
    config = _test_config(tmp_path)
    cfg, profile, _, model = _route_setup(tmp_path, seed=7, config_path=config)
    preprocess = export_plan.validate_capabilities(cfg, profile)[2]
    checkpoint = _save_state_dict(tmp_path, model)
    classes_path = write_json_payload(tmp_path, CLASSES_PAYLOAD, "mt-classes.json")
    output = tmp_path / "package-multi-task"
    calls = _stub_runtime(monkeypatch)

    exit_code = builder.main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["kind"] == "dvx_model_package"
    assert summary["task_type"] == "multi_task_classification"
    assert summary["entry"] == "predict"
    assert summary["weight_source"] == "state_dict"
    assert summary["verified"] is True
    assert summary["case_count"] == 5
    assert staging_entries(str(tmp_path)) == []
    assert len(calls) == 1 and calls[0][2] == summary["case_count"]
    assert not os.path.exists(calls[0][1])

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_type"] == "multi_task_classification"
    assert manifest["resources"] == [{"role": "classes", "path": "resources/classes.json"}]
    entry = manifest["entries"]["predict"]
    assert entry["graph"] == "graphs/model.onnx"
    assert entry["opset"] == 17
    assert entry["inputs"][0]["name"] == "image"
    assert entry["inputs"][0]["shape"] == ["B", 3, 32, 32]
    assert [item["name"] for item in entry["outputs"]] == ["licence", "logo"]
    assert [item["head"] for item in entry["outputs"]] == ["licence", "logo"]
    assert [item["shape"] for item in entry["outputs"]] == [["B", 3], ["B", 2]]
    assert [item["axes"] for item in entry["outputs"]] == ["NC", "NC"]
    assert all(item["semantic"] == "logits" for item in entry["outputs"])
    assert entry["output_path_map"] == {"licence": "licence", "logo": "logo"}
    post = manifest["postprocess"]
    assert post["algorithm"] == "routed_softmax_topk"
    assert post["params"]["head_order"] == ["licence", "logo"]
    assert post["params"]["head_outputs"] == {"licence": "licence", "logo": "logo"}
    assert post["params"]["tasks_given"] == "one_head_per_sample_positional"
    assert post["params"]["tasks_none"] == "all_heads_in_class_order"
    assert manifest["preprocess"]["order"] == [
        "decode",
        "color_convert",
        "resize",
        "center_crop",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ]
    assert manifest["preprocess"]["params"]["crop"] == {
        "enabled": True,
        "identity": True,
        "size_hw": [32, 32],
        "type": "center_crop",
    }

    resources = json.loads((output / "resources" / "classes.json").read_text(encoding="utf-8"))
    assert resources == CLASSES_PAYLOAD
    cases = json.loads((output / "verification" / "cases.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in cases["cases"]] == [
        "b1_00",
        "b2_00",
        "b3_routed",
        "b4_routed",
        "b1_logo_only",
    ]
    by_id = {case["id"]: case for case in cases["cases"]}
    assert "tasks" not in by_id["b1_00"]
    assert "tasks" not in by_id["b2_00"]
    assert by_id["b3_routed"]["tasks"] == ["logo", "licence", "logo"]
    assert by_id["b4_routed"]["tasks"] == ["licence", "licence", "logo", "logo"]
    assert by_id["b1_logo_only"]["tasks"] == ["logo"]

    from dvisionix.inference.preprocess import PreprocessPipeline

    pipeline = PreprocessPipeline(preprocess)
    model.eval()
    head_classes = {"licence": ["ok", "bad", "none"], "logo": ["x", "y"]}
    head_width = {"licence": 3, "logo": 2}
    for case in cases["cases"]:
        assert case["batch_size"] == len(case["images"])
        assert case["tolerance"] == golden_pt.TOLERANCE
        input_array = _read_f32le(
            output / case["inputs"]["image"]["path"], case["inputs"]["image"]["shape"]
        )
        raw_by_head = {}
        for name in ("licence", "logo"):
            record = case["outputs"][name]
            assert record["axes"] == "NC"
            assert record["shape"] == [case["batch_size"], head_width[name]]
            raw_by_head[name] = _read_f32le(output / record["path"], record["shape"])
        with torch.no_grad():
            pt_outputs = model(torch.from_numpy(input_array))
        for name in ("licence", "logo"):
            assert _closed(raw_by_head[name], pt_outputs[name].numpy())

        expected = json.loads((output / case["expected"]).read_text(encoding="utf-8"))
        assert len(expected) == case["batch_size"]
        tasks = case.get("tasks")
        for index, sample in enumerate(expected):
            assert sample["kind"] == "dvx_prediction"
            assert sample["schema_version"] == 1
            assert sample["task_type"] == "multi_task_classification"
            assert sample["entry"] == "predict"
            assert sample["index"] == index
            selected = ["licence", "logo"] if tasks is None else [tasks[index]]
            heads_out = sample["result"]["heads"]
            assert [item["name"] for item in heads_out] == selected
            for item in heads_out:
                name = item["name"]
                probs = _independent_softmax(raw_by_head[name][index])
                assert np.allclose(item["probs"], probs, atol=1e-5, rtol=1e-4)
                assert sum(item["probs"]) == pytest.approx(1.0, abs=1e-5)
                order = _independent_topk(item["probs"], head_classes[name])
                assert [entry["id"] for entry in item["topk"]] == order
                assert [entry["name"] for entry in item["topk"]] == [
                    head_classes[name][class_id] for class_id in order
                ]
                for top in item["topk"]:
                    assert top["score"] == pytest.approx(item["probs"][top["id"]], abs=1e-7)
        if case["id"] == "b1_00":
            assert expected[0]["original_hw"] == [23, 37]

    first = by_id["b1_00"]
    tensor, meta = pipeline(str(output / first["images"][0]))
    assert [int(meta.original_size[0]), int(meta.original_size[1])] == [23, 37]
    assert _closed(
        _read_f32le(output / first["inputs"]["image"]["path"], first["inputs"]["image"]["shape"]),
        tensor.detach().numpy().astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 拒绝用例
# ---------------------------------------------------------------------------
def test_multi_task_cli_rejections_leave_no_output(tmp_path, capsys, monkeypatch):
    _stub_runtime(monkeypatch)
    config = _test_config(tmp_path)
    valid_classes = write_json_payload(tmp_path, CLASSES_PAYLOAD, "valid.json")

    flattened = write_json_payload(tmp_path, {"classes": ["ok", "bad", "none"]}, "flat.json")
    output = tmp_path / "out-flat"
    exit_code = builder.main(
        [
            "--config",
            config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            flattened,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[classes]" in captured.err
    assert "multi-task classes file must contain exactly {'heads'}" in captured.err
    assert not os.path.lexists(output)

    wrong_order = write_json_payload(
        tmp_path,
        {
            "heads": [
                {"name": "logo", "classes": ["x", "y"]},
                {"name": "licence", "classes": ["ok", "bad", "none"]},
            ]
        },
        "order.json",
    )
    output = tmp_path / "out-order"
    exit_code = builder.main(
        [
            "--config",
            config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            wrong_order,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[classes]" in captured.err
    assert "classes heads must follow the declared model.heads order" in captured.err
    assert not os.path.lexists(output)

    existing = tmp_path / "existing"
    existing.mkdir()
    exit_code = builder.main(
        [
            "--config",
            config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            valid_classes,
            "--output",
            str(existing),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[output]" in captured.err
    assert "refusing to overwrite an existing output path" in captured.err
    assert os.listdir(existing) == []

    bad_config = _test_config(
        tmp_path,
        MULTI_TASK_TEST_YAML.replace(
            "    licence:\n      type: cls_head",
            "    licence:\n      type: mlp_head",
        ),
        "mt-bad.yaml",
    )
    output = tmp_path / "out-bad-config"
    exit_code = builder.main(
        [
            "--config",
            bad_config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            valid_classes,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[route]" in captured.err
    assert "model.heads.licence.type" in captured.err
    assert not os.path.lexists(output)
    assert staging_entries(str(tmp_path)) == []
