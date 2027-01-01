# -*- coding: utf-8 -*-
"""S2 构包器语义分割路线（segmentation_model + mit_backbone + segformer_head）。

覆盖：配置/模型签名、--classes 必填与类表、权重信任边界、PT 黄金数值
（argmax 最小 ID + nearest 回原图、独立于运行端/ORT）、真实导出→构包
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
    SEGMENTATION_CONFIG,
    staging_entries,
    write_classes,
)
from tools import build_model_package as builder
from tools._s2_package import BuildError, export_plan, golden_pt, profiles, writer
from tools._s2_package.profiles import require_implemented, route_for

pytestmark = pytest.mark.unit

CLASSES = ["road", "sky", "tree"]


def _route_setup(seed=7):
    cfg = profiles.load_config(SEGMENTATION_CONFIG)
    profile, count = route_for(cfg)
    torch.manual_seed(seed)
    model = export_plan.build_route_model(cfg, profile)
    return cfg, profile, count, model


def _save_state_dict(tmp_path, model, name="seg.pt", *, wrapper=False):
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


# ---------------------------------------------------------------------------
# 路线与模型签名
# ---------------------------------------------------------------------------
def test_segmentation_route_profile_and_model_signature():
    cfg, profile, count, model = _route_setup()
    assert profile.task_type == "segmentation"
    assert count == 3
    assert profile.implemented is True
    require_implemented(profile)
    assert profile.entry == "predict"
    assert profile.classes_mode == "required"
    assert (
        profile.manifest_output_name,
        profile.manifest_output_axes,
        profile.manifest_output_semantic,
    ) == ("output", "NCHW", "semantic_logits")
    assert type(model).__name__ == "SegmentationModel"
    assert type(model.head).__name__ == "SegFormerHead"

    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 64, 64)
    assert image_size == 64
    assert preprocess.task_type == "segmentation"
    assert isinstance(normalize, dict)
    pre = writer.build_preprocess_block(preprocess, task_type="segmentation", image_size=64)
    assert pre["order"] == [
        "decode",
        "color_convert",
        "resize",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ]
    assert pre["params"]["crop"] == {"enabled": False}
    assert pre["params"]["scale_op"] == "multiply"
    assert pre["params"]["size_hw"] == [64, 64]

    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 64, 64))
    assert isinstance(logits, torch.Tensor)
    assert logits.dtype == torch.float32
    assert tuple(logits.shape) == (2, 3, 64, 64)

    layout = writer.expected_output_layout("segmentation", image_size=64, class_count=3)
    assert layout == [
        {
            "name": "output",
            "path": "output",
            "axes": "NCHW",
            "semantic": "semantic_logits",
            "shape_suffix": [3, 64, 64],
        }
    ]
    post = writer.build_postprocess_block("segmentation")
    assert post["algorithm"] == "semantic_argmax_nearest"
    assert post["order"] == ["graph_raw", "argmax", "nearest_resize", "assemble"]
    assert post["params"] == {
        "class_axis": 1,
        "geometry": {
            "letterbox": False,
            "offset_hw": [0, 0],
            "scale": "processed_hw_over_original_hw",
        },
        "input": "output",
        "remap": "none",
        "resize": "nearest",
        "resize_index": "floor(dst*src_size/dst_size)",
        "resize_stage": "after_argmax",
        "tie_break": "lowest_class_id",
    }


@pytest.mark.parametrize(
    "mutate,field",
    [
        (lambda c: c["model"].__setitem__("type", "deeplab"), "model.type"),
        (
            lambda c: c["model"]["backbone"].__setitem__("type", "resnet_backbone"),
            "model.backbone.type",
        ),
        (lambda c: c["model"]["head"].__setitem__("type", "fcn_head"), "model.head.type"),
        (
            lambda c: c["model"]["backbone"].__setitem__("in_channels", 1),
            "model.backbone.in_channels",
        ),
        (lambda c: c["model"].__setitem__("num_classes", None), "model.num_classes"),
        (lambda c: c["model"]["head"].__setitem__("num_classes", 5), "model"),
        (lambda c: c["model"].__setitem__("num_classes", 0), "model.num_classes"),
    ],
)
def test_segmentation_route_rejects_unapproved_signatures(mutate, field):
    cfg = profiles.load_config(SEGMENTATION_CONFIG)
    mutate(cfg)
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = excinfo.value
    assert exc.stage == "route"
    assert exc.field == field


# ---------------------------------------------------------------------------
# 类表与权重信任
# ---------------------------------------------------------------------------
def test_segmentation_classes_are_required_and_counted(tmp_path):
    cfg = profiles.load_config(SEGMENTATION_CONFIG)
    profile, count = route_for(cfg)
    assert count == 3
    with pytest.raises(BuildError) as excinfo:
        profiles.load_classes(None, profile=profile, cfg=cfg, class_count=count)
    assert excinfo.value.stage == "args"
    assert excinfo.value.field == "--classes"

    good = write_classes(tmp_path, CLASSES)
    assert profiles.load_classes(good, profile=profile, cfg=cfg, class_count=count) == {
        "classes": CLASSES
    }
    for payload, fragment in (
        ({"classes": ["road", "sky"]}, "classes table length must equal model.num_classes"),
        ({"classes": ["road", "road", "tree"]}, "duplicate"),
        ({"classes": ["road", "sky", "tree", "car"]}, "classes table length"),
        ({"heads": [{"name": "a", "classes": ["x"]}]}, "must contain exactly {'classes'}"),
        ({"classes": ["road", " sky", "tree"]}, "non-empty strings"),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(BuildError) as excinfo:
            profiles.load_classes(str(bad), profile=profile, cfg=cfg, class_count=count)
        assert excinfo.value.stage == "classes"
        assert fragment in excinfo.value.message

    cfg["data"]["classes"] = ["road", "sky", "car"]
    with pytest.raises(BuildError) as excinfo:
        profiles.load_classes(good, profile=profile, cfg=cfg, class_count=count)
    assert excinfo.value.stage == "classes"
    assert excinfo.value.field == "data.classes"


def test_segmentation_cli_requires_classes_before_any_work(tmp_path, capsys):
    output = tmp_path / "out"
    exit_code = builder.main(
        [
            "--config",
            SEGMENTATION_CONFIG,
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


def test_segmentation_weight_trust_boundary(tmp_path):
    _, _, _, model = _route_setup(seed=3)
    pure = _save_state_dict(tmp_path, model, "pure.pt")
    fresh = _route_setup(seed=4)[3]
    assert export_plan.load_weights(fresh, pure, trusted=False) == "state_dict"

    wrapper = _save_state_dict(tmp_path, model, "wrapper.pt", wrapper=True)
    fresh = _route_setup(seed=5)[3]
    with pytest.raises(BuildError) as excinfo:
        export_plan.load_weights(fresh, wrapper, trusted=False)
    exc = excinfo.value
    assert exc.stage == "checkpoint"
    assert exc.field == "--checkpoint"
    assert "--trusted" in (exc.hint or "")
    assert "pure tensor state_dict" in exc.message
    assert export_plan.load_weights(fresh, wrapper, trusted=True) == "trainer_checkpoint"


# ---------------------------------------------------------------------------
# PT 黄金参考：argmax/nearest 数值
# ---------------------------------------------------------------------------
def test_segmentation_reference_decode_argmax_tie_break_and_nearest():
    size = 4
    raw = np.zeros((1, 2, size, size), dtype=np.float32)
    wins_class1 = {(0, 2), (1, 1), (1, 2), (2, 0), (2, 1)}
    for row, col in wins_class1:
        raw[0, 1, row, col] = 2.0
    # 其余位置为 0.0 平局：argmax 取最小类别 ID（0），不新增背景/void 类。
    result = golden_pt._reference_segmentation(
        raw, classes=["road", "sky"], original_hws=[[3, 5]], size=size
    )
    assert len(result) == 1
    mask = result[0]["mask"]
    # nearest 索引：rows=floor(dst*4/3) -> [0,1,2]；cols=floor(dst*4/5) -> [0,0,1,2,3]
    expected = [
        [0, 0, 0, 1, 0],
        [0, 0, 1, 1, 0],
        [1, 1, 1, 0, 0],
    ]
    assert mask == expected

    with pytest.raises(BuildError) as excinfo:
        golden_pt._reference_segmentation(raw, classes=["road"], original_hws=[[3, 5]], size=size)
    assert excinfo.value.stage == "reference"
    assert excinfo.value.field == "raw.output"


# ---------------------------------------------------------------------------
# 真实导出 -> 构包（stub verify）
# ---------------------------------------------------------------------------
def test_segmentation_chain_builds_package_with_semantic_masks(tmp_path, monkeypatch, capsys):
    cfg, profile, _, model = _route_setup(seed=7)
    checkpoint = _save_state_dict(tmp_path, model)
    classes_path = write_classes(tmp_path, CLASSES)
    output = tmp_path / "package-segmentation"
    calls = _stub_runtime(monkeypatch)

    exit_code = builder.main(
        [
            "--config",
            SEGMENTATION_CONFIG,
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
    assert summary["task_type"] == "segmentation"
    assert summary["entry"] == "predict"
    assert summary["weight_source"] == "state_dict"
    assert summary["verified"] is True
    assert summary["case_count"] == 4
    assert staging_entries(str(tmp_path)) == []
    assert len(calls) == 1 and calls[0][2] == summary["case_count"]
    assert not os.path.exists(calls[0][1])

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_type"] == "segmentation"
    assert manifest["resources"] == [{"role": "classes", "path": "resources/classes.json"}]
    entry = manifest["entries"]["predict"]
    assert entry["graph"] == "graphs/model.onnx"
    assert entry["opset"] == 17
    assert entry["inputs"][0]["name"] == "image"
    assert entry["inputs"][0]["shape"] == ["B", 3, 64, 64]
    assert entry["output_path_map"] == {"output": "output"}
    assert entry["outputs"] == [
        {
            "axes": "NCHW",
            "dtype": "float32",
            "name": "output",
            "semantic": "semantic_logits",
            "shape": ["B", 3, 64, 64],
        }
    ]
    post = manifest["postprocess"]
    assert post["algorithm"] == "semantic_argmax_nearest"
    assert post["params"]["tie_break"] == "lowest_class_id"
    assert post["params"]["resize"] == "nearest"
    assert post["params"]["class_axis"] == 1
    assert manifest["preprocess"]["params"]["crop"] == {"enabled": False}
    assert manifest["preprocess"]["params"]["size_hw"] == [64, 64]

    classes = json.loads((output / "resources" / "classes.json").read_text(encoding="utf-8"))
    assert classes == {"classes": CLASSES}
    cases = json.loads((output / "verification" / "cases.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in cases["cases"]] == ["b1_00", "b2_00", "b3_00", "b4_00"]

    from dvisionix.inference.preprocess import PreprocessPipeline

    preprocess = export_plan.validate_capabilities(cfg, profile)[2]
    pipeline = PreprocessPipeline(preprocess)
    model.eval()
    for case in cases["cases"]:
        assert case["batch_size"] == len(case["images"])
        assert case["tolerance"] == golden_pt.TOLERANCE
        assert case["outputs"]["output"]["axes"] == "NCHW"
        assert case["outputs"]["output"]["shape"] == [case["batch_size"], 3, 64, 64]
        input_array = _read_f32le(
            output / case["inputs"]["image"]["path"], case["inputs"]["image"]["shape"]
        )
        raw = _read_f32le(
            output / case["outputs"]["output"]["path"], case["outputs"]["output"]["shape"]
        )
        with torch.no_grad():
            pt_logits = model(torch.from_numpy(input_array))
        assert _closed(raw, pt_logits.numpy())

        class_map = np.argmax(raw, axis=1)
        expected = json.loads((output / case["expected"]).read_text(encoding="utf-8"))
        assert len(expected) == case["batch_size"]
        for index, sample in enumerate(expected):
            assert sample["kind"] == "dvx_prediction"
            assert sample["schema_version"] == 1
            assert sample["task_type"] == "segmentation"
            assert sample["entry"] == "predict"
            assert sample["index"] == index
            original_h, original_w = sample["original_hw"]
            rows = (np.arange(original_h, dtype=np.int64) * 64) // original_h
            cols = (np.arange(original_w, dtype=np.int64) * 64) // original_w
            mask = class_map[index][rows][:, cols]
            assert sample["result"] == {"mask": mask.tolist()}
            assert len(mask) == original_h and all(len(row) == original_w for row in mask)
            assert mask.min() >= 0 and mask.max() <= 2

    first = next(case for case in cases["cases"] if case["id"] == "b1_00")
    tensor, meta = pipeline(str(output / first["images"][0]))
    assert [int(meta.original_size[0]), int(meta.original_size[1])] == [23, 37]
    assert _closed(
        _read_f32le(output / first["inputs"]["image"]["path"], first["inputs"]["image"]["shape"]),
        tensor.detach().numpy().astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 拒绝用例
# ---------------------------------------------------------------------------
def test_segmentation_cli_rejections_leave_no_output(tmp_path, capsys, monkeypatch):
    _stub_runtime(monkeypatch)
    existing = tmp_path / "existing"
    existing.mkdir()
    exit_code = builder.main(
        [
            "--config",
            SEGMENTATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, CLASSES),
            "--output",
            str(existing),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[output]" in captured.err
    assert "refusing to overwrite an existing output path" in captured.err
    assert os.listdir(existing) == []

    wrong = write_classes(tmp_path, ["road", "sky"], "wrong-count.json")
    output = tmp_path / "out-wrong-classes"
    exit_code = builder.main(
        [
            "--config",
            SEGMENTATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            wrong,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[classes]" in captured.err
    assert "classes table length must equal model.num_classes" in captured.err
    assert not os.path.lexists(output)
    assert staging_entries(str(tmp_path)) == []
