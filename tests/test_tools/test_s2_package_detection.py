# -*- coding: utf-8 -*-
"""S2 构包器检测路线（yolo + sequential_backbone + PANet + yolo_head）。

覆盖：配置/模型签名、--classes 必填与类表、权重信任边界、PT 黄金数值与
独立性（PT 前向 raw 独立解码，不 import 运行端/ORT）、真实导出→构包
（stub verify）、默认非空与临时高阈值空结果、拒绝用例。
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_tools._s2_support import (
    DETECTION_CONFIG,
    REPO_ROOT,
    staging_entries,
    temporary_base_config,
    write_classes,
)
from tools import build_model_package as builder
from tools._s2_package import BuildError, export_plan, golden_pt, profiles, writer
from tools._s2_package.profiles import require_implemented, route_for

pytestmark = pytest.mark.unit

CLASSES = ["car", "person", "bike"]
EXPECTED_DEFAULT_PARAMS = {
    "strides": [4, 8, 16, 32],
    "topk_per_level": 1000,
    "score_threshold": 0.3,
    "iou_threshold": 0.5,
    "max_detections": 100,
}
LAYOUT_NAMES = ["cls_0", "cls_1", "cls_2", "cls_3", "reg_0", "reg_1", "reg_2", "reg_3"]
LAYOUT_PATHS = ["cls[0]", "cls[1]", "cls[2]", "cls[3]", "reg[0]", "reg[1]", "reg[2]", "reg[3]"]
HUGE_INTEGER = 10**400


def _route_setup(seed=7, config_path=DETECTION_CONFIG):
    cfg = profiles.load_config(config_path)
    profile, count = route_for(cfg)
    torch.manual_seed(seed)
    model = export_plan.build_route_model(cfg, profile)
    return cfg, profile, count, model


def _save_state_dict(tmp_path, model, name="det.pt", *, wrapper=False):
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
        # 黄金 cases 必须在 verify 之前落盘；替身只回报已存在的文档，不生成任何期望。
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
def test_detection_route_profile_and_model_signature():
    cfg, profile, count, model = _route_setup()
    assert profile.task_type == "detection"
    assert count == 3
    assert profile.implemented is True
    require_implemented(profile)
    assert profile.entry == "predict"
    assert profile.classes_mode == "required"
    assert (
        profile.manifest_output_name,
        profile.manifest_output_axes,
        profile.manifest_output_semantic,
    ) == ("output", "NCHW", "detection_raw")
    assert type(model).__name__ == "YOLODetector"
    assert list(model.head.strides) == list(profiles.DETECTION_STRIDES)
    assert profiles.detection_task_params(cfg) == EXPECTED_DEFAULT_PARAMS

    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 64, 64)
    assert image_size == 64
    assert preprocess.task_type == "detection"
    assert isinstance(normalize, dict)
    pre = writer.build_preprocess_block(preprocess, task_type="detection", image_size=64)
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
        outputs = model(torch.zeros(2, 3, 64, 64))
    assert set(outputs) == {"cls", "reg"}
    assert [tuple(t.shape) for t in outputs["cls"]] == [
        (2, 3, 16, 16),
        (2, 3, 8, 8),
        (2, 3, 4, 4),
        (2, 3, 2, 2),
    ]
    assert [tuple(t.shape) for t in outputs["reg"]] == [
        (2, 4, 16, 16),
        (2, 4, 8, 8),
        (2, 4, 4, 4),
        (2, 4, 2, 2),
    ]

    params = profiles.detection_task_params(cfg)
    layout = writer.expected_output_layout(
        "detection", image_size=64, class_count=3, detection_params=params
    )
    assert [spec["name"] for spec in layout] == LAYOUT_NAMES
    assert [spec["path"] for spec in layout] == LAYOUT_PATHS
    assert [spec["shape_suffix"] for spec in layout] == [
        [3, 16, 16],
        [3, 8, 8],
        [3, 4, 4],
        [3, 2, 2],
        [4, 16, 16],
        [4, 8, 8],
        [4, 4, 4],
        [4, 2, 2],
    ]
    assert [spec["level"] for spec in layout] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert all(spec["axes"] == "NCHW" and spec["semantic"] == "detection_raw" for spec in layout)

    post = writer.build_postprocess_block("detection", detection_params=params)
    assert post["algorithm"] == "yolo_ltrb_nms"
    assert post["order"] == [
        "graph_raw",
        "decode_candidates",
        "class_offset_nms",
        "inverse_transform",
        "assemble",
    ]
    assert post["params"]["score_threshold"] == 0.3
    assert post["params"]["iou_threshold"] == 0.5
    assert post["params"]["max_detections"] == 100
    assert post["params"]["topk_per_level"] == 1000
    assert post["params"]["strides"] == [4, 8, 16, 32]
    assert post["params"]["cls_outputs"] == LAYOUT_NAMES[:4]
    assert post["params"]["reg_outputs"] == LAYOUT_NAMES[4:]
    assert post["params"]["score_activation"] == "sigmoid"


@pytest.mark.parametrize(
    "mutate,field",
    [
        (lambda c: c["model"].__setitem__("type", "faster_rcnn"), "model.type"),
        (
            lambda c: c["model"]["backbone"].__setitem__("type", "mobilenetv3_backbone"),
            "model.backbone.type",
        ),
        (lambda c: c["model"]["neck"].__setitem__("type", "fpn"), "model.neck.type"),
        (lambda c: c["model"]["head"].__setitem__("type", "detection_head"), "model.head.type"),
        (lambda c: c["model"]["head"].__setitem__("strides", [4, 8, 16, 64]), "model.head.strides"),
        (lambda c: c["model"]["head"].__setitem__("strides", [4, 8, 16]), "model.head.strides"),
        (
            lambda c: c["model"]["backbone"].__setitem__("in_channels", 4),
            "model.backbone.in_channels",
        ),
        (lambda c: c["model"].__setitem__("num_classes", None), "model.num_classes"),
        (lambda c: c["model"]["head"].__setitem__("num_classes", 5), "model"),
        (lambda c: c["model"].__setitem__("num_classes", 0), "model.num_classes"),
    ],
)
def test_detection_route_rejects_unapproved_signatures(mutate, field):
    cfg = profiles.load_config(DETECTION_CONFIG)
    mutate(cfg)
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = excinfo.value
    assert exc.stage == "route"
    assert exc.field == field


@pytest.mark.parametrize(
    "task_cfg,field",
    [
        ({"score_threshold": 1.5}, "task.score_threshold"),
        ({"score_threshold": True}, "task.score_threshold"),
        ({"score_threshold": float("nan")}, "task.score_threshold"),
        ({"score_threshold": float("inf")}, "task.score_threshold"),
        ({"score_threshold": float("-inf")}, "task.score_threshold"),
        ({"score_threshold": "0.5"}, "task.score_threshold"),
        ({"score_threshold": None}, "task.score_threshold"),
        ({"score_threshold": HUGE_INTEGER}, "task.score_threshold"),
        ({"score_threshold": -HUGE_INTEGER}, "task.score_threshold"),
        ({"iou_threshold": -0.1}, "task.iou_threshold"),
        ({"iou_threshold": True}, "task.iou_threshold"),
        ({"iou_threshold": float("nan")}, "task.iou_threshold"),
        ({"iou_threshold": float("inf")}, "task.iou_threshold"),
        ({"iou_threshold": "0.5"}, "task.iou_threshold"),
        ({"iou_threshold": None}, "task.iou_threshold"),
        ({"iou_threshold": HUGE_INTEGER}, "task.iou_threshold"),
        ({"iou_threshold": -HUGE_INTEGER}, "task.iou_threshold"),
        ({"max_detections": 0}, "task.max_detections"),
        ({"max_detections": 1.0}, "task.max_detections"),
        ({"max_detections": True}, "task.max_detections"),
        ({"max_detections": None}, "task.max_detections"),
        ({"max_detections": "5"}, "task.max_detections"),
        ({"max_detections": -HUGE_INTEGER}, "task.max_detections"),
        ("bad", "task"),
    ],
)
def test_detection_task_params_are_validated(task_cfg, field):
    cfg = profiles.load_config(DETECTION_CONFIG)
    cfg["task"] = task_cfg
    with pytest.raises(BuildError) as excinfo:
        profiles.detection_task_params(cfg)
    exc = excinfo.value
    assert exc.stage == "route"
    assert exc.field == field


def test_detection_task_thresholds_come_from_config_and_are_validated_on_route(tmp_path):
    """配置 task.* 优先（主库 Config 不是 Mapping）；非法值在 route 阶段拒绝。"""
    high = temporary_base_config(
        tmp_path,
        DETECTION_CONFIG,
        "task:\n  score_threshold: 1.0\n  iou_threshold: 0.6\n  max_detections: 7\n",
        "det-task.yaml",
    )
    cfg, profile, count, _ = _route_setup(seed=1, config_path=high)
    assert count == 3 and profile.task_type == "detection"
    assert profiles.detection_task_params(cfg) == {
        "strides": [4, 8, 16, 32],
        "topk_per_level": 1000,
        "score_threshold": 1.0,
        "iou_threshold": 0.6,
        "max_detections": 7,
    }
    assert profiles.detection_task_params(profiles.load_config(DETECTION_CONFIG)) == (
        EXPECTED_DEFAULT_PARAMS
    )

    cfg["task"] = {"score_threshold": 1.5}
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert excinfo.value.stage == "route"
    assert excinfo.value.field == "task.score_threshold"


@pytest.mark.parametrize("name", ["score_threshold", "iou_threshold"])
@pytest.mark.parametrize(
    "value",
    [
        HUGE_INTEGER,
        -HUGE_INTEGER,
        True,
        "0.5",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        1.5,
    ],
)
def test_detection_postprocess_rejects_huge_and_invalid_thresholds_structurally(name, value):
    """task-67：writer 校验对 10**400 与既有非法值一律结构化 BuildError（manifest 阶段）。"""
    params = {
        "strides": [4, 8, 16, 32],
        "topk_per_level": 1000,
        "score_threshold": 0.3,
        "iou_threshold": 0.5,
        "max_detections": 100,
    }
    params[name] = value
    with pytest.raises(BuildError) as excinfo:
        writer.build_postprocess_block("detection", detection_params=params)
    exc = excinfo.value
    assert exc.stage == "manifest"
    assert exc.field == f"postprocess.params.{name}"
    assert exc.expected == "finite number in [0, 1]"
    assert exc.message == f"detection {name} must be a finite number in [0, 1]"
    assert exc.actual == value or (isinstance(value, float) and value != value)


def test_writer_finite_number_helper_does_not_overflow_on_huge_int():
    """task-67：writer 共享数值 helper 对 10**400 返回 False，而非抛原生 OverflowError。"""
    assert writer._is_finite_number(HUGE_INTEGER) is False
    assert writer._is_finite_number(-HUGE_INTEGER) is False
    assert writer._is_finite_number(float("nan")) is False
    assert writer._is_finite_number(float("inf")) is False
    assert writer._is_finite_number(True) is False
    assert writer._is_finite_number("0.5") is False
    assert writer._is_finite_number(None) is False
    assert writer._is_finite_number(0.3) is True
    assert writer._is_finite_number(0) is True


def test_detection_large_max_detections_integer_keeps_existing_behavior():
    """task-67 回归：max_detections 为正整数语义，巨大整数不触 float 转换，既有行为不变。"""
    cfg = profiles.load_config(DETECTION_CONFIG)
    cfg["task"] = {"max_detections": HUGE_INTEGER}
    params = profiles.detection_task_params(cfg)
    assert params["max_detections"] == HUGE_INTEGER
    assert params["score_threshold"] == 0.3
    assert params["iou_threshold"] == 0.5
    post = writer.build_postprocess_block("detection", detection_params=params)
    assert post["params"]["max_detections"] == HUGE_INTEGER

    cfg["task"] = {"max_detections": -HUGE_INTEGER}
    with pytest.raises(BuildError) as excinfo:
        profiles.detection_task_params(cfg)
    assert excinfo.value.stage == "route"
    assert excinfo.value.field == "task.max_detections"


@pytest.mark.parametrize("score,iou", [(0.0, 0.0), (1.0, 1.0), (0, 1), (0.3, 0.5)])
def test_detection_threshold_closed_interval_boundaries_stay_accepted(score, iou):
    """task-67 回归：[0, 1] 闭区间边界、整数形式的合法阈值与默认值语义保持不变。"""
    cfg = profiles.load_config(DETECTION_CONFIG)
    cfg["task"] = {"score_threshold": score, "iou_threshold": iou, "max_detections": 1}
    params = profiles.detection_task_params(cfg)
    assert params["score_threshold"] == float(score)
    assert params["iou_threshold"] == float(iou)
    assert isinstance(params["score_threshold"], float)
    assert isinstance(params["iou_threshold"], float)
    assert params["max_detections"] == 1
    post = writer.build_postprocess_block("detection", detection_params=params)
    assert post["params"]["score_threshold"] == float(score)
    assert post["params"]["iou_threshold"] == float(iou)
    assert post["params"]["max_detections"] == 1


# ---------------------------------------------------------------------------
# 类表与权重信任
# ---------------------------------------------------------------------------
def test_detection_classes_are_required_and_counted(tmp_path):
    cfg = profiles.load_config(DETECTION_CONFIG)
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
        ({"classes": ["car", "person"]}, "classes table length must equal model.num_classes"),
        ({"classes": ["car", "car", "bike"]}, "duplicate"),
        ({"classes": ["car", "person", "bike", "bus"]}, "classes table length"),
        ({"labels": CLASSES}, "must contain exactly {'classes'}"),
        ({"classes": ["car", "", "bike"]}, "non-empty"),
        (["car", "person", "bike"], "root must be a JSON object"),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(BuildError) as excinfo:
            profiles.load_classes(str(bad), profile=profile, cfg=cfg, class_count=count)
        assert excinfo.value.stage == "classes"
        assert fragment in excinfo.value.message

    cfg["data"]["classes"] = ["car", "person", "bus"]
    with pytest.raises(BuildError) as excinfo:
        profiles.load_classes(good, profile=profile, cfg=cfg, class_count=count)
    assert excinfo.value.stage == "classes"
    assert excinfo.value.field == "data.classes"


def test_detection_cli_requires_classes_before_any_work(tmp_path, capsys):
    output = tmp_path / "out"
    exit_code = builder.main(
        [
            "--config",
            DETECTION_CONFIG,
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


def test_detection_weight_trust_boundary(tmp_path):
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
    assert exc.expected == "pure mapping str -> Tensor"
    assert "--trusted" in (exc.hint or "")
    assert "pure tensor state_dict" in exc.message
    assert export_plan.load_weights(fresh, wrapper, trusted=True) == "trainer_checkpoint"


# ---------------------------------------------------------------------------
# PT 黄金参考：独立性与数值
# ---------------------------------------------------------------------------
def test_detection_golden_reference_is_pt_side_and_independent():
    source = (REPO_ROOT / "tools" / "_s2_package" / "golden_pt.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots.isdisjoint({"dvx_runtime", "onnxruntime", "onnx"})
    assert "run_runtime_verify" not in source


def test_detection_reference_decode_numerics_and_inverse_transform():
    size = 8
    stride = 4
    params = {
        "strides": [stride],
        "cls_outputs": ["cls_0"],
        "reg_outputs": ["reg_0"],
        "grid_offset": 0.5,
        "score_threshold": 0.3,
        "iou_threshold": 0.5,
        "max_detections": 10,
        "topk_per_level": 10,
    }
    cls = np.full((1, 1, 2, 2), -10.0, dtype=np.float32)
    cls[0, 0, 1, 0] = 10.0  # (y=1, x=0) -> location 2, class 0
    reg = np.zeros((1, 4, 2, 2), dtype=np.float32)
    reg[0, :, 1, 0] = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    raws = {"cls_0": cls, "reg_0": reg}

    result = golden_pt._reference_detection(
        raws, params=params, classes=["car"], original_hws=[[8, 8]], size=size
    )[0]
    expected_score = float(np.float32(1.0 / (1.0 + np.exp(-10.0))))
    # cx=(0+0.5)*4=2, cy=(1+0.5)*4=6, ltrb 各 1*4=4 -> [-2,2,6,10] 裁剪到 [0,8]
    # 8x8 原图 scale=1，再裁剪到 [0,7]。
    assert result["scores"] == pytest.approx([expected_score], abs=1e-6)
    assert result["labels"] == [0]
    assert np.allclose(
        np.asarray(result["boxes"], dtype=np.float64),
        np.asarray([[0.0, 2.0, 6.0, 7.0]], dtype=np.float64),
        atol=1e-6,
        rtol=0.0,
    )

    # 同一 raw 在非方原图 (H=4, W=8)：x 不缩、y 除 2，再裁到 [0, 7] / [0, 3]。
    non_square = golden_pt._reference_detection(
        raws, params=params, classes=["car"], original_hws=[[4, 8]], size=size
    )[0]
    assert non_square["scores"] == pytest.approx([expected_score], abs=1e-6)
    assert non_square["labels"] == [0]
    assert np.allclose(
        np.asarray(non_square["boxes"], dtype=np.float64),
        np.asarray([[0.0, 1.0, 6.0, 3.0]], dtype=np.float64),
        atol=1e-6,
        rtol=0.0,
    )


def test_detection_reference_default_is_nonempty_and_threshold_one_is_empty(tmp_path):
    cfg, profile, _, model = _route_setup(seed=7)
    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    assert tuple(input_shape) == (3, 64, 64)
    params = profiles.detection_task_params(cfg)
    layout = writer.expected_output_layout(
        "detection", image_size=image_size, class_count=3, detection_params=params
    )
    postprocess = writer.build_postprocess_block("detection", detection_params=params)

    reference = golden_pt.build_reference(
        str(tmp_path / "ref-default"),
        model=model,
        preprocess=preprocess,
        task_type="detection",
        classes=CLASSES,
        heads=None,
        layout=layout,
        postprocess_params=postprocess["params"],
        entry="predict",
        image_size=image_size,
    )
    assert reference["case_count"] == 4
    for case in reference["cases"]["cases"]:
        expected = json.loads(
            (tmp_path / "ref-default" / case["expected"]).read_text(encoding="utf-8")
        )
        assert len(expected) == case["batch_size"]
        for sample in expected:
            result = sample["result"]
            assert set(result) == {"boxes", "scores", "labels"}
            assert len(result["boxes"]) == len(result["scores"]) == len(result["labels"]) == 100
            assert all(score >= 0.3 for score in result["scores"])
            assert result["scores"] == sorted(result["scores"], reverse=True)
            assert all(label in (0, 1, 2) for label in result["labels"])
            original_h, original_w = sample["original_hw"]
            for box in result["boxes"]:
                assert 0.0 <= box[0] <= original_w - 1 + 1e-4
                assert 0.0 <= box[2] <= original_w - 1 + 1e-4
                assert 0.0 <= box[1] <= original_h - 1 + 1e-4
                assert 0.0 <= box[3] <= original_h - 1 + 1e-4

    high_params = dict(postprocess["params"])
    high_params["score_threshold"] = 1.0
    empty = golden_pt.build_reference(
        str(tmp_path / "ref-high"),
        model=model,
        preprocess=preprocess,
        task_type="detection",
        classes=CLASSES,
        heads=None,
        layout=layout,
        postprocess_params=high_params,
        entry="predict",
        image_size=image_size,
    )
    for case in empty["cases"]["cases"]:
        expected = json.loads(
            (tmp_path / "ref-high" / case["expected"]).read_text(encoding="utf-8")
        )
        for sample in expected:
            result = sample["result"]
            assert result["boxes"] == []
            assert result["scores"] == []
            assert result["labels"] == []


# ---------------------------------------------------------------------------
# 真实导出 -> 构包（stub verify）
# ---------------------------------------------------------------------------
def test_detection_chain_builds_package_with_default_nonempty_results(
    tmp_path, monkeypatch, capsys
):
    cfg, profile, _, model = _route_setup(seed=7)
    preprocess = export_plan.validate_capabilities(cfg, profile)[2]
    checkpoint = _save_state_dict(tmp_path, model)
    classes_path = write_classes(tmp_path, CLASSES)
    output = tmp_path / "package-detection"
    calls = _stub_runtime(monkeypatch)

    exit_code = builder.main(
        [
            "--config",
            DETECTION_CONFIG,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["kind"] == "dvx_model_package"
    assert summary["task_type"] == "detection"
    assert summary["entry"] == "predict"
    assert summary["weight_source"] == "state_dict"
    assert summary["verified"] is True
    assert summary["case_count"] == 4
    assert staging_entries(str(tmp_path)) == []
    assert len(calls) == 1
    runtime_python, staging_dir, case_count = calls[0]
    assert runtime_python == "/fake/clean-runtime/bin/python"
    assert case_count == summary["case_count"]
    assert os.path.basename(staging_dir).startswith(".package-detection.staging-")
    assert not os.path.exists(staging_dir)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_type"] == "detection"
    assert manifest["kind"] == "dvx_model_package"
    assert manifest["resources"] == [{"role": "classes", "path": "resources/classes.json"}]
    entry = manifest["entries"]["predict"]
    assert entry["graph"] == "graphs/model.onnx"
    assert entry["opset"] == 17
    assert entry["inputs"][0]["name"] == "image"
    assert entry["inputs"][0]["shape"] == ["B", 3, 64, 64]
    assert entry["inputs"][0]["axes"] == "NCHW"
    assert [item["name"] for item in entry["outputs"]] == LAYOUT_NAMES
    assert entry["output_path_map"] == dict(zip(LAYOUT_NAMES, LAYOUT_PATHS))
    assert [item["shape"] for item in entry["outputs"]] == [
        ["B", 3, 16, 16],
        ["B", 3, 8, 8],
        ["B", 3, 4, 4],
        ["B", 3, 2, 2],
        ["B", 4, 16, 16],
        ["B", 4, 8, 8],
        ["B", 4, 4, 4],
        ["B", 4, 2, 2],
    ]
    assert [item["level"] for item in entry["outputs"]] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert all(
        item["axes"] == "NCHW" and item["semantic"] == "detection_raw" for item in entry["outputs"]
    )
    post = manifest["postprocess"]
    assert post["algorithm"] == "yolo_ltrb_nms"
    assert post["params"]["score_threshold"] == 0.3
    assert post["params"]["iou_threshold"] == 0.5
    assert post["params"]["max_detections"] == 100
    assert post["params"]["strides"] == [4, 8, 16, 32]
    assert post["params"]["cls_outputs"] == LAYOUT_NAMES[:4]
    assert post["params"]["reg_outputs"] == LAYOUT_NAMES[4:]
    assert manifest["preprocess"]["params"]["crop"] == {"enabled": False}
    assert manifest["preprocess"]["params"]["size_hw"] == [64, 64]

    classes = json.loads((output / "resources" / "classes.json").read_text(encoding="utf-8"))
    assert classes == {"classes": CLASSES}
    cases = json.loads((output / "verification" / "cases.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in cases["cases"]] == ["b1_00", "b2_00", "b3_00", "b4_00"]

    from dvisionix.inference.preprocess import PreprocessPipeline

    pipeline = PreprocessPipeline(preprocess)
    model.eval()
    for case in cases["cases"]:
        assert case["batch_size"] == len(case["images"])
        assert case["tolerance"] == golden_pt.TOLERANCE
        input_array = _read_f32le(
            output / case["inputs"]["image"]["path"], case["inputs"]["image"]["shape"]
        )
        assert input_array.dtype == np.float32
        with torch.no_grad():
            pt_outputs = model(torch.from_numpy(input_array))
        for spec in entry["outputs"]:
            name = spec["name"]
            branch, level = name.rsplit("_", 1)
            raw = _read_f32le(
                output / case["outputs"][name]["path"], case["outputs"][name]["shape"]
            )
            assert _closed(raw, pt_outputs[branch][int(level)].numpy())
        expected = json.loads((output / case["expected"]).read_text(encoding="utf-8"))
        assert len(expected) == case["batch_size"]
        for sample in expected:
            assert sample["kind"] == "dvx_prediction"
            assert sample["schema_version"] == 1
            assert sample["task_type"] == "detection"
            assert sample["entry"] == "predict"
            result = sample["result"]
            assert len(result["boxes"]) == len(result["scores"]) == len(result["labels"]) == 100
            assert result["scores"] == sorted(result["scores"], reverse=True)
            assert all(score >= 0.3 for score in result["scores"])
            assert all(label in (0, 1, 2) for label in result["labels"])
            original_h, original_w = sample["original_hw"]
            for box in result["boxes"]:
                assert 0.0 <= box[0] <= original_w - 1 + 1e-4
                assert 0.0 <= box[2] <= original_w - 1 + 1e-4
                assert 0.0 <= box[1] <= original_h - 1 + 1e-4
                assert 0.0 <= box[3] <= original_h - 1 + 1e-4

    # PT 预处理来自包内合成图：同一 pipeline 重放与存储输入一致（非运行端生成）。
    first = next(case for case in cases["cases"] if case["id"] == "b1_00")
    tensor, meta = pipeline(str(output / first["images"][0]))
    assert [int(meta.original_size[0]), int(meta.original_size[1])] == [23, 37]
    assert _closed(
        _read_f32le(output / first["inputs"]["image"]["path"], first["inputs"]["image"]["shape"]),
        tensor.detach().numpy().astype(np.float32),
    )


def test_detection_chain_high_threshold_config_gives_empty_results_outside_repo(
    tmp_path, monkeypatch, capsys
):
    high_config = temporary_base_config(
        tmp_path,
        DETECTION_CONFIG,
        "task:\n  score_threshold: 1.0\n",
        "det-high.yaml",
    )
    assert REPO_ROOT not in Path(high_config).resolve().parents
    cfg, profile, count, model = _route_setup(seed=7, config_path=high_config)
    assert count == 3
    assert profiles.detection_task_params(cfg)["score_threshold"] == 1.0
    checkpoint = _save_state_dict(tmp_path, model)
    classes_path = write_classes(tmp_path, CLASSES, "classes-high.json")
    output = tmp_path / "package-detection-empty"
    calls = _stub_runtime(monkeypatch)

    exit_code = builder.main(
        [
            "--config",
            high_config,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["task_type"] == "detection"
    assert summary["verified"] is True
    assert len(calls) == 1
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["postprocess"]["params"]["score_threshold"] == 1.0
    assert manifest["postprocess"]["params"]["iou_threshold"] == 0.5
    assert manifest["postprocess"]["params"]["max_detections"] == 100
    cases = json.loads((output / "verification" / "cases.json").read_text(encoding="utf-8"))
    assert len(cases["cases"]) == 4
    for case in cases["cases"]:
        expected = json.loads((output / case["expected"]).read_text(encoding="utf-8"))
        assert len(expected) == case["batch_size"]
        for sample in expected:
            result = sample["result"]
            assert result["boxes"] == []
            assert result["scores"] == []
            assert result["labels"] == []
    # 官方配置未被改写；高阈值配置只存在于 tmp_path。
    assert profiles.detection_task_params(profiles.load_config(DETECTION_CONFIG)) == (
        EXPECTED_DEFAULT_PARAMS
    )


# ---------------------------------------------------------------------------
# 拒绝用例
# ---------------------------------------------------------------------------
def test_detection_cli_rejections_leave_no_output(tmp_path, capsys, monkeypatch):
    _stub_runtime(monkeypatch)
    existing = tmp_path / "existing"
    existing.mkdir()
    exit_code = builder.main(
        [
            "--config",
            DETECTION_CONFIG,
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

    wrong = write_classes(tmp_path, ["car", "person"], "wrong-count.json")
    output = tmp_path / "out-wrong-classes"
    exit_code = builder.main(
        [
            "--config",
            DETECTION_CONFIG,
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

    bad_task = temporary_base_config(
        tmp_path,
        DETECTION_CONFIG,
        "task:\n  score_threshold: 1.5\n",
        "det-bad-task.yaml",
    )
    output = tmp_path / "out-bad-task"
    exit_code = builder.main(
        [
            "--config",
            bad_task,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, CLASSES, "classes2.json"),
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1 and captured.out == ""
    assert "[route]" in captured.err
    assert "task.score_threshold" in captured.err
    assert not os.path.lexists(output)
    assert staging_entries(str(tmp_path)) == []
