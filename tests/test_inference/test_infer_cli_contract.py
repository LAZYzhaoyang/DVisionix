# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-047 回归测试：infer 输出保留相对目录 / 读取 task 阈值 / Results JSON schema 版本。
"""BUG-047 回归测试：``tools/infer.py`` 输出路径、任务阈值与 Results JSON schema。

修复前的问题：

- 输出按 ``<stem>`` 平铺：递归目录下 ``a/x.jpg`` 与 ``b/x.jpg`` 写同一个
  ``x.json``，后写覆盖先写，前一张结果永久丢失；
- 不读取 ``cfg.task`` 的阈值/后处理参数（``score_threshold`` / ``mask_threshold`` /
  ``max_detections`` 等），始终用预测器默认值，结果不可复现；
- ``Results`` 写盘 JSON 无 ``schema_version``，消费方无法判断字段版本，也没有校验入口。

修复后：

- 目录输入的输出路径镜像输入的相对目录：``output/a/x.json``、``output/b/x.json``；
  ``--save-vis`` 同步写 ``output/<相对目录>/<stem>_vis.jpg`` 并自动建目录；单文件输入
  与单层目录输入保持原有 ``output/<stem>.json`` 布局（向后兼容）；同一相对目录下
  同 stem 不同扩展名（如 ``x.jpg``/``x.png``）在写盘前抛 ``ConfigError``，不再静默覆盖；
- 阈值优先级：**显式 CLI > cfg.task > 预测器默认**；支持 ``score_threshold`` /
  ``iou_threshold`` / ``mask_threshold`` / ``max_detections``（按任务预测器构造参数
  校验适用键）；新增可选 CLI 参数 ``--score-threshold`` / ``--iou-threshold`` /
  ``--mask-threshold`` / ``--max-detections``；
- ``Results.to_dict()`` 追加 ``schema_version``（当前 1）；``validate_results_schema``
  接受当前版本、拒绝缺失/未知版本；``Results.load`` 对缺失版本的旧 JSON 兼容读取并
  发 ``DeprecationWarning``，对未知版本抛 ``InferenceError``。
"""

import json
import os

import cv2
import numpy as np
import pytest
import torch

from dvisionix.config import Config
from dvisionix.errors import ConfigError, InferenceError
from dvisionix.inference import Results
from dvisionix.models import build_model

pytestmark = pytest.mark.unit

_IMAGE_SIZE = 32
_NUM_CLASSES = 3

_CLASSIFICATION_CONFIG = """\
task_type: classification
model:
  type: isolated_simple_cnn
  num_classes: 3
data:
  image_size: 32
"""

_MASKFORMER_FULL_CONFIG = """\
task_type: segmentation
model:
  type: segmentation_model
  num_classes: 3
  backbone:
    type: sequential_backbone
    features_only: true
    stages:
      - {type: conv_norm_act, in_channels: 3, out_channels: 16, stride: 2}
      - {type: conv_norm_act, in_channels: 16, out_channels: 32, stride: 2}
      - {type: conv_norm_act, in_channels: 32, out_channels: 64, stride: 2}
  head:
    type: maskformer_head
    num_classes: 3
    d_model: 32
    num_queries: 8
    output_mode: full
data:
  image_size: 64
task:
  score_threshold: 0.6
  mask_threshold: 0.7
  max_detections: 2
"""


def _write_image(path, color=(10, 20, 30), size=(_IMAGE_SIZE, _IMAGE_SIZE)):
    """写一张可解码的纯色测试图，返回路径字符串。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    image[:] = color
    assert cv2.imwrite(str(path), image)
    return str(path)


def _classification_setup(tmp_path):
    """写出分类配置与同构 IsolatedSimpleCNN 纯 state_dict checkpoint。"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_CLASSIFICATION_CONFIG, encoding="utf-8")
    cfg = Config.from_yaml(str(config_path))
    model = build_model(cfg.model.to_dict())
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    return str(config_path), str(checkpoint)


def _detection_config_text(score_threshold, iou_threshold, max_detections):
    """构造带 task 阈值的网格检测配置文本。"""
    return (
        "task_type: detection\n"
        "model:\n"
        "  type: isolated_grid_detection\n"
        "  num_classes: 3\n"
        "  in_channels: 3\n"
        "data:\n"
        "  image_size: 64\n"
        "task:\n"
        f"  score_threshold: {score_threshold}\n"
        f"  iou_threshold: {iou_threshold}\n"
        f"  max_detections: {max_detections}\n"
    )


def _detection_setup(
    tmp_path,
    name,
    *,
    score_threshold=0.3,
    iou_threshold=0.5,
    max_detections=100,
    state=None,
    seed=0,
):
    """写出检测配置与 checkpoint；``state`` 可复用同一份权重以隔离阈值变量。"""
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(
        _detection_config_text(score_threshold, iou_threshold, max_detections),
        encoding="utf-8",
    )
    cfg = Config.from_yaml(str(config_path))
    torch.manual_seed(seed)
    model = build_model(cfg.model.to_dict())
    if state is not None:
        model.load_state_dict(state)
    checkpoint = tmp_path / f"{name}.pt"
    torch.save(model.state_dict(), checkpoint)
    return str(config_path), str(checkpoint)


def _run_infer(config, checkpoint, input_path, output_dir, *extra_args):
    """以给定参数调用 ``tools/infer.py`` 的 main（直接传 argv，不依赖 sys.argv）。"""
    from tools.infer import main as infer_main

    argv = [
        "--config",
        config,
        "--checkpoint",
        checkpoint,
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--device",
        "cpu",
        *extra_args,
    ]
    infer_main(argv)


# ---------------------------------------------------------------------------
# 1. 输出路径保留相对目录 + 冲突报错
# ---------------------------------------------------------------------------


def test_recursive_directory_preserves_relative_output_paths(tmp_path):
    """递归目录同名图：输出镜像相对目录，两文件都保留且互不覆盖。"""
    config, checkpoint = _classification_setup(tmp_path)
    input_dir = tmp_path / "images"
    _write_image(input_dir / "a" / "x.png", color=(0, 0, 255))
    _write_image(input_dir / "b" / "x.png", color=(0, 255, 0))
    output_dir = tmp_path / "outputs"

    _run_infer(config, checkpoint, input_dir, output_dir, "--save-vis")

    # 相对目录被保留：a/x.json 与 b/x.json 同时存在；旧的平铺 x.json 不再产生。
    assert (output_dir / "a" / "x.json").is_file()
    assert (output_dir / "b" / "x.json").is_file()
    assert not (output_dir / "x.json").exists()
    # 可视化与 JSON 同步镜像相对目录。
    assert (output_dir / "a" / "x_vis.jpg").is_file()
    assert (output_dir / "b" / "x_vis.jpg").is_file()
    assert os.path.getsize(output_dir / "a" / "x_vis.jpg") > 0
    assert os.path.getsize(output_dir / "b" / "x_vis.jpg") > 0

    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION

    payload_a = json.loads((output_dir / "a" / "x.json").read_text(encoding="utf-8"))
    payload_b = json.loads((output_dir / "b" / "x.json").read_text(encoding="utf-8"))
    assert payload_a["image_path"].endswith(os.path.join("a", "x.png"))
    assert payload_b["image_path"].endswith(os.path.join("b", "x.png"))
    # 两张图各自的结果都成功写出（内容对应自己的原图路径，而非被覆盖）。
    assert payload_a["image_path"] != payload_b["image_path"]
    assert payload_a["schema_version"] == RESULTS_SCHEMA_VERSION
    assert payload_b["schema_version"] == RESULTS_SCHEMA_VERSION


def test_flat_directory_and_single_file_keep_legacy_output_layout(tmp_path):
    """单文件输入与单层目录输入仍输出到 ``output/<stem>.json``（向后兼容）。"""
    config, checkpoint = _classification_setup(tmp_path)
    flat_dir = tmp_path / "flat"
    image_path = _write_image(flat_dir / "sample.png")

    out_dir_input = tmp_path / "out_dir"
    _run_infer(config, checkpoint, flat_dir, out_dir_input)
    assert (out_dir_input / "sample.json").is_file()

    out_single = tmp_path / "out_single"
    _run_infer(config, checkpoint, image_path, out_single)
    assert (out_single / "sample.json").is_file()
    assert json.loads((out_single / "sample.json").read_text(encoding="utf-8"))[
        "image_path"
    ].endswith("sample.png")


def test_same_relative_stem_conflict_raises_before_writing(tmp_path):
    """同相对目录同 stem（x.jpg 与 x.png）会冲突：写盘前明确报错，不静默覆盖。"""
    config, checkpoint = _classification_setup(tmp_path)
    input_dir = tmp_path / "images"
    _write_image(input_dir / "a" / "x.jpg")
    _write_image(input_dir / "a" / "x.png")
    output_dir = tmp_path / "outputs"

    with pytest.raises(ConfigError, match="冲突"):
        _run_infer(config, checkpoint, input_dir, output_dir)

    assert not output_dir.exists()


# ---------------------------------------------------------------------------
# 2. cfg.task 阈值生效 + CLI 覆盖优先级
# ---------------------------------------------------------------------------


def test_task_config_thresholds_change_detection_outputs(tmp_path):
    """cfg.task 的 score_threshold / max_detections 必须改变推理结果数量。"""
    image_path = _write_image(tmp_path / "images" / "det.png", size=(64, 64))
    # 同一份权重，仅 task 阈值不同，保证结果差异只来自阈值配置。
    low_cfg, low_ckpt = _detection_setup(tmp_path, "low", score_threshold=0.0, max_detections=1)
    cfg = Config.from_yaml(low_cfg)
    torch.manual_seed(0)
    shared_state = build_model(cfg.model.to_dict()).state_dict()
    high_cfg, high_ckpt = _detection_setup(
        tmp_path,
        "high",
        score_threshold=1.0,
        max_detections=100,
        state=shared_state,
    )

    out_low = tmp_path / "out_low"
    _run_infer(low_cfg, low_ckpt, image_path, out_low)
    low_payload = json.loads((out_low / "det.json").read_text(encoding="utf-8"))
    assert len(low_payload["boxes"]) == 1  # max_detections=1 生效

    out_high = tmp_path / "out_high"
    _run_infer(high_cfg, high_ckpt, image_path, out_high)
    high_payload = json.loads((out_high / "det.json").read_text(encoding="utf-8"))
    assert high_payload["boxes"] == []  # score_threshold=1.0 过滤全部检测


def test_cli_threshold_overrides_task_config(tmp_path):
    """优先级：显式 CLI > cfg.task（task 配置要求全过滤，CLI 覆盖为 0.0 后应检出）。"""
    image_path = _write_image(tmp_path / "images" / "det.png", size=(64, 64))
    config, checkpoint = _detection_setup(
        tmp_path, "override", score_threshold=1.0, max_detections=100
    )
    output_dir = tmp_path / "out_override"

    _run_infer(
        config,
        checkpoint,
        image_path,
        output_dir,
        "--score-threshold",
        "0.0",
        "--max-detections",
        "1",
    )

    payload = json.loads((output_dir / "det.json").read_text(encoding="utf-8"))
    assert len(payload["boxes"]) == 1


def test_task_config_thresholds_are_passed_to_predictor(tmp_path, monkeypatch):
    """检测任务的 score_threshold / iou_threshold / max_detections 透传预测器构造。"""
    from tools import infer as infer_tool

    image_path = _write_image(tmp_path / "images" / "det.png", size=(64, 64))
    config, checkpoint = _detection_setup(
        tmp_path,
        "spy",
        score_threshold=0.25,
        iou_threshold=0.4,
        max_detections=9,
    )
    captured = []
    real_build = infer_tool.build_predictor

    def _spy(model, task_type, **kwargs):
        captured.append(dict(kwargs))
        return real_build(model, task_type, **kwargs)

    monkeypatch.setattr(infer_tool, "build_predictor", _spy)

    _run_infer(config, checkpoint, image_path, tmp_path / "out_spy")

    assert captured, "build_predictor 未被调用"
    assert captured[-1]["score_threshold"] == pytest.approx(0.25)
    assert captured[-1]["iou_threshold"] == pytest.approx(0.4)
    assert captured[-1]["max_detections"] == 9


def test_segmentation_task_mask_thresholds_reach_predictor(tmp_path, monkeypatch):
    """分割（MaskFormer full）任务的 score/mask/max_detections 透传预测器构造。"""
    from tools import infer as infer_tool

    config_path = tmp_path / "maskformer.yaml"
    config_path.write_text(_MASKFORMER_FULL_CONFIG, encoding="utf-8")
    cfg = Config.from_yaml(str(config_path))
    model = build_model(cfg.model.to_dict())
    checkpoint = tmp_path / "maskformer.pt"
    torch.save(model.state_dict(), checkpoint)
    image_path = _write_image(tmp_path / "images" / "full.png", color=(40, 80, 120), size=(37, 53))

    captured = []
    real_build = infer_tool.build_predictor

    def _spy(model, task_type, **kwargs):
        captured.append(dict(kwargs))
        return real_build(model, task_type, **kwargs)

    monkeypatch.setattr(infer_tool, "build_predictor", _spy)

    output_dir = tmp_path / "out_full"
    _run_infer(str(config_path), str(checkpoint), image_path, output_dir)

    assert captured, "build_predictor 未被调用"
    assert captured[-1]["score_threshold"] == pytest.approx(0.6)
    assert captured[-1]["mask_threshold"] == pytest.approx(0.7)
    assert captured[-1]["max_detections"] == 2
    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION

    payload = json.loads((output_dir / "full.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == RESULTS_SCHEMA_VERSION
    assert payload["task_type"] == "segmentation"


def test_resolve_predictor_thresholds_priority_and_validation():
    """阈值解析器：CLI > task 配置 > 默认；不支持参数/非法值抛 ConfigError。"""
    from tools.infer import resolve_predictor_thresholds

    empty_cli = {
        "score_threshold": None,
        "iou_threshold": None,
        "mask_threshold": None,
        "max_detections": None,
    }
    cli = dict(empty_cli, score_threshold=0.9)
    resolved = resolve_predictor_thresholds(
        "detection",
        {"score_threshold": 0.2, "iou_threshold": 0.3, "max_detections": 5},
        cli,
    )
    assert resolved == {
        "score_threshold": pytest.approx(0.9),
        "iou_threshold": pytest.approx(0.3),
        "max_detections": 5,
    }
    # 未配置也未传 CLI：不传键，由预测器默认值生效。
    assert resolve_predictor_thresholds("detection", {}, empty_cli) == {}
    # 分类预测器不接受阈值参数：显式 CLI 给定时明确拒绝。
    with pytest.raises(ConfigError, match="不支持"):
        resolve_predictor_thresholds("classification", {}, dict(empty_cli, score_threshold=0.5))
    # 非法取值在配置阶段明确报错。
    with pytest.raises(ConfigError, match="max_detections"):
        resolve_predictor_thresholds("detection", {"max_detections": 0}, empty_cli)
    with pytest.raises(ConfigError, match="score_threshold"):
        resolve_predictor_thresholds("detection", {"score_threshold": 1.5}, empty_cli)


# ---------------------------------------------------------------------------
# 3. Results JSON schema 版本与校验
# ---------------------------------------------------------------------------


def test_results_json_writes_schema_version_and_validates():
    """写盘 JSON 带 schema_version；校验函数接受当前版本、拒绝缺失/未知版本。"""
    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION, validate_results_schema

    results = Results(
        task_type="classification",
        orig_size=(32, 32),
        probs=np.array([0.2, 0.8], dtype=np.float32),
        topk=[(1, 0.8), (0, 0.2)],
    )
    payload = results.to_dict()
    assert payload["schema_version"] == RESULTS_SCHEMA_VERSION

    assert validate_results_schema(payload) == RESULTS_SCHEMA_VERSION

    missing = {k: v for k, v in payload.items() if k != "schema_version"}
    with pytest.raises(InferenceError, match="schema_version"):
        validate_results_schema(missing)
    assert validate_results_schema(missing, allow_missing=True) == 0

    for bad_version in (2, 0, -1, "1", None, True, 1.0):
        bad = dict(payload, schema_version=bad_version)
        with pytest.raises(InferenceError, match="schema_version"):
            validate_results_schema(bad)
        with pytest.raises(InferenceError, match="schema_version"):
            validate_results_schema(bad, allow_missing=True)


def test_results_load_roundtrip_includes_schema_version(tmp_path):
    """Results.save → load 往返保留 schema_version（当前版本）。"""
    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION, validate_results_schema

    results = Results(
        task_type="detection",
        orig_size=(40, 50),
        boxes=np.array([[1.0, 2.0, 10.0, 12.0]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([1], dtype=np.int64),
    )
    path = tmp_path / "result.json"
    results.save(str(path))

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == RESULTS_SCHEMA_VERSION

    loaded = Results.load(str(path))
    assert loaded.to_dict() == results.to_dict()
    assert validate_results_schema(loaded.to_dict()) == RESULTS_SCHEMA_VERSION


def test_results_load_legacy_json_without_schema_version_is_compatible(tmp_path):
    """旧版 Results JSON（无 schema_version）仍可读取：发 DeprecationWarning 兼容加载。"""
    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION

    results = Results(
        task_type="classification",
        orig_size=(12, 16),
        probs=np.array([0.25, 0.75], dtype=np.float32),
        topk=[(1, 0.75), (0, 0.25)],
    )
    payload = results.to_dict()
    payload.pop("schema_version")
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.warns(DeprecationWarning, match="schema_version"):
        loaded = Results.load(str(path))

    assert loaded.task_type == "classification"
    assert loaded.orig_size == (12, 16)
    np.testing.assert_allclose(loaded.probs, results.probs)
    assert loaded.to_dict()["schema_version"] == RESULTS_SCHEMA_VERSION


def test_results_load_rejects_unknown_schema_version(tmp_path):
    """未知/不支持的 schema_version 必须拒绝（不能按当前结构误读）。"""
    from dvisionix.inference.results import RESULTS_SCHEMA_VERSION

    results = Results(task_type="classification", orig_size=(8, 8))
    payload = results.to_dict()
    payload["schema_version"] = RESULTS_SCHEMA_VERSION + 1
    path = tmp_path / "future.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InferenceError, match="schema_version"):
        Results.load(str(path))
