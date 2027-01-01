# -*- coding: utf-8 -*-
"""S2 构包器 profiles：获准路线识别、类表校验、runtime 版本与锁解析。"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from tests.test_tools._s2_support import temporary_base_config
from tools._s2_package import BuildError, profiles
from tools._s2_package.profiles import ROUTES, load_classes, require_implemented, route_for

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION_CONFIG = str(REPO_ROOT / "configs" / "classification" / "demo_synthetic.yaml")
DETECTION_CONFIG = str(REPO_ROOT / "configs" / "detection" / "demo_synthetic.yaml")
SEGMENTATION_CONFIG = str(REPO_ROOT / "configs" / "segmentation" / "demo_synthetic.yaml")
MULTI_TASK_CONFIG = str(REPO_ROOT / "configs" / "examples" / "dvx_multi_task.yaml")

MINIMAL_RETRIEVAL_YAML = textwrap.dedent("""\
    task_type: retrieval
    experiment_name: s2_builder_test
    model:
      type: embedding_model
      backbone:
        type: mobilenetv3_backbone
        in_channels: 3
        features_only: true
        width_mult: 0.125
      pooling:
      - type: select_level
        index: 5
      - type: global_avg_pool
      projection:
        type: linear_projection
        out_features: 8
      normalize:
        type: l2_normalize
      head:
        type: cls_head
      num_classes: 4
    task:
      feature_space: unit_test_embedding_v1
      similarity: cosine
      recall_at:
      - 1
      - 5
    data:
      dataset: dvx
      spec: /tmp/does-not-exist-s2-builder-dvx-dataset.yaml
      image_size: 32
    training:
      num_epochs: 1
      batch_size: 4
      device: cpu
      num_workers: 0
    export:
      entry: embed
    """)


def write_retrieval_config(tmp_path, name="retrieval.yaml"):
    path = tmp_path / name
    path.write_text(MINIMAL_RETRIEVAL_YAML, encoding="utf-8")
    return str(path)


def write_classes(tmp_path, payload, name="classes.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def cls_cfg(**overrides):
    model = {
        "type": "linear_classifier",
        "num_classes": 4,
        "backbone": {"type": "mobilenetv3_backbone"},
        "head": {"type": "cls_head"},
    }
    model.update(overrides.pop("model", {}))
    data = overrides.pop("data", {})
    cfg = {"task_type": "classification", "model": model}
    if data:
        cfg["data"] = data
    cfg.update(overrides)
    return cfg


def _error(excinfo):
    return excinfo.value


# ---------------------------------------------------------------------------
# 路线识别
# ---------------------------------------------------------------------------
def test_slice1_routes_are_implemented_and_recognized(tmp_path):
    cfg = profiles.load_config(CLASSIFICATION_CONFIG)
    profile, count = route_for(cfg)
    assert (profile.task_type, count, profile.implemented) == ("classification", 4, True)
    assert profile.entry == "predict"
    assert profile.manifest_output_name == "output"
    require_implemented(profile)

    cfg = profiles.load_config(write_retrieval_config(tmp_path))
    profile, count = route_for(cfg)
    assert (profile.task_type, count, profile.implemented) == ("retrieval", 0, True)
    assert profile.entry == "embed"
    assert profile.classes_mode == "forbidden"
    require_implemented(profile)


@pytest.mark.parametrize(
    "config_path,expected,axes,semantic",
    [
        (DETECTION_CONFIG, "detection", "NCHW", "detection_raw"),
        (SEGMENTATION_CONFIG, "segmentation", "NCHW", "semantic_logits"),
        (MULTI_TASK_CONFIG, "multi_task_classification", "NC", "logits"),
    ],
)
def test_slice2_routes_are_implemented_and_recognized(config_path, expected, axes, semantic):
    cfg = profiles.load_config(config_path)
    profile, _ = route_for(cfg)
    assert profile.task_type == expected
    assert profile.implemented is True
    require_implemented(profile)
    assert profile.entry == "predict"
    assert profile.classes_mode == "required"
    assert (
        profile.manifest_output_name,
        profile.manifest_output_axes,
        profile.manifest_output_semantic,
    ) == ("output", axes, semantic)


@pytest.mark.parametrize("name", ["score_threshold", "iou_threshold"])
@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_detection_huge_yaml_threshold_integers_are_structured_route_errors(tmp_path, name, value):
    """task-67：YAML 可解析的 10**400 阈值不得抛原生 OverflowError（route 阶段结构化拒绝）。"""
    config = temporary_base_config(
        tmp_path,
        DETECTION_CONFIG,
        f"task:\n  {name}: {value}\n",
        f"detection-huge-{name}-{'neg' if value < 0 else 'pos'}.yaml",
    )
    cfg = profiles.load_config(config)
    parsed = cfg.get("task")[name]
    assert isinstance(parsed, int) and not isinstance(parsed, bool)
    assert parsed == value

    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = _error(excinfo)
    assert exc.stage == "route"
    assert exc.field == f"task.{name}"
    assert exc.expected == "number in [0.0, 1.0]"
    assert exc.actual == value
    assert exc.message == f"detection task.{name} must be a finite number in [0, 1]"

    with pytest.raises(BuildError) as direct:
        profiles.detection_task_params(cfg)
    assert _error(direct).stage == "route"
    assert _error(direct).field == f"task.{name}"


def test_unknown_task_type_is_rejected():
    cfg = cls_cfg(task_type="pair_task")
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = _error(excinfo)
    assert exc.stage == "route"
    assert exc.field == "task_type"
    assert list(profiles.KNOWN_TASK_TYPES) == exc.expected


@pytest.mark.parametrize(
    "mutate,field,stage",
    [
        (lambda c: c["model"].__setitem__("type", "embedding_model"), "model.type", "route"),
        (
            lambda c: c["model"]["backbone"].__setitem__("type", "resnet_backbone"),
            "model.backbone.type",
            "route",
        ),
        (lambda c: c["model"]["head"].__setitem__("type", "mlp_head"), "model.head.type", "route"),
        (
            lambda c: c["model"]["backbone"].__setitem__("in_channels", 4),
            "model.backbone.in_channels",
            "route",
        ),
        (lambda c: c["model"].pop("num_classes"), "model", "route"),
    ],
)
def test_route_signature_mismatches_are_rejected(mutate, field, stage):
    cfg = cls_cfg()
    mutate(cfg)
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).stage == stage
    assert _error(excinfo).field == field


def test_multi_task_requires_heads_and_cls_head():
    cfg = {
        "task_type": "multi_task_classification",
        "model": {
            "type": "multi_task_classifier",
            "backbone": {"type": "mobilenetv3_backbone"},
            "heads": {"licence": {"type": "mlp_head"}},
        },
    }
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).stage == "route"
    assert _error(excinfo).field == "model.heads.licence.type"


def test_retrieval_requires_embed_plan_and_cls_head_training_head(tmp_path):
    cfg = profiles.load_config(write_retrieval_config(tmp_path))
    cfg["export"] = {"entry": "predict"}
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).stage == "route"
    assert _error(excinfo).field == "export.entry"

    cfg = profiles.load_config(write_retrieval_config(tmp_path, "r2.yaml"))
    cfg["model"]["head"] = {"type": "mlp_head"}
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).field == "model.head.type"


def test_num_classes_must_be_consistent_and_positive():
    cfg = cls_cfg(model={"head": {"type": "cls_head", "num_classes": 5}})
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).field == "model"
    assert "consistent supervised class count" in _error(excinfo).message

    for bad in (True, 0, -1, 4.0, "4"):
        cfg = cls_cfg(model={"num_classes": bad})
        with pytest.raises(BuildError) as excinfo:
            route_for(cfg)
        assert _error(excinfo).field == "model.num_classes"

    cfg = cls_cfg(model={"num_classes": None, "head": {"type": "cls_head", "num_classes": 4}})
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    assert _error(excinfo).field == "model"

    cfg = {
        "task_type": "classification",
        "model": {
            "type": "linear_classifier",
            "backbone": {"type": "mobilenetv3_backbone"},
            "head": {"type": "cls_head", "num_classes": 4},
        },
    }
    profile, count = route_for(cfg)
    assert count == 4


@pytest.mark.parametrize(
    "mutate,expected_fragment",
    [
        (lambda c: c["model"].__setitem__("pretrained", True), "pretrained"),
        (
            lambda c: c["model"]["backbone"].__setitem__("pretrained_backbone", "yes"),
            "pretrained",
        ),
        (lambda c: c.__setitem__("data", {"download": True}), "pretrained"),
        (lambda c: c["model"].__setitem__("pretrained", False), "allowed"),
    ],
)
def test_pretrained_and_download_semantics(mutate, expected_fragment):
    cfg = cls_cfg()
    mutate(cfg)
    if expected_fragment == "allowed":
        route_for(cfg)
        return
    with pytest.raises(BuildError) as excinfo:
        route_for(cfg)
    exc = _error(excinfo)
    assert exc.stage == "capabilities"
    assert any(isinstance(item, dict) for item in exc.actual)
    assert "pretrained" in exc.message


# ---------------------------------------------------------------------------
# 类表
# ---------------------------------------------------------------------------
def test_classes_file_must_match_route_and_count(tmp_path):
    profile = ROUTES["classification"]
    cfg = cls_cfg()
    good = write_classes(tmp_path, {"classes": ["a", "b", "c", "d"]})
    assert load_classes(good, profile=profile, cfg=cfg, class_count=4) == {
        "classes": ["a", "b", "c", "d"]
    }

    cases = [
        (None, "args", "--classes"),
        (str(tmp_path / "missing.json"), "classes", "--classes"),
        (write_classes(tmp_path, ["a"], "list.json"), "classes", None),
        (write_classes(tmp_path, {"labels": ["a"]}, "keys.json"), "classes", None),
        (write_classes(tmp_path, {"classes": []}, "empty.json"), "classes", None),
        (write_classes(tmp_path, {"classes": ["a", "a", "b", "c"]}, "dup.json"), "classes", None),
        (
            write_classes(tmp_path, {"classes": ["a ", "b", "c", "d"]}, "space.json"),
            "classes",
            None,
        ),
        (write_classes(tmp_path, {"classes": [1, "b", "c", "d"]}, "type.json"), "classes", None),
        (write_classes(tmp_path, {"classes": ["a", "b", "c"]}, "count.json"), "classes", None),
        (
            write_classes(tmp_path, {"classes": ["a", "b", {"id": "c"}, "d"]}, "obj.json"),
            "classes",
            None,
        ),
    ]
    for path, stage, field in cases:
        with pytest.raises(BuildError) as excinfo:
            load_classes(path, profile=profile, cfg=cfg, class_count=4)
        exc = _error(excinfo)
        assert exc.stage == stage, (path, exc)
        if field is not None:
            assert exc.field == field


def test_classes_json_duplicate_keys_and_non_finite_are_rejected(tmp_path):
    profile = ROUTES["classification"]
    cfg = cls_cfg()
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"classes":["a"],"classes":["a"]}', encoding="utf-8")
    with pytest.raises(BuildError) as excinfo:
        load_classes(str(duplicate), profile=profile, cfg=cfg, class_count=4)
    assert _error(excinfo).stage == "classes"

    nan = tmp_path / "nan.json"
    nan.write_text('{"classes":["a", NaN]}', encoding="utf-8")
    with pytest.raises(BuildError) as excinfo:
        load_classes(str(nan), profile=profile, cfg=cfg, class_count=4)
    assert _error(excinfo).stage == "classes"


def test_config_data_classes_cross_check(tmp_path):
    profile = ROUTES["classification"]
    path = write_classes(tmp_path, {"classes": ["a", "b", "c", "d"]})
    cfg = cls_cfg(data={"classes": ["a", "b", "c", "X"]})
    with pytest.raises(BuildError) as excinfo:
        load_classes(path, profile=profile, cfg=cfg, class_count=4)
    exc = _error(excinfo)
    assert exc.stage == "classes"
    assert exc.field == "data.classes"
    assert exc.expected == ["a", "b", "c", "d"]

    ok = cls_cfg(data={"classes": ["a", "b", "c", "d"]})
    assert load_classes(path, profile=profile, cfg=ok, class_count=4)["classes"] == list("abcd")


def test_multi_task_classes_order_and_counts(tmp_path):
    profile = ROUTES["multi_task_classification"]
    cfg = {
        "task_type": "multi_task_classification",
        "model": {
            "type": "multi_task_classifier",
            "backbone": {"type": "mobilenetv3_backbone"},
            "heads": {
                "licence": {"type": "cls_head", "num_classes": 2},
                "damage": {"type": "cls_head", "num_classes": 2},
            },
        },
    }
    payload = {
        "heads": [
            {"name": "licence", "classes": ["ok", "bad"]},
            {"name": "damage", "classes": ["none", "some"]},
        ]
    }
    path = write_classes(tmp_path, payload, "heads.json")
    result = load_classes(path, profile=profile, cfg=cfg, class_count=0)
    assert [head["name"] for head in result["heads"]] == ["licence", "damage"]

    wrong_order = {
        "heads": [
            {"name": "damage", "classes": ["none", "some"]},
            {"name": "licence", "classes": ["ok", "bad"]},
        ]
    }
    path = write_classes(tmp_path, wrong_order, "wrong-order.json")
    with pytest.raises(BuildError) as excinfo:
        load_classes(path, profile=profile, cfg=cfg, class_count=0)
    assert _error(excinfo).field == f"{path}.heads"

    wrong_count = {
        "heads": [
            {"name": "licence", "classes": ["ok"]},
            {"name": "damage", "classes": ["none", "some"]},
        ]
    }
    path = write_classes(tmp_path, wrong_count, "wrong-count.json")
    with pytest.raises(BuildError) as excinfo:
        load_classes(path, profile=profile, cfg=cfg, class_count=0)
    assert _error(excinfo).field == f"{path}.heads[0].classes"


# ---------------------------------------------------------------------------
# runtime 版本与锁
# ---------------------------------------------------------------------------
def test_runtime_version_matches_project_metadata():
    payload = profiles.tomllib.loads(
        (REPO_ROOT / "runtime" / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert profiles.read_runtime_version() == payload["project"]["version"]
    assert payload["project"]["name"] == "dvx-runtime"


def test_runtime_lock_is_hashed_and_pins_only_headless_opencv():
    pins = profiles.parse_runtime_lock()
    for name in profiles.RUNTIME_DISTRIBUTIONS:
        assert name in pins
        assert len(pins[name]["hashes"]) >= 1
        assert all(len(digest) == 64 for digest in pins[name]["hashes"])
    assert "opencv-python" not in pins
    assert "opencv-python-headless" in pins
    distributions = profiles.runtime_distributions()
    assert set(distributions) == set(profiles.RUNTIME_DISTRIBUTIONS)
    assert distributions["opencv-python-headless"] == pins["opencv-python-headless"]["version"]


@pytest.mark.parametrize(
    "text,message",
    [
        ("numpy>=2.0\n", "must pin name==version"),
        ("numpy==2.0\n", "missing a wheel hash"),
        ("numpy==2.0 --hash=sha256:abc\n", "not 64 lowercase hex"),
        (
            "numpy==2.0 --hash=sha256:" + "a" * 64 + "\nnumpy==2.0 --hash=sha256:" + "a" * 64,
            "duplicate",
        ),
    ],
)
def test_runtime_lock_parser_rejects_unpinned_or_duplicate_entries(tmp_path, text, message):
    path = tmp_path / "lock.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(BuildError) as excinfo:
        profiles.parse_runtime_lock(path)
    exc = _error(excinfo)
    assert exc.stage == "runtime"
    assert message in exc.message


def test_runtime_lock_missing_is_reported(tmp_path):
    with pytest.raises(BuildError) as excinfo:
        profiles.parse_runtime_lock(tmp_path / "missing.txt")
    assert _error(excinfo).stage == "runtime"
    assert "runtime lock file is missing" in _error(excinfo).message
