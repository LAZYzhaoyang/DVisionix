# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M 新 YAML 选择器递归校验（仅 chain_model/shared_tower_model 及新组合）。
"""S1-M schema 正负例：坏嵌套字段在构建前可定位，旧配置零告警保持不变。"""

import copy

import pytest

from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.registry import MODELS

pytestmark = pytest.mark.unit


def _validate(model, task_type=None):
    return Config({"model": model}).validate_schema(task_type)


def _conv(role="operator", **kwargs):
    cfg = {
        "role": role,
        "type": "conv2d",
        "in_channels": 3,
        "out_channels": 8,
        "kernel_size": 3,
        "padding": 1,
    }
    cfg.update(kwargs)
    return cfg


def _valid_chain():
    return {
        "type": "chain_model",
        "stages": [
            _conv(),
            {"role": "operator", "type": "relu"},
            {
                "role": "block",
                "type": "sequential",
                "stages": [_conv(in_channels=8, out_channels=8)],
            },
            {"role": "adapter", "type": "global_avg_pool"},
            {"role": "adapter", "type": "linear_projection", "out_features": 4},
            {"role": "adapter", "type": "l2_normalize"},
        ],
    }


def test_valid_chain_schema_and_injection_warning_free():
    cfg = _valid_chain()
    assert _validate(cfg) == []
    model = MODELS.build(cfg)
    assert model.spec_provenance["model.stages[4]"] == {"in_features": "model.stages[3]"}


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda m: m.pop("stages"), "model.stages 缺失"),
        (lambda m: m.__setitem__("stages", []), "model.stages 不能为空列表"),
        (lambda m: m.__setitem__("stages", "not-a-list"), "model.stages 必须是列表"),
        (
            lambda m: m["stages"].__setitem__(0, "not-a-dict"),
            "model.stages[0] 必须是 stage 配置字典",
        ),
        (lambda m: m["stages"][0].pop("role"), "model.stages[0] 缺少合法的 role"),
        (lambda m: m["stages"][0].pop("type"), "model.stages[0] 缺少合法的 type"),
        (
            lambda m: m["stages"][0].__setitem__("role", "nope"),
            "model.stages[0] 的 role='nope' 不适用于受控阶段",
        ),
        (
            lambda m: m["stages"][0].__setitem__("role", "layer"),
            "role='layer' 与 'conv2d' 的注册角色 'operator' 不一致",
        ),
        (lambda m: m["stages"][0].__setitem__("bogus", 1), "model.stages[0].bogus 不是合法配置键"),
        (lambda m: m["stages"][0].pop("in_channels"), "缺少必需构造参数 ['in_channels']"),
        (
            lambda m: m["stages"][2]["stages"][0].__setitem__("bogus", 1),
            "model.stages[2].stages[0].bogus 不是合法配置键",
        ),
        (lambda m: m["stages"][4].pop("out_features"), "缺少必需构造参数 ['out_features']"),
    ],
)
def test_chain_schema_rejects_malformed_stages(mutate, expected):
    cfg = _valid_chain()
    mutate(cfg)
    with pytest.raises(ConfigError) as excinfo:
        _validate(cfg)
    assert expected in str(excinfo.value)


def test_chain_schema_rejects_unknown_top_level_and_nested_keys():
    cfg = _valid_chain()
    cfg["stages"][2]["stages"][0]["extra"] = 1
    with pytest.raises(ConfigError) as excinfo:
        _validate(cfg)
    assert "model.stages[2].stages[0].extra" in str(excinfo.value)


def test_shared_tower_schema_requires_encoder_and_valid_inputs():
    valid = {
        "type": "shared_tower_model",
        "encoder": {
            "role": "block",
            "type": "sequential",
            "stages": [_conv()],
        },
        "stages": [
            {"role": "adapter", "type": "global_avg_pool"},
            {"role": "adapter", "type": "linear_projection", "out_features": 4},
        ],
    }
    assert _validate(valid) == []
    no_inputs = copy.deepcopy(valid)
    assert _validate(no_inputs) == []  # inputs 默认 query/reference
    no_stages = copy.deepcopy(valid)
    no_stages.pop("stages")
    assert _validate(no_stages) == []
    null_stages = copy.deepcopy(valid)
    null_stages["stages"] = None
    assert _validate(null_stages) == []

    missing_encoder = copy.deepcopy(valid)
    missing_encoder.pop("encoder")
    with pytest.raises(ConfigError, match="model.encoder 缺失"):
        _validate(missing_encoder)

    bad_encoder = copy.deepcopy(valid)
    bad_encoder["encoder"] = "conv2d"
    with pytest.raises(ConfigError, match="model.encoder 必须是 encoder 配置字典"):
        _validate(bad_encoder)

    bad_stages = copy.deepcopy(valid)
    bad_stages["stages"] = {"not": "a-list"}
    with pytest.raises(ConfigError, match="model.stages 必须是列表"):
        _validate(bad_stages)

    for inputs in (["only"], ["a", "b", "c"], ["a", "a"], ["a", ""], "ab", [1, 2]):
        bad = copy.deepcopy(valid)
        bad["inputs"] = inputs
        with pytest.raises(ConfigError, match="model.inputs"):
            _validate(bad)


@pytest.mark.parametrize(
    "node,expected",
    [
        ({"role": "block", "type": "sequential"}, "缺少必需构造参数 ['stages']"),
        ({"role": "block", "type": "sequential", "stages": []}, "不能为空列表"),
        ({"role": "block", "type": "repeat", "num_repeats": 2}, "缺少必需构造参数 ['module']"),
        (
            {"role": "block", "type": "repeat", "module": _conv(), "num_repeats": 0},
            "num_repeats 必须是 >=1",
        ),
        ({"role": "block", "type": "residual"}, "缺少必需构造参数 ['branch']"),
        ({"role": "block", "type": "parallel", "branches": []}, "不能为空列表"),
        ({"role": "block", "type": "select"}, "缺少必需构造参数 ['key']"),
        ({"role": "block", "type": "select", "key": True}, "key 必须是整数或非空字符串"),
        ({"role": "block", "type": "add", "dim": 1}, "model.stages[1].dim 不是合法配置键"),
        ({"role": "block", "type": "concat"}, "缺少必需构造参数 ['dim']"),
        ({"role": "block", "type": "concat", "dim": "1"}, "dim 必须是整数"),
        ({"role": "adapter", "type": "select_level"}, "缺少必需构造参数 ['index']"),
        ({"role": "adapter", "type": "select_level", "index": -1}, "index 必须是 >=0"),
        (
            {"role": "adapter", "type": "token_to_feature_map", "prefix": 0, "order": "row_major"},
            "缺少必需构造参数 ['grid']",
        ),
        (
            {"role": "adapter", "type": "token_to_feature_map", "grid": [2, 2], "prefix": 0},
            "缺少必需构造参数 ['order']",
        ),
        (
            {
                "role": "adapter",
                "type": "token_to_feature_map",
                "grid": [2, 2],
                "prefix": 0,
                "order": "bad",
            },
            "order 必须是",
        ),
        (
            {
                "role": "adapter",
                "type": "token_to_feature_map",
                "grid": [2, 0],
                "prefix": 0,
                "order": "row_major",
            },
            "grid 必须是正的",
        ),
        (
            {"role": "adapter", "type": "linear_projection", "in_features": 8},
            "缺少必需构造参数 ['out_features']",
        ),
        (
            {"role": "adapter", "type": "linear_projection", "out_features": 0, "in_features": 8},
            "out_features 必须是正整数",
        ),
    ],
)
def test_composition_node_schema_rejects_malformed_fields(node, expected):
    cfg = {"type": "chain_model", "stages": [{"role": "block", "type": "identity"}, node]}
    # 这里只验证 schema 本身；schema 不执行连接检查，结构与参数错误必须先定位。
    with pytest.raises(ConfigError) as excinfo:
        _validate(cfg)
    assert expected in str(excinfo.value)


def test_schema_allows_optional_role_in_nested_stages_and_rejects_mismatch():
    cfg = {
        "type": "chain_model",
        "stages": [
            {
                "role": "block",
                "type": "sequential",
                "stages": [
                    {"type": "conv2d", "in_channels": 3, "out_channels": 8},
                    {"type": "relu"},
                ],
            }
        ],
    }
    assert _validate(cfg) == []

    bad = copy.deepcopy(cfg)
    bad["stages"][0]["stages"][0]["role"] = "adapter"
    with pytest.raises(ConfigError, match="role='adapter' 与 'conv2d' 的注册角色"):
        _validate(bad)


def test_schema_requires_channels_in_composition_children_but_allows_top_level_injection():
    nested = {
        "type": "chain_model",
        "stages": [
            {
                "role": "block",
                "type": "sequential",
                "stages": [{"role": "operator", "type": "conv2d", "out_channels": 8}],
            }
        ],
    }
    with pytest.raises(ConfigError, match=r"缺少必需构造参数 \['in_channels'\]"):
        _validate(nested)

    first = {
        "type": "chain_model",
        "stages": [
            {"role": "adapter", "type": "linear_projection", "out_features": 4},
        ],
    }
    with pytest.raises(ConfigError, match="in_features"):
        _validate(first)

    bad_encoder = {
        "type": "shared_tower_model",
        "encoder": {
            "role": "block",
            "type": "sequential",
            "stages": [{"role": "operator", "type": "conv2d", "out_channels": 8}],
        },
    }
    with pytest.raises(ConfigError, match="in_channels"):
        _validate(bad_encoder)


def test_schema_rejects_upward_adapter_inside_block():
    cfg = {
        "type": "chain_model",
        "stages": [
            {
                "role": "block",
                "type": "sequential",
                "stages": [
                    {"role": "operator", "type": "conv2d", "in_channels": 3, "out_channels": 8},
                    {"role": "adapter", "type": "global_avg_pool"},
                ],
            }
        ],
    }
    with pytest.raises(ConfigError, match="拒绝向上构建"):
        _validate(cfg)


def test_nested_model_stage_is_rejected():
    for nested in (
        {"role": "backbone", "type": "chain_model", "stages": [_conv()]},
        {"role": "backbone", "type": "shared_tower_model", "encoder": _conv()},
    ):
        cfg = {"type": "chain_model", "stages": [{"role": "operator", "type": "relu"}, nested]}
        with pytest.raises(ConfigError, match="未注册|不适用于受控阶段|role="):
            _validate(cfg)


def test_schema_detects_config_cycle_before_build():
    cfg = {"type": "chain_model", "stages": []}
    cfg["stages"].append(cfg)
    with pytest.raises(ConfigError, match="配置环"):
        _validate(cfg)

    nested = {
        "type": "chain_model",
        "stages": [{"role": "block", "type": "sequential", "stages": []}],
    }
    nested["stages"][0]["stages"] = nested["stages"]
    with pytest.raises(ConfigError, match="配置环"):
        _validate(nested)


def test_existing_old_model_schema_is_unchanged():
    # 旧模型（非新模型类型）仍走原有校验，不因新分支多出告警/错误。
    old = {
        "task_type": "classification",
        "model": {
            "type": "linear_classifier",
            "num_classes": 4,
            "backbone": {
                "type": "sequential_backbone",
                "stages": [{"type": "conv_norm_act", "in_channels": 3, "out_channels": 8}],
            },
            "head": {"type": "cls_head"},
        },
    }
    assert Config(old).validate_schema("classification") == []
