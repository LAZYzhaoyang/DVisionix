# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M 试验性模型规格/连接检查单测。
"""S1-M spec 与连接四态测试。"""

import pytest
import torch.nn as nn

from dvisionix.errors import ConfigError
from dvisionix.models.spec import (
    ANY,
    UNKNOWN,
    ConnectionStatus,
    FeatureSpec,
    ModuleSpec,
    PortSpec,
    TensorSpec,
    check_connection,
    describe_module,
)

pytestmark = pytest.mark.unit


class _LegacyBackbone(nn.Module):
    features_only = True
    out_channels = [8, 16]
    out_strides = [2, 4]
    num_features = 16
    out_indices = (0, 1)


class _LegacyHead(nn.Module):
    input_style = "multi_scale"
    in_channels_list = [8, 16]
    strides = [2, 4]
    needs_batch = True
    supported_tasks = ("detection",)


class _LegacyVector(nn.Module):
    features_only = False
    num_features = 32


def test_tensor_and_feature_spec_normalization_and_validation():
    tensor = TensorSpec(axes=["B", "C", "H", "W"], dtype="float32", shape=[1, 3, None, None])
    assert tensor.axes == ("B", "C", "H", "W")
    assert tensor.dtype == ("float32",)
    assert tensor.shape == (1, 3, None, None)

    feature = FeatureSpec(
        semantic="feature_map",
        channels=[8, 16],
        stride=[2, 4],
        grid=[4, 4],
        items=[],
    )
    assert feature.channels == (8, 16)
    assert feature.stride == (2, 4)
    assert feature.grid == (4, 4)
    assert feature.num_levels == 2

    with pytest.raises(ConfigError, match="grid"):
        FeatureSpec(grid=(4,))  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="grid"):
        FeatureSpec(grid=(4, 0))


def test_ports_and_module_spec_normalize_feature_specs():
    module_spec = ModuleSpec(
        role="backbone",
        inputs={"input": FeatureSpec(semantic="image", channels=3)},
        outputs={"features": PortSpec("features", FeatureSpec(semantic="feature_map", channels=8))},
        out_indices=[0],
        supported_tasks="detection",
    )
    assert module_spec.inputs["input"].spec.channels == 3
    assert module_spec.outputs["features"].name == "features"
    assert module_spec.out_indices == (0,)
    assert module_spec.supported_tasks == ("detection",)
    assert module_spec.port("input").spec.semantic == "image"
    with pytest.raises(ConfigError, match="没有声明的"):
        module_spec.port("nope")


def test_describe_module_maps_legacy_attributes_exactly():
    backbone_spec = describe_module(_LegacyBackbone())
    out = backbone_spec.outputs["features"].spec
    assert out.semantic == "feature_map"
    assert out.channels == (8, 16)
    assert out.stride == (2, 4)
    assert out.num_levels == 2
    assert backbone_spec.features_only is True
    assert backbone_spec.out_indices == (0, 1)
    assert backbone_spec.role == UNKNOWN

    head_spec = describe_module(_LegacyHead())
    inp = head_spec.inputs["input"].spec
    assert inp.semantic == "feature_map"
    assert inp.channels == (8, 16)
    assert inp.stride == (2, 4)
    assert head_spec.input_style == "multi_scale"
    assert head_spec.needs_batch is True
    assert head_spec.supported_tasks == ("detection",)
    assert head_spec.outputs == {}

    vector_spec = describe_module(_LegacyVector())
    vector = vector_spec.outputs["output"].spec
    assert vector.semantic == "feature_vector"
    assert vector.channels == 32
    assert vector_spec.features_only is False


def test_missing_declarations_are_not_guessed():
    class _Missing(nn.Module):
        features_only = True

    spec = describe_module(_Missing())
    out = spec.outputs["features"].spec
    assert out.semantic == "feature_map"
    assert out.channels is None
    assert out.stride is None
    assert out.num_levels is None
    assert describe_module(nn.Linear(4, 2)).outputs == {}


class _ConflictingOutputs(nn.Module):
    features_only = True
    out_channels = [8, 16]
    out_strides = [2, 4]
    num_features = 16

    def module_spec(self):
        return ModuleSpec(
            role="backbone",
            outputs={
                "output": FeatureSpec(
                    semantic="feature_map", channels=(8,), stride=(2, 4), num_levels=2
                )
            },
        )


class _ConflictingFlag(nn.Module):
    features_only = True
    out_channels = [8]
    out_strides = [2]

    def module_spec(self):
        return ModuleSpec(role="backbone", features_only=False)


def test_explicit_and_legacy_conflicts_raise_with_field(tmp_path=None):
    with pytest.raises(ConfigError) as excinfo:
        describe_module(_ConflictingOutputs())
    assert "channels" in str(excinfo.value)

    with pytest.raises(ConfigError) as excinfo:
        describe_module(_ConflictingFlag())
    assert "features_only" in str(excinfo.value)


class _ConsistentExplicit(nn.Module):
    features_only = False
    num_features = 16

    def module_spec(self):
        return ModuleSpec(
            role="backbone",
            outputs={"output": FeatureSpec(semantic="feature_vector", channels=16)},
        )


def test_explicit_consistent_with_legacy_merges():
    spec = describe_module(_ConsistentExplicit())
    assert spec.role == "backbone"
    assert spec.features_only is False
    assert spec.outputs["output"].spec.channels == 16


def _conn(source, target):
    return check_connection(source, target, source_path="src.out", target_path="dst.in")


def test_check_connection_compatible():
    result = _conn(
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
    )
    assert result.status == ConnectionStatus.COMPATIBLE
    assert result.compatible is True
    assert "src.out" in str(result) and "dst.in" in str(result)


def test_check_connection_adapter_required_and_incompatible():
    channel = _conn(
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
        FeatureSpec(semantic="feature_map", channels=16, stride=2),
    )
    assert channel.status == ConnectionStatus.ADAPTER_REQUIRED
    assert channel.actual == "8" and channel.expected == "16"

    pool = _conn(
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
        FeatureSpec(semantic="feature_vector", channels=8),
    )
    assert pool.status == ConnectionStatus.ADAPTER_REQUIRED
    assert "global_avg_pool" in pool.hint

    stride = _conn(
        FeatureSpec(semantic="feature_map", channels=(8, 8), stride=(2, 4), num_levels=2),
        FeatureSpec(semantic="feature_map", channels=(8, 8), stride=(2, 8), num_levels=2),
    )
    assert stride.status == ConnectionStatus.INCOMPATIBLE
    assert "步幅" in stride.reason
    assert stride.expected == "(2, 8)"

    semantic = _conn(
        FeatureSpec(semantic="image", channels=3, stride=1, num_levels=1),
        FeatureSpec(semantic="feature_vector", channels=3),
    )
    assert semantic.status == ConnectionStatus.INCOMPATIBLE
    assert "语义" in semantic.reason


def test_probability_vs_raw_score_is_rejected_with_paths_and_values():
    result = _conn(
        FeatureSpec(semantic="feature_vector", channels=4, value_semantics="probability"),
        FeatureSpec(semantic="feature_vector", channels=4, value_semantics="raw_score"),
    )
    assert result.status == ConnectionStatus.INCOMPATIBLE
    assert result.actual == "probability"
    assert result.expected == "raw_score"
    assert result.source_path == "src.out" and result.target_path == "dst.in"
    assert "probability" in result.reason and "raw_score" in result.reason


@pytest.mark.parametrize(
    "source,target,reason",
    [
        (
            FeatureSpec(semantic="feature_map", channels=None, stride=2),
            FeatureSpec(semantic="feature_map", channels=8, stride=2),
            "来源未声明",
        ),
        (
            FeatureSpec(semantic="feature_map", channels=8, stride=2),
            FeatureSpec(semantic="feature_map", stride=2),
            "目标未声明",
        ),
        (
            FeatureSpec(semantic="spatial_tokens", channels=4, prefix=1, order="row_major"),
            FeatureSpec(
                semantic="spatial_tokens", channels=4, grid=(2, 2), prefix=1, order="row_major"
            ),
            "grid",
        ),
        (
            FeatureSpec(semantic=UNKNOWN, channels=8),
            FeatureSpec(semantic="feature_vector", channels=8),
            "semantic",
        ),
    ],
)
def test_check_connection_unverified(source, target, reason):
    result = _conn(source, target)
    assert result.status == ConnectionStatus.UNVERIFIED
    assert reason in result.reason


def test_missing_token_grid_is_unverified_not_sqrt_guess():
    tokens = FeatureSpec(
        semantic="spatial_tokens",
        channels=4,
        prefix=1,
        order="row_major",
    )
    feature = FeatureSpec(semantic="feature_map", channels=4, grid=(2, 2), stride=1)
    result = _conn(tokens, feature)
    assert result.status == ConnectionStatus.UNVERIFIED
    assert "grid" in result.reason
    assert "sqrt" in result.hint or "grid" in result.hint


def test_explicit_wildcard_is_not_unknown():
    wildcard_target = FeatureSpec(
        semantic=ANY,
        channels=ANY,
        stride=ANY,
        num_levels=ANY,
    )
    result = _conn(
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
        wildcard_target,
    )
    assert result.status == ConnectionStatus.COMPATIBLE

    unknown_target = FeatureSpec(semantic=ANY, channels=None, stride=ANY, num_levels=ANY)
    result2 = _conn(
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
        unknown_target,
    )
    assert result2.status == ConnectionStatus.UNVERIFIED


def test_dtype_and_tensor_shape_conflicts():
    source = FeatureSpec(
        semantic="feature_map",
        channels=8,
        stride=2,
        tensor=TensorSpec(axes=("B", "C", "H", "W"), dtype="float32", shape=(None, 8, None, None)),
    )
    dtype = FeatureSpec(
        semantic="feature_map",
        channels=8,
        stride=2,
        tensor=TensorSpec(axes=("B", "C", "H", "W"), dtype="float16", shape=(None, 8, None, None)),
    )
    assert _conn(source, dtype).status == ConnectionStatus.INCOMPATIBLE
    layout = FeatureSpec(
        semantic="feature_map",
        channels=8,
        stride=2,
        tensor=TensorSpec(axes=("B", "C", "W", "H"), dtype="float32", shape=(None, 8, None, None)),
    )
    assert _conn(source, layout).status == ConnectionStatus.INCOMPATIBLE


def test_check_connection_accepts_port_and_tensor_specs():
    result = _conn(
        PortSpec("out", FeatureSpec(semantic="feature_map", channels=8, stride=2)),
        FeatureSpec(semantic="feature_map", channels=8, stride=2),
    )
    assert result.status == ConnectionStatus.COMPATIBLE

    tensor_only = _conn(TensorSpec(), TensorSpec())
    assert tensor_only.status == ConnectionStatus.UNVERIFIED


def test_check_connection_normalization_requires_explicit_adapter():
    result = _conn(
        FeatureSpec(semantic="feature_vector", channels=4),
        FeatureSpec(semantic="feature_vector", channels=4, normalization="l2"),
    )
    assert result.status == ConnectionStatus.UNVERIFIED

    result2 = _conn(
        FeatureSpec(semantic="feature_vector", channels=4, normalization="l2"),
        FeatureSpec(semantic="feature_vector", channels=4, normalization="l2"),
    )
    assert result2.status == ConnectionStatus.COMPATIBLE


def _fm(**kwargs):
    base = dict(semantic="feature_map", channels=8, stride=2, source="image", space="x")
    base.update(kwargs)
    return FeatureSpec(**base)


@pytest.mark.parametrize(
    "name,source_value,target_known",
    [
        ("source", "camera_a", "image"),
        ("space", "camera_space", "x"),
        ("value_semantics", "probability", "raw_score"),
        ("normalization", "l2", "l1"),
    ],
)
def test_metadata_none_unconstrained_unknown_unverified(name, source_value, target_known):
    source = _fm(**{name: source_value})
    target_none = _fm(**{name: None})
    assert _conn(source, target_none).status == ConnectionStatus.COMPATIBLE

    target_unknown = _fm(**{name: "unknown"})
    assert _conn(source, target_unknown).status == ConnectionStatus.UNVERIFIED

    source_unknown = _fm(**{name: "unknown"})
    target_known_feature = _fm(**{name: target_known})
    assert _conn(source_unknown, target_known_feature).status == ConnectionStatus.UNVERIFIED
    # 目标 None 才是“该字段不约束”；来源显式 unknown 在目标不约束时仍可放行。
    assert _conn(source_unknown, target_none).status == ConnectionStatus.COMPATIBLE

    source_any = _fm(**{name: ANY})
    assert _conn(source_any, target_known_feature).status == ConnectionStatus.UNVERIFIED


def test_feature_source_space_and_grid_conflicts_and_missing_evidence():
    mismatch = _conn(
        _fm(source="camera_a", space="image"),
        _fm(source="camera_b", space="proj"),
    )
    assert mismatch.status == ConnectionStatus.INCOMPATIBLE
    assert "source" in mismatch.reason or "space" in mismatch.reason

    target_declared = _conn(
        _fm(source=None, space=None),
        _fm(source="image", space="x"),
    )
    assert target_declared.status == ConnectionStatus.UNVERIFIED

    grid_missing = _conn(_fm(grid=None), _fm(grid=(4, 4)))
    assert grid_missing.status == ConnectionStatus.UNVERIFIED

    grid_ignored = _conn(_fm(grid=(4, 4)), _fm(grid=None))
    assert grid_ignored.status == ConnectionStatus.COMPATIBLE

    grid_conflict = _conn(_fm(grid=(4, 4)), _fm(grid=(2, 2)))
    assert grid_conflict.status == ConnectionStatus.INCOMPATIBLE


@pytest.mark.parametrize(
    "source_range,target_range,expected",
    [
        ((0, 1), (-1, 1), ConnectionStatus.COMPATIBLE),
        ((-1, 1), (0, 1), ConnectionStatus.INCOMPATIBLE),
        (None, (0, 1), ConnectionStatus.UNVERIFIED),
        ((0, 1), None, ConnectionStatus.COMPATIBLE),
        ((None, 1), (0, 1), ConnectionStatus.UNVERIFIED),
        ((0, 1), (None, 2), ConnectionStatus.COMPATIBLE),
        ((0, None), (0, 1), ConnectionStatus.UNVERIFIED),
        ((0, 2), (0, 1), ConnectionStatus.INCOMPATIBLE),
        (None, (None, None), ConnectionStatus.COMPATIBLE),
        ((None, None), (0, 1), ConnectionStatus.UNVERIFIED),
    ],
)
def test_feature_value_range_directional_subset(source_range, target_range, expected):
    result = _conn(_fm(value_range=source_range), _fm(value_range=target_range))
    assert result.status == expected


def test_feature_items_missing_and_nested_evidence():
    inner = _fm(channels=4, stride=1)
    outer_base = dict(semantic="feature_sequence", channels=ANY, stride=ANY, num_levels=ANY)

    missing = _conn(
        FeatureSpec(**outer_base),
        FeatureSpec(**outer_base, items=(inner,)),
    )
    assert missing.status == ConnectionStatus.UNVERIFIED

    same = _conn(
        FeatureSpec(**outer_base, items=(inner,)),
        FeatureSpec(**outer_base, items=(inner,)),
    )
    assert same.status == ConnectionStatus.COMPATIBLE

    length = _conn(
        FeatureSpec(**outer_base, items=(inner, inner)),
        FeatureSpec(**outer_base, items=(inner,)),
    )
    assert length.status == ConnectionStatus.INCOMPATIBLE

    nested = _conn(
        FeatureSpec(**outer_base, items=(inner,)),
        FeatureSpec(**outer_base, items=(_fm(channels=16, stride=1),)),
    )
    assert nested.status == ConnectionStatus.ADAPTER_REQUIRED


def _ts(axes=("B", "C", "H", "W"), **kwargs):
    return TensorSpec(axes=axes, **kwargs)


def test_tensor_presence_axes_shape_rank_and_unknown_dims():
    source_absent = _conn(_fm(tensor=None), _fm(tensor=_ts(shape=(None, 8, 2, 2))))
    assert source_absent.status == ConnectionStatus.UNVERIFIED

    source_extra = _conn(_fm(tensor=_ts(shape=(None, 8, 2, 2))), _fm(tensor=None))
    assert source_extra.status == ConnectionStatus.COMPATIBLE

    rank = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4, 1))),
    )
    assert rank.status == ConnectionStatus.INCOMPATIBLE

    shape_missing = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=())),
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
    )
    assert shape_missing.status == ConnectionStatus.UNVERIFIED

    dynamic_target = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=(3, 4))),
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
    )
    assert dynamic_target.status == ConnectionStatus.COMPATIBLE

    unknown_source_dim = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
        _fm(tensor=_ts(axes=("B", "C"), shape=(3, 4))),
    )
    assert unknown_source_dim.status == ConnectionStatus.UNVERIFIED

    axes_mismatch = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
        _fm(tensor=_ts(axes=("C", "B"), shape=(None, 4))),
    )
    assert axes_mismatch.status == ConnectionStatus.INCOMPATIBLE

    axes_missing = _conn(
        _fm(tensor=_ts(axes=(), dtype=("float32",))),
        _fm(tensor=_ts(axes=("B", "C"), shape=(None, 4))),
    )
    assert axes_missing.status == ConnectionStatus.UNVERIFIED

    axes_unconstrained = _conn(
        _fm(tensor=_ts(axes=("B", "C"), shape=(3, 4))),
        _fm(tensor=_ts(axes=(), dtype=("float32",))),
    )
    assert axes_unconstrained.status == ConnectionStatus.COMPATIBLE


@pytest.mark.parametrize(
    "source_range,target_range,expected",
    [
        ((0, 1), (-1, 1), ConnectionStatus.COMPATIBLE),
        ((-1, 1), (0, 1), ConnectionStatus.INCOMPATIBLE),
        (None, (0, 1), ConnectionStatus.UNVERIFIED),
    ],
)
def test_tensor_value_range_directional_subset(source_range, target_range, expected):
    result = _conn(
        _fm(tensor=_ts(value_range=source_range)),
        _fm(tensor=_ts(value_range=target_range)),
    )
    assert result.status == expected


@pytest.mark.parametrize(
    "source_tensor,target_tensor,expected",
    [
        (_ts(divisible_by=(8,)), _ts(divisible_by=(4,)), ConnectionStatus.COMPATIBLE),
        (_ts(divisible_by=(2,)), _ts(divisible_by=(4,)), ConnectionStatus.UNVERIFIED),
        (
            _ts(shape=(1, 8, 8, 8), divisible_by=()),
            _ts(divisible_by=(4,)),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _ts(shape=(1, 8, 8, 6), divisible_by=()),
            _ts(divisible_by=(4,)),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _ts(shape=(1, 8, 8, 4), divisible_by=()),
            _ts(divisible_by=(8, 4)),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _ts(shape=(1, 8, 4, 8), divisible_by=()),
            _ts(divisible_by=(8, 4)),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _ts(shape=(None, 8, 8, 8), divisible_by=()),
            _ts(divisible_by=(4,)),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _ts(shape=(1, 8, None, 8), divisible_by=()),
            _ts(divisible_by=(4,)),
            ConnectionStatus.UNVERIFIED,
        ),
        (_ts(divisible_by=(16, 16)), _ts(divisible_by=(8, 8)), ConnectionStatus.COMPATIBLE),
        (_ts(divisible_by=(8, 8)), _ts(divisible_by=(16, 16)), ConnectionStatus.UNVERIFIED),
    ],
)
def test_tensor_divisible_by_directional_and_static_shape_proof(
    source_tensor, target_tensor, expected
):
    # channels/stride 使用同一 TensorSpec 的 FeatureSpec 外层；divisible_by 按 H/W 静态证明。
    source = FeatureSpec(
        semantic="feature_map",
        channels=8,
        stride=2,
        grid=(8, 8),
        tensor=source_tensor,
    )
    target = FeatureSpec(
        semantic="feature_map",
        channels=8,
        stride=2,
        grid=(8, 8),
        tensor=target_tensor,
    )
    assert _conn(source, target).status == expected


def test_tensor_dtype_set_direction_and_spatial_rule_unknowns():
    subset = _conn(
        _fm(tensor=_ts(dtype=("float16",))),
        _fm(tensor=_ts(dtype=("float32", "float16"))),
    )
    assert subset.status == ConnectionStatus.COMPATIBLE

    bad_dtype = _conn(
        _fm(tensor=_ts(dtype=("float64",))),
        _fm(tensor=_ts(dtype=("float32",))),
    )
    assert bad_dtype.status == ConnectionStatus.INCOMPATIBLE

    missing_dtype = _conn(
        _fm(tensor=_ts(dtype=())),
        _fm(tensor=_ts(dtype=("float32",))),
    )
    assert missing_dtype.status == ConnectionStatus.UNVERIFIED

    rule_ok = _conn(
        _fm(tensor=_ts(spatial_rule="floor")),
        _fm(tensor=_ts(spatial_rule="floor")),
    )
    assert rule_ok.status == ConnectionStatus.COMPATIBLE

    rule_mismatch = _conn(
        _fm(tensor=_ts(spatial_rule="floor")),
        _fm(tensor=_ts(spatial_rule="ceil")),
    )
    assert rule_mismatch.status == ConnectionStatus.INCOMPATIBLE

    rule_missing = _conn(
        _fm(tensor=_ts(spatial_rule=None)),
        _fm(tensor=_ts(spatial_rule="floor")),
    )
    assert rule_missing.status == ConnectionStatus.UNVERIFIED

    rule_unknown_target = _conn(
        _fm(tensor=_ts(spatial_rule="floor")),
        _fm(tensor=_ts(spatial_rule="unknown")),
    )
    assert rule_unknown_target.status == ConnectionStatus.UNVERIFIED

    rule_unknown_source = _conn(
        _fm(tensor=_ts(spatial_rule="unknown")),
        _fm(tensor=_ts(spatial_rule="floor")),
    )
    assert rule_unknown_source.status == ConnectionStatus.UNVERIFIED

    rule_unconstrained_target = _conn(
        _fm(tensor=_ts(spatial_rule="unknown")),
        _fm(tensor=_ts(spatial_rule=None)),
    )
    assert rule_unconstrained_target.status == ConnectionStatus.COMPATIBLE


def _sem(semantic, **kwargs):
    base = dict(
        semantic=semantic,
        channels=8,
        stride=2,
        num_levels=2,
        source="image",
        space="x",
    )
    base.update(kwargs)
    return FeatureSpec(**base)


@pytest.mark.parametrize(
    "source,target,expected",
    [
        (
            _sem(ANY, channels=8, stride=2, num_levels=2),
            _sem("feature_map", channels=8, stride=4, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=2, num_levels=1),
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=2, num_levels=2),
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=None, num_levels=None),
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            ConnectionStatus.UNVERIFIED,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=None, order=None),
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.UNVERIFIED,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=2, order="col_major"),
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=1, order="row_major"),
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=None, order="row_major"),
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.UNVERIFIED,
        ),
    ],
)
def test_semantic_any_source_enforces_target_constraints(source, target, expected):
    assert _conn(source, target).status == expected


@pytest.mark.parametrize(
    "source,target,expected",
    [
        (
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=4, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem("feature_map", channels=8, stride=2, num_levels=1),
            _sem(ANY, channels=8, stride=2, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=2, num_levels=2),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem("feature_map", channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=None, num_levels=None),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=2,
                order="col_major",
            ),
            _sem(
                ANY,
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=None,
                order="row_major",
            ),
            _sem(
                ANY,
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            ConnectionStatus.UNVERIFIED,
        ),
        (
            _sem(
                "spatial_tokens",
                channels=4,
                stride=1,
                num_levels=1,
                prefix=1,
                order="row_major",
            ),
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=None, order=None),
            ConnectionStatus.COMPATIBLE,
        ),
    ],
)
def test_semantic_any_target_checks_explicit_constraints(source, target, expected):
    assert _conn(source, target).status == expected


@pytest.mark.parametrize(
    "source,target,expected",
    [
        (
            _sem(ANY, channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=4, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=2, num_levels=1),
            _sem(ANY, channels=8, stride=2, num_levels=2),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=2, num_levels=2),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem(ANY, channels=8, stride=2, num_levels=2),
            _sem(ANY, channels=8, stride=None, num_levels=None),
            ConnectionStatus.COMPATIBLE,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=2, order="col_major"),
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=1, order="row_major"),
            ConnectionStatus.INCOMPATIBLE,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=None, order=None),
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=1, order="row_major"),
            ConnectionStatus.UNVERIFIED,
        ),
        (
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=1, order="row_major"),
            _sem(ANY, channels=4, stride=1, num_levels=1, prefix=1, order="row_major"),
            ConnectionStatus.COMPATIBLE,
        ),
    ],
)
def test_both_any_semantics_still_check_explicit_fields(source, target, expected):
    assert _conn(source, target).status == expected


def test_unknown_and_none_variants_with_any_semantics():
    unknown = _sem("unknown", channels=8, stride=2, num_levels=2)
    feature_target = _sem("feature_map", channels=8, stride=2, num_levels=2)
    assert _conn(unknown, feature_target).status == ConnectionStatus.UNVERIFIED
    assert _conn(feature_target, unknown).status == ConnectionStatus.UNVERIFIED

    # 目标 semantic=ANY 且未声明 stride/levels：不把来源 feature_map 的语义字段当作目标缺省要求。
    assert (
        _conn(
            feature_target,
            _sem(ANY, channels=8, stride=None, num_levels=None),
        ).status
        == ConnectionStatus.COMPATIBLE
    )
    # 目标 semantic=ANY 且 channels 未声明：通道仍不能靠猜（既有未知语义约束）。
    assert (
        _conn(feature_target, _sem(ANY, channels=None, stride=None, num_levels=None)).status
        == ConnectionStatus.UNVERIFIED
    )
    # 目标 token 的 prefix/order 为 None 时不约束；来源值无需等于 None。
    tokens_source = _sem(
        "spatial_tokens", channels=4, stride=1, num_levels=1, prefix=2, order="col_major"
    )
    tokens_target_none = _sem(
        "spatial_tokens", channels=4, stride=1, num_levels=1, prefix=None, order=None
    )
    assert _conn(tokens_source, tokens_target_none).status == ConnectionStatus.COMPATIBLE
