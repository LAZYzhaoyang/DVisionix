# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M chain_model/shared_tower_model 正反例、参数共享、保存恢复与守卫隔离。
"""S1-M chain_model / shared_tower_model 端到端测试。"""

import os
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn

from dvisionix.config import Config
from dvisionix.errors import ConfigError, RegistryError
from dvisionix.models.base import model_task_types
from dvisionix.models.composer import ChainModel, SharedTowerModel
from dvisionix.models.spec import ANY, FeatureSpec, ModuleSpec, TensorSpec
from dvisionix.registry import HEADS, LAYERS, MODELS

pytestmark = pytest.mark.unit


@contextmanager
def _temp_layer(name, cls, role="operator"):
    try:
        LAYERS.register(cls, name=name, role=role)
        yield cls
    finally:
        LAYERS._registry.pop(name, None)  # noqa: SLF001
        LAYERS._roles.pop(name, None)  # noqa: SLF001


def _backbone_stage(kind):
    if kind == "conv_norm_act":
        stages = [
            {"type": "conv_norm_act", "in_channels": 3, "out_channels": 8, "stride": 2},
            {"type": "conv_norm_act", "in_channels": 8, "out_channels": 8, "stride": 2},
            {"type": "conv_norm_act", "in_channels": 8, "out_channels": 8, "stride": 2},
        ]
    elif kind == "native":
        stages = [
            {
                "type": "conv2d",
                "in_channels": 3,
                "out_channels": 8,
                "kernel_size": 3,
                "padding": 1,
                "stride": 2,
            },
            {
                "type": "conv2d",
                "in_channels": 8,
                "out_channels": 8,
                "kernel_size": 3,
                "padding": 1,
                "stride": 2,
            },
            {
                "type": "conv2d",
                "in_channels": 8,
                "out_channels": 8,
                "kernel_size": 3,
                "padding": 1,
                "stride": 2,
            },
        ]
    else:  # pragma: no cover
        raise ValueError(kind)
    return {
        "role": "backbone",
        "type": "sequential_backbone",
        "stages": stages,
        "features_only": True,
        "in_channels": 3,
        "input_size": 32,
    }


def _chain_backbone_head(kind, head_strides=(2, 4, 8)):
    return {
        "type": "chain_model",
        "stages": [
            _backbone_stage(kind),
            {
                "role": "head",
                "type": "yolo_head",
                "num_classes": 2,
                "strides": list(head_strides),
                "num_convs": 1,
            },
        ],
    }


@pytest.fixture()
def sample_configs(repo_root):
    return {
        name: os.path.join(repo_root, "tests", "fixtures", "s1_m", f"{name}.yaml")
        for name in ("component_demo", "chain_demo", "shared_tower_demo")
    }


def test_sample_yaml_configs_validate_and_run(sample_configs):
    component_cfg = Config.from_yaml(sample_configs["component_demo"])
    assert component_cfg.validate_schema() == []
    component = MODELS.build(component_cfg.to_dict()["model"])
    out = component(torch.randn(2, 3, 8, 8))
    assert out.shape == (2, 4)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)

    chain_cfg = Config.from_yaml(sample_configs["chain_demo"])
    assert chain_cfg.validate_schema() == []
    chain = MODELS.build(chain_cfg.to_dict()["model"])
    chain_out = chain(torch.randn(1, 3, 16, 16))
    assert sorted(chain_out) == ["cls", "reg"]
    assert [tuple(t.shape) for t in chain_out["cls"]] == [
        (1, 2, 8, 8),
        (1, 2, 4, 4),
    ]

    tower_cfg = Config.from_yaml(sample_configs["shared_tower_demo"])
    assert tower_cfg.validate_schema() == []
    tower = MODELS.build(tower_cfg.to_dict()["model"])
    tower_out = tower(torch.randn(1, 3, 8, 8), torch.randn(2, 3, 16, 16))
    assert {key: tuple(value.shape) for key, value in tower_out.items()} == {
        "query": (1, 4),
        "reference": (2, 4),
    }


@pytest.mark.parametrize("kind", ["conv_norm_act", "native"])
def test_two_backbones_are_interchangeable_at_same_port(kind):
    cfg = _chain_backbone_head(kind)
    assert Config({"model": cfg}).validate_schema() == []
    model = MODELS.build(cfg)
    assert isinstance(model, ChainModel)
    assert model.spec_provenance == {"model.stages[1]": {"in_channels_list": "model.stages[0]"}}
    head = model.stages[1]
    assert head.in_channels_list == [8, 8, 8]
    assert head.strides == [2, 4, 8]
    out = model(torch.randn(1, 3, 32, 32))
    assert sorted(out) == ["cls", "reg"]
    assert [tuple(t.shape) for t in out["cls"]] == [
        (1, 2, 16, 16),
        (1, 2, 8, 8),
        (1, 2, 4, 4),
    ]


def test_same_level_count_different_stride_is_rejected():
    cfg = _chain_backbone_head("conv_norm_act", head_strides=(2, 4, 16))
    with pytest.raises(ConfigError) as excinfo:
        MODELS.build(cfg)
    message = str(excinfo.value)
    assert "model.stages[1]" in message
    assert "stride" in message or "步幅" in message
    assert "incompatible" in message


@pytest.mark.parametrize("neck_type", ["fpn", "panet"])
def test_backbone_neck_head_chain_is_verified_for_existing_necks(neck_type):
    cfg = {
        "type": "chain_model",
        "stages": [
            _backbone_stage("conv_norm_act"),
            {
                "role": "neck",
                "type": neck_type,
                "in_channels": [8, 8, 8],
                "out_channels": 8,
                "num_outs": 3,
            },
            {
                "role": "head",
                "type": "yolo_head",
                "num_classes": 2,
                "strides": [2, 4, 8],
                "num_convs": 1,
            },
        ],
    }
    assert Config({"model": cfg}).validate_schema() == []
    model = MODELS.build(cfg)
    assert model.spec_provenance == {"model.stages[2]": {"in_channels_list": "model.stages[1]"}}
    out = model(torch.randn(1, 3, 32, 32))
    assert [tuple(t.shape) for t in out["cls"]] == [
        (1, 2, 16, 16),
        (1, 2, 8, 8),
        (1, 2, 4, 4),
    ]


class _TokenProducer(nn.Module):
    def __init__(self, grid=None):
        super().__init__()
        self.grid = tuple(grid) if grid is not None else None

    def module_spec(self):
        return ModuleSpec(
            role="operator",
            inputs={
                "input": FeatureSpec(
                    semantic="spatial_tokens", channels=4, stride=1, prefix=1, order="row_major"
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="spatial_tokens",
                    channels=4,
                    stride=1,
                    grid=self.grid,
                    prefix=1,
                    order="row_major",
                )
            },
        )

    def forward(self, x):
        return x


def test_missing_token_grid_is_rejected_and_explicit_grid_runs():
    with _temp_layer("s1m_token_producer", _TokenProducer, role="operator"):
        negative = {
            "type": "chain_model",
            "stages": [
                {"role": "operator", "type": "s1m_token_producer"},
                {
                    "role": "adapter",
                    "type": "token_to_feature_map",
                    "grid": [2, 2],
                    "prefix": 1,
                    "order": "row_major",
                },
            ],
        }
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(negative)
        message = str(excinfo.value)
        assert "model.stages[1]" in message
        assert "unverified" in message
        assert "grid" in message

        positive = {
            "type": "chain_model",
            "stages": [
                {"role": "operator", "type": "s1m_token_producer", "grid": [2, 2]},
                {
                    "role": "adapter",
                    "type": "token_to_feature_map",
                    "grid": [2, 2],
                    "prefix": 1,
                    "order": "row_major",
                },
            ],
        }
        model = MODELS.build(positive)
        tokens = torch.randn(2, 5, 4)
        out = model(tokens)
        assert out.shape == (2, 4, 2, 2)
        assert torch.allclose(out, tokens[:, 1:].reshape(2, 2, 2, 4).permute(0, 3, 1, 2))


class _ProbabilitySource(nn.Module):
    def module_spec(self):
        return ModuleSpec(
            role="operator",
            inputs={"input": FeatureSpec(semantic=ANY, channels=4, stride=ANY, num_levels=ANY)},
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=4,
                    value_semantics="probability",
                )
            },
        )

    def forward(self, x):
        return x


class _RawScoreSink(nn.Module):
    def module_spec(self):
        return ModuleSpec(
            role="operator",
            inputs={
                "input": FeatureSpec(
                    semantic="feature_vector",
                    channels=4,
                    value_semantics="raw_score",
                )
            },
            outputs={
                "output": FeatureSpec(
                    semantic="feature_vector",
                    channels=4,
                    value_semantics="raw_score",
                )
            },
        )

    def forward(self, x):
        return x


def test_probability_to_raw_score_is_rejected_by_chain_build():
    with (
        _temp_layer("s1m_probability_source", _ProbabilitySource, role="operator"),
        _temp_layer("s1m_raw_sink", _RawScoreSink, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {"role": "operator", "type": "s1m_probability_source"},
                {"role": "operator", "type": "s1m_raw_sink"},
            ],
        }
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(cfg)
        message = str(excinfo.value)
        assert "probability" in message and "raw_score" in message
        assert "incompatible" in message


class _ReverseBuilder(nn.Module):
    """构造时向上构建 HEAD；旧路径允许，新受控路径必须拒绝。"""

    def __init__(self):
        super().__init__()
        self.head = HEADS.build({"type": "cls_head", "in_channels": 4, "num_classes": 2})


class _RecursiveBuilder(nn.Module):
    def __init__(self):
        super().__init__()
        LAYERS.build({"type": "s1m_recursive_builder"})


def test_role_guard_rejects_reverse_dependency_only_in_controlled_chain():
    with _temp_layer("s1m_reverse_builder", _ReverseBuilder, role="operator"):
        # 旧路径不进入受控上下文，保持原有行为。
        old = LAYERS.build({"type": "s1m_reverse_builder"})
        assert isinstance(old, _ReverseBuilder)

        cfg = {
            "type": "chain_model",
            "stages": [{"role": "operator", "type": "s1m_reverse_builder"}],
        }
        with pytest.raises(RegistryError) as excinfo:
            MODELS.build(cfg)
        message = str(excinfo.value)
        assert "model.stages[0]" in message
        assert "反向依赖" in message
        assert "role='operator'" in message


def test_construction_recursion_is_rejected_with_path():
    with _temp_layer("s1m_recursive_builder", _RecursiveBuilder, role="operator"):
        cfg = {
            "type": "chain_model",
            "stages": [{"role": "operator", "type": "s1m_recursive_builder"}],
        }
        with pytest.raises(RegistryError) as excinfo:
            MODELS.build(cfg)
        message = str(excinfo.value)
        assert "model.stages[0]" in message
        assert "构造递归" in message


def _tower_cfg(inputs=None):
    cfg = {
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
        "stages": [
            {"role": "adapter", "type": "global_avg_pool"},
            {"role": "adapter", "type": "linear_projection", "out_features": 4},
        ],
    }
    if inputs is not None:
        cfg["inputs"] = list(inputs)
    return cfg


def test_shared_tower_defaults_named_outputs_and_has_no_task_capabilities():
    model = MODELS.build(_tower_cfg())
    assert isinstance(model, SharedTowerModel)
    assert model.inputs == ("query", "reference")
    assert model.spec_provenance == {"model.stages[1]": {"in_features": "model.stages[0]"}}
    out = model(torch.randn(1, 3, 8, 8), torch.randn(2, 3, 16, 16))
    assert set(out) == {"query", "reference"}
    assert out["query"].shape == (1, 4)
    assert out["reference"].shape == (2, 4)
    assert model_task_types(model) == ()
    assert getattr(model, "task_type", None) is None
    assert tuple(model.supported_tasks) == ()
    assert not hasattr(model, "predict")
    assert not hasattr(model, "export")
    with pytest.raises(ValueError, match="缺少必需输入"):
        model(query=torch.randn(1, 3, 8, 8))


def test_shared_tower_custom_input_names_and_mapping_call():
    model = MODELS.build(_tower_cfg(inputs=["source", "target"]))
    assert model.inputs == ("source", "target")
    out = model({"source": torch.randn(1, 3, 8, 8), "target": torch.randn(1, 3, 12, 12)})
    assert set(out) == {"source", "target"}
    with pytest.raises(ValueError, match="缺少必需输入"):
        model({"source": torch.randn(1, 3, 8, 8)})
    with pytest.raises(ValueError, match="需要 2 个输入"):
        model(torch.randn(1, 3, 8, 8))


def test_shared_tower_optimizer_owns_each_shared_parameter_once():
    torch.manual_seed(29)
    model = MODELS.build(_tower_cfg())
    parameters = list(model.parameters())
    assert len({id(p) for p in parameters}) == len(parameters)
    named = [name for name, _ in model.named_parameters()]
    assert len(named) == len(set(named))
    assert len(model.state_dict()) == 4  # encoder conv weight/bias + shared linear weight/bias

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.0)
    assert len(optimizer.param_groups[0]["params"]) == len(parameters)
    assert len({id(p) for p in optimizer.param_groups[0]["params"]}) == len(parameters)

    before = [p.detach().clone() for p in parameters]
    q = torch.randn(1, 3, 8, 8)
    ref = torch.randn(2, 3, 16, 16)
    out = model(q, ref)
    loss = out["query"].sum() + out["reference"].sum()
    loss.backward()
    grads = [p.grad.detach().clone() for p in parameters]
    assert all(p.grad is not None for p in parameters)
    optimizer.step()
    for param, old, grad in zip(parameters, before, grads):
        expected = old - 0.1 * grad
        assert torch.allclose(param.detach(), expected, atol=1e-6, rtol=1e-5)


def test_shared_tower_save_reload_keeps_sharing_and_values(tmp_path):
    torch.manual_seed(31)
    model = MODELS.build(_tower_cfg())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    q = torch.randn(1, 3, 8, 8)
    ref = torch.randn(2, 3, 16, 16)
    loss = sum(value.square().sum() for value in model(q, ref).values())
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(q, ref)

    path = tmp_path / "shared_tower.pt"
    state = model.state_dict()
    bundle = {"model": state, "optimizer": optimizer.state_dict()}
    torch.save(bundle, path)
    reloaded = MODELS.build(_tower_cfg())
    loaded = torch.load(path, weights_only=False)
    reloaded.load_state_dict(loaded["model"])
    reloaded.eval()
    assert set(reloaded.state_dict()) == set(state)
    reloaded_params = list(reloaded.parameters())
    assert len({id(p) for p in reloaded_params}) == len(reloaded_params)
    assert len(reloaded.state_dict()) == 4
    assert len({p for p in reloaded.parameters()}) == len(reloaded_params)
    with torch.no_grad():
        actual = reloaded(q, ref)
    for key in ("query", "reference"):
        assert torch.allclose(actual[key], expected[key], atol=1e-6)
    optimizer2 = torch.optim.SGD(reloaded.parameters(), lr=0.01, momentum=0.9)
    optimizer2.load_state_dict(loaded["optimizer"])
    assert len(optimizer2.param_groups[0]["params"]) == len(reloaded_params)
    assert len({id(p) for p in optimizer2.param_groups[0]["params"]}) == len(reloaded_params)
    assert len(optimizer2.state) > 0


class _MetaSource(nn.Module):
    """测试用上游：声明可配置的 FeatureSpec 输出元数据。"""

    def __init__(
        self,
        semantic="feature_map",
        channels=4,
        stride=1,
        grid=(4, 4),
        num_levels=None,
        prefix=None,
        order=None,
        source="camera_a",
        space="image",
        value_range=None,
        tensor=None,
        value_semantics=None,
        normalization=None,
    ):
        super().__init__()
        # 分支输入通道由 chain 入口决定；缺省为 ANY，输出通道仍为确定的 channels。
        self._in = FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)
        self._out = FeatureSpec(
            semantic=semantic,
            channels=channels,
            stride=stride,
            grid=tuple(grid) if grid is not None else None,
            prefix=prefix,
            order=order,
            source=source,
            space=space,
            value_range=tuple(value_range) if value_range is not None else None,
            tensor=tensor,
            value_semantics=value_semantics,
            normalization=normalization,
            num_levels=num_levels,
        )

    def module_spec(self):
        return ModuleSpec(
            role="operator",
            inputs={"input": self._in},
            outputs={"output": self._out},
        )

    def forward(self, x):
        return x


class _MetaSink(nn.Module):
    """测试用下游：声明可配置的 FeatureSpec 输入约束。"""

    def __init__(
        self,
        semantic="feature_map",
        channels=4,
        stride=1,
        grid=(4, 4),
        num_levels=None,
        prefix=None,
        order=None,
        source=None,
        space=None,
        value_range=None,
        tensor=None,
        value_semantics=None,
        normalization=None,
    ):
        super().__init__()
        self._in = FeatureSpec(
            semantic=semantic,
            channels=channels,
            stride=stride,
            grid=tuple(grid) if grid is not None else None,
            prefix=prefix,
            order=order,
            source=source,
            space=space,
            value_range=tuple(value_range) if value_range is not None else None,
            tensor=tensor,
            value_semantics=value_semantics,
            normalization=normalization,
            num_levels=num_levels,
        )

    def module_spec(self):
        return ModuleSpec(
            role="operator",
            inputs={"input": self._in},
            outputs={"output": self._in},
        )

    def forward(self, x):
        return x


def test_metadata_compatible_chain_builds_and_runs():
    source_tensor = TensorSpec(
        axes=("B", "C", "H", "W"),
        dtype=("float32",),
        shape=(1, 4, 4, 4),
        value_range=(0, 1),
        divisible_by=(4,),
        spatial_rule="floor",
    )
    sink_tensor = TensorSpec(
        axes=("B", "C", "H", "W"),
        dtype=("float32",),
        shape=(None, 4, None, None),
        value_range=(-1, 2),
        divisible_by=(2,),
        spatial_rule="floor",
    )
    with (
        _temp_layer("s1m_meta_source_ok", _MetaSource, role="operator"),
        _temp_layer("s1m_meta_sink_ok", _MetaSink, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {
                    "role": "operator",
                    "type": "s1m_meta_source_ok",
                    "channels": 4,
                    "grid": (4, 4),
                    "source": "camera_a",
                    "space": "image",
                    "value_range": (0, 1),
                    "tensor": source_tensor,
                    "value_semantics": "raw_score",
                    "normalization": "l2",
                },
                {
                    "role": "operator",
                    "type": "s1m_meta_sink_ok",
                    "channels": 4,
                    "grid": (4, 4),
                    "source": "camera_a",
                    "space": "image",
                    "value_range": (-1, 2),
                    "tensor": sink_tensor,
                    "value_semantics": "raw_score",
                    "normalization": "l2",
                },
            ],
        }
        model = MODELS.build(cfg)
        out = model(torch.randn(1, 4, 4, 4))
        assert tuple(out.shape) == (1, 4, 4, 4)


@pytest.mark.parametrize(
    "source_kwargs,sink_kwargs,expected_status,expected_text",
    [
        (
            {"source": "camera_a", "space": "image"},
            {"source": "camera_b", "space": "proj"},
            "incompatible",
            "source",
        ),
        (
            {"grid": None},
            {"grid": (4, 4)},
            "unverified",
            "grid",
        ),
        (
            {"value_range": (-1, 1)},
            {"value_range": (0, 1)},
            "incompatible",
            "value_range",
        ),
        (
            {"tensor": None},
            {
                "tensor": TensorSpec(
                    axes=("B", "C", "H", "W"),
                    dtype=("float32",),
                    shape=(None, 4, 4, 4),
                )
            },
            "unverified",
            "TensorSpec",
        ),
        (
            {"value_semantics": "probability"},
            {"value_semantics": "unknown"},
            "unverified",
            "value_semantics",
        ),
        (
            {"normalization": "l2"},
            {"normalization": "unknown"},
            "unverified",
            "normalization",
        ),
        (
            {"source": None, "space": None},
            {"source": "image", "space": "x"},
            "unverified",
            "source",
        ),
    ],
)
def test_metadata_gaps_reject_in_chain_backend(
    source_kwargs, sink_kwargs, expected_status, expected_text
):
    with (
        _temp_layer("s1m_meta_source_bad", _MetaSource, role="operator"),
        _temp_layer("s1m_meta_sink_bad", _MetaSink, role="operator"),
    ):
        source_cfg = {"role": "operator", "type": "s1m_meta_source_bad", **source_kwargs}
        sink_cfg = {"role": "operator", "type": "s1m_meta_sink_bad", **sink_kwargs}
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build({"type": "chain_model", "stages": [source_cfg, sink_cfg]})
        message = str(excinfo.value)
        assert "model.stages[1]" in message
        assert expected_status in message
        assert expected_text in message


def _parallel_concat_chain(branch_kwargs, concat_dim):
    branches = [
        {
            "role": "operator",
            "type": "s1m_concat_branch",
            "source": "image",
            "space": "image",
            **kwargs,
        }
        for kwargs in branch_kwargs
    ]
    return {
        "type": "chain_model",
        "stages": [
            {"role": "block", "type": "parallel", "branches": branches},
            {"role": "block", "type": "concat", "dim": concat_dim},
        ],
    }


def test_concat_axis_conflicts_rejected_in_chain_backend():
    with _temp_layer("s1m_concat_branch", _MetaSource, role="operator"):
        grid_bad = _parallel_concat_chain(
            [
                {"channels": 2, "grid": (4, 4)},
                {"channels": 2, "grid": (2, 2)},
            ],
            1,
        )
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(grid_bad)
        message = str(excinfo.value)
        assert "model.stages[1]" in message and "grid" in message

        channel_bad = _parallel_concat_chain(
            [
                {"channels": 2, "grid": (4, 4)},
                {"channels": 3, "grid": (4, 4)},
            ],
            2,
        )
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(channel_bad)
        message = str(excinfo.value)
        assert "model.stages[1]" in message
        assert "通道数不一致" in message


def test_concat_spatial_output_spec_and_forward_in_chain_backend():
    with _temp_layer("s1m_concat_branch_ok", _MetaSource, role="operator"):
        branches = [
            {
                "role": "operator",
                "type": "s1m_concat_branch_ok",
                "channels": 2,
                "grid": (4, 4),
                "source": "image",
                "space": "image",
            },
            {
                "role": "operator",
                "type": "s1m_concat_branch_ok",
                "channels": 2,
                "grid": (4, 4),
                "source": "image",
                "space": "image",
            },
        ]
        cfg = {
            "type": "chain_model",
            "stages": [
                {"role": "block", "type": "parallel", "branches": branches},
                {"role": "block", "type": "concat", "dim": 2},
            ],
        }
        model = MODELS.build(cfg)
        out = model(torch.randn(1, 2, 4, 4))
        assert tuple(out.shape) == (1, 2, 8, 4)
        assert model.stages[1].dim == 2


@pytest.mark.parametrize(
    "source_kwargs,sink_kwargs,expected_status,expected_text",
    [
        (
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 4,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "步幅",
        ),
        (
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 1,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "层数",
        ),
        (
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": None,
                "order": None,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            "unverified",
            "prefix",
        ),
        (
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": 2,
                "order": "col_major",
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "prefix",
        ),
        (
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 4,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "步幅",
        ),
        (
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": 2,
                "order": "col_major",
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "prefix",
        ),
        (
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 4,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "步幅",
        ),
        (
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": 2,
                "order": "col_major",
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            "incompatible",
            "prefix",
        ),
        (
            {
                "semantic": "unknown",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "unverified",
            "semantic",
        ),
        (
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "unknown",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            "unverified",
            "semantic",
        ),
    ],
)
def test_residual_wildcard_and_unknown_gaps_reject_in_chain_backend(
    source_kwargs, sink_kwargs, expected_status, expected_text
):
    with (
        _temp_layer("s1m_residual_source", _MetaSource, role="operator"),
        _temp_layer("s1m_residual_sink", _MetaSink, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {"role": "operator", "type": "s1m_residual_source", **source_kwargs},
                {"role": "operator", "type": "s1m_residual_sink", **sink_kwargs},
            ],
        }
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(cfg)
        message = str(excinfo.value)
        assert "model.stages[1]" in message
        assert expected_status in message
        assert expected_text in message


@pytest.mark.parametrize(
    "source_kwargs,sink_kwargs,input_shape",
    [
        (
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            (1, 8, 4, 4),
        ),
        (
            {
                "semantic": ANY,
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": 1,
                "order": "row_major",
                "source": "image",
                "space": "image",
            },
            (1, 2, 4),
        ),
        (
            {
                "semantic": "feature_map",
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 8,
                "stride": None,
                "num_levels": None,
                "source": "image",
                "space": "image",
            },
            (1, 8, 4, 4),
        ),
        (
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            {
                "semantic": ANY,
                "channels": 8,
                "stride": 2,
                "num_levels": 2,
                "source": "image",
                "space": "image",
            },
            (1, 8, 4, 4),
        ),
        (
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": 2,
                "order": "col_major",
                "source": "image",
                "space": "image",
            },
            {
                "semantic": "spatial_tokens",
                "channels": 4,
                "stride": 1,
                "prefix": None,
                "order": None,
                "source": "image",
                "space": "image",
            },
            (1, 2, 4),
        ),
    ],
)
def test_residual_wildcard_and_none_compatible_chains_build(
    source_kwargs, sink_kwargs, input_shape
):
    with (
        _temp_layer("s1m_residual_source_ok", _MetaSource, role="operator"),
        _temp_layer("s1m_residual_sink_ok", _MetaSink, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {"role": "operator", "type": "s1m_residual_source_ok", **source_kwargs},
                {"role": "operator", "type": "s1m_residual_sink_ok", **sink_kwargs},
            ],
        }
        model = MODELS.build(cfg)
        out = model(torch.randn(*input_shape))
        assert tuple(out.shape) == input_shape


def test_target_any_missing_prefix_rejected_in_chain_backend():
    with (
        _temp_layer("s1m_residual_source_t", _MetaSource, role="operator"),
        _temp_layer("s1m_residual_sink_t", _MetaSink, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {
                    "role": "operator",
                    "type": "s1m_residual_source_t",
                    "semantic": "spatial_tokens",
                    "channels": 4,
                    "stride": 1,
                    "prefix": None,
                    "order": "row_major",
                    "source": "image",
                    "space": "image",
                },
                {
                    "role": "operator",
                    "type": "s1m_residual_sink_t",
                    "semantic": ANY,
                    "channels": 4,
                    "stride": 1,
                    "prefix": 1,
                    "order": "row_major",
                    "source": "image",
                    "space": "image",
                },
            ],
        }
        with pytest.raises(ConfigError) as excinfo:
            MODELS.build(cfg)
        message = str(excinfo.value)
        assert "model.stages[1]" in message
        assert "unverified" in message
        assert "prefix" in message
