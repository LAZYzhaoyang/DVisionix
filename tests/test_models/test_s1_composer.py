# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-M 原生算子/组合/适配器正反例与前向梯度对照。
"""S1-M composer 测试：数值/梯度对照、Repeat 独立参数、Add/Concat 拒绝广播与来源冲突。"""

from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dvisionix.errors import ConfigError
from dvisionix.models.composer import (
    Add,
    Concat,
    GlobalAvgPool,
    Identity,
    L2Normalize,
    LinearProjection,
    NativeBatchNorm2d,
    NativeFlatten,
    NativeGelu,
    NativeLinear,
    NativeRelu,
    Parallel,
    Repeat,
    Residual,
    Select,
    SelectLevel,
    Sequential,
    TokenToFeatureMap,
)
from dvisionix.models.spec import ANY, FeatureSpec, ModuleSpec, TensorSpec, check_connection
from dvisionix.registry import LAYERS, MODELS

pytestmark = pytest.mark.unit


@contextmanager
def _temp_layer(name, cls, role="operator"):
    try:
        LAYERS.register(cls, name=name, role=role)
        yield cls
    finally:
        LAYERS._registry.pop(name, None)  # noqa: SLF001
        LAYERS._roles.pop(name, None)  # noqa: SLF001


def _chain_native():
    return MODELS.build(
        {
            "type": "chain_model",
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
                {"role": "adapter", "type": "global_avg_pool"},
                {"role": "adapter", "type": "linear_projection", "out_features": 4},
                {"role": "adapter", "type": "l2_normalize"},
            ],
        }
    )


def test_chain_native_ops_match_torch_output_and_gradients():
    torch.manual_seed(7)
    model = _chain_native()
    assert model.spec_provenance == {"model.stages[3]": {"in_features": "model.stages[2]"}}

    x = torch.randn(2, 3, 8, 8)
    ref_conv = nn.Conv2d(3, 8, 3, padding=1)
    ref_linear = nn.Linear(8, 4)
    ref_conv.load_state_dict(model.stages[0].conv.state_dict())
    ref_linear.load_state_dict(model.stages[3].linear.state_dict())

    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    out = model(x1)
    pooled = F.relu(ref_conv(x2)).mean(dim=(2, 3))
    ref = F.normalize(ref_linear(pooled), p=2, dim=-1, eps=1e-12)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)

    out.square().sum().backward()
    ref.square().sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(
        model.stages[0].conv.weight.grad, ref_conv.weight.grad, atol=1e-6, rtol=1e-5
    )
    assert torch.allclose(model.stages[0].conv.bias.grad, ref_conv.bias.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(
        model.stages[3].linear.weight.grad,
        ref_linear.weight.grad,
        atol=1e-6,
        rtol=1e-5,
    )


def test_native_batch_norm_gelu_flatten_match_torch():
    torch.manual_seed(3)
    bn = NativeBatchNorm2d(4)
    bn.eval()
    ref_bn = nn.BatchNorm2d(4)
    ref_bn.load_state_dict(bn.batch_norm.state_dict())
    ref_bn.eval()
    x = torch.randn(2, 4, 3, 3)
    assert torch.allclose(bn(x), ref_bn(x))

    vector = torch.randn(2, 5)
    assert NativeLinear(5, 2)(vector).shape == (2, 2)
    assert torch.allclose(NativeRelu()(x), F.relu(x))
    assert torch.allclose(NativeGelu()(x), F.gelu(x))
    flatten = NativeFlatten()
    assert torch.allclose(flatten(x), torch.flatten(x, 1))


def test_native_linear_matches_torch_linear():
    torch.manual_seed(5)
    layer = NativeLinear(3, 2)
    ref = nn.Linear(3, 2)
    ref.load_state_dict(layer.linear.state_dict())
    x = torch.randn(4, 3)
    assert torch.allclose(layer(x), ref(x))


def test_sequential_via_layers_matches_manual_and_gradients():
    torch.manual_seed(11)
    seq = LAYERS.build(
        {
            "type": "sequential",
            "stages": [
                {
                    "role": "operator",
                    "type": "conv2d",
                    "in_channels": 3,
                    "out_channels": 4,
                    "kernel_size": 3,
                    "padding": 1,
                },
                {"role": "operator", "type": "relu"},
            ],
        }
    )
    assert isinstance(seq, Sequential)
    x = torch.randn(2, 3, 5, 5)
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    out = seq(x1)
    ref = F.relu(seq.stages[0](x2))
    assert torch.allclose(out, ref)
    out.sum().backward()
    ref.sum().backward()
    assert torch.allclose(x1.grad, x2.grad)


def test_repeat_defaults_to_independent_parameters_and_matches_manual():
    torch.manual_seed(13)
    repeat = LAYERS.build(
        {
            "type": "repeat",
            "module": {
                "role": "operator",
                "type": "conv2d",
                "in_channels": 3,
                "out_channels": 3,
                "kernel_size": 1,
            },
            "num_repeats": 2,
        }
    )
    assert isinstance(repeat, Repeat)
    first, second = repeat.modules_list
    first_ids = {id(p) for p in first.parameters()}
    second_ids = {id(p) for p in second.parameters()}
    assert first_ids.isdisjoint(second_ids)
    assert not torch.equal(first.conv.weight, second.conv.weight)

    x = torch.randn(2, 3, 4, 4)
    manual = second(first(x))
    assert torch.allclose(repeat(x), manual)

    optimizer = torch.optim.SGD(repeat.parameters(), lr=0.1)
    before = [p.detach().clone() for p in repeat.parameters()]
    repeat(x).square().sum().backward()
    optimizer.step()
    after = list(repeat.parameters())
    assert all(not torch.equal(b, a) for b, a in zip(before, after))


def test_repeat_accepts_module_instance_and_deepcopies():
    template = nn.Linear(3, 3)
    repeat = Repeat(module=template, num_repeats=2)
    params = [p for m in repeat.modules_list for p in m.parameters()]
    assert len({id(p) for p in params}) == 4
    assert repeat.modules_list[0] is not template
    assert repeat.modules_list[1] is not template


def test_residual_matches_manual_and_rejects_shape_mismatch():
    torch.manual_seed(17)
    residual = LAYERS.build(
        {
            "type": "residual",
            "branch": {
                "role": "operator",
                "type": "conv2d",
                "in_channels": 3,
                "out_channels": 3,
                "kernel_size": 3,
                "padding": 1,
            },
        }
    )
    x = torch.randn(2, 3, 4, 4)
    assert torch.allclose(residual(x), x + residual.branch(x))

    bad = Residual(
        branch={
            "role": "operator",
            "type": "conv2d",
            "in_channels": 3,
            "out_channels": 3,
            "kernel_size": 1,
            "stride": 2,
        }
    )
    with pytest.raises(ValueError, match="拒绝广播|形状完全一致"):
        bad(torch.randn(2, 3, 4, 4))


def test_parallel_select_add_concat_match_manual():
    torch.manual_seed(19)
    parallel = LAYERS.build(
        {
            "type": "parallel",
            "branches": [
                {
                    "role": "operator",
                    "type": "conv2d",
                    "in_channels": 3,
                    "out_channels": 4,
                    "kernel_size": 1,
                },
                {
                    "role": "operator",
                    "type": "conv2d",
                    "in_channels": 3,
                    "out_channels": 4,
                    "kernel_size": 3,
                    "padding": 1,
                },
            ],
        }
    )
    assert isinstance(parallel, Parallel)
    x = torch.randn(2, 3, 5, 5)
    branches = parallel(x)
    assert isinstance(branches, list) and len(branches) == 2
    assert torch.allclose(Select(0)(branches), branches[0])
    assert torch.allclose(Add()(branches), branches[0] + branches[1])
    assert torch.allclose(Concat(1)(branches), torch.cat(branches, dim=1))
    assert isinstance(Identity()(x), torch.Tensor)

    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    out1 = Add()(parallel(x1))
    out2 = parallel(x2)[0] + parallel(x2)[1]
    assert torch.allclose(out1, out2)
    out1.sum().backward()
    out2.sum().backward()
    assert torch.allclose(x1.grad, x2.grad)


def test_select_errors_and_identity():
    with pytest.raises(ValueError, match="不在映射输入"):
        Select("missing")({"query": torch.zeros(1)})
    with pytest.raises(IndexError, match="越界"):
        Select(2)([torch.zeros(1), torch.zeros(1)])
    with pytest.raises(ConfigError, match="key"):
        Select(True)  # type: ignore[arg-type]
    assert Select(2)([torch.zeros(1), torch.zeros(1), torch.ones(1)]).item() == 1


@pytest.mark.parametrize(
    "shapes",
    [
        ((2, 3, 4, 4), (1, 3, 4, 4)),  # batch broadcast
        ((2, 3, 4, 4), (2, 1, 4, 4)),  # channel broadcast
        ((2, 3, 4, 4), (2, 3, 2, 4)),  # spatial mismatch
        ((2, 3, 4, 4), (2, 3, 4, 1)),  # spatial broadcast
    ],
)
def test_add_rejects_explicit_broadcastable_shapes(shapes):
    add = Add()
    with pytest.raises(ValueError, match="拒绝广播"):
        add([torch.randn(*shapes[0]), torch.randn(*shapes[1])])


def test_add_requires_sequence():
    with pytest.raises(TypeError, match="不自动广播"):
        Add()(torch.randn(2, 3, 4, 4))


def test_concat_rejects_non_concat_axis_conflict_and_sequence():
    concat = Concat(1)
    with pytest.raises(ValueError, match="非拼接轴"):
        concat([torch.randn(2, 2, 4, 4), torch.randn(2, 3, 3, 4)])
    with pytest.raises(TypeError, match="不自动重塑"):
        concat(torch.randn(2, 3, 4, 4))
    with pytest.raises(ValueError, match="rank"):
        concat([torch.randn(2, 2, 4, 4), torch.randn(2, 3)])


def _items(**overrides):
    base = dict(semantic="feature_map", channels=2, stride=1, source="image")
    base.update(overrides)
    return FeatureSpec(**base)


def test_add_and_concat_spec_reject_channel_stride_source_mismatch():
    add = Add()
    with pytest.raises(ConfigError, match="通道数不一致"):
        add.derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="feature_sequence", items=(_items(), _items(channels=3))
                )
            }
        )
    with pytest.raises(ConfigError, match="stride 不一致"):
        add.derive_output_specs(
            {"input": FeatureSpec(semantic="feature_sequence", items=(_items(), _items(stride=2)))}
        )
    with pytest.raises(ConfigError, match="source"):
        add.derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="feature_sequence", items=(_items(), _items(source="other"))
                )
            }
        )

    concat = Concat(1)
    with pytest.raises(ConfigError, match="source"):
        concat.derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="feature_sequence", items=(_items(), _items(source="other"))
                )
            }
        )
    with pytest.raises(ConfigError, match="语义不同"):
        concat.derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="feature_sequence", items=(_items(), _items(semantic="feature_vector"))
                )
            }
        )
    expected = concat.derive_output_specs(
        {"input": FeatureSpec(semantic="feature_sequence", items=(_items(), _items(channels=3)))}
    )["output"]
    assert expected.channels == 5
    assert expected.stride == 1


def test_add_and_concat_values_and_gradients_match_torch():
    a = torch.randn(2, 2, 4, 4, requires_grad=True)
    b = torch.randn(2, 3, 4, 4, requires_grad=True)
    a1, b1 = a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    out = Concat(1)([a, b])
    ref = torch.cat([a1, b1], dim=1)
    assert torch.allclose(out, ref)
    out.square().sum().backward()
    ref.square().sum().backward()
    assert torch.allclose(a.grad, a1.grad) and torch.allclose(b.grad, b1.grad)

    c = torch.randn(2, 4, 3, 3, requires_grad=True)
    d = torch.randn(2, 4, 3, 3, requires_grad=True)
    c1, d1 = c.detach().clone().requires_grad_(True), d.detach().clone().requires_grad_(True)
    summed = Add()([c, d])
    ref_sum = c1 + d1
    assert torch.allclose(summed, ref_sum)
    summed.sum().backward()
    ref_sum.sum().backward()
    assert torch.allclose(c.grad, c1.grad) and torch.allclose(d.grad, d1.grad)


def test_select_level_spec_and_forward_errors():
    source = FeatureSpec(
        semantic="feature_map",
        channels=(4, 8, 16),
        stride=(2, 4, 8),
        num_levels=3,
    )
    spec = SelectLevel(1).derive_output_specs({"input": source})["output"]
    assert spec.channels == 8 and spec.stride == 4 and spec.num_levels == 1
    with pytest.raises(ConfigError, match="越界"):
        SelectLevel(3).derive_output_specs({"input": source})
    with pytest.raises(ConfigError, match="index"):
        SelectLevel(-1)
    levels = [torch.randn(1, 4, 2, 2), torch.randn(1, 8, 1, 1)]
    assert torch.equal(SelectLevel(1)(levels), levels[1])
    with pytest.raises(IndexError, match="越界"):
        SelectLevel(2)(levels)
    with pytest.raises(TypeError, match="多级特征序列"):
        SelectLevel(0)(torch.randn(1, 4, 2, 2))


def test_token_to_feature_map_requires_explicit_grid_and_matches_layout():
    torch.manual_seed(23)
    batch, channels, h, w = 2, 4, 2, 3
    feature = torch.randn(batch, channels, h, w)
    prefix = torch.full((batch, 1, channels), 0.25)
    row_tokens = torch.cat([prefix, feature.flatten(2).transpose(1, 2)], dim=1)
    adapter = TokenToFeatureMap((h, w), 1, "row_major")
    assert torch.allclose(adapter(row_tokens), feature)

    col_tokens_raw = feature.permute(0, 2, 3, 1).reshape(batch, h * w, channels)
    # col_major = w-major then h: transpose to (B,W,H,C) then flatten tokens.
    col_feature = feature
    col_tokens = torch.cat(
        [prefix, col_feature.permute(0, 3, 2, 1).reshape(batch, w * h, channels)],
        dim=1,
    )
    col_adapter = TokenToFeatureMap((h, w), 1, "col_major")
    assert torch.allclose(col_adapter(col_tokens), col_feature)
    assert col_tokens.shape[1] - 1 == col_tokens_raw.shape[1]

    assert adapter.module_spec().inputs["input"].spec.grid == (h, w)
    with pytest.raises(ConfigError, match="grid"):
        TokenToFeatureMap((h, w), 1, "row_major").derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="spatial_tokens",
                    channels=4,
                    prefix=1,
                    order="row_major",
                )
            }
        )
    with pytest.raises(ConfigError, match="prefix/order"):
        adapter.derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="spatial_tokens",
                    channels=4,
                    grid=(h, w),
                    prefix=0,
                    order="row_major",
                )
            }
        )
    with pytest.raises(ValueError, match="grid 不匹配"):
        adapter(torch.randn(2, 5, 4))
    with pytest.raises(ConfigError, match="grid"):
        TokenToFeatureMap((0, 2), 0, "row_major")
    with pytest.raises(ConfigError, match="prefix"):
        TokenToFeatureMap((2, 2), -1, "row_major")
    with pytest.raises(ConfigError, match="order"):
        TokenToFeatureMap((2, 2), 0, "whatever")


def test_global_avg_pool_linear_projection_l2_normalize_spec_and_values():
    x = torch.randn(2, 4, 5, 5)
    pooled = GlobalAvgPool()(x)
    assert torch.allclose(pooled, x.mean(dim=(2, 3)))
    with pytest.raises(ConfigError, match="单级特征图"):
        GlobalAvgPool().derive_output_specs(
            {
                "input": FeatureSpec(
                    semantic="feature_map",
                    channels=(4, 8),
                    stride=(2, 4),
                    num_levels=2,
                )
            }
        )
    with pytest.raises(ValueError, match="4D"):
        GlobalAvgPool()(torch.randn(2, 4))

    projection = LinearProjection(3, 4)
    vector = torch.randn(2, 4)
    assert torch.allclose(projection(vector), projection.linear(vector))
    with pytest.raises(ConfigError, match="正整数"):
        LinearProjection(0, 4)

    normalize = L2Normalize()
    assert torch.allclose(normalize(vector), F.normalize(vector, p=2, dim=-1))
    out = normalize.derive_output_specs(
        {"input": FeatureSpec(semantic="feature_vector", channels=4)}
    )["output"]
    assert out.normalization == "l2" and out.channels == 4
    with pytest.raises(ConfigError, match="eps"):
        L2Normalize(eps=0)
    # Direct connection from unnormalized to l2 target demands explicit adapter.
    result = check_connection(
        FeatureSpec(semantic="feature_vector", channels=4),
        FeatureSpec(semantic="feature_vector", channels=4, normalization="l2"),
        source_path="a",
        target_path="b",
    )
    assert result.status != "compatible"


def test_concat_source_mismatch_is_rejected_by_chain_build():
    class _SourceA(nn.Module):
        def module_spec(self):
            return ModuleSpec(
                role="operator",
                inputs={
                    "input": FeatureSpec(semantic=ANY, channels=ANY, stride=ANY, num_levels=ANY)
                },
                outputs={
                    "output": FeatureSpec(
                        semantic="feature_map",
                        channels=2,
                        stride=1,
                        source="source_a",
                    )
                },
            )

        def forward(self, x):
            return x

    class _SourceB(_SourceA):
        def module_spec(self):
            spec = super().module_spec()
            return ModuleSpec(
                role="operator",
                inputs=spec.inputs,
                outputs={
                    "output": FeatureSpec(
                        semantic="feature_map",
                        channels=2,
                        stride=1,
                        source="source_b",
                    )
                },
            )

    with (
        _temp_layer("s1m_source_a", _SourceA, role="operator"),
        _temp_layer("s1m_source_b", _SourceB, role="operator"),
    ):
        cfg = {
            "type": "chain_model",
            "stages": [
                {
                    "role": "block",
                    "type": "parallel",
                    "branches": [
                        {"role": "operator", "type": "s1m_source_a"},
                        {"role": "operator", "type": "s1m_source_b"},
                    ],
                },
                {"role": "block", "type": "concat", "dim": 1},
            ],
        }
        with pytest.raises(ConfigError, match="source"):
            MODELS.build(cfg)


def _concat_input(items, **overrides):
    outer = dict(
        semantic="feature_sequence",
        channels=ANY,
        stride=ANY,
        num_levels=ANY,
        source=ANY,
        space=ANY,
        normalization=ANY,
        value_semantics=ANY,
    )
    outer.update(overrides)
    return {"input": FeatureSpec(**outer, items=tuple(items))}


def _concat_map_items(**overrides):
    base = dict(semantic="feature_map", channels=2, stride=1, grid=(4, 4), source="image")
    base.update(overrides)
    return [
        FeatureSpec(**base),
        FeatureSpec(**base),
    ]


@pytest.mark.parametrize(
    "dim,expected_shape,expected_channels,expected_grid",
    [
        (0, (2, 2, 4, 4), 2, (4, 4)),
        (1, (1, 4, 4, 4), 4, (4, 4)),
        (2, (1, 2, 8, 4), 2, (8, 4)),
        (-1, (1, 2, 4, 8), 2, (4, 8)),
        (-2, (1, 2, 8, 4), 2, (8, 4)),
    ],
)
def test_concat_spec_and_forward_axis_parity(dim, expected_shape, expected_channels, expected_grid):
    items = _concat_map_items()
    out = Concat(dim).derive_output_specs(_concat_input(items))["output"]
    tensors = [torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4)]
    out_forward = Concat(dim)(tensors)
    assert out.channels == expected_channels
    assert out.grid == expected_grid
    assert tuple(out_forward.shape) == expected_shape


def test_concat_tensor_spec_updates_only_concat_axis():
    tensor = TensorSpec(
        axes=("B", "C", "H", "W"),
        dtype=("float32",),
        shape=(1, 2, 4, 4),
        value_range=(0, 1),
        divisible_by=(2,),
        spatial_rule="floor",
    )
    items = _concat_map_items(tensor=tensor)
    expected_shapes = {
        0: (2, 2, 4, 4),
        1: (1, 4, 4, 4),
        2: (1, 2, 8, 4),
        -1: (1, 2, 4, 8),
        -2: (1, 2, 8, 4),
    }
    for dim, expected_shape in expected_shapes.items():
        out = Concat(dim).derive_output_specs(_concat_input(items))["output"]
        assert out.tensor is not None
        assert out.tensor.axes == ("B", "C", "H", "W")
        assert out.tensor.shape == expected_shape
        assert out.tensor.dtype == ("float32",)
        assert out.tensor.value_range == (0, 1)
        # Concatenation 后不声明未被证明的整除/空间规则；只保留确定来源元数据。
        assert out.tensor.divisible_by == ()
        assert out.tensor.spatial_rule == "floor"


def test_concat_rejects_grid_channel_and_axis_conflicts_in_spec():
    with pytest.raises(ConfigError, match="grid"):
        Concat(1).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(4, 4), source="image"
                    ),
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(2, 2), source="image"
                    ),
                ]
            )
        )
    with pytest.raises(ConfigError, match="通道数不一致"):
        Concat(2).derive_output_specs(
            _concat_input(_concat_map_items(channels=2)[:1] + [_concat_map_items(channels=3)[0]])
        )
    with pytest.raises(ConfigError, match="W"):
        Concat(2).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(4, 4), source="image"
                    ),
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(4, 2), source="image"
                    ),
                ]
            )
        )
    with pytest.raises(ConfigError, match="H"):
        Concat(-1).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(4, 4), source="image"
                    ),
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(3, 4), source="image"
                    ),
                ]
            )
        )
    with pytest.raises(ConfigError, match="grid"):
        Concat(2).derive_output_specs(_concat_input(_concat_map_items(grid=None)))
    with pytest.raises(ConfigError, match="grid"):
        Concat(1).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=(4, 4), source="image"
                    ),
                    FeatureSpec(
                        semantic="feature_map", channels=2, stride=1, grid=None, source="image"
                    ),
                ]
            )
        )
    with pytest.raises(ConfigError, match="超出"):
        Concat(4).derive_output_specs(_concat_input(_concat_map_items()))
    with pytest.raises(ConfigError, match="Token 序列轴"):
        Concat(1).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(
                        semantic="spatial_tokens",
                        channels=4,
                        stride=1,
                        grid=(2, 2),
                        prefix=1,
                        order="row_major",
                    ),
                    FeatureSpec(
                        semantic="spatial_tokens",
                        channels=4,
                        stride=1,
                        grid=(2, 2),
                        prefix=1,
                        order="row_major",
                    ),
                ]
            )
        )
    with pytest.raises(ConfigError, match="轴布局"):
        Concat(0).derive_output_specs(
            _concat_input(
                [
                    FeatureSpec(semantic="custom_tensor", channels=2),
                    FeatureSpec(semantic="custom_tensor", channels=2),
                ]
            )
        )


def test_concat_unknown_channel_and_grid_outputs_are_unknown_or_rejected():
    # 通道轴无法推导总和时明确拒绝（unverified），不猜测 channels。
    with pytest.raises(ConfigError, match="unverified"):
        Concat(1).derive_output_specs(_concat_input(_concat_map_items(channels=None)))
    # 非通道轴（空间拼接）不需要推导 channels：保留未知 None 交下游 unverified。
    spatial_unknown_channels = Concat(2).derive_output_specs(
        _concat_input(_concat_map_items(channels=None))
    )["output"]
    assert spatial_unknown_channels.channels is None
    # 通道轴全部分支网格未声明：输出 grid 不猜测（None）；现有行为保持。
    unknown_grid = Concat(1).derive_output_specs(_concat_input(_concat_map_items(grid=None)))[
        "output"
    ]
    assert unknown_grid.grid is None


def test_concat_feature_vector_batch_and_channel_dims():
    items = [
        FeatureSpec(semantic="feature_vector", channels=2),
        FeatureSpec(semantic="feature_vector", channels=2),
    ]
    batch = Concat(0).derive_output_specs(_concat_input(items))["output"]
    channel = Concat(-1).derive_output_specs(_concat_input(items))["output"]
    assert batch.channels == 2
    assert channel.channels == 4
    assert tuple(Concat(0)([torch.randn(1, 2), torch.randn(1, 2)]).shape) == (2, 2)
    assert tuple(Concat(-1)([torch.randn(1, 2), torch.randn(1, 2)]).shape) == (1, 4)


def test_concat_tensor_axis_dtype_mismatch_is_rejected_in_spec():
    base_tensor = TensorSpec(axes=("B", "C", "H", "W"), dtype=("float32",), shape=(1, 2, 4, 4))
    other_shape = TensorSpec(axes=("B", "C", "H", "W"), dtype=("float32",), shape=(1, 2, 4, 5))
    other_dtype = TensorSpec(axes=("B", "C", "H", "W"), dtype=("float16",), shape=(1, 2, 4, 4))
    items_shape = [
        FeatureSpec(
            semantic="feature_map",
            channels=2,
            stride=1,
            grid=(4, 4),
            source="image",
            tensor=base_tensor,
        ),
        FeatureSpec(
            semantic="feature_map",
            channels=2,
            stride=1,
            grid=(4, 4),
            source="image",
            tensor=other_shape,
        ),
    ]
    with pytest.raises(ConfigError, match="非拼接轴"):
        Concat(2).derive_output_specs(_concat_input(items_shape))
    items_dtype = [
        FeatureSpec(
            semantic="feature_map",
            channels=2,
            stride=1,
            grid=(4, 4),
            source="image",
            tensor=base_tensor,
        ),
        FeatureSpec(
            semantic="feature_map",
            channels=2,
            stride=1,
            grid=(4, 4),
            source="image",
            tensor=other_dtype,
        ),
    ]
    with pytest.raises(ConfigError, match="dtype"):
        Concat(2).derive_output_specs(_concat_input(items_dtype))
