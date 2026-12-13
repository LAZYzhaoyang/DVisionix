# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-016 回归测试：多尺度可变形注意力对 (level, point) 做联合 softmax。
"""BUG-016 回归测试：``MultiScaleDeformableAttention(V2)`` 的注意力权重归一化口径。

修复前的根因：``weights.softmax(dim=3).softmax(dim=4)`` 对 level 与 point **分别**
softmax → 每个 query/head 的权重总和为 ``num_levels``（而不是 1），注意力输出被放大、
采样尺度错误。标准 Deformable DETR 语义是 ``(level × point)`` 联合 softmax，权重总和=1。

本文件两层回归：

1. ``_normalize_weights`` helper 直接测 + forward 内 capture：权重在 ``(level, point)``
   联合维上逐 query/head 求和为 1，且 forward 确实走该归一化；
2. 与测试内独立的「官方联合 softmax 参考实现」在同一固定输入/参数下数值对拍
   （``assert_close`` 1e-6）；修复前的双 softmax 实现必然对不上。

两个类（V1 / V2）都覆盖。
"""

import pytest
import torch
import torch.nn.functional as F

from dvisionix.models.layers import (
    MultiScaleDeformableAttention,
    MultiScaleDeformableAttentionV2,
)

pytestmark = pytest.mark.unit

B, N, C = 2, 7, 16
NUM_HEADS, NUM_LEVELS, NUM_POINTS = 4, 3, 4
FEATURE_SHAPES = ((16, 16), (8, 8), (4, 4))
CLASSES = [MultiScaleDeformableAttention, MultiScaleDeformableAttentionV2]


def _make_attention(cls):
    """固定随机种子构造注意力层（eval：关闭 dropout，保证数值可对拍）。"""
    torch.manual_seed(0)
    attn = cls(
        embed_dim=C,
        num_heads=NUM_HEADS,
        num_levels=NUM_LEVELS,
        num_points=NUM_POINTS,
        dropout=0.0,
    )
    return attn.eval()


def _inputs(seed=1):
    """固定随机种子构造 query / 多尺度 value / 归一化参考点。"""
    torch.manual_seed(seed)
    query = torch.randn(B, N, C)
    value_list = [torch.randn(B, C, h, w) for h, w in FEATURE_SHAPES]
    reference_points = torch.rand(B, N, 2)
    return query, value_list, reference_points


def _official_reference_forward(attn, query, value_list, reference_points):
    """标准 Deformable DETR 语义的参考实现：只把归一化换成 (level, point) 联合 softmax。

    其余采样/聚合逻辑与被测模块逐行对应，用于数值对拍（不 import 被测 forward）。
    """
    b, n, c = query.shape
    levels = len(value_list)
    heads, points = attn.num_heads, attn.num_points

    offset = attn.sampling_offsets(query).reshape(b, n, heads, levels, points, 2)
    ref = reference_points.unsqueeze(2).unsqueeze(3).unsqueeze(4)
    if hasattr(attn, "level_offset"):
        # V2：分层参考点 + 按层空间尺寸归一采样偏移
        ref = ref + attn.level_offset.view(1, 1, 1, levels, 1, 2)
        scales = torch.zeros(levels, 2, device=query.device)
        for lvl in range(levels):
            height, width = value_list[lvl].shape[-2:]
            scales[lvl] = torch.tensor([2.0 / width, 2.0 / height], device=query.device)
        offset = offset * scales.view(1, 1, 1, levels, 1, 2)
    else:
        offset = offset * 0.1
    sample_locations = ref + offset

    # 关键差异：官方对 (level, point) 联合 softmax（权重总和=1）
    weights = attn.attention_weights(query).reshape(b, n, heads, levels * points)
    weights = weights.softmax(dim=-1).reshape(b, n, heads, levels, points)

    values = [attn.value_proj(v.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) for v in value_list]
    sampled_list = []
    for lvl in range(levels):
        grid = sample_locations[:, :, :, lvl]
        grid = grid.permute(0, 2, 1, 3, 4).reshape(b * heads, n, points, 2)
        vals = F.grid_sample(
            values[lvl].repeat_interleave(heads, dim=0),
            grid * 2.0 - 1.0,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled_list.append(vals.reshape(b, heads, c, n, points))
    sampled = torch.stack(sampled_list, dim=4)  # (B, H, C, N, L, P)
    w = weights.permute(0, 2, 1, 3, 4).unsqueeze(2)
    out = (sampled * w).sum(dim=(4, 5)).mean(dim=1).permute(0, 2, 1)
    return attn.dropout(attn.output_proj(out))


@pytest.mark.parametrize("cls", CLASSES, ids=["v1", "v2"])
def test_forward_matches_official_joint_softmax_reference(cls):
    """与独立参考实现数值对拍（修复前双 softmax → 输出放大约 num_levels 倍，必然失败）。"""
    attn = _make_attention(cls)
    query, value_list, reference_points = _inputs()
    with torch.no_grad():
        actual = attn(query, value_list, reference_points)
        expected = _official_reference_forward(attn, query, value_list, reference_points)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("cls", CLASSES, ids=["v1", "v2"])
def test_normalize_weights_sums_to_one_over_level_and_point(cls, monkeypatch):
    """``_normalize_weights`` 对 (level, point) 联合归一化：每 query/head 权重和=1。"""
    attn = _make_attention(cls)
    query, value_list, reference_points = _inputs()

    raw = attn.attention_weights(query).reshape(B, N, NUM_HEADS, NUM_LEVELS, NUM_POINTS)
    normalized = attn._normalize_weights(raw)
    assert normalized.shape == raw.shape == (B, N, NUM_HEADS, NUM_LEVELS, NUM_POINTS)
    ones = torch.ones(B, N, NUM_HEADS)
    torch.testing.assert_close(normalized.sum(dim=(3, 4)), ones, rtol=0.0, atol=1e-6)
    # 权重非负（softmax 输出）
    assert (normalized >= 0).all()

    # forward 内部确实用同一联合归一化（而不是只改 helper、forward 仍双 softmax）
    captured = {}
    original = attn._normalize_weights

    def spy(weights):
        result = original(weights)
        captured["weights"] = result.detach()
        return result

    monkeypatch.setattr(attn, "_normalize_weights", spy)
    with torch.no_grad():
        attn(query, value_list, reference_points)
    assert "weights" in captured, "forward 未经过 _normalize_weights（仍为两次独立 softmax）"
    torch.testing.assert_close(captured["weights"].sum(dim=(3, 4)), ones, rtol=0.0, atol=1e-6)
