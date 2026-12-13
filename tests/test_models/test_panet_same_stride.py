# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: PANet 相邻同 stride 层回归（BUG-022）：自底向上路径按实际 shape 自适应。
"""PANet 相邻同 stride 层回归（BUG-022）。

历史缺陷：自底向上路径一律用 stride-2 卷积下采样，相邻特征层 stride 相同
（如每 block 一个 stage 的骨干、按 out_indices 选相邻层）时尺寸不匹配 →
相加崩溃（或静默错误）。修复后按输入特征 shape 计算相邻层比例：
比例 2 -> stride-2 卷积；比例 1 -> 跳过卷积直连；其它比例 -> 最近邻插值对齐。
"""

import pytest

torch = pytest.importorskip("torch")

from dvisionix.errors import ConfigError
from dvisionix.models import build_neck


def _feats(channels, sizes):
    return [torch.randn(1, c, h, w) for c, (h, w) in zip(channels, sizes)]


def test_panet_same_stride_levels_forward():
    """相邻同 stride（8x8, 8x8, 4x4）：不崩、形状/通道正确。"""
    panet = build_neck({"type": "panet", "in_channels": [16, 16, 32], "out_channels": 16})
    feats = _feats([16, 16, 32], [(8, 8), (8, 8), (4, 4)])
    out = panet(feats)
    assert len(out) == 3
    assert [tuple(o.shape) for o in out] == [(1, 16, 8, 8), (1, 16, 8, 8), (1, 16, 4, 4)]


def test_panet_same_stride_output_matches_fpn():
    """同 stride 输入下输出 shape 与同配置 FPN 对齐（DoD）。"""
    in_channels = [16, 16, 32, 32]
    sizes = [(16, 16), (16, 16), (8, 8), (4, 4)]
    feats = _feats(in_channels, sizes)
    panet = build_neck({"type": "panet", "in_channels": in_channels, "out_channels": 8})
    fpn = build_neck({"type": "fpn", "in_channels": in_channels, "out_channels": 8})
    panet_out, fpn_out = panet(feats), fpn(feats)
    assert len(panet_out) == len(fpn_out) == 4
    assert [tuple(o.shape) for o in panet_out] == [tuple(o.shape) for o in fpn_out]
    assert [tuple(o.shape) for o in panet_out] == [
        (1, 8, 16, 16),
        (1, 8, 16, 16),
        (1, 8, 8, 8),
        (1, 8, 4, 4),
    ]


def test_panet_same_stride_direct_add():
    """比例 1 时跳过下采样卷积、直接相加（不引入额外 reshape/卷积）。"""
    panet = build_neck({"type": "panet", "in_channels": [8, 8], "out_channels": 8})
    panet.eval()
    feats = _feats([8, 8], [(6, 6), (6, 6)])
    with torch.no_grad():
        out = panet(feats)
        laterals = [conv(x) for conv, x in zip(panet.lateral_convs, feats)]
        fused0 = laterals[0] + laterals[1]  # 同尺寸 top-down 融合
        expected = panet.fpn_convs[0](fused0)
        # level 1: top-down lateral + 直连 level0（比例 1 跳过 downsample conv）
        level0 = panet.fpn_convs[1](laterals[1])
        expected1 = level0 + expected
    torch.testing.assert_close(out[0], expected)
    torch.testing.assert_close(out[1], expected1)


def test_panet_normal_2x_ratio_regression():
    """正常 stride 翻倍（2x 比例）回归：输出与 FPN 对齐且逐层尺寸正确。"""
    panet = build_neck({"type": "panet", "in_channels": [16, 32, 64], "out_channels": 32})
    feats = _feats([16, 32, 64], [(64, 64), (32, 32), (16, 16)])
    out = panet(feats)
    assert [tuple(o.shape) for o in out] == [
        (1, 32, 64, 64),
        (1, 32, 32, 32),
        (1, 32, 16, 16),
    ]


def test_panet_non_power_of_two_ratio_interpolates():
    """比例既非 1 也非 2（如 8x8 -> 3x3）：最近邻插值对齐后融合，不崩。"""
    panet = build_neck({"type": "panet", "in_channels": [16, 16, 16], "out_channels": 16})
    feats = _feats([16, 16, 16], [(8, 8), (3, 3), (2, 2)])
    out = panet(feats)
    assert [tuple(o.shape) for o in out] == [(1, 16, 8, 8), (1, 16, 3, 3), (1, 16, 2, 2)]


def test_panet_extra_outs_with_same_stride():
    """num_outs > 输入层数：额外层仍用原有 stride-2 卷积下采样。"""
    panet = build_neck(
        {"type": "panet", "in_channels": [16, 16], "out_channels": 16, "num_outs": 3}
    )
    feats = _feats([16, 16], [(8, 8), (8, 8)])
    out = panet(feats)
    assert len(out) == 3
    assert [tuple(o.shape) for o in out] == [(1, 16, 8, 8), (1, 16, 8, 8), (1, 16, 4, 4)]


def test_panet_rejects_layer_count_mismatch():
    """输入层数与 in_channels 不一致 -> ConfigError（不得静默丢层/少输出）。"""
    panet = build_neck({"type": "panet", "in_channels": [16, 32, 64], "out_channels": 16})
    with pytest.raises(ConfigError, match="3"):
        panet(_feats([16, 32], [(8, 8), (4, 4)]))


def test_panet_rejects_channel_mismatch():
    """输入通道与 in_channels 不一致 -> ConfigError（不让下游卷积抛裸 RuntimeError）。"""
    panet = build_neck({"type": "panet", "in_channels": [16, 32], "out_channels": 16})
    with pytest.raises(ConfigError):
        panet(_feats([16, 99], [(8, 8), (4, 4)]))
