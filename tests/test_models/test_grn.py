# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-017 回归测试：GRN 按 ConvNeXtV2 官方公式（identity + 加性 beta）。
"""BUG-017 回归测试：GRN（Global Response Normalization，ConvNeXtV2）公式。

官方 ConvNeXtV2 实现（``facebookresearch/ConvNeXt-V2``）：

    Gx = ||x||_2 over spatial dims            # (B, 1, ..., C)
    Nx = Gx / (Gx.mean(over channels) + eps)  # (B, 1, ..., C)
    out = x + gamma * (x * Nx) + beta         # gamma/beta 为 per-channel 参数，零初始化

修复前的根因：``out = x * (gamma * Nx + beta)`` —— 缺 identity 项、beta 是乘性而非加性；
且 gamma/beta 零初始化时支路输出恒 0 → 残差块（``ConvNeXtV2Block``）退化成恒等映射，
主干永远学不到东西。

本文件锁定修复后语义：零初始化恒等、与官方参考公式数值对拍（channels_last / NLC /
channels_first 三种布局）、gamma/beta 有有限梯度、``ConvNeXtV2Block`` 前向不退化。
"""

import pytest
import torch

from dvisionix.models.layers import GRN, ConvNeXtV2Block

pytestmark = pytest.mark.unit

EPS = 1e-6
DIM = 32


def _official_grn_channels_last(x, gamma, beta, eps=EPS):
    """官方 GRN 参考实现：x 为 channels_last 布局 (B, ..., C)。"""
    spatial_dims = tuple(range(1, x.dim() - 1))
    gx = x.norm(p=2, dim=spatial_dims, keepdim=True)  # (B, 1, ..., C)
    nx = gx / (gx.mean(dim=-1, keepdim=True) + eps)  # 按通道均值归一化
    return x + gamma * (x * nx) + beta


def _randomize_gamma_beta(grn, seed=7, scale=0.1):
    """把零初始化的 gamma/beta 改成非零随机值，用于与参考实现数值对拍。"""
    torch.manual_seed(seed)
    with torch.no_grad():
        grn.gamma.copy_(torch.randn_like(grn.gamma) * scale)
        grn.beta.copy_(torch.randn_like(grn.beta) * scale)


def test_grn_zero_init_is_identity_for_all_layouts():
    """gamma=beta=0（默认初始化）时 GRN 必须是恒等映射（官方 ConvNeXtV2 语义）。"""
    torch.manual_seed(0)
    cases = [
        ((2, DIM, 8, 8), True),  # channels_first (B, C, H, W)
        ((2, 8, 8, DIM), False),  # channels_last (B, H, W, C)
        ((2, 64, DIM), False),  # token 布局 (B, N, C)，ConvNeXtV2Block 实际用它
    ]
    for shape, channels_first in cases:
        grn = GRN(dim=DIM, channels_first=channels_first)
        assert grn.gamma.abs().max() == 0 and grn.beta.abs().max() == 0
        x = torch.randn(*shape)
        out = grn(x)
        assert out.shape == x.shape
        torch.testing.assert_close(out, x, rtol=0.0, atol=0.0)


def test_grn_matches_official_formula():
    """与官方参考公式数值对拍：out = x + gamma * (x * Nx) + beta。"""
    torch.manual_seed(0)

    # channels_last (B, H, W, C) 与 token 布局 (B, N, C)
    for shape in ((2, 8, 8, DIM), (2, 64, DIM)):
        grn = GRN(dim=DIM)
        _randomize_gamma_beta(grn)
        x = torch.randn(*shape)
        expected = _official_grn_channels_last(x, grn.gamma, grn.beta)
        torch.testing.assert_close(grn(x), expected, rtol=1e-6, atol=1e-6)

    # channels_first (B, C, H, W)：转成 channels_last 后与参考公式一致
    grn = GRN(dim=DIM, channels_first=True)
    _randomize_gamma_beta(grn)
    x = torch.randn(2, DIM, 8, 8)
    expected = _official_grn_channels_last(x.permute(0, 2, 3, 1), grn.gamma, grn.beta).permute(
        0, 3, 1, 2
    )
    torch.testing.assert_close(grn(x), expected, rtol=1e-6, atol=1e-6)


def test_grn_gamma_beta_have_finite_gradients():
    """gamma / beta 是参与训练的门控参数：前向+反向都必须是有限值。"""
    torch.manual_seed(0)
    grn = GRN(dim=DIM, channels_first=True)
    x = torch.randn(2, DIM, 8, 8, requires_grad=True)
    out = grn(x)
    out.pow(2).mean().backward()

    for name, param in (("gamma", grn.gamma), ("beta", grn.beta)):
        assert param.grad is not None, f"{name} 没有梯度"
        assert torch.isfinite(param.grad).all(), f"{name} 梯度非有限"
        assert param.grad.abs().sum() > 0, f"{name} 梯度恒为 0（门控未生效）"
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_convnextv2_block_does_not_degenerate_at_zero_grn():
    """零初始化 GRN 是恒等 → ConvNeXtV2Block 必须保留支路贡献，不能退化成 out == x。"""
    torch.manual_seed(0)
    block = ConvNeXtV2Block(dim=DIM, drop_path=0.0).eval()
    assert block.grn.gamma.abs().max() == 0 and block.grn.beta.abs().max() == 0
    x = torch.randn(2, DIM, 8, 8)
    with torch.no_grad():
        out = block(x)
    assert out.shape == x.shape
    # 旧实现 GRN 输出恒 0 → 支路为 0 → 残差块输出恰好等于输入（学习信号被掐断）
    diff = out - x
    assert torch.isfinite(diff).all()
    assert diff.abs().max() > 1e-6, "ConvNeXtV2Block 在零初始化 GRN 下退化成恒等映射"
