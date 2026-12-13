# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: ViT 骨干非方形输入回归（BUG-021）：patch 网格必须由实际输入尺寸推导。
"""ViT 骨干非方形输入回归（BUG-021）。

历史缺陷：``_TokensToGrid`` 用 ``int(sqrt(N))`` 猜网格边长，H≠W 时 reshape 崩溃，
或按错误的 h/w 静默重排 token（破坏空间结构）。修复后网格由 patch-embed 实际输出
``(H//p, W//p)`` 推导；不可整除尺寸在 forward 期抛带 hint 的 ``ConfigError``。
"""

import pytest

torch = pytest.importorskip("torch")

from dvisionix.errors import ConfigError
from dvisionix.models.backbones.vit import ViTBackbone


def _backbone(patch_size: int, depth: int = 1, embed_dim: int = 32) -> ViTBackbone:
    """构造小号 ViT 骨干（features_only=True，单尺度网格输出）。"""
    return ViTBackbone(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=4,
        patch_size=patch_size,
        features_only=True,
    )


@pytest.mark.parametrize(
    "hw,patch_size,grid",
    [
        ((64, 96), 16, (4, 6)),
        ((96, 64), 16, (6, 4)),
        ((48, 80), 16, (3, 5)),
        ((64, 96), 8, (8, 12)),
        ((60, 84), 4, (15, 21)),
    ],
)
def test_non_square_forward_shape(hw, patch_size, grid):
    """任意非方形输入 -> 特征图空间尺寸必须是 (H/p, W/p)。"""
    bb = _backbone(patch_size, depth=1)
    bb.eval()
    with torch.no_grad():
        out = bb(torch.randn(2, 3, *hw))
    assert isinstance(out, list) and len(out) == 1
    b, c, gh, gw = out[0].shape
    assert (b, c) == (2, 32)
    assert (gh, gw) == grid, f"输入 {hw} patch={patch_size} 期望网格 {grid}，实际 {(gh, gw)}"
    assert (gh, gw) == (hw[0] // patch_size, hw[1] // patch_size)


def test_non_square_token_order_matches_patch_grid():
    """非方形输入的空间结构不能被静默重排：网格 (i,j) 必须对应输入 patch (i,j)。

    用 depth=0（无 transformer block）+ 手工复算 conv / 正弦位置编码 / LayerNorm，
    断言 token -> 网格的重排与 patch 扫描顺序一致。
    """
    bb = _backbone(patch_size=16, depth=0)
    bb.eval()
    x = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        out = bb(x)[0]

    stage = bb.stages[0]
    conv = stage[0]
    pos = stage[1].pe
    layer_norm = next(m for m in stage if isinstance(m, torch.nn.LayerNorm))
    with torch.no_grad():
        feat = conv(x)  # (B, C, gh, gw)
        expected_tokens = (feat + pos(feat)).flatten(2).permute(0, 2, 1)  # (B, gh*gw, C)
        expected = layer_norm(expected_tokens).permute(0, 2, 1)
        expected = expected.reshape(2, 32, 64 // 16, 96 // 16)
    torch.testing.assert_close(out, expected)


def test_non_square_classification_path():
    """features_only=False（分类向量）同样支持非方形输入。"""
    bb = ViTBackbone(embed_dim=32, depth=1, num_heads=4, patch_size=16, features_only=False)
    bb.eval()
    with torch.no_grad():
        out = bb(torch.randn(2, 3, 48, 80))
    assert out.shape == (2, 32)


@pytest.mark.parametrize("hw", [(64, 100), (70, 96), (64, 64 + 4)])
def test_non_divisible_size_raises_config_error(hw):
    """H/W 不能被 patch_size 整除 -> 明确 ConfigError（不静默丢边界 patch）。"""
    bb = _backbone(patch_size=16)
    bb.eval()
    with pytest.raises(ConfigError) as excinfo:
        bb(torch.randn(1, 3, *hw))
    message = str(excinfo.value)
    assert "patch_size" in message
    assert "提示" in message  # ConfigError 自带 hint 格式


def test_square_output_unchanged():
    """方形输入回归：网格输出形状与既有契约一致。"""
    bb = _backbone(patch_size=4, depth=1, embed_dim=64)
    bb.eval()
    with torch.no_grad():
        out = bb(torch.randn(1, 3, 64, 64))
    assert isinstance(out, list) and len(out) == 1
    assert out[0].shape == (1, 64, 16, 16)


def test_patch_size_not_dividing_default_dryrun_size():
    """patch_size 不整除默认 dry-run 尺寸时仍可构建（内部 dry-run 尺寸自适应）。"""
    bb = _backbone(patch_size=12)
    bb.eval()
    with torch.no_grad():
        out = bb(torch.randn(2, 3, 48, 72))
    assert out[0].shape == (2, 32, 4, 6)
