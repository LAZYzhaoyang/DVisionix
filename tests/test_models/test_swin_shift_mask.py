# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-018 回归测试：Swin/SwinV2 shifted-window attention mask 与相对位置偏置。
"""BUG-018 回归测试：Swin/SwinV2 shifted-window 的 attention mask 与相对位置偏置。

修复前的根因：

1. ``WindowAttention`` 只有 ``q @ k^T * scale`` 的窗口注意力，**没有**每 head 的相对
   位置偏置（标准 Swin 的 ``relative_position_bias_table``）；
2. ``_SwinBlock``（Swin 骨干）与 ``SwinV2Block`` 做 cyclic shift 后直接按窗口注意力，
   **没有**构造/应用 shifted-window 的 region mask → 循环移位会把图像另一侧的 token
   卷进同一个窗口，这些 token 与移位后相邻的 token 可以互相 attend（跨边界信息泄漏，
   与标准 Swin 语义不同，权重/指标不可比）。

本文件锁定修复后的标准 Swin 语义（lite 语义见 ``WindowAttention`` docstring）：

1. mask 结构：``build_shift_window_mask`` 返回 ``(nW, L, L)`` bool，``True`` = **禁止**
   attend；同一 shifted window 内只有同一个「未移位 region」的位置对可见，对角线恒可见；
2. 行为：shift=2 的块里改动某个源 token，受影响的输出位置恰好是 mask 允许的集合
   （修复前会多出一批被循环移位卷入的位置）；
3. ``WindowAttention`` 含每 head 相对位置偏置参数（``normal(std=0.02)``）与缓存索引，
   输出对 token 的相对摆放敏感（关掉 RPB 后置换等变）；
4. 与测试内独立的「未移位窗口标签 + 显式 mask」参考实现数值对拍；
5. ``SwinV2Block`` 同样应用 mask，且 padding（非整除输入）不产生 NaN。
"""

import pytest
import torch
import torch.nn.functional as F

from dvisionix.models.backbones.swin import _SwinBlock
from dvisionix.models.layers import WindowAttention, window_partition
from dvisionix.models.layers import window_attention as wa
from dvisionix.models.layers.swinv2 import SwinV2Block

pytestmark = pytest.mark.unit

DIM = 16
NUM_HEADS = 2
WS = 4
SHIFT = 2
GRID = 8  # 2x2 个窗口，shift=2 时循环移位正好把对角象限卷进同一条带


# ---------------------------------------------------------------------------
# 独立参考实现（不依赖被测代码的 mask / 窗口 / RPB 逻辑）
# ---------------------------------------------------------------------------


def _region_ids(h, w, ws, shift):
    """未移位网格上的 region 标签（官方 Swin 的 3 段切片）。"""
    rid = torch.zeros((h, w), dtype=torch.long)
    cnt = 0
    h_slices = (
        range(0, h - ws),
        range(h - ws, h - shift),
        range(h - shift, h),
    )
    w_slices = (
        range(0, w - ws),
        range(w - ws, w - shift),
        range(w - shift, w),
    )
    for hs in h_slices:
        for ws_ in w_slices:
            rows = list(hs)
            cols = list(ws_)
            if rows and cols:
                rid[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = cnt
            cnt += 1
    return rid


def _expected_shift_mask(h, w, ws, shift):
    """独立构造 ``(nW, L, L)`` bool mask：同一 region 标签可见，跨 region 禁止。"""
    rid = _region_ids(h, w, ws, shift)
    labels = (
        rid.view(h // ws, ws, w // ws, ws).permute(0, 2, 1, 3).reshape(h // ws * (w // ws), ws * ws)
    )
    return labels[:, :, None] != labels[:, None, :]


def _reference_window_block(block, x):
    """独立的 Swin 块参考实现（显式 mask + 手工窗口划分 + 显式 RPB 索引）。

    只复用 ``block`` 的线性/LayerNorm 权重；窗口划分、region mask、相对位置偏置索引
    全部在本函数内独立实现，用于验证被测实现的语义。
    """
    b, c, h, w = x.shape
    ws = block.window_size
    shift = block.shift_size % ws
    z = x.permute(0, 2, 3, 1)  # (B, H, W, C)
    shortcut = z
    z = block.norm1(z)
    pad_h = (ws - h % ws) % ws
    pad_w = (ws - w % ws) % ws
    if pad_h or pad_w:
        z = F.pad(z, (0, 0, 0, pad_w, 0, pad_h))
    hp, wp = h + pad_h, w + pad_w
    nw = (hp // ws) * (wp // ws)
    if shift > 0:
        z = torch.roll(z, shifts=(-shift, -shift), dims=(1, 2))

    def _partition(t):
        return (
            t.view(b, hp // ws, ws, wp // ws, ws, t.shape[-1])
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b * nw, ws * ws, t.shape[-1])
        )

    zw = _partition(z)
    mask = _expected_shift_mask(hp, wp, ws, shift)  # (nW, L, L) True=禁止

    # 显式 RPB 索引（官方 Swin 的坐标构造方式，独立于被测 buffer）
    coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij"))
    coords_flat = torch.flatten(coords, 1)
    rel = coords_flat[:, :, None] - coords_flat[:, None, :]
    rel = rel.permute(1, 2, 0).contiguous()
    rel[:, :, 0] += ws - 1
    rel[:, :, 1] += ws - 1
    rel[:, :, 0] *= 2 * ws - 1
    rel_index = rel.sum(-1)  # (L, L)
    bias = block.attn.relative_position_bias_table[rel_index.reshape(-1)]
    bias = bias.view(ws * ws, ws * ws, block.attn.num_heads).permute(2, 0, 1)

    heads = block.attn.num_heads
    head_dim = c // heads
    qkv = block.attn.qkv(zw).reshape(b * nw, ws * ws, 3, heads, head_dim)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    logits = (q @ k.transpose(-2, -1)) * block.attn.scale + bias.unsqueeze(0)
    logits = logits.view(b, nw, heads, ws * ws, ws * ws)
    logits = logits.masked_fill(mask.view(1, nw, 1, ws * ws, ws * ws), float("-inf"))
    probs = logits.view(b * nw, heads, ws * ws, ws * ws).softmax(dim=-1)
    out = (probs @ v).permute(0, 2, 1, 3).reshape(b * nw, ws * ws, c)
    out = block.attn.proj(out)
    out = out.view(b, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, c)
    if shift > 0:
        out = torch.roll(out, shifts=(shift, shift), dims=(1, 2))
    if pad_h or pad_w:
        out = out[:, :h, :w, :]
    out = shortcut + out
    out = out + block.mlp(block.norm2(out))
    return out.permute(0, 3, 1, 2)


def _changed_positions(y1, y2, atol=1e-6):
    """逐位置比较块输出，返回 (H, W) bool：哪些输出位置发生了变化。"""
    diff = (y1 - y2).abs().amax(dim=1)[0]  # (H, W)
    return diff > atol


def _token_delta(dim):
    """逐通道不同的扰动；不能用逐通道常数（会被块内 LayerNorm 的零均值化消掉）。"""
    return torch.linspace(0.5, 1.5, dim)


def _make_block(cls, shift, grid=GRID):
    torch.manual_seed(0)
    if cls is _SwinBlock:
        block = _SwinBlock(dim=DIM, num_heads=NUM_HEADS, window_size=WS, shift_size=shift)
    else:
        block = cls(dim=DIM, num_heads=NUM_HEADS, window_size=WS, shift_size=shift)
    block.eval()
    return block


# ---------------------------------------------------------------------------
# 1. mask 结构
# ---------------------------------------------------------------------------


def test_shift_window_mask_structure_square():
    mask = wa.build_shift_window_mask(GRID, GRID, WS, SHIFT)

    assert mask.dtype == torch.bool
    assert mask.shape == (4, WS * WS, WS * WS)  # 2x2 个窗口
    assert torch.equal(mask, _expected_shift_mask(GRID, GRID, WS, SHIFT))
    # 对角线（self-attention）必须可见，避免整行 -inf → softmax NaN
    assert not torch.diagonal(mask, dim1=-2, dim2=-1).any()
    # 每行至少一个可见位置（标准 Swin mask 的可 softmax 前提）
    assert mask.all(dim=-1).logical_not().all()
    # 确实存在被屏蔽的交叉位置（不是恒 False 的空 mask）
    assert mask.any()
    # 具体到窗口 3（position 行/列均为 4..7）：region 边界把窗口切成 2x2 块
    window3 = mask[3].reshape(4, 4, 4, 4)  # (local_h, local_w, key_h, key_w)
    assert not window3[:2, :2, :2, :2].any()  # region(1,1) 内部可见
    assert window3[:2, :2, 2:, 2:].all()  # region(1,1) 与 region(2,2) 互相禁止
    assert window3[2:, 2:, :2, :2].all()


def test_shift_window_mask_structure_non_square():
    mask = wa.build_shift_window_mask(16, 8, WS, SHIFT)
    assert mask.shape == (2 * 2 * 2, WS * WS, WS * WS)
    assert torch.equal(mask, _expected_shift_mask(16, 8, WS, SHIFT))


@pytest.mark.parametrize("shift", [0, WS, WS + 1])
def test_shift_window_mask_requires_valid_shift(shift):
    """shift 必须严格落在 (0, window_size) 内；shift=0 应直接不传 mask。"""
    with pytest.raises(ValueError):
        wa.build_shift_window_mask(GRID, GRID, WS, shift)


# ---------------------------------------------------------------------------
# 2. WindowAttention 的相对位置偏置
# ---------------------------------------------------------------------------


def test_window_attention_has_relative_position_bias():
    torch.manual_seed(0)
    attn = WindowAttention(dim=DIM, num_heads=NUM_HEADS, window_size=WS)

    table = attn.relative_position_bias_table
    assert isinstance(table, torch.nn.Parameter)
    assert table.shape == ((2 * WS - 1) ** 2, NUM_HEADS)  # 每 head 独立偏置表
    # 官方初始化：normal_(std=0.02)
    assert abs(table.detach().mean().item()) < 0.01
    assert 0.01 < table.detach().std().item() < 0.03

    index = attn.relative_position_index
    assert index.shape == (WS * WS, WS * WS)
    assert index.dtype in (torch.int32, torch.int64)
    assert int(index.min()) >= 0
    assert int(index.max()) < (2 * WS - 1) ** 2
    # 相对位置索引缓存：同一对 token 的正反向索引不同（-1/+1 区分方向）
    assert int(index[1, 0]) != int(index[0, 1])


def _copy_attention_weights(src, dst):
    dst.load_state_dict(src.state_dict(), strict=False)


def test_window_attention_adaptive_sub_window_bias():
    """自适应窗口（输入小于配置 window_size）时按同一张表的中心子表查偏置。"""
    torch.manual_seed(0)
    attn = WindowAttention(dim=DIM, num_heads=NUM_HEADS, window_size=WS)
    x = torch.randn(1, 4, DIM)  # side=2 的窗口（骨干在深层小特征图上的 lite 行为）
    out = attn(x)
    assert out.shape == (1, 4, DIM)
    assert torch.isfinite(out).all()

    side = 2
    coords = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij"))
    coords_flat = torch.flatten(coords, 1)
    rel = coords_flat[:, :, None] - coords_flat[:, None, :]
    rel = rel.permute(1, 2, 0).contiguous()
    rel[:, :, 0] += WS - 1
    rel[:, :, 1] += WS - 1
    rel[:, :, 0] *= 2 * WS - 1
    index = rel.sum(-1)
    expected = (
        attn.relative_position_bias_table[index.reshape(-1)]
        .reshape(side * side, side * side, NUM_HEADS)
        .permute(2, 0, 1)
    )
    torch.testing.assert_close(attn._relative_position_bias(side * side), expected, rtol=0, atol=0)


def test_window_attention_output_depends_on_relative_positions():
    torch.manual_seed(0)
    attn = WindowAttention(dim=DIM, num_heads=NUM_HEADS, window_size=WS)
    x = torch.randn(1, WS * WS, DIM)
    perm = torch.randperm(WS * WS)

    y = attn(x)
    y_perm = attn(x[:, perm])
    # 有 RPB 时不再有「输入置换 → 输出同置换」的等变性
    assert not torch.allclose(y_perm, y[:, perm], atol=1e-6)

    # 关掉 RPB 后必须恢复置换等变（证明差异来自相对位置偏置本身）
    attn_nb = WindowAttention(
        dim=DIM, num_heads=NUM_HEADS, window_size=WS, use_relative_position_bias=False
    )
    _copy_attention_weights(attn, attn_nb)
    y_nb = attn_nb(x)
    y_nb_perm = attn_nb(x[:, perm])
    torch.testing.assert_close(y_nb_perm, y_nb[:, perm], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. WindowAttention 的 mask 语义（True = 禁止 attend）
# ---------------------------------------------------------------------------


def test_window_attention_applies_mask():
    torch.manual_seed(0)
    attn = WindowAttention(dim=DIM, num_heads=NUM_HEADS, window_size=WS)
    feature_map = torch.randn(1, GRID, GRID, DIM)
    mask = wa.build_shift_window_mask(GRID, GRID, WS, SHIFT)
    windows = window_partition(torch.roll(feature_map, (-SHIFT, -SHIFT), (1, 2)), WS)
    assert windows.shape == (4, WS * WS, DIM)

    out = attn(windows, mask)
    assert torch.equal(out, out)  # 无 NaN

    # 窗口 3 的 local 索引：0..3 = region(1,1)，8..11 = region(2,1) 等
    query = 0  # region(1,1)
    masked_key = 2 * WS + 2  # local (row 2, col 2) → region(2,2)，被窗口 3 的 mask 禁止
    allowed_key = 1  # local (row 0, col 1) → region(1,1)，可见
    assert bool(mask[3, query, masked_key])
    assert not bool(mask[3, query, allowed_key])

    modified_masked = windows.clone()
    modified_masked[3, masked_key] += 2.0
    assert torch.allclose(attn(modified_masked, mask)[3, query], out[3, query], atol=1e-6)
    # 对照：不传 mask 时同一改动会泄漏到 query（证明 mask 不是恒等装饰）
    out_nomask = attn(windows)
    assert not torch.allclose(attn(modified_masked)[3, query], out_nomask[3, query], atol=1e-6)

    modified_allowed = windows.clone()
    modified_allowed[3, allowed_key] += 2.0
    assert not torch.allclose(attn(modified_allowed, mask)[3, query], out[3, query], atol=1e-6)


def test_window_attention_without_mask_is_backward_compatible():
    torch.manual_seed(0)
    attn = WindowAttention(dim=DIM, num_heads=NUM_HEADS, window_size=WS)
    x = torch.randn(2, WS * WS, DIM)
    out = attn(x)  # 旧调用方式：单参数
    assert out.shape == x.shape
    torch.testing.assert_close(out, attn(x, None), rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 4. Swin 块：shifted-window 的跨边界泄漏被 mask 掉
# ---------------------------------------------------------------------------


def test_shifted_swin_block_masks_wrapped_leak():
    """shift=2 时：改动源 token (0,0)，只有 mask 允许的 {0,1}x{0,1} 输出会变化。

    预测（H=W=8, ws=4, shift=2）：源 token 在移位后的位置 p=(6,6)，它只被窗口 3
    中同 region(2,2) 的 query 看到（q ∈ {6,7}x{6,7}），反移位后对应输出位置
    q - shift ∈ {0,1}x{0,1}。修复前无 mask → 窗口 3 的所有 query（还包含被循环移位
    卷入的 q ∈ {4,5}x{4,5}，反移位后为 {6,7}x{6,7}）都会受影响。
    """
    block = _make_block(_SwinBlock, SHIFT)
    torch.manual_seed(1)
    x = torch.randn(1, DIM, GRID, GRID)
    x2 = x.clone()
    x2[0, :, 0, 0] += _token_delta(DIM)

    changed = _changed_positions(block(x), block(x2))
    expected = torch.zeros(GRID, GRID, dtype=torch.bool)
    expected[:2, :2] = True
    assert torch.equal(changed, expected)


def test_unshifted_swin_block_keeps_window_isolation():
    """shift=0 时注意力只在窗口内：改动 (0,0) 只影响左上 4x4 窗口。"""
    block = _make_block(_SwinBlock, 0)
    torch.manual_seed(1)
    x = torch.randn(1, DIM, GRID, GRID)
    x2 = x.clone()
    x2[0, :, 0, 0] += _token_delta(DIM)

    changed = _changed_positions(block(x), block(x2))
    expected = torch.zeros(GRID, GRID, dtype=torch.bool)
    expected[:WS, :WS] = True
    assert torch.equal(changed, expected)


def test_swin_block_passes_mask_only_when_shifted():
    """shift>0 时把 ``(nW, L, L)`` bool mask 传给注意力；shift=0 时传 None。"""
    for shift, expect_mask in ((0, False), (SHIFT, True)):
        block = _make_block(_SwinBlock, shift)
        recorded = {}
        handle = block.attn.register_forward_hook(
            lambda _m, args, kwargs: recorded.update(args=args, kwargs=kwargs)
        )
        block(torch.randn(1, DIM, GRID, GRID))
        handle.remove()
        (mask,) = (recorded["args"][1],) if len(recorded["args"]) > 1 else (None,)
        if expect_mask:
            assert isinstance(mask, torch.Tensor)
            assert mask.dtype == torch.bool
            assert mask.shape == (4, WS * WS, WS * WS)
        else:
            assert mask is None


def test_swin_block_matches_independent_unshifted_window_reference():
    block = _make_block(_SwinBlock, SHIFT)
    torch.manual_seed(2)
    x = torch.randn(2, DIM, GRID, GRID)
    torch.testing.assert_close(block(x), _reference_window_block(block, x), rtol=1e-5, atol=1e-6)


def test_shifted_swin_block_padded_input_is_nan_free():
    """非整除窗口（H=W=6 → pad 到 8）时仍走 mask 路径且不产生 NaN。"""
    block = _make_block(_SwinBlock, SHIFT)
    out = block(torch.randn(1, DIM, 6, 6))
    assert out.shape == (1, DIM, 6, 6)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 5. SwinV2 块：同样应用 shifted-window mask
# ---------------------------------------------------------------------------


def test_shifted_swinv2_block_masks_wrapped_leak():
    block = _make_block(SwinV2Block, SHIFT)
    torch.manual_seed(3)
    x = torch.randn(1, DIM, GRID, GRID)
    x2 = x.clone()
    x2[0, :, 0, 0] += _token_delta(DIM)

    y1 = block(x)
    y2 = block(x2)
    assert torch.isfinite(y1).all()
    changed = _changed_positions(y1, y2)
    expected = torch.zeros(GRID, GRID, dtype=torch.bool)
    expected[:2, :2] = True
    assert torch.equal(changed, expected)


def test_swinv2_block_passes_mask_only_when_shifted():
    for shift, expect_mask in ((0, False), (SHIFT, True)):
        block = _make_block(SwinV2Block, shift)
        recorded = {}
        # SwinV2Block 的注意力不是子模块（attn 是方法），用 forward hook 记录其输入 mask
        original = block.attn

        def wrapped(t, ws, attn_mask=None, _original=original, _recorded=recorded):
            _recorded["mask"] = attn_mask
            return _original(t, ws, attn_mask)

        block.attn = wrapped
        block(torch.randn(1, DIM, GRID, GRID))
        mask = recorded["mask"]
        if expect_mask:
            assert isinstance(mask, torch.Tensor)
            assert mask.dtype == torch.bool
            assert mask.shape == (4, WS * WS, WS * WS)
        else:
            assert mask is None


def test_shifted_swinv2_block_padded_input_is_nan_free():
    block = _make_block(SwinV2Block, SHIFT)
    out = block(torch.randn(1, DIM, 6, 6))
    assert out.shape == (1, DIM, 6, 6)
    assert torch.isfinite(out).all()
