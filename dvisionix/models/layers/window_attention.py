# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: Swin 窗口注意力：WindowAttention（相对位置偏置 + shift mask）+ 窗口划分/还原工具。
"""Swin 窗口注意力：WindowAttention（相对位置偏置 + shift mask）+ 窗口划分/还原工具。

与官方 Swin（Liu et al. 2021, ICCV）一致的部分：

- 每 head 独立的相对位置偏置表 ``(2*ws-1)^2``，按官方 ``normal_(std=0.02)`` 初始化；
  ``relative_position_index`` 作为非持久 buffer 缓存，避免每次前向重建坐标；
- shifted-window 的 region mask：``build_shift_window_mask`` 在**未移位**网格上按官方
  3 段切片打 region 标签再窗口划分，同一窗口内跨 region 的位置对被禁止 attend，
  从而屏蔽 cyclic shift 卷进来的跨边界/跨窗口信息（标准 Swin SW-MSA 语义）。

lite/compact 语义（与官方 / timm 的差异，`BUG-018` DoD 允许）：``SwinBackbone`` 使用
4x4 patch embed + 逐 stage PatchMerging 的轻量堆叠，并支持输入小于 window_size 时按实际
边长自适应；因此权重不能与官方 Swin 预训练权重直接互导，但单块窗口注意力的 RPB/mask
语义与官方一致。

mask 语义统一为：``(nW, ws*ws, ws*ws)`` 或可广播的 ``(ws*ws, ws*ws)`` **bool** 张量，
``True`` = **禁止** attend（与 ``nn.MultiheadAttention.attn_mask`` 一致），内部等价于加性
``-inf``。调用方必须保证每行至少一个可见位置：``build_shift_window_mask`` 产出的 mask
对角线恒可见（self-attention 不整行屏蔽，softmax 不会产生 NaN）。
"""

from typing import Optional

import torch
import torch.nn as nn

from ...registry import LAYERS


def build_shift_window_mask(
    H: int,
    W: int,
    window_size: int,
    shift_size: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """构造 shifted-window 的 region 注意力 mask（标准 Swin SW-MSA 语义）。

    在**未移位**的 (H, W) 网格上按官方 3 段切片 ``[0:-ws] / [-ws:-shift] / [-shift:]``
    给每个位置打 region 标签，再按窗口划分；同一窗口内标签不同的位置对视为
    「被循环移位卷到一起、原始空间上不相邻」，必须屏蔽。

    Args:
        H: 特征图高，必须是 ``window_size`` 的整数倍（调用方先 pad）。
        W: 特征图宽，必须是 ``window_size`` 的整数倍（调用方先 pad）。
        window_size: 窗口边长 ``ws``。
        shift_size: 循环移位长度 ``shift``，要求 ``0 < shift < window_size``
            （shift=0 表示不 shift，调用方应直接不传 mask）。
        device: 生成 mask 的设备。

    Returns:
        ``(nW, ws*ws, ws*ws)`` bool 张量，``True`` = **禁止** attend。
        对角线恒为 ``False``，每行至少一个可见位置。

    Raises:
        ValueError: shift 不在 ``(0, window_size)`` 内，或 H/W 不是窗口整数倍。
    """
    ws = int(window_size)
    shift = int(shift_size)
    if not 0 < shift < ws:
        raise ValueError(
            f"build_shift_window_mask 要求 0 < shift_size < window_size，"
            f"实际 shift_size={shift}, window_size={ws}；shift=0 时不应传 mask。"
        )
    if ws <= 0 or H % ws != 0 or W % ws != 0:
        raise ValueError(
            f"build_shift_window_mask 要求窗口边长整除特征图，"
            f"实际 H={H}, W={W}, window_size={ws}；请先 pad 到窗口整数倍。"
        )

    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (
        slice(0, H - ws),
        slice(H - ws, H - shift),
        slice(H - shift, None),
    )
    w_slices = (
        slice(0, W - ws),
        slice(W - ws, W - shift),
        slice(W - shift, None),
    )
    count = 0
    for h_slice in h_slices:
        for w_slice in w_slices:
            img_mask[:, h_slice, w_slice, :] = count
            count += 1

    labels = window_partition(img_mask, ws).squeeze(-1)  # (nW, L)
    # True = 不同 region = 禁止 attend；对角线恒 False（self 可见）。
    return labels.unsqueeze(1) != labels.unsqueeze(2)


def apply_window_attn_mask(
    attn: torch.Tensor, attn_mask: torch.Tensor, num_heads: int
) -> torch.Tensor:
    """把窗口 mask 以加性 ``-inf`` 方式应用到注意力 logits ``(B*nW, H, L, L)``。

    Args:
        attn: ``(B*nW, num_heads, L, L)`` 的注意力 logits（已乘 scale、已加 RPB）。
        attn_mask: ``(nW, L, L)`` 或 ``(L, L)`` 的 **bool** mask，``True`` = 禁止 attend。
        num_heads: 注意力头数（用于 reshape 校验）。

    Returns:
        同形状 logits；被禁止的位置为 ``-inf``（softmax 后为 0）。

    Raises:
        TypeError: mask 不是 bool 张量。
        ValueError: mask 形状/窗口数与 logits 不匹配。
    """
    if attn_mask.dtype != torch.bool:
        raise TypeError(
            f"attn_mask 必须是 bool 张量（True = 禁止 attend），实际 dtype={attn_mask.dtype}"
        )
    if attn_mask.dim() == 2:
        attn_mask = attn_mask.unsqueeze(0)
    if attn_mask.dim() != 3:
        raise ValueError(f"attn_mask 形状应为 (nW, L, L) 或 (L, L)，实际 {tuple(attn_mask.shape)}")
    batch_windows, heads, n_token, n_key = attn.shape
    if heads != num_heads or n_token != attn_mask.shape[-2] or n_key != attn_mask.shape[-1]:
        raise ValueError(
            f"attn_mask 形状 {tuple(attn_mask.shape)} 与注意力 logits "
            f"{tuple(attn.shape)} 不匹配（num_heads={num_heads}）"
        )
    num_windows = attn_mask.shape[0]
    if batch_windows % num_windows != 0:
        raise ValueError(
            f"注意力批维 B*nW={batch_windows} 不能被窗口数 nW={num_windows} 整除；"
            f"mask 与输入不匹配。"
        )
    logits = attn.view(batch_windows // num_windows, num_windows, heads, n_token, n_key)
    logits = logits.masked_fill(attn_mask.view(1, num_windows, 1, n_token, n_key), float("-inf"))
    return logits.view(batch_windows, heads, n_token, n_key)


@LAYERS.register()
@LAYERS.register(name="window_attention")
class WindowAttention(nn.Module):
    """窗口多头注意力（Swin 家族共享）。输入 (B, N, C)（N = 窗口内 token 数）。

    在 ``q @ k^T * scale`` 之上加每 head 的相对位置偏置（``relative_position_bias_table``，
    官方 ``normal_(std=0.02)`` 初始化、索引由 ``relative_position_index`` buffer 缓存），
    并可选应用 shifted-window 的 region mask（``True`` = 禁止 attend，见模块 docstring）。

    Args:
        dim: 输入通道数。
        num_heads: 注意力头数（要求 ``dim % num_heads == 0``）。
        window_size: 窗口边长 ``ws``；相对位置偏置表大小为 ``(2*ws-1)^2 x num_heads``。
            输入 token 数小于 ``ws*ws`` 时（自适应 lite 窗口）按同一张表的中心子表查表。
        use_relative_position_bias: 是否加相对位置偏置（默认 True，标准 Swin 语义；
            置 False 仅用于消融/对拍，此时注意力的 token 置换等变性恢复）。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        use_relative_position_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = int(window_size)
        self.use_relative_position_bias = bool(use_relative_position_bias)
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        # 相对位置偏置：每 head 独立一张 (2*ws-1)^2 的表，官方 normal_(std=0.02) 初始化。
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.window_size - 1) ** 2, num_heads)
        )
        nn.init.normal_(self.relative_position_bias_table, std=0.02)
        relative_position_index = self._build_relative_position_index(self.window_size)
        # 非持久 buffer：不进 state_dict（坐标可由 window_size 在构造期确定），随模型搬运设备。
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)

    def _build_relative_position_index(self, side: int) -> torch.Tensor:
        """按构造期 ``window_size`` 的表宽编码，生成 ``side x side`` 窗口的相对位置索引。

        编码沿用官方布局 ``idx = (dh + ws - 1) * (2*ws - 1) + (dw + ws - 1)``；当实际
        窗口 ``side < ws``（输入小于配置窗口的自适应 lite 语义）时取同一张表的中心子表，
        相对偏移的权重定义与全尺寸窗口一致。
        """
        device = self.relative_position_bias_table.device
        coords_h = torch.arange(side, device=device)
        coords_w = torch.arange(side, device=device)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, side, side)
        coords_flat = torch.flatten(coords, 1)  # (2, side*side)
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (N, N, 2)
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        return relative_coords.sum(-1)  # (N, N)

    def _relative_position_bias(self, n_token: int) -> torch.Tensor:
        """(num_heads, N, N) 的每 head 相对位置偏置（支持自适应窗口的子表查表）。"""
        side = int(round(n_token**0.5))
        if side * side != n_token:
            raise ValueError(f"窗口 token 数 N={n_token} 必须是完全平方数（窗口为正方形）")
        if side == self.window_size:
            index = self.relative_position_index
        else:
            # 自适应窗口（输入小于配置 window_size 的 lite 场景）：查同一张表的中心子表
            index = self._build_relative_position_index(side)
        bias = self.relative_position_bias_table[index.reshape(-1)]
        return bias.reshape(n_token, n_token, self.num_heads).permute(2, 0, 1)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """窗口注意力前向：x (B*num_windows, L, C) -> 同形状输出。

        Args:
            x: 窗口内 token 特征 ``(B*nW, L, C)``。
            attn_mask: 可选 shifted-window region mask，``(nW, L, L)`` 或 ``(L, L)`` 的
                bool 张量，``True`` = 禁止 attend；``None``（默认）表示普通窗口注意力
                （shift=0 的 W-MSA）。语义见模块 docstring。
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.use_relative_position_bias:
            attn = attn + self._relative_position_bias(N).unsqueeze(0)
        if attn_mask is not None:
            attn = apply_window_attn_mask(attn, attn_mask, self.num_heads)
        attn = attn.softmax(dim=-1)
        out = attn @ v  # (B, H, N, hd)
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(out)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """(B, H, W, C) -> (B*nW, ws*ws, C)。"""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, C)
    return x


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """(B*nW, ws*ws, C) -> (B, H, W, C)。"""
    B = int(windows.shape[0] // (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)
    return x


__all__ = [
    "WindowAttention",
    "apply_window_attn_mask",
    "build_shift_window_mask",
    "window_partition",
    "window_reverse",
]
