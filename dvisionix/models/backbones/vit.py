# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: ViT 骨干网络（patch embed + Transformer encoder，单尺度输出）。
"""ViT 骨干网络（patch embed + Transformer encoder，单尺度输出）。"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ...errors import ConfigError
from ...registry import BACKBONES
from ..layers import PositionEmbeddingSine
from .feature import FeatureBackboneBase


@BACKBONES.register()
@BACKBONES.register(name="vit_backbone")
class ViTBackbone(FeatureBackboneBase):
    """ViT 骨干：patch embed（p x p stride p）-> Transformer encoder -> LayerNorm -> 网格特征。

    features_only=True 输出单尺度 (B, embed_dim, H/p, W/p)；正弦位置编码支持任意输入尺寸。
    单尺度输出配合 FPN/PANet 或单尺度检测/分割头即插即用。

    patch 网格由实际输入尺寸推导：``(H // p, W // p)``，因此支持任意非方形输入
    （`BUG-021`）。H 或 W 不能被 ``patch_size`` 整除时无法确定完整 patch 网格，
    ``forward`` 抛 :class:`ConfigError`（提示 pad 到整数倍），不再用 ``int(sqrt(N))``
    猜网格导致 reshape 崩溃或静默重排 token。
    """

    def __init__(
        self,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        patch_size: int = 4,
        mlp_ratio: float = 4.0,
        in_channels: int = 3,
        features_only: bool = False,
        out_indices: Optional[Sequence[int]] = None,
        drop_path_rate: float = 0.0,
    ):
        if int(patch_size) < 1:
            raise ValueError(f"patch_size 必须为正整数，当前为 {patch_size!r}")
        patch = int(patch_size)
        stages: List[nn.Module] = []
        blocks = [
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=drop_path_rate if drop_path_rate < 0.1 else 0.0,
                batch_first=True,
            )
            for _ in range(depth)
        ]
        stage = _ViTStage(
            nn.Conv2d(
                in_channels,
                embed_dim,
                kernel_size=patch,
                stride=patch,
            ),
            _AddPosEmbed(embed_dim),
            _PatchTokens(embed_dim),
            *blocks,
            nn.LayerNorm(embed_dim),
            _TokensToGrid(embed_dim),
            patch_size=patch,
        )
        stages.append(stage)
        # 基类用 input_size 做 dry-run 推导 out_channels / out_strides（`DR-MODEL-06`）；
        # 取 patch_size 的整数倍，保证任意 patch_size 都能构建（forward 的真实尺寸另校验）。
        dryrun_size = patch * max(1, 32 // patch)
        super().__init__(
            stages,
            in_channels=in_channels,
            input_size=dryrun_size,
            features_only=features_only,
            out_indices=out_indices,
        )
        self.patch_size = patch


class _ViTStage(nn.Sequential):
    """ViT 单 stage：conv patch embed -> ... -> token 序列 -> 网格特征。

    继承 ``nn.Sequential`` 以保证子模块命名（``stages.0.0.weight`` 等）与历史
    checkpoint 完全兼容；仅覆写 ``forward`` 把实际 patch 网格 ``(gh, gw)`` 透传给
    ``_TokensToGrid``（`BUG-021`）。
    """

    def __init__(self, *modules: nn.Module, patch_size: int):
        super().__init__(*modules)
        self.patch_size = int(patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, embed_dim, H/p, W/p)；不可整除尺寸抛 ConfigError。"""
        if x.dim() != 4:
            raise ValueError(f"ViT stage 需要 4D 输入 (B, C, H, W)，实际 {x.dim()}D")
        height, width = int(x.shape[-2]), int(x.shape[-1])
        patch = self.patch_size
        if height % patch != 0 or width % patch != 0:
            raise ConfigError(
                f"ViT 输入尺寸 {height}x{width} 不能被 patch_size={patch} 整除，"
                "无法确定完整的 patch 网格",
                hint=(
                    "把输入 H/W pad 到 patch_size 的整数倍（如 Right/BottomPad 到 "
                    f"{((height + patch - 1) // patch) * patch}x"
                    f"{((width + patch - 1) // patch) * patch}），"
                    "或改用能整除输入尺寸的 patch_size"
                ),
            )
        grid_size: Tuple[int, int] = (height // patch, width // patch)
        out = None
        last = len(self) - 1
        for idx, module in enumerate(self):
            if out is None:
                out = module(x)  # patch-embed conv：stride == kernel == patch_size
            elif idx == last:
                out = module(out, grid_size=grid_size)
            else:
                out = module(out)
        return out


class _AddPosEmbed(nn.Module):
    """在 4D 特征图上叠加正弦位置编码（支持任意输入尺寸）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.pe = PositionEmbeddingSine(dim // 2, normalize=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在 4D 特征图上叠加正弦位置编码。"""
        return x + self.pe(x)


class _PatchTokens(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, HW, C) 的 token 序列。"""
        return x.flatten(2).permute(0, 2, 1)  # (B, HW, C)


class _TokensToGrid(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, grid_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """(B, N, C) token 序列 -> (B, C, gh, gw) 特征图。

        ``grid_size`` 必须是 patch-embed 实际输出网格 ``(H/p, W/p)``；缺省时仅接受
        完全平方数 token 数并按方形处理（兼容历史手工调用，不用于骨干前向）。
        """
        B, N, C = x.shape
        if grid_size is None:
            side = int(N**0.5)
            if side * side != N:
                raise ConfigError(
                    f"token 数 {N} 不是完全平方数，无法推断方形网格",
                    hint="骨干前向会按实际 patch 网格传入 grid_size；请勿手工调用 _TokensToGrid",
                )
            h = w = side
        else:
            h, w = int(grid_size[0]), int(grid_size[1])
            if h * w != N:
                raise ConfigError(
                    f"grid_size={grid_size} 与 token 数 {N} 不一致（{h}*{w}!={N}）",
                    hint="grid_size 必须等于 (H//patch_size, W//patch_size)",
                )
        return x.permute(0, 2, 1).reshape(B, C, h, w)


__all__ = ["ViTBackbone"]
