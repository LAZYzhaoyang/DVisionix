# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: Mask2Former 分割头（mask attention 解码器 + FPN 像素解码器，compact）。
"""Mask2Former 分割头（mask attention 解码器 + FPN 像素解码器，compact）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....registry import HEADS, NECKS
from ...base import BaseModel
from ...postprocess import maskformer_decode, maskformer_semantic_probs


@HEADS.register()
@HEADS.register(name="mask2former_head")
class Mask2FormerHead(BaseModel):
    """Mask2Former-lite：FPN 像素解码器 + mask attention transformer 解码器。

    与 MaskFormerHead 的区别：
    - 解码器交叉注意力受**上一轮预测掩码**约束（mask attention），逐层细化掩码；
    - 每层都预测类别与掩码（iterative refinement），输出取最后一层；
    - **全部多尺度层都参与前向**：PixelDecoder 的每层输出既拼进交叉注意力的
      memory，也各自预测掩码后上采样到最细分辨率融合（`BUG-024`）。只取最细层
      会让其余层成为无梯度的死参数，DDP 默认 `find_unused_parameters=False` 时
      第二个迭代报 unused parameters 中断。
    - mask attention 对「预测掩码全为背景」的 query 回退为无 mask 注意力，避免整行
      `-inf` 让 softmax 产生 NaN（`BUG-026`，见 `_build_attn_mask`）。

    输出契约与 MaskFormerHead full 模式一致（pred_logits / pred_masks / semantic_logits），
    可复用 MaskFormerLoss（支持真实实例 GT）与 maskformer_decode / panoptic_decode。
    ``semantic_logits`` 是语义概率图：官方语义分数 ``sum_q P(class=q) * sigmoid(mask_q)``
    按像素类别归一化（值域 [0,1]、每像素类别和为 1），与 MaskFormerHead 统一口径
    （`BUG-027`）；``pred_logits`` / ``pred_masks`` 仍是 logits。
    """

    input_style = "multi_scale"  # 多尺度输入（装配器注入 in_channels_list）

    def __init__(
        self,
        in_channels_list,
        num_classes,
        d_model: int = 256,
        num_queries: int = 50,
        num_decoder_layers: int = 3,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        output_mode: str = "full",
        pixel_decoder: dict = None,
        **kwargs,
    ):
        super().__init__(task_type="segmentation")
        self.in_channels_list = list(in_channels_list)
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_queries = num_queries
        self.output_mode = output_mode

        # 像素解码器：默认 necks.pixel_decoder（与 FPN/PANet 同级），可配置覆盖
        pd_cfg = dict(pixel_decoder) if pixel_decoder else {"type": "pixel_decoder"}
        pd_cfg.setdefault("in_channels", list(in_channels_list))
        pd_cfg.setdefault("d_model", d_model)
        self.pixel_decoder = NECKS.build(pd_cfg)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.level_query_embed = nn.Embedding(num_decoder_layers, d_model)
        self.decoder_layers = nn.ModuleList(
            [
                _MaskAttentionDecoderLayer(d_model, num_heads, dim_feedforward, dropout)
                for _ in range(num_decoder_layers)
            ]
        )
        self.class_embed = nn.Linear(d_model, num_classes + 1)
        self.mask_embed = nn.Linear(d_model, d_model)

    def forward(self, feats):
        """Mask2FormerHead 前向：特征 -> full 模式返回 {pred_logits, pred_masks, semantic_logits}，否则返回语义概率图 (B,C,H,W)。"""
        if not isinstance(feats, (list, tuple)):
            feats = [feats]
        feats_ms = self.pixel_decoder(feats)  # 多尺度，最精细在前
        if not isinstance(feats_ms, (list, tuple)) or len(feats_ms) == 0:
            raise ValueError(
                "Mask2FormerHead 的 pixel_decoder 必须返回非空的多尺度特征列表"
                f"（最精细在前），实际得到 {type(feats_ms).__name__}"
            )
        pixel_feat = feats_ms[0]
        b, d, h, w = pixel_feat.shape
        level_hw = [tuple(level.shape[-2:]) for level in feats_ms]
        # 多尺度 memory：全部层各自 flatten 后沿 token 维拼接。mask attention 的
        # 逐 query 掩码按同样顺序逐层拼接（_build_attn_mask），因此每一层输出都
        # 参与交叉注意力 —— 只取最细层会让其余层参数没有梯度（`BUG-024`）。
        memory = torch.cat([level.flatten(2).permute(0, 2, 1) for level in feats_ms], dim=1)

        tgt = torch.zeros(b, self.num_queries, d, device=pixel_feat.device)
        query = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        mask_logits = None
        for layer_idx, layer in enumerate(self.decoder_layers):
            tgt = layer(
                tgt,
                query + self.level_query_embed.weight[layer_idx],
                memory,
                level_hw,
                mask_logits,
            )
            class_logits = self.class_embed(tgt)  # (B, Q, C+1)
            mask_embeds = self.mask_embed(tgt)
            mask_logits = self._predict_masks(mask_embeds, feats_ms)

        # 语义概率图：官方语义分数按像素类别归一化（值域 [0,1]、每像素各类和为 1），
        # 与 MaskFormerHead 及 predictor/panoptic_decode 的消费口径统一（BUG-027）。
        semantic = maskformer_semantic_probs(class_logits, mask_logits, self.num_classes)
        if self.output_mode == "full":
            return {
                "pred_logits": class_logits,
                "pred_masks": mask_logits,
                "semantic_logits": semantic,
            }
        return semantic

    @staticmethod
    def _predict_masks(mask_embeds, feats_ms):
        """逐尺度 mask 预测并上采样到最细分辨率求均值。

        Mask2Former 的 mask 由 query 的 mask embedding 与像素解码器各尺度特征做点积
        得到；每个尺度都做一次预测（共享同一个 mask embedding），再双线性上采样到最
        细尺度求均值。这样每个尺度的特征都直接参与 mask 损失，`pred_masks` 分辨率
        仍保持最细尺度（与修复前的输出契约一致）。

        Args:
            mask_embeds: 解码器 query 的 mask embedding，(B, Q, d_model)。
            feats_ms: PixelDecoder 的多尺度输出，最精细在前。

        Returns:
            最细分辨率上的 mask logits，(B, Q, H0, W0)。
        """
        finest_hw = tuple(feats_ms[0].shape[-2:])
        total = None
        for level in feats_ms:
            logits = torch.einsum("bqd,bdhw->bqhw", mask_embeds, level)
            if tuple(logits.shape[-2:]) != finest_hw:
                logits = F.interpolate(logits, size=finest_hw, mode="bilinear", align_corners=False)
            total = logits if total is None else total + logits
        return total / len(feats_ms)

    def decode(self, preds, image_hw, score_threshold=0.3, mask_threshold=0.5, max_detections=100):
        """full 模式推理解码，委托 maskformer_decode（契约一致）。"""
        return maskformer_decode(
            preds,
            image_hw,
            score_threshold=score_threshold,
            mask_threshold=mask_threshold,
            max_detections=max_detections,
        )


class _MaskAttentionDecoderLayer(nn.Module):
    """Mask2Former 解码层：自注意力 + mask 约束交叉注意力 + FFN。"""

    def __init__(self, d_model, num_heads, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = _MaskedCrossAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, query, memory, level_hw, mask_logits):
        """Mask2Former 解码层前向：tgt query 序列 -> 同形状输出。

        Args:
            tgt: 上一层 query 特征，(B, Q, d_model)。
            query: 位置/层 query embedding，(B, Q, d_model) 或 (Q, d_model)。
            memory: 全部尺度特征 flatten 后拼接的序列，(B, ΣHW, d_model)。
            level_hw: 各尺度特征分辨率列表（与 memory 的拼接顺序一致）。
            mask_logits: 上一轮预测的掩码 logits，(B, Q, H0, W0)；首层为 None（无 mask 约束）。
        """
        q = self.norm1(tgt + query)
        tgt = tgt + self.dropout(self.self_attn(q, q, q)[0])

        q2 = self.norm2(tgt + query)
        attn_mask = None
        if mask_logits is not None:
            attn_mask = _build_attn_mask(mask_logits, level_hw)
        tgt = tgt + self.dropout(self.cross_attn(q2, memory, memory, attn_mask=attn_mask))
        tgt = tgt + self.dropout(self.ffn(self.norm3(tgt)))
        return tgt


def _build_attn_mask(mask_logits, level_hw):
    """把上一轮 mask 预测转成多尺度拼接的加性注意力掩码。

    逐 query 的语义与 Mask2Former 一致：上一轮预测为前景（``sigmoid > 0.5``）的位置
    可被该 query 关注；背景位置加 ``-inf`` 屏蔽。多尺度 memory 的每个尺度都用同一条
    最细尺度掩码概率插值到该尺度分辨率后再判定前景。

    **全背景回退（`BUG-026`）**：若某个 query 在某一层的预测掩码全为背景，该层没有任何
    可见位置，整行 ``-inf`` 会让 softmax 分母为 0 → NaN。此时该 query 在**该层**回退为
    无 mask 注意力（该层所有位置可见，掩码为 0）；掩码全部层都回退时整行掩码恒为 0，
    与「不传 ``attn_mask``」逐元素等价。部分背景的 query 不受影响，仍只关注预测前景。

    Args:
        mask_logits: 上一轮 mask logits，(B, Q, H0, W0)。
        level_hw: memory 各尺度的分辨率列表（最精细在前）。

    Returns:
        加性注意力掩码，(B, Q, ΣHW)，前景位置 0、背景位置 ``-inf``；全背景回退位置为 0。
    """
    probs = mask_logits.sigmoid()
    rows = []
    for level_size in level_hw:
        if tuple(probs.shape[-2:]) != tuple(level_size):
            level_probs = F.interpolate(
                probs, size=tuple(level_size), mode="bilinear", align_corners=False
            )
        else:
            level_probs = probs
        keep = level_probs.flatten(2) > 0.5
        row = torch.where(
            keep,
            torch.zeros_like(keep, dtype=probs.dtype),
            torch.full_like(keep, float("-inf"), dtype=probs.dtype),
        )
        # 该层整行全背景 → 回退为无 mask（全 0），保证 softmax 分母非零。
        row = row.masked_fill(~keep.any(dim=-1, keepdim=True), 0.0)
        rows.append(row)
    return torch.cat(rows, dim=-1)


class _MaskedCrossAttention(nn.Module):
    """手写多头交叉注意力，支持逐 query 的注意力掩码（batch 内每个 query 独立掩码）。"""

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除")
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.num_heads = num_heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None):
        """带注意力掩码的多头交叉注意力前向：query/key/value -> 输出 (B, N, d)。"""
        B, N, d = query.shape
        L = key.shape[1]
        H = self.num_heads
        hd = d // H
        q = self.q_proj(query).reshape(B, N, H, hd).permute(0, 2, 1, 3)  # (B,H,N,hd)
        k = self.k_proj(key).reshape(B, L, H, hd).permute(0, 2, 3, 1)  # (B,H,hd,L)
        v = self.v_proj(value).reshape(B, L, H, hd).permute(0, 2, 1, 3)  # (B,H,L,hd)
        scores = q @ k / (hd**0.5)  # (B,H,N,L)
        if attn_mask is not None:
            scores = scores + attn_mask.unsqueeze(1)
        attn = scores.softmax(dim=-1)
        out = attn @ v  # (B,H,N,hd)
        out = out.permute(0, 2, 1, 3).reshape(B, N, d)
        return self.out_proj(out)


__all__ = ["Mask2FormerHead"]
