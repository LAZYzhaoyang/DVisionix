# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DINO query denoising（去噪训练 query 生成，含对比正负样本）。
"""DINO query denoising（去噪训练 query 生成，含对比正负样本）。"""

import torch
import torch.nn as nn

from ...registry import LAYERS
from .attention import PositionEmbeddingSine


@LAYERS.register()
@LAYERS.register(name="denoising_query_generator")
class DenoisingQueryGenerator(nn.Module):
    """对每个 GT 生成正/负噪声 query（compact：每 GT 各 1 个正、1 个负样本）。

    - 正样本：query 内容用**加噪框** + GT 类构造（``label_noise_prob`` 小概率把 query
      标签换成随机真实类，但分类目标始终是 GT 类）；参与分类 + 回归损失。
    - 负样本：query 内容用**加噪框** + 随机真实类（干扰标签）构造；分类目标 = 背景类
      ``num_classes``（与 DETR 的 no-object 一致）；只参与分类损失（回归损失被 mask）。
    - 回归目标恒为**干净 GT** 的归一化 cxcywh；加噪框只用于构造 query 内容与参考点。

    返回 ``(dn_queries, dn_cls_target, dn_box_target, positive_mask, dn_valid, dn_ref_boxes)``：
    - ``dn_cls_target`` (B, 2M)：正样本 = GT 类，负样本 = 背景类 ``num_classes``；
    - ``dn_box_target`` (B, 2M, 4)：干净 GT 归一化 cxcywh（回归目标，正/负 token 相同）；
    - ``dn_ref_boxes`` (B, 2M, 4)：加噪框归一化 cxcywh（query 内容 / 参考点，不是回归目标）；
    - ``positive_mask`` / ``dn_valid`` 语义与旧版一致（前 M 个为 GT 正样本，后 M 个为负样本）。
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        noise_scale_box: float = 0.2,
        noise_scale_label: float = 0.5,
        label_noise_prob: float = 0.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.noise_scale_box = float(noise_scale_box)
        self.noise_scale_label = float(noise_scale_label)
        self.label_noise_prob = float(label_noise_prob)
        self.label_embed = nn.Embedding(num_classes + 1, d_model)
        self.content_embed = nn.Linear(4, d_model)
        self.pos_embed = PositionEmbeddingSine(d_model // 2, normalize=False)

    def forward(self, gt_boxes, gt_labels, image_hw, device):
        """gt_boxes: List[(M,4)] xyxy 像素；gt_labels: List[(M,)]。返回批量张量。"""
        B = len(gt_boxes)
        dn_queries, dn_cls_tgt, dn_box_tgt, dn_ref_boxes, pos_mask, valid = [], [], [], [], [], []
        img_h, img_w = image_hw
        for b in range(B):
            boxes = gt_boxes[b].to(device).float()
            labels = gt_labels[b].to(device).long()
            m = boxes.shape[0]
            if m == 0:
                dn_queries.append(torch.zeros(0, self.d_model, device=device))
                dn_cls_tgt.append(torch.zeros(0, dtype=torch.long, device=device))
                dn_box_tgt.append(torch.zeros(0, 4, device=device))
                dn_ref_boxes.append(torch.zeros(0, 4, device=device))
                pos_mask.append(torch.zeros(0, dtype=torch.bool, device=device))
                valid.append(torch.zeros(0, dtype=torch.bool, device=device))
                continue
            # 归一化框 cxcywh
            cx = (boxes[:, 0] + boxes[:, 2]) / 2 / img_w
            cy = (boxes[:, 1] + boxes[:, 3]) / 2 / img_h
            w = (boxes[:, 2] - boxes[:, 0]) / img_w
            h = (boxes[:, 3] - boxes[:, 1]) / img_h
            norm = torch.stack([cx, cy, w, h], dim=1)  # (M, 4) 干净 GT
            # 正样本：小噪声；负样本：大噪声。两者都只是 query 内容 / 参考点，
            # **不是**回归目标（回归目标恒为上面的干净 GT）。
            pos_noise = torch.randn_like(norm) * self.noise_scale_box
            pos_ref = (norm + pos_noise).clamp(0, 1)
            neg_noise = torch.randn_like(norm) * (self.noise_scale_box * 3)
            neg_ref = (norm + neg_noise).clamp(0, 1)
            # query 标签：正样本 = GT 类（小概率标签噪声只扰动 query 内容）；
            # 负样本 = 随机真实类（干扰标签，目标仍是背景类）。
            pos_query_label = labels.clone()
            if self.label_noise_prob > 0:
                flip = torch.rand(m, device=device) < self.label_noise_prob
                if flip.any():
                    pos_query_label[flip] = torch.randint(
                        0, self.num_classes, (int(flip.sum()),), device=device
                    )
            neg_query_label = torch.randint(0, self.num_classes, (m,), device=device)
            query_label = torch.cat([pos_query_label, neg_query_label], dim=0)
            # 分类目标：正样本 = GT 类；负样本 = 背景类（DETR 的 no-object 语义）。
            cls_target = torch.cat(
                [labels, torch.full((m,), self.num_classes, dtype=torch.long, device=device)]
            )
            ref_boxes = torch.cat([pos_ref, neg_ref], dim=0)  # (2M, 4) 加噪框
            box_target = norm.repeat(2, 1)  # (2M, 4) 干净 GT（正/负 token 同一目标）
            p_mask = torch.cat(
                [
                    torch.ones(m, dtype=torch.bool, device=device),
                    torch.zeros(m, dtype=torch.bool, device=device),
                ]
            )
            v_mask = torch.ones(2 * m, dtype=torch.bool, device=device)
            # content: 加噪框 -> 内容特征（线性）
            content = self.content_embed(ref_boxes)
            # 位置编码由 decoder 的 reference points 提供，这里保持零向量（与旧版一致）
            phw = torch.zeros(2 * m, self.d_model, device=device)
            # queries = label_embed + content + pos
            queries = self.label_embed(query_label) + content + phw
            dn_queries.append(queries)
            dn_cls_tgt.append(cls_target)
            dn_box_tgt.append(box_target)
            dn_ref_boxes.append(ref_boxes)
            pos_mask.append(p_mask)
            valid.append(v_mask)
        # 对齐到 batch 最大长度
        max_n = max(v.shape[0] for v in valid) if valid else 0
        qs, cls_t, box_t, ref_t, pm, vm = [], [], [], [], [], []
        for b in range(B):
            n = valid[b].shape[0]
            pad = max_n - n
            if pad > 0:
                qs.append(
                    torch.cat([dn_queries[b], torch.zeros(pad, self.d_model, device=device)], 0)
                )
                cls_t.append(
                    torch.cat([dn_cls_tgt[b], torch.zeros(pad, dtype=torch.long, device=device)], 0)
                )
                box_t.append(torch.cat([dn_box_tgt[b], torch.zeros(pad, 4, device=device)], 0))
                ref_t.append(torch.cat([dn_ref_boxes[b], torch.zeros(pad, 4, device=device)], 0))
                pm.append(
                    torch.cat([pos_mask[b], torch.zeros(pad, dtype=torch.bool, device=device)], 0)
                )
                vm.append(
                    torch.cat([valid[b], torch.zeros(pad, dtype=torch.bool, device=device)], 0)
                )
            else:
                qs.append(dn_queries[b])
                cls_t.append(dn_cls_tgt[b])
                box_t.append(dn_box_tgt[b])
                ref_t.append(dn_ref_boxes[b])
                pm.append(pos_mask[b])
                vm.append(valid[b])
        return (
            torch.stack(qs),
            torch.stack(cls_t),
            torch.stack(box_t),
            torch.stack(pm),
            torch.stack(vm),
            torch.stack(ref_t),
        )


__all__ = ["DenoisingQueryGenerator"]
