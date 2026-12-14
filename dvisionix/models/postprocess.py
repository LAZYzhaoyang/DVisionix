# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 模型无关后处理原语
"""
模型无关后处理原语

- NMS / IoU：纯 PyTorch 实现，避免依赖 torchvision.ops。
- 共享契约解码器：多个 head 输出契约一致时共用的解码函数（如 maskformer_decode）。
模型专属解码逻辑与其 head/detector 同文件（见各 detectors/*.py 与 heads/*）。
"""

from typing import Optional

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    计算两组框的 IoU 矩阵。

    Args:
        boxes1: (N, 4) [x1, y1, x2, y2]
        boxes2: (M, 4) [x1, y1, x2, y2]

    Returns:
        IoU 矩阵 (N, M)
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # (N, M, 2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # (N, M, 2)
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2[None, :] - inter + 1e-8
    return inter / union


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """
    单类 NMS。

    Args:
        boxes: (N, 4) [x1, y1, x2, y2]
        scores: (N,)
        iou_threshold: IoU 抑制阈值

    Returns:
        保留框的索引（按分数降序）(K,)
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        remain = (ious <= iou_threshold).nonzero(as_tuple=False).squeeze(1)
        order = order[remain + 1]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def normalize_semantic_probs(semantic_map: torch.Tensor) -> torch.Tensor:
    """语义分数图 -> 逐像素类别概率分布（值域 ``[0,1]``、各类之和为 1）。

    MaskFormer/Mask2Former 的官方语义分数是
    ``sum_q softmax(pred_logits)[..., :C]_q * sigmoid(pred_masks[q])``：多个 query
    预测同一类时单类分数可超过 1，逐像素各类之和也一般不为 1。为得到「每类概率图」
    语义，这里按像素做类别维归一化（``p_c / sum_c p_c``）；argmax 与官方未归一化
    分数完全等价（`BUG-027`）。

    全零像素（极端 logits 下前景概率全部下溢）回退为均匀分布，保证始终是合法概率
    分布且不产生除 0 的 NaN；计算在 float32 上进行，输出 dtype 与输入一致。
    """
    dtype = semantic_map.dtype
    weights = semantic_map.float()
    total = weights.sum(dim=1, keepdim=True)
    tiny = torch.finfo(weights.dtype).tiny
    normalized = weights / total.clamp_min(tiny)
    uniform = torch.full_like(weights, 1.0 / max(weights.shape[1], 1))
    return torch.where(total > 0, normalized, uniform).to(dtype)


def maskformer_semantic_probs(
    pred_logits: torch.Tensor,
    pred_masks: torch.Tensor,
    num_classes: Optional[int] = None,
) -> torch.Tensor:
    """MaskFormer/Mask2Former 语义概率图 ``(B, C, h, w)``（`BUG-027` 统一口径）。

    官方 MaskFormer/Mask2Former 语义分数为
    ``sum_q softmax(pred_logits)[..., :C]_q * sigmoid(pred_masks[q])``；本函数返回其
    逐像素类别归一化后的概率分布：每个元素值域 ``[0,1]``、同一像素各类之和为 1，
    且 argmax 与官方未归一化分数一致（见 :func:`normalize_semantic_probs`）。

    Args:
        pred_logits: ``(B, Q, C+1)`` 原始类别 logits（最后一维为背景）。
        pred_masks: ``(B, Q, h, w)`` 原始 mask logits（内部做 ``sigmoid``）。
        num_classes: 前景类别数 ``C``；缺省取 ``pred_logits.shape[-1] - 1``。

    Returns:
        语义概率图 ``(B, C, h, w)``；``pred_logits`` / ``pred_masks`` 本身的 logits
        语义不变。
    """
    probs = torch.softmax(pred_logits, dim=-1)
    if num_classes is None:
        num_classes = int(probs.shape[-1]) - 1
    probs = probs[..., : int(num_classes)]
    masks = pred_masks.sigmoid()
    raw = torch.einsum("bqc,bqhw->bchw", probs, masks)
    return normalize_semantic_probs(raw)


def maskformer_decode(
    preds,
    image_hw,
    score_threshold: float = 0.3,
    mask_threshold: float = 0.5,
    max_detections: int = 100,
):
    """共享契约解码器：MaskFormer / Mask2Former 的 full 模式 -> (masks, scores, labels)。

    输入 preds：{"pred_logits": (B,Q,C+1), "pred_masks": (B,Q,H,W)}；
    返回每张图 (K, H, W) bool mask / (K,) scores / (K,) labels。
    属于模型无关的后处理原语（多个 head 契约一致时共享）。
    """
    logits, masks = preds["pred_logits"], preds["pred_masks"]
    masks = masks.sigmoid()
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    scores, labels = probs.max(dim=-1)
    masks_list, scores_list, labels_list = [], [], []
    for b in range(scores.shape[0]):
        keep = scores[b] >= score_threshold
        m = masks[b][keep] > mask_threshold
        s = scores[b][keep]
        lb = labels[b][keep]
        if m.shape[0] > max_detections:
            _, idx = s.topk(max_detections)
            m, s, lb = m[idx], s[idx], lb[idx]
        masks_list.append(m)
        scores_list.append(s)
        labels_list.append(lb)
    return masks_list, scores_list, labels_list


def batched_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """
    多类 NMS：不同类别互不抑制（通过坐标偏移实现）。

    Args:
        boxes: (N, 4)
        scores: (N,)
        labels: (N,)
        iou_threshold: IoU 阈值

    Returns:
        保留框的索引 (K,)
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    max_coord = boxes.max() if boxes.numel() > 0 else torch.tensor(0.0)
    offsets = labels.to(boxes) * (max_coord + 1)
    boxes_offset = boxes + offsets[:, None]
    return nms(boxes_offset, scores, iou_threshold)
