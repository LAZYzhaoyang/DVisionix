# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-015 回归测试：DETR 系损失按 batch 归一化 + CenterNet 公式受控断言。
"""BUG-015 回归测试：DETR / DINO / YOLOv10 / CenterNet / MaskFormer 损失按 batch 归一化。

修复前的根因：各损失 ``for b in range(B)`` 逐图求 sum/mean 后**直接累加**，loss 与
batch size 成正比；同一批数据换 ``batch_size`` 训练时等效学习率漂移、``val_loss``
跨模型/跨 batch 不可比。

本文件锁定修复后的语义：同一批数据 ``bs=1``（逐图 forward 再取平均）与 ``bs=2``
整批 forward 的 ``loss`` 与所有子项必须一致（相对误差 < 1e-5）。另覆盖 CenterNet
的两个公式问题（与 BUG-019 同根因，见 commit 说明）：

- 负样本 focal 权重必须是 ``(1-hm)^4``（旧实现多乘一个 ``(1-hm)`` → ``(1-hm)^5``）；
- 热图 focal 按正样本数 ``num_pos`` 归一化；无正样本时 ``loss == 0`` 且不产生 NaN。
"""

import pytest
import torch

from dvisionix.models.losses import (
    CenterNetLoss,
    DETRLoss,
    DINOLoss,
    MaskFormerLoss,
    OneToOneYOLOLoss,
)

pytestmark = pytest.mark.unit

#: 同一批数据的 batch size（bs=1 对比的基准）
BS = 2
NUM_CLASSES = 3
IMAGE_HW = (128, 128)
NUM_QUERIES = 10


# ---------------------------------------------------------------------------
# 通用工具：把整批 preds / batch 切片成单图，逐图 forward 后取平均作为 bs=1 基准
# ---------------------------------------------------------------------------


def _slice_preds(preds, index):
    """把整批预测切成第 index 张图的一份（dict / list of Tensor / Tensor）。"""
    out = {}
    for key, value in preds.items():
        if isinstance(value, dict):
            out[key] = _slice_preds(value, index)
        elif isinstance(value, (list, tuple)):
            out[key] = [item[index : index + 1] for item in value]
        elif isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == BS:
            out[key] = value[index : index + 1]
        else:
            out[key] = value
    return out


def _slice_batch(batch, index):
    """把整批 batch 切成第 index 张图的一份（List[Tensor] / (B, ...) Tensor）。"""
    out = {}
    for key, value in batch.items():
        if isinstance(value, list) and len(value) == BS:
            out[key] = [value[index]]
        elif isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == BS:
            out[key] = value[index : index + 1]
        else:
            out[key] = value
    return out


def _assert_batch_invariant(name, loss_fn, preds, batch, **kwargs):
    """断言 bs=1（逐图 forward 取平均）与 bs=2（整批 forward）的 loss/子项一致。"""
    bs = len(batch["boxes"]) if "boxes" in batch else len(batch["mask"])
    assert bs == BS

    batch_out = loss_fn(preds, batch, **kwargs)
    per_image = [
        loss_fn(_slice_preds(preds, i), _slice_batch(batch, i), **kwargs) for i in range(bs)
    ]

    assert set(batch_out) == set(per_image[0]), f"{name}: 返回键随 batch 变化"
    for key in batch_out:
        batch_value = batch_out[key].detach().float()
        bs1_value = torch.stack([out[key].detach().float() for out in per_image]).mean()
        assert torch.isfinite(batch_value), f"{name}.{key} 整批不是有限值：{batch_value}"
        assert torch.isfinite(bs1_value), f"{name}.{key} 逐图为非有限值：{bs1_value}"
        # 归一化正确时两者只差浮点求和顺序（rtol=1e-5）；修复前会差 ~2 倍。
        torch.testing.assert_close(
            batch_value,
            bs1_value,
            rtol=1e-5,
            atol=1e-7,
            msg=lambda m: f"{name}.{key} 未按 batch 归一化：bs=2={batch_value} vs bs=1均值={bs1_value}\n{m}",
        )


# ---------------------------------------------------------------------------
# 固定随机种子 + 固定模型输出的同一批合成数据
# ---------------------------------------------------------------------------


def _detr_data():
    torch.manual_seed(15)
    preds = {
        "logits": torch.randn(BS, NUM_QUERIES, NUM_CLASSES + 1),
        "boxes": torch.sigmoid(torch.randn(BS, NUM_QUERIES, 4)),
    }
    batch = {
        "boxes": [
            torch.tensor([[10.0, 12.0, 44.0, 60.0], [70.0, 20.0, 96.0, 80.0]]),
            torch.tensor([[5.0, 5.0, 30.0, 40.0]]),
        ],
        "labels": [torch.tensor([0, 1]), torch.tensor([2])],
    }
    return preds, batch


def _one_to_one_yolo_data():
    torch.manual_seed(16)
    shapes = ((16, 16), (8, 8), (4, 4))  # strides (8, 16, 32) @ 128x128
    preds = {
        "cls": [torch.randn(BS, NUM_CLASSES, h, w) for h, w in shapes],
        "reg": [torch.randn(BS, 4, h, w) for h, w in shapes],
    }
    batch = {
        "boxes": [
            torch.tensor([[20.0, 20.0, 50.0, 50.0], [70.0, 70.0, 100.0, 100.0]]),
            torch.tensor([[30.0, 30.0, 60.0, 60.0]]),
        ],
        "labels": [torch.tensor([0, 1]), torch.tensor([2])],
    }
    return preds, batch


def _centernet_data():
    torch.manual_seed(17)
    preds = {
        "heatmap": torch.randn(BS, NUM_CLASSES, 16, 16),
        "wh": torch.rand(BS, 2, 16, 16),
        "offset": torch.rand(BS, 2, 16, 16),
    }
    batch = {
        "boxes": [
            torch.tensor([[8.0, 8.0, 24.0, 24.0], [40.0, 40.0, 56.0, 56.0]]),
            torch.tensor([[4.0, 4.0, 20.0, 20.0]]),
        ],
        "labels": [torch.tensor([0, 2]), torch.tensor([1])],
    }
    return preds, batch


def _dino_data(with_intermediate: bool):
    torch.manual_seed(18)
    preds = {
        "logits": torch.randn(BS, NUM_QUERIES, NUM_CLASSES + 1),
        "boxes": torch.sigmoid(torch.randn(BS, NUM_QUERIES, 4)),
    }
    if with_intermediate:
        preds["intermediate_boxes"] = [
            torch.sigmoid(torch.randn(BS, NUM_QUERIES, 4)),
            torch.sigmoid(torch.randn(BS, NUM_QUERIES, 4)),
        ]
    dn_n = 6
    valid = torch.zeros(BS, dn_n, dtype=torch.bool)
    valid[0, :4] = True  # 图 0：一个 GT -> 4 个 DN token（2 正 2 负）
    valid[1, :6] = True  # 图 1：两个 GT -> 6 个 DN token（3 正 3 负）
    positive = torch.zeros(BS, dn_n, dtype=torch.bool)
    positive[0, :2] = True
    positive[1, :3] = True
    dn_boxes = torch.rand(BS, dn_n, 4)
    preds.update(
        {
            "dn_logits": torch.randn(BS, dn_n, NUM_CLASSES + 1),
            "dn_boxes": dn_boxes,
            "dn_box_target": torch.rand(BS, dn_n, 4),
            "dn_cls_target": torch.tensor(
                [[0, 1, 3, 3, 0, 0], [2, 0, 1, 3, 3, 3]], dtype=torch.long
            ),
            "dn_positive_mask": positive,
            "dn_valid": valid,
        }
    )
    batch = {
        "boxes": [
            torch.tensor([[10.0, 12.0, 44.0, 60.0], [70.0, 20.0, 96.0, 80.0]]),
            torch.tensor([[5.0, 5.0, 30.0, 40.0], [60.0, 60.0, 90.0, 100.0]]),
        ],
        "labels": [torch.tensor([0, 1]), torch.tensor([2, 0])],
    }
    return preds, batch


def _maskformer_data():
    torch.manual_seed(19)
    preds = {
        "pred_logits": torch.randn(BS, 8, NUM_CLASSES + 1),
        "pred_masks": torch.randn(BS, 8, 16, 16),
    }
    batch = {"mask": torch.randint(0, NUM_CLASSES, (BS, 16, 16))}
    return preds, batch


# ---------------------------------------------------------------------------
# 五个损失的 batch 归一化回归
# ---------------------------------------------------------------------------


def test_detr_loss_is_batch_normalized():
    preds, batch = _detr_data()
    _assert_batch_invariant(
        "DETRLoss", DETRLoss(num_classes=NUM_CLASSES), preds, batch, image_hw=IMAGE_HW
    )


def test_one_to_one_yolo_loss_is_batch_normalized():
    preds, batch = _one_to_one_yolo_data()
    loss_fn = OneToOneYOLOLoss(num_classes=NUM_CLASSES, strides=(8, 16, 32))
    _assert_batch_invariant("OneToOneYOLOLoss", loss_fn, preds, batch, image_hw=IMAGE_HW)


def test_centernet_loss_is_batch_normalized():
    preds, batch = _centernet_data()
    loss_fn = CenterNetLoss(num_classes=NUM_CLASSES, stride=4)
    _assert_batch_invariant("CenterNetLoss", loss_fn, preds, batch)


@pytest.mark.parametrize("lft", [True, False], ids=["lft", "single-layer"])
def test_dino_loss_is_batch_normalized(lft):
    preds, batch = _dino_data(with_intermediate=lft)
    loss_fn = DINOLoss(num_classes=NUM_CLASSES, lft=lft)
    _assert_batch_invariant("DINOLoss", loss_fn, preds, batch, image_hw=IMAGE_HW)


def test_maskformer_loss_is_batch_normalized():
    preds, batch = _maskformer_data()
    loss_fn = MaskFormerLoss(num_classes=NUM_CLASSES)
    _assert_batch_invariant("MaskFormerLoss", loss_fn, preds, batch)


# ---------------------------------------------------------------------------
# CenterNet 受控公式断言（负样本权重 (1-hm)^4 + 按 num_pos 归一化）
# ---------------------------------------------------------------------------


def _centernet_reference_hm_loss(hm_pred, hm_target, num_pos, exponent):
    """CenterNet 官方 heatmap focal 的参考实现（可控负样本权重指数）。"""
    pred = hm_pred.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = hm_target.eq(1).float()
    pos_loss = pos * (1 - pred) ** 2 * pred.log()
    neg_loss = (1.0 - hm_target) ** exponent * pred**2 * (1 - pred).log()
    return -(pos_loss + neg_loss).sum() / max(num_pos, 1)


def test_centernet_negative_weight_is_fourth_power():
    """负样本权重必须是 (1-hm)^4；旧实现多乘一个 (1-hm) 即 (1-hm)^5。"""
    loss_fn = CenterNetLoss(num_classes=NUM_CLASSES, stride=4)
    # 48px 的大框 → 高斯半径/峰值邻域更宽，使 ^4 与 ^5 的差异远大于浮点噪声。
    boxes = torch.tensor([[8.0, 8.0, 56.0, 56.0]])
    labels = torch.tensor([0])
    hm_t, _, _, _ = loss_fn._build_targets(boxes, labels, 16, 16, torch.device("cpu"))
    num_pos = int(hm_t.eq(1).sum())
    assert num_pos == 1

    # 高 logit 让负样本项（pred^2 * log(1-pred)）量级足够大，能区分指数 4/5。
    hm_pred = torch.full((1, NUM_CLASSES, 16, 16), 3.0)
    batch = {"boxes": [boxes], "labels": [labels]}
    preds = {
        "heatmap": hm_pred,
        "wh": torch.zeros(1, 2, 16, 16),
        "offset": torch.zeros(1, 2, 16, 16),
    }
    out = loss_fn(preds, batch)

    ref4 = _centernet_reference_hm_loss(hm_pred[0], hm_t, num_pos, exponent=4)
    ref5 = _centernet_reference_hm_loss(hm_pred[0], hm_t, num_pos, exponent=5)
    assert abs(float(ref4) - float(ref5)) > 1e-3, "受控目标未能区分 (1-hm)^4 与 (1-hm)^5"
    torch.testing.assert_close(out["hm_loss"], ref4, rtol=1e-5, atol=1e-7)
    assert not torch.isclose(out["hm_loss"], ref5, rtol=1e-4, atol=1e-3), (
        f"CenterNet 负样本权重仍是 (1-hm)^5：hm_loss={out['hm_loss']}，"
        f"(1-hm)^4 参考={ref4}，(1-hm)^5 参考={ref5}"
    )


def test_centernet_no_positive_produces_zero_without_nan():
    """无正样本时热图/wh/off 损失应为 0，且可反传、不产生 NaN。"""
    loss_fn = CenterNetLoss(num_classes=NUM_CLASSES, stride=4)
    torch.manual_seed(34)
    preds = {
        "heatmap": torch.randn(1, NUM_CLASSES, 16, 16, requires_grad=True),
        "wh": torch.rand(1, 2, 16, 16, requires_grad=True),
        "offset": torch.rand(1, 2, 16, 16, requires_grad=True),
    }
    batch = {
        "boxes": [torch.zeros(0, 4)],
        "labels": [torch.zeros(0, dtype=torch.long)],
    }
    out = loss_fn(preds, batch)
    for key, value in out.items():
        detached = value.detach()
        assert torch.isfinite(detached), f"无正样本时 {key} 非有限：{value}"
        assert float(detached) == pytest.approx(0.0, abs=1e-12), f"无正样本时 {key} 应为 0"
    # 空 GT 是合法输入（负样本 batch）：loss=0 也必须保持计算图连通，能正常反传
    assert out["loss"].requires_grad
    out["loss"].backward()
    for name, tensor in preds.items():
        assert (
            tensor.grad is not None and torch.isfinite(tensor.grad).all()
        ), f"无正样本时 {name} 未得到有限梯度"
