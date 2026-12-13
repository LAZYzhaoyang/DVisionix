# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-005 回归测试：DINO 去噪目标（干净 GT 回归目标 / 背景负样本 / 主-DN 注意力隔离）。
"""BUG-005 回归测试：DINO query denoising 的目标语义与注意力隔离。

修复前的三个错误（`docs/todo/bugs.md` BUG-005）：

1. 回归目标 = **加噪框**（应为干净 GT 归一化 cxcywh；加噪框只用于构造 DN query
   内容与参考点）；
2. 负样本分类目标 = 随机**真实类**（应为背景类 ``num_classes``，与 DETR no-object 一致）；
3. 主 query 与 DN query（及各 DN 组）拼进同一 decoder 自注意力且无隔离 mask
   （应主↔主可见、主↔DN 互斥、DN 组间互斥）。

本文件把这三条固定为可执行断言；DN 生成器返回的噪声框与干净目标分离也一并守护。
"""

import pytest
import torch

from dvisionix.data.collate import detection_collate
from dvisionix.models import build_model
from dvisionix.models.layers.detr_denoising import DenoisingQueryGenerator
from dvisionix.models.layers.transformer import DeformableDecoderLayer
from dvisionix.models.losses import DINOLoss

NUM_CLASSES = 3
IMAGE_HW = (128, 128)
NUM_HEADS = 2
NUM_DECODER_LAYERS = 2

BACKBONE = {
    "type": "sequential_backbone",
    "features_only": True,
    "stages": [
        {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
    ],
}


def _head(**extra):
    head = {
        "type": "dino_head",
        "num_classes": NUM_CLASSES,
        "d_model": 32,
        "num_queries": 4,
        "num_encoder_layers": 1,
        "num_decoder_layers": NUM_DECODER_LAYERS,
        "num_heads": NUM_HEADS,
        "num_points": 1,
        "topk": 4,
        "dropout": 0.0,
        "dn_noise_scale_box": 0.2,
    }
    head.update(extra)
    return head


def _model(**extra):
    return build_model(
        {
            "type": "dinodetr",
            "num_classes": NUM_CLASSES,
            "backbone": BACKBONE,
            "head": _head(**extra),
        }
    )


def _batch(per_sample, image=None):
    """per_sample: [(boxes_list, labels_list)]；image 给定时所有样本共用同一张图。"""
    samples = []
    for boxes, labels in per_sample:
        sample = {
            "image": image.clone() if image is not None else torch.randn(3, *IMAGE_HW),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        samples.append(sample)
    return detection_collate(samples)


def _clean_norm(box, h, w):
    """像素 xyxy 框 -> 归一化 cxcywh（DN 回归目标的唯一正确语义）。"""
    x1, y1, x2, y2 = box
    return torch.tensor([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h])


# ---------------------------------------------------------------------------
# 1. 回归目标 = 干净 GT；噪声框单独返回，只用于 query 内容 / 参考点
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_denoising_generator_returns_clean_targets_and_noisy_refs():
    torch.manual_seed(0)
    gen = DenoisingQueryGenerator(
        d_model=16, num_classes=NUM_CLASSES, noise_scale_box=0.5, label_noise_prob=0.0
    )
    boxes = [torch.tensor([[32.0, 32.0, 96.0, 96.0]])]
    labels = [torch.tensor([1])]
    out = gen(boxes, labels, IMAGE_HW, torch.device("cpu"))

    assert len(out) == 6, "生成器需同时返回噪声框（query/ref）与干净框（回归目标）"
    _queries, cls_tgt, box_tgt, pos_mask, valid, ref_boxes = out
    clean = _clean_norm(boxes[0][0], *IMAGE_HW)

    # 正/负两个 token 的回归目标都必须是同一个干净 GT（不是各自的加噪框）。
    assert torch.allclose(box_tgt[0, :2], clean.expand(2, 4), atol=1e-6), (
        "DN 回归目标应为干净 GT 归一化框，实际：" f"{box_tgt[0, :2].tolist()}"
    )
    # 噪声框必须单独返回且与干净目标不同（否则 query 内容退化为 GT 泄漏）。
    noise_gap = (ref_boxes[0] - clean).abs().max().item()
    assert noise_gap > 1e-3, f"噪声参考框应区别于干净 GT，实际最大差 {noise_gap}"
    # 正样本分类目标 = GT 类；负样本分类目标 = 背景类 num_classes。
    assert cls_tgt[0, 0].item() == 1
    assert cls_tgt[0, 1].item() == NUM_CLASSES
    assert pos_mask.tolist()[0] == [True, False]
    assert valid.tolist()[0] == [True, True]


@pytest.mark.unit
def test_denoising_label_noise_does_not_change_positive_target():
    """正样本的 label noise 只扰动 query 内容标签，分类目标仍是真实 GT 类。"""
    torch.manual_seed(0)
    gen = DenoisingQueryGenerator(
        d_model=16, num_classes=NUM_CLASSES, noise_scale_box=0.0, label_noise_prob=1.0
    )
    boxes = [torch.tensor([[32.0, 32.0, 96.0, 96.0], [10.0, 10.0, 40.0, 40.0]])]
    labels = [torch.tensor([2, 0])]
    _queries, cls_tgt, _box_tgt, _pos_mask, _valid, _ref = gen(
        boxes, labels, IMAGE_HW, torch.device("cpu")
    )
    assert cls_tgt[0, :2].tolist() == [2, 0], "正样本分类目标必须保持 GT 类"
    assert cls_tgt[0, 2:].tolist() == [NUM_CLASSES, NUM_CLASSES], "负样本分类目标必须是背景类"


@pytest.mark.unit
def test_training_head_uses_clean_gt_targets():
    """训练态 head：dn_box_target 是干净 GT 归一化框，负样本目标是背景类。"""
    torch.manual_seed(0)
    model = _model()
    model.train()
    batch = _batch([([[32.0, 32.0, 96.0, 96.0]], [1])])
    preds = model(batch["image"], batch=batch)

    clean = _clean_norm(batch["boxes"][0][0], *IMAGE_HW)
    box_target = preds["dn_box_target"][0, :2]
    assert torch.allclose(box_target, clean.expand(2, 4), atol=1e-6), (
        "训练态 DN 回归目标必须是干净 GT，实际：" f"{box_target.tolist()}"
    )
    assert preds["dn_cls_target"][0, 0].item() == 1
    assert preds["dn_cls_target"][0, 1].item() == NUM_CLASSES
    assert preds["dn_positive_mask"].tolist()[0] == [True, False]
    assert preds["dn_valid"].tolist()[0] == [True, True]
    # 训练态须暴露噪声参考框，且与回归目标分离（query 内容与回归目标不是同一个框）。
    ref = preds["dn_ref_boxes"][0, :2]
    assert (ref - clean).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# 2. 主 query 与 DN query / 各 DN 组之间的注意力隔离 mask
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_training_head_applies_isolating_attn_mask(monkeypatch):
    records = []
    original = DeformableDecoderLayer.forward

    def _spy(self, *args, **kwargs):
        attn_mask = kwargs.get("attn_mask")
        records.append(None if attn_mask is None else attn_mask.detach().clone())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeformableDecoderLayer, "forward", _spy)

    torch.manual_seed(0)
    model = _model()
    model.train()
    # 样本 0 有 1 个 GT（DN token: 正0/负0 + 2 个 padding），样本 1 有 2 个 GT。
    batch = _batch(
        [
            ([[32.0, 32.0, 64.0, 64.0]], [0]),
            ([[20.0, 20.0, 50.0, 50.0], [70.0, 70.0, 100.0, 100.0]], [1, 2]),
        ]
    )
    preds = model(batch["image"], batch=batch)

    k = preds["logits"].shape[1]
    dn_n = preds["dn_valid"].shape[1]
    total = k + dn_n
    assert dn_n == 4
    assert len(records) == NUM_DECODER_LAYERS, "每个 decoder 层都必须收到 mask"
    assert all(m is not None for m in records), "训练态存在 DN 时必须传隔离 mask"

    for mask in records:
        assert mask.dtype == torch.bool
        # nn.MultiheadAttention(batch_first=True) 的 3D bool mask: (B*num_heads, L, S)。
        assert mask.shape == (2 * NUM_HEADS, total, total)
        assert not mask[:, :k, :k].any(), "主 query 之间必须互相可见"
        assert mask[:, :k, k:].all(), "主 query 不得 attend 到 DN token"
        assert mask[:, k:, :k].all(), "DN token 不得 attend 到主 query"
        # 不允许整行被 mask（否则 softmax 全 -inf -> NaN）。
        assert (~mask).reshape(-1, total).any(dim=1).all()

        def _dn_block(sample):
            # 行索引 = sample * num_heads + head；取 head=0 检查。
            return mask[sample * NUM_HEADS]

        # 样本 0（m=1）：DN 组 = {正0, 负0} 同组内互相可见；两个 padding token 自成一组。
        block0 = _dn_block(0)
        assert (
            not block0[k + 0, k + 0] and not block0[k + 0, k + 1]
        ), "同一 GT 的正/负 token 同组可见"
        assert not block0[k + 1, k + 0]
        assert (
            block0[k + 0, k + 2] and block0[k + 0, k + 3]
        ), "padding token 不得被 DN token attend 到"
        assert not block0[k + 2, k + 2] and block0[k + 2, k + 3], "padding token 只允许自注意"

        # 样本 1（m=2）：组 = [GT0, GT1, GT0, GT1]，不同 GT 的 DN 组互斥。
        block1 = _dn_block(1)
        assert (
            not block1[k + 0, k + 2] and not block1[k + 2, k + 0]
        ), "同一 GT 的正/负 token 同组可见"
        assert block1[k + 0, k + 1] and block1[k + 1, k + 0], "不同 GT 的 DN 组必须互斥"
        assert block1[k + 0, k + 3] and block1[k + 3, k + 0]

    # eval（无 DN）不得传 mask。
    records.clear()
    model.eval()
    with torch.no_grad():
        preds_eval = model(batch["image"], batch=batch)
    assert "dn_logits" not in preds_eval
    assert records == [None] * NUM_DECODER_LAYERS, "eval 态无 DN 时不得传 mask"

    # 训练态但无 batch（无 GT）同样不得传 mask。
    records.clear()
    model.train()
    model(batch["image"])
    assert records == [None] * NUM_DECODER_LAYERS


@pytest.mark.unit
def test_main_branch_outputs_ignore_dn_token_content():
    """主分支输出必须与 DN token 内容无关（由隔离 mask 保证）。"""
    torch.manual_seed(0)
    model = _model()
    model.train()
    image = torch.randn(3, *IMAGE_HW)
    boxes = [[32.0, 32.0, 96.0, 96.0]]

    batch_a = _batch([(boxes, [0])], image=image)
    batch_b = _batch([(boxes, [2])], image=image)
    with torch.no_grad():
        out_a = model(batch_a["image"], batch=batch_a)
        out_b = model(batch_b["image"], batch=batch_b)

    # 两张 batch 只有 GT 类别不同（DN query 内容不同），主分支输出必须完全一致。
    torch.testing.assert_close(out_a["logits"], out_b["logits"], rtol=0, atol=1e-6)
    torch.testing.assert_close(out_a["boxes"], out_b["boxes"], rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. 受控输入下 DN 分支可前向、loss 有限且可反传
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_denoising_loss_is_finite_with_valid_gradients():
    torch.manual_seed(0)
    model = _model()
    model.train()
    batch = _batch(
        [
            ([[32.0, 32.0, 96.0, 96.0]], [1]),
            ([[16.0, 16.0, 48.0, 48.0], [64.0, 64.0, 112.0, 112.0]], [0, 2]),
        ]
    )
    preds = model(batch["image"], batch=batch)
    loss_fn = DINOLoss(num_classes=NUM_CLASSES)
    out = loss_fn(preds, batch, image_hw=IMAGE_HW)

    for key in ("loss", "dn_cls_loss", "dn_l1_loss"):
        assert torch.isfinite(out[key]), f"{key} 不是有限值：{out[key]}"
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "反传必须产生有限梯度"
