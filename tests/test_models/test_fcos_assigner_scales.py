# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-006 回归测试：FCOS scales 为边长语义 + min_pos 全局回退（box 内且不覆盖）。
"""BUG-006 回归测试：FCOS assigner 的 scales 语义与 min_pos 回退。

修复前的两个错误（`docs/todo/bugs.md` BUG-006）：

1. `scales` 被当成**面积**区间与 `gw*gh` 比较，而官方配置/default 的数值是**边长**
   语义（`[0,32,64,128,256,1e9]` 配 stride `4/8/16/32` 对应官方
   `scale_ranges=[0,32], [32,64], [64,128], [128,256], [256,INF]`）→ 层级分配整体偏移，
   大框在所有层都没有正样本；
2. `min_pos` 回退按**层**执行（每层都可能补一个），会覆盖其它 GT 的正样本，且候选不
   限制在框内 → 框外 anchor 产生极端 log 目标（`log(1e-6/stride)`）。

修复后：`scales` 用 `max(gw, gh)` 边长过滤（左闭右开）；`min_pos` 仅在某个 GT 于**所有
层**都无正样本时全局回退 1 个**框内**且**未被占用**的 anchor，log 距离只对 inside 候选计算。
"""

import pytest
import torch

from dvisionix.models.losses import FCOSAssigner, FCOSDetectionLoss

NUM_CLASSES = 3
STRIDES = (4, 8, 16, 32)
#: 官方 `configs/detection/fcos_synthetic.yaml` 的 scales（边长语义）与 FCOS 官方
#: `scale_ranges=[0,32],[32,64],[64,128],[128,256],[256,INF]` 等价。
SCALES = (0.0, 32.0, 64.0, 128.0, 256.0, 1e9)
IMAGE_HW = (640, 640)
FEATURE_SHAPES = [(160, 160), (80, 80), (40, 40), (20, 20)]
CENTER = 320.0


def _centers(shape, stride):
    """某层特征图的 anchor 中心（像素 xy，与 assigner 内部一致的半像素偏移）。"""
    h, w = shape
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) * stride
    cx, cy = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)


def _box(side, center=CENTER):
    half = side / 2.0
    return [center - half, center - half, center + half, center + half]


def _assign(boxes, labels, center_sampling=True):
    assigner = FCOSAssigner(
        num_classes=NUM_CLASSES,
        strides=STRIDES,
        scales=SCALES,
        center_sampling=center_sampling,
    )
    return assigner.assign(
        FEATURE_SHAPES, torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels), IMAGE_HW
    )


def _positive_levels(assigned):
    return [lvl for lvl, (labels, *_rest) in enumerate(assigned) if bool((labels > 0).any())]


def _positives(assigned, lvl):
    labels, bbox, reg, centerness = assigned[lvl]
    idx = (labels > 0).nonzero(as_tuple=True)[0]
    return idx, bbox[idx], reg[idx], centerness[idx]


def _total_positives(assigned):
    return sum(int((labels > 0).sum()) for labels, *_rest in assigned)


# ---------------------------------------------------------------------------
# 1. scales 是边长区间：16/32/64/128px 框分别落在官方预期的 level
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "side,expected_level",
    [(16.0, 0), (32.0, 1), (64.0, 2), (128.0, 3)],
    ids=["16px-level0", "32px-level1", "64px-level2", "128px-level3"],
)
def test_scales_use_edge_length_for_level_assignment(side, expected_level):
    box = _box(side)
    assigned = _assign([box], [0])

    assert _positive_levels(assigned) == [expected_level], (
        f"边长 {side}px 的框应只落在 level {expected_level}，"
        f"实际有正样本的层：{_positive_levels(assigned)}（修复前按面积过滤 + 逐层回退）"
    )

    idx, bbox, reg, centerness = _positives(assigned, expected_level)
    centers = _centers(FEATURE_SHAPES[expected_level], STRIDES[expected_level])
    in_box = (centers[idx, 0] > box[0]) & (centers[idx, 0] < box[2])
    in_box &= (centers[idx, 1] > box[1]) & (centers[idx, 1] < box[3])
    assert bool(in_box.all()), "正样本 anchor 必须严格在 GT 框内"
    gt = torch.tensor(box)
    assert torch.allclose(bbox, gt.expand_as(bbox))
    assert torch.isfinite(reg).all() and torch.isfinite(centerness).all()


# ---------------------------------------------------------------------------
# 2. min_pos 改为全局回退：只补 1 个框内正样本，log 距离只对 inside 候选计算
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_min_pos_fallback_is_global_and_inside_only():
    # 300px 边长不在任何 scale 区间（最大 [128,256)），修复前每层各回退 1 个。
    box = _box(300.0)
    assigned = _assign([box], [1])

    assert _total_positives(assigned) == 1, (
        "min_pos 应全局回退恰好 1 个正样本，实际总数：" f"{_total_positives(assigned)}"
    )
    (lvl,) = _positive_levels(assigned)
    idx, bbox, reg, centerness = _positives(assigned, lvl)
    centers = _centers(FEATURE_SHAPES[lvl], STRIDES[lvl])
    cx, cy = centers[idx[0], 0], centers[idx[0], 1]
    dist = torch.tensor([cx - box[0], cy - box[1], box[2] - cx, box[3] - cy])
    assert bool((dist > 0).all()), f"回退 anchor 必须在框内，实际距离 {dist.tolist()}"

    # 修复前对框外 anchor 用 clamp(min=1e-6) 兜底，会产生 log(1e-6/stride) ≈ -15 的极端目标。
    expected_reg = torch.log(dist / STRIDES[lvl] + 1e-8)
    assert torch.allclose(
        reg[0], expected_reg, atol=1e-5
    ), f"回退 reg 目标应为框内 log 距离，实际 {reg[0].tolist()}"
    assert float(reg[0].min()) > -10.0, "回退 log 目标不得出现框外极端负值"
    assert torch.isfinite(centerness[0]) and bool(centerness[0] > 0)
    assert torch.allclose(bbox[0], torch.tensor(box))


# ---------------------------------------------------------------------------
# 3. min_pos 不得覆盖其它 GT 已分配的正样本
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_min_pos_does_not_overwrite_other_gt_positives():
    box_a = _box(16.0)  # 正常分配：level0 上一片正样本
    box_b = _box(300.0)  # 无匹配 scale -> 全局回退 1 个

    assigned_a = _assign([box_a], [0])
    count_a_level0 = int((assigned_a[0][0] == 1).sum())
    assert count_a_level0 > 1

    assigned = _assign([box_a, box_b], [0, 1])
    # A 的正样本一个都不能被 B 的回退覆盖。
    assert int((assigned[0][0] == 1).sum()) == count_a_level0, "回退覆盖了其它 GT 已分配的正样本"
    # 总数 = A 原有正样本 + B 的 1 个回退正样本。
    assert _total_positives(assigned) == count_a_level0 + 1

    # B 的正样本不能与 A 的正样本落在同一 anchor。
    b_levels = [lvl for lvl, (labels, *_r) in enumerate(assigned) if (labels == 2).any()]
    assert len(b_levels) == 1
    b_idx = (assigned[b_levels[0]][0] == 2).nonzero(as_tuple=True)[0]
    a_idx = (assigned[b_levels[0]][0] == 1).nonzero(as_tuple=True)[0]
    assert not set(b_idx.tolist()) & set(a_idx.tolist())


# ---------------------------------------------------------------------------
# 4. 官方配置参数下 FCOSDetectionLoss 各层正样本数与目标正确
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fcos_loss_with_official_params_assigns_each_level():
    """受控 4 个框（16/32/64/128px）分别落在 level0/1/2/3，loss 有限且 num_pos 一致。"""
    boxes = [
        [32.0, 32.0, 48.0, 48.0],  # 16px @ level0
        [104.0, 104.0, 136.0, 136.0],  # 32px @ level1
        [168.0, 168.0, 232.0, 232.0],  # 64px @ level2
        [186.0, 186.0, 314.0, 314.0],  # 128px @ level3
    ]
    labels = [0, 1, 2, 0]
    image_hw = (320, 320)
    feature_shapes = [(80, 80), (40, 40), (20, 20), (10, 10)]
    assigner = FCOSAssigner(num_classes=NUM_CLASSES, strides=STRIDES, scales=SCALES)
    assigned = assigner.assign(
        feature_shapes,
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(labels),
        image_hw,
    )

    expected_boxes = [torch.tensor(boxes[0]), torch.tensor(boxes[1])]
    expected_boxes += [torch.tensor(boxes[2]), torch.tensor(boxes[3])]
    for lvl in range(len(STRIDES)):
        idx, bbox, reg, centerness = _positives(assigned, lvl)
        assert idx.numel() > 0, f"level {lvl} 必须有正样本"
        unique_boxes = torch.unique(bbox, dim=0)
        assert unique_boxes.shape[0] == 1, f"level {lvl} 的正样本应只属于 1 个 GT"
        assert torch.allclose(unique_boxes[0], expected_boxes[lvl])
        assert torch.isfinite(reg).all() and torch.isfinite(centerness).all()

    # 用同 shape 的预测跑 FCOSDetectionLoss：loss 有限，num_pos 与分配结果一致。
    torch.manual_seed(0)
    preds = {
        "cls": [torch.randn(1, NUM_CLASSES, h, w) for h, w in feature_shapes],
        "reg": [torch.randn(1, 4, h, w) for h, w in feature_shapes],
        "center": [torch.randn(1, 1, h, w) for h, w in feature_shapes],
    }
    batch = {
        "boxes": [torch.tensor(boxes, dtype=torch.float32)],
        "labels": [torch.tensor(labels)],
    }
    loss_fn = FCOSDetectionLoss(num_classes=NUM_CLASSES, strides=STRIDES, scales=SCALES)
    out = loss_fn(preds, batch, image_hw=image_hw)
    assert torch.isfinite(out["loss"])
    assert int(out["num_pos"].item()) == _total_positives(assigned)


# ---------------------------------------------------------------------------
# 5. center_sampling 语义保持不变（仍只收紧候选，不改变层级分配）
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_center_sampling_still_restricts_candidates():
    # 200px 在 level3 [128,256)（stride=32）：框内 anchor 跨度 4*stride 以上，
    # 因此部分框内 anchor 会超出 1.5*stride 的中心采样半径。
    box = _box(200.0)
    with_cs = _assign([box], [0])
    without_cs = _assign([box], [0], center_sampling=False)
    assert _positive_levels(with_cs) == _positive_levels(without_cs) == [3]
    assert _total_positives(with_cs) < _total_positives(without_cs)
