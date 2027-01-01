# -*- coding: utf-8 -*-
"""``yolo_ltrb_nms`` 图外解码定向单测（手算 raw；契约 §3 检测规则）。

测试直接调用 ``dvx_runtime._yolo.decode_batch``，不经过包夹具；raw 用少量
手写值构造，期望值按契约逐条手算。所有固定分数取 sigmoid(0)=0.5 等精确值。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dvx_runtime import _yolo
from dvx_runtime._errors import DVXRuntimeError

CLASSES = ["a", "b"]


def _params(
    *,
    strides=(4, 8),
    score_threshold=0.5,
    iou_threshold=1.0,
    max_detections=100,
    topk_per_level=1000,
):
    names = [f"cls_{index}" for index in range(len(strides))]
    regs = [f"reg_{index}" for index in range(len(strides))]
    return {
        "cls_outputs": names,
        "reg_outputs": regs,
        "strides": list(strides),
        "topk_per_level": topk_per_level,
        "score_threshold": score_threshold,
        "iou_threshold": iou_threshold,
        "max_detections": max_detections,
        "grid_offset": 0.5,
        "nms_iou_epsilon": 1e-8,
        "geometry": {
            "scale": "processed_hw_over_original_hw",
            "offset_hw": [0, 0],
            "letterbox": False,
        },
    }


def _raw(*, batch=1, size=8, strides=(4, 8), classes=2, fill=-12.0):
    raw = {}
    for level, stride in enumerate(strides):
        h = w = size // stride
        raw[f"cls_{level}"] = np.full((batch, classes, h, w), fill, dtype=np.float32)
        raw[f"reg_{level}"] = np.zeros((batch, 4, h, w), dtype=np.float32)
    return raw


def _set_cls(raw, level, x, y, class_id, value, *, size=8, stride=4, classes=2, sample=0):
    raw[f"cls_{level}"][sample, class_id, y, x] = np.float32(value)


def _set_reg(raw, level, x, y, ltrb, *, size=8, stride=4, sample=0):
    raw[f"reg_{level}"][sample, :, y, x] = np.asarray(ltrb, dtype=np.float32)


def _decode(raw, params, *, original_hws=((5, 7),), size=8, classes=CLASSES, first_index=0):
    return _yolo.decode_batch(
        raw,
        params=params,
        classes=classes,
        first_index=first_index,
        original_hws=[list(item) for item in original_hws],
        size=size,
    )


def _assert_boxes(actual, expected):
    assert isinstance(actual, list) and len(actual) == len(expected)
    for row, want in zip(actual, expected):
        assert len(row) == 4
        for got, ref in zip(row, want):
            assert isinstance(got, float) and math.isfinite(got)
            assert got == pytest.approx(ref, rel=1e-6, abs=1e-6)


def _sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def test_empty_candidates_return_three_empty_lists():
    raw = _raw(batch=2)
    params = _params()
    out = _decode(raw, params, original_hws=((5, 7), (4, 6)))
    assert out == [
        {"boxes": [], "scores": [], "labels": []},
        {"boxes": [], "scores": [], "labels": []},
    ]


def test_score_threshold_is_inclusive_and_sigmoid_applies():
    raw = _raw()
    _set_cls(raw, 0, 0, 0, 0, 0.0)  # sigmoid(0) == 0.5 exactly
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5))
    kept = _decode(raw, _params(score_threshold=0.5))
    assert len(kept) == 1
    assert kept[0]["labels"] == [0]
    assert kept[0]["scores"] == [pytest.approx(0.5, abs=1e-7)]
    _assert_boxes(kept[0]["boxes"], [[0.0, 0.0, 3.5, 2.5]])
    dropped = _decode(raw, _params(score_threshold=0.51))
    assert dropped == [{"boxes": [], "scores": [], "labels": []}]


def test_per_level_topk_ties_use_flatten_index_ascending_and_location_major_order():
    raw = _raw()
    raw["cls_0"][:] = np.float32(0.0)  # every (location, class) scores exactly 0.5
    raw["reg_0"][:] = np.float32(0.1)
    out = _decode(raw, _params(topk_per_level=4))
    result = out[0]
    # (y*w+x)*C+c flatten: flat 0..3 are (loc0,c0),(loc0,c1),(loc1,c0),(loc1,c1)
    # with loc0=(x=0,y=0) -> center (2,2), loc1=(x=1,y=0) -> center (6,2);
    # reg 0.1*stride4 = 0.4.
    assert result["labels"] == [0, 1, 0, 1]
    assert result["scores"] == [pytest.approx(0.5, abs=1e-7)] * 4
    _assert_boxes(
        result["boxes"],
        [
            [1.4, 1.0, 2.1, 1.5],
            [1.4, 1.0, 2.1, 1.5],
            [4.9, 1.0, 5.6, 1.5],
            [4.9, 1.0, 5.6, 1.5],
        ],
    )
    only_first = _decode(raw, _params(topk_per_level=1))[0]
    assert only_first["labels"] == [0]
    assert only_first["scores"] == [pytest.approx(0.5, abs=1e-7)]
    _assert_boxes(only_first["boxes"], [[1.4, 1.0, 2.1, 1.5]])


def test_cross_level_ties_order_by_level_before_flatten_index():
    raw = _raw(strides=(4, 8))
    _set_cls(raw, 0, 0, 0, 0, 0.0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5))
    _set_cls(raw, 1, 0, 0, 0, 0.0)
    _set_reg(raw, 1, 0, 0, (0.25, 0.25, 0.25, 0.25))
    result = _decode(raw, _params(strides=(4, 8), topk_per_level=1))[0]
    assert result["labels"] == [0, 0]
    assert result["scores"] == [pytest.approx(0.5, abs=1e-7)] * 2
    # level 0 box: center (2,2) +/- 0.5*4=2 -> [0,0,4,4]
    # level 1 box: center (4,4) +/- 0.25*8=2 -> [2,2,6,6]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 3.5, 2.5], [1.75, 1.25, 5.25, 3.75]])


def test_same_class_nms_suppresses_and_cross_class_is_kept():
    raw = _raw()
    _set_cls(raw, 0, 0, 0, 0, 2.0)
    _set_cls(raw, 0, 0, 0, 1, 2.0)
    _set_cls(raw, 0, 1, 0, 0, 1.0)
    raw["reg_0"][:] = np.float32(2.0)  # all three boxes clip to (0,0,8,8)
    high = _sigmoid(2.0)
    low = _sigmoid(1.0)
    result = _decode(raw, _params(iou_threshold=0.5))[0]
    assert result["labels"] == [0, 1]
    assert result["scores"] == [pytest.approx(high, abs=1e-6)] * 2
    # restored: x=8/(8/7)=7 -> clip W-1=6; y=8/(8/5)=5 -> clip H-1=4
    _assert_boxes(result["boxes"], [[0.0, 0.0, 6.0, 4.0], [0.0, 0.0, 6.0, 4.0]])
    loose = _decode(raw, _params(iou_threshold=1.0))[0]
    assert loose["labels"] == [0, 1, 0]
    assert loose["scores"] == [
        pytest.approx(high, abs=1e-6),
        pytest.approx(high, abs=1e-6),
        pytest.approx(low, abs=1e-6),
    ]
    _assert_boxes(
        loose["boxes"],
        [[0.0, 0.0, 6.0, 4.0], [0.0, 0.0, 6.0, 4.0], [0.0, 0.0, 6.0, 4.0]],
    )


def test_max_detections_truncates_after_sort_order():
    raw = _raw()
    _set_cls(raw, 0, 0, 0, 0, 2.0)
    _set_cls(raw, 0, 0, 0, 1, 2.0)
    _set_cls(raw, 0, 1, 0, 0, 1.0)
    raw["reg_0"][:] = np.float32(2.0)
    result = _decode(raw, _params(iou_threshold=1.0, max_detections=1))[0]
    assert result["labels"] == [0]
    assert result["scores"] == [pytest.approx(_sigmoid(2.0), abs=1e-6)]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 6.0, 4.0]])


# ---------------------------------------------------------------------------
# P3-2 回归：连续面积不加 1、max_coord 为当前单图全局裁剪后最大值、FP32 几何
# ---------------------------------------------------------------------------
def test_nms_uses_continuous_area_not_plus_one_pixel_area():
    """连续面积 IoU=0.5；按 (w+1)(h+1) / 交点+1 计算则为 10/15=0.6667，阈值 0.6 会误抑制。"""
    raw = _raw(strides=(4,), classes=1)
    # A: 中心(6,6) -> [6,2,8,6]（2x4，面积 8）
    _set_cls(raw, 0, 1, 1, 0, 2.0)
    _set_reg(raw, 0, 1, 1, (0.0, 1.0, 0.5, 0.0))
    # B: 中心(6,2) -> [6,2,7,6]（1x4，面积 4）；交集 1x4=4
    _set_cls(raw, 0, 1, 0, 0, 1.0)
    _set_reg(raw, 0, 1, 0, (0.0, 0.0, 0.25, 1.0))
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.6),
        original_hws=((8, 8),),
        classes=["a"],
    )[0]
    # 连续 IoU = 4/(8+4-4) = 0.5 <= 0.6 -> B 保留（+1 像素面积 10/15 > 0.6 会误抑制）。
    assert result["labels"] == [0, 0]
    assert result["scores"] == [
        pytest.approx(_sigmoid(2.0), abs=1e-7),
        pytest.approx(_sigmoid(1.0), abs=1e-7),
    ]
    _assert_boxes(result["boxes"], [[6.0, 2.0, 7.0, 6.0], [6.0, 2.0, 7.0, 6.0]])


def test_nms_uses_continuous_area_not_plus_one_box_area():
    """同一几何框面积 4：连续 IoU=1 抑制；面积各 +1 后 4/(5+5-4)=0.6667 < 0.8 不抑制。"""
    raw = _raw(strides=(4,), classes=1)
    # 两个不同网格位置（中心 (6,6) 与 (6,2)）都算出完全相同的框 [6,2,7,6]。
    _set_cls(raw, 0, 1, 1, 0, 2.0)
    _set_reg(raw, 0, 1, 1, (0.0, 1.0, 0.25, 0.0))
    _set_cls(raw, 0, 1, 0, 0, 1.0)
    _set_reg(raw, 0, 1, 0, (0.0, 0.0, 0.25, 1.0))
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.8),
        original_hws=((8, 8),),
        classes=["a"],
    )[0]
    assert result["labels"] == [0]
    assert result["scores"] == [pytest.approx(_sigmoid(2.0), abs=1e-7)]
    _assert_boxes(result["boxes"], [[6.0, 2.0, 7.0, 6.0]])


def test_max_coord_uses_all_retained_classes_for_class_offsets():
    """max_coord 取单图全部保留候选最大值；若按类取（class1 max=1）会误抑制跨类候选 B。"""
    raw = _raw(strides=(4,), classes=2)
    # class0: 中心(2,2) -> [0,0,8,8]；class1: 中心(6,2) -> [0,0,1,1]
    _set_cls(raw, 0, 0, 0, 0, 3.0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 1.5, 1.5))
    _set_cls(raw, 0, 1, 0, 1, 2.0)
    _set_reg(raw, 0, 1, 0, (1.5, 0.5, -1.25, -0.25))
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.01),
        original_hws=((8, 8),),
    )[0]
    # 正确：max_coord=8 -> label1 offset=1*(8+1)=9 -> B shifted [9,9,10,10] 与 A 无交集 -> 保留。
    # 按类：class1 max=1 -> offset=2 -> B shifted [2,2,3,3] 与 A 的 IoU=1/64=0.015625 > 0.01 -> 误抑制。
    assert result["labels"] == [0, 1]
    assert result["scores"] == [
        pytest.approx(_sigmoid(3.0), abs=1e-7),
        pytest.approx(_sigmoid(2.0), abs=1e-7),
    ]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 7.0, 7.0], [0.0, 0.0, 1.0, 1.0]])


def test_max_coord_is_global_across_levels_for_class_offsets():
    """max_coord 跨层取全局最大值；若按层取（level1 max=4）会误抑制 class1 候选 B。"""
    raw = _raw(strides=(4, 8), classes=2)
    # level0 class0: 中心(2,2) -> [0,0,8,8]；level1 class1: 中心(4,4) -> [2,2,4,4]
    _set_cls(raw, 0, 0, 0, 0, 3.0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 1.5, 1.5))
    _set_cls(raw, 1, 0, 0, 1, 2.0)
    _set_reg(raw, 1, 0, 0, (0.25, 0.25, 0.0, 0.0), stride=8)
    result = _decode(
        raw,
        _params(strides=(4, 8), iou_threshold=0.01),
        original_hws=((8, 8),),
    )[0]
    # 正确：max_coord=8 -> label1 offset=9 -> B shifted [11,11,13,13] 无交集 -> 保留。
    # 按层：level1 max=4 -> offset=5 -> B shifted [7,7,9,9] 与 A 的 IoU=1/(64+4-1)=1/67 > 0.01 -> 误抑制。
    assert result["labels"] == [0, 1]
    assert result["scores"] == [
        pytest.approx(_sigmoid(3.0), abs=1e-7),
        pytest.approx(_sigmoid(2.0), abs=1e-7),
    ]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 7.0, 7.0], [2.0, 2.0, 4.0, 4.0]])


def test_clip_to_S_before_inverse_scale_and_global_max_coord():
    """框先裁到 [0,S] 再参与 max_coord/NMS；逆变换是除以 scale_hw 后再裁到原图界。"""
    raw = _raw(strides=(4,), classes=2)
    # class0: 中心(2,2) -> raw [-6,-6,10,10] 裁到 [0,0,8,8]；class1: 中心(6,2) -> [0,0,1,1]
    _set_cls(raw, 0, 0, 0, 0, 3.0)
    _set_reg(raw, 0, 0, 0, (2.0, 2.0, 2.0, 2.0))
    _set_cls(raw, 0, 1, 0, 1, 2.0)
    _set_reg(raw, 0, 1, 0, (1.5, 0.5, -1.25, -0.25))
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.01),
        original_hws=((16, 16),),
    )[0]
    # 裁剪后 max_coord=8 -> label1 offset=9 -> B 保留；逆变换除 scale_hw=(8/16,8/16)=0.5：
    # A [0,0,8,8]/0.5=[0,0,16,16] 再裁到原图 [0,15] -> [0,0,15,15]；
    # B [0,0,1,1]/0.5=[0,0,2,2]。
    assert result["labels"] == [0, 1]
    assert result["scores"] == [
        pytest.approx(_sigmoid(3.0), abs=1e-7),
        pytest.approx(_sigmoid(2.0), abs=1e-7),
    ]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 15.0, 15.0], [0.0, 0.0, 2.0, 2.0]])


def test_clip_to_S_before_nms_changes_suppression():
    """先裁 [0,S] 再 NMS：不裁剪会把同分类 IoU 从 0.25 降到 0.0816，阈值 0.15 下误保留 B。"""
    raw = _raw(strides=(4,), classes=1)
    # A：中心(2,2) -> raw [-4,-4,10,10] 裁到 [0,0,8,8]；B：中心(6,2) -> [4,0,8,4]。
    _set_cls(raw, 0, 0, 0, 0, 3.0)
    _set_reg(raw, 0, 0, 0, (1.5, 1.5, 2.0, 2.0))
    _set_cls(raw, 0, 1, 0, 0, 2.0)
    _set_reg(raw, 0, 1, 0, (0.5, 0.5, 0.5, 0.5))
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.15),
        original_hws=((8, 8),),
        classes=["a"],
    )[0]
    # 裁剪后 A=[0,0,8,8]、B=[4,0,8,4]：交集 16、并集 64 -> IoU=0.25 > 0.15，B 被抑制。
    # 若未先裁：A=(-4,-4,10,10)：交集 16、并集 196 -> IoU=0.0816 <= 0.15，B 会误保留。
    assert result["labels"] == [0]
    assert result["scores"] == [pytest.approx(_sigmoid(3.0), abs=1e-7)]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 7.0, 7.0]])


def test_batch_samples_use_per_image_max_coord_for_class_offsets():
    """batch=2：max_coord 按每张图各自保留候选计算；共享另一图更小的 max 会误抑制图1候选。"""
    raw = _raw(batch=2, strides=(4,), classes=2)
    # 图0：class0/class1 均 [0,0,2,2]（max_coord=2）→ offset=3，class1 保留。
    _set_cls(raw, 0, 0, 0, 0, 2.0, sample=0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.0, 0.0), sample=0)
    _set_cls(raw, 0, 0, 0, 1, 1.0, sample=0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.0, 0.0), sample=0)
    # 图1：class0 [0,0,8,8]（max_coord=8）；class1 [0,0,1,1] → offset=9，保留。
    _set_cls(raw, 0, 0, 0, 0, 3.0, sample=1)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 1.5, 1.5), sample=1)
    _set_cls(raw, 0, 1, 0, 1, 2.0, sample=1)
    _set_reg(raw, 0, 1, 0, (1.5, 0.5, -1.25, -0.25), sample=1)
    out = _decode(
        raw,
        _params(strides=(4,), iou_threshold=0.01),
        original_hws=((8, 8), (8, 8)),
    )
    # 图0：offset=1*(2+1)=3 -> class1 shifted [3,3,5,5] 与 class0 [0,0,2,2] 无交集。
    assert out[0]["labels"] == [0, 1]
    assert out[0]["scores"] == [
        pytest.approx(_sigmoid(2.0), abs=1e-7),
        pytest.approx(_sigmoid(1.0), abs=1e-7),
    ]
    _assert_boxes(out[0]["boxes"], [[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0]])
    # 图1：自己的 max_coord=8 -> offset=9 -> class1 保留；若误用图0 的 max_coord=2
    # （或按类 class1 max=1）则 offset=3/2，shifted 落进 class0 [0,0,8,8]，IoU=1/64 > 0.01 误抑制。
    assert out[1]["labels"] == [0, 1]
    assert out[1]["scores"] == [
        pytest.approx(_sigmoid(3.0), abs=1e-7),
        pytest.approx(_sigmoid(2.0), abs=1e-7),
    ]
    _assert_boxes(out[1]["boxes"], [[0.0, 0.0, 7.0, 7.0], [0.0, 0.0, 1.0, 1.0]])


def test_geometry_uses_float32_arithmetic_exactly():
    """输出几何按 FP32 运算：4/(float32(8/7))=3.499999761581421（float64 会得 3.5）。"""
    raw = _raw(strides=(4,), classes=1)
    _set_cls(raw, 0, 0, 0, 0, 0.0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5))  # [0,0,4,4]
    result = _decode(
        raw,
        _params(strides=(4,), iou_threshold=1.0),
        original_hws=((3, 7),),
        classes=["a"],
    )[0]
    scale_w = np.float32(8 / 7)
    scale_h = np.float32(8 / 3)
    expected_x2 = float(np.float32(4.0) / scale_w)
    expected_y2 = float(np.float32(4.0) / scale_h)
    assert expected_x2 != 3.5
    assert result["labels"] == [0]
    assert result["scores"] == [0.5]
    assert result["boxes"] == [[0.0, 0.0, expected_x2, expected_y2]]


def test_zero_offsets_scale_hw_and_original_bounds_clip():
    raw = _raw()
    _set_cls(raw, 0, 0, 0, 0, 0.0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5))
    result = _decode(raw, _params(), original_hws=((3, 4),))[0]
    # box [0,0,4,4] / (S/W=2, S/H=8/3) = [0,0,2,1.5] then clip [0,3]/[0,2]
    _assert_boxes(result["boxes"], [[0.0, 0.0, 2.0, 1.5]])


def test_batch_samples_are_decoded_independently_with_request_indices():
    raw = _raw(batch=2)
    _set_cls(raw, 0, 0, 0, 0, 0.0, sample=0)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5), sample=0)
    out = _decode(
        raw,
        _params(),
        original_hws=((5, 7), (6, 4)),
        first_index=3,
    )
    assert out[0]["labels"] == [0]
    assert out[1] == {"boxes": [], "scores": [], "labels": []}


def test_full_four_level_stride_route_with_s64():
    size = 64
    raw = _raw(size=size, strides=(4, 8, 16, 32), classes=3)
    _set_cls(raw, 0, 0, 0, 0, 0.0, size=size, stride=4, classes=3)
    _set_reg(raw, 0, 0, 0, (0.5, 0.5, 0.5, 0.5), size=size, stride=4)
    params = _params(strides=(4, 8, 16, 32))
    result = _decode(
        raw,
        params,
        size=size,
        classes=["a", "b", "c"],
        original_hws=((31, 53),),
    )[0]
    assert result["labels"] == [0]
    assert result["scores"] == [pytest.approx(0.5, abs=1e-7)]
    # center (2,2), reg 0.5*4=2 -> box [0,0,4,4]; /(64/53, 64/31)
    _assert_boxes(result["boxes"], [[0.0, 0.0, 4 * 53 / 64, 4 * 31 / 64]])


def test_rejects_missing_output_wrong_grid_and_wrong_original_hw():
    raw = _raw()
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, _params(), original_hws=((5, 7), (4, 4)))
    assert excinfo.value.stage == "postprocess"
    assert excinfo.value.field in {"original_hw", "raw.cls_0", "raw.reg_0"}

    bad = _raw()
    del bad["reg_1"]
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(bad, _params())
    assert excinfo.value.field == "raw.reg_1"

    wrong_grid = _raw()
    wrong_grid["cls_0"] = np.zeros((1, 2, 3, 3), dtype=np.float32)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(wrong_grid, _params())
    assert excinfo.value.field == "raw.cls_0"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, _params(), classes=None)
    assert excinfo.value.field == "resources/classes.json"
