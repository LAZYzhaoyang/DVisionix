# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-043 回归测试：letterbox/padding 的 pad offset 进入 PreprocessMeta 并参与反变换。
"""BUG-043 回归测试：letterbox/padding 的几何反变换。

修复前 ``PreprocessMeta`` 没有 padding 偏移字段、``BoxSyncPad`` 也不写 meta：

- 带左/上 padding 的 letterbox 输入：检测框反变换只按 scale 缩放，框整体偏移；
- 只有 padding（无 resize）时：预处理层按 ``processed/original`` 兜底出错误的 scale；
- 分割 mask 反变换把 padding 一起 resize 回原图，类别边界整体错位。

修复后 ``PreprocessMeta.pad_left/pad_top`` 记录 offset，反变换先减 offset 再除 scale，
mask 先裁掉 padding 再 resize（``docs/contracts/07-inference.md`` C-INF-02/C-INF-10）。
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from dvisionix.data.transforms import (
    BaseTransform,
    BoxSyncPad,
    BoxSyncResize,
    ImageNormalize,
    ToTensor,
    TransformPipeline,
)
from dvisionix.inference import PreprocessMeta, PreprocessPipeline, PreprocessSpec
from dvisionix.inference.predictors import DetectionPredictor, SegmentationPredictor

#: 原图尺寸 (H, W)（刻意非正方形）
ORIG_HW = (40, 60)
#: 原图中的白色矩形（原图 xyxy）——既是检测 GT 也是分割的类别 1 区域
BOX = (10, 8, 30, 25)
#: 1.1x resize 后的尺寸
RESIZED_HW = (44, 66)
#: letterbox 目标尺寸
TARGET_HW = (100, 100)
#: 非对称 padding 偏移（左/上不为 0）
PAD_LEFT, PAD_TOP = 5, 9
#: 白->黑过渡允许的几何误差（像素）
TOLERANCE = 1.0


def _image(orig_hw=ORIG_HW, box=BOX) -> np.ndarray:
    """黑底 + 白色矩形的确定性 RGB 图像（矩形外侧像素为 0）。"""
    height, width = orig_hw
    image = np.zeros((height, width, 3), dtype=np.uint8)
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = 255
    return image


class _LetterboxPad(BaseTransform):
    """测试用 letterbox pad：左/上各留 ``pad_left``/``pad_top``，其余补右/下。

    该变换只负责几何与 meta 协议（与 ``BoxSyncPad`` 的 meta 约定一致），
    用来模拟「自定义 letterbox 流水线」；被测代码是 ``PreprocessPipeline`` +
    ``Predictor`` 的反变换。
    """

    name = "test_letterbox_pad"

    def __init__(self, size, pad_left: int, pad_top: int):
        self.size = size
        self.pad_left = int(pad_left)
        self.pad_top = int(pad_top)

    def __call__(self, sample):
        image = sample["image"]
        height, width = image.shape[:2]
        th, tw = self.size
        pad_h, pad_w = th - height, tw - width
        if self.pad_top > pad_h or self.pad_left > pad_w:
            raise ValueError("测试 pad 偏移超过所需 padding")
        sample["image"] = np.pad(
            image,
            (
                (self.pad_top, pad_h - self.pad_top),
                (self.pad_left, pad_w - self.pad_left),
                (0, 0),
            ),
            constant_values=0,
        )
        meta = sample.get("meta") or {}
        meta["pad_left"] = self.pad_left
        meta["pad_top"] = self.pad_top
        sample["meta"] = meta
        return sample


def _with_normalize(ops) -> TransformPipeline:
    """在几何噪声之后补归一化 + ToTensor，构成可喂给 Predictor 的推理流水线。"""
    return TransformPipeline(list(ops) + [ImageNormalize(), ToTensor(keys=("image",))])


def _letterbox_pipeline() -> TransformPipeline:
    """resize 1.1 倍 -> 非对称 letterbox pad -> 归一化。"""
    return _with_normalize(
        [
            BoxSyncResize(size=RESIZED_HW),
            _LetterboxPad(TARGET_HW, pad_left=PAD_LEFT, pad_top=PAD_TOP),
        ]
    )


def _box_sync_pad_pipeline(**pad_kwargs) -> TransformPipeline:
    """用官方 ``BoxSyncPad`` 实现同一套 letterbox。"""
    return _with_normalize([BoxSyncResize(size=RESIZED_HW), BoxSyncPad(TARGET_HW, **pad_kwargs)])


def _prep(pipeline: TransformPipeline) -> PreprocessPipeline:
    """显式 pipeline 的推理预处理（spec 只承载任务/尺寸元信息）。"""
    spec = PreprocessSpec(task_type="segmentation", image_size=TARGET_HW[0])
    return PreprocessPipeline(spec, pipeline=pipeline)


class _WhiteBoxDetector(nn.Module):
    """不学习的 stub 检测器：前向透传，decode 从通道 0 找出白色矩形（处理后像素坐标）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def decode(
        self,
        preds,
        image_hw,
        score_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        max_detections: int = 100,
    ):
        ys, xs = torch.nonzero(preds[0, 0] > 0.0, as_tuple=True)
        assert ys.numel() > 0 and xs.numel() > 0, "预处理后应能看到白色矩形"
        boxes = torch.tensor(
            [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32
        )
        return [boxes], [torch.tensor([0.9])], [torch.tensor([1])]


class _FixedBoxDetector(nn.Module):
    """返回固定「处理后」框的 stub 检测器（用于无 padding 回归对照）。"""

    def __init__(self, boxes: torch.Tensor) -> None:
        super().__init__()
        self.boxes = boxes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def decode(self, preds, image_hw, **kwargs):
        count = len(self.boxes)
        return (
            [self.boxes],
            [torch.ones(count)],
            [torch.zeros(count, dtype=torch.long)],
        )


class _WhiteBoxSegmenter(nn.Module):
    """不学习的 stub 分割器：通道 0 白色区域为类别 1，其余为类别 0。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        white = (x[:, 0:1] > 0.0).float()
        return torch.cat([(1.0 - white) * 10.0, white * 10.0], dim=1)


def _detect(pipeline: TransformPipeline) -> np.ndarray:
    predictor = DetectionPredictor(
        _WhiteBoxDetector(),
        "detection",
        device="cpu",
        image_size=TARGET_HW[0],
        preprocess=_prep(pipeline),
    )
    return predictor.predict(_image()).boxes


def _segment(pipeline: TransformPipeline):
    predictor = SegmentationPredictor(
        _WhiteBoxSegmenter(),
        "segmentation",
        device="cpu",
        image_size=TARGET_HW[0],
        preprocess=_prep(pipeline),
    )
    return predictor.predict(_image())


def _class_bbox(mask: np.ndarray, class_id: int = 1) -> np.ndarray:
    """类别图里某类别的像素外接框（xyxy，边界 = 最后一个像素下标 + 1）。"""
    ys, xs = np.nonzero(np.asarray(mask) == class_id)
    assert ys.size > 0 and xs.size > 0, f"mask 中缺少类别 {class_id}"
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def _assert_box_close(actual, expected=BOX, tolerance: float = TOLERANCE) -> None:
    """框坐标逐元素误差不超过 ``tolerance`` 像素。"""
    actual = np.asarray(actual, dtype=np.float32).reshape(4)
    expected = np.asarray(expected, dtype=np.float32).reshape(4)
    error = np.abs(actual - expected)
    assert error.max() <= tolerance, (
        f"框反变换误差 {error.max():.2f}px 超过 {tolerance}px："
        f"actual={actual.tolist()} expected={expected.tolist()}"
    )


def test_letterbox_detection_box_inverse_uses_pad_offset():
    """左/上 pad 非 0 时，检测框必须先减 offset 再除 scale。"""
    boxes = _detect(_letterbox_pipeline())
    assert boxes.shape == (1, 4)
    _assert_box_close(boxes[0])


def test_letterbox_mask_inverse_crops_padding_before_resize():
    """分割 mask 先裁掉 padding 再最近邻 resize，类别边界与原图对齐。"""
    result = _segment(_letterbox_pipeline())
    assert result.mask.shape == ORIG_HW
    assert result.mask.dtype == np.int64
    _assert_box_close(_class_bbox(result.mask))


def test_pad_only_pipeline_records_identity_scale():
    """只有 padding（无 resize）时 scale 必须是 1：否则兜底 scale 会放大/偏移框。"""
    pipeline = _with_normalize([BoxSyncPad(TARGET_HW)])
    tensor, meta = _prep(pipeline)(_image())
    assert tuple(tensor.shape) == (1, 3, *TARGET_HW)
    assert meta.processed_size == TARGET_HW
    assert meta.original_size == ORIG_HW
    assert meta.scale == pytest.approx((1.0, 1.0))
    assert (meta.pad_left, meta.pad_top) == (0, 0)
    _assert_box_close(_detect(pipeline)[0])


def test_box_sync_pad_records_asymmetric_offset_for_inverse():
    """官方 ``BoxSyncPad`` 支持左/上偏移，并把 offset 写进 meta 供反变换使用。"""
    pipeline = _box_sync_pad_pipeline(pad_left=PAD_LEFT, pad_top=PAD_TOP)
    _, meta = _prep(pipeline)(_image())
    assert (meta.pad_left, meta.pad_top) == (PAD_LEFT, PAD_TOP)
    assert meta.original_size == ORIG_HW
    assert meta.processed_size == TARGET_HW
    assert meta.scale == pytest.approx((1.1, 1.1))
    _assert_box_close(_detect(pipeline)[0])
    _assert_box_close(_class_bbox(_segment(pipeline).mask))


def test_no_pad_pipeline_inverse_regression():
    """无 padding 的预设流水线：offset 为 0，反变换公式与修复前完全一致。"""
    prep = PreprocessPipeline.from_task("detection", 64)
    _, meta = prep(_image())
    assert (meta.pad_left, meta.pad_top) == (0, 0)

    proc_box = torch.tensor([[10.0, 12.0, 20.0, 24.0]])
    predictor = DetectionPredictor(
        _FixedBoxDetector(proc_box), "detection", device="cpu", image_size=64
    )
    boxes = predictor.predict(_image()).boxes
    sh, sw = meta.scale  # 处理后 / 原图
    expected = proc_box.numpy() / np.array([sw, sh, sw, sh], dtype=np.float32)
    expected[:, 0::2] = np.clip(expected[:, 0::2], 0.0, ORIG_HW[1] - 1)
    expected[:, 1::2] = np.clip(expected[:, 1::2], 0.0, ORIG_HW[0] - 1)
    _assert_box_close(boxes[0], expected=expected[0], tolerance=1e-4)


def test_preprocess_meta_pad_defaults_and_serialization():
    """``PreprocessMeta`` 新增字段必须默认 0（旧构造方式不变）且可序列化。"""
    meta = PreprocessMeta(original_size=(40, 60), processed_size=(100, 100), scale=(1.0, 1.0))
    assert (meta.pad_left, meta.pad_top) == (0, 0)
    payload = meta.to_dict()
    assert payload["pad_left"] == 0
    assert payload["pad_top"] == 0
