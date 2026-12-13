# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-014 回归测试：分割 void 多边形（__ignore__）消费 spec.ignore_index。
"""BUG-014 回归测试：分割 ``parse.labelme.void_labels`` 与 ``spec.ignore_index``。

修复前：``parse.labelme.ignore_labels`` 把所有 ``__ignore__`` / ``__background__``
形状直接丢弃，``DVXDataset._rasterize`` 又写死 ``background=0`` → ``spec.ignore_index``
空转，void 像素根本不存在；``__background__`` 形状也不会变成 void。

修复后的语义（锁定本文件）：

- ``ParseConfig.labelme_void_labels`` 默认 ``("__ignore__",)``，与
  ``labelme_ignore_labels`` 区分：命中 void_labels 的 ``polygon`` 记录到
  ``SampleRef.ignore_segments``（不做类别映射、不参与未知类别检查）；只命中
  ``ignore_labels`` 的标签（默认 ``__background__``）仍按旧语义丢弃；
  ``void_labels`` 优先于 ``ignore_labels``；
- ``DVXDataset._rasterize`` 先用背景 0 画类别多边形，再把 ``ignore_segments`` 以
  ``spec.ignore_index``（默认 255）覆盖上去（后写覆盖先写、void 优先）；
  没有 void 形状时掩码与旧行为一致（不会凭空出现 ``ignore_index`` 像素）；
- ``DVXDataset.ignore_index`` 只读属性暴露 ``spec.ignore_index``；
- labelme 检测路径行为不变（不产生 ``ignore_segments``）。

全部夹具用 ``tmp_path`` + numpy + cv2 现场生成，只读扫描，不依赖 ``project/data``。
"""

import json

import cv2
import numpy as np
import pytest

from dvisionix.data import DVXDataset
from dvisionix.data.spec.scan import SampleRef, scan_samples
from dvisionix.data.spec.schema import (
    DVXDatasetSpec,
    ParseConfig,
    SplitConfig,
    load_spec,
)
from dvisionix.errors import DatasetSpecError

pytestmark = pytest.mark.unit

SEG_CLASSES = ["__background__", "cat"]
IMAGE_SIZE = 8


# ---------------------------------------------------------------------------
# 夹具辅助
# ---------------------------------------------------------------------------


def _write_image(path, height=IMAGE_SIZE, width=IMAGE_SIZE):
    """写一张真实可解码的小图（用 imencode 避免非 ASCII 路径写入失败）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(path.suffix.lower(), image)
    assert ok, f"cv2.imencode 失败: {path}"
    path.write_bytes(buffer.tobytes())
    return path


def _shape(label, shape_type, points):
    """构造一个 labelme shape 字典。"""
    return {"label": label, "shape_type": shape_type, "points": points}


def _polygon(label, points):
    """构造多边形 shape。"""
    return _shape(label, "polygon", points)


def _rect(label, x1, y1, x2, y2):
    """构造两点矩形 shape。"""
    return _shape(label, "rectangle", [[x1, y1], [x2, y2]])


def _write_labelme(path, shapes, height=IMAGE_SIZE, width=IMAGE_SIZE):
    """写一个手写 labelme JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": path.with_suffix(".jpg").name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def _write_spec_yaml(
    tmp_path,
    root,
    *,
    data_type="segmentation",
    classes=SEG_CLASSES,
    labelme=None,
    ignore_index=255,
):
    """写一份 dvx_dataset.yaml（splits 用 ratio=1.0 全进 train）。"""
    payload = {
        "version": 1,
        "data_type": data_type,
        "layout": "labelme",
        "root": str(root),
        "classes": list(classes),
        "splits": {"mode": "ratio", "ratio": {"train": 1.0}, "seed": 42, "stratify": "none"},
    }
    if data_type == "segmentation":
        payload["seg_mode"] = "semantic"
        payload["ignore_index"] = ignore_index
    if labelme is not None:
        payload["parse"] = {"labelme": labelme}
    spec_path = tmp_path / "dvx_dataset.yaml"
    import yaml

    spec_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), "utf-8")
    return str(spec_path)


def _make_spec(tmp_path, root, *, classes=SEG_CLASSES, parse=None, ignore_index=255):
    """直接构造 segmentation spec（不起 yaml 文件）。"""
    return DVXDatasetSpec(
        version=1,
        data_type="segmentation",
        layout="labelme",
        root=str(root),
        classes=list(classes),
        tasks=None,
        splits=SplitConfig(mode="ratio", ratio={"train": 1.0}, seed=42, stratify="none"),
        parse=parse or ParseConfig(),
        seg_mode="semantic",
        ignore_index=ignore_index,
        spec_path=str(tmp_path / "dvx_dataset.yaml"),
    )


def _write_seg_sample(root, shapes):
    """写一张图 + 一个 JSON（根目录 ``A/x.jpg``）。"""
    _write_image(root / "A" / "x.jpg")
    _write_labelme(root / "A" / "x.json", shapes)


def _standard_shapes():
    """类别多边形 cat + ``__ignore__`` 多边形（覆盖左上）+ ``__background__`` 多边形。"""
    return [
        # cat 前景：覆盖 (1,1)-(6,6)
        _polygon("cat", [[1, 1], [6, 1], [6, 6], [1, 6]]),
        # void：覆盖左上 (0,0)-(3,3)，与 cat 重叠区域按 void 优先
        _polygon("__ignore__", [[0, 0], [3, 0], [3, 3], [0, 3]]),
        # __background__ 形状：仍在 ignore_labels 中 → 直接丢弃（不得变成 void）
        _polygon("__background__", [[0, 6], [3, 6], [3, 7], [0, 7]]),
    ]


# ---------------------------------------------------------------------------
# schema / scan：void_labels 字段与 ignore_segments
# ---------------------------------------------------------------------------


class TestVoidLabelsSchema:
    def test_default_void_labels_excludes_background(self):
        parse = ParseConfig()
        assert parse.labelme_void_labels == ("__ignore__",)
        # 默认 ignore_labels 仍同时包含 __ignore__ / __background__（向后兼容）
        assert parse.labelme_ignore_labels == ("__ignore__", "__background__")

    def test_yaml_default_and_override(self, tmp_path):
        root = tmp_path / "data"
        root.mkdir()
        spec = load_spec(_write_spec_yaml(tmp_path, root))
        assert spec.parse.labelme_void_labels == ("__ignore__",)

        spec_path = _write_spec_yaml(
            tmp_path,
            root,
            labelme={"void_labels": ["__void_a__", "__void_b__"]},
        )
        spec = load_spec(spec_path)
        assert spec.parse.labelme_void_labels == ("__void_a__", "__void_b__")

    @pytest.mark.parametrize(
        "bad_value",
        ["__ignore__", 3, {"__ignore__": True}, ["ok", 3]],
    )
    def test_yaml_invalid_void_labels_raises(self, tmp_path, bad_value):
        root = tmp_path / "data"
        root.mkdir()
        spec_path = _write_spec_yaml(tmp_path, root, labelme={"void_labels": bad_value})
        with pytest.raises(DatasetSpecError):
            load_spec(spec_path)


class TestScanVoidSegments:
    def test_scan_records_ignore_segments_only_for_void_labels(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, _standard_shapes())
        spec = _make_spec(tmp_path, root)

        refs = scan_samples(spec)

        assert len(refs) == 1
        ref = refs[0]
        # 类别多边形只有 cat（id=1），__ignore__ / __background__ 都不进 segments
        assert len(ref.segments) == 1
        assert ref.segment_labels.tolist() == [1]
        # void 多边形只含 __ignore__（坐标未做类别映射）
        assert ref.ignore_segments is not None and len(ref.ignore_segments) == 1
        void_points = np.asarray(ref.ignore_segments[0])
        assert void_points.dtype == np.float32
        np.testing.assert_allclose(void_points, [[0, 0], [3, 0], [3, 3], [0, 3]])
        assert ref.meta["ignore_segment_count"] == 1
        # 丢弃的标签不计入跳过数（保持旧行为）
        assert ref.meta["skipped_shapes"] == 0
        assert ref.meta["shape_count"] == 1

    def test_scan_without_void_shapes_keeps_none(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, [_polygon("cat", [[1, 1], [6, 1], [6, 6], [1, 6]])])
        spec = _make_spec(tmp_path, root)

        ref = scan_samples(spec)[0]

        assert ref.ignore_segments is None
        assert ref.meta["ignore_segment_count"] == 0
        assert ref.meta["skipped_shapes"] == 0

    def test_void_labels_override_ignore_labels(self, tmp_path):
        # __custom_void__ 不在 ignore_labels 里：命中 void_labels 时必须保留，
        # 不得当作未登记类别报错
        root = tmp_path / "data"
        _write_seg_sample(root, [_polygon("__custom_void__", [[0, 0], [3, 0], [3, 3]])])
        spec = _make_spec(
            tmp_path,
            root,
            parse=ParseConfig(
                labelme_ignore_labels=("__background__",),
                labelme_void_labels=("__ignore__", "__custom_void__"),
            ),
        )

        ref = scan_samples(spec)[0]

        assert len(ref.ignore_segments) == 1
        assert ref.segments == []

    def test_explicit_void_labels_take_precedence_over_ignore(self, tmp_path):
        # 同时出现在 ignore_labels 与 void_labels 中 → 按 void 处理（void 优先）
        root = tmp_path / "data"
        _write_seg_sample(root, [_polygon("__ignore__", [[0, 0], [3, 0], [3, 3]])])
        spec = _make_spec(
            tmp_path,
            root,
            parse=ParseConfig(
                labelme_ignore_labels=("__ignore__",),
                labelme_void_labels=("__ignore__",),
            ),
        )

        ref = scan_samples(spec)[0]

        assert len(ref.ignore_segments) == 1

    def test_detection_path_unchanged(self, tmp_path):
        # 检测路径不产生 ignore_segments；ignore 标签仍直接丢弃
        root = tmp_path / "data"
        _write_image(root / "A" / "x.jpg")
        _write_labelme(
            root / "A" / "x.json",
            [
                _rect("cat", 1, 1, 4, 4),
                _rect("__ignore__", 1, 1, 2, 2),
                _rect("__background__", 2, 2, 3, 3),
            ],
        )
        payload = {
            "version": 1,
            "data_type": "detection",
            "layout": "labelme",
            "root": str(root),
            "classes": ["cat"],
            "splits": {"mode": "ratio", "ratio": {"train": 1.0}, "seed": 42},
        }
        import yaml

        spec_path = tmp_path / "det.yaml"
        spec_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), "utf-8")
        spec = load_spec(str(spec_path))

        ref = scan_samples(spec)[0]

        assert ref.ignore_segments is None
        assert ref.boxes.shape == (1, 4)
        assert ref.labels.tolist() == [0]
        assert ref.meta["skipped_shapes"] == 0

    def test_ignore_segment_default_none(self):
        # SampleRef 字段默认 None：无标注的数据类型/旧扫描结果不需要改动
        ref = SampleRef(image_path="/tmp/x.jpg", rel_path="x.jpg")
        assert ref.ignore_segments is None


# ---------------------------------------------------------------------------
# DVXDataset：void 像素消费 spec.ignore_index
# ---------------------------------------------------------------------------


class TestDatasetIgnoreIndex:
    def test_mask_void_uses_spec_ignore_index(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, _standard_shapes())
        spec = _make_spec(tmp_path, root)
        dataset = DVXDataset(spec, split="train")
        mask = dataset[0]["mask"]

        assert mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert mask.dtype == np.int64
        # void 覆盖左上 (0,0)-(3,3)，且覆盖了与 cat 的重叠区域
        assert mask[0, 0] == 255
        assert mask[3, 3] == 255
        assert mask[2, 1] == 255
        # cat 前景在 void 区域之外仍然是类别 1
        assert mask[5, 5] == 1
        assert mask[6, 1] == 1
        # __background__ 形状被丢弃 → 该区域保持背景 0，绝不能变成 255
        assert mask[7, 0] == 0
        assert not np.any(mask[6:8, 0:3] == 255)
        # 不存在其它越界值
        assert set(np.unique(mask).tolist()) <= {0, 1, 255}

    def test_mask_void_uses_custom_ignore_index(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, _standard_shapes())
        spec = _make_spec(tmp_path, root, ignore_index=250)
        dataset = DVXDataset(spec, split="train")

        mask = dataset[0]["mask"]

        assert dataset.ignore_index == 250
        assert mask[0, 0] == 250 and mask[3, 3] == 250
        assert not np.any(mask == 255)
        # 前景/背景不受自定义 ignore_index 影响
        assert mask[5, 5] == 1 and mask[7, 0] == 0

    def test_mask_without_void_matches_old_behavior(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, [_polygon("cat", [[1, 1], [6, 1], [6, 6], [1, 6]])])
        spec = _make_spec(tmp_path, root)
        dataset = DVXDataset(spec, split="train")

        mask = dataset[0]["mask"]

        assert dataset.ignore_index == 255
        assert set(np.unique(mask).tolist()) == {0, 1}
        assert mask.dtype == np.int64
        # 旧行为：背景 0、前景 1、无 255
        assert mask[0, 0] == 0 and mask[5, 5] == 1

    def test_mask_empty_annotation_is_background(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, [])
        spec = _make_spec(tmp_path, root)

        mask = DVXDataset(spec, split="train")[0]["mask"]

        assert np.all(mask == 0)
        assert mask.dtype == np.int64

    def test_ignore_index_from_yaml_spec(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, _standard_shapes())
        spec = load_spec(_write_spec_yaml(tmp_path, root, ignore_index=254))

        assert spec.ignore_index == 254
        assert DVXDataset(spec, split="train").ignore_index == 254

    def test_ignore_index_is_read_only(self, tmp_path):
        root = tmp_path / "data"
        _write_seg_sample(root, [])
        spec = _make_spec(tmp_path, root)
        dataset = DVXDataset(spec, split="train")

        with pytest.raises(AttributeError):
            dataset.ignore_index = 0

    def test_void_and_class_overlap_follows_void_priority(self, tmp_path):
        # 顺序敏感：void 后写覆盖类别。同一文件里 void 在类别之前标注时应先铺类别；
        # 因为 void 是“第二阶段”栅格化，与标注顺序无关，永远覆盖类别。
        root = tmp_path / "data"
        _write_seg_sample(
            root,
            [
                _polygon("__ignore__", [[0, 0], [5, 0], [5, 5], [0, 5]]),
                _polygon("cat", [[2, 2], [7, 2], [7, 7], [2, 7]]),
            ],
        )
        spec = _make_spec(tmp_path, root)
        mask = DVXDataset(spec, split="train")[0]["mask"]

        assert mask[3, 3] == 255  # 重叠区域 void 优先
        assert mask[6, 6] == 1  # 仅 cat 覆盖的区域仍是前景
        assert mask[1, 1] == 255
