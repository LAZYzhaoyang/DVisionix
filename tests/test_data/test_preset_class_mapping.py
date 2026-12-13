# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-048 回归测试：公开数据集预设类别 id 连续重映射 + id2label/label2id + check_dataset 校验。
"""BUG-048 回归测试：公开数据集预设类别 id 连续重映射。

背景：公开数据集预设此前直接沿用数据集原生类别 id ——
COCO 检测为原始 ``category_id``（1..90 稀疏）、Cityscapes 分割为 ``labelIds``
（0..33 + 255）、ADE20K 分割为原生 id（0=未标注，1..150 为类别）。
这些 id 与 ``model.num_classes`` / 类别表顺序不一致 → 标签越界或 head 索引错乱
（``loss``/指标错乱或直接崩溃），且预设不暴露类别表，调用方无法断言映射。

本文件锁定修复后的契约：

- 每个预设暴露 ``classes``（连续顺序的类别名，下标即 label id）、
  ``id2label`` / ``label2id``（连续 label id ↔ 类别名）、``num_classes``，
  以及 ``raw_id_to_label``（数据集原生 id → 连续 label id；分割为 ignore 255）；
- 所有标注 labels ∈ ``[0, num_classes)``（分割 mask 只允许类别 id 或 ``ignore_index``）；
- 原生 id 集合由数据集自带 categories/labelIds 决定，未知原生 id 抛 ``AnnotationError``
  而不是静默保留/丢弃；
- ``tools/check_dataset.py --preset ...`` 复用同一套校验，越界 id 退出码非 0。

所有 fixture 均在 ``tmp_path`` 内构造，不联网、不依赖 ``project/data``。
"""

import json
import os
import sys
import types

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dvisionix.data.presets import (
    ADE20KDataset,
    CityscapesDataset,
    CocoDetectionDataset,
    ImageFolderDataset,
    VOCDetectionDataset,
    VOCSegmentationDataset,
)
from dvisionix.errors import AnnotationError

pytestmark = pytest.mark.unit

VOC_NAMES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

CITYSCAPES_NAMES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]


# ---------------------------------------------------------------------------
# fixture 构造工具
# ---------------------------------------------------------------------------


def _write_png(path: str, array: np.ndarray) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert cv2.imwrite(path, array), f"写入 PNG 失败: {path}"
    return path


def _write_image(path: str, size: int = 8) -> str:
    _write_png(path, np.full((size, size, 3), 127, dtype=np.uint8))
    return path


def _write_mask(path: str, values, size: int = 8) -> str:
    mask = np.zeros((size, size), dtype=np.uint8)
    flat = mask.reshape(-1)
    for index, value in enumerate(values):
        flat[index] = value
    return _write_png(path, mask)


def _make_coco_root(
    root: str,
    categories,
    annotations,
    *,
    images=None,
    split: str = "train",
    year: str = "2017",
) -> str:
    """构造最小 COCO 实例标注（``instances_<split><year>.json``）。"""
    ann_dir = os.path.join(root, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    if images is None:
        images = [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}]
    payload = {
        "info": {},
        "licenses": [],
        "type": "instances",
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }
    path = os.path.join(ann_dir, f"instances_{split}{year}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def _coco_ann(ann_id: int, image_id: int, category_id: int, bbox=(0, 0, 5, 5)) -> dict:
    x, y, w, h = bbox
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [x, y, w, h],
        "area": float(w * h),
        "iscrowd": 0,
    }


def _build_cityscapes_root(root: str, split: str = "train", mask_values=(0, 18, 19, 33, 255)):
    city = "aachen"
    image_name = f"{city}_000000_000000_leftImg8bit.png"
    mask_name = f"{city}_000000_000000_gtFine_labelIds.png"
    _write_image(os.path.join(root, "leftImg8bit", split, city, image_name))
    _write_mask(os.path.join(root, "gtFine", split, city, mask_name), mask_values)
    return root


def _build_ade20k_root(root: str, split: str = "train", mask_values=(0, 1, 150, 255)):
    _write_image(os.path.join(root, "images", split, "ADE_train_00000001.jpg"))
    _write_mask(os.path.join(root, "annotations", split, "ADE_train_00000001.png"), mask_values)
    return root


# ---------------------------------------------------------------------------
# 通用契约
# ---------------------------------------------------------------------------


def _assert_contiguous_contract(dataset, expected_classes) -> None:
    """断言预设暴露连续类别表 + id2label/label2id/num_classes 且三者自洽。"""
    assert dataset.classes == list(expected_classes)
    assert dataset.num_classes == len(expected_classes)
    assert dataset.id2label == {i: name for i, name in enumerate(expected_classes)}
    assert dataset.label2id == {name: i for i, name in enumerate(expected_classes)}
    assert sorted(dataset.label2id.values()) == list(range(dataset.num_classes))


# ---------------------------------------------------------------------------
# COCO 检测：稀疏 category_id（1/3/7）→ 连续 0-based
# ---------------------------------------------------------------------------


class TestCocoClassMapping:
    @pytest.fixture()
    def coco_root(self, tmp_path):
        root = str(tmp_path / "coco")
        _make_coco_root(
            root,
            categories=[
                {"id": 7, "name": "cat", "supercategory": "animal"},
                {"id": 1, "name": "person", "supercategory": "person"},
                {"id": 3, "name": "car", "supercategory": "vehicle"},
            ],
            annotations=[
                _coco_ann(1, 1, 7),
                _coco_ann(2, 1, 1),
                _coco_ann(3, 1, 3),
            ],
        )
        return root

    def test_sparse_category_ids_are_remapped_to_contiguous(self, coco_root):
        ds = CocoDetectionDataset(coco_root, train=True)

        # 连续顺序按**原始 category_id 升序**：1(person) -> 0, 3(car) -> 1, 7(cat) -> 2
        _assert_contiguous_contract(ds, ["person", "car", "cat"])
        assert ds.raw_id_to_label == {1: 0, 3: 1, 7: 2}
        assert ds.split == "train"

        labels = ds.samples[0]["labels"]
        assert labels.dtype == np.int64
        assert labels.tolist() == [2, 0, 1]
        assert int(labels.min()) >= 0 and int(labels.max()) < ds.num_classes

    def test_all_preset_labels_within_num_classes(self, coco_root):
        ds = CocoDetectionDataset(coco_root, train=True)
        for sample in ds.samples:
            labels = sample["labels"]
            assert labels.size == 0 or (labels.min() >= 0 and labels.max() < ds.num_classes)

    def test_categories_without_annotations_keep_contiguous_ids(self, coco_root):
        # 无标注的类别也必须出现在类别表中（id 连续），否则后续切分/推理类别错位
        ds = CocoDetectionDataset(coco_root, train=True)
        assert len(ds.classes) == 3

    def test_unknown_category_id_raises_annotation_error(self, tmp_path):
        root = str(tmp_path / "coco_bad")
        _make_coco_root(
            root,
            categories=[{"id": 1, "name": "person", "supercategory": "person"}],
            annotations=[_coco_ann(1, 1, 42)],
        )
        with pytest.raises(AnnotationError, match="42"):
            CocoDetectionDataset(root, train=True)

    def test_registry_build_exposes_mapping(self, coco_root):
        from dvisionix.data import build_dataset

        ds = build_dataset({"type": "coco", "root": coco_root, "train": True})
        assert ds.id2label[0] == "person"
        assert ds.num_classes == 3


# ---------------------------------------------------------------------------
# VOC 检测：XML 类别名 1..20 -> 0..19
# ---------------------------------------------------------------------------


def _fake_voc_detection(monkeypatch, samples):
    """用假 torchvision VOCDetection 替换真实数据集（不读磁盘 XML）。"""

    class _FakeVOCDetection:
        def __init__(self, root, year, image_set, download=False):
            self.root, self.year, self.image_set = root, year, image_set

        def __iter__(self):
            for image, target in samples:
                yield types.SimpleNamespace(filename=image), target

        def __len__(self):
            return len(samples)

    monkeypatch.setattr("torchvision.datasets.VOCDetection", _FakeVOCDetection)


def _voc_target(*names):
    return {
        "annotation": {
            "object": [
                {"name": name, "bndbox": {"xmin": "1", "ymin": "1", "xmax": "5", "ymax": "5"}}
                for name in names
            ]
        }
    }


class TestVOCDetectionClassMapping:
    @pytest.fixture()
    def voc_dataset(self, tmp_path, monkeypatch):
        _fake_voc_detection(
            monkeypatch,
            [("/tmp/voc_a.jpg", _voc_target("dog", "aeroplane"))],
        )
        return VOCDetectionDataset(str(tmp_path), train=True)

    def test_names_are_mapped_to_contiguous_zero_based(self, voc_dataset):
        ds = voc_dataset
        _assert_contiguous_contract(ds, VOC_NAMES)
        # 原始 XML 语义 id 为 1..20（VOC 官方约定），重映射后 0..19
        assert ds.raw_id_to_label == {index + 1: index for index in range(20)}
        labels = ds.samples[0]["labels"].tolist()
        assert labels == [VOC_NAMES.index("dog"), VOC_NAMES.index("aeroplane")]

    def test_unknown_object_name_raises_annotation_error(self, tmp_path, monkeypatch):
        _fake_voc_detection(monkeypatch, [("/tmp/voc_b.jpg", _voc_target("unicorn"))])
        with pytest.raises(AnnotationError, match="unicorn"):
            VOCDetectionDataset(str(tmp_path), train=True)


# ---------------------------------------------------------------------------
# Cityscapes：labelIds -> trainIds（0..18），其余 -> 255 ignore
# ---------------------------------------------------------------------------


class TestCityscapesClassMapping:
    @pytest.fixture()
    def cityscapes_dataset(self, tmp_path):
        root = _build_cityscapes_root(str(tmp_path / "cityscapes"))
        return CityscapesDataset(root, train=True)

    def test_mask_label_ids_are_remapped_to_train_ids(self, cityscapes_dataset):
        ds = cityscapes_dataset
        _assert_contiguous_contract(ds, CITYSCAPES_NAMES)
        assert ds.ignore_index == 255
        # 0..18 恒等；19..33（非 train 类）与 255（void）→ ignore 255
        assert ds.raw_id_to_label[0] == 0
        assert ds.raw_id_to_label[18] == 18
        assert ds.raw_id_to_label[19] == 255
        assert ds.raw_id_to_label[33] == 255
        assert ds.raw_id_to_label[255] == 255

        mask = ds[0]["mask"]
        assert mask.dtype == np.int64
        assert set(np.unique(mask).tolist()) == {0, 18, 255}
        allowed = set(range(ds.num_classes)) | {ds.ignore_index}
        assert set(np.unique(mask).tolist()) <= allowed

    def test_unknown_label_id_raises_annotation_error(self, tmp_path):
        root = _build_cityscapes_root(str(tmp_path / "cityscapes_bad"), mask_values=(0, 34))
        ds = CityscapesDataset(root, train=True)
        with pytest.raises(AnnotationError, match="34"):
            _ = ds[0]["mask"]


# ---------------------------------------------------------------------------
# ADE20K：0=未标注 -> 255 ignore，1..150 -> 0..149
# ---------------------------------------------------------------------------


class TestADE20KClassMapping:
    @pytest.fixture()
    def ade20k_dataset(self, tmp_path):
        root = _build_ade20k_root(str(tmp_path / "ade20k"))
        return ADE20KDataset(root, train=True)

    def test_native_ids_are_shifted_by_one_and_zero_is_ignored(self, ade20k_dataset):
        ds = ade20k_dataset
        assert len(ds.classes) == 150
        _assert_contiguous_contract(ds, ds.classes)  # 自洽性
        assert ds.num_classes == 150
        assert ds.ignore_index == 255
        assert ds.raw_id_to_label[0] == 255
        assert ds.raw_id_to_label[1] == 0
        assert ds.raw_id_to_label[150] == 149
        assert ds.id2label[0] == ds.classes[0]
        assert ds.id2label[149] == ds.classes[149]

        mask = ds[0]["mask"]
        assert mask.dtype == np.int64
        assert set(np.unique(mask).tolist()) == {255, 0, 149}
        allowed = set(range(ds.num_classes)) | {ds.ignore_index}
        assert set(np.unique(mask).tolist()) <= allowed

    def test_unknown_label_id_raises_annotation_error(self, tmp_path):
        root = _build_ade20k_root(str(tmp_path / "ade20k_bad"), mask_values=(1, 200))
        ds = ADE20KDataset(root, train=True)
        with pytest.raises(AnnotationError, match="200"):
            _ = ds[0]["mask"]


# ---------------------------------------------------------------------------
# VOC 分割：labelIds 0..20 保持 0-based，顺序与 classes 一致
# ---------------------------------------------------------------------------


class TestVOCSegmentationClassMapping:
    def _fake_voc_segmentation(self, monkeypatch, tmp_path, mask_path: str):
        image_path = _write_image(str(tmp_path / "voc_seg.jpg"))
        image = types.SimpleNamespace(filename=image_path)
        mask = types.SimpleNamespace(filename=mask_path)

        class _FakeVOCSegmentation:
            def __init__(self, root, year, image_set, download=False):
                self.image_set = image_set

            def __iter__(self):
                return iter([(image, mask)])

            def __len__(self):
                return 1

        monkeypatch.setattr("torchvision.datasets.VOCSegmentation", _FakeVOCSegmentation)

    def test_label_ids_stay_zero_based_and_match_classes_order(self, tmp_path, monkeypatch):
        mask_path = _write_mask(str(tmp_path / "voc_seg.png"), (0, 20, 255))
        self._fake_voc_segmentation(monkeypatch, tmp_path, mask_path)

        ds = VOCSegmentationDataset(str(tmp_path), train=True)
        expected = ["__background__"] + VOC_NAMES
        _assert_contiguous_contract(ds, expected)
        assert ds.raw_id_to_label == {index: index for index in range(21)} | {255: 255}
        assert ds.id2label[0] == "__background__"
        assert ds.id2label[20] == "tvmonitor"

        mask = ds[0]["mask"]
        assert mask.dtype == np.int64
        assert set(np.unique(mask).tolist()) == {0, 20, 255}

    def test_unknown_label_id_raises_annotation_error(self, tmp_path, monkeypatch):
        mask_path = _write_mask(str(tmp_path / "voc_seg_bad.png"), (0, 21))
        self._fake_voc_segmentation(monkeypatch, tmp_path, mask_path)
        ds = VOCSegmentationDataset(str(tmp_path), train=True)
        with pytest.raises(AnnotationError, match="21"):
            _ = ds[0]["mask"]


# ---------------------------------------------------------------------------
# 分类预设：连续类别表同样暴露 id2label/label2id
# ---------------------------------------------------------------------------


class TestClassificationPresetMapping:
    def test_imagefolder_exposes_contiguous_mapping(self, tmp_path):
        root = str(tmp_path)
        for index in range(2):
            _write_image(os.path.join(root, "train", f"class_{index}", f"a_{index}.png"))
        ds = ImageFolderDataset(root, train=True)
        _assert_contiguous_contract(ds, ["class_0", "class_1"])
        for sample in ds.samples:
            assert 0 <= sample["label"] < ds.num_classes


# ---------------------------------------------------------------------------
# check_dataset：--preset 模式复用校验（越界 id 退出码非 0）
# ---------------------------------------------------------------------------


def _run_check_dataset(argv, capsys):
    from tools import check_dataset

    capsys.readouterr()
    exit_code = check_dataset.main(argv)
    captured = capsys.readouterr()
    return exit_code, captured


def _parse_json(captured):
    return json.loads(captured.out)


class TestCheckDatasetPresetMode:
    def test_coco_preset_reports_mapping_and_passes(self, tmp_path, capsys):
        root = str(tmp_path / "coco")
        _make_coco_root(
            root,
            categories=[
                {"id": 7, "name": "cat", "supercategory": "animal"},
                {"id": 1, "name": "person", "supercategory": "person"},
            ],
            annotations=[_coco_ann(1, 1, 7), _coco_ann(2, 1, 1)],
        )
        exit_code, captured = _run_check_dataset(
            ["--preset", "coco", "--preset-root", root, "--preset-split", "train", "--json"],
            capsys,
        )
        assert exit_code == 0, captured.err
        report = _parse_json(captured)
        assert report["ok"] is True
        assert report["preset"] == "coco"
        assert report["num_classes"] == 2
        assert report["classes"] == ["person", "cat"]
        assert report["id2label"] == {"0": "person", "1": "cat"}
        assert report["raw_id_to_label"] == {"1": 0, "7": 1}
        assert report["class_distribution"] == {"person": 1, "cat": 1}
        assert report["errors"] == []

    def test_cityscapes_preset_reports_ignore_index(self, tmp_path, capsys):
        root = _build_cityscapes_root(str(tmp_path / "cityscapes"))
        exit_code, captured = _run_check_dataset(
            ["--preset", "cityscapes", "--preset-root", root, "--json"], capsys
        )
        assert exit_code == 0, captured.err
        report = _parse_json(captured)
        assert report["ok"] is True
        assert report["num_classes"] == 19
        assert report["ignore_index"] == 255
        assert report["ignored_pixels"] > 0
        assert set(report["class_distribution"]) == set(CITYSCAPES_NAMES)

    def test_out_of_range_labels_fail_with_nonzero_exit(self, tmp_path, capsys, monkeypatch):
        """即使预设映射被绕开，check_dataset 也必须独立判定越界（防御性校验）。"""

        def _bad_build_samples(self, annotation_file):
            self.classes = ["person", "cat"]
            self.num_classes = 2
            self.id2label = {0: "person", 1: "cat"}
            self.label2id = {"person": 0, "cat": 1}
            self.raw_id_to_label = {1: 0, 7: 1}
            return [
                {
                    "image": "a.jpg",
                    "boxes": np.zeros((2, 4), dtype=np.float32),
                    "labels": np.asarray([0, 7], dtype=np.int64),
                }
            ]

        monkeypatch.setattr(CocoDetectionDataset, "_build_samples", _bad_build_samples)
        root = str(tmp_path / "coco_bad_labels")
        os.makedirs(os.path.join(root, "annotations"), exist_ok=True)
        exit_code, captured = _run_check_dataset(
            ["--preset", "coco", "--preset-root", root, "--json"], capsys
        )
        assert exit_code == 1
        report = _parse_json(captured)
        assert report["ok"] is False
        assert any("7" in error for error in report["errors"])

    def test_unknown_label_id_mask_fails_with_nonzero_exit(self, tmp_path, capsys):
        root = _build_cityscapes_root(str(tmp_path / "cityscapes_bad"), mask_values=(0, 34))
        exit_code, captured = _run_check_dataset(
            ["--preset", "cityscapes", "--preset-root", root, "--json"], capsys
        )
        assert exit_code == 1
        report = _parse_json(captured)
        assert report["ok"] is False
        assert any("34" in error for error in report["errors"])

    def test_missing_preset_root_fails(self, capsys, tmp_path):
        exit_code, captured = _run_check_dataset(
            ["--preset", "coco", "--preset-root", str(tmp_path / "nope"), "--json"], capsys
        )
        assert exit_code == 1
        report = _parse_json(captured)
        assert report["ok"] is False

    def test_preset_and_spec_are_mutually_exclusive(self, tmp_path):
        from tools import check_dataset

        spec = tmp_path / "dvx.yaml"
        spec.write_text("root: .\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            check_dataset.main(
                ["--spec", str(spec), "--preset", "coco", "--preset-root", str(tmp_path)]
            )
