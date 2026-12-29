# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 四类确定性正向验收（替代旧 project/data 验收；不依赖/不改写工业原件）。
"""Deterministic v2 acceptance for the four legacy data shapes.

The retired v1 real-data suite scanned `project/data/{cls,det,multicls,seg}`
(historical counts 2210 / 1646 / 2458 / 766 with fixed class orders).  Per the
approved S1-D switch, tests use deterministic project-shaped tmp fixtures for
the positive acceptance (counts/class order/boxes/masks/void/task routing) and
do not depend on industrial data; the public minimal COIL-20/COCO8 subsets and
read-only industrial hashes are recorded separately in cutover evidence.
"""

from __future__ import annotations

import json

import pytest

from dvisionix.data import DVXDataset
from dvisionix.data.spec import build_v2_dataset
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit

CLS_CLASSES = ["幻影灰", "新卡其白", "科技灰"]
DET_CLASSES = ["7", "C", "MAX"]
SEG_CLASSES = ["__background__", "bumper", "grille"]
MULTI_TASKS = [
    {"name": "licence", "path": "licence", "classes": ["无", "长牌照"]},
    {"name": "logo", "path": "logo", "classes": ["一体奇瑞标"]},
]


def _cls_case(tmp_path):
    root = tmp_path / "data"
    for class_index, class_name in enumerate(CLS_CLASSES):
        for index in range(3):
            write_image(
                root / class_name / f"{class_index}_{index}.jpg",
                color=(class_index * 60 + index, 1, 2),
            )
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "cls",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": CLS_CLASSES,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.67, "val": 0.33},
                "seed": 42,
            },
        },
    )
    return spec, root


def _det_case(tmp_path):
    root = tmp_path / "data"
    fixtures = {
        "a": [
            {"label": "7", "shape_type": "rectangle", "points": [[1, 1], [8, 6]]},
            {"label": "C", "shape_type": "rectangle", "points": [[2, 2], [6, 5]]},
        ],
        "b": [{"label": "MAX", "shape_type": "rectangle", "points": [[3, 3], [9, 8]]}],
        "c": [],
        "d": [{"label": "C", "shape_type": "rectangle", "points": [[1, 2], [5, 7]]}],
    }
    for index, (name, shapes) in enumerate(fixtures.items()):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 30, 5, 5))
        (root / f"{name}.json").write_text(
            json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": shapes}), encoding="utf-8"
        )
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "det",
            "root": "data",
            "source": {
                "format": "labelme",
                "layout": "labelme",
                "labelme": {"shape_types": ["rectangle"]},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["box"]},
            "classes": DET_CLASSES,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
            },
        },
    )
    return spec, root


def _seg_case(tmp_path):
    root = tmp_path / "data"
    base = [[1, 1], [10, 1], [10, 8], [1, 8]]
    void = [[4, 3], [7, 3], [7, 6], [4, 6]]
    fixtures = {
        "a": [
            {"label": "bumper", "shape_type": "polygon", "points": base},
            {"label": "__ignore__", "shape_type": "polygon", "points": void},
        ],
        "b": [{"label": "grille", "shape_type": "polygon", "points": base}],
        "c": [],
        "d": [
            {"label": "bumper", "shape_type": "polygon", "points": base},
            {"label": "grille", "shape_type": "polygon", "points": void},
        ],
    }
    for index, (name, shapes) in enumerate(fixtures.items()):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 20, 3, 4))
        (root / f"{name}.json").write_text(
            json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": shapes}), encoding="utf-8"
        )
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "seg",
            "root": "data",
            "source": {
                "format": "labelme",
                "layout": "labelme",
                "labelme": {"shape_types": ["polygon"]},
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["polygon"], "ignore_index": 255},
            "classes": SEG_CLASSES,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
            },
        },
    )
    return spec, root


def _multicls_case(tmp_path):
    root = tmp_path / "data"
    for task, classes in (("licence", ["无", "长牌照"]), ("logo", ["一体奇瑞标"])):
        for class_name in classes:
            for index in range(2):
                write_image(root / task / class_name / f"{class_name}_{index}.jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "multicls",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": MULTI_TASKS,
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
            },
        },
    )
    return spec, root


def test_cls_scan(tmp_path):
    spec, _ = _cls_case(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.classes == tuple(CLS_CLASSES)
    assert len(dataset.records) == 9
    assert dataset.report["counts"]["record_class_counts"] == {
        "幻影灰": 3,
        "新卡其白": 3,
        "科技灰": 3,
    }
    assert dataset.data_type == "classification"
    # 值/图形/元数据：媒体尺寸、记录标签 ID 与 folder 原生 meta 的实测。
    assert {(record.media.width, record.media.height) for record in dataset.records} == {(8, 6)}
    by_id = dataset.records_by_id()
    assert by_id["幻影灰/0_0"].class_id == 0
    assert by_id["新卡其白/1_1"].class_id == 1
    assert by_id["科技灰/2_2"].class_id == 2
    assert dataset.native_meta["幻影灰/0_0"] == {"class_name": "幻影灰"}
    assert dataset.native_meta["科技灰/2_2"] == {"class_name": "科技灰"}


def test_det_scan(tmp_path):
    spec, _ = _det_case(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.classes == tuple(DET_CLASSES)
    assert len(dataset.records) == 4
    report = dataset.report["counts"]
    assert report["box_class_counts"] == {"7": 1, "C": 2, "MAX": 1}
    assert report["box_samples"] == 3
    assert sum(1 for record in dataset.records if not record.annotations) == 1
    assert dataset.data_type == "detection"
    # 框坐标/类别 ID 与 LabelMe 源原生诊断的实测。
    by_id = dataset.records_by_id()
    assert [(ann.class_id, ann.xyxy) for ann in by_id["a"].annotations] == [
        (0, (1.0, 1.0, 8.0, 6.0)),
        (1, (2.0, 2.0, 6.0, 5.0)),
    ]
    assert [(ann.class_id, ann.xyxy) for ann in by_id["b"].annotations] == [
        (2, (3.0, 3.0, 9.0, 8.0))
    ]
    assert by_id["c"].annotations == ()
    assert [(ann.class_id, ann.xyxy) for ann in by_id["d"].annotations] == [
        (1, (1.0, 2.0, 5.0, 7.0))
    ]
    assert dataset.native_meta["a"]["shape_count"] == 2
    assert dataset.native_meta["c"]["shape_count"] == 0
    assert all(meta["skipped_shapes"] == 0 for meta in dataset.native_meta.values())
    assert all(meta["image_size_mismatch"] is None for meta in dataset.native_meta.values())


def test_seg_scan(tmp_path):
    spec, _ = _seg_case(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.classes == tuple(SEG_CLASSES)
    assert len(dataset.records) == 4
    counts = dataset.report["counts"]
    assert counts["polygon_class_counts"] == {"bumper": 2, "grille": 2}
    assert counts["ignore_polygon_count"] == 1
    assert counts["polygon_samples"] == 3
    assert dataset.ignore_index == 255
    # 多边形顶点/类别/void 标记、原生诊断与公开 mask 值/形状/ dtype 的实测。
    by_id = dataset.records_by_id()
    a_annotations = by_id["a"].annotations
    assert len(a_annotations) == 2
    assert a_annotations[0].class_id == 1 and a_annotations[0].ignore is False
    assert a_annotations[0].points[0] == (1.0, 1.0)
    assert a_annotations[1].class_id is None and a_annotations[1].ignore is True
    assert a_annotations[1].points[0] == (4.0, 3.0)
    assert [(ann.class_id, ann.ignore) for ann in by_id["b"].annotations] == [(2, False)]
    assert by_id["c"].annotations == ()
    assert [(ann.class_id, ann.ignore) for ann in by_id["d"].annotations] == [
        (1, False),
        (2, False),
    ]
    assert dataset.native_meta["a"]["ignore_segment_count"] == 1
    assert dataset.native_meta["b"]["ignore_segment_count"] == 0

    split_of = {sample_id: split for split, ids in dataset.splits.items() for sample_id in ids}
    view = DVXDataset(spec, split=split_of["a"])
    index = next(i for i, ref in enumerate(view.refs) if ref.rel_path == "a.jpg")
    mask = view[index]["mask"]
    assert mask.shape == (12, 16) and str(mask.dtype) == "int64"
    assert mask[2, 2] == 1
    assert mask[4, 5] == 255
    assert mask[0, 0] == 0


def test_multicls_scan(tmp_path):
    spec, _ = _multicls_case(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.task_names == ("licence", "logo")
    assert dataset.task_num_classes == {"licence": 2, "logo": 1}
    assert len(dataset.records) == 6
    assert dataset.report["counts"]["record_class_counts"] == {
        "licence:无": 2,
        "licence:长牌照": 2,
        "logo:一体奇瑞标": 2,
    }
    by_id = dataset.records_by_id()
    assert (by_id["licence/无/无_0"].task, by_id["licence/无/无_0"].class_id) == (
        "licence",
        0,
    )
    assert (
        by_id["licence/长牌照/长牌照_0"].task,
        by_id["licence/长牌照/长牌照_0"].class_id,
    ) == ("licence", 1)
    assert (
        by_id["logo/一体奇瑞标/一体奇瑞标_0"].task,
        by_id["logo/一体奇瑞标/一体奇瑞标_0"].class_id,
    ) == (
        "logo",
        0,
    )
    assert dataset.native_meta["licence/无/无_0"] == {"class_name": "无"}
    assert {(record.media.width, record.media.height) for record in dataset.records} == {(8, 6)}


@pytest.mark.parametrize(
    "kind,expected_total,expected_splits",
    [
        pytest.param("cls", 9, {"train": 6, "val": 3}, id="cls"),
        pytest.param("det", 4, {"train": 2, "val": 2}, id="det"),
        pytest.param("multicls", 6, {"train": 3, "val": 3}, id="multicls"),
        pytest.param("seg", 4, {"train": 2, "val": 2}, id="seg"),
    ],
)
def test_real_data_splits(tmp_path, kind, expected_total, expected_splits):
    image_hw = {"cls": (6, 8), "det": (12, 16), "multicls": (6, 8), "seg": (12, 16)}[kind]
    spec, _ = {
        "cls": _cls_case,
        "det": _det_case,
        "multicls": _multicls_case,
        "seg": _seg_case,
    }[
        kind
    ](tmp_path)
    dataset = build_v2_dataset(spec)
    assert len(dataset.records) == expected_total
    assert {name: len(ids) for name, ids in dataset.splits.items()} == expected_splits
    covered = [sample_id for ids in dataset.splits.values() for sample_id in ids]
    assert sorted(covered) == sorted(dataset.sample_ids)
    # public dataset view accepts the spec and exposes splits
    view = DVXDataset(spec, split="train")
    assert len(view) == expected_splits["train"]
    assert view.split_result.version == 2
    sample = view[0]
    assert sample["image"].shape == (*image_hw, 3)
    assert str(sample["image"].dtype) == "uint8"
