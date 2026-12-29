# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 来源适配（folder/csv/jsonl/yolo/labelme）与公开解析原语回归。
"""v2 source adapter + public primitive tests.

Replaces the v1 scan_labelme/scan_folder_per_class/scan_samples tests with the
single v2 reader (``build_v2_dataset``/``load_spec``).  ``parse_labelme_file``
and ``polygons_to_mask`` remain public primitives and are covered directly.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from dvisionix.data import SampleRef as PublicSampleRef
from dvisionix.data.parsers import parse_labelme_file, polygons_to_mask
from dvisionix.data.parsers.labelme import parse_labelme_file as parse_labelme_file_impl
from dvisionix.data.spec import SampleRef, build_v2_dataset, load_spec
from dvisionix.data.spec.classes import ClassTable
from dvisionix.data.spec.refs import SampleRef as RefsSampleRef
from dvisionix.errors import AnnotationError, DatasetSpecError
from tests.test_data._v2_helpers import write_image as _write_image
from tests.test_data._v2_helpers import write_yaml

pytestmark = pytest.mark.unit


def write_image(path, *, size=(16, 12), color=(1, 2, 3)):
    """Deterministic image with the labelme default coordinate space (16x12)."""
    return _write_image(path, size=size, color=color)


def _write_labelme(path, shapes, *, width=16, height=12, **extra):
    payload = {"imageWidth": width, "imageHeight": height, "shapes": shapes}
    payload.update(extra)
    path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _rect(label, x1, y1, x2, y2):
    return {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}


def _poly(label, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _folder_spec(
    tmp_path,
    *,
    layout="per_class",
    classes=("cat", "dog"),
    recursive=True,
    splits=None,
    name="dvx.yaml",
):
    payload = {
        "version": 2,
        "name": "folder",
        "root": "data",
        "source": {
            "format": "folder",
            "layout": layout,
            "recursive": recursive,
            "image_ext": [".jpg", ".png"],
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]} if layout == "per_class" else {"annotations": []},
    }
    if layout == "per_class":
        payload["classes"] = list(classes)
    if splits is not None:
        payload["splits"] = splits
    return write_yaml(tmp_path / name, payload)


def _labelme_spec(
    tmp_path,
    *,
    annotation="box",
    classes=("cat", "dog"),
    recursive=True,
    labelme=None,
    splits=None,
    name="dvx.yaml",
):
    payload = {
        "version": 2,
        "name": "labelme",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "recursive": recursive,
            "image_ext": [".jpg", ".png"],
            "labelme": {
                "shape_types": ["rectangle" if annotation == "box" else "polygon"],
                **(labelme or {}),
            },
        },
        "media": {"type": "image"},
        "semantics": {"annotations": [annotation]},
        "classes": list(classes),
    }
    if splits is not None:
        payload["splits"] = splits
    return write_yaml(tmp_path / name, payload)


# ---------------------------------------------------------------------------
# public primitives (preserved)
# ---------------------------------------------------------------------------


def test_sample_ref_defaults_are_independent():
    """公开 SampleRef 默认值/可独立变更 meta；顶层、spec、refs 三入口同一类型。"""
    assert PublicSampleRef is SampleRef is RefsSampleRef
    first = SampleRef(image_path="/tmp/a.jpg", rel_path="a.jpg")
    second = SampleRef(image_path="/tmp/b.jpg", rel_path="b.jpg")

    assert first.task is None and first.label is None
    assert first.boxes is None and first.labels is None
    assert first.segments is None and first.segment_labels is None
    assert first.ann_path is None and first.image_size is None
    assert first.ignore_segments is None
    assert first.meta == {}
    assert first.meta is not second.meta


def test_parse_labelme_file_returns_contract_tuple(tmp_path):
    path = tmp_path / "a.json"
    _write_labelme(
        path,
        [
            _poly("cat", [[1, 1], [5, 1], [5, 5]]),
            _rect("dog", 2, 2, 8, 8),
            {"label": "cat", "shape_type": "circle", "points": [[1, 1], [2, 2]]},
        ],
    )
    table = ClassTable(["cat", "dog"])
    result = parse_labelme_file(str(path), table, ("__background__",), ("rectangle", "polygon"))
    polygons, polygon_labels, box_labels, skipped = result
    again = parse_labelme_file_impl(str(path), table, ("__background__",), ("rectangle", "polygon"))
    assert len(again[0]) == 1 and np.allclose(again[0][0], polygons[0])
    assert again[1:] == result[1:]
    assert len(polygons) == 1 and polygons[0].shape == (3, 2)
    assert polygon_labels == [0]
    assert box_labels == [1]
    assert skipped == 1


def test_parse_labelme_file_missing_file(tmp_path):
    with pytest.raises(AnnotationError) as excinfo:
        parse_labelme_file(str(tmp_path / "missing.json"), ClassTable(["cat"]), (), ("rectangle",))
    assert "不存在" in str(excinfo.value)


def test_polygons_to_mask_fills_label_and_dtype():
    polygons = [np.asarray([[1, 1], [5, 1], [5, 5], [1, 5]], dtype=np.float32)]
    mask = polygons_to_mask(polygons, [2], 8, 8, background=0)
    assert mask.dtype == np.int64 and mask.shape == (8, 8)
    assert set(np.unique(mask).tolist()) == {0, 2}
    assert mask[3, 3] == 2


def test_polygons_to_mask_later_polygon_overwrites_earlier():
    first = np.asarray([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32)
    second = np.asarray([[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.float32)
    mask = polygons_to_mask([first, second], [1, 2], 8, 8, background=0)
    assert mask[1, 1] == 1 and mask[4, 4] == 2


def test_polygons_to_mask_clips_out_of_bounds_and_extreme_coordinates():
    polygon = np.asarray(
        [[-1000, -1000], [1000, -1000], [1000, 1000], [-1000, 1000]], dtype=np.float32
    )
    mask = polygons_to_mask([polygon], [1], 8, 8, background=0)
    assert set(np.unique(mask).tolist()) == {1}


def test_polygons_to_mask_empty_returns_full_background():
    mask = polygons_to_mask([], [], 6, 8, background=0)
    assert mask.shape == (6, 8) and mask.dtype == np.int64 and mask.sum() == 0


def test_polygons_to_mask_rounds_float_coordinates():
    polygon = np.asarray([[1.4, 1.6], [5.4, 1.6], [5.4, 5.6], [1.4, 5.6]], dtype=np.float32)
    mask = polygons_to_mask([polygon], [1], 8, 8)
    assert mask[2, 1] == 1


@pytest.mark.parametrize(
    "polygons,labels,height,width,error",
    [
        ([np.zeros((3, 2))], [], 8, 8, "数量"),
        ([np.zeros((3,))], [1], 8, 8, "形状"),
        ([np.asarray([[0, 0], [1, np.nan], [2, 2]])], [1], 8, 8, "NaN"),
        ([], [], 0, 8, "height"),
        ([], [], 8, -1, "width"),
        ([np.zeros((3, 2))], [True], 8, 8, "整数"),
    ],
)
def test_polygons_to_mask_rejects_bad_inputs(polygons, labels, height, width, error):
    with pytest.raises(AnnotationError) as excinfo:
        polygons_to_mask(polygons, labels, height, width)
    assert error in str(excinfo.value)


# ---------------------------------------------------------------------------
# folder adapter
# ---------------------------------------------------------------------------


def test_folder_per_class_basic_fields_and_order(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "b.jpg")
    write_image(root / "cat" / "a.jpg")
    write_image(root / "dog" / "c.jpg")
    spec = _folder_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("cat/a", "cat/b", "dog/c")
    by_id = dataset.records_by_id()
    assert by_id["cat/a"].class_id == 0 and by_id["dog/c"].class_id == 1
    assert dataset.native_meta == {
        "cat/a": {"class_name": "cat"},
        "cat/b": {"class_name": "cat"},
        "dog/c": {"class_name": "dog"},
    }
    assert dataset.report["source"]["counts"]["samples"] == 3


def test_folder_chinese_class_names_and_order(tmp_path):
    root = tmp_path / "data"
    write_image(root / "幻影灰" / "a.jpg")
    write_image(root / "科技灰" / "b.jpg")
    spec = _folder_spec(tmp_path, classes=("幻影灰", "科技灰"))
    dataset = build_v2_dataset(spec)
    assert dataset.classes == ("幻影灰", "科技灰")
    assert dataset.records_by_id()["幻影灰/a"].class_id == 0
    assert dataset.records_by_id()["科技灰/b"].class_id == 1


def test_folder_ignores_non_class_directories_and_root_loose(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    write_image(root / "train_data" / "train" / "cat" / "d.jpg")
    write_image(root / "loose.jpg")
    write_image(root / "junk" / "b.jpg")
    spec = _folder_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("cat/a", "train_data/train/cat/d")
    counts = dataset.report["source"]["counts"]
    assert counts["skipped_root_loose_images"] == 1
    assert counts["skipped_unclassified_images"] == 1
    assert dataset.report["quality"]["ignored_root_loose_images"] == 1
    codes = {item.code for item in dataset.warnings}
    assert {"folder_root_loose_images", "folder_unclassified_images"} <= codes


def test_folder_uses_nearest_class_ancestor(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "sub" / "x.jpg")
    write_image(root / "cat" / "dog" / "y.jpg")
    spec = _folder_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.records_by_id()["cat/sub/x"].class_id == 0
    assert dataset.records_by_id()["cat/dog/y"].class_id == 1
    assert dataset.native_meta["cat/dog/y"]["class_name"] == "dog"


def test_folder_non_recursive_only_one_level(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    write_image(root / "cat" / "sub" / "b.jpg")
    write_image(root / "dog" / "c.jpg")
    spec = _folder_spec(tmp_path, recursive=False)
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("cat/a", "dog/c")


def test_folder_skips_hidden_dirs_and_files(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    write_image(root / ".hidden" / "b.jpg")
    write_image(root / "cat" / ".hidden.jpg")
    spec = _folder_spec(tmp_path)
    assert build_v2_dataset(spec).sample_ids == ("cat/a",)


def test_folder_extension_match_is_case_insensitive(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "A.JPG")
    spec = _folder_spec(tmp_path)
    assert build_v2_dataset(spec).sample_ids == ("cat/A",)


def test_folder_stem_conflict(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "x.jpg")
    write_image(root / "cat" / "x.png")
    spec = _folder_spec(tmp_path)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "stem" in str(excinfo.value)


def test_folder_flat_layout_has_no_class(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    write_image(root / "b.jpg")
    spec = _folder_spec(tmp_path, layout="flat")
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("a", "b")
    assert all(record.class_id is None for record in dataset.records)
    assert dataset.native_meta == {}


def test_folder_multitask_routes_by_task_path_and_classes(tmp_path):
    root = tmp_path / "data"
    write_image(root / "licence" / "a" / "x.jpg")
    write_image(root / "logo" / "b" / "y.jpg")
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a", "b"]},
    ]
    spec = write_yaml(
        tmp_path / "dvx.yaml",
        {
            "version": 2,
            "name": "mt",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "tasks": tasks,
        },
    )
    dataset = build_v2_dataset(spec)
    by_id = dataset.records_by_id()
    assert by_id["licence/a/x"].task == "licence" and by_id["licence/a/x"].class_id == 0
    assert by_id["logo/b/y"].task == "logo" and by_id["logo/b/y"].class_id == 1
    assert dataset.native_meta == {
        "licence/a/x": {"class_name": "a"},
        "logo/b/y": {"class_name": "b"},
    }


def test_folder_tasks_missing_root_and_duplicate_sample(tmp_path):
    root = tmp_path / "data"
    write_image(root / "t" / "a" / "x.jpg")
    base = {
        "version": 2,
        "name": "mt",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
    }
    spec = write_yaml(
        tmp_path / "missing.yaml",
        {**base, "tasks": [{"name": "t", "path": "nope", "classes": ["a"]}]},
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "任务类别根目录" in str(excinfo.value)
    # overlapping task paths duplicate the same sample id
    overlap = [
        {"name": "t", "path": "t", "classes": ["a"]},
        {"name": "t2", "path": "t", "classes": ["a"]},
    ]
    spec2 = write_yaml(tmp_path / "overlap.yaml", {**base, "tasks": overlap})
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec2)
    assert "重复" in str(excinfo.value)


def test_folder_per_class_requires_classes(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    payload = {
        "version": 2,
        "name": "x",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
    }
    spec = write_yaml(tmp_path / "x.yaml", payload)
    with pytest.raises(DatasetSpecError):
        load_spec(spec)


# ---------------------------------------------------------------------------
# LabelMe adapter
# ---------------------------------------------------------------------------


def test_labelme_detection_rectangles(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_rect("cat", 1, 2, 8, 9), _rect("dog", 2, 2, 6, 6)])
    spec = _labelme_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    record = dataset.records_by_id()["a"]
    assert [(item.class_id, item.xyxy) for item in record.annotations] == [
        (0, (1.0, 2.0, 8.0, 9.0)),
        (1, (2.0, 2.0, 6.0, 6.0)),
    ]
    assert record.media.width == 16 and record.media.height == 12
    assert dataset.native_meta["a"]["shape_count"] == 2
    assert dataset.native_meta["a"]["image_size_mismatch"] is None


def test_labelme_segmentation_polygons_and_void(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(
        path,
        [
            _poly("cat", [[1, 1], [8, 1], [8, 6], [1, 6]]),
            _poly("__ignore__", [[2, 2], [4, 2], [4, 4], [2, 4]]),
        ],
    )
    spec = _labelme_spec(tmp_path, annotation="polygon", classes=("__background__", "cat", "dog"))
    record = build_v2_dataset(spec).records_by_id()["a"]
    assert [item.to_dict()["type"] for item in record.annotations] == ["polygon", "polygon"]
    assert record.annotations[0].class_id == 1
    assert record.annotations[1].ignore is True
    native = build_v2_dataset(spec).native_meta["a"]
    assert native["shape_count"] == 1 and native["ignore_segment_count"] == 1


def test_labelme_skips_wrong_or_unknown_shapes(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(
        path,
        [
            _rect("cat", 1, 1, 8, 8),
            _poly("cat", [[1, 1], [4, 1], [4, 4]]),
            {"label": "cat", "shape_type": "circle", "points": [[1, 1], [2, 2]]},
        ],
    )
    spec = _labelme_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert len(dataset.records_by_id()["a"].annotations) == 1
    assert dataset.native_meta["a"]["skipped_shapes"] == 2


def test_labelme_degenerate_polygon_counted_as_skipped(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_poly("cat", [[1, 1], [2, 2]])])
    spec = _labelme_spec(tmp_path, annotation="polygon", classes=("__background__", "cat"))
    dataset = build_v2_dataset(spec)
    assert dataset.records_by_id()["a"].annotations == ()
    assert dataset.native_meta["a"]["skipped_shapes"] == 1


def test_labelme_missing_json_is_skipped_with_warning(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    write_image(root / "b.jpg")
    _write_labelme(root / "b.jpg", [_rect("cat", 1, 1, 8, 8)])
    spec = _labelme_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("b",)
    counts = dataset.report["source"]["counts"]
    assert counts["skipped_missing_json"] == 1
    assert any(item.code == "labelme_missing_json" for item in dataset.warnings)
    # all missing -> empty dataset rejection
    (root / "b.json").unlink()
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "未产生任何样本" in str(excinfo.value)


def test_labelme_empty_shapes_is_negative_sample(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [])
    spec = _labelme_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.records_by_id()["a"].annotations == ()
    assert dataset.native_meta["a"]["shape_count"] == 0


def test_labelme_allows_missing_shapes_key(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    (path.with_suffix(".json")).write_text(
        json.dumps({"imageWidth": 16, "imageHeight": 12}), encoding="utf-8"
    )
    spec = _labelme_spec(tmp_path)
    assert build_v2_dataset(spec).records_by_id()["a"].annotations == ()


def test_labelme_ignore_labels_dropped(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(
        path,
        [
            _rect("cat", 1, 1, 8, 8),
            _rect("__background__", 2, 2, 4, 4),
            _rect("__ignore__", 1, 1, 3, 3),
        ],
    )
    spec = _labelme_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert len(dataset.records_by_id()["a"].annotations) == 1
    assert dataset.native_meta["a"]["shape_count"] == 1


def test_labelme_image_data_ignore_and_error(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_rect("cat", 1, 1, 8, 8)], imageData="aGVsbG8=")
    dataset = build_v2_dataset(_labelme_spec(tmp_path))
    assert dataset.report["source"]["counts"]["image_data_samples"] == 1
    assert any(item.code == "labelme_image_data" for item in dataset.warnings)
    spec = _labelme_spec(tmp_path, labelme={"image_data": "error"}, name="err.yaml")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "imageData" in str(excinfo.value)


def test_labelme_unknown_labels_error_and_capped_examples(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_rect("unknown", 1, 1, 8, 8)])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_labelme_spec(tmp_path))
    assert "未登记类别" in str(excinfo.value)


@pytest.mark.parametrize(
    "shapes,error",
    [
        ("not-a-list", "shapes 必须是列表"),
        ([1], "必须是映射"),
        ([{"label": 1, "shape_type": "rectangle", "points": [[1, 1], [2, 2]]}], "label"),
        ([{"label": "cat", "shape_type": 1, "points": [[1, 1], [2, 2]]}], "shape_type"),
        ([{"label": "cat", "shape_type": "rectangle", "points": [[1, 1]]}], "顶点不足"),
        ([{"label": "cat", "shape_type": "rectangle", "points": ["x"]}], "points"),
        (
            [{"label": "cat", "shape_type": "rectangle", "points": [[1, 1], [2, float("nan")]]}],
            "NaN",
        ),
    ],
)
def test_labelme_malformed_shapes_rejected(tmp_path, shapes, error):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    (path.with_suffix(".json")).write_text(
        json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": shapes}), encoding="utf-8"
    )
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_labelme_spec(tmp_path))
    assert error in str(excinfo.value)


def test_labelme_invalid_json_and_non_mapping_top(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    (path.with_suffix(".json")).write_text("{bad", encoding="utf-8")
    with pytest.raises(AnnotationError):
        build_v2_dataset(_labelme_spec(tmp_path))
    (path.with_suffix(".json")).write_text("[]", encoding="utf-8")
    with pytest.raises(AnnotationError):
        build_v2_dataset(_labelme_spec(tmp_path))


def test_labelme_invalid_json_size_fields_fall_back_to_actual(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_rect("cat", 1, 1, 8, 8)], width="x", height=None)
    dataset = build_v2_dataset(_labelme_spec(tmp_path))
    record = dataset.records_by_id()["a"]
    assert (record.media.width, record.media.height) == (16, 12)
    assert dataset.report["source"]["counts"]["missing_declared_size_samples"] == 1
    assert any(item.code == "labelme_image_size_fallback" for item in dataset.warnings)


def test_labelme_non_recursive_and_hidden(tmp_path):
    root = tmp_path / "data"
    write_image(root / "top.jpg")
    _write_labelme(root / "top.jpg", [_rect("cat", 1, 1, 8, 8)])
    write_image(root / "sub" / "nested.jpg")
    _write_labelme(root / "sub" / "nested.jpg", [_rect("cat", 1, 1, 8, 8)])
    write_image(root / "sub" / ".hidden.jpg")
    _write_labelme(root / "sub" / ".hidden.jpg", [_rect("cat", 1, 1, 8, 8)])
    nonrec = build_v2_dataset(_labelme_spec(tmp_path, recursive=False, name="nonrec.yaml"))
    assert nonrec.sample_ids == ("top",)
    rec = build_v2_dataset(_labelme_spec(tmp_path, recursive=True, name="rec.yaml"))
    assert rec.sample_ids == ("sub/nested", "top")


def test_labelme_stem_conflict_and_chinese_paths(tmp_path):
    root = tmp_path / "data"
    write_image(root / "cat" / "A B.jpg")
    _write_labelme(root / "cat" / "A B.jpg", [_rect("cat", 1, 1, 8, 8)])
    spec = _labelme_spec(tmp_path)
    assert build_v2_dataset(spec).sample_ids == ("cat/A B",)
    write_image(root / "cat" / "A B.png")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "stem" in str(excinfo.value)


def test_labelme_detection_skips_polygon_and_segmentation_skips_rectangle(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path)
    _write_labelme(path, [_rect("cat", 1, 1, 8, 8), _poly("cat", [[1, 1], [5, 1], [5, 5]])])
    det = build_v2_dataset(_labelme_spec(tmp_path))
    assert (
        len(det.records_by_id()["a"].annotations) == 1
        and det.native_meta["a"]["skipped_shapes"] == 1
    )
    seg_spec = _labelme_spec(
        tmp_path, annotation="polygon", classes=("__background__", "cat"), name="seg.yaml"
    )
    seg = build_v2_dataset(seg_spec)
    assert (
        len(seg.records_by_id()["a"].annotations) == 1
        and seg.native_meta["a"]["skipped_shapes"] == 1
    )


def test_labelme_recursive_true_without_json_still_skips(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    write_image(root / "sub" / "b.jpg")
    _write_labelme(root / "sub" / "b.jpg", [])
    dataset = build_v2_dataset(_labelme_spec(tmp_path))
    assert dataset.sample_ids == ("sub/b",)
    assert dataset.report["source"]["counts"]["skipped_missing_json"] == 1


def test_public_parsers_package_exports_only_preserved_primitives():
    import dvisionix.data.parsers as parsers

    assert set(parsers.__all__) == {"parse_labelme_file", "polygons_to_mask"}
    assert not hasattr(parsers, "scan_labelme")
    assert not hasattr(parsers, "scan_folder_per_class")
