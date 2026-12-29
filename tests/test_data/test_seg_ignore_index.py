# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 语义分割 void 多边形与 ignore_index（v2 记录/视图；旧 BUG-014 意图迁移）。
"""v2 void/ignore_index tests (records, native meta, mask rasterization)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dvisionix.data import DVXDataset
from dvisionix.data.spec import build_v2_dataset, load_spec
from dvisionix.errors import DatasetSpecError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _labelme_spec(
    tmp_path, *, void_labels=None, ignore_labels=None, ignore_index=255, name="seg.yaml"
):
    labelme = {"shape_types": ["polygon"]}
    if void_labels is not None:
        labelme["void_labels"] = void_labels
    if ignore_labels is not None:
        labelme["ignore_labels"] = ignore_labels
    payload = {
        "version": 2,
        "name": "seg",
        "root": "data",
        "source": {"format": "labelme", "layout": "labelme", "labelme": labelme},
        "media": {"type": "image"},
        "semantics": {"annotations": ["polygon"], "ignore_index": ignore_index},
        "classes": ["__background__", "cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    return write_yaml(tmp_path / name, payload)


def _poly(label, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _fixture(tmp_path, shapes):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    (root / "a.json").write_text(
        json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": shapes}), encoding="utf-8"
    )
    return path


def test_void_labels_schema_defaults_and_override(tmp_path):
    _fixture(tmp_path, [])
    spec = load_spec(_labelme_spec(tmp_path))
    assert spec.source.labelme.void_labels == ("__ignore__",)
    spec2 = load_spec(
        _labelme_spec(tmp_path, void_labels=["__ignore__", "__void__"], name="b.yaml")
    )
    assert spec2.source.labelme.void_labels == ("__ignore__", "__void__")


@pytest.mark.parametrize("void", [3, ["x", 1], [""], ["__ignore__", "__ignore__"]])
def test_void_labels_invalid_values_rejected(tmp_path, void):
    _fixture(tmp_path, [])
    with pytest.raises(DatasetSpecError):
        load_spec(_labelme_spec(tmp_path, void_labels=void))


def test_void_labels_default_excludes_background(tmp_path):
    _fixture(tmp_path, [])
    spec = load_spec(_labelme_spec(tmp_path))
    assert "__background__" not in spec.source.labelme.void_labels


def test_detection_does_not_use_void_labels(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    (root / "a.json").write_text(
        json.dumps(
            {
                "imageWidth": 16,
                "imageHeight": 12,
                "shapes": [
                    {"label": "cat", "shape_type": "rectangle", "points": [[1, 1], [8, 8]]},
                    {"label": "__ignore__", "shape_type": "rectangle", "points": [[2, 2], [4, 4]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    spec = write_yaml(
        tmp_path / "det.yaml",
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
            "classes": ["cat"],
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
        },
    )
    dataset = build_v2_dataset(spec)
    record = dataset.records_by_id()["a"]
    assert len(record.annotations) == 1
    assert all(item.to_dict()["type"] == "box" for item in record.annotations)
    assert dataset.native_meta["a"]["ignore_segment_count"] == 0


def test_void_labels_override_ignore_labels(tmp_path):
    _fixture(
        tmp_path,
        [
            _poly("__ignore__", [[2, 2], [6, 2], [6, 6], [2, 6]]),
        ],
    )
    spec = _labelme_spec(
        tmp_path, ignore_labels=["__ignore__", "__background__"], void_labels=["__ignore__"]
    )
    record = build_v2_dataset(spec).records_by_id()["a"]
    assert len(record.annotations) == 1 and record.annotations[0].ignore is True


def test_records_ignore_segments_only_for_void_labels(tmp_path):
    _fixture(
        tmp_path,
        [
            _poly("cat", [[1, 1], [8, 1], [8, 6], [1, 6]]),
            _poly("__void__", [[2, 2], [4, 2], [4, 4], [2, 4]]),
            _poly("__ignore__", [[3, 3], [5, 3], [5, 5], [3, 5]]),
        ],
    )
    spec = _labelme_spec(tmp_path, void_labels=["__void__"])
    dataset = build_v2_dataset(spec)
    record = dataset.records_by_id()["a"]
    ignore = [item for item in record.annotations if item.ignore]
    assert len(ignore) == 1
    assert dataset.native_meta["a"]["ignore_segment_count"] == 1


def test_ignore_segment_default_none_when_no_void(tmp_path):
    _fixture(tmp_path, [_poly("cat", [[1, 1], [8, 1], [8, 6], [1, 6]])])
    view = DVXDataset(_labelme_spec(tmp_path), split="train")
    ref = view.refs[0]
    assert ref.ignore_segments is None
    assert view.canonical.native_meta["a"]["ignore_segment_count"] == 0


def test_mask_without_void_has_no_ignore_index(tmp_path):
    _fixture(tmp_path, [_poly("cat", [[1, 1], [10, 1], [10, 8], [1, 8]])])
    view = DVXDataset(_labelme_spec(tmp_path, ignore_index=255), split="train")
    mask = view[0]["mask"]
    assert set(np.unique(mask).tolist()) == {0, 1}


def test_mask_empty_annotation_is_background(tmp_path):
    _fixture(tmp_path, [])
    view = DVXDataset(_labelme_spec(tmp_path), split="train")
    mask = view[0]["mask"]
    assert mask.shape == (12, 16) and mask.dtype == np.int64 and mask.sum() == 0


def test_mask_void_uses_spec_ignore_index(tmp_path):
    _fixture(
        tmp_path,
        [
            _poly("cat", [[1, 1], [10, 1], [10, 8], [1, 8]]),
            _poly("__ignore__", [[4, 3], [7, 3], [7, 6], [4, 6]]),
        ],
    )
    view = DVXDataset(_labelme_spec(tmp_path, ignore_index=200), split="train")
    mask = view[0]["mask"]
    assert 200 in set(np.unique(mask).tolist())
    assert view.ignore_index == 200
    # default ignore_index 255
    default = DVXDataset(_labelme_spec(tmp_path, name="d.yaml"), split="train")
    assert 255 in set(np.unique(default[0]["mask"]).tolist())


def test_void_and_class_overlap_follows_void_priority(tmp_path):
    _fixture(
        tmp_path,
        [
            _poly("cat", [[1, 1], [10, 1], [10, 8], [1, 8]]),
            _poly("__ignore__", [[4, 3], [7, 3], [7, 6], [4, 6]]),
        ],
    )
    view = DVXDataset(_labelme_spec(tmp_path, ignore_index=200), split="train")
    mask = view[0]["mask"]
    assert mask[4, 5] == 200
    assert mask[2, 2] == 1


def test_ignore_index_from_yaml_and_read_only(tmp_path):
    _fixture(tmp_path, [])
    spec = _labelme_spec(tmp_path, ignore_index=7)
    view = DVXDataset(spec, split="train")
    assert view.ignore_index == 7
    assert view.canonical.ignore_index == 7
    with pytest.raises(AttributeError):
        view.ignore_index = 9


def test_mask_repeated_access_returns_fresh_mask(tmp_path):
    _fixture(tmp_path, [_poly("cat", [[1, 1], [10, 1], [10, 8], [1, 8]])])
    view = DVXDataset(_labelme_spec(tmp_path), split="train")
    first = view[0]["mask"]
    second = view[0]["mask"]
    assert first is not second
    np.testing.assert_array_equal(first, second)
