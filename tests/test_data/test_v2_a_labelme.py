# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-D task-12 阶段 A：原生 v2 LabelMe 检测/语义分割、诊断与三路 Writer。
"""Synthetic v2 LabelMe tests (task-12 phase A, v2-only).

Fixtures are deterministic tmp_path images/JSON; the industrial data tree is
never read or modified here.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from dvisionix.data.spec.v2 import (
    V2DatasetView,
    audit_v2_dataset,
    build_v2_dataset,
    convert_v2_dataset,
    load_v2_spec,
)
from dvisionix.errors import AnnotationError, DatasetError, DatasetSpecError
from tests.test_data._v2_helpers import tree_hashes, write_image, write_yaml

pytestmark = pytest.mark.unit


def _labelme(path, shapes, *, width=16, height=12, **extra):
    payload = {"imageWidth": width, "imageHeight": height, "shapes": shapes}
    payload.update(extra)
    path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _rect(label, x1, y1, x2, y2, **extra):
    shape = {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}
    shape.update(extra)
    return shape


def _poly(label, points, **extra):
    shape = {"label": label, "shape_type": "polygon", "points": points}
    shape.update(extra)
    return shape


def _det_spec(tmp_path, **labelme):
    payload = {
        "version": 2,
        "name": "det",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle"], **labelme},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


def _seg_spec(tmp_path, **labelme):
    payload = {
        "version": 2,
        "name": "seg",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["polygon"], **labelme},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["polygon"], "ignore_index": 200},
        "classes": ["__background__", "cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    return write_yaml(tmp_path / "dvx_dataset.yaml", payload)


# ---------------------------------------------------------------------------
# detection: parse/filter/skip/report
# ---------------------------------------------------------------------------


def test_detection_labelme_filtering_skip_and_diagnostics(tmp_path):
    root = tmp_path / "data"
    path = root / "A" / "a1.jpg"
    write_image(path, size=(16, 12))
    _labelme(
        path,
        [
            _rect("cat", 1, 1, 8, 8, score=0.9),
            _rect("dog", 2, 2, 9, 9, score=0.2),
            _poly("cat", [[1, 1], [5, 1], [5, 5]]),
            _rect("__background__", 3, 3, 4, 4),
            _rect("cat", 2, 2, 6, 6),
        ],
    )
    spec = _det_spec(
        tmp_path,
        ignore_labels=["__background__"],
        pred_score_field="score",
        pred_score_min=0.5,
    )
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("A/a1",)
    assert dataset.data_type == "detection"
    record = dataset.records[0]
    assert [item.xyxy for item in record.annotations] == [
        (1.0, 1.0, 8.0, 8.0),
        (2.0, 2.0, 6.0, 6.0),
    ]
    counts = dataset.report["source"]["counts"]
    assert counts["boxes"] == 2
    assert counts["skipped_shapes"] == 1
    assert counts["pseudo_total"] == 2
    assert counts["pseudo_dropped"] == 1
    assert any(item.code == "labelme_pseudo_label_dropped" for item in dataset.warnings)
    parameters = dataset.report["source"]["parameters"]
    assert parameters["labelme"]["shape_types"] == ["rectangle"]
    assert parameters["labelme"]["pred_score_field"] == "score"
    assert parameters["labelme"]["pred_score_min"] == 0.5

    # The same shapes are all retained without a threshold (pseudo counts only audit).
    default_spec = _det_spec(tmp_path, ignore_labels=["__background__"], pred_score_field="score")
    default_dataset = build_v2_dataset(default_spec)
    assert len(default_dataset.records[0].annotations) == 3
    assert default_dataset.report["source"]["counts"]["pseudo_total"] == 2
    assert default_dataset.report["source"]["counts"]["pseudo_dropped"] == 0
    assert not any(item.code == "labelme_pseudo_label_dropped" for item in default_dataset.warnings)


def test_labelme_missing_json_skipped_and_reported(tmp_path):
    root = tmp_path / "data"
    write_image(root / "ok.jpg", size=(16, 12))
    _labelme(root / "ok.jpg", [_rect("cat", 1, 1, 8, 8)])
    write_image(root / "missing.jpg", size=(16, 12))
    spec = _det_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.sample_ids == ("ok",)
    counts = dataset.report["source"]["counts"]
    assert counts["skipped_missing_json"] == 1
    assert counts["samples"] == 1
    warning = next(item for item in dataset.warnings if item.code == "labelme_missing_json")
    assert "missing.jpg" in warning.message

    (root / "ok.json").unlink()
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(spec)
    assert "未产生任何样本" in str(excinfo.value)
    audit = audit_v2_dataset(spec)
    assert audit.ok is False


def test_labelme_image_size_check_modes(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    _labelme(path, [_rect("cat", 1, 1, 8, 8)], width=20, height=10)  # declared != actual

    error_spec = _det_spec(tmp_path, image_size_check="error")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(error_spec)
    message = str(excinfo.value)
    assert "尺寸不一致" in message and "a.json" in message
    assert "20" in message and "16" in message

    warn_spec = _det_spec(tmp_path, image_size_check="warn")
    dataset = build_v2_dataset(warn_spec)
    counts = dataset.report["source"]["counts"]
    assert counts["image_size_mismatch_samples"] == 1
    assert counts["image_size_mismatches"][0]["rel_path"] == "a.jpg"
    assert counts["image_size_mismatches"][0]["declared"] == [10, 20]
    assert counts["image_size_mismatches"][0]["actual"] == [12, 16]
    assert any(item.code == "labelme_image_size_mismatch" for item in dataset.warnings)
    # Warn mode keeps the old coordinate-space size (declared dims) in the record.
    assert (dataset.records[0].media.width, dataset.records[0].media.height) == (20, 10)

    ignore_spec = _det_spec(tmp_path, image_size_check="ignore")
    ignored = build_v2_dataset(ignore_spec)
    assert ignored.report["source"]["counts"]["image_size_mismatch_samples"] == 0
    assert not any(item.code == "labelme_image_size_mismatch" for item in ignored.warnings)

    # Missing declared dims fall back to the actual image size with a report.
    _labelme(path, [_rect("cat", 1, 1, 8, 8)], width=None, height=None)
    fallback_spec = _det_spec(tmp_path, image_size_check="ignore")
    fallback = build_v2_dataset(fallback_spec)
    counts = fallback.report["source"]["counts"]
    assert counts["missing_declared_size_samples"] == 1
    assert (fallback.records[0].media.width, fallback.records[0].media.height) == (16, 12)
    assert any(item.code == "labelme_image_size_fallback" for item in fallback.warnings)


def test_labelme_image_data_and_bad_annotations(tmp_path):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    _labelme(path, [_rect("cat", 1, 1, 8, 8)], imageData="aGVsbG8=")
    ignore_spec = _det_spec(tmp_path, image_data="ignore")
    dataset = build_v2_dataset(ignore_spec)
    assert dataset.report["source"]["counts"]["image_data_samples"] == 1
    assert any(item.code == "labelme_image_data" for item in dataset.warnings)

    error_spec = _det_spec(tmp_path, image_data="error")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(error_spec)
    assert "imageData" in str(excinfo.value)

    _labelme(path, [_rect("unknown", 1, 1, 8, 8)])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(ignore_spec)
    assert "未登记类别" in str(excinfo.value)

    _labelme(path, [_rect("cat", 9, 9, 20, 20)])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(ignore_spec)
    assert "越界" in str(excinfo.value)

    _labelme(path, [_rect("cat", 4, 4, 4, 8)])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(ignore_spec)
    assert "退化" in str(excinfo.value)

    (path.with_suffix(".json")).write_text("{not-json", encoding="utf-8")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(ignore_spec)
    assert "JSON" in str(excinfo.value)


def test_labelme_walk_recursive_hidden_and_stem_conflict(tmp_path):
    root = tmp_path / "data"
    write_image(root / "top.jpg", size=(16, 12))
    _labelme(root / "top.jpg", [_rect("cat", 1, 1, 8, 8)])
    write_image(root / "sub" / "nested.jpg", size=(16, 12))
    _labelme(root / "sub" / "nested.jpg", [_rect("cat", 1, 1, 8, 8)])
    write_image(root / "sub" / ".hidden.jpg", size=(16, 12))
    _labelme(root / "sub" / ".hidden.jpg", [_rect("cat", 1, 1, 8, 8)])

    payload = {
        "version": 2,
        "name": "det",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "recursive": False,
            "labelme": {"shape_types": ["rectangle"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    spec = write_yaml(tmp_path / "nonrecursive.yaml", payload)
    assert build_v2_dataset(spec).sample_ids == ("top",)
    payload["source"]["recursive"] = True
    recursive_spec = write_yaml(tmp_path / "recursive.yaml", payload)
    assert build_v2_dataset(recursive_spec).sample_ids == ("sub/nested", "top")

    write_image(root / "top.png")
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(recursive_spec)
    assert "stem" in str(excinfo.value)


# ---------------------------------------------------------------------------
# semantic segmentation
# ---------------------------------------------------------------------------


def test_segmentation_polygon_order_void_and_empty_negative(tmp_path):
    root = tmp_path / "data"
    base = [[1, 1], [10, 1], [10, 8], [1, 8]]
    later = [[5, 3], [12, 3], [12, 10], [5, 10]]
    void = [[6, 4], [8, 4], [8, 6], [6, 6]]
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    _labelme(
        path,
        [_poly("cat", base), _poly("dog", later), _poly("__ignore__", void)],
    )
    empty = root / "empty.jpg"
    write_image(empty, size=(16, 12))
    _labelme(empty, [])
    only_void = root / "void.jpg"
    write_image(only_void, size=(16, 12))
    _labelme(only_void, [_poly("__ignore__", void)])

    spec = _seg_spec(tmp_path)
    dataset = build_v2_dataset(spec)
    assert dataset.data_type == "segmentation"
    assert dataset.ignore_index == 200
    by_id = dataset.records_by_id()
    annotations = by_id["a"].annotations
    assert [item.to_dict()["type"] for item in annotations] == [
        "polygon",
        "polygon",
        "polygon",
    ]
    assert annotations[0].class_id == 1
    assert annotations[1].class_id == 2
    assert annotations[2].ignore is True
    assert by_id["empty"].annotations == ()
    counts = dataset.report["source"]["counts"]
    assert counts["polygons"] == 2
    assert counts["ignore_polygons"] == 2
    assert dataset.report["counts"]["polygon_samples"] == 2

    view = V2DatasetView(spec, split="train")
    masks = {record.sample_id: view[index]["mask"] for index, record in enumerate(view.records)}
    # class polygons first (later wins), then void overrides with ignore_index
    mask = masks["a"]
    assert mask.dtype == np.int64 and mask.shape == (12, 16)
    assert set(np.unique(mask).tolist()) == {0, 1, 2, 200}
    assert mask[4, 6] == 200 or mask[4, 7] == 200
    assert masks["empty"].sum() == 0
    assert set(np.unique(masks["void"]).tolist()) == {0, 200}


def test_segmentation_requires_background_first(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    _labelme(root / "a.jpg", [_poly("cat", [[1, 1], [8, 1], [8, 8]])])
    payload = {
        "version": 2,
        "name": "seg",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["polygon"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["polygon"]},
        "classes": ["cat", "dog"],
    }
    spec = write_yaml(tmp_path / "bad.yaml", payload)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_v2_spec(spec)
    assert "__background__" in str(excinfo.value)
    payload["classes"] = ["__background__", "cat"]
    assert load_v2_spec(write_yaml(tmp_path / "ok.yaml", payload)).ignore_index == 255
    payload["semantics"]["ignore_index"] = 0
    assert load_v2_spec(write_yaml(tmp_path / "zero.yaml", payload)).ignore_index == 0


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (
            lambda payload: payload["source"].pop("labelme"),
            "source.labelme",
        ),
        (
            lambda payload: payload["source"]["labelme"].pop("shape_types"),
            "shape_types",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__("shape_types", []),
            "shape_types",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__("shape_types", ["circle"]),
            "shape_types",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__(
                "shape_types", ["rectangle", "polygon"]
            ),
            "shape_types",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__("image_data", "keep"),
            "image_data",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__(
                "image_size_check", "warn-any"
            ),
            "image_size_check",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__("pred_score_min", 1.5),
            "pred_score_min",
        ),
        (
            lambda payload: payload["source"]["labelme"].__setitem__("void_labels", ["x"]),
            "void_labels",
        ),
    ],
)
def test_labelme_schema_rejects_bad_options(tmp_path, mutate, expected):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    _labelme(root / "a.jpg", [_rect("cat", 1, 1, 8, 8)])
    payload = {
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
        "classes": ["cat", "dog"],
    }
    mutate(payload)
    spec = write_yaml(tmp_path / "bad.yaml", payload)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_v2_spec(spec)
    assert expected in str(excinfo.value)


# ---------------------------------------------------------------------------
# read-only + writer round trip
# ---------------------------------------------------------------------------


def test_labelme_source_is_read_only_and_writer_round_trip(tmp_path):
    root = tmp_path / "data"
    for index, name in enumerate(("a", "b", "c")):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12), color=(index * 60, 10, 20))
        _labelme(path, [_rect("cat", 1, 1, 8, 8), _rect("dog", 2, 2, 7, 7)])
    before = tree_hashes(root)
    spec = _det_spec(tmp_path)
    direct = build_v2_dataset(spec)
    assert tree_hashes(root) == before

    reference = convert_v2_dataset(spec, tmp_path / "out_ref", mode="reference")
    copy = convert_v2_dataset(spec, tmp_path / "out_copy", mode="copy")
    assert tree_hashes(root) == before
    assert direct.fingerprints == reference.fingerprints == copy.fingerprints
    for result in (reference, copy):
        reloaded = build_v2_dataset(result.spec_path)
        assert reloaded.fingerprints == direct.fingerprints
        assert [record.to_dict() for record in reloaded.records] == [
            record.to_dict() for record in direct.records
        ]
        assert dict(reloaded.splits) == dict(direct.splits)
    out_spec = yaml.safe_load(
        (tmp_path / "out_copy" / "dvx_dataset.yaml").read_text(encoding="utf-8")
    )
    assert out_spec["semantics"] == {"annotations": ["box"], "relations": []}

    # segmentation also round-trips polygon records + ignore_index semantics
    seg_root = tmp_path / "segdata"
    seg_root.mkdir()
    path = seg_root / "s.jpg"
    write_image(path, size=(16, 12))
    _labelme(
        path,
        [
            _poly("cat", [[1, 1], [10, 1], [10, 8], [1, 8]]),
            _poly("__ignore__", [[4, 2], [7, 2], [7, 6], [4, 6]]),
        ],
    )
    seg_payload = {
        "version": 2,
        "name": "seg",
        "root": "segdata",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["polygon"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["polygon"], "ignore_index": 200},
        "classes": ["__background__", "cat"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    seg_spec = write_yaml(tmp_path / "seg.yaml", seg_payload)
    seg_direct = build_v2_dataset(seg_spec)
    seg_copy = convert_v2_dataset(seg_spec, tmp_path / "out_seg", mode="copy")
    seg_reloaded = build_v2_dataset(seg_copy.spec_path)
    assert seg_reloaded.fingerprints == seg_direct.fingerprints
    assert [record.to_dict() for record in seg_reloaded.records] == [
        record.to_dict() for record in seg_direct.records
    ]
    out_seg_spec = yaml.safe_load(
        (tmp_path / "out_seg" / "dvx_dataset.yaml").read_text(encoding="utf-8")
    )
    assert out_seg_spec["semantics"]["ignore_index"] == 200
    assert out_seg_spec["semantics"]["annotations"] == ["polygon"]
    mask_before = np.asarray(V2DatasetView(seg_spec, split="train")[0]["mask"])
    mask_after = np.asarray(V2DatasetView(seg_copy.spec_path, split="train")[0]["mask"])
    np.testing.assert_array_equal(mask_before, mask_after)


def test_labelme_conversion_rejects_existing_report_and_source_mutation(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    _labelme(root / "a.jpg", [_rect("cat", 1, 1, 8, 8)])
    spec = _det_spec(tmp_path)
    report = tmp_path / "report.json"
    report.write_text("KEEP", encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(DatasetError):
        convert_v2_dataset(spec, out, mode="copy", report_path=report)
    assert report.read_text(encoding="utf-8") == "KEEP"
    assert not out.exists()
