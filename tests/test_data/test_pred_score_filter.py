# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: LabelMe 自动标注伪标签过滤（v2 source.labelme.pred_score_* + check_dataset 审计）。
"""v2 pseudo-label threshold tests (replaces v1 parse.labelme.pred_score_* tests)."""

from __future__ import annotations

import json

import pytest

from dvisionix.data.parsers import parse_labelme_file
from dvisionix.data.spec import build_v2_dataset, load_spec
from dvisionix.data.spec.classes import ClassTable
from dvisionix.errors import AnnotationError, DatasetSpecError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _write_labelme(path, shapes, *, width=16, height=12):
    path.with_suffix(".json").write_text(
        json.dumps({"imageWidth": width, "imageHeight": height, "shapes": shapes}),
        encoding="utf-8",
    )


def _rect(label, x1, y1, x2, y2, **extra):
    shape = {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}
    shape.update(extra)
    return shape


def _poly(label, points, **extra):
    shape = {"label": label, "shape_type": "polygon", "points": points}
    shape.update(extra)
    return shape


def _spec(tmp_path, *, field="pred_score", minimum=None, annotation="box", name="dvx.yaml"):
    (tmp_path / "data").mkdir(exist_ok=True)
    labelme = {"shape_types": ["rectangle" if annotation == "box" else "polygon"]}
    if field != "pred_score":
        labelme["pred_score_field"] = field
    if minimum is not None:
        labelme["pred_score_min"] = minimum
    payload = {
        "version": 2,
        "name": "pseudo",
        "root": "data",
        "source": {"format": "labelme", "layout": "labelme", "labelme": labelme},
        "media": {"type": "image"},
        "semantics": {
            "annotations": [annotation],
            **({"ignore_index": 255} if annotation == "polygon" else {}),
        },
        "classes": ["cat", "dog"] if annotation == "box" else ["__background__", "cat", "dog"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    return write_yaml(tmp_path / name, payload)


def _fixture(tmp_path, shapes):
    root = tmp_path / "data"
    path = root / "a.jpg"
    write_image(path, size=(16, 12))
    _write_labelme(path, shapes)
    return root


def _shapes(score_field="pred_score"):
    return [
        _rect("cat", 1, 1, 8, 8, **{score_field: 0.9}),
        _rect("dog", 2, 2, 9, 9, **{score_field: 0.2}),
        _rect("cat", 3, 3, 7, 7),
    ]


def test_default_keeps_all_shapes_and_records_pseudo_counts(tmp_path):
    _fixture(tmp_path, _shapes())
    dataset = build_v2_dataset(_spec(tmp_path))
    assert len(dataset.records_by_id()["a"].annotations) == 3
    meta = dataset.native_meta["a"]
    assert meta["pseudo_total"] == 2 and meta["pseudo_dropped"] == 0


def test_threshold_drops_low_score_boxes(tmp_path):
    _fixture(tmp_path, _shapes())
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    assert len(dataset.records_by_id()["a"].annotations) == 2
    assert dataset.native_meta["a"]["pseudo_total"] == 2
    assert dataset.native_meta["a"]["pseudo_dropped"] == 1
    assert any(item.code == "labelme_pseudo_label_dropped" for item in dataset.warnings)


def test_threshold_drops_low_score_polygons(tmp_path):
    _fixture(
        tmp_path,
        [
            _poly("cat", [[1, 1], [8, 1], [8, 8]], pred_score=0.9),
            _poly("dog", [[2, 2], [7, 2], [7, 7]], pred_score=0.2),
        ],
    )
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5, annotation="polygon"))
    polygons = dataset.records_by_id()["a"].annotations
    assert len(polygons) == 1 and polygons[0].class_id == 1
    assert dataset.native_meta["a"]["pseudo_dropped"] == 1


def test_threshold_is_inclusive_lower_bound(tmp_path):
    _fixture(tmp_path, [_rect("cat", 1, 1, 8, 8, pred_score=0.5)])
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    assert len(dataset.records_by_id()["a"].annotations) == 1
    assert dataset.native_meta["a"]["pseudo_dropped"] == 0


def test_pred_score_field_is_configurable(tmp_path):
    _fixture(tmp_path, [_rect("cat", 1, 1, 8, 8, score=0.9), _rect("cat", 2, 2, 7, 7, score=0.1)])
    dataset = build_v2_dataset(_spec(tmp_path, field="score", minimum=0.5))
    assert len(dataset.records_by_id()["a"].annotations) == 1
    assert dataset.native_meta["a"]["pseudo_total"] == 2
    assert dataset.native_meta["a"]["pseudo_dropped"] == 1


def test_all_shapes_dropped_keeps_sample_as_negative(tmp_path):
    _fixture(tmp_path, [_rect("cat", 1, 1, 8, 8, pred_score=0.1)])
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    record = dataset.records_by_id()["a"]
    assert record.annotations == ()
    assert dataset.sample_ids == ("a",)


def test_empty_shapes_negative_unaffected_by_filter(tmp_path):
    _fixture(tmp_path, [])
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    assert dataset.records_by_id()["a"].annotations == ()
    assert dataset.native_meta["a"]["pseudo_total"] == 0


def test_low_score_shape_dropped_before_label_and_points_validation(tmp_path):
    _fixture(
        tmp_path,
        [
            {
                "label": "unknown",
                "shape_type": "rectangle",
                "points": [[1, 1], [2, 2]],
                "pred_score": 0.1,
            },
        ],
    )
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    assert dataset.records_by_id()["a"].annotations == ()
    assert dataset.native_meta["a"]["pseudo_dropped"] == 1


def test_null_score_is_treated_as_manual_annotation(tmp_path):
    _fixture(tmp_path, [_rect("cat", 1, 1, 8, 8, pred_score=None)])
    dataset = build_v2_dataset(_spec(tmp_path, minimum=0.5))
    assert len(dataset.records_by_id()["a"].annotations) == 1
    assert dataset.native_meta["a"]["pseudo_total"] == 0


@pytest.mark.parametrize(
    "score,expected",
    [(-0.2, "0, 1"), (1.5, "0, 1"), ("0.9", "数值"), (float("nan"), "有限")],
)
def test_invalid_score_value_raises_annotation_error(tmp_path, score, expected):
    _fixture(tmp_path, [_rect("cat", 1, 1, 8, 8, pred_score=score)])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_spec(tmp_path))
    assert expected in str(excinfo.value)


@pytest.mark.parametrize(
    "minimum,expected",
    [
        (-0.1, "pred_score_min"),
        (1.5, "pred_score_min"),
        (True, "pred_score_min"),
        (float("nan"), "pred_score_min"),
    ],
)
def test_schema_rejects_invalid_pred_score_min(tmp_path, minimum, expected):
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(_spec(tmp_path, minimum=minimum))
    assert expected in str(excinfo.value)


@pytest.mark.parametrize("field", ["", 123, None])
def test_schema_rejects_invalid_pred_score_field(tmp_path, field):
    (tmp_path / "data").mkdir()
    payload = {
        "version": 2,
        "name": "x",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle"], "pred_score_field": field},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["cat"],
    }
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(write_yaml(tmp_path / "x.yaml", payload))
    assert "pred_score_field" in str(excinfo.value)


def test_schema_accepts_null_min_as_disabled(tmp_path):
    (tmp_path / "data").mkdir()
    payload = {
        "version": 2,
        "name": "x",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle"], "pred_score_min": None},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["cat"],
    }
    assert load_spec(write_yaml(tmp_path / "x.yaml", payload)).source.labelme.pred_score_min is None


def test_parse_labelme_file_optional_threshold_kwargs(tmp_path):
    path = tmp_path / "a.json"
    _write_labelme(path, _shapes())
    table = ClassTable(["cat", "dog"])
    polygons, polygon_labels, box_labels, skipped = parse_labelme_file(
        str(path), table, (), ("rectangle",), pred_score_field="pred_score", pred_score_min=None
    )
    assert len(box_labels) == 3 and skipped == 0
    polygons2, labels2, boxes2, skipped2 = parse_labelme_file(
        str(path), table, (), ("rectangle",), pred_score_field="pred_score", pred_score_min=0.5
    )
    assert len(boxes2) == 2 and skipped2 == 0 and labels2 == []


def _check(capsys, spec, *extra):
    from tools import check_dataset

    code = check_dataset.main(["--spec", str(spec), "--json", *extra])
    return code, json.loads(capsys.readouterr().out)


def test_check_dataset_reports_pseudo_label_ratio(tmp_path, capsys):
    _fixture(tmp_path, _shapes())
    code, report = _check(capsys, _spec(tmp_path))
    assert code == 0
    pseudo = report["quality"]["pseudo_labels"]
    assert pseudo["applicable"] is True
    assert pseudo["field"] == "pred_score"
    assert pseudo["threshold"] is None
    assert pseudo["samples_with_score"] == 1
    assert pseudo["shapes_with_score"] == 2
    assert pseudo["shapes_dropped"] == 0


def test_check_dataset_pred_score_min_filters_and_reports(tmp_path, capsys):
    _fixture(tmp_path, _shapes())
    code, report = _check(capsys, _spec(tmp_path, minimum=0.5))
    assert code == 0
    pseudo = report["quality"]["pseudo_labels"]
    assert pseudo["threshold"] == 0.5
    assert pseudo["shapes_with_score"] == 2
    assert pseudo["shapes_dropped"] == 1
    assert pseudo["shapes_kept"] == 1
    assert report["classes"]["per_class_objects"]["cat"] == 2


def test_check_dataset_cli_threshold_overrides_spec(tmp_path, capsys):
    _fixture(tmp_path, _shapes())
    spec = _spec(tmp_path, minimum=0.5)
    assert load_spec(spec).source.labelme.pred_score_min == 0.5
    code, report = _check(capsys, spec, "--pred-score-min", "0.1")
    assert code == 0
    pseudo = report["quality"]["pseudo_labels"]
    assert pseudo["threshold"] == 0.1 and pseudo["shapes_dropped"] == 0
    assert report["classes"]["per_class_objects"]["dog"] == 1
    # spec file is not modified (read-only audit)
    assert load_spec(spec).source.labelme.pred_score_min == 0.5


def test_check_dataset_rejects_out_of_range_cli_threshold(tmp_path, capsys):
    _fixture(tmp_path, _shapes())
    from tools import check_dataset

    with pytest.raises(SystemExit) as excinfo:
        check_dataset.main(["--spec", str(_spec(tmp_path)), "--pred-score-min", "1.5"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "0, 1" in err


def test_check_dataset_default_text_output_has_pseudo_section(tmp_path, capsys):
    _fixture(tmp_path, _shapes())
    from tools import check_dataset

    code = check_dataset.main(["--spec", str(_spec(tmp_path))])
    out = capsys.readouterr().out
    assert code == 0
    assert "伪标签（自动标注置信度）" in out
    assert "带 pred_score 的形状" in out


def test_check_dataset_classification_has_no_pseudo_section(tmp_path, capsys):
    root = tmp_path / "data"
    write_image(root / "cat" / "a.jpg")
    spec = write_yaml(
        tmp_path / "cls.yaml",
        {
            "version": 2,
            "name": "cls",
            "root": "data",
            "source": {"format": "folder", "layout": "per_class"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
        },
    )
    from tools import check_dataset

    code = check_dataset.main(["--spec", str(spec)])
    out = capsys.readouterr().out
    assert code == 0
    assert "伪标签（自动标注置信度）" not in out
