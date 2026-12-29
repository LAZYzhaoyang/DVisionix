# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: LabelMe 尺寸一致性（v2 source.image_size_check + check_dataset 审计）。
"""v2 LabelMe image-size-check tests (replaces v1 parse.labelme.image_size_check)."""

from __future__ import annotations

import json

import pytest

from dvisionix.data.spec import build_v2_dataset, load_spec
from dvisionix.errors import AnnotationError, DatasetSpecError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _labelme_spec(tmp_path, mode=None, *, shapes=None, width=16, height=12, name="dvx.yaml"):
    payload = {
        "version": 2,
        "name": "size",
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
    }
    if mode is not None:
        payload["source"]["labelme"]["image_size_check"] = mode
    return write_yaml(tmp_path / name, payload)


def _fixture(tmp_path, *, declared=(16, 12), actual=(16, 12), shapes=None, writable=True):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    path = root / "a.jpg"
    if writable:
        write_image(path, size=actual)
    else:
        path.write_bytes(b"not-an-image")
    payload = {"imageWidth": declared[0], "imageHeight": declared[1], "shapes": shapes or []}
    (root / "a.json").write_text(json.dumps(payload), encoding="utf-8")
    return root, path


def _rect():
    return {"label": "cat", "shape_type": "rectangle", "points": [[1, 1], [8, 8]]}


def test_image_size_check_defaults_to_error(tmp_path):
    _fixture(tmp_path)
    spec = load_spec(_labelme_spec(tmp_path))
    assert spec.source.labelme.image_size_check == "error"


@pytest.mark.parametrize("mode", ["error", "warn", "ignore"])
def test_yaml_image_size_check_modes_are_accepted(tmp_path, mode):
    _fixture(tmp_path)
    spec = load_spec(_labelme_spec(tmp_path, mode))
    assert spec.source.labelme.image_size_check == mode


def test_invalid_image_size_check_raises_spec_error(tmp_path):
    _fixture(tmp_path)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(_labelme_spec(tmp_path, "loud"))
    assert "image_size_check" in str(excinfo.value)


def test_error_mode_raises_with_declared_and_actual(tmp_path):
    _fixture(tmp_path, declared=(1000, 500), actual=(16, 12), shapes=[_rect()])
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_labelme_spec(tmp_path, "error"))
    message = str(excinfo.value)
    assert "尺寸不一致" in message and "a.json" in message
    assert "1000" in message and "500" in message
    assert "image_size_check" in (excinfo.value.hint or "")


def test_error_mode_raises_before_missing_json_or_other_errors(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    write_image(root / "A" / "x.jpg", size=(16, 12))
    (root / "A" / "x.json").write_text(
        json.dumps({"imageWidth": 1000, "imageHeight": 500, "shapes": [_rect()]}),
        encoding="utf-8",
    )
    write_image(root / "B" / "y.jpg")  # missing JSON
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_labelme_spec(tmp_path, "error"))
    assert "x.json" in str(excinfo.value)


@pytest.mark.parametrize("mode", ["error", "warn"])
def test_consistent_sizes_pass(tmp_path, mode):
    _fixture(tmp_path, declared=(16, 12), actual=(16, 12), shapes=[_rect()])
    dataset = build_v2_dataset(_labelme_spec(tmp_path, mode))
    record = dataset.records_by_id()["a"]
    assert (record.media.width, record.media.height) == (16, 12)
    assert dataset.report["source"]["counts"]["image_size_mismatch_samples"] == 0
    assert dataset.native_meta["a"]["image_size_mismatch"] is None


def test_warn_mode_records_meta_and_aggregates_warning(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for name in ("a", "b"):
        width, height = (1000, 1000) if name == "a" else (16, 12)
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12))
        (root / f"{name}.json").write_text(
            json.dumps({"imageWidth": width, "imageHeight": height, "shapes": [_rect()]}),
            encoding="utf-8",
        )
    dataset = build_v2_dataset(_labelme_spec(tmp_path, "warn"))
    counts = dataset.report["source"]["counts"]
    assert counts["image_size_mismatch_samples"] == 1
    assert counts["image_size_mismatches"][0]["rel_path"] == "a.jpg"
    assert counts["image_size_mismatches"][0]["declared"] == [1000, 1000]
    assert counts["image_size_mismatches"][0]["actual"] == [12, 16]
    assert dataset.native_meta["a"]["image_size_mismatch"] == {
        "declared": [1000, 1000],
        "actual": [12, 16],
    }
    assert dataset.native_meta["b"]["image_size_mismatch"] is None
    assert any(item.code == "labelme_image_size_mismatch" for item in dataset.warnings)
    # coordinate space stays the declared dims (like the legacy reader)
    assert (
        dataset.records_by_id()["a"].media.width,
        dataset.records_by_id()["a"].media.height,
    ) == (1000, 1000)


def test_ignore_mode_skips_check(tmp_path):
    _fixture(tmp_path, declared=(1000, 1000), actual=(16, 12), shapes=[_rect()])
    dataset = build_v2_dataset(_labelme_spec(tmp_path, "ignore"))
    assert dataset.report["source"]["counts"]["image_size_mismatch_samples"] == 0
    assert dataset.native_meta["a"]["image_size_mismatch"] is None


def test_missing_declared_size_keeps_fallback_semantics(tmp_path):
    _fixture(tmp_path, declared=(None, None), actual=(16, 12), shapes=[_rect()])
    dataset = build_v2_dataset(_labelme_spec(tmp_path, "error"))
    record = dataset.records_by_id()["a"]
    assert (record.media.width, record.media.height) == (16, 12)
    assert dataset.report["source"]["counts"]["missing_declared_size_samples"] == 1
    assert any(item.code == "labelme_image_size_fallback" for item in dataset.warnings)


def test_unreadable_image_with_declared_size_errors_or_warns(tmp_path):
    _fixture(tmp_path, declared=(8, 8), actual=(8, 8), writable=False)
    with pytest.raises(AnnotationError) as excinfo:
        build_v2_dataset(_labelme_spec(tmp_path, "error"))
    assert "无法读取" in str(excinfo.value) or "尺寸" in str(excinfo.value)
    dataset = build_v2_dataset(_labelme_spec(tmp_path, "warn", name="warn.yaml"))
    assert dataset.report["source"]["counts"]["image_size_mismatch_samples"] == 1
    assert dataset.report["source"]["counts"]["image_size_mismatches"][0]["actual"] is None


def test_segmentation_mismatch_is_also_detected(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    path = root / "s.jpg"
    write_image(path, size=(32, 24))
    (root / "s.json").write_text(
        json.dumps(
            {
                "imageWidth": 64,
                "imageHeight": 64,
                "shapes": [
                    {"label": "cat", "shape_type": "polygon", "points": [[1, 1], [8, 1], [8, 8]]}
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = {
        "version": 2,
        "name": "seg",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["polygon"], "image_size_check": "warn"},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["polygon"]},
        "classes": ["__background__", "cat"],
        "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
    }
    dataset = build_v2_dataset(write_yaml(tmp_path / "seg.yaml", payload))
    assert dataset.report["source"]["counts"]["image_size_mismatch_samples"] == 1
    assert dataset.native_meta["s"]["image_size_mismatch"] == {
        "declared": [64, 64],
        "actual": [24, 32],
    }


# ---------------------------------------------------------------------------
# check_dataset
# ---------------------------------------------------------------------------


def _check(capsys, spec, *extra):
    from tools import check_dataset

    code = check_dataset.main(["--spec", str(spec), "--json", *extra])
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_check_dataset_reports_mismatch_as_error_and_returns_nonzero(tmp_path, capsys):
    _fixture(tmp_path, declared=(1000, 500), actual=(16, 12), shapes=[_rect()])
    spec = _labelme_spec(tmp_path, "error")
    code, report = _check(capsys, spec)
    assert code == 1 and report["ok"] is False
    assert report["quality"]["image_size_mismatch_samples"] == 1
    assert report["quality"]["image_size_mismatch_examples"][0]["rel_path"] == "a.jpg"
    assert report["quality"]["image_size_mismatch_examples"][0]["declared"] == [500, 1000]
    assert report["quality"]["image_size_mismatch_examples"][0]["actual"] == [12, 16]


def test_check_dataset_collects_all_mismatches_even_with_error_mode_spec(tmp_path, capsys):
    root = tmp_path / "data"
    root.mkdir()
    for name in ("a", "b"):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12))
        (root / f"{name}.json").write_text(
            json.dumps({"imageWidth": 1000, "imageHeight": 500, "shapes": [_rect()]}),
            encoding="utf-8",
        )
    code, report = _check(capsys, _labelme_spec(tmp_path, "error"))
    assert code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 2
    assert len(report["quality"]["image_size_mismatch_examples"]) == 2


def test_check_dataset_consistent_dataset_passes_with_zero_field(tmp_path, capsys):
    _fixture(tmp_path, shapes=[_rect()])
    code, report = _check(capsys, _labelme_spec(tmp_path))
    assert code == 0 and report["ok"] is True
    assert report["quality"]["image_size_mismatch_samples"] == 0
    assert report["errors"] == []


def test_check_dataset_audits_mismatch_even_when_spec_sets_ignore(tmp_path, capsys):
    _fixture(tmp_path, declared=(1000, 500), actual=(16, 12), shapes=[_rect()])
    code, report = _check(capsys, _labelme_spec(tmp_path, "ignore"))
    assert code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 1
    assert any("尺寸不一致" in item for item in report["errors"])


def test_check_dataset_text_output_mentions_mismatch(tmp_path, capsys):
    _fixture(tmp_path, declared=(1000, 500), actual=(16, 12), shapes=[_rect()])
    from tools import check_dataset

    code = check_dataset.main(["--spec", str(_labelme_spec(tmp_path))])
    out = capsys.readouterr()
    combined = out.out + out.err
    assert code == 1
    assert "尺寸不一致" in combined
    assert "不一致样本" in combined
    assert "结论: 失败" in combined


def test_check_dataset_segmentation_mismatch_counts(tmp_path, capsys):
    root = tmp_path / "data"
    root.mkdir()
    path = root / "s.jpg"
    write_image(path, size=(32, 24))
    (root / "s.json").write_text(
        json.dumps(
            {
                "imageWidth": 64,
                "imageHeight": 64,
                "shapes": [
                    {"label": "cat", "shape_type": "polygon", "points": [[1, 1], [8, 1], [8, 8]]}
                ],
            }
        ),
        encoding="utf-8",
    )
    spec = write_yaml(
        tmp_path / "seg.yaml",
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
            "semantics": {"annotations": ["polygon"]},
            "classes": ["__background__", "cat"],
            "splits": {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": 42},
        },
    )
    code, report = _check(capsys, spec)
    assert code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 1
    assert any("尺寸不一致" in item for item in report["errors"])


def test_check_dataset_zero_mismatch_deterministic_fixture(tmp_path, capsys):
    root = tmp_path / "data"
    root.mkdir()
    for index, name in enumerate(("a", "b")):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12))
        (root / f"{name}.json").write_text(
            json.dumps({"imageWidth": 16, "imageHeight": 12, "shapes": [_rect()]}),
            encoding="utf-8",
        )
    code, report = _check(capsys, _labelme_spec(tmp_path))
    assert code == 0 and report["quality"]["image_size_mismatch_samples"] == 0
