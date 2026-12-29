# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 语义分割背景类与 init/check_dataset v2 草稿（旧 BUG-009 意图迁移）。
"""v2 segmentation background + init_dataset/check_dataset tests."""

from __future__ import annotations

import json
import os

import pytest
import yaml

from dvisionix.data.spec import load_spec
from dvisionix.errors import DatasetSpecError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _labelme_root(tmp_path, *, shapes, width=16, height=12):
    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "a.jpg"
    write_image(path, size=(width, height))
    (root / "a.json").write_text(
        json.dumps({"imageWidth": width, "imageHeight": height, "shapes": shapes}),
        encoding="utf-8",
    )
    return root


def _shape(label, shape_type="polygon"):
    return {"label": label, "shape_type": shape_type, "points": [[1, 1], [8, 1], [8, 8]]}


def _seg_payload(classes=("__background__", "cat")):
    return {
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
        "classes": list(classes),
    }


def test_segmentation_background_not_in_first_position_raises(tmp_path):
    _labelme_root(tmp_path, shapes=[_shape("cat")])
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(write_yaml(tmp_path / "bad.yaml", _seg_payload(("cat", "__background__"))))
    assert "__background__" in str(excinfo.value)


def test_segmentation_spec_missing_background_raises(tmp_path):
    _labelme_root(tmp_path, shapes=[_shape("cat")])
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(write_yaml(tmp_path / "bad.yaml", _seg_payload(("cat", "dog"))))
    assert "__background__" in str(excinfo.value)


def test_segmentation_spec_with_background_loads(tmp_path):
    _labelme_root(tmp_path, shapes=[_shape("cat")])
    spec = load_spec(write_yaml(tmp_path / "ok.yaml", _seg_payload()))
    assert spec.classes[0] == "__background__"


def test_detection_spec_without_background_still_loads(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    path = root / "a.jpg"
    write_image(path)
    (root / "a.json").write_text(
        json.dumps(
            {
                "imageWidth": 16,
                "imageHeight": 12,
                "shapes": [_shape("cat", "rectangle")],
            }
        ),
        encoding="utf-8",
    )
    spec = load_spec(
        write_yaml(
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
                "classes": ["cat", "dog"],
            },
        )
    )
    assert spec.classes == ("cat", "dog")


def _run_init(tmp_path, capsys, *, data_type, root, extra=()):
    from tools import init_dataset

    code = init_dataset.main(["--root", str(root), "--data-type", data_type, *extra])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_init_dataset_segmentation_draft_v2(tmp_path, capsys):
    root = _labelme_root(tmp_path, shapes=[_shape("cat"), _shape("road")])
    code, out, _ = _run_init(tmp_path, capsys, data_type="segmentation", root=root)
    assert code == 0
    document = yaml.safe_load(out)
    assert document["version"] == 2
    assert document["classes"][0] == "__background__"
    assert document["source"]["format"] == "labelme"
    assert document["source"]["labelme"]["shape_types"] == ["polygon"]
    assert document["semantics"] == {"annotations": ["polygon"], "ignore_index": 255}
    assert document["splits"]["type"] == "group_ratio"
    assert document["splits"]["stratify"] == "none"


def test_init_dataset_detection_draft_v2(tmp_path, capsys):
    root = _labelme_root(tmp_path, shapes=[_shape("cat", "rectangle")])
    code, out, _ = _run_init(tmp_path, capsys, data_type="detection", root=root)
    assert code == 0
    document = yaml.safe_load(out)
    assert document["version"] == 2
    assert document["classes"] == ["cat"]
    assert document["source"]["labelme"]["shape_types"] == ["rectangle"]
    assert document["semantics"] == {"annotations": ["box"]}


def test_init_then_check_dataset_reports_n_plus_one_classes(tmp_path, capsys):
    root = _labelme_root(tmp_path, shapes=[_shape("cat"), _shape("road")])
    for name in ("b", "c", "d"):
        path = root / f"{name}.jpg"
        write_image(path, size=(16, 12))
        (root / f"{name}.json").write_text(
            json.dumps(
                {"imageWidth": 16, "imageHeight": 12, "shapes": [_shape("cat"), _shape("road")]}
            ),
            encoding="utf-8",
        )
    out_path = tmp_path / "dvx_dataset.yaml"
    from tools import check_dataset, init_dataset

    assert (
        init_dataset.main(
            ["--root", str(root), "--data-type", "segmentation", "--out", str(out_path)]
        )
        == 0
    )
    capsys.readouterr()
    code = check_dataset.main(["--spec", str(out_path), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["ok"] is True
    assert report["classes"]["num_classes"] == 3  # __background__ + cat + road
    assert report["data_type"] == "segmentation"
    assert report["ignore_index"] == 255
    assert report["classes"]["per_class_objects"]["cat"] == 4
    assert report["classes"]["per_class_objects"]["road"] == 4


def test_init_dataset_stdout_draft_has_relative_v2_root(tmp_path, capsys, monkeypatch):
    """stdout 草稿也必须能直接用于 v2：root 相对当前目录，而不是绝对路径。"""
    from tools import init_dataset

    root = _labelme_root(tmp_path, shapes=[_shape("cat")])
    monkeypatch.chdir(tmp_path)
    code = init_dataset.main(
        ["--root", str(root), "--data-type", "segmentation", "--layout", "labelme"]
    )
    assert code == 0
    draft = yaml.safe_load(capsys.readouterr().out)
    assert draft["version"] == 2
    assert not os.path.isabs(draft["root"])
    spec_path = tmp_path / "dvx_dataset.yaml"
    spec_path.write_text(
        yaml.safe_dump(draft, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    assert load_spec(spec_path).name
