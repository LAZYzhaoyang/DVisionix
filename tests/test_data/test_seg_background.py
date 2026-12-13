# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 分割数据集 __background__ 语义回归测试（BUG-009 / DR-DATA-01）。
"""分割数据集 ``__background__`` 语义回归测试（BUG-009 / DR-DATA-01）。

栅格化背景固定填 0（``rasterize`` 的 ``background=0``），因此分割类别表的 0 号
必须是 ``__background__``；否则标注到的第 1 个前景类占住 0 号，背景像素被当成
该前景类，标签语义错误、mIoU 偏乐观。

本文件锁定：

- ``tools/init_dataset.py --data-type segmentation`` 草稿的 ``classes[0]`` 为
  ``__background__``（labelme 里若出现同名标签也不重复）；
- ``data/spec/schema.py`` 的分割规格校验：``classes[0] != "__background__"`` 时
  ``load_spec`` 抛 ``DatasetSpecError``（带可操作 hint）；
- ``init_dataset -> check_dataset`` 端到端类别数 = N + 1。
"""

import json
import os
import sys

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dvisionix.data.spec.schema import load_spec
from dvisionix.errors import DatasetSpecError

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _write_image(path: str, size=(8, 8)) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    cv2.imwrite(path, img)
    return path


def _write_labelme(path: str, shapes, height=8, width=8) -> str:
    document = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.basename(path),
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False)
    return path


def _polygon(label: str, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _rectangle(label: str, points):
    return {"label": label, "shape_type": "rectangle", "points": points}


def _make_labelme_root(tmp_path, data_type="segmentation") -> str:
    """造一张图 + 一个 JSON：cat/dog 两个前景形状（可带同名 __background__ 形状）。"""
    root = tmp_path / "seg_data"
    root.mkdir()
    _write_image(str(root / "A" / "x.jpg"))
    if data_type == "segmentation":
        shapes = [
            _polygon("cat", [[1, 1], [6, 1], [6, 6]]),
            _polygon("dog", [[2, 2], [5, 2], [5, 5], [2, 5]]),
            # labelme 里可能残留同名背景形状：必须被忽略且不得让 classes 出现重复
            _polygon("__background__", [[0, 0], [7, 0], [7, 7], [0, 7]]),
        ]
    else:
        shapes = [_rectangle("cat", [[1, 1], [4, 4]])]
    _write_labelme(str(root / "A" / "x.json"), shapes)
    return str(root)


def _run_init_dataset(root: str, data_type: str, out_path: str) -> int:
    from tools import init_dataset

    return init_dataset.main(["--root", root, "--data-type", data_type, "--out", out_path])


# ---------------------------------------------------------------------------
# init_dataset 草稿
# ---------------------------------------------------------------------------


class TestInitDatasetSegmentationDraft:
    def test_draft_classes_start_with_background(self, tmp_path):
        root = _make_labelme_root(tmp_path)
        out = str(tmp_path / "dvx_dataset.yaml")

        assert _run_init_dataset(root, "segmentation", out) == 0
        document = yaml.safe_load(open(out, "r", encoding="utf-8"))

        classes = document["classes"]
        assert classes[0] == "__background__", f"分割草稿 0 号类别错误: {classes}"
        assert len(classes) == 3, f"类别数应为背景 + 2 个前景类: {classes}"
        assert classes[1:] == ["cat", "dog"]
        # 规格能被 schema 接受（与 check_dataset / 训练同一入口）
        spec = load_spec(out)
        assert spec.class_names() == ["__background__", "cat", "dog"]
        assert spec.num_classes() == 3

    def test_detection_draft_unchanged(self, tmp_path):
        root = _make_labelme_root(tmp_path, data_type="detection")
        out = str(tmp_path / "dvx_dataset.yaml")

        assert _run_init_dataset(root, "detection", out) == 0
        document = yaml.safe_load(open(out, "r", encoding="utf-8"))
        assert document["classes"] == ["cat"]


# ---------------------------------------------------------------------------
# schema 校验
# ---------------------------------------------------------------------------


def _write_seg_spec(tmp_path, classes):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    payload = {
        "version": 1,
        "data_type": "segmentation",
        "layout": "labelme",
        "root": str(root),
        "classes": list(classes),
        "seg_mode": "semantic",
        "ignore_index": 255,
        "splits": {"mode": "ratio", "ratio": {"train": 1.0}, "seed": 42},
    }
    path = tmp_path / "dvx_dataset.yaml"
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
    return str(path)


class TestSchemaSegmentationBackground:
    def test_segmentation_spec_missing_background_raises(self, tmp_path):
        spec_path = _write_seg_spec(tmp_path, ["cat", "dog"])
        with pytest.raises(DatasetSpecError) as excinfo:
            load_spec(spec_path)
        message = str(excinfo.value)
        assert "__background__" in message
        assert excinfo.value.hint and "__background__" in excinfo.value.hint

    def test_segmentation_spec_with_background_loads(self, tmp_path):
        spec_path = _write_seg_spec(tmp_path, ["__background__", "cat", "dog"])
        spec = load_spec(spec_path)
        assert spec.class_names()[0] == "__background__"

    def test_segmentation_background_not_in_first_position_raises(self, tmp_path):
        spec_path = _write_seg_spec(tmp_path, ["cat", "__background__", "dog"])
        with pytest.raises(DatasetSpecError, match="__background__"):
            load_spec(spec_path)

    def test_detection_spec_without_background_still_loads(self, tmp_path):
        root = tmp_path / "data"
        root.mkdir(exist_ok=True)
        payload = {
            "version": 1,
            "data_type": "detection",
            "layout": "labelme",
            "root": str(root),
            "classes": ["cat", "dog"],
            "splits": {"mode": "ratio", "ratio": {"train": 1.0}, "seed": 42},
        }
        path = tmp_path / "dvx_dataset.yaml"
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        assert load_spec(str(path)).num_classes() == 2


# ---------------------------------------------------------------------------
# init_dataset -> check_dataset 端到端：类别数 = N + 1
# ---------------------------------------------------------------------------


def test_init_then_check_dataset_reports_n_plus_one_classes(tmp_path, capsys):
    import json as jsonlib

    from tools import check_dataset

    root = _make_labelme_root(tmp_path)
    out = str(tmp_path / "dvx_dataset.yaml")
    assert _run_init_dataset(root, "segmentation", out) == 0
    capsys.readouterr()

    exit_code = check_dataset.main(["--spec", out, "--json"])
    report = jsonlib.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert report["data_type"] == "segmentation"
    assert report["num_classes"] == 3  # __background__ + cat + dog
    # 背景不计入标注目标统计（由 rasterize 填 0）
    assert report["classes"]["per_class_objects"]["__background__"] == 0
    assert report["classes"]["per_class_objects"]["cat"] == 1
    assert report["classes"]["per_class_objects"]["dog"] == 1
