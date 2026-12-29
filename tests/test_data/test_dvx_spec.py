# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 规格校验（唯一读取路径；v1/缺版本/混合旧键明确拒读）。
"""v2 spec validation tests (replaces the v1 schema positives; v1 is negative only)."""

from __future__ import annotations

import copy

import pytest

from dvisionix.data.spec import load_spec
from dvisionix.data.spec.v2 import load_v2_spec
from dvisionix.errors import DatasetSpecError
from tests.test_data._v2_helpers import write_image, write_yaml

pytestmark = pytest.mark.unit


def _folder_payload(root: str = "data", **overrides):
    payload = {
        "version": 2,
        "name": "demo",
        "root": root,
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat", "dog"],
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 0.8, "val": 0.2},
            "seed": 42,
        },
    }
    payload.update(overrides)
    return payload


def _labelme_payload(*, under: str = "box", root: str = "data", **overrides):
    payload = {
        "version": 2,
        "name": "det",
        "root": root,
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle" if under == "box" else "polygon"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": [under]},
        "classes": ["cat", "dog"] if under == "box" else ["__background__", "cat", "dog"],
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 1.0},
            "seed": 42,
            "stratify": "none",
        },
    }
    payload.update(overrides)
    return payload


def _spec(tmp_path, payload, name="dvx.yaml"):
    return load_spec(str(write_yaml(tmp_path / name, payload)))


def _make_root(tmp_path, classes=("cat", "dog")):
    root = tmp_path / "data"
    write_image(root / classes[0] / "a.jpg")
    return root


def test_v2_minimal_folder_spec_loads(tmp_path):
    _make_root(tmp_path)
    spec = _spec(tmp_path, _folder_payload())
    assert spec.name == "demo"
    assert spec.classes == ("cat", "dog")
    assert spec.source.format == "folder"
    assert spec.source.layout == "per_class"
    assert spec.splits.type == "group_ratio"
    assert spec.splits.stratify == "class"
    assert spec.ignore_index == 255
    assert load_v2_spec(tmp_path / "dvx.yaml").name == "demo"
    assert spec.spec_path == (tmp_path / "dvx.yaml").resolve()
    assert spec.root_path == (tmp_path / "data").resolve()


def test_public_loader_and_spec_alias_entry_paths(tmp_path):
    """原公开入口仍可用：DVXDatasetSpec 为 V2DatasetSpec 别名，三处 load_spec 同函数。"""
    from dvisionix.data import DVXDatasetSpec
    from dvisionix.data import load_spec as data_load_spec
    from dvisionix.data.spec import V2DatasetSpec
    from dvisionix.data.spec import load_spec as spec_load_spec
    from dvisionix.data.spec.schema import DVXDatasetSpec as schema_alias
    from dvisionix.data.spec.schema import load_spec as schema_load_spec

    _make_root(tmp_path)
    path = write_yaml(tmp_path / "dvx.yaml", _folder_payload())
    assert DVXDatasetSpec is V2DatasetSpec
    assert schema_alias is V2DatasetSpec
    assert data_load_spec is spec_load_spec is schema_load_spec
    spec = data_load_spec(path)
    assert isinstance(spec, DVXDatasetSpec)
    assert isinstance(spec, V2DatasetSpec)
    assert schema_load_spec(str(path)).name == spec.name


@pytest.mark.parametrize("version", [None, 0, 1, 3, "2", True, 2.0])
def test_version_must_be_integer_2(tmp_path, version):
    payload = _folder_payload()
    if version is None:
        payload.pop("version")
    else:
        payload["version"] = version
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert "version" in str(excinfo.value)


@pytest.mark.parametrize(
    "legacy_key,legacy_value",
    [
        ("data_type", "classification"),
        ("layout", "folder_per_class"),
        ("parse", {}),
        ("seg_mode", "semantic"),
        ("ignore_index", 255),
    ],
)
def test_v1_or_mixed_legacy_keys_rejected(tmp_path, legacy_key, legacy_value):
    _make_root(tmp_path)
    payload = _folder_payload()
    payload[legacy_key] = legacy_value
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert legacy_key in str(excinfo.value)
    assert "v1" in str(excinfo.value) or "旧键" in str(excinfo.value)


def test_old_v1_spec_rejected_by_single_public_loader(tmp_path):
    _make_root(tmp_path)
    v1 = write_yaml(
        tmp_path / "v1.yaml",
        {
            "version": 1,
            "data_type": "classification",
            "layout": "folder_per_class",
            "root": "data",
            "classes": ["cat", "dog"],
        },
    )
    for loader in (load_spec, load_v2_spec):
        with pytest.raises(DatasetSpecError) as excinfo:
            loader(v1)
        assert "version" in str(excinfo.value)
        assert "v1" in str(excinfo.value)
    # No v1 reader/fallback exists in the public package.
    import dvisionix.data as data_pkg

    assert not hasattr(data_pkg, "SplitResult")
    assert not hasattr(data_pkg, "scan_samples")


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda p: p.__setitem__("mystery", 1), "未知字段"),
        (lambda p: p.__setitem__("name", ""), "name"),
        (lambda p: p.pop("root"), "root"),
        (lambda p: p.__setitem__("root", "/abs"), "相对"),
        (lambda p: p.pop("source"), "source"),
        (lambda p: p["source"].__setitem__("format", "coco"), "source.format"),
        (lambda p: p["source"].__setitem__("layout", "flat"), "flat"),
        (lambda p: p["source"].__setitem__("mystery", 1), "未知字段"),
        (lambda p: p["source"].__setitem__("format", "labelme"), "labelme"),
        (lambda p: p["media"].__setitem__("type", "video"), "media.type"),
        (lambda p: p["media"].__setitem__("mystery", 1), "未知字段"),
        (lambda p: p["semantics"].__setitem__("annotations", ["mask"]), "annotations"),
        (lambda p: p["semantics"].__setitem__("mystery", 1), "未知字段"),
        (lambda p: p["semantics"].__setitem__("annotations", ["box"]), "box"),
        (lambda p: p["semantics"].__setitem__("ignore_index", 1), "ignore_index"),
        (lambda p: p.pop("semantics"), "semantics"),
    ],
)
def test_bad_top_level_and_source_fields_rejected(tmp_path, mutate, expected):
    _make_root(tmp_path)
    payload = copy.deepcopy(_folder_payload())
    mutate(payload)
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert expected in str(excinfo.value)


def test_unknown_keys_are_rejected_not_warned(tmp_path):
    _make_root(tmp_path)
    payload = _folder_payload()
    payload["extra"] = {"nested": 1}
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert "未知字段" in str(excinfo.value)


@pytest.mark.parametrize(
    "classes,expected",
    [
        (None, "classes"),
        ([], "classes"),
        (["cat", "cat"], "重复"),
        (["cat", 1], "字符串"),
        ("cat", "classes"),
        ({"cat": 1}, "classes"),
    ],
)
def test_classes_validation(tmp_path, classes, expected):
    _make_root(tmp_path)
    payload = _folder_payload()
    payload["classes"] = classes
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert expected in str(excinfo.value)


def test_classes_order_preserved_and_tasks_mutual_exclusion(tmp_path):
    _make_root(tmp_path, classes=("幻影灰", "科技灰"))
    payload = _folder_payload(classes=["幻影灰", "科技灰"])
    spec = _spec(tmp_path, payload)
    assert spec.classes == ("幻影灰", "科技灰")
    tasks = [
        {"name": "licence", "path": "licence", "classes": ["a", "b"]},
        {"name": "logo", "path": "logo", "classes": ["a"]},
    ]
    multi = {
        "version": 2,
        "name": "mt",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": tasks,
    }
    spec2 = _spec(tmp_path, multi, name="mt.yaml")
    assert [task.name for task in spec2.tasks] == ["licence", "logo"]
    assert spec2.tasks[0].classes == ("a", "b")
    assert spec2.classes == ()
    both = copy.deepcopy(multi)
    both["classes"] = ["x"]
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, both, name="both.yaml")
    assert "互斥" in str(excinfo.value)


@pytest.mark.parametrize(
    "tasks,expected",
    [
        (None, "tasks"),
        ([], "tasks"),
        ([{"name": "t", "path": "t", "classes": []}], "classes"),
        ([{"name": "t", "path": "t"}], "classes"),
        ([{"name": "", "path": "t", "classes": ["a"]}], "name"),
        (
            [
                {"name": "t", "path": "t", "classes": ["a"]},
                {"name": "t", "path": "u", "classes": ["b"]},
            ],
            "重复",
        ),
        ([{"name": "t", "path": "/abs", "classes": ["a"]}], "相对"),
        ([{"name": "t", "path": "t", "classes": ["a"], "x": 1}], "未知字段"),
    ],
)
def test_tasks_validation(tmp_path, tasks, expected):
    _make_root(tmp_path)
    payload = {
        "version": 2,
        "name": "mt",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "tasks": tasks,
    }
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert expected in str(excinfo.value)


def test_tasks_only_for_folder_and_not_with_box_polygon(tmp_path):
    _make_root(tmp_path)
    tasks = [{"name": "t", "path": "t", "classes": ["a"]}]
    bad = {
        "version": 2,
        "name": "x",
        "root": "data",
        "source": {
            "format": "labelme",
            "layout": "labelme",
            "labelme": {"shape_types": ["rectangle"]},
        },
        "media": {"type": "image"},
        "semantics": {"annotations": ["box"]},
        "classes": ["a"],
        "tasks": tasks,
    }
    with pytest.raises(DatasetSpecError):
        _spec(tmp_path, bad)
    bad2 = copy.deepcopy(bad)
    bad2["source"] = {"format": "folder", "layout": "per_class"}
    bad2["semantics"] = {"annotations": ["class"]}
    bad2["tasks"] = tasks
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, bad2)
    assert "folder" in str(excinfo.value) or "tasks" in str(excinfo.value)


def test_labelme_schema_requires_explicit_shape_types_and_semantics(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    base = _labelme_payload()
    spec = _spec(tmp_path, base)
    assert spec.source.labelme.shape_types == ("rectangle",)
    assert spec.source.labelme.ignore_labels == ("__ignore__", "__background__")
    assert spec.source.labelme.image_size_check == "error"
    assert spec.source.labelme.image_data == "ignore"
    cases = [
        (lambda p: p["source"]["labelme"].pop("shape_types"), "shape_types"),
        (lambda p: p["source"]["labelme"].__setitem__("shape_types", []), "shape_types"),
        (lambda p: p["source"]["labelme"].__setitem__("shape_types", ["circle"]), "shape_types"),
        (
            lambda p: p["source"]["labelme"].__setitem__("shape_types", ["rectangle", "polygon"]),
            "shape_types",
        ),
        (lambda p: p["source"]["labelme"].__setitem__("image_data", "keep"), "image_data"),
        (
            lambda p: p["source"]["labelme"].__setitem__("image_size_check", "loud"),
            "image_size_check",
        ),
        (lambda p: p["source"]["labelme"].__setitem__("pred_score_min", 1.5), "pred_score_min"),
        (lambda p: p["source"]["labelme"].__setitem__("pred_score_field", ""), "pred_score_field"),
        (lambda p: p["source"]["labelme"].__setitem__("void_labels", ["x"]), "void_labels"),
        (lambda p: p["source"].pop("labelme"), "labelme"),
    ]
    for index, (mutate, expected) in enumerate(cases):
        payload = copy.deepcopy(base)
        mutate(payload)
        with pytest.raises(DatasetSpecError) as excinfo:
            _spec(tmp_path, payload, name=f"bad_{index}.yaml")
        assert expected in str(excinfo.value)


def test_polygon_requires_background_and_ignore_index_only_polygon(tmp_path):
    root = tmp_path / "data"
    write_image(root / "a.jpg")
    payload = _labelme_payload(under="polygon")
    payload["classes"] = ["cat", "dog"]
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert "__background__" in str(excinfo.value)
    payload["classes"] = ["__background__", "cat", "dog"]
    spec = _spec(tmp_path, payload)
    assert spec.ignore_index == 255
    payload["semantics"]["ignore_index"] = 0
    assert _spec(tmp_path, payload, name="zero.yaml").ignore_index == 0
    box = _labelme_payload()
    box["semantics"]["ignore_index"] = 255
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, box, name="box_ignore.yaml")
    assert "ignore_index" in str(excinfo.value)


@pytest.mark.parametrize(
    "splits,expected",
    [
        (None, "splits"),
        ({}, "splits"),
        ({"type": "ratio"}, "type"),
        ({"type": "group_ratio"}, "ratios"),
        ({"type": "group_ratio", "ratios": {}}, "ratios"),
        ({"type": "group_ratio", "ratios": {"train": 0.5}}, "总和"),
        ({"type": "group_ratio", "ratios": {"train": 0.5, "valid": 0.5}}, "非法分区名"),
        ({"type": "group_ratio", "ratios": {"train": -0.1, "val": 1.1}}, "0, 1"),
        ({"type": "group_ratio", "ratios": {"train": "x"}}, "数字"),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "seed": "x"},
            "seed",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "stratify": "label"},
            "stratify",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "group_by": "bucket"},
            "group_by",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "group_regex": "^(a)"},
            "group_by",
        ),
        (
            {
                "type": "group_ratio",
                "ratios": {"train": 1.0},
                "group_by": "filename",
                "group_regex": "(",
            },
            "正则",
        ),
        (
            {"type": "group_ratio", "ratios": {"train": 1.0}, "group_by": "meta"},
            "group_regex",
        ),
        (
            {
                "type": "group_ratio",
                "ratios": {"train": 1.0},
                "group_by": "meta",
                "group_regex": "session",
            },
            "fields",
        ),
        ({"type": "source"}, "dir_map"),
        ({"type": "source", "dir_map": {}}, "dir_map"),
        ({"type": "source", "dir_map": {"val": "v"}}, "train"),
        ({"type": "source", "dir_map": {"train": "/abs"}}, "相对"),
        ({"type": "source", "dir_map": {"train": "../x"}}, "逃逸"),
        ({"type": "source", "dir_map": {"train": "x", "dev": "y"}}, "非法切分名"),
        ({"type": "manifest"}, "path"),
        ({"type": "manifest", "path": "/abs.json"}, "相对"),
        ({"type": "manifest", "path": "../x.json"}, ".."),
        ({"type": "source", "dir_map": {"train": "x"}, "stratify": "class"}, "未知字段"),
    ],
)
def test_splits_validation(tmp_path, splits, expected):
    _make_root(tmp_path)
    payload = _folder_payload()
    if splits is None:
        payload.pop("splits")
    else:
        payload["splits"] = splits
    if splits is None:
        spec = _spec(tmp_path, payload)
        assert spec.splits is None
        return
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert expected in str(excinfo.value)


def test_group_by_meta_accepts_native_keys_without_fields(tmp_path):
    root = tmp_path / "data"
    for class_name in ("cat", "dog"):
        for index in range(2):
            write_image(root / class_name / f"{index}.jpg")
    payload = _folder_payload(
        splits={
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.5},
            "seed": 42,
            "group_by": "meta",
            "group_regex": "class_name",
        }
    )
    spec = _spec(tmp_path, payload)
    assert spec.splits.group_by == "meta" and spec.splits.group_regex == "class_name"
    labelme = _labelme_payload(
        splits={
            "type": "group_ratio",
            "ratios": {"train": 0.5, "val": 0.5},
            "seed": 42,
            "stratify": "none",
            "group_by": "meta",
            "group_regex": "skipped_shapes",
        }
    )
    spec2 = _spec(tmp_path, labelme, name="lm.yaml")
    assert spec2.splits.group_regex == "skipped_shapes"


def test_fields_validation(tmp_path):
    _make_root(tmp_path)
    payload = _folder_payload()
    payload["fields"] = {"view": {"type": "int", "min": 0, "max": 10}}
    spec = _spec(tmp_path, payload)
    assert spec.fields["view"].type == "int"
    bad_cases = [
        ({"x": {"type": "list"}}, "type"),
        ({"x": {"type": "int", "min": "a"}}, "min"),
        ({"x": {"type": "int", "min": 5, "max": 1}}, "min"),
        ({"x": {"type": "str", "enum": []}}, "enum"),
        ({"x": {"type": "int", "unknown": 1}}, "未知字段"),
        ({"": {"type": "int"}}, "字段名"),
    ]
    for index, (fields, expected) in enumerate(bad_cases):
        bad = copy.deepcopy(payload)
        bad["fields"] = fields
        with pytest.raises(DatasetSpecError) as excinfo:
            _spec(tmp_path, bad, name=f"fields_{index}.yaml")
        assert expected in str(excinfo.value)


def test_identities_fields_and_relations_cross_validation(tmp_path):
    _make_root(tmp_path)
    bad = _folder_payload()
    bad["identities"] = {"namespace": "ns"}
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, bad)
    assert "identity" in str(excinfo.value)
    bad2 = _folder_payload()
    bad2["semantics"] = {"annotations": ["class"], "relations": ["positive_pair"]}
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, bad2)
    assert "relations" in str(excinfo.value)
    bad3 = _folder_payload()
    bad3["semantics"] = {"annotations": ["class"], "relations": ["bogus"]}
    with pytest.raises(DatasetSpecError):
        _spec(tmp_path, bad3)


def test_protocol_retrieval_validation(tmp_path):
    _make_root(tmp_path)
    base = {
        "version": 2,
        "name": "ret",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["identity"]},
        "identities": {"namespace": "ns"},
        "splits": {"type": "group_ratio", "ratios": {"train": 0.5, "test": 0.5}, "seed": 42},
        "protocols": {
            "retrieval": {
                "query": "q.jsonl",
                "gallery": "g.jsonl",
                "positive_rule": "same_identity",
                "exclude_self": True,
                "eval_split": "test",
                "no_positive": "report",
            }
        },
    }

    def write_json(name, rows):
        (tmp_path / name).write_text(
            "".join('{"sample_id": "%s"}\n' % row for row in rows), encoding="utf-8"
        )

    write_json("q.jsonl", ["a"])
    write_json("g.jsonl", ["b"])
    spec = _spec(tmp_path, base)
    assert spec.retrieval is not None and spec.retrieval.eval_split == "test"
    bad_cases = [
        (
            lambda p: p["protocols"]["retrieval"].__setitem__("positive_rule", "same_class"),
            "positive_rule",
        ),
        (lambda p: p["protocols"]["retrieval"].__setitem__("exclude_self", "yes"), "exclude_self"),
        (lambda p: p["protocols"]["retrieval"].__setitem__("no_positive", "drop"), "no_positive"),
        (lambda p: p["protocols"]["retrieval"].__setitem__("eval_split", "dev"), "eval_split"),
        (lambda p: p["protocols"]["retrieval"].__setitem__("pair_relations", True), "relations"),
        (lambda p: p["protocols"]["retrieval"].pop("query"), "query"),
        (lambda p: p["protocols"].__setitem__("other", {}), "未知字段"),
    ]
    import copy

    for index, (mutate, expected) in enumerate(bad_cases):
        payload = copy.deepcopy(base)
        mutate(payload)
        with pytest.raises(DatasetSpecError) as excinfo:
            _spec(tmp_path, payload, name=f"proto_{index}.yaml")
        assert expected in str(excinfo.value)


def test_missing_spec_file_empty_file_and_bad_yaml(tmp_path):
    _make_root(tmp_path)
    with pytest.raises(DatasetSpecError) as excinfo:
        load_spec(tmp_path / "missing.yaml")
    assert "不存在" in str(excinfo.value)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetSpecError):
        load_spec(empty)
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 2\nname: [unclosed\n", encoding="utf-8")
    with pytest.raises(DatasetSpecError):
        load_spec(bad)
    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(DatasetSpecError):
        load_spec(not_mapping)


def test_root_and_media_paths(tmp_path):
    (tmp_path / "data").mkdir()
    payload = _folder_payload()
    payload["root"] = "missing"
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert "root" in str(excinfo.value)
    payload = _folder_payload(root="data")
    payload["root"] = "data"
    _make_root(tmp_path)
    assert _spec(tmp_path, payload).root_path == (tmp_path / "data").resolve()


def test_v2_rejects_tasks_unsupported_source_and_bad_relations(tmp_path):
    _make_root(tmp_path)
    payload = _folder_payload(splits={"type": "source"})  # source requires dir_map unless yolo
    with pytest.raises(DatasetSpecError) as excinfo:
        _spec(tmp_path, payload)
    assert "dir_map" in str(excinfo.value)
