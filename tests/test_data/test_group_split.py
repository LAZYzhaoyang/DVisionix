# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 分组切分与 check_dataset group 审计（旧 BUG-013 意图迁移）。
"""Group-aware v2 splits and ``check_dataset --group-audit`` tests."""

from __future__ import annotations

import json

import pytest

from dvisionix.data.spec import build_v2_dataset, load_spec
from dvisionix.data.spec.grouping import (
    filename_group_key,
    filename_stem,
    heuristic_filename_group,
    suggest_filename_regex,
)
from dvisionix.errors import DatasetSpecError, SplitError
from tests.test_data._v2_helpers import write_image, write_jsonl, write_yaml

pytestmark = pytest.mark.unit


def _grouped_tree(root, *, classes=("cat", "dog"), groups=4, frames=3):
    for group in range(groups):
        for frame in range(frames):
            name = f"2026-01-01_10-{group:02d}-00_1_CCD1.1 ({frame})"
            for class_name in classes:
                write_image(root / class_name / f"{name}.jpg")


def _spec(tmp_path, *, group_by="filename", group_regex=None, ratios=None, classes=("cat", "dog")):
    payload = {
        "version": 2,
        "name": "grouped",
        "root": "data",
        "source": {"format": "folder", "layout": "per_class"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": list(classes),
        "splits": {
            "type": "group_ratio",
            "ratios": ratios or {"train": 0.5, "val": 0.5},
            "seed": 7,
            "stratify": "none",
        },
    }
    if group_by is not None:
        payload["splits"]["group_by"] = group_by
    if group_regex is not None:
        payload["splits"]["group_regex"] = group_regex
    return write_yaml(tmp_path / "v2.yaml", payload)


# ---------------------------------------------------------------------------
# filename grouping helpers (pure)
# ---------------------------------------------------------------------------


def test_filename_stem_strips_directory_extension_and_frame_index():
    assert (
        filename_stem("A/2026-10-10_19-27-02_6_CCD1.1 (157).jpg") == "2026-10-10_19-27-02_6_CCD1.1"
    )
    assert filename_stem("cat_001.jpg") == "cat"
    assert filename_stem("frame[12].png") == "frame"


def test_full_timestamp_groups_by_minute():
    a = "2026-01-01_10-05-01_1_CCD1.1 (1).jpg"
    b = "2026-01-01_10-05-59_2_CCD2.1 (2).jpg"
    c = "2026-01-01_10-06-00_1_CCD1.1 (1).jpg"
    assert heuristic_filename_group(a) == heuristic_filename_group(b) == "2026-01-01_10:05"
    assert heuristic_filename_group(c) != heuristic_filename_group(a)


def test_compact_date_keeps_session_and_camera():
    assert heuristic_filename_group("CVEP_ZHENYI_20261012_STY1_1_CCD1.1.jpg") == (
        "CVEP_ZHENYI_20261012_STY1_1_CCD1"
    )


def test_fallback_prefix_before_last_separator():
    assert heuristic_filename_group("cat_001.jpg") == "cat"
    assert heuristic_filename_group("single.jpg") == "single"


def test_regex_first_capture_group():
    import re

    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})")
    assert filename_group_key("2026-01-01_10-05-01_1.jpg", pattern) == "2026-01-01_10-05"
    with pytest.raises(SplitError) as excinfo:
        filename_group_key("cat/a.jpg", pattern)
    assert "不匹配" in str(excinfo.value)


def test_suggested_regex_matches_grouping_style():
    assert suggest_filename_regex(["a/2026-01-01_10-05-01_x.jpg"]).startswith("^(\\d{4}")
    assert suggest_filename_regex(["CVEP_20261012_1.jpg"]) == "^(.+)$"
    assert suggest_filename_regex(["cat_001.jpg"]) == "^([^_\\-]+)"


# ---------------------------------------------------------------------------
# grouped splits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "group_by,group_regex,expected_groups",
    [
        ("filename", None, 4),
        ("dir", None, 2),
        ("filename", r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})", 4),
    ],
)
def test_grouped_ratio_keeps_groups_whole(tmp_path, group_by, group_regex, expected_groups):
    _grouped_tree(tmp_path / "data")
    spec = _spec(tmp_path, group_by=group_by, group_regex=group_regex)
    dataset = build_v2_dataset(spec)
    groups = dataset.report["splits"]["groups"]
    assert groups["mode"] == group_by
    assert groups["groups"] == expected_groups
    assert groups["cross_split"] == 0
    assert dataset.splits["train"] and dataset.splits["val"]
    # every group key stays in one split
    if group_by == "dir":
        by_id = dataset.records_by_id()
        keys = {sid: by_id[sid].media.uri.split("/")[0] for sid in by_id}
    else:
        keys = {
            sid: heuristic_filename_group(record.media.uri)
            for sid, record in dataset.records_by_id().items()
        }
    mapping = {}
    for split, ids in dataset.splits.items():
        for sample_id in ids:
            assert mapping.setdefault(keys[sample_id], split) == split


def test_grouped_ratio_stratified_and_deterministic(tmp_path):
    _grouped_tree(tmp_path / "data")
    payload = __import__("yaml").safe_load(_spec(tmp_path).read_text(encoding="utf-8"))
    payload["splits"]["stratify"] = "class"
    spec = write_yaml(tmp_path / "strat.yaml", payload)
    first = build_v2_dataset(spec)
    second = build_v2_dataset(spec)
    assert first.splits == second.splits
    assert first.report["splits"]["groups"]["cross_split"] == 0


def test_grouped_ratio_meta_grouping(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(4):
        write_image(root / f"img_{index}.jpg")
    rows = [
        {
            "sample_id": f"s{index}",
            "media": {"uri": f"img_{index}.jpg"},
            "class": 0,
            "attributes": {"session": f"session-{index // 2}"},
        }
        for index in range(4)
    ]
    (tmp_path / "records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    spec = write_yaml(
        tmp_path / "meta.yaml",
        {
            "version": 2,
            "name": "meta",
            "root": "data",
            "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
            "fields": {"session": {"type": "str"}},
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
                "group_by": "meta",
                "group_regex": "session",
            },
        },
    )
    dataset = build_v2_dataset(spec)
    assert dataset.report["splits"]["groups"]["groups"] == 2
    assert dataset.report["splits"]["groups"]["cross_split"] == 0


def test_grouped_ratio_missing_group_field_and_invalid_options(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for index in range(2):
        write_image(root / f"img_{index}.jpg")
    (tmp_path / "records.jsonl").write_text(
        "".join(
            json.dumps({"sample_id": f"s{i}", "media": {"uri": f"img_{i}.jpg"}, "class": 0}) + "\n"
            for i in range(2)
        ),
        encoding="utf-8",
    )
    base = {
        "version": 2,
        "name": "x",
        "root": "data",
        "source": {"format": "jsonl", "layout": "manifest", "manifest": "records.jsonl"},
        "media": {"type": "image"},
        "semantics": {"annotations": ["class"]},
        "classes": ["cat"],
        "fields": {"session": {"type": "str"}},
    }
    missing = {
        **base,
        "splits": {
            "type": "group_ratio",
            "ratios": {"train": 1.0},
            "seed": 42,
            "stratify": "none",
            "group_by": "meta",
            "group_regex": "session",
        },
    }
    spec = write_yaml(tmp_path / "missing.yaml", missing)
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "session" in str(excinfo.value)

    for index, (splits, expected) in enumerate(
        [
            ({"type": "group_ratio", "ratios": {"train": 1.0}, "group_by": "bucket"}, "group_by"),
            (
                {
                    "type": "group_ratio",
                    "ratios": {"train": 1.0},
                    "group_by": "filename",
                    "group_regex": "(",
                },
                "正则",
            ),
            ({"type": "group_ratio", "ratios": {"train": 1.0}, "group_by": "meta"}, "group_regex"),
        ]
    ):
        bad = {**base, "splits": splits}
        with pytest.raises(DatasetSpecError) as excinfo:
            load_spec(write_yaml(tmp_path / f"bad_{index}.yaml", bad))
        assert expected in str(excinfo.value)


def test_group_regex_no_match_raises(tmp_path):
    _grouped_tree(tmp_path / "data")
    spec = _spec(tmp_path, group_by="filename", group_regex=r"^(\d{4})")
    with pytest.raises(SplitError) as excinfo:
        build_v2_dataset(spec)
    assert "不匹配" in str(excinfo.value)


# ---------------------------------------------------------------------------
# check_dataset group audit
# ---------------------------------------------------------------------------


def _run_check(capsys, argv):
    from tools import check_dataset

    code = check_dataset.main(argv)
    return code, capsys.readouterr().out


def test_check_dataset_configured_group_asserts_zero_cross(tmp_path, capsys):
    _grouped_tree(tmp_path / "data")
    spec = _spec(tmp_path, group_by="filename")
    code, out = _run_check(capsys, ["--spec", str(spec), "--json", "--group-audit"])
    report = json.loads(out)
    assert code == 0 and report["ok"] is True
    audit = report["group_audit"]
    assert audit["source"] == "configured" and audit["mode"] == "filename"
    assert audit["cross_split_groups"] == 0
    assert audit["total_groups"] == 4


def test_check_dataset_meta_group_missing_field_fails(tmp_path, capsys):
    """group_by=meta 但样本缺该字段：check_dataset 显式失败（不静默退化）。"""
    root = tmp_path / "data"
    for index in range(2):
        write_image(root / f"img_{index}.png", color=(index, 20, 30))
    write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"sample_id": f"s{index}", "media": {"uri": f"img_{index}.png"}, "class": 0}
            for index in range(2)
        ],
    )
    spec = write_yaml(
        tmp_path / "meta_missing.yaml",
        {
            "version": 2,
            "name": "meta_missing",
            "root": "data",
            "source": {
                "format": "jsonl",
                "layout": "manifest",
                "manifest": "records.jsonl",
            },
            "media": {"type": "image"},
            "semantics": {"annotations": ["class"]},
            "classes": ["cat"],
            "fields": {"session_id": {"type": "str"}},
            "splits": {
                "type": "group_ratio",
                "ratios": {"train": 0.5, "val": 0.5},
                "seed": 42,
                "stratify": "none",
                "group_by": "meta",
                "group_regex": "session_id",
            },
        },
    )
    code, out = _run_check(capsys, ["--spec", str(spec), "--json", "--group-audit"])
    report = json.loads(out)
    assert code == 1 and report["ok"] is False
    assert any(
        "session_id" in item and ("缺少" in item or "分组字段" in item) for item in report["errors"]
    )


def test_check_dataset_default_has_no_group_audit(tmp_path, capsys):
    _grouped_tree(tmp_path / "data")
    spec = _spec(tmp_path, group_by=None)
    code, out = _run_check(capsys, ["--spec", str(spec), "--json"])
    report = json.loads(out)
    assert code == 0
    assert "group_audit" not in report


def test_check_dataset_heuristic_audit_reports_leak_without_failing(tmp_path, capsys):
    root = tmp_path / "data"
    for split in ("train", "val"):
        for frame in (1, 2):
            write_image(root / split / f"2026-01-01_10-05-00_1_CCD1.1 ({frame}).jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "h",
            "root": "data",
            "source": {"format": "folder", "layout": "flat"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
            "splits": {"type": "source", "dir_map": {"train": "train", "val": "val"}},
        },
    )
    code, out = _run_check(capsys, ["--spec", str(spec), "--json", "--group-audit"])
    report = json.loads(out)
    assert code == 0 and report["ok"] is True
    audit = report["group_audit"]
    assert audit["source"] == "heuristic"
    assert audit["cross_split_groups"] == 1
    assert any("建议配置 splits.group_by" in item for item in audit["warnings"])


def test_check_dataset_configured_source_group_reports_cross_split(tmp_path, capsys):
    root = tmp_path / "data"
    write_image(root / "train" / "2026-01-01_10-05-00_1_CCD1.1 (1).jpg")
    write_image(root / "val" / "2026-01-01_10-05-00_1_CCD1.1 (2).jpg")
    spec = write_yaml(
        tmp_path / "v2.yaml",
        {
            "version": 2,
            "name": "h",
            "root": "data",
            "source": {"format": "folder", "layout": "flat"},
            "media": {"type": "image"},
            "semantics": {"annotations": []},
            "splits": {
                "type": "source",
                "dir_map": {"train": "train", "val": "val"},
                "group_by": "filename",
            },
        },
    )
    code, out = _run_check(capsys, ["--spec", str(spec), "--json", "--group-audit"])
    report = json.loads(out)
    assert code == 0 and report["ok"] is True
    audit = report["group_audit"]
    assert audit["cross_split_groups"] == 1
    assert any("仅报告" in item for item in audit["warnings"])


def test_check_dataset_group_audit_text_section(tmp_path, capsys):
    _grouped_tree(tmp_path / "data")
    spec = _spec(tmp_path, group_by="filename")
    code, out = _run_check(capsys, ["--spec", str(spec), "--group-audit"])
    assert code == 0
    assert "近重复 / group 审计" in out
    assert "跨 split 的 group: 0" in out
    assert "结论: 通过" in out
