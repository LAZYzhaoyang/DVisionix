# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-013 回归测试：group/session 感知切分与近重复审计。
"""BUG-013 回归测试：``splits.group_by`` / ``splits.group_regex`` 与近重复审计。

背景：真实 cls/det/multicls/seg 数据存在「同帧多相机、连续帧、跨任务同源」的近重复
样本，修复前切分器只保证**下标**不重叠，近重复样本可跨 train/val（指标虚高）。修复后：

- 新增可选 ``splits.group_by``（None/dir/filename/meta）与 ``splits.group_regex``；
- ``mode=ratio`` + ``group_by``：按 group 聚合后整组贪心分配，同 group 不跨 split，
  比例尽量逼近目标，``stratify=class`` 在 group 粒度按类别配额分配；
- ``mode=dir/list``：归属语义不变，但把「同 group 跨 split」写入
  ``SplitResult.stats["groups"]`` 并产生 warning（仅审计）；
- ``tools/check_dataset.py --group-audit``：无配置时用文件名启发式报告近重复组与
  跨 split 数（只报告不失败），有配置时 ratio 模式断言 0 跨 split。

覆盖：schema 校验、文件名启发式 / 正则分组、ratio 同组不跨 split + 比例 + 分层、
确定性、train 非空整组回退、dir/list 审计报告、meta 模式、check_dataset 端到端。
"""

import dataclasses
import json

import cv2
import numpy as np
import pytest
import yaml

from dvisionix.data.spec.grouping import (
    compute_group_stats,
    filename_group_key,
    filename_stem,
    heuristic_filename_group,
    suggest_filename_regex,
)
from dvisionix.data.spec.schema import (
    SPLIT_GROUP_BY_MODES,
    DVXDatasetSpec,
    ParseConfig,
    SplitConfig,
    load_spec,
)
from dvisionix.data.spec.split import build_splits
from dvisionix.errors import DatasetSpecError, SplitError

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FakeRef:
    """与 SampleRef 切分相关字段等价的测试夹具。"""

    rel_path: str
    label: int | None = None
    task: str | None = None
    meta: dict = dataclasses.field(default_factory=dict)


def _root(tmp_path):
    path = tmp_path / "root"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _spec(
    tmp_path,
    *,
    data_type="classification",
    classes=("cat", "dog"),
    splits=None,
):
    """构造一个不依赖磁盘扫描的 spec。"""
    root = _root(tmp_path)
    layout = (
        "folder_per_class"
        if data_type in ("classification", "multi_task_classification")
        else "labelme"
    )
    return DVXDatasetSpec(
        version=1,
        data_type=data_type,
        layout=layout,
        root=str(root),
        classes=list(classes),
        tasks=None,
        splits=splits,
        parse=ParseConfig(),
        spec_path=str(tmp_path / "dvx_dataset.yaml"),
    )


def _refs_with_filename_groups(groups=10, per_group=10, labels=None):
    """按「分钟桶」文件名生成分类样本：每个 group 的样本文件名只差帧号。"""
    refs = []
    for group in range(groups):
        minute = f"2026-01-01_10-{group:02d}-00_1_CCD1.1"
        label = 0 if labels is None else labels[group % len(labels)]
        for frame in range(per_group):
            refs.append(FakeRef(rel_path=f"cat/{minute}({frame}).jpg", label=label))
    return refs


def _group_of(result, refs, key_func):
    """把切分结果映射为 ``{group 键: split}`` 并断言同 group 只出现一次。"""
    mapping = {}
    for name, indices in result.splits.items():
        for index in indices:
            key = key_func(refs[index].rel_path)
            assert (
                key not in mapping or mapping[key] == name
            ), f"group {key!r} 跨 split: {mapping[key]!r} 与 {name!r}（refs={refs[index]!r}）"
            mapping[key] = name
    return mapping


def _ratio(ratio=None, **overrides):
    fields = {
        "mode": "ratio",
        "ratio": ratio or {"train": 0.8, "val": 0.2},
        "seed": 42,
        "stratify": "none",
    }
    fields.update(overrides)
    return SplitConfig(**fields)


def _write_image(path, height=8, width=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(path.suffix.lower(), image)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


def _write_spec_file(tmp_path, payload, name="dvx_dataset.yaml", data_root=None):
    """把 payload 写成 spec 文件；``root`` 固定为 ``tmp_path/data``。"""
    if data_root is None:
        data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    document = {
        "version": 1,
        "layout": "folder_per_class",
        "root": "data",
    }
    document.update(payload)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return str(path)


def _write_grouped_classification_data(tmp_path, groups=10, per_group=2):
    """``<tmp>/data/cat/<分钟桶文件名>``：每个分钟桶是一个近重复 group。"""
    root = tmp_path / "data" / "cat"
    for group in range(groups):
        minute = f"2026-01-01_10-{group:02d}-00_1_CCD1.1"
        for frame in range(per_group):
            _write_image(root / f"{minute}({frame}).jpg")
    return tmp_path / "data"


# ---------------------------------------------------------------------------
# schema：新字段可选、默认兼容、非法值报错
# ---------------------------------------------------------------------------


def test_split_config_group_defaults_are_none():
    """新字段可选且默认 None：不配置时行为与修复前完全一致。"""
    config = SplitConfig()
    assert config.group_by is None
    assert config.group_regex is None


def test_schema_accepts_group_options(tmp_path):
    for mode in SPLIT_GROUP_BY_MODES:
        regex = {"dir": None, "filename": r"^(\d{4}-\d{2}-\d{2})", "meta": "session_id"}[mode]
        path = tmp_path / f"{mode}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "data_type": "classification",
                    "layout": "folder_per_class",
                    "root": ".",
                    "classes": ["cat", "dog"],
                    "splits": {
                        "mode": "ratio",
                        "ratio": {"train": 0.8, "val": 0.2},
                        "group_by": mode,
                        "group_regex": regex,
                    },
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        spec = load_spec(str(path))
        assert spec.splits.group_by == mode
        assert spec.splits.group_regex == regex


class TestSchemaGroupValidation:
    @staticmethod
    def _spec_path(tmp_path, splits):
        path = tmp_path / "dvx_dataset.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "data_type": "classification",
                    "layout": "folder_per_class",
                    "root": ".",
                    "classes": ["cat", "dog"],
                    "splits": splits,
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        return str(path)

    def test_invalid_group_by_raises(self, tmp_path):
        path = self._spec_path(
            tmp_path,
            {"mode": "ratio", "ratio": {"train": 1.0}, "group_by": "frame"},
        )
        with pytest.raises(DatasetSpecError, match="group_by") as excinfo:
            load_spec(path)
        assert excinfo.value.hint and "filename" in excinfo.value.hint

    def test_invalid_group_regex_raises(self, tmp_path):
        path = self._spec_path(
            tmp_path,
            {
                "mode": "ratio",
                "ratio": {"train": 1.0},
                "group_by": "filename",
                "group_regex": "(",
            },
        )
        with pytest.raises(DatasetSpecError, match="正则"):
            load_spec(path)

    def test_group_regex_without_group_by_raises(self, tmp_path):
        path = self._spec_path(
            tmp_path,
            {"mode": "ratio", "ratio": {"train": 1.0}, "group_regex": "^(cat)"},
        )
        with pytest.raises(DatasetSpecError, match="group_by"):
            load_spec(path)

    def test_meta_group_by_requires_meta_key(self, tmp_path):
        path = self._spec_path(
            tmp_path,
            {"mode": "ratio", "ratio": {"train": 1.0}, "group_by": "meta"},
        )
        with pytest.raises(DatasetSpecError, match="meta"):
            load_spec(path)

    def test_empty_group_regex_raises(self, tmp_path):
        path = self._spec_path(
            tmp_path,
            {
                "mode": "ratio",
                "ratio": {"train": 1.0},
                "group_by": "filename",
                "group_regex": "  ",
            },
        )
        with pytest.raises(DatasetSpecError, match="group_regex"):
            load_spec(path)

    def test_invalid_group_by_in_split_config_raises(self, tmp_path):
        """手工构造 SplitConfig 的非法 group_by 也要在 spec.validate() 报错。"""
        spec = _spec(
            tmp_path, splits=SplitConfig(mode="ratio", ratio={"train": 1.0}, group_by="bogus")
        )
        with pytest.raises(DatasetSpecError, match="group_by"):
            spec.validate()


# ---------------------------------------------------------------------------
# 分组键：文件名启发式 / 正则 / meta
# ---------------------------------------------------------------------------


class TestFilenameGrouping:
    def test_stem_strips_directory_extension_and_frame_index(self):
        assert filename_stem("A/2026-10-10_19-27-02_6_CCD1.1 (157).jpg") == (
            "2026-10-10_19-27-02_6_CCD1.1"
        )
        assert filename_stem("A/x(12).png") == "x"
        assert filename_stem("A/frame_0042.jpg") == "frame"

    def test_full_timestamp_groups_by_minute(self):
        first = heuristic_filename_group("A/2026-10-10_19-27-02_6_CCD1.1 (1).jpg")
        second = heuristic_filename_group("A/2026-10-10_19-27-59_6_CCD1.1 (2).jpg")
        third = heuristic_filename_group("A/2026-10-10_19-28-01_6_CCD1.1 (3).jpg")
        assert first == "2026-10-10_19:27"
        assert second == first  # 同一分钟 = 同 group（连续帧）
        assert third != first  # 跨分钟 = 新 group

    def test_compact_date_keeps_session_and_camera(self):
        first = heuristic_filename_group("A/CVEP_ZHENYI_T15C_20261012_STY1_1_CCD1.1 (10).jpg")
        second = heuristic_filename_group("A/CVEP_ZHENYI_T15C_20261012_STY1_1_CCD1.1 (11).jpg")
        other = heuristic_filename_group("A/CVEP_ZHENYI_T15C_20261012_STY2_1_CCD5.1 (1).jpg")
        assert first == second
        assert first != other
        assert first == "CVEP_ZHENYI_T15C_20261012_STY1_1_CCD1.1"

    def test_fallback_prefix_before_last_separator(self):
        assert heuristic_filename_group("A/cat_001.jpg") == "cat"
        assert heuristic_filename_group("A/cat-002.jpg") == "cat"
        assert heuristic_filename_group("A/single.png") == "single"

    def test_regex_first_capture_group(self):
        import re

        pattern = re.compile(r"^(scene\d+)_")
        assert filename_group_key("A/scene1_frame1.jpg", pattern) == "scene1"
        assert filename_group_key("A/scene2_frame1.jpg", pattern) == "scene2"
        with pytest.raises(SplitError, match="不匹配"):
            filename_group_key("A/nomatch.jpg", pattern)

    def test_suggested_regex_matches_grouping_style(self):
        assert suggest_filename_regex(["A/2026-01-01_10-00-00_1_CCD1.1(1).jpg"]).startswith("^(")
        assert suggest_filename_regex(["A/2026-01-01_10-00-00_1_CCD1.1(1).jpg"]) == (
            r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})"
        )
        assert suggest_filename_regex(["A/CVEP_T_20261012_1_CCD1.1 (1).jpg"]) == r"^(.+)$"
        assert suggest_filename_regex(["A/cat_001.jpg"]) == r"^([^_\-]+)"


# ---------------------------------------------------------------------------
# ratio + group_by：同 group 不跨 split、比例逼近、分层
# ---------------------------------------------------------------------------


class TestGroupedRatioSplit:
    def test_same_group_never_crosses_split(self, tmp_path):
        refs = _refs_with_filename_groups(groups=10, per_group=10)
        result = build_splits(refs, _ratio(group_by="filename"), _spec(tmp_path))

        mapping = _group_of(result, refs, heuristic_filename_group)
        assert len(mapping) == 10
        assert {len(indices) for indices in result.splits.values()} == {80, 20}
        assert result.stats["groups"]["cross_split"] == 0
        assert result.stats["groups"]["total_groups"] == 10
        assert result.stats["groups"]["splits"]["train"]["groups"] == 8

    def test_ratio_close_to_target(self, tmp_path):
        refs = _refs_with_filename_groups(groups=19, per_group=7)
        result = build_splits(refs, _ratio(group_by="filename"), _spec(tmp_path))

        total = len(refs)
        train = len(result.splits["train"])
        assert abs(train / total - 0.8) <= 0.03, result.splits
        assert total == 133

    def test_deterministic_for_same_seed_and_input_order(self, tmp_path):
        refs = _refs_with_filename_groups(groups=8, per_group=6)
        first = build_splits(refs, _ratio(group_by="filename"), _spec(tmp_path))
        reversed_refs = list(reversed(refs))
        reversed_result = build_splits(reversed_refs, _ratio(group_by="filename"), _spec(tmp_path))
        rel_first = {
            refs[index].rel_path: name
            for name, indices in first.splits.items()
            for index in indices
        }
        rel_second = {
            reversed_refs[index].rel_path: name
            for name, indices in reversed_result.splits.items()
            for index in indices
        }
        assert rel_first == rel_second

    def test_different_seed_changes_assignment(self, tmp_path):
        refs = _refs_with_filename_groups(groups=10, per_group=10)
        spec = _spec(tmp_path)
        mappings = set()
        for seed in range(5):
            result = build_splits(refs, _ratio(group_by="filename", seed=seed), spec)
            mapping = tuple(
                (key, name)
                for key, name in sorted(_group_of(result, refs, heuristic_filename_group).items())
            )
            mappings.add(mapping)
        assert len(mappings) > 1

    def test_stratified_class_balances_each_class(self, tmp_path):
        refs = _refs_with_filename_groups(groups=20, per_group=5)
        # 每组 5 个样本同属一个类：group 交替 cat / dog
        for group in range(20):
            for index in range(group * 5, group * 5 + 5):
                refs[index].label = group % 2
        result = build_splits(refs, _ratio(group_by="filename", stratify="class"), _spec(tmp_path))

        per_class = result.stats["splits"]["val"]["per_class"]
        assert per_class == {"cat": 10, "dog": 10}
        assert result.stats["groups"]["cross_split"] == 0

    def test_group_by_dir_ratio(self, tmp_path):
        refs = [
            FakeRef(rel_path=f"c{label}/{index:02d}.jpg", label=label)
            for label in range(10)
            for index in range(2)
        ]
        result = build_splits(
            refs,
            _ratio(group_by="dir", stratify="none"),
            _spec(tmp_path, classes=[f"c{i}" for i in range(10)]),
        )

        mapping = _group_of(result, refs, lambda rel: rel.split("/")[0])
        assert len(mapping) == 10
        assert {len(indices) for indices in result.splits.values()} == {16, 4}
        assert result.stats["groups"]["cross_split"] == 0

    def test_group_by_meta(self, tmp_path):
        refs = []
        for session in range(10):
            for index in range(4):
                refs.append(
                    FakeRef(
                        rel_path=f"cat/s{session}_{index}.jpg",
                        label=session % 2,
                        meta={"session_id": f"session-{session}"},
                    )
                )
        config = _ratio(
            group_by="meta", group_regex="session_id", stratify="none", ratio={"train": 1.0}
        )
        result = build_splits(refs, config, _spec(tmp_path))

        mapping = _group_of(result, refs, lambda rel: rel.split("/")[1].split("_")[0])
        assert len(mapping) == 10
        assert len(result.splits["train"]) == 40
        assert result.stats["groups"]["cross_split"] == 0

    def test_meta_group_missing_field_raises(self, tmp_path):
        refs = [FakeRef(rel_path="cat/a.jpg", label=0)]
        config = _ratio(group_by="meta", group_regex="session_id", ratio={"train": 1.0})
        with pytest.raises(SplitError, match="session_id"):
            build_splits(refs, config, _spec(tmp_path))

    def test_train_fallback_moves_whole_group(self, tmp_path):
        refs = _refs_with_filename_groups(groups=2, per_group=10)
        config = _ratio(ratio={"train": 0.01, "val": 0.99}, group_by="filename", stratify="none")
        result = build_splits(refs, config, _spec(tmp_path))

        assert result.splits["train"], "train 必须非空"
        train_groups = {
            heuristic_filename_group(refs[index].rel_path) for index in result.splits["train"]
        }
        assert len(train_groups) == 1
        assert any("整组移动" in warning for warning in result.stats["warnings"])
        assert result.stats["groups"]["cross_split"] == 0

    def test_group_regex_no_match_raises(self, tmp_path):
        refs = [FakeRef(rel_path="cat/a.jpg", label=0), FakeRef(rel_path="cat/b.jpg", label=0)]
        config = _ratio(group_by="filename", group_regex=r"^(\d+)_")
        with pytest.raises(SplitError, match="不匹配"):
            build_splits(refs, config, _spec(tmp_path))

    def test_invalid_group_by_raises_split_error(self, tmp_path):
        refs = [FakeRef(rel_path="cat/a.jpg", label=0), FakeRef(rel_path="cat/b.jpg", label=0)]
        config = _ratio(group_by="bogus")
        with pytest.raises(SplitError, match="group_by"):
            build_splits(refs, config, _spec(tmp_path))


# ---------------------------------------------------------------------------
# 未配置 group：行为与修复前完全一致
# ---------------------------------------------------------------------------


def test_default_ratio_split_has_no_group_stats(tmp_path):
    refs = _refs_with_filename_groups(groups=10, per_group=10)
    result = build_splits(refs, _ratio(), _spec(tmp_path))

    assert "groups" not in result.stats
    assert {len(indices) for indices in result.splits.values()} == {80, 20}


# ---------------------------------------------------------------------------
# dir / list：归属不变，只审计「同 group 跨 split」
# ---------------------------------------------------------------------------


class TestGroupAuditOnlyModes:
    def test_list_mode_keeps_assignment_and_reports_cross_split(self, tmp_path):
        refs = [
            FakeRef(rel_path="cat/a.jpg", label=0),
            FakeRef(rel_path="cat/b.jpg", label=0),
            FakeRef(rel_path="cat/c.jpg", label=0),
            FakeRef(rel_path="cat/d.jpg", label=0),
        ]
        list_path = tmp_path / "split.json"
        list_path.write_text(
            json.dumps(
                {
                    "train": ["cat/a.jpg", "cat/b.jpg"],
                    "val": ["cat/c.jpg", "cat/d.jpg"],
                }
            ),
            encoding="utf-8",
        )
        config = SplitConfig(
            mode="list", list_file=str(list_path), group_by="dir", seed=42, stratify="none"
        )
        result = build_splits(refs, config, _spec(tmp_path))

        assert [index for index in result.splits["train"]] == [0, 1]
        assert [index for index in result.splits["val"]] == [2, 3]
        groups = result.stats["groups"]
        assert groups["total_groups"] == 1
        assert groups["cross_split"] == 1
        assert any("仅审计报告" in warning for warning in result.stats["warnings"])
        assert "跨 split" in result.summary()

    def test_dir_mode_keeps_assignment_and_reports_cross_split(self, tmp_path):
        refs = [
            FakeRef(rel_path="cat/2026-01-01_10-00-00_1_CCD1.1(1).jpg", label=0),
            FakeRef(rel_path="dog/2026-01-01_10-00-00_1_CCD1.1(2).jpg", label=1),
            FakeRef(rel_path="cat/2026-01-01_10-05-00_1_CCD1.1(3).jpg", label=0),
            FakeRef(rel_path="dog/2026-01-01_10-05-00_1_CCD1.1(4).jpg", label=1),
        ]
        config = SplitConfig(
            mode="dir",
            dir_map={"train": "cat", "val": "dog"},
            group_by="filename",
            seed=42,
            stratify="none",
        )
        result = build_splits(refs, config, _spec(tmp_path))

        # dir 模式归属不变：cat 全在 train、dog 全在 val
        assert [refs[index].rel_path for index in result.splits["train"]] == [
            "cat/2026-01-01_10-00-00_1_CCD1.1(1).jpg",
            "cat/2026-01-01_10-05-00_1_CCD1.1(3).jpg",
        ]
        assert result.stats["groups"]["cross_split"] == 2
        assert any("仅审计报告" in warning for warning in result.stats["warnings"])

    def test_ungrouped_list_mode_has_no_group_stats(self, tmp_path):
        refs = [FakeRef(rel_path="cat/a.jpg", label=0), FakeRef(rel_path="cat/b.jpg", label=0)]
        list_path = tmp_path / "split.json"
        list_path.write_text(
            json.dumps({"train": ["cat/a.jpg"], "val": ["cat/b.jpg"]}), encoding="utf-8"
        )
        result = build_splits(
            refs,
            SplitConfig(mode="list", list_file=str(list_path), seed=42, stratify="none"),
            _spec(tmp_path),
        )
        assert "groups" not in result.stats


# ---------------------------------------------------------------------------
# compute_group_stats：跨 split 统计口径
# ---------------------------------------------------------------------------


def test_compute_group_stats_counts_cross_split_groups():
    refs = [FakeRef(rel_path=f"cat/{index}.jpg") for index in range(5)]
    splits = {"train": [0, 1, 2], "val": [3, 4]}
    keys = {0: "g1", 1: "g1", 2: "g2", 3: "g2", 4: "g3"}

    stats = compute_group_stats(refs, splits, keys, ["train", "val"])

    assert stats["total_groups"] == 3
    assert stats["cross_split"] == 1
    assert stats["cross_split_samples"] == 2
    assert stats["splits"]["train"] == {"samples": 3, "groups": 2}
    assert stats["splits"]["val"] == {"samples": 2, "groups": 2}
    assert stats["examples"][0]["group"] == "g2"


# ---------------------------------------------------------------------------
# check_dataset 端到端
# ---------------------------------------------------------------------------


def _run_check(capsys, args):
    from tools import check_dataset

    capsys.readouterr()
    exit_code = check_dataset.main(args)
    stdout = capsys.readouterr().out
    return exit_code, stdout


def test_check_dataset_default_has_no_group_audit(tmp_path, capsys):
    """默认不启用 group 审计：输出结构与修复前兼容。"""
    _write_grouped_classification_data(tmp_path, groups=10, per_group=2)
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {"mode": "ratio", "ratio": {"train": 0.8, "val": 0.2}, "seed": 42},
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)

    assert exit_code == 0
    assert "group_audit" not in report
    assert "近重复" not in stdout


def test_check_dataset_group_audit_heuristic_reports_leak_without_failing(tmp_path, capsys):
    """未配置 group_by：--group-audit 用启发式报告跨 split 泄漏，但不失败。"""
    _write_grouped_classification_data(tmp_path, groups=10, per_group=2)
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {"mode": "ratio", "ratio": {"train": 0.8, "val": 0.2}, "seed": 42},
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--json", "--group-audit"])
    report = json.loads(stdout)

    assert exit_code == 0, report["errors"]
    audit = report["group_audit"]
    assert audit["source"] == "heuristic"
    assert audit["total_groups"] == 10
    assert audit["cross_split_groups"] > 0
    assert audit["suggested_regex"] == r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})"
    assert any("建议配置 splits.group_by: filename" in item for item in report["warnings"])


def test_check_dataset_configured_group_asserts_zero_cross(tmp_path, capsys):
    """配置 ratio + group_by：切分器保证 0 跨 split，审计断言通过。"""
    _write_grouped_classification_data(tmp_path, groups=10, per_group=2)
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {
                "mode": "ratio",
                "ratio": {"train": 0.8, "val": 0.2},
                "seed": 42,
                "group_by": "filename",
            },
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--json", "--split-preview"])
    report = json.loads(stdout)

    assert exit_code == 0, report["errors"]
    assert report["group_audit"]["source"] == "configured"
    assert report["group_audit"]["cross_split_groups"] == 0
    assert report["split_preview"]["groups"]["cross_split"] == 0
    assert report["split_preview"]["groups"]["total_groups"] == 10


def test_check_dataset_configured_list_mode_reports_cross_split(tmp_path, capsys):
    """配置 list + group_by：归属不变，跨 split 只报告不失败。"""
    data_root = tmp_path / "data"
    for name in ("a", "b", "c", "d"):
        _write_image(data_root / "cat" / f"{name}.jpg")
    list_path = tmp_path / "split_list.json"
    list_path.write_text(
        json.dumps({"train": ["cat/a.jpg", "cat/b.jpg"], "val": ["cat/c.jpg", "cat/d.jpg"]}),
        encoding="utf-8",
    )
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {
                "mode": "list",
                "list_file": "split_list.json",
                "group_by": "dir",
                "seed": 42,
            },
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--json", "--group-audit"])
    report = json.loads(stdout)

    assert exit_code == 0, report["errors"]
    audit = report["group_audit"]
    assert audit["source"] == "configured"
    assert audit["cross_split_groups"] == 1
    assert any("仅报告" in item for item in audit["warnings"])
    assert report["ok"] is True


def test_check_dataset_meta_group_missing_field_fails(tmp_path, capsys):
    """配置 meta 分组但扫描器没写该 meta 字段：显式报错，不静默退化。"""
    _write_grouped_classification_data(tmp_path, groups=4, per_group=1)
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {
                "mode": "ratio",
                "ratio": {"train": 0.8, "val": 0.2},
                "seed": 42,
                "group_by": "meta",
                "group_regex": "session_id",
            },
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)

    assert exit_code == 1
    assert report["ok"] is False
    assert any("group 审计失败" in item for item in report["errors"])


def test_check_dataset_group_audit_text_section(tmp_path, capsys):
    _write_grouped_classification_data(tmp_path, groups=10, per_group=2)
    spec_path = _write_spec_file(
        tmp_path,
        {
            "data_type": "classification",
            "classes": ["cat"],
            "splits": {"mode": "ratio", "ratio": {"train": 0.8, "val": 0.2}, "seed": 42},
        },
    )

    exit_code, stdout = _run_check(capsys, ["--spec", spec_path, "--group-audit"])

    assert exit_code == 0
    assert "近重复 / group 审计:" in stdout
    assert "跨 split 的 group" in stdout
    assert "建议: splits.group_by: filename" in stdout
