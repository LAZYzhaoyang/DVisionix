# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-051 回归测试：SplitResult 样本指纹校验与检测分层（box/主类）。
"""BUG-051 回归测试：``SplitResult`` 样本指纹与检测 ``stratify: class``。

背景：

- 旧 ``SplitResult`` 只保存下标与 ``stats.total``，加载时不校验「下标是否仍指向原样本」：
  数据集增删/改名样本后，旧切分可能静默映射到错误样本（只查越界）；
- 检测数据集没有分类 ``label``，``_stratify_key`` 退化为 ``__unlabeled__`` 常量，
  配置 ``stratify: class`` 与 ``none`` 结果完全相同且无任何提示。

修复后的契约：

- ``SplitResult`` 新增 ``fingerprint``（``sha256:<hex>``，按 ``refs`` 顺序对
  ``rel_path`` 求哈希）与 ``sample_count``；``build_splits`` 自动填充，``save`` 落盘，
  ``load`` 读取并校验字段类型；
- ``DVXDataset`` 使用 ``split_result`` 时校验指纹/样本数：不一致抛 ``SplitError``
  （提示重新 ``build_splits``/``save``，或先运行 ``init_dataset`` 检查数据）；
- 旧 split 文件（无 ``fingerprint``/``sample_count``）：``stats.total`` 与当前样本数
  不符 → 报错；数量一致 → 仅告警（无法确认下标仍指向原样本）；缺 ``stats.total``
  时保留原有越界/重复校验；
- 检测 ``stratify: class`` 按「主类 + 框数分箱」分层（空标注单独成组），
  使 val 的主类/框数分布与整体一致；检测样本缺少 boxes/labels、分割样本无类别标签时
  发出明确 ``stats.warnings``（不再静默退化）。
"""

import dataclasses
import json
import os

import cv2
import numpy as np
import pytest
import yaml

from dvisionix.data import DVXDataset
from dvisionix.data.spec.scan import scan_samples
from dvisionix.data.spec.schema import DVXDatasetSpec, ParseConfig, SplitConfig, load_spec
from dvisionix.data.spec.split import SplitResult, build_splits
from dvisionix.errors import SplitError

pytestmark = pytest.mark.unit

REAL_DATA_ROOT = "/data/lzy/DVisionix/project/data"


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FakeRef:
    """与 SampleRef 切分/分层相关字段等价的测试夹具（检测样本带 labels）。"""

    rel_path: str
    label: int | None = None
    task: str | None = None
    labels: np.ndarray | None = None
    boxes: np.ndarray | None = None
    meta: dict = dataclasses.field(default_factory=dict)


def _write_image(path):
    """写一张可解码的小图（只做存在性/可读性夹具，不参与切分）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(buffer.tobytes())


def _make_cls_spec(tmp_path, n_per_class=3, ratio=None, stratify="class"):
    """构造一个最小文件夹分类数据集（每类 n_per_class 张图）与 spec。"""
    root = tmp_path / "data"
    for cls in ("cat", "dog"):
        for index in range(n_per_class):
            _write_image(root / cls / f"{cls}_{index}.png")
    spec = DVXDatasetSpec(
        version=1,
        data_type="classification",
        layout="folder_per_class",
        root=str(root),
        classes=["cat", "dog"],
        tasks=None,
        splits=SplitConfig(
            mode="ratio",
            ratio=ratio or {"train": 0.5, "val": 0.5},
            seed=42,
            stratify=stratify,
        ),
        parse=ParseConfig(),
        spec_path=str(tmp_path / "dvx_dataset.yaml"),
    )
    return spec, root


def _make_det_spec(tmp_path, classes=("a", "b")):
    root = tmp_path / "root"
    root.mkdir(parents=True, exist_ok=True)
    return DVXDatasetSpec(
        version=1,
        data_type="detection",
        layout="labelme",
        root=str(root),
        classes=list(classes),
        tasks=None,
        splits=None,
        parse=ParseConfig(),
        spec_path=str(tmp_path / "dvx_dataset.yaml"),
    )


def _det_refs():
    """构造检测夹具：40 个单框 class0 + 20 个 5 框 class1 + 10 个空标注。"""
    refs = []
    for index in range(40):
        refs.append(FakeRef(rel_path=f"a/single_{index:03d}.jpg", labels=np.array([0])))
    for index in range(20):
        refs.append(FakeRef(rel_path=f"b/multi_{index:03d}.jpg", labels=np.array([1] * 5)))
    for index in range(10):
        refs.append(
            FakeRef(rel_path=f"c/empty_{index:03d}.jpg", labels=np.array([], dtype=np.int64))
        )
    return refs


def _ratio_config(**overrides):
    fields = {
        "mode": "ratio",
        "ratio": {"train": 0.8, "val": 0.2},
        "seed": 42,
        "stratify": "class",
    }
    fields.update(overrides)
    return SplitConfig(**fields)


def _split_strata(result, refs):
    """返回 {split: (单框 class0 数, 5 框 class1 数, 空标注数)}。"""
    counts = {}
    for name, indices in result.splits.items():
        single = sum(1 for i in indices if refs[i].rel_path.startswith("a/"))
        multi = sum(1 for i in indices if refs[i].rel_path.startswith("b/"))
        empty = sum(1 for i in indices if refs[i].rel_path.startswith("c/"))
        counts[name] = (single, multi, empty)
    return counts


# ---------------------------------------------------------------------------
# 指纹生成 / 落盘 / 加载
# ---------------------------------------------------------------------------


def test_build_splits_records_fingerprint_and_sample_count(tmp_path):
    spec, _root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)

    assert result.sample_count == len(refs) == 6
    assert isinstance(result.fingerprint, str)
    assert result.fingerprint.startswith("sha256:")
    assert len(result.fingerprint) == len("sha256:") + 64
    # 同输入可复现
    again = build_splits(refs, spec.splits, spec)
    assert again.fingerprint == result.fingerprint
    assert again.sample_count == result.sample_count


def test_save_load_roundtrip_keeps_fingerprint_and_maps_samples(tmp_path):
    spec, _root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["fingerprint"] == result.fingerprint
    assert payload["sample_count"] == len(refs)

    loaded = SplitResult.load(str(target))
    assert loaded == result
    assert loaded.fingerprint == result.fingerprint
    assert loaded.sample_count == result.sample_count

    dataset = DVXDataset(spec, split="train", split_result=loaded)
    assert [ref.rel_path for ref in dataset.refs] == [
        refs[index].rel_path for index in result.splits["train"]
    ]


def test_added_sample_invalidates_old_split(tmp_path):
    """增样本后旧 split 的样本数不符 → SplitError（修复前只查越界，静默通过）。"""
    spec, root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    loaded = SplitResult.load(str(target))

    _write_image(root / "dog" / "dog_3.png")
    assert len(scan_samples(spec)) == len(refs) + 1

    with pytest.raises(SplitError) as excinfo:
        DVXDataset(spec, split="train", split_result=loaded)
    assert "样本数" in str(excinfo.value)
    assert "重新" in (excinfo.value.hint or "")


def test_deleted_sample_invalidates_old_split(tmp_path):
    spec, root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    loaded = SplitResult.load(str(target))

    os.remove(root / "cat" / "cat_1.png")
    assert len(scan_samples(spec)) == len(refs) - 1

    with pytest.raises(SplitError, match="样本数"):
        DVXDataset(spec, split="train", split_result=loaded)


def test_renamed_sample_invalidates_old_split_even_with_same_count(tmp_path):
    """样本数不变、rel_path 改变（重命名/换序）也必须被指纹拦截。"""
    spec, root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    loaded = SplitResult.load(str(target))

    os.rename(root / "cat" / "cat_0.png", root / "cat" / "cat_9.png")
    assert len(scan_samples(spec)) == len(refs)

    with pytest.raises(SplitError, match="指纹"):
        DVXDataset(spec, split="train", split_result=loaded)


def test_tampered_fingerprint_or_sample_count_is_rejected(tmp_path):
    spec, _root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    base = json.loads(target.read_text(encoding="utf-8"))

    tampered = dict(base, fingerprint="sha256:" + "0" * 64)
    target.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SplitError, match="指纹"):
        DVXDataset(spec, split="train", split_result=SplitResult.load(str(target)))

    tampered = dict(base, sample_count=len(refs) + 5)
    target.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SplitError, match="样本数"):
        DVXDataset(spec, split="train", split_result=SplitResult.load(str(target)))


@pytest.mark.parametrize(
    "patch",
    [
        {"fingerprint": 123},
        {"fingerprint": ""},
        {"fingerprint": "md5:abc"},
        {"sample_count": "6"},
        {"sample_count": -1},
        {"sample_count": True},
    ],
)
def test_load_rejects_malformed_fingerprint_fields(tmp_path, patch):
    spec, _root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload.update(patch)
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SplitError):
        SplitResult.load(str(target))


# ---------------------------------------------------------------------------
# 旧 split 文件兼容
# ---------------------------------------------------------------------------


def _strip_fingerprint_fields(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("fingerprint", None)
    payload.pop("sample_count", None)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_legacy_split_without_fingerprint_loads_with_warning(tmp_path):
    spec, _root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    _strip_fingerprint_fields(target)

    loaded = SplitResult.load(str(target))
    assert loaded.fingerprint is None
    assert loaded.sample_count is None

    with pytest.warns(UserWarning, match="指纹"):
        dataset = DVXDataset(spec, split="train", split_result=loaded)
    assert [ref.rel_path for ref in dataset.refs] == [
        refs[index].rel_path for index in result.splits["train"]
    ]


def test_legacy_split_with_count_mismatch_is_rejected(tmp_path):
    spec, root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    _strip_fingerprint_fields(target)
    loaded = SplitResult.load(str(target))

    _write_image(root / "dog" / "dog_3.png")
    with pytest.raises(SplitError, match="样本数"):
        DVXDataset(spec, split="train", split_result=loaded)


def test_legacy_split_same_count_rename_only_warns(tmp_path):
    """旧格式只有样本数可校验：同数改名无法识别，必须明确告警（兼容策略）。"""
    spec, root = _make_cls_spec(tmp_path)
    refs = scan_samples(spec)
    result = build_splits(refs, spec.splits, spec)
    target = tmp_path / "split.json"
    result.save(str(target))
    _strip_fingerprint_fields(target)
    loaded = SplitResult.load(str(target))

    os.rename(root / "cat" / "cat_0.png", root / "cat" / "cat_9.png")
    with pytest.warns(UserWarning, match="指纹"):
        dataset = DVXDataset(spec, split="train", split_result=loaded)
    assert len(dataset) == len(result.splits["train"])


def test_legacy_split_without_total_keeps_out_of_range_and_duplicate_checks(tmp_path):
    """手写旧 split（无 fingerprint/无 stats.total）保持原有越界/重复报错语义。"""
    spec, _root = _make_cls_spec(tmp_path)
    with pytest.raises(SplitError, match="越界"):
        DVXDataset(
            spec,
            split="train",
            split_result=SplitResult(splits={"train": [99]}, stats={}, mode="list", seed=None),
        )
    with pytest.raises(SplitError, match="重复"):
        DVXDataset(
            spec,
            split="train",
            split_result=SplitResult(splits={"train": [0, 0]}, stats={}, mode="list", seed=None),
        )


# ---------------------------------------------------------------------------
# 检测 stratify: class：按主类 + 框数分箱分层
# ---------------------------------------------------------------------------


def test_detection_stratify_class_balances_primary_class_and_box_count(tmp_path):
    spec = _make_det_spec(tmp_path)
    refs = _det_refs()

    stratified = build_splits(refs, _ratio_config(stratify="class"), spec)
    unstratified = build_splits(refs, _ratio_config(stratify="none"), spec)

    # 不再与 none 相同（修复前 _stratify_key 退化为常量，二者逐位相等）
    assert stratified.splits != unstratified.splits
    # 检测没有分类 label，per_class 口径不变
    assert stratified.stats["splits"]["val"]["per_class"] == {}

    # 每层按 0.8/0.2 严格配额：40 单框 class0 → val 8；20 个 5 框 class1 → val 4；
    # 10 个空标注 → val 2
    assert _split_strata(stratified, refs) == {
        "train": (32, 16, 8),
        "val": (8, 4, 2),
    }

    # 框数分布更均衡：train/val 平均每样本框数一致（2.0）
    def _mean_boxes(indices):
        return float(np.mean([len(refs[i].labels) for i in indices]))

    assert _mean_boxes(stratified.splits["train"]) == pytest.approx(2.0)
    assert _mean_boxes(stratified.splits["val"]) == pytest.approx(2.0)
    assert not any("stratify" in warning for warning in stratified.stats["warnings"])


def test_detection_stratify_class_majority_class_wins():
    """主类取框数最多的类别；同票取较小类别 id（保证键稳定可复现）。"""
    refs = [
        FakeRef(rel_path="x/0.jpg", labels=np.array([1, 0, 1])),  # 主类 1
        FakeRef(rel_path="x/1.jpg", labels=np.array([0, 1])),  # 同票 → 取 0
        FakeRef(rel_path="x/2.jpg", labels=np.array([1, 1, 1, 1, 1, 1])),  # 主类 1
    ]
    from dvisionix.data.spec.split import _stratify_key

    assert _stratify_key(refs[0]) == ("det", 1, 3)
    assert _stratify_key(refs[1]) == ("det", 0, 2)
    assert _stratify_key(refs[2]) == ("det", 1, 4)  # 5 个框归入 4+ 分箱


def test_detection_stratify_without_labels_warns_and_degrades_to_random(tmp_path):
    spec = _make_det_spec(tmp_path)
    refs = [FakeRef(rel_path=f"img/{index:03d}.jpg") for index in range(25)]

    stratified = build_splits(refs, _ratio_config(stratify="class"), spec)
    unstratified = build_splits(refs, _ratio_config(stratify="none"), spec)

    assert stratified.splits == unstratified.splits
    matched = [warning for warning in stratified.stats["warnings"] if "stratify" in warning]
    assert matched, stratified.stats["warnings"]
    assert "未标注" in matched[0] or "__unlabeled__" in matched[0]


def test_segmentation_stratify_class_warns_about_degenerate_grouping(tmp_path):
    root = tmp_path / "root"
    root.mkdir(parents=True, exist_ok=True)
    spec = DVXDatasetSpec(
        version=1,
        data_type="segmentation",
        layout="labelme",
        root=str(root),
        classes=["__background__", "cat"],
        tasks=None,
        splits=None,
        parse=ParseConfig(),
        spec_path=str(tmp_path / "dvx_dataset.yaml"),
    )
    refs = [FakeRef(rel_path=f"img/{index:03d}.jpg") for index in range(20)]

    stratified = build_splits(refs, _ratio_config(stratify="class"), spec)
    unstratified = build_splits(refs, _ratio_config(stratify="none"), spec)

    assert stratified.splits == unstratified.splits
    matched = [warning for warning in stratified.stats["warnings"] if "stratify" in warning]
    assert matched, stratified.stats["warnings"]
    assert "segmentation" in matched[0]


def test_detection_grouped_stratify_uses_box_keys(tmp_path):
    """group_by + 检测 stratify：整组不跨 split，且按主类配额均衡。"""
    spec = _make_det_spec(tmp_path)
    refs = []
    for group in range(20):
        primary = group % 2
        for index in range(5):
            refs.append(
                FakeRef(
                    rel_path=f"g{group:02d}/img_{index:02d}.jpg",
                    labels=np.array([primary] * 3),
                    boxes=np.zeros((3, 4), dtype=np.float32),
                )
            )
    config = _ratio_config(stratify="class", group_by="dir")
    result = build_splits(refs, config, spec)

    assert result.stats["groups"]["cross_split"] == 0
    val = result.splits["val"]
    assert len(val) == 20
    assert sum(1 for i in val if int(refs[i].labels[0]) == 0) == 10
    assert sum(1 for i in val if int(refs[i].labels[0]) == 1) == 10
    # 整组不拆：每个 gNN 目录只出现在一个 split
    seen = {}
    for name, indices in result.splits.items():
        for index in indices:
            group = refs[index].rel_path.split("/")[0]
            assert group not in seen or seen[group] == name
            seen[group] = name


# ---------------------------------------------------------------------------
# 真实数据只读回归：/tmp 复制 spec（改写 root 为绝对路径）生成带指纹 split
# ---------------------------------------------------------------------------


def _copy_spec_to_tmp(real_spec_path, tmp_path):
    """把真实 spec 复制到 /tmp 并把 root 改为绝对路径（不写真实数据目录）。"""
    with open(real_spec_path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    root = payload.get("root", ".")
    if not os.path.isabs(root):
        payload["root"] = os.path.normpath(os.path.join(os.path.dirname(real_spec_path), root))
    target = tmp_path / f"{os.path.basename(os.path.dirname(real_spec_path))}_dvx_dataset.yaml"
    target.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


@pytest.mark.integration
@pytest.mark.skipif(
    not os.path.isdir(REAL_DATA_ROOT),
    reason="真实数据 /data/lzy/DVisionix/project/data 仅本机存在（TD-029：CI 无 project/data）",
)
def test_real_data_fingerprint_split_build_and_reload(tmp_path):
    """4 套真实数据的 spec 复制到 /tmp 后：build → save → load → DVXDataset 可构建。"""
    names = ("cls", "det", "multicls", "seg")
    for name in names:
        real_spec = os.path.join(REAL_DATA_ROOT, name, "dvx_dataset.yaml")
        assert os.path.isfile(real_spec), real_spec
        copied = _copy_spec_to_tmp(real_spec, tmp_path)
        spec = load_spec(str(copied))
        assert spec.splits is not None, f"{name}: 真实 spec 应配置 splits"
        refs = scan_samples(spec)
        assert refs, f"{name}: 真实数据扫描不应为空"

        result = build_splits(refs, spec.splits, spec)
        assert result.sample_count == len(refs)
        assert result.fingerprint and result.fingerprint.startswith("sha256:")

        split_path = tmp_path / f"{name}_split.json"
        result.save(str(split_path))
        loaded = SplitResult.load(str(split_path))
        assert loaded == result

        # 带指纹 split 可被 DVXDataset 接受；每个 split 的 refs 与切分下标一致
        for split_name in result.splits:
            dataset = DVXDataset(spec, split=split_name, split_result=loaded)
            assert [ref.rel_path for ref in dataset.refs] == [
                refs[index].rel_path for index in result.splits[split_name]
            ]
        # 真实数据文件未被改动：复制后的 spec 与扫描仍一致
        assert len(scan_samples(spec)) == len(refs)

    # 清理显式放 /tmp：tmp_path 本身由 pytest 管理；确保没有写到真实数据
    assert not os.path.exists(os.path.join(REAL_DATA_ROOT, "cls_split.json"))
