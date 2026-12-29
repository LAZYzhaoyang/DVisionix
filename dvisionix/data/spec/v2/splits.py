# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的严格切分、唯一版化清单与隔离审计。
"""Strict v2 split resolution, versioned partition manifest and isolation audits.

Only the approved canonical manifest structure is accepted:

``version: 2`` / ``source_fingerprint`` / ``partition_fingerprint`` /
``seed`` / ``isolate: {identity, group, media_hash}`` /
``splits: {split: [sample_id, ...]}``.

The manifest binds the logical source (records + classes + relations + media),
the partition membership and the isolation rules.  Bare split mappings, v1
SplitResult files and migration/fallback paths are rejected.  Seed, isolate
policy and split-generation strategy do not enter the partition-membership
fingerprint.
"""

from __future__ import annotations

import math
import os
import posixpath
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import yaml

from dvisionix.data.spec.grouping import filename_group_key
from dvisionix.errors import SplitError

from .diagnostics import Diagnostic
from .fingerprints import compute_partition_fingerprint, compute_source_fingerprint
from .records import CanonicalRecord, PairRelation
from .schema import SPLIT_NAMES, V2DatasetSpec, load_v2_spec, resolve_spec_file
from .sources import adapt_source
from .strict import DuplicateKeyError, describe_duplicate, load_yaml_strict

__all__ = [
    "IsolationPolicy",
    "PartitionManifest",
    "SplitBuild",
    "build_splits_v2",
    "generate_partition_manifest",
]

_FINGERPRINT_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_ISOLATE_KEYS = {"identity", "group", "media_hash"}
_MANIFEST_KEYS = {
    "version",
    "source_fingerprint",
    "partition_fingerprint",
    "seed",
    "isolate",
    "splits",
}


@dataclass(frozen=True)
class IsolationPolicy:
    """Executed isolation units declared by a partition manifest/report."""

    identity: bool = True
    group: bool = True
    media_hash: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "identity": self.identity,
            "group": self.group,
            "media_hash": self.media_hash,
        }


@dataclass(frozen=True)
class PartitionManifest:
    """Canonical version-2 partition manifest content."""

    version: int
    source_fingerprint: str
    partition_fingerprint: str
    seed: Optional[int]
    isolate: IsolationPolicy
    splits: Mapping[str, tuple[str, ...]]

    def metadata_to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source_fingerprint": self.source_fingerprint,
            "partition_fingerprint": self.partition_fingerprint,
            "seed": self.seed,
            "isolate": self.isolate.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.metadata_to_dict()
        payload["splits"] = {
            name: list(self.splits[name]) for name in SPLIT_NAMES if name in self.splits
        }
        return payload


@dataclass(frozen=True)
class SplitBuild:
    """Resolved splits plus non-fatal warnings, report and canonical manifest."""

    splits: Mapping[str, tuple[str, ...]]
    available_splits: tuple[str, ...]
    warnings: tuple[Diagnostic, ...]
    report: Mapping[str, Any]
    manifest: Optional[PartitionManifest] = None


def _split_err(message: str, hint: Optional[str] = None) -> SplitError:
    return SplitError(message, hint=hint)


def _require_fingerprint(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _FINGERPRINT_RE.match(value):
        raise _split_err(
            f"{field_name} 必须是 'sha256:<64 hex>'，实际为 {value!r}",
            hint="由 generate_partition_manifest/转换 Writer 计算，不靠手写猜测",
        )
    return value


def _require_seed(value: Any, field_name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _split_err(
            f"{field_name} 必须是整数或 null，实际为 {type(value).__name__}: {value!r}",
            hint="外部固定分区记录 null；随机划分记录实际 seed",
        )
    return value


def _parse_isolate_policy(
    raw: Any,
    *,
    field_name: str,
    default: Optional[IsolationPolicy] = None,
) -> IsolationPolicy:
    if raw is None:
        if default is None:
            raise _split_err(
                f"{field_name} 必须显式提供 {{identity, group, media_hash}}",
                hint="三个隔离单位均为布尔值；不接受缺省猜测",
            )
        return default
    if not isinstance(raw, Mapping):
        raise _split_err(
            f"{field_name} 必须是映射 {{identity, group, media_hash}}，"
            f"实际为 {type(raw).__name__}"
        )
    unknown = sorted(str(key) for key in raw if key not in _ISOLATE_KEYS)
    missing = sorted(_ISOLATE_KEYS - set(raw))
    if unknown or missing:
        raise _split_err(
            f"{field_name} 字段不完整/含未知字段: missing={missing}, unknown={unknown}",
            hint="唯一结构要求 identity/group/media_hash 三个布尔值",
        )
    values: dict[str, bool] = {}
    for key in ("identity", "group", "media_hash"):
        value = raw[key]
        if not isinstance(value, bool):
            raise _split_err(
                f"{field_name}.{key} 必须是布尔值，实际为 {value!r}",
                hint="隔离规则必须显式且可执行，不接受字符串/数字",
            )
        values[key] = value
    return IsolationPolicy(**values)


def _normalize_split_mapping(
    sample_ids: set[str],
    candidate: Any,
    *,
    context: str,
) -> dict[str, tuple[str, ...]]:
    """Validate unique/full coverage and return canonical split mapping."""
    if not isinstance(candidate, Mapping):
        raise _split_err(
            f"{context} 必须是 {{split: [sample_id, ...]}} 映射，"
            f"实际为 {type(candidate).__name__}",
            hint="只接受 v2 样本 ID 清单；不读取旧路径清单或下标",
        )
    if not candidate:
        raise _split_err(f"{context} 为空")
    unknown_names = [name for name in candidate if name not in SPLIT_NAMES]
    if unknown_names:
        raise _split_err(
            f"{context} 含非法/未知分区名 {unknown_names}",
            hint=f"只允许 {list(SPLIT_NAMES)}；不按文件顺序猜测分区",
        )
    result: dict[str, tuple[str, ...]] = {}
    seen: dict[str, str] = {}
    for name, entries in candidate.items():
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, bytearray)):
            raise _split_err(
                f"{context} {name!r} 必须是 sample_id 字符串列表",
                hint="v2 清单只接受 sample_id；不接受路径或下标",
            )
        ids: list[str] = []
        for entry in entries:
            if not isinstance(entry, str) or not entry.strip():
                raise _split_err(f"{context} {name!r} 含非字符串/空 sample_id: {entry!r}")
            if entry in ids:
                raise _split_err(
                    f"{context} {name!r} 中 sample_id 重复: {entry!r}",
                    hint="每个样本只能出现在一个分区一次",
                )
            if entry in seen:
                raise _split_err(
                    f"{context} 切分重叠: sample_id={entry!r} 同时出现在 "
                    f"{seen[entry]!r} 与 {name!r}",
                    hint="基础分区必须互斥；Query/Gallery 需在同一评价分区内",
                )
            if entry not in sample_ids:
                raise _split_err(
                    f"{context} 引用未知 sample_id: {entry!r}（{name}）",
                    hint="只接受当前数据的稳定 sample_id；" "旧 v1 相对路径清单明确拒绝，不迁移",
                )
            seen[entry] = name
            ids.append(entry)
        result[name] = tuple(sorted(ids))
    missing = sorted(sample_ids - set(seen))
    if missing:
        raise _split_err(
            f"{context} 未覆盖 {len(missing)} 个样本（前 5 个: {missing[:5]}）",
            hint="基础分区必须完整覆盖所有样本；不静默丢样本",
        )
    return {name: result[name] for name in SPLIT_NAMES if name in result}


def _load_manifest(
    spec: V2DatasetSpec,
    sample_ids: set[str],
    source_fingerprint: str,
) -> tuple[dict[str, tuple[str, ...]], PartitionManifest]:
    assert spec.splits is not None and spec.splits.path is not None
    path = resolve_spec_file(spec.base_dir, spec.splits.path, "splits.path")
    if not path.is_file():
        raise _split_err(
            f"切分清单不存在: {path}",
            hint="唯一 v2 清单结构；不接受 v1/裸 mapping 或路径清单",
        )
    try:
        text = path.read_text(encoding="utf-8")
        raw = load_yaml_strict(text, source=str(path))
    except DuplicateKeyError as exc:
        raise _split_err(
            f"切分清单重复映射键: {describe_duplicate(exc, source=str(path))}",
            hint="YAML/JSON 映射键（含嵌套）只能出现一次；拒绝歧义覆盖",
        ) from None
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise _split_err(f"无法读取切分清单 {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise _split_err(
            f"切分清单顶层必须是唯一的 v2 清单映射: {path}",
            hint="需要 version/source_fingerprint/partition_fingerprint/"
            "seed/isolate/splits；不接受裸 mapping 或 v1 SplitResult",
        )
    missing = sorted(_MANIFEST_KEYS - set(raw))
    unknown = sorted(str(key) for key in raw if key not in _MANIFEST_KEYS)
    if missing or unknown:
        raise _split_err(
            f"切分清单结构不合法: {path}: missing={missing}, unknown={unknown}",
            hint="唯一 v2 清单结构: version:2 / source_fingerprint / "
            "partition_fingerprint / seed / isolate{identity,group,media_hash} / "
            "splits；不接受 v1、裸 mapping 或迁移/fallback",
        )
    version = raw["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 2:
        raise _split_err(
            f"切分清单 version 必须是整数 2，实际为 {version!r}: {path}",
            hint="旧 v1/无版本/其它版本明确拒绝，不双读/不迁移",
        )
    declared_source_fp = _require_fingerprint(raw["source_fingerprint"], "source_fingerprint")
    declared_partition_fp = _require_fingerprint(
        raw["partition_fingerprint"], "partition_fingerprint"
    )
    seed = _require_seed(raw["seed"], "seed")
    isolate = _parse_isolate_policy(raw["isolate"], field_name="isolate")
    normalized = _normalize_split_mapping(sample_ids, raw["splits"], context="切分清单 splits")
    computed_partition_fp = compute_partition_fingerprint(normalized)
    if declared_partition_fp != computed_partition_fp:
        raise _split_err(
            f"切分清单 partition_fingerprint 与 splits 不一致: {path}: "
            f"清单={declared_partition_fp}, 计算={computed_partition_fp}",
            hint="分区成员被改动或清单损坏；请用 generate_partition_manifest 重建，不手改指纹/不迁移",
        )
    if declared_source_fp != source_fingerprint:
        raise _split_err(
            f"切分清单 source_fingerprint 与当前数据不一致（陈旧清单）: {path}: "
            f"清单={declared_source_fp}, 当前={source_fingerprint}",
            hint="同 ID 的标注、类序、关系或媒体内容已变化；"
            "用 generate_partition_manifest 重新生成规范清单，不手改指纹/不迁移",
        )
    return normalized, PartitionManifest(
        version=2,
        source_fingerprint=declared_source_fp,
        partition_fingerprint=declared_partition_fp,
        seed=seed,
        isolate=isolate,
        splits=normalized,
    )


def _union_find_components(
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    *,
    include_media_hash: bool,
    group_keys: Optional[Mapping[str, str]] = None,
) -> list[tuple[str, ...]]:
    parent = {record.sample_id: record.sample_id for record in records}

    def find(item: str) -> str:
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != item:
            nxt = parent[item]
            parent[item] = root
            item = nxt
        return root

    def union(left: str, right: str) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    identity_members: dict[tuple[str, str], list[str]] = defaultdict(list)
    group_members: dict[str, list[str]] = defaultdict(list)
    media_members: dict[str, list[str]] = defaultdict(list)
    grouping_members: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record.identity is not None:
            identity_members[(record.identity.namespace, record.identity.id)].append(
                record.sample_id
            )
        for group in record.groups:
            group_members[group].append(record.sample_id)
        if include_media_hash:
            media_members[media_hashes[record.sample_id]].append(record.sample_id)
        if group_keys is not None:
            grouping_members[group_keys[record.sample_id]].append(record.sample_id)
    for members in identity_members.values():
        for member in members[1:]:
            union(members[0], member)
    for members in group_members.values():
        for member in members[1:]:
            union(members[0], member)
    for members in media_members.values():
        for member in members[1:]:
            union(members[0], member)
    for members in grouping_members.values():
        for member in members[1:]:
            union(members[0], member)
    components: dict[str, list[str]] = defaultdict(list)
    for record in records:
        components[find(record.sample_id)].append(record.sample_id)
    result = [tuple(sorted(members)) for members in components.values()]
    result.sort(key=lambda members: (-len(members), members[0]))
    return result


def _allocate_quotas(size: int, names: Sequence[str], ratio: Mapping[str, float]) -> list[int]:
    """Largest-remainder quotas (same rounding as the v1 ratio splitter)."""
    quotas = [ratio[name] * size for name in names]
    base = [int(math.floor(quota + 1e-12)) for quota in quotas]
    remainder = size - sum(base)
    fractions = [quota - base[index] for index, quota in enumerate(quotas)]
    ranking = sorted(range(len(names)), key=lambda index: (-fractions[index], index))
    cursor = 0
    while remainder > 0 and ranking:
        base[ranking[cursor % len(ranking)]] += 1
        remainder -= 1
        cursor += 1
    return base


def _stratify_key(spec: V2DatasetSpec, record: CanonicalRecord) -> Any:
    """Class-stratification key preserving the legacy v1 intent."""
    if spec.tasks:
        if record.class_id is None:
            return (record.task, "__unlabeled__")
        return (record.task, record.class_id)
    if "box" in spec.annotations:
        annotations = record.annotations
        if annotations is None:
            return "__unlabeled__"
        boxes = [item for item in annotations if item.to_dict()["type"] == "box"]
        if not boxes:
            return ("det", "__empty__", 0)
        counts: dict[int, int] = {}
        for box in boxes:
            class_id = box.class_id
            counts[class_id] = counts.get(class_id, 0) + 1
        primary = min(counts, key=lambda cls: (-counts[cls], cls))
        return ("det", primary, min(len(boxes), 4))
    if record.class_id is not None:
        return record.class_id
    return "__unlabeled__"


def _is_unlabeled_key(key: Any) -> bool:
    return key == "__unlabeled__" or (isinstance(key, tuple) and "__unlabeled__" in key)


def _unlabeled_stratify_warnings(spec: V2DatasetSpec, keys: Sequence[Any]) -> list[str]:
    data_type = (
        "detection"
        if "box" in spec.annotations
        else ("segmentation" if "polygon" in spec.annotations else "")
    )
    if data_type not in ("detection", "segmentation"):
        return []
    unlabeled = sum(1 for key in keys if _is_unlabeled_key(key))
    if unlabeled == 0:
        return []
    if data_type == "detection":
        detail = "缺少 boxes/labels（无法按主类/框数分层）"
    else:
        detail = "没有分类标签（无法按类别分层）"
    return [
        f"data_type={data_type} 的 {unlabeled} 个样本{detail}；stratify: class 将它们归入 "
        "__unlabeled__ 单组，对这部分样本等价于随机切分（BUG-051）；"
        "请补全标注，或改用 splits.group_by 做整组分配"
    ]


def _group_keys_for(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    *,
    mode: str,
    regex: Optional[str],
    native_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> tuple[dict[str, str], list[Diagnostic]]:
    """Compute v1-compatible group keys (dir/filename/meta) for v2 records.

    ``group_by=meta`` follows the legacy ``SampleRef.meta`` intent: source
    native metadata (folder ``class_name``; LabelMe parse diagnostics) is used
    first without requiring user ``fields``; declared record ``attributes``
    are the fallback for custom fields.  Native values always take precedence
    and are never copied into/pretended as user attributes.
    """
    pattern: Optional[re.Pattern[str]] = None
    if regex is not None and mode != "meta":
        try:
            pattern = re.compile(regex)
        except re.error as exc:  # pragma: no cover - schema validates first
            raise _split_err(
                f"splits.group_regex 不是合法正则: {regex!r}（{exc}）",
                hint="请检查 splits.group_regex",
            ) from exc
    keys: dict[str, str] = {}
    warnings: list[Diagnostic] = []
    conflicts: list[str] = []
    for record in records:
        rel = record.media.uri
        if mode == "filename":
            keys[record.sample_id] = filename_group_key(rel, pattern)
        elif mode == "dir":
            parent = posixpath.dirname(rel) or "<root>"
            if pattern is None:
                keys[record.sample_id] = parent
                continue
            match = pattern.search(parent)
            if match is None:
                raise _split_err(
                    f"目录不匹配 splits.group_regex: {parent!r}（样本 {rel!r}）",
                    hint="group_by=dir 时正则作用在样本的父目录路径上；请检查 group_regex",
                )
            if pattern.groups and match.group(1) is not None:
                keys[record.sample_id] = match.group(1)
            else:
                keys[record.sample_id] = match.group(0)
        else:  # meta
            field = regex
            assert field is not None
            native_values = native_meta.get(record.sample_id) if native_meta is not None else None
            native_present = bool(native_values) and field in native_values
            attr_present = field in record.attributes
            if not native_present and not attr_present:
                raise _split_err(
                    f"样本缺少分组字段 {field!r}（源原生元数据与 attributes 均无）: "
                    f"{record.sample_id!r}",
                    hint="group_by=meta 的字段必须来自源原生元数据"
                    "（folder: class_name；LabelMe: 诊断键）或在顶层 fields 声明且逐样本提供",
                )
            if native_present:
                value = native_values[field]
            else:
                value = record.attributes[field]
            if value is None or isinstance(value, (dict, list, tuple, set)):
                raise _split_err(
                    f"样本分组字段 {field!r} 不能作为 group 键: {value!r}"
                    f"（来源: {'源原生元数据' if native_present else 'attributes'}）",
                    hint="分组字段必须是标量（str / int / float / bool），且不能为空/容器",
                )
            if native_present and attr_present and str(value) != str(record.attributes[field]):
                conflicts.append(record.sample_id)
            keys[record.sample_id] = str(value)
    if conflicts:
        warnings.append(
            Diagnostic(
                level="warning",
                code="meta_group_native_priority",
                message=f"{len(conflicts)} 条样本的 group_by=meta 字段 {regex!r} 同时存在"
                "源原生元数据与用户 attributes 且值不同；按源原生值分组"
                f"（不冒充用户属性，示例：{conflicts[:5]}）",
                hint="需要按用户属性分组时请改用不同字段名；原生元数据优先于同名 attributes",
            )
        )
    return keys, warnings


def _group_audit(
    keys: Mapping[str, str],
    splits: Mapping[str, Sequence[str]],
    *,
    mode: Optional[str],
    regex: Optional[str],
) -> dict[str, Any]:
    """Audit group distribution across splits (v1 stats["groups"] intent)."""
    split_of = {sample_id: name for name, ids in splits.items() for sample_id in ids}
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_members: dict[str, list[str]] = defaultdict(list)
    for sample_id, key in keys.items():
        group_splits[key].add(split_of[sample_id])
        group_members[key].append(sample_id)
    cross = sorted(key for key, names in group_splits.items() if len(names) > 1)
    per_split: dict[str, int] = {}
    for name in splits:
        per_split[name] = len({keys[sample_id] for sample_id in splits[name]})
    return {
        "mode": mode,
        "regex": regex,
        "groups": len(group_splits),
        "per_split": {name: per_split[name] for name in SPLIT_NAMES if name in per_split},
        "cross_split": len(cross),
        "cross_split_samples": sum(len(group_members[key]) for key in cross),
        "examples": [
            {
                "group": key,
                "splits": sorted(group_splits[key]),
                "sample_ids": sorted(group_members[key])[:5],
            }
            for key in cross[:10]
        ],
    }


def _plain_ratio_split(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    *,
    ratios: Mapping[str, float],
    seed: int,
    stratify: str,
) -> tuple[dict[str, list[str]], list[Diagnostic]]:
    """v1-compatible per-group shuffle + quota split (no isolation units)."""
    names = [name for name in SPLIT_NAMES if name in ratios]
    ordered = sorted(records, key=lambda record: record.media.uri)
    rng = random.Random(seed)
    warnings: list[Diagnostic] = []
    assignment: dict[str, str] = {}
    if stratify == "class":
        strat_keys = {record.sample_id: _stratify_key(spec, record) for record in ordered}
        groups: dict[Any, list[str]] = {}
        for record in ordered:
            groups.setdefault(strat_keys[record.sample_id], []).append(record.sample_id)
        group_keys: list[Any] = sorted(groups, key=str)
        for message in _unlabeled_stratify_warnings(spec, list(strat_keys.values())):
            warnings.append(Diagnostic(level="warning", code="stratify_unlabeled", message=message))
    else:
        groups = {None: [record.sample_id for record in ordered]}
        group_keys = [None]
    for key in group_keys:
        ids = list(groups[key])
        rng.shuffle(ids)
        quotas = _allocate_quotas(len(ids), names, ratios)
        cursor = 0
        for name, quota in zip(names, quotas):
            for sample_id in ids[cursor : cursor + quota]:
                assignment[sample_id] = name
            cursor += quota
        for sample_id in ids[cursor:]:
            assignment[sample_id] = names[-1]
    splits = {name: [] for name in names}
    for sample_id, name in assignment.items():
        splits[name].append(sample_id)
    return {name: sorted(ids) for name, ids in splits.items()}, warnings


def _assign_groups(
    units: Mapping[str, Sequence[str]],
    unit_order: Sequence[str],
    strat_keys: Mapping[str, Any],
    *,
    names: Sequence[str],
    ratios: Mapping[str, float],
    stratified: bool,
) -> dict[str, str]:
    """v1-compatible greedy group assignment (whole units, class histograms)."""
    total = sum(len(units[key]) for key in unit_order)
    if stratified:
        class_totals: dict[Any, int] = {}
        for key in unit_order:
            for sample_id in units[key]:
                class_key = strat_keys[sample_id]
                class_totals[class_key] = class_totals.get(class_key, 0) + 1
        targets: dict[Any, dict[str, float]] = {}
        assigned: dict[Any, dict[str, int]] = {}
        for class_key, class_total in class_totals.items():
            quotas = _allocate_quotas(class_total, names, ratios)
            targets[class_key] = dict(zip(names, quotas))
            assigned[class_key] = {name: 0 for name in names}
    else:
        quotas = _allocate_quotas(total, names, ratios)
        targets = {"__all__": dict(zip(names, quotas))}
        assigned = {"__all__": {name: 0 for name in names}}
    assignment: dict[str, str] = {}
    for unit in unit_order:
        members = list(units[unit])
        histogram: dict[Any, int] = {}
        for sample_id in members:
            class_key = strat_keys[sample_id] if stratified else "__all__"
            histogram[class_key] = histogram.get(class_key, 0) + 1
        best_name = names[0]
        best_increase: Optional[float] = None
        for name in names:
            increase = 0.0
            for class_key, count in histogram.items():
                current = assigned[class_key][name]
                target = targets[class_key][name]
                increase += float(count) * float(current - target)
            if best_increase is None or increase < best_increase:
                best_increase = increase
                best_name = name
        for sample_id in members:
            assignment[sample_id] = best_name
        for class_key, count in histogram.items():
            assigned[class_key][best_name] += count
    return assignment


def _grouped_ratio_split(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    *,
    units: Mapping[str, Sequence[str]],
    ratios: Mapping[str, float],
    seed: int,
    stratify: str,
) -> tuple[dict[str, list[str]], list[Diagnostic]]:
    """v1-compatible grouped greedy ratio split over whole isolation/group units."""
    names = [name for name in SPLIT_NAMES if name in ratios]
    unit_order = sorted(units)
    rng = random.Random(seed)
    rng.shuffle(unit_order)
    unit_order.sort(key=lambda key: -len(units[key]))
    strat_keys = {record.sample_id: _stratify_key(spec, record) for record in records}
    assignment = _assign_groups(
        units,
        unit_order,
        strat_keys,
        names=names,
        ratios=ratios,
        stratified=stratify == "class",
    )
    warnings: list[Diagnostic] = []
    if stratify == "class":
        for message in _unlabeled_stratify_warnings(spec, list(strat_keys.values())):
            warnings.append(Diagnostic(level="warning", code="stratify_unlabeled", message=message))
    splits = {name: [] for name in names}
    for sample_id, name in assignment.items():
        splits[name].append(sample_id)
    return {name: sorted(ids) for name, ids in splits.items()}, warnings


def _components_ratio_split(
    spec: V2DatasetSpec,
    components: Sequence[tuple[str, ...]],
    *,
    ratios: Mapping[str, float],
) -> dict[str, list[str]]:
    """Existing v2 isolation-unit greedy assignment (identity/group/media)."""
    names = [name for name in SPLIT_NAMES if name in ratios]
    if len(components) < len(names):
        raise _split_err(
            f"隔离单元数 {len(components)} 少于比率目标分区数 {len(names)}，"
            "无法保证每分区非空且不拆身份/组",
            hint="不要为不可满足的比率硬拆身份/组或伪造空验证集；调整比率或数据",
        )
    rng = random.Random(spec.splits.seed if spec.splits is not None else None)
    shuffled = list(components)
    rng.shuffle(shuffled)
    total = sum(len(component) for component in shuffled)
    targets = {name: quota for name, quota in zip(names, _allocate_quotas(total, names, ratios))}
    assigned: dict[str, list[str]] = {name: [] for name in names}
    counts = {name: 0 for name in names}
    for component in shuffled:
        chosen = min(
            names,
            key=lambda name: (
                counts[name] - targets[name],
                SPLIT_NAMES.index(name),
            ),
        )
        assigned[chosen].extend(component)
        counts[chosen] += len(component)
    return {name: sorted(ids) for name, ids in assigned.items()}


def _group_ratio_split(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    native_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> tuple[dict[str, list[str]], list[Diagnostic], Optional[dict[str, Any]]]:
    """Resolve ratio splits with isolation, optional group_by and stratify."""
    assert spec.splits is not None
    config = spec.splits
    ratios = dict(config.ratios)
    if not ratios:
        raise _split_err(
            "splits.type=group_ratio 需要 ratios",
            hint="给出 train/val/test 的正比率且总和为 1",
        )
    names = [name for name in SPLIT_NAMES if name in ratios]
    group_keys: Optional[dict[str, str]] = None
    meta_warnings: list[Diagnostic] = []
    if config.group_by is not None:
        group_keys, meta_warnings = _group_keys_for(
            spec,
            records,
            mode=config.group_by,
            regex=config.group_regex,
            native_meta=native_meta,
        )
    components = _union_find_components(
        records,
        media_hashes,
        include_media_hash=config.media_hash,
        group_keys=group_keys,
    )
    stratify = config.stratify or "none"
    assignment: dict[str, str]
    if config.group_by is not None:
        assert group_keys is not None
        units: dict[str, list[str]] = {}
        for component in components:
            keys = {group_keys[sample_id] for sample_id in component}
            unit_key = min(keys) if keys else min(component)
            units[unit_key] = list(component)
        candidate, warnings = _grouped_ratio_split(
            spec,
            records,
            units=units,
            ratios=ratios,
            seed=config.seed if config.seed is not None else 42,
            stratify=stratify,
        )
        assignment = {sample_id: name for name, ids in candidate.items() for sample_id in ids}
    elif all(len(component) == 1 for component in components):
        candidate, warnings = _plain_ratio_split(
            spec,
            records,
            ratios=ratios,
            seed=config.seed if config.seed is not None else 42,
            stratify=stratify,
        )
        assignment = {sample_id: name for name, ids in candidate.items() for sample_id in ids}
    elif stratify == "class":
        units = {}
        for component in components:
            units[min(component)] = list(component)
        candidate, warnings = _grouped_ratio_split(
            spec,
            records,
            units=units,
            ratios=ratios,
            seed=config.seed if config.seed is not None else 42,
            stratify="class",
        )
        assignment = {sample_id: name for name, ids in candidate.items() for sample_id in ids}
    else:
        candidate = _components_ratio_split(spec, components, ratios=ratios)
        warnings = []
        assignment = {sample_id: name for name, ids in candidate.items() for sample_id in ids}
    used = set(assignment.values())
    empty = [name for name in names if name not in used]
    warnings = list(meta_warnings) + list(warnings)
    if empty:
        raise _split_err(
            f"group_ratio 无法为比率目标分区提供非空且符合隔离条件的分区: {empty}",
            hint="隔离单元大小/分层样本量与比率不匹配；明确拒绝，不造假验证集、"
            "不拆身份/组、不隐式把样本挪至训练集",
        )
    group_audit = (
        _group_audit(
            group_keys,
            candidate,
            mode=config.group_by,
            regex=config.group_regex,
        )
        if group_keys is not None
        else None
    )
    return (
        {name: sorted(ids) for name, ids in candidate.items()},
        warnings,
        group_audit,
    )


def _is_under(rel: str, prefix: str) -> bool:
    if not prefix:
        return True
    return rel == prefix or rel.startswith(prefix + "/")


def _strip_prefix(rel: str, prefix: str) -> Optional[str]:
    if not prefix:
        return rel
    if rel == prefix:
        return ""
    if rel.startswith(prefix + "/"):
        return rel[len(prefix) + 1 :]
    return None


def _dir_map_split(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
) -> tuple[dict[str, list[str]], list[Diagnostic]]:
    """Assign samples by ``splits.dir_map`` relative to root/task.path."""
    assert spec.splits is not None and spec.splits.dir_map is not None
    dir_map = dict(spec.splits.dir_map)
    names = [name for name in SPLIT_NAMES if name in dir_map]
    if "train" not in names:
        raise _split_err(
            "splits.dir_map 缺少 train 切分",
            hint="来源目录划分必须包含 train",
        )
    task_paths = {
        task.name: posixpath.normpath(task.path.replace("\\", "/")) for task in spec.tasks
    }
    task_paths = {name: ("" if path == "." else path) for name, path in task_paths.items()}
    splits: dict[str, list[str]] = {name: [] for name in names}
    unmatched: list[str] = []
    warnings: list[Diagnostic] = []
    for record in records:
        target = record.media.uri
        if record.task is not None:
            prefix = task_paths.get(record.task)
            if prefix is None:
                unmatched.append(record.sample_id)
                continue
            stripped = _strip_prefix(target, prefix)
            if stripped is None:
                unmatched.append(record.sample_id)
                continue
            target = stripped
        matches = [name for name in names if _is_under(target, dir_map[name])]
        if not matches:
            unmatched.append(record.sample_id)
            continue
        if len(matches) > 1:
            matches.sort(key=lambda name: len(dir_map[name]), reverse=True)
            warnings.append(
                Diagnostic(
                    level="warning",
                    code="dir_map_multi_match",
                    message=f"样本 {record.media.uri} 同时命中多个 split 目录 "
                    f"{matches}，按最长目录归属 {matches[0]}",
                )
            )
        splits[matches[0]].append(record.sample_id)
    if unmatched:
        raise _split_err(
            f"{len(unmatched)} 个样本未被 dir_map 覆盖",
            hint=f"前 5 个样例: {unmatched[:5]}；dir_map={dict(dir_map)}"
            "（多任务时目录相对每个 task.path）",
        )
    return {name: sorted(ids) for name, ids in splits.items()}, warnings


def _collect_media_duplicates(
    splits: Mapping[str, Sequence[str]],
    media_hashes: Mapping[str, str],
) -> list[dict[str, Any]]:
    split_of = {sample_id: split for split, ids in splits.items() for sample_id in ids}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for sample_id, digest in media_hashes.items():
        by_hash[digest].append(sample_id)
    duplicates: list[dict[str, Any]] = []
    for digest, sample_ids in sorted(by_hash.items()):
        if len(sample_ids) <= 1:
            continue
        split_names = sorted({split_of[sample_id] for sample_id in sample_ids})
        duplicates.append(
            {
                "media_sha256": digest,
                "sample_ids": sorted(sample_ids),
                "splits": split_names,
                "cross_split": len(split_names) > 1,
            }
        )
    duplicates.sort(key=lambda item: (not item["cross_split"], item["sample_ids"]))
    return duplicates


def _audit_isolation(
    records: Sequence[CanonicalRecord],
    splits: Mapping[str, Sequence[str]],
    media_hashes: Mapping[str, str],
    isolate: IsolationPolicy,
) -> tuple[list[Diagnostic], dict[str, Any]]:
    warnings: list[Diagnostic] = []
    split_of = {sample_id: split for split, ids in splits.items() for sample_id in ids}
    identity_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split = split_of[record.sample_id]
        if record.identity is not None:
            identity_splits[(record.identity.namespace, record.identity.id)].add(split)
        for group in record.groups:
            group_splits[group].add(split)
    bad_identities = {
        key: sorted(value) for key, value in identity_splits.items() if len(value) > 1
    }
    bad_groups = {key: sorted(value) for key, value in group_splits.items() if len(value) > 1}
    if bad_identities:
        sample = next(iter(bad_identities.items()))
        if isolate.identity:
            raise _split_err(
                f"身份跨基础分区泄漏: {len(bad_identities)} 个身份跨分区；"
                f"示例 {sample[0]!r} -> {sample[1]}",
                hint="清单声明 isolate.identity=true，必须实际按身份隔离；" "不得只记录规则不执行",
            )
        warnings.append(
            Diagnostic(
                level="warning",
                code="identity_cross_split_allowed",
                message=(f"清单声明 isolate.identity=false；{len(bad_identities)} 个身份跨分区"),
                hint="规则被显式关闭；若并非有意，请启用 isolate.identity 并重建清单",
            )
        )
    if bad_groups:
        sample = next(iter(bad_groups.items()))
        if isolate.group:
            raise _split_err(
                f"组跨基础分区泄漏: {len(bad_groups)} 个组跨分区；"
                f"示例 {sample[0]!r} -> {sample[1]}",
                hint="清单声明 isolate.group=true，必须实际按组隔离；" "不得只记录规则不执行",
            )
        warnings.append(
            Diagnostic(
                level="warning",
                code="group_cross_split_allowed",
                message=f"清单声明 isolate.group=false；{len(bad_groups)} 个组跨分区",
                hint="规则被显式关闭；若并非有意，请启用 isolate.group 并重建清单",
            )
        )
    duplicates = _collect_media_duplicates(splits, media_hashes)
    cross_duplicates = [item for item in duplicates if item["cross_split"]]
    if duplicates:
        warnings.append(
            Diagnostic(
                level="warning",
                code="media_content_duplicate",
                message=(
                    f"发现 {len(duplicates)} 组媒体内容重复；"
                    f"其中跨基础分区 {len(cross_duplicates)} 组"
                ),
                hint="isolate.media_hash=true 时跨分区内容重复会被拒绝；" "否则默认仅报告",
            )
        )
    if cross_duplicates:
        if isolate.media_hash:
            example = cross_duplicates[0]
            raise _split_err(
                f"严格媒体内容隔离失败: {len(cross_duplicates)} 组内容重复跨基础分区；"
                f"示例 {example['sample_ids']} -> {example['splits']}",
                hint="清单声明 isolate.media_hash=true，必须实际按媒体内容隔离；"
                "不得跨基础分区重复（组内重复需在同一分区）",
            )
        warnings.append(
            Diagnostic(
                level="warning",
                code="media_content_duplicate_cross_split",
                message=(
                    f"{len(cross_duplicates)} 组相同媒体内容跨基础分区；"
                    "默认报告，不自动合并/迁移样本"
                ),
            )
        )
    audit = {
        "identity_cross_split": len(bad_identities),
        "group_cross_split": len(bad_groups),
        "identity_isolated": isolate.identity,
        "group_isolated": isolate.group,
        "media_hash_strict": isolate.media_hash,
        "media_duplicate_groups": len(duplicates),
        "media_duplicate_cross_split_groups": len(cross_duplicates),
        "media_duplicates": duplicates,
    }
    return warnings, audit


def _source_fingerprint_for(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    relations: Sequence[PairRelation],
) -> str:
    return compute_source_fingerprint(
        classes=spec.classes,
        annotations=spec.annotations,
        relation_types=spec.relation_types,
        record_dicts=[record.to_dict() for record in records],
        media_hashes=media_hashes,
        relation_dicts=[relation.to_dict() for relation in relations],
        tasks=[task.to_fingerprint_dict() for task in spec.tasks],
        ignore_index=spec.ignore_index,
    )


def _build_splits_v2(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    source_splits: Optional[Mapping[str, Sequence[str]]],
    relations: Sequence[PairRelation] = (),
    native_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> SplitBuild:
    """Resolve v2 splits, validate the versioned manifest and enforce isolation."""
    if spec.splits is None:
        return SplitBuild(
            splits={},
            available_splits=(),
            warnings=(),
            report={"enabled": False, "counts": {"total": len(records), "splits": {}}},
            manifest=None,
        )
    sample_ids = {record.sample_id for record in records}
    source_fp = _source_fingerprint_for(spec, records, media_hashes, relations)
    branch_warnings: list[Diagnostic] = []
    group_audit: Optional[dict[str, Any]] = None
    if spec.splits.type == "manifest":
        normalized, manifest = _load_manifest(spec, sample_ids, source_fp)
        parameters: dict[str, Any] = {
            "type": "manifest",
            "path": spec.splits.path,
        }
        if spec.splits.group_by is not None:
            parameters["group_by"] = spec.splits.group_by
            parameters["group_regex"] = spec.splits.group_regex
    elif spec.splits.type == "source":
        if spec.splits.dir_map is not None:
            candidate, dir_warnings = _dir_map_split(spec, records)
            branch_warnings.extend(dir_warnings)
        else:
            if source_splits is None:
                raise _split_err(
                    "splits.type=source 需要 dir_map 或来源提供分区信息",
                    hint="folder/labelme/csv/jsonl 用 splits.dir_map 声明目录划分；"
                    "YOLO split_dirs 自带分区",
                )
            candidate = {}
            unknown_names = [name for name in source_splits if name not in SPLIT_NAMES]
            if unknown_names:
                raise _split_err(
                    f"source splits 含未知分区名: {unknown_names}",
                    hint=f"仅允许 {list(SPLIT_NAMES)}",
                )
            for name in SPLIT_NAMES:
                if name in source_splits:
                    candidate[name] = sorted(source_splits[name])
            if not candidate:
                raise _split_err("source splits 为空", hint="来源必须至少提供一个分区")
        normalized = _normalize_split_mapping(sample_ids, candidate, context="source splits")
        isolate = IsolationPolicy(True, True, spec.splits.media_hash)
        partition_fp = compute_partition_fingerprint(normalized)
        manifest = PartitionManifest(
            version=2,
            source_fingerprint=source_fp,
            partition_fingerprint=partition_fp,
            seed=None,
            isolate=isolate,
            splits=normalized,
        )
        parameters = {"type": "source", "media_hash": spec.splits.media_hash}
        if spec.splits.dir_map is not None:
            parameters["dir_map"] = dict(spec.splits.dir_map)
        if spec.splits.group_by is not None:
            parameters["group_by"] = spec.splits.group_by
            parameters["group_regex"] = spec.splits.group_regex
    elif spec.splits.type == "group_ratio":
        candidate, ratio_warnings, group_audit = _group_ratio_split(
            spec, records, media_hashes, native_meta=native_meta
        )
        branch_warnings.extend(ratio_warnings)
        normalized = _normalize_split_mapping(sample_ids, candidate, context="group_ratio splits")
        isolate = IsolationPolicy(True, True, spec.splits.media_hash)
        partition_fp = compute_partition_fingerprint(normalized)
        manifest = PartitionManifest(
            version=2,
            source_fingerprint=source_fp,
            partition_fingerprint=partition_fp,
            seed=spec.splits.seed,
            isolate=isolate,
            splits=normalized,
        )
        parameters = {
            "type": "group_ratio",
            "ratios": dict(spec.splits.ratios),
            "seed": spec.splits.seed,
            "media_hash": spec.splits.media_hash,
            "stratify": spec.splits.stratify,
        }
        if spec.splits.group_by is not None:
            parameters["group_by"] = spec.splits.group_by
            parameters["group_regex"] = spec.splits.group_regex
    else:  # pragma: no cover - schema rejects unknown split types
        raise _split_err(f"不支持的 splits.type: {spec.splits.type!r}")

    if spec.splits.group_by is not None and group_audit is None:
        group_keys, audit_warnings = _group_keys_for(
            spec,
            records,
            mode=spec.splits.group_by,
            regex=spec.splits.group_regex,
            native_meta=native_meta,
        )
        branch_warnings.extend(audit_warnings)
        group_audit = _group_audit(
            group_keys,
            normalized,
            mode=spec.splits.group_by,
            regex=spec.splits.group_regex,
        )
        if group_audit["cross_split"]:
            branch_warnings.append(
                Diagnostic(
                    level="warning",
                    code="group_cross_split_audit",
                    message=f"{group_audit['cross_split']} 个 group 跨 split"
                    f"（{group_audit['cross_split_samples']} 个样本）；"
                    f"group_by={spec.splits.group_by!r}，本次归属由 source/manifest 决定，"
                    "仅审计报告（v1 dir/list 的 group_by 意图）",
                    hint="如需保证同 group 不跨 split，请使用 group_ratio 或调整清单",
                )
            )
    isolation_warnings, isolation_audit = _audit_isolation(
        records, normalized, media_hashes, manifest.isolate
    )
    warnings: list[Diagnostic] = list(branch_warnings) + list(isolation_warnings)
    empty_splits = [name for name, ids in normalized.items() if not ids]
    for name in empty_splits:
        warnings.append(
            Diagnostic(
                level="warning",
                code="empty_split",
                message=f"声明的分区 {name!r} 为空",
                hint="仅动作涉及的分区必须非空；协议/训练动作会拒绝空评价或训练分区",
            )
        )
    available = tuple(name for name in SPLIT_NAMES if name in normalized and normalized[name])
    report = {
        "enabled": True,
        **manifest.metadata_to_dict(),
        "manifest": manifest.to_dict(),
        "counts": {
            "total": len(records),
            "splits": {name: len(ids) for name, ids in normalized.items()},
        },
        "available_splits": list(available),
        "empty_splits": empty_splits,
        "parameters": parameters,
        "isolation": isolation_audit,
        "warnings": [diagnostic.to_dict() for diagnostic in warnings],
    }
    if group_audit is not None:
        report["groups"] = group_audit
    return SplitBuild(
        splits=normalized,
        available_splits=available,
        warnings=tuple(warnings),
        report=report,
        manifest=manifest,
    )


def build_splits_v2(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    source_splits: Optional[Mapping[str, Sequence[str]]],
    relations: Sequence[PairRelation] = (),
) -> SplitBuild:
    """Compatibility wrapper without source-native metadata.

    The main dataset path calls the internal implementation with the adapted
    source-native metadata so ``group_by=meta`` mirrors v1 ``SampleRef.meta``.
    """
    return _build_splits_v2(spec, records, media_hashes, source_splits, relations=relations)


def _require_supplied_manifest(manifest: Any) -> None:
    """Reject anything except the fingerprint-bound v2 manifest (no v1 compat)."""
    if not isinstance(manifest, PartitionManifest):
        raise _split_err(
            "split_result 只接受新的指纹绑定 PartitionManifest（v2 切分结果），"
            f"实际为 {type(manifest).__name__}",
            hint="v1 SplitResult、裸 {split: [sample_id]} mapping 或下标列表不兼容、"
            "不读取、不迁移；请用 generate_partition_manifest(...) 或 "
            "V2Dataset.split_manifest 获取",
        )


def _build_supplied_split(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    media_hashes: Mapping[str, str],
    relations: Sequence[PairRelation],
    manifest: Any,
) -> SplitBuild:
    """Validate and use a supplied fingerprint-bound v2 manifest (no re-split).

    Only :class:`PartitionManifest` is accepted.  v1 ``SplitResult`` objects,
    bare split mappings and index lists are rejected explicitly instead of
    being adapted or read.  Source/partition fingerprints, complete/unique
    sample-ID membership and the declared isolation rules are all verified.
    """
    _require_supplied_manifest(manifest)
    if isinstance(manifest.version, bool) or manifest.version != 2:
        raise _split_err(
            f"split_result 的 version 必须是整数 2，实际为 {manifest.version!r}",
            hint="只接受 v2 指纹绑定清单；旧版/其它版本不迁移",
        )
    declared_source_fp = _require_fingerprint(manifest.source_fingerprint, "source_fingerprint")
    declared_partition_fp = _require_fingerprint(
        manifest.partition_fingerprint, "partition_fingerprint"
    )
    seed = _require_seed(manifest.seed, "seed")
    if not isinstance(manifest.isolate, IsolationPolicy):
        raise _split_err(
            "split_result.isolate 必须是 IsolationPolicy",
            hint="隔离规则必须是 identity/group/media_hash 三个可执行布尔值",
        )
    isolate = _parse_isolate_policy(manifest.isolate.to_dict(), field_name="split_result.isolate")
    sample_ids = {record.sample_id for record in records}
    normalized = _normalize_split_mapping(
        sample_ids, manifest.splits, context="split_result.splits"
    )
    computed_partition_fp = compute_partition_fingerprint(normalized)
    if declared_partition_fp != computed_partition_fp:
        raise _split_err(
            f"split_result partition_fingerprint 与 splits 不一致: "
            f"清单={declared_partition_fp}, 计算={computed_partition_fp}",
            hint="分区成员被改动或清单损坏；不重新分配，也不猜索引；请重新生成规范清单",
        )
    source_fp = _source_fingerprint_for(spec, records, media_hashes, relations)
    if declared_source_fp != source_fp:
        raise _split_err(
            f"split_result source_fingerprint 与当前数据不一致（陈旧结果）: "
            f"清单={declared_source_fp}, 当前={source_fp}",
            hint="数据/标注/媒体/类序/关系已变化；请用当前数据重新生成规范清单，"
            "不读取旧对象、不迁移",
        )
    canonical = PartitionManifest(
        version=2,
        source_fingerprint=declared_source_fp,
        partition_fingerprint=declared_partition_fp,
        seed=seed,
        isolate=isolate,
        splits=normalized,
    )
    warnings, isolation_audit = _audit_isolation(records, normalized, media_hashes, isolate)
    empty_splits = [name for name, ids in normalized.items() if not ids]
    for name in empty_splits:
        warnings.append(
            Diagnostic(
                level="warning",
                code="empty_split",
                message=f"提供的切分结果中分区 {name!r} 为空",
                hint="仅动作涉及的分区必须非空；训练/评价动作会拒绝空分区",
            )
        )
    available = tuple(name for name in SPLIT_NAMES if name in normalized and normalized[name])
    report = {
        "enabled": True,
        **canonical.metadata_to_dict(),
        "manifest": canonical.to_dict(),
        "counts": {
            "total": len(records),
            "splits": {name: len(ids) for name, ids in normalized.items()},
        },
        "available_splits": list(available),
        "empty_splits": empty_splits,
        "parameters": {"type": "manifest", "source": "supplied_split_result"},
        "isolation": isolation_audit,
        "warnings": [diagnostic.to_dict() for diagnostic in warnings],
    }
    return SplitBuild(
        splits=normalized,
        available_splits=available,
        warnings=tuple(warnings),
        report=report,
        manifest=canonical,
    )


def generate_partition_manifest(
    spec: V2DatasetSpec | str | os.PathLike[str],
    splits: Mapping[str, Sequence[str]],
    *,
    seed: Optional[int] = None,
    isolate: Optional[Mapping[str, bool]] = None,
) -> PartitionManifest:
    """Generate the canonical v2 manifest for manually chosen split members.

    This is the internal shared generation path for fixed/manual partitions:
    it adapts the current source logically, computes source/partition
    fingerprints, validates full coverage and *executes* the declared
    isolate rules before returning the unique versioned manifest.  It writes
    no files and does not read or migrate an old/bare manifest; write
    ``manifest.to_dict()`` to a new manifest path and keep ``splits.type:
    manifest`` in the spec.
    """
    loaded = spec if isinstance(spec, V2DatasetSpec) else load_v2_spec(spec)
    source = adapt_source(loaded)
    source_fp = _source_fingerprint_for(
        loaded, source.records, source.media_hashes, source.relations
    )
    normalized = _normalize_split_mapping(
        {record.sample_id for record in source.records},
        splits,
        context="人工切分 splits",
    )
    policy = _parse_isolate_policy(
        isolate,
        field_name="isolate",
        default=IsolationPolicy(),
    )
    seed_value = _require_seed(seed, "seed")
    _audit_isolation(
        source.records,
        normalized,
        source.media_hashes,
        policy,
    )
    partition_fp = compute_partition_fingerprint(normalized)
    return PartitionManifest(
        version=2,
        source_fingerprint=source_fp,
        partition_fingerprint=partition_fp,
        seed=seed_value,
        isolate=policy,
        splits=normalized,
    )
