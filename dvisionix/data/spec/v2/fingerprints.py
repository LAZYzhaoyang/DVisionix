# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的标准库规范指纹（数据/划分/协议/媒体分离）。
"""Standard-library fingerprints for logical v2 dataset fidelity.

Fingerprints intentionally exclude the spec root, source adapter kind, source
paths, conversion mode and report timestamps.  They are computed with
``hashlib.sha256`` over canonical JSON (sorted keys, compact separators).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Fingerprints",
    "compute_fingerprints",
    "compute_partition_fingerprint",
    "compute_source_fingerprint",
    "sha256_canonical",
]

_PREFIX = "sha256:"


def canonical_json(value: Any) -> str:
    """Canonical JSON used by all logical fingerprints."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_canonical(value: Any) -> str:
    """Return ``sha256:<hex>`` over canonical JSON of ``value``."""
    return _PREFIX + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Fingerprints:
    """Separate logical fingerprints plus a combined dataset fingerprint.

    - ``data``: class order + declared semantics + canonical records + relations
    - ``classes`` / ``records`` / ``relations``: granular data components
    - ``media``: content hashes by stable sample ID (standard library sha256)
    - ``source``: combined logical source binding = hash(data + media)
    - ``splits``: resolved split mapping (sample IDs only; split type/seed/root excluded)
    - ``protocols``: normalized Query/Gallery IDs and protocol settings (file paths excluded)
    - ``dataset``: aggregate of data + splits + protocols + media
    """

    data: str
    classes: str
    records: str
    media: str
    source: str
    relations: str
    splits: str
    protocols: str
    dataset: str

    def to_dict(self) -> dict[str, str]:
        return {
            "data": self.data,
            "classes": self.classes,
            "records": self.records,
            "media": self.media,
            "source": self.source,
            "relations": self.relations,
            "splits": self.splits,
            "protocols": self.protocols,
            "dataset": self.dataset,
        }

    #: Convenience aliases used by callers/reports.
    @property
    def data_fingerprint(self) -> str:
        return self.data

    @property
    def classes_fingerprint(self) -> str:
        return self.classes

    @property
    def records_fingerprint(self) -> str:
        return self.records

    @property
    def media_fingerprint(self) -> str:
        return self.media

    @property
    def source_fingerprint(self) -> str:
        return self.source

    @property
    def relations_fingerprint(self) -> str:
        return self.relations

    @property
    def splits_fingerprint(self) -> str:
        return self.splits

    @property
    def partition_fingerprint(self) -> str:
        return self.splits

    @property
    def protocols_fingerprint(self) -> str:
        return self.protocols

    @property
    def dataset_fingerprint(self) -> str:
        return self.dataset


def _data_hash(
    *,
    classes: Sequence[str],
    annotations: Sequence[str],
    relation_types: Sequence[str],
    record_dicts: Sequence[Mapping[str, Any]],
    relation_dicts: Sequence[Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]] = (),
    ignore_index: int = 255,
) -> str:
    payload: dict[str, Any] = {
        "classes": list(classes),
        "annotations": sorted(annotations),
        "relation_types": sorted(relation_types),
        "records": list(record_dicts),
        "relations": list(relation_dicts),
    }
    # Add A-equivalence semantics only when present so existing logical
    # fingerprints (for folder/csv/jsonl/yolo datasets) stay byte-identical.
    if tasks:
        payload["tasks"] = [dict(item) for item in tasks]
    if "polygon" in annotations:
        payload["ignore_index"] = int(ignore_index)
    return sha256_canonical(payload)


def _media_hash(media_hashes: Mapping[str, str]) -> str:
    media_pairs = [[sample_id, media_hashes[sample_id]] for sample_id in sorted(media_hashes)]
    return sha256_canonical({"media": media_pairs})


def compute_partition_fingerprint(splits: Mapping[str, Sequence[str]]) -> str:
    """Hash the partition membership only (seed/isolate/type/root excluded)."""
    split_payload = {name: sorted(ids) for name, ids in sorted(splits.items())}
    return sha256_canonical({"splits": split_payload})


def compute_source_fingerprint(
    *,
    classes: Sequence[str],
    annotations: Sequence[str],
    relation_types: Sequence[str],
    record_dicts: Sequence[Mapping[str, Any]],
    media_hashes: Mapping[str, str],
    relation_dicts: Sequence[Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]] = (),
    ignore_index: int = 255,
) -> str:
    """Hash logical source binding = data (records/classes/relations) + media."""
    data_hash = _data_hash(
        classes=classes,
        annotations=annotations,
        relation_types=relation_types,
        record_dicts=record_dicts,
        relation_dicts=relation_dicts,
        tasks=tasks,
        ignore_index=ignore_index,
    )
    media_hash = _media_hash(media_hashes)
    return sha256_canonical({"data": data_hash, "media": media_hash})


def compute_fingerprints(
    *,
    classes: Sequence[str],
    annotations: Sequence[str],
    relation_types: Sequence[str],
    record_dicts: Sequence[Mapping[str, Any]],
    media_hashes: Mapping[str, str],
    relation_dicts: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[str]],
    protocols: Mapping[str, Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]] = (),
    ignore_index: int = 255,
) -> Fingerprints:
    """Compute all logical fingerprints; root/mode/report metadata are excluded."""
    class_list = list(classes)
    record_list = list(record_dicts)
    relation_list = list(relation_dicts)
    task_list = [dict(item) for item in tasks]
    protocol_payload = {name: dict(value) for name, value in sorted(protocols.items())}
    class_payload: dict[str, Any] = {"classes": class_list}
    if task_list:
        class_payload["tasks"] = task_list
    classes_hash = sha256_canonical(class_payload)
    records_hash = sha256_canonical({"records": record_list})
    media_hash = _media_hash(media_hashes)
    relations_hash = sha256_canonical({"relations": relation_list})
    splits_hash = compute_partition_fingerprint(splits)
    protocols_hash = sha256_canonical({"protocols": protocol_payload})
    data_hash = _data_hash(
        classes=class_list,
        annotations=annotations,
        relation_types=relation_types,
        record_dicts=record_list,
        relation_dicts=relation_list,
        tasks=task_list,
        ignore_index=ignore_index,
    )
    source_hash = sha256_canonical({"data": data_hash, "media": media_hash})
    dataset_hash = sha256_canonical(
        {
            "data": data_hash,
            "media": media_hash,
            "splits": splits_hash,
            "protocols": protocols_hash,
        }
    )
    return Fingerprints(
        data=data_hash,
        classes=classes_hash,
        records=records_hash,
        media=media_hash,
        source=source_hash,
        relations=relations_hash,
        splits=splits_hash,
        protocols=protocols_hash,
        dataset=dataset_hash,
    )
