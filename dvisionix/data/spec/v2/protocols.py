# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的 Query/Gallery 检索协议校验与正例/分母报告。
"""Read-only retrieval protocol validation for the v2 core.

The protocol does not implement a retrieval algorithm.  It validates explicit
Query/Gallery ID lists, the evaluation split, and reports positives, no-positive
queries, uncomputable queries and the effective query denominator without
silently dropping queries.  Optional ``pair_relations`` applies the explicit
positive/negative/ignore tri-state corrections from the source relations file.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dvisionix.errors import AnnotationError, SplitError

from .diagnostics import Diagnostic
from .records import CanonicalRecord, PairRelation
from .schema import SPLIT_NAMES, V2DatasetSpec, resolve_spec_file
from .strict import DuplicateKeyError, describe_duplicate, load_json_line_strict

__all__ = ["RetrievalProtocol", "build_retrieval_protocol"]


@dataclass(frozen=True)
class RetrievalProtocol:
    """Validated retrieval protocol plus an auditable evaluation report."""

    name: str
    query_ids: tuple[str, ...]
    gallery_ids: tuple[str, ...]
    positive_rule: str
    exclude_self: bool
    eval_split: str
    no_positive: str
    pair_relations: bool
    report: Mapping[str, Any]
    warnings: tuple[Diagnostic, ...]


def _ann(message: str, hint: Optional[str] = None) -> AnnotationError:
    return AnnotationError(message, hint=hint)


def _read_id_file(path: Path, field_name: str) -> tuple[str, ...]:
    if not path.is_file():
        raise _ann(
            f"{field_name} 文件不存在: {path}",
            hint="query/gallery 文件相对规格目录；v2直接读取 v2 样本 ID 清单",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise _ann(f"无法读取 {field_name} 文件 {path}: {exc}") from exc
    ids: list[str] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        context = f"{path}:{line_number}"
        try:
            raw = load_json_line_strict(line, source=str(path), line=line_number)
        except DuplicateKeyError as exc:
            raise _ann(
                f"{field_name} 清单重复映射键: "
                f"{describe_duplicate(exc, source=str(path), line=line_number)}",
                hint="每个映射键（含嵌套对象）只能出现一次；拒绝歧义覆盖",
            ) from None
        except json.JSONDecodeError as exc:
            raise _ann(f"{context}: JSON 解析失败: {exc.msg}") from exc
        if not isinstance(raw, Mapping):
            raise _ann(
                f'{context}: {field_name} 行必须是对象 {{"sample_id": "..."}}',
                hint="JSONL 每行一个显式 sample_id 对象；不按文件顺序猜 ID",
            )
        unknown = sorted(str(key) for key in raw if key != "sample_id")
        if unknown:
            raise _ann(f"{context}: {field_name} 行含未知字段: {unknown}")
        sample_id = raw.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise _ann(f"{context}: {field_name} 行缺少非空 sample_id")
        if sample_id in seen:
            raise _ann(
                f"{context}: {field_name} 中 sample_id 重复: {sample_id!r}",
                hint="同一查询/图库清单内每个样本只能出现一次",
            )
        seen.add(sample_id)
        ids.append(sample_id)
    if not ids:
        raise _ann(
            f"{field_name} 清单为空: {path}",
            hint="动作涉及的 Query/Gallery 必须非空；不能静默把空分母当通过",
        )
    return tuple(sorted(ids))


def _base_positive_sets(
    records: Sequence[CanonicalRecord],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    *,
    exclude_self: bool,
) -> tuple[dict[str, set[str]], list[str], list[str], int]:
    by_id = {record.sample_id: record for record in records}
    gallery_set = set(gallery_ids)
    identity_gallery: dict[tuple[str, str], set[str]] = defaultdict(set)
    gallery_without_identity: list[str] = []
    for sample_id in gallery_ids:
        record = by_id[sample_id]
        if record.identity is None:
            gallery_without_identity.append(sample_id)
        else:
            identity_gallery[(record.identity.namespace, record.identity.id)].add(sample_id)
    positives: dict[str, set[str]] = {}
    uncomputable: list[str] = []
    for query_id in query_ids:
        record = by_id[query_id]
        if record.identity is None:
            uncomputable.append(query_id)
            continue
        candidates = set(
            identity_gallery.get((record.identity.namespace, record.identity.id), set())
        )
        if exclude_self:
            candidates.discard(query_id)
        positives[query_id] = candidates
    self_excluded = (
        sum(1 for query_id in query_ids if query_id in gallery_set) if exclude_self else 0
    )
    return (
        positives,
        sorted(uncomputable),
        sorted(gallery_without_identity),
        self_excluded,
    )


def _apply_pair_relations(
    positives: dict[str, set[str]],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    relations: Sequence[PairRelation],
) -> dict[str, Any]:
    query_set = set(query_ids)
    gallery_set = set(gallery_ids)
    applicable = {"positive_pair": 0, "negative_pair": 0, "ignore_pair": 0}
    corrections = {
        "positive_added": 0,
        "negative_removed": 0,
        "ignore_removed": 0,
    }
    for relation in relations:
        endpoints = (relation.left, relation.right)
        for query_id, gallery_id in ((endpoints[0], endpoints[1]), (endpoints[1], endpoints[0])):
            if query_id not in query_set or gallery_id not in gallery_set:
                continue
            applicable[relation.kind] += 1
            current = positives.get(query_id)
            if current is None:
                # Query has no identity: it is reported as uncomputable and is
                # not silently reclassified by a relation.
                continue
            if relation.kind == "ignore_pair":
                if gallery_id in current:
                    current.remove(gallery_id)
                    corrections["ignore_removed"] += 1
            elif relation.kind == "positive_pair":
                if gallery_id not in current:
                    current.add(gallery_id)
                    corrections["positive_added"] += 1
            elif relation.kind == "negative_pair":
                if gallery_id in current:
                    current.remove(gallery_id)
                    corrections["negative_removed"] += 1
    return {"applicable_pairs": applicable, "corrections": corrections}


def build_retrieval_protocol(
    spec: V2DatasetSpec,
    records: Sequence[CanonicalRecord],
    splits: Mapping[str, Sequence[str]],
    available_splits: Sequence[str],
    relations: Sequence[PairRelation],
) -> RetrievalProtocol:
    """Validate Query/Gallery files and report effective positives/denominator."""
    retrieval = spec.retrieval
    assert retrieval is not None
    if not splits:
        raise SplitError(
            "protocols.retrieval 需要已解析的 splits",
            hint="先声明 splits；不从文件顺序推断评价分区",
        )
    eval_split = retrieval.eval_split
    if eval_split not in splits:
        raise SplitError(
            f"protocols.retrieval.eval_split={eval_split!r} 不在 splits 中: " f"{sorted(splits)}",
            hint=f"只允许已声明分区 {list(SPLIT_NAMES)}；评价分区必须有样本",
        )
    eval_ids = list(splits[eval_split])
    if not eval_ids:
        raise SplitError(
            f"评价分区 {eval_split!r} 为空，无法运行 retrieval 协议",
            hint="动作涉及的评价分区必须非空；不得静默改变查询分母",
        )
    if eval_split not in available_splits:
        raise SplitError(
            f"评价分区 {eval_split!r} 不在 available_splits 中",
            hint="检查切分结果",
        )
    eval_set = set(eval_ids)
    records_list = list(records)
    known_ids = {record.sample_id for record in records_list}

    query_path = resolve_spec_file(spec.base_dir, retrieval.query, "protocols.retrieval.query")
    gallery_path = resolve_spec_file(
        spec.base_dir, retrieval.gallery, "protocols.retrieval.gallery"
    )
    query_ids = _read_id_file(query_path, "query")
    gallery_ids = _read_id_file(gallery_path, "gallery")
    for label, ids in (("query", query_ids), ("gallery", gallery_ids)):
        unknown = [sample_id for sample_id in ids if sample_id not in known_ids]
        if unknown:
            raise _ann(
                f"{label} 清单引用未知 sample_id: {unknown[:5]}",
                hint="Query/Gallery 必须引用当前数据样本；不静默丢弃悬空 ID",
            )
        outside_eval = [sample_id for sample_id in ids if sample_id not in eval_set]
        if outside_eval:
            split_by_id = {
                sample_id: split for split, split_ids in splits.items() for sample_id in split_ids
            }
            example = outside_eval[:5]
            detail = [
                f"{sample_id}@{split_by_id.get(sample_id, '<unassigned>')}" for sample_id in example
            ]
            raise SplitError(
                f"{label} 清单含跨基础分区的样本（期望 {eval_split!r}）: {detail}",
                hint="Query/Gallery 必须属于同一评价分区；不同基础分区之间禁止泄漏，"
                "同身份正例只在同一评价分区内合法",
            )

    positives, uncomputable, gallery_without_identity, self_excluded = _base_positive_sets(
        records_list,
        query_ids,
        gallery_ids,
        exclude_self=retrieval.exclude_self,
    )
    pair_report = {
        "enabled": retrieval.pair_relations,
        "applicable_pairs": {
            "positive_pair": 0,
            "negative_pair": 0,
            "ignore_pair": 0,
        },
        "corrections": {
            "positive_added": 0,
            "negative_removed": 0,
            "ignore_removed": 0,
        },
    }
    if retrieval.pair_relations:
        pair_report = _apply_pair_relations(positives, query_ids, gallery_ids, relations)
        pair_report["enabled"] = True

    no_positive = sorted(query_id for query_id, candidates in positives.items() if not candidates)
    effective_query_ids = sorted(positives)
    effective_count = len(effective_query_ids)
    query_count = len(query_ids)
    uncomputable_count = len(uncomputable)
    warnings: list[Diagnostic] = []
    if uncomputable:
        warnings.append(
            Diagnostic(
                level="warning",
                code="uncomputable_query",
                message=(
                    f"{uncomputable_count} 个 query 缺少 identity，无法按 "
                    f"positive_rule: same_identity 计算: {uncomputable}"
                ),
                hint="这些 query 已显式记录并从有效分母中排除；不得静默当作无正例或删除",
                path=str(query_path),
            )
        )
    if no_positive:
        warnings.append(
            Diagnostic(
                level="warning",
                code="no_positive_query",
                message=(
                    f"{len(no_positive)} 个可计算 query 没有正例（保留在有效分母中）: "
                    f"{no_positive}"
                ),
                hint="no_positive: report 保留查询分母；不静默过滤无正例查询",
                path=str(query_path),
            )
        )
    if gallery_without_identity:
        warnings.append(
            Diagnostic(
                level="warning",
                code="gallery_missing_identity",
                message=(
                    f"{len(gallery_without_identity)} 个 gallery 样本缺少 identity: "
                    f"{gallery_without_identity}"
                ),
                hint="这些样本不能成为 same_identity 正例；如需配对修正请显式提供关系",
                path=str(gallery_path),
            )
        )
    denominator = {
        "declared_queries": query_count,
        "uncomputable_excluded": uncomputable_count,
        "effective": effective_count,
        "no_positive_retained": len(no_positive),
    }
    report: dict[str, Any] = {
        "protocol": "retrieval",
        "positive_rule": retrieval.positive_rule,
        "exclude_self": retrieval.exclude_self,
        "eval_split": eval_split,
        "no_positive": retrieval.no_positive,
        "pair_relations": retrieval.pair_relations,
        "query_count": query_count,
        "gallery_count": len(gallery_ids),
        "effective_query_count": effective_count,
        "uncomputable_query_count": uncomputable_count,
        "positive_query_count": effective_count - len(no_positive),
        "no_positive_count": len(no_positive),
        "effective_query_ids": effective_query_ids,
        "uncomputable_query_ids": uncomputable,
        "no_positive_query_ids": no_positive,
        "gallery_without_identity_ids": gallery_without_identity,
        "self_excluded_count": self_excluded,
        "pair_relation_report": pair_report,
        "denominator": denominator,
        "query_file": retrieval.query,
        "gallery_file": retrieval.gallery,
        "warnings": [diagnostic.to_dict() for diagnostic in warnings],
    }
    return RetrievalProtocol(
        name="retrieval",
        query_ids=query_ids,
        gallery_ids=gallery_ids,
        positive_rule=retrieval.positive_rule,
        exclude_self=retrieval.exclude_self,
        eval_split=eval_split,
        no_positive=retrieval.no_positive,
        pair_relations=retrieval.pair_relations,
        report=report,
        warnings=tuple(warnings),
    )
