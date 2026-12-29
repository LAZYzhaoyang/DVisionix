# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的只读数据集视图、审计与 DataSemantics 接缝。
"""In-memory v2 dataset view, read-only audit and DataSemantics seam.

This module is a v2 core.  It is not wired to the public v1 reader or
tools; task-12 owns the production switch.  ``DataSemantics`` is the frozen
read-only seam for future task/data integration (sample IDs, available splits,
class space, declared semantic types and separated fingerprints).
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from dvisionix.errors import (
    AnnotationError,
    DatasetError,
    DatasetSpecError,
    DVisionixError,
    SplitError,
)

from .diagnostics import Diagnostic
from .fingerprints import Fingerprints, compute_fingerprints
from .protocols import RetrievalProtocol, build_retrieval_protocol
from .records import BoxAnnotation, CanonicalRecord, PairRelation, PolygonAnnotation
from .schema import V2DatasetSpec, infer_data_type, load_v2_spec
from .sources import SourceData, adapt_source
from .splits import (
    PartitionManifest,
    SplitBuild,
    _build_splits_v2,
    _build_supplied_split,
    _require_supplied_manifest,
)

__all__ = [
    "AuditReport",
    "DataSemantics",
    "TaskSemantics",
    "V2Dataset",
    "audit_v2_dataset",
    "build_v2_dataset",
]


@dataclass(frozen=True)
class TaskSemantics:
    """Frozen read-only per-task class space (multi-task classification)."""

    name: str
    path: str
    classes: tuple[str, ...]


@dataclass(frozen=True)
class DataSemantics:
    """Frozen read-only data semantics seam for future S1-T/data integration.

    Fields intentionally contain only stable IDs, names and hashes; no task,
    model, trainer or sampler dependency is imported here.
    """

    name: str
    media_type: str
    sample_ids: tuple[str, ...]
    available_splits: tuple[str, ...]
    classes: tuple[str, ...]
    annotations: tuple[str, ...]
    relation_types: tuple[str, ...]
    protocols: tuple[str, ...]
    fingerprints: Fingerprints
    tasks: tuple[TaskSemantics, ...] = ()
    ignore_index: int = 255

    @property
    def class_space(self) -> tuple[str, ...]:
        """Alias for the ordered class table (order == label IDs)."""
        return self.classes

    @property
    def data_type(self) -> Optional[str]:
        """Derived built-in training view kind (never a top-level v2 field)."""
        return infer_data_type(self.annotations, self.tasks)

    @property
    def task_names(self) -> tuple[str, ...]:
        return tuple(task.name for task in self.tasks)

    @property
    def task_num_classes(self) -> Mapping[str, int]:
        return {task.name: len(task.classes) for task in self.tasks}

    @property
    def splits(self) -> tuple[str, ...]:
        """Alias for non-empty available split names."""
        return self.available_splits

    @property
    def data_fingerprint(self) -> str:
        return self.fingerprints.data

    @property
    def splits_fingerprint(self) -> str:
        return self.fingerprints.splits

    @property
    def protocols_fingerprint(self) -> str:
        return self.fingerprints.protocols

    @property
    def media_fingerprint(self) -> str:
        return self.fingerprints.media

    @property
    def source_fingerprint(self) -> str:
        return self.fingerprints.source

    @property
    def partition_fingerprint(self) -> str:
        return self.fingerprints.splits

    @property
    def dataset_fingerprint(self) -> str:
        return self.fingerprints.dataset


@dataclass(frozen=True)
class V2Dataset:
    """Read-only canonical dataset view (v2 core; public reader)."""

    spec: V2DatasetSpec
    records: tuple[CanonicalRecord, ...]
    relations: tuple[PairRelation, ...]
    splits: Mapping[str, tuple[str, ...]]
    protocols: Mapping[str, RetrievalProtocol]
    media_hashes: Mapping[str, str]
    warnings: tuple[Diagnostic, ...]
    report: Mapping[str, Any]
    fingerprints: Fingerprints
    data_semantics: DataSemantics
    split_manifest: Optional[PartitionManifest] = None
    #: Source-native metadata mirroring v1 ``SampleRef.meta`` per sample
    #: (not part of canonical records/fingerprints; feeds refs projection).
    native_meta: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return self.data_semantics.sample_ids

    @property
    def available_splits(self) -> tuple[str, ...]:
        return self.data_semantics.available_splits

    @property
    def classes(self) -> tuple[str, ...]:
        return self.data_semantics.classes

    @property
    def data_type(self) -> Optional[str]:
        """Derived training data type (classification/detection/segmentation/...)."""
        return self.data_semantics.data_type

    @property
    def ignore_index(self) -> int:
        return self.spec.ignore_index

    @property
    def task_names(self) -> tuple[str, ...]:
        return self.data_semantics.task_names

    @property
    def task_num_classes(self) -> Mapping[str, int]:
        return self.data_semantics.task_num_classes

    @property
    def retrieval(self) -> Optional[RetrievalProtocol]:
        return self.protocols.get("retrieval")

    def records_by_id(self) -> dict[str, CanonicalRecord]:
        """Return a fresh sample-ID -> canonical-record mapping."""
        return {record.sample_id: record for record in self.records}


def _protocol_payload(protocol: RetrievalProtocol) -> dict[str, Any]:
    return {
        "query_ids": list(protocol.query_ids),
        "gallery_ids": list(protocol.gallery_ids),
        "positive_rule": protocol.positive_rule,
        "exclude_self": protocol.exclude_self,
        "eval_split": protocol.eval_split,
        "no_positive": protocol.no_positive,
        "pair_relations": protocol.pair_relations,
    }


def _record_class_counts(spec: V2DatasetSpec, records: Sequence[CanonicalRecord]) -> dict[str, Any]:
    record_counts: Counter[str] = Counter()
    box_counts: Counter[str] = Counter()
    polygon_counts: Counter[str] = Counter()
    box_samples = 0
    polygon_samples = 0
    empty_annotation_samples = 0
    ignore_polygon_count = 0
    class_names = spec.classes
    task_tables = {task.name: task.classes for task in spec.tasks}
    for record in records:
        if record.class_id is not None:
            if record.task is not None:
                task_names = task_tables[record.task]
                record_counts[f"{record.task}:{task_names[record.class_id]}"] += 1
            else:
                record_counts[class_names[record.class_id]] += 1
        if record.annotations is not None:
            if record.annotations:
                has_box = any(isinstance(item, BoxAnnotation) for item in record.annotations)
                has_polygon = any(
                    isinstance(item, PolygonAnnotation) for item in record.annotations
                )
                box_samples += int(has_box)
                polygon_samples += int(has_polygon)
            else:
                empty_annotation_samples += 1
            for annotation in record.annotations:
                if isinstance(annotation, BoxAnnotation):
                    box_counts[class_names[annotation.class_id]] += 1
                elif isinstance(annotation, PolygonAnnotation):
                    if annotation.ignore:
                        ignore_polygon_count += 1
                    else:
                        polygon_counts[class_names[annotation.class_id]] += 1
    return {
        "record_class_counts": dict(sorted(record_counts.items())),
        "box_class_counts": dict(sorted(box_counts.items())),
        "polygon_class_counts": dict(sorted(polygon_counts.items())),
        "box_samples": box_samples,
        "polygon_samples": polygon_samples,
        "empty_annotation_samples": empty_annotation_samples,
        "ignore_polygon_count": ignore_polygon_count,
    }


def _build_report(
    spec: V2DatasetSpec,
    source: SourceData,
    split_build: SplitBuild,
    protocols: Mapping[str, RetrievalProtocol],
    fingerprints: Fingerprints,
    warnings: Sequence[Diagnostic],
) -> dict[str, Any]:
    annotation_counts = _record_class_counts(spec, source.records)
    identities = {
        (record.identity.namespace, record.identity.id)
        for record in source.records
        if record.identity is not None
    }
    groups: set[str] = set()
    records_without_identity = 0
    for record in source.records:
        groups.update(record.groups)
        if record.identity is None:
            records_without_identity += 1
    source_report = dict(source.report)
    source_report["spec_path"] = str(spec.spec_path)
    source_report["root"] = str(spec.root_path)
    source_counts = source_report.get("counts", {})
    isolation = dict(split_build.report.get("isolation", {}))
    return {
        "name": spec.name,
        "spec_path": str(spec.spec_path),
        "root": str(spec.root_path),
        "source": source_report,
        "counts": {
            "samples": len(source.records),
            "media": len(source.media_hashes),
            "relations": len(source.relations),
            "record_class_counts": annotation_counts["record_class_counts"],
            "box_class_counts": annotation_counts["box_class_counts"],
            "polygon_class_counts": annotation_counts["polygon_class_counts"],
            "box_samples": annotation_counts["box_samples"],
            "polygon_samples": annotation_counts["polygon_samples"],
            "ignore_polygon_count": annotation_counts["ignore_polygon_count"],
            "identity_count": len(identities),
            "group_count": len(groups),
            "splits": split_build.report.get("counts", {}).get("splits", {}),
        },
        "quality": {
            "empty_annotation_samples": annotation_counts["empty_annotation_samples"],
            "records_without_identity": records_without_identity,
            "empty_splits": list(split_build.report.get("empty_splits", [])),
            "media_duplicate_groups": isolation.get("media_duplicate_groups", 0),
            "media_duplicate_cross_split_groups": isolation.get(
                "media_duplicate_cross_split_groups", 0
            ),
            "media_duplicates": list(isolation.get("media_duplicates", [])),
            "identity_cross_split": isolation.get("identity_cross_split", 0),
            "group_cross_split": isolation.get("group_cross_split", 0),
            "media_hash_strict": isolation.get("media_hash_strict", False),
            # v1 folder semantics: ignored (not failed) loose/non-class images
            # are visible per category in the dataset health report.
            "ignored_root_loose_images": source_counts.get("skipped_root_loose_images", 0),
            "ignored_unclassified_images": source_counts.get("skipped_unclassified_images", 0),
            "ignored_unclassified_images_by_task": dict(
                source_counts.get("skipped_unclassified_images_by_task", {})
            ),
        },
        "splits": dict(split_build.report),
        "protocols": {name: dict(protocol.report) for name, protocol in protocols.items()},
        "parameters": {
            "annotations": list(spec.annotations),
            "relation_types": list(spec.relation_types),
            "classes": list(spec.classes),
            "tasks": [task.to_report_dict() for task in spec.tasks],
            "data_type": infer_data_type(spec.annotations, spec.tasks),
            "ignore_index": spec.ignore_index,
            "identities_namespace": (
                spec.identities.namespace if spec.identities is not None else None
            ),
            "fields": sorted(spec.fields),
            "source_format": spec.source.format,
            "source_layout": spec.source.layout,
        },
        "fingerprints": fingerprints.to_dict(),
        "warnings": [diagnostic.to_dict() for diagnostic in warnings],
        "errors": [],
    }


def _assemble_v2_dataset(
    loaded: V2DatasetSpec, source: SourceData, split_build: SplitBuild
) -> V2Dataset:
    """Shared assembly for spec-resolved and supplied-manifest datasets."""
    protocols: dict[str, RetrievalProtocol] = {}
    warnings: list[Diagnostic] = list(source.warnings) + list(split_build.warnings)
    if loaded.retrieval is not None:
        protocol = build_retrieval_protocol(
            loaded,
            source.records,
            split_build.splits,
            split_build.available_splits,
            source.relations,
        )
        protocols["retrieval"] = protocol
        warnings.extend(protocol.warnings)
    protocol_payload = {name: _protocol_payload(protocol) for name, protocol in protocols.items()}
    fingerprints = compute_fingerprints(
        classes=loaded.classes,
        annotations=loaded.annotations,
        relation_types=loaded.relation_types,
        record_dicts=[record.to_dict() for record in source.records],
        media_hashes=source.media_hashes,
        relation_dicts=[relation.to_dict() for relation in source.relations],
        splits=split_build.splits,
        protocols=protocol_payload,
        tasks=[task.to_fingerprint_dict() for task in loaded.tasks],
        ignore_index=loaded.ignore_index,
    )
    semantics = DataSemantics(
        name=loaded.name,
        media_type=loaded.media_type,
        sample_ids=tuple(record.sample_id for record in source.records),
        available_splits=split_build.available_splits,
        classes=loaded.classes,
        annotations=loaded.annotations,
        relation_types=loaded.relation_types,
        protocols=tuple(sorted(protocols)),
        fingerprints=fingerprints,
        tasks=tuple(
            TaskSemantics(name=task.name, path=task.path, classes=task.classes)
            for task in loaded.tasks
        ),
        ignore_index=loaded.ignore_index,
    )
    report = _build_report(loaded, source, split_build, protocols, fingerprints, warnings)
    return V2Dataset(
        spec=loaded,
        records=source.records,
        relations=source.relations,
        splits={name: tuple(ids) for name, ids in split_build.splits.items()},
        protocols=protocols,
        media_hashes=dict(source.media_hashes),
        warnings=tuple(warnings),
        report=report,
        fingerprints=fingerprints,
        data_semantics=semantics,
        split_manifest=split_build.manifest,
        native_meta={sample_id: dict(values) for sample_id, values in source.native_meta.items()},
    )


def build_v2_dataset(spec: V2DatasetSpec | str | os.PathLike[str]) -> V2Dataset:
    """Build the read-only canonical dataset view for a strict v2 spec.

    The function adapts the declared source, resolves splits, validates the
    retrieval protocol (if any), computes separated logical fingerprints and
    returns an immutable view.  It never writes to the source tree.
    """
    if isinstance(spec, V2DatasetSpec):
        loaded = spec
    else:
        loaded = load_v2_spec(spec)
    source = adapt_source(loaded)
    split_build = _build_splits_v2(
        loaded,
        source.records,
        source.media_hashes,
        source.source_splits,
        source.relations,
        native_meta=source.native_meta,
    )
    return _assemble_v2_dataset(loaded, source, split_build)


def _build_dataset_with_supplied_manifest(loaded: V2DatasetSpec, manifest: Any) -> V2Dataset:
    """Build a dataset using a supplied fingerprinted manifest without re-splitting."""
    _require_supplied_manifest(manifest)
    source = adapt_source(loaded)
    split_build = _build_supplied_split(
        loaded,
        source.records,
        source.media_hashes,
        source.relations,
        manifest,
    )
    return _assemble_v2_dataset(loaded, source, split_build)


@dataclass(frozen=True)
class AuditReport:
    """Read-only audit result; errors do not raise out of ``audit_v2_dataset``."""

    ok: bool
    errors: tuple[Diagnostic, ...]
    warnings: tuple[Diagnostic, ...]
    report: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "ok": self.ok,
            "errors": [diagnostic.to_dict() for diagnostic in self.errors],
            "warnings": [diagnostic.to_dict() for diagnostic in self.warnings],
            "report": dict(self.report),
        }
        return payload


def _error_diagnostic(exc: BaseException) -> Diagnostic:
    if isinstance(exc, DatasetSpecError):
        code = "spec_error"
    elif isinstance(exc, AnnotationError):
        code = "annotation_error"
    elif isinstance(exc, SplitError):
        code = "split_error"
    elif isinstance(exc, DatasetError):
        code = "dataset_error"
    elif isinstance(exc, OSError):
        code = "io_error"
    else:  # pragma: no cover - defensive
        code = "error"
    if isinstance(exc, DVisionixError):
        return Diagnostic(
            level="error",
            code=code,
            message=exc.message,
            hint=exc.hint,
        )
    return Diagnostic(level="error", code=code, message=str(exc))


def audit_v2_dataset(spec: V2DatasetSpec | str | os.PathLike[str]) -> AuditReport:
    """Read-only audit returning structured errors/warnings instead of raising.

    No files are written and no v1 loader is touched.  A domain error is
    reported as ``ok=False`` with one structured error diagnostic; successful
    builds retain source/split/protocol warnings in the report.
    """
    try:
        dataset = build_v2_dataset(spec)
    except (DVisionixError, OSError) as exc:
        diagnostic = _error_diagnostic(exc)
        return AuditReport(
            ok=False,
            errors=(diagnostic,),
            warnings=(),
            report={"errors": [diagnostic.to_dict()], "warnings": []},
        )
    return AuditReport(
        ok=True,
        errors=(),
        warnings=dataset.warnings,
        report=dict(dataset.report),
    )
