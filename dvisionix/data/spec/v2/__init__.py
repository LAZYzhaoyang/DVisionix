# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心出口（唯一读取实现；公开入口见 dvisionix.data.spec / DVXDataset）。
"""Single DVX v2 implementation (public entry points are wired to this package).

The retired v1 reader/``SplitResult``/index split API are not present here;
the public facade is :mod:`dvisionix.data.spec` and
:class:`dvisionix.data.DVXDataset` (ADR-0018).

API:

- :func:`load_v2_spec` - strict ``version: 2`` spec loader; rejects v1,
  missing versions and mixed legacy keys with structured hints.
- :func:`build_v2_dataset` - read-only adaptation of folder/CSV/JSONL/YOLO,
  LabelMe (rectangle detection / semantic polygon segmentation with
  ignore_index void), routed multi-task classes, identity/group/relation
  validation, splits, retrieval protocol report and logical fingerprints.
- :func:`audit_v2_dataset` - read-only structured audit; returns ``ok``,
  diagnostics and report instead of raising domain errors.
- :func:`convert_v2_dataset` - reference/copy writer with independent output,
  source-root and non-empty-output protection, validated report destination
  (exclusive creation; existing report targets rejected) and
  logical-fidelity fingerprints.
- :func:`generate_partition_manifest` - shared generation path for manually
  chosen split members; computes source/partition fingerprints and validates
  the executed isolate rules into the unique version-2 manifest structure.
- :class:`V2DatasetView` / :func:`open_v2_dataset` - training view rendering
  the existing sample fields (``label``, ``task``, ``boxes`` / ``labels``,
  ``mask``) and assembly attributes; the public ``DVXDataset`` subclasses it.

Canonical record fields: ``sample_id``, ``media`` (relative URI + verified
pixel width/height), optional ``identity`` (namespace + ID), ``groups``,
record-level ``class`` (ordered classes == label IDs), optional box
``annotations`` (absolute pixel xyxy; ``[]`` is an explicit negative) and
declared ``attributes`` validated by ``fields`` (no user code execution).

Relation manifest lines (``source.relations`` JSONL):
``{"type": "positive_pair"|"negative_pair"|"ignore_pair", "left": "id-a",
"right": "id-b"}``.  Pairs are unordered; duplicates/conflicts and dangling
endpoints are rejected.

Query/Gallery files (JSONL): ``{"sample_id": "<id>"}`` per line.  The
retrieval protocol reports effective/uncomputable queries and no-positive
queries without silently changing the denominator; optional
``pair_relations: true`` applies the tri-state relations to Query/Gallery
pairs while keeping the query denominator explicit.

Unique v2 split manifest structure (``splits.type: manifest``):
``version: 2``, ``source_fingerprint`` (data + media), ``partition_fingerprint``
(sample-ID membership), ``seed`` (int or null), ``isolate``
(``{identity, group, media_hash}`` booleans, actually enforced), and
``splits``.  Bare split mappings, v1 SplitResult files and migration/fallback
paths are rejected; source/group_ratio report the same canonical metadata and
the Writer emits this structure for direct/reference/copy outputs.  All v2
YAML/JSON/JSONL mapping inputs reject duplicate keys (including nested) with
file/line/field diagnostics; the v1 and non-DVX YAML paths are unchanged.

Logical fingerprints use standard-library ``hashlib.sha256`` over canonical
JSON and exclude root/source/path/mode/report metadata:
``data`` (classes + semantics + records + relations), granular ``classes`` /
``records`` / ``relations``, ``media`` (content hashes by sample ID),
``source`` (combined data + media logical source binding),
``splits`` (resolved sample-ID mapping only), ``protocols`` (Query/Gallery IDs
and settings only) and combined ``dataset``.
"""

from .dataset import (
    AuditReport,
    DataSemantics,
    TaskSemantics,
    V2Dataset,
    audit_v2_dataset,
    build_v2_dataset,
)
from .diagnostics import Diagnostic
from .fingerprints import Fingerprints
from .protocols import RetrievalProtocol
from .records import (
    BoxAnnotation,
    CanonicalRecord,
    IdentityRef,
    MediaRef,
    PairRelation,
    PolygonAnnotation,
)
from .schema import (
    FieldSpec,
    IdentitySpec,
    LabelmeSpecV2,
    RetrievalSpec,
    SourceSpec,
    SplitSpecV2,
    TaskSpecV2,
    V2DatasetSpec,
    infer_data_type,
    load_v2_spec,
)
from .splits import (
    IsolationPolicy,
    PartitionManifest,
    generate_partition_manifest,
)
from .view import V2DatasetView, open_v2_dataset
from .writer import ConversionResult, convert_v2_dataset

__all__ = [
    "AuditReport",
    "BoxAnnotation",
    "CanonicalRecord",
    "ConversionResult",
    "DataSemantics",
    "Diagnostic",
    "FieldSpec",
    "Fingerprints",
    "IdentityRef",
    "IdentitySpec",
    "IsolationPolicy",
    "LabelmeSpecV2",
    "MediaRef",
    "PairRelation",
    "PartitionManifest",
    "PolygonAnnotation",
    "RetrievalProtocol",
    "RetrievalSpec",
    "SourceSpec",
    "SplitSpecV2",
    "TaskSpecV2",
    "TaskSemantics",
    "V2Dataset",
    "V2DatasetSpec",
    "V2DatasetView",
    "audit_v2_dataset",
    "build_v2_dataset",
    "convert_v2_dataset",
    "generate_partition_manifest",
    "infer_data_type",
    "load_v2_spec",
    "open_v2_dataset",
]
