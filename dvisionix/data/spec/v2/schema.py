# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 的唯一规格解析（仅 version: 2；v1 明确拒读，不双读、不迁移）。
"""Strict schema for the single supported DVX v2 format.

Only ``version: 2`` is accepted; v1 files, missing versions and mixed v1/v2
keys are rejected with :class:`DatasetSpecError` (no v1 schema/reader or
fallback; ADR-0018).

Scope: folder/CSV/JSONL/YOLO/LabelMe sources, detection boxes and semantic
segmentation polygons, routed multi-task classes, identity, groups, pair
relations, splits, retrieval Query/Gallery protocol, reference and copy
conversion.  Unknown/legacy keys are rejected rather than ignored.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from dvisionix.errors import AnnotationError, DatasetSpecError

from .strict import DuplicateKeyError, describe_duplicate, load_yaml_strict

__all__ = [
    "DEFAULT_IMAGE_EXTS",
    "FIELD_TYPES",
    "LABELME_IMAGE_SIZE_CHECK_MODES",
    "LABELME_IMAGE_DATA_MODES",
    "LABELME_SHAPE_TYPES",
    "SPLIT_NAMES",
    "SPLIT_GROUP_BY_MODES",
    "SUPPORTED_ANNOTATIONS",
    "SUPPORTED_RELATIONS",
    "FieldSpec",
    "IdentitySpec",
    "LabelmeSpecV2",
    "RetrievalSpec",
    "SourceSpec",
    "SplitSpecV2",
    "TaskSpecV2",
    "V2DatasetSpec",
    "infer_data_type",
    "load_v2_spec",
    "resolve_media_path",
    "resolve_spec_file",
    "resolve_root_subpath",
]

DEFAULT_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLIT_NAMES = ("train", "val", "test")
SPLIT_GROUP_BY_MODES = ("dir", "filename", "meta")
SUPPORTED_ANNOTATIONS = ("class", "box", "identity", "polygon")
SUPPORTED_RELATIONS = ("positive_pair", "negative_pair", "ignore_pair")
FIELD_TYPES = ("str", "int", "float", "bool")
LABELME_SHAPE_TYPES = ("rectangle", "polygon")
LABELME_IMAGE_DATA_MODES = ("ignore", "error")
LABELME_IMAGE_SIZE_CHECK_MODES = ("error", "warn", "ignore")
SEGMENTATION_BACKGROUND_CLASS = "__background__"

#: Source-native metadata keys equivalent to v1 ``SampleRef.meta``.  They are
#: available for ``splits.group_by: meta`` without declaring user ``fields``.
FOLDER_NATIVE_META_KEYS = frozenset({"class_name"})
LABELME_NATIVE_META_KEYS = frozenset(
    {
        "skipped_shapes",
        "shape_count",
        "ignore_segment_count",
        "image_data_present",
        "pseudo_total",
        "pseudo_dropped",
        "image_size_mismatch",
    }
)

_V2_TOP_KEYS = {
    "version",
    "name",
    "root",
    "source",
    "media",
    "semantics",
    "classes",
    "tasks",
    "identities",
    "fields",
    "splits",
    "protocols",
    "provenance",
}
_V1_KEYS = {"data_type", "layout", "parse", "seg_mode", "ignore_index"}
_UNSUPPORTED_V2_KEYS: set[str] = set()
_V2_ONLY_V1_HINT = (
    "v2 规格不兼容 v1 键；旧格式在本唯一入口明确拒读，不双读、不迁移、不把旧键静默忽略"
)


def _err(message: str, hint: Optional[str] = None) -> DatasetSpecError:
    return DatasetSpecError(message, hint=hint)


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _err(
            f"{field_name} 必须是映射，实际为 {type(value).__name__}",
            hint="按 S1-CONTRACT-REVIEW 的 v2 字段结构提供显式声明",
        )
    return value


def _reject_unknown(
    mapping: Mapping[str, Any],
    allowed: set[str],
    field_name: str,
    *,
    hint: Optional[str] = None,
) -> None:
    unknown = sorted(str(key) for key in mapping if key not in allowed)
    if unknown:
        raise _err(
            f"{field_name} 含未知字段: {unknown}",
            hint=hint or f"允许字段: {sorted(allowed)}",
        )


def _require_str(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = False,
    hint: Optional[str] = None,
) -> str:
    if not isinstance(value, str):
        raise _err(
            f"{field_name} 必须是字符串，实际为 {type(value).__name__}",
            hint=hint,
        )
    if not allow_empty and not value.strip():
        raise _err(f"{field_name} 不能为空", hint=hint)
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise _err(
            f"{field_name} 必须是布尔值，实际为 {type(value).__name__}",
            hint="使用 true/false，不接受字符串或数字",
        )
    return value


def _require_int(value: Any, field_name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(
            f"{field_name} 必须是整数，实际为 {type(value).__name__}",
            hint="不接受布尔值或带小数点的数字",
        )
    if minimum is not None and value < minimum:
        raise _err(f"{field_name} 必须 >= {minimum}，实际为 {value}")
    return value


def resolve_spec_file(base_dir: Path, value: Any, field_name: str) -> Path:
    """Resolve a spec-relative path, rejecting absolute/escape/symlink escape.

    Args:
        base_dir: The directory containing the v2 spec (resolved).
        value: Raw relative path string from the spec.
        field_name: Field name used in diagnostics.

    Returns:
        Resolved absolute path under ``base_dir``.

    Raises:
        DatasetSpecError: Invalid syntax, absolute path, or resolution escape.
    """
    raw = _require_str(value, field_name)
    candidate = Path(raw)
    if candidate.is_absolute() or os.path.isabs(raw):
        raise _err(
            f"{field_name} 必须是相对规格目录的路径: {raw!r}",
            hint="清单/关系/划分/协议文件相对规格目录；拒绝绝对路径",
        )
    if ".." in candidate.parts:
        raise _err(
            f"{field_name} 不允许包含 '..': {raw!r}",
            hint="路径不得逃逸规格目录；请使用规格目录内的相对路径",
        )
    base = base_dir.resolve()
    resolved = (base / candidate).resolve()
    if resolved != base and base not in resolved.parents:
        raise _err(
            f"{field_name} 解析后逃逸规格目录: {raw!r} -> {resolved}",
            hint="拒绝经符号链接或相对路径逃逸规格目录",
        )
    return resolved


def resolve_root_subpath(root: Path, value: Any, field_name: str) -> Path:
    """Resolve a source subdirectory relative to the media root (no escape)."""
    raw = _require_str(value, field_name)
    candidate = Path(raw)
    if candidate.is_absolute() or os.path.isabs(raw):
        raise _err(
            f"{field_name} 必须是相对 root 的路径: {raw!r}",
            hint="source.images/source.labels 等相对媒体 root 解析",
        )
    if ".." in candidate.parts:
        raise _err(
            f"{field_name} 不允许包含 '..': {raw!r}",
            hint="源目录内子路径不得逃逸 root",
        )
    root_resolved = root.resolve()
    resolved = (root_resolved / candidate).resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise _err(
            f"{field_name} 解析后逃逸 root: {raw!r} -> {resolved}",
            hint="拒绝经符号链接或相对路径逃逸媒体 root",
        )
    return resolved


def resolve_media_path(root: Path, uri: Any, *, field_name: str = "media.uri") -> Path:
    """Resolve and validate a media URI relative to the media root.

    Media URIs must be normalized relative POSIX paths, must resolve inside
    the root (symlink escape rejected) and must point to an existing file.
    """
    raw = _require_str(uri, field_name)
    candidate = Path(raw)
    if candidate.is_absolute() or os.path.isabs(raw):
        raise AnnotationError(
            f"{field_name} 必须是相对 root 的媒体引用: {raw!r}",
            hint="媒体 URI 相对 root；禁止绝对路径",
        )
    raw_parts = raw.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise AnnotationError(
            f"{field_name} 不是规范化的相对路径: {raw!r}",
            hint="禁止空段、'.'、'..' 或绝对路径；请使用 root 内规范相对路径",
        )
    root_resolved = root.resolve()
    resolved = (root_resolved / candidate).resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise AnnotationError(
            f"{field_name} 解析后逃逸 root: {raw!r} -> {resolved}",
            hint="拒绝经符号链接或相对路径逃逸媒体 root",
        )
    if not resolved.is_file():
        raise AnnotationError(
            f"媒体文件不存在或不是普通文件: {resolved}（{field_name}={raw!r}）",
            hint="检查 root 与 media URI；引用转换不复制媒体，复制转换要求源媒体存在",
        )
    return resolved


def _normalize_image_ext(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_IMAGE_EXTS
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise _err(
            f"{field_name} 必须是字符串列表，实际为 {type(value).__name__}",
            hint=f"例如 {list(DEFAULT_IMAGE_EXTS)}",
        )
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise _err(
                f"{field_name} 含非法扩展名: {item!r}",
                hint="每个扩展名必须是非空字符串",
            )
        ext = item.strip().lower()
        if not ext.startswith("."):
            ext = "." + ext
        if ext == ".":
            raise _err(f"{field_name} 含非法扩展名: {item!r}")
        if ext not in result:
            result.append(ext)
    if not result:
        raise _err(f"{field_name} 不能为空")
    return tuple(result)


def _optional_relations_path_raw(raw: Mapping[str, Any]) -> Optional[str]:
    if "relations" not in raw or raw.get("relations") is None:
        return None
    return raw["relations"]


@dataclass(frozen=True)
class LabelmeSpecV2:
    """LabelMe adapter options (mirrors the approved A-equivalence fields)."""

    shape_types: tuple[str, ...]
    ignore_labels: tuple[str, ...] = ("__ignore__", "__background__")
    void_labels: tuple[str, ...] = ("__ignore__",)
    image_data: str = "ignore"
    pred_score_field: str = "pred_score"
    pred_score_min: Optional[float] = None
    image_size_check: str = "error"

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "shape_types": list(self.shape_types),
            "ignore_labels": list(self.ignore_labels),
            "void_labels": list(self.void_labels),
            "image_data": self.image_data,
            "pred_score_field": self.pred_score_field,
            "pred_score_min": self.pred_score_min,
            "image_size_check": self.image_size_check,
        }


@dataclass(frozen=True)
class SourceSpec:
    """Normalized source declaration (folder/csv/jsonl/yolo/labelme)."""

    format: str
    layout: str
    recursive: bool = True
    image_ext: tuple[str, ...] = DEFAULT_IMAGE_EXTS
    manifest: Optional[str] = None
    table: Optional[str] = None
    images: Optional[str] = None
    labels: Optional[str] = None
    class_map: Mapping[int, str] = field(default_factory=dict)
    labelme: Optional[LabelmeSpecV2] = None
    relations: Optional[str] = None

    def to_report_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"format": self.format, "layout": self.layout}
        if self.format == "folder":
            payload.update({"recursive": self.recursive, "image_ext": list(self.image_ext)})
        elif self.format == "csv":
            payload["table"] = self.table
        elif self.format == "jsonl":
            payload["manifest"] = self.manifest
        elif self.format == "yolo":
            payload.update(
                {
                    "images": self.images,
                    "labels": self.labels,
                    "image_ext": list(self.image_ext),
                    "class_map": {str(k): v for k, v in sorted(self.class_map.items())},
                }
            )
        elif self.format == "labelme":
            assert self.labelme is not None
            payload.update(
                {
                    "recursive": self.recursive,
                    "image_ext": list(self.image_ext),
                    "labelme": self.labelme.to_report_dict(),
                }
            )
        if self.relations is not None:
            payload["relations"] = self.relations
        return payload


@dataclass(frozen=True)
class FieldSpec:
    """Declarative attribute field definition (no user code execution)."""

    name: str
    type: str
    required: bool = False
    min: Optional[float] = None
    max: Optional[float] = None
    enum: Optional[tuple[Any, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.type}
        if self.required:
            payload["required"] = True
        if self.min is not None:
            payload["min"] = self.min
        if self.max is not None:
            payload["max"] = self.max
        if self.enum is not None:
            payload["enum"] = list(self.enum)
        return payload


@dataclass(frozen=True)
class TaskSpecV2:
    """One routed task class table (mutually exclusive with global classes)."""

    name: str
    path: str
    classes: tuple[str, ...]

    def to_report_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": self.path, "classes": list(self.classes)}

    def to_fingerprint_dict(self) -> dict[str, Any]:
        """Logical identity: task name + ordered classes (path is layout only)."""
        return {"name": self.name, "classes": list(self.classes)}


@dataclass(frozen=True)
class IdentitySpec:
    namespace: str


@dataclass(frozen=True)
class SplitSpecV2:
    type: str
    media_hash: bool = False
    path: Optional[str] = None
    ratios: Mapping[str, float] = field(default_factory=dict)
    seed: Optional[int] = None
    stratify: Optional[str] = None
    group_by: Optional[str] = None
    group_regex: Optional[str] = None
    dir_map: Optional[Mapping[str, str]] = None


@dataclass(frozen=True)
class RetrievalSpec:
    query: str
    gallery: str
    positive_rule: str
    exclude_self: bool
    eval_split: str
    no_positive: str
    pair_relations: bool = False


@dataclass(frozen=True)
class V2DatasetSpec:
    """Validated v2 spec (read-only value object)."""

    spec_path: Path
    base_dir: Path
    name: str
    root: str
    root_path: Path
    source: SourceSpec
    media_type: str
    annotations: tuple[str, ...]
    relation_types: tuple[str, ...]
    classes: tuple[str, ...]
    tasks: tuple[TaskSpecV2, ...]
    identities: Optional[IdentitySpec]
    fields: Mapping[str, FieldSpec]
    splits: Optional[SplitSpecV2]
    retrieval: Optional[RetrievalSpec]
    provenance: Mapping[str, Any]
    ignore_index: int = 255

    def resolve_file(self, value: str, field_name: str) -> Path:
        """Resolve a spec-relative config file path."""
        return resolve_spec_file(self.base_dir, value, field_name)

    def resolve_media(self, uri: str) -> Path:
        """Resolve a media URI relative to this spec's root."""
        return resolve_media_path(self.root_path, uri)


def infer_data_type(annotations: Sequence[str], tasks: Sequence[TaskSpecV2] = ()) -> Optional[str]:
    """Derive the built-in training view kind from declared semantics.

    Returns one of the four legacy data types, or ``None`` when the semantics
    do not correspond to a built-in training view (for example retrieval-only
    identity data).  The kind is never declared as a top-level v2 key.
    """
    if tasks:
        return "multi_task_classification"
    if "box" in annotations:
        return "detection"
    if "polygon" in annotations:
        return "segmentation"
    if "class" in annotations:
        return "classification"
    return None


def _parse_fields(raw: Any) -> Mapping[str, FieldSpec]:
    if raw is None:
        return {}
    mapping = _require_mapping(raw, "fields")
    result: dict[str, FieldSpec] = {}
    allowed_keys = {"type", "required", "min", "max", "enum"}
    for name, descriptor in mapping.items():
        field_name = f"fields[{name!r}]"
        if not isinstance(name, str) or not name.strip():
            raise _err(f"{field_name} 字段名必须是非空字符串")
        desc = _require_mapping(descriptor, field_name)
        _reject_unknown(desc, allowed_keys, field_name)
        if "type" not in desc:
            raise _err(f"{field_name} 缺少 type", hint=f"type ∈ {list(FIELD_TYPES)}")
        field_type = _require_str(desc["type"], f"{field_name}.type")
        if field_type not in FIELD_TYPES:
            raise _err(
                f"{field_name}.type 非法: {field_type!r}",
                hint=f"仅支持声明式标量类型 {list(FIELD_TYPES)}；不执行用户校验代码",
            )
        required = _require_bool(desc.get("required", False), f"{field_name}.required")
        min_v = desc.get("min")
        max_v = desc.get("max")
        enum = desc.get("enum")
        if field_type == "bool" and (min_v is not None or max_v is not None):
            raise _err(f"{field_name} bool 字段不支持 min/max")
        if min_v is not None:
            if (
                field_type not in ("int", "float")
                or isinstance(min_v, bool)
                or not isinstance(min_v, (int, float))
            ):
                raise _err(f"{field_name}.min 必须是与数值类型匹配的数字")
            if field_type == "int" and not isinstance(min_v, int):
                raise _err(f"{field_name}.min 对 int 字段必须是整数")
        if max_v is not None:
            if (
                field_type not in ("int", "float")
                or isinstance(max_v, bool)
                or not isinstance(max_v, (int, float))
            ):
                raise _err(f"{field_name}.max 必须是与数值类型匹配的数字")
            if field_type == "int" and not isinstance(max_v, int):
                raise _err(f"{field_name}.max 对 int 字段必须是整数")
        if min_v is not None and max_v is not None and min_v > max_v:
            raise _err(f"{field_name}.min > max")
        enum_tuple: Optional[tuple[Any, ...]] = None
        if enum is not None:
            if not isinstance(enum, list) or not enum:
                raise _err(f"{field_name}.enum 必须是非空列表")
            seen: list[Any] = []
            for value in enum:
                if not _matches_scalar_type(value, field_type):
                    raise _err(f"{field_name}.enum 值 {value!r} 与 type={field_type!r} 不符")
                if value in seen:
                    raise _err(f"{field_name}.enum 含重复值: {value!r}")
                seen.append(value)
            enum_tuple = tuple(enum)
        result[name] = FieldSpec(
            name=name,
            type=field_type,
            required=required,
            min=min_v,
            max=max_v,
            enum=enum_tuple,
        )
    return result


def _matches_scalar_type(value: Any, field_type: str) -> bool:
    if field_type == "str":
        return isinstance(value, str)
    if field_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if field_type == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if field_type == "bool":
        return isinstance(value, bool)
    return False


def _parse_classes(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise _err(
            "classes 必须是字符串列表",
            hint="顺序即训练标签 ID；不允许重复/空名",
        )
    result: list[str] = []
    for item in raw:
        name = _require_str(item, "classes[]")
        if name in result:
            raise _err(f"classes 含重复类别: {name!r}")
        result.append(name)
    return tuple(result)


def _parse_identities(raw: Any) -> Optional[IdentitySpec]:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "identities")
    _reject_unknown(mapping, {"namespace"}, "identities")
    if "namespace" not in mapping:
        raise _err("identities 缺少 namespace")
    namespace = _require_str(mapping["namespace"], "identities.namespace")
    return IdentitySpec(namespace=namespace)


def _parse_semantics(raw: Any) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    mapping = _require_mapping(raw, "semantics")
    _reject_unknown(mapping, {"annotations", "relations", "ignore_index"}, "semantics")
    if "annotations" not in mapping:
        raise _err(
            "semantics 缺少 annotations",
            hint="显式声明可用标注类型；空列表表示无数值标注（例如仅媒体）",
        )
    annotations_raw = mapping["annotations"]
    if isinstance(annotations_raw, (str, bytes, bytearray)) or not isinstance(
        annotations_raw, Sequence
    ):
        raise _err("semantics.annotations 必须是列表")
    annotations: list[str] = []
    for item in annotations_raw:
        name = _require_str(item, "semantics.annotations[]")
        if name not in SUPPORTED_ANNOTATIONS:
            raise _err(
                f"semantics.annotations 含不支持的标注: {name!r}",
                hint=f"v2支持 {list(SUPPORTED_ANNOTATIONS)}；"
                "mask/instance/prompt/轨迹等不静默忽略，留给后续工作包",
            )
        if name in annotations:
            raise _err(f"semantics.annotations 含重复项: {name!r}")
        annotations.append(name)
    relations_raw = mapping.get("relations", [])
    if relations_raw is None:
        relations_raw = []
    if isinstance(relations_raw, (str, bytes, bytearray)) or not isinstance(
        relations_raw, Sequence
    ):
        raise _err("semantics.relations 必须是列表")
    relations: list[str] = []
    for item in relations_raw:
        name = _require_str(item, "semantics.relations[]")
        if name not in SUPPORTED_RELATIONS:
            raise _err(
                f"semantics.relations 含不支持的关系: {name!r}",
                hint=f"v2 当前支持 {list(SUPPORTED_RELATIONS)}；其它关系不静默忽略",
            )
        if name in relations:
            raise _err(f"semantics.relations 含重复项: {name!r}")
        relations.append(name)
    if "box" in annotations and "polygon" in annotations:
        raise _err(
            "semantics.annotations 不能同时声明 box 与 polygon",
            hint="检测仅矩形、分割仅语义多边形；实例分割/多任务标注留给后续工作包",
        )
    ignore_index_raw = mapping.get("ignore_index", 255)
    ignore_index = _require_int(ignore_index_raw, "semantics.ignore_index")
    if ignore_index < -(2**31) or ignore_index > 2**31 - 1:
        raise _err(
            f"semantics.ignore_index 超出 int32 范围: {ignore_index}",
            hint="栅格化掩码使用 int32 画布；语义分割常用 255 或 -1",
        )
    if "ignore_index" in mapping and "polygon" not in annotations:
        raise _err(
            "semantics.ignore_index 仅用于 polygon（语义分割）数据集",
            hint="void 多边形以 ignore_index 覆盖类别掩码；其它语义没有 void 栅格化，"
            "声明后也不会生效，因此拒绝静默忽略",
        )
    return tuple(sorted(annotations)), tuple(sorted(relations)), ignore_index


def _parse_str_list(raw: Any, field_name: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    """Parse a list of non-empty strings (no implicit scalar coercion)."""
    if raw is None:
        values: Sequence[Any] = ()
    elif isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise _err(
            f"{field_name} 必须是字符串列表，实际为 {type(raw).__name__}",
            hint="逐项写字符串，例如 ['__ignore__', '__background__']",
        )
    else:
        values = raw
    result: list[str] = []
    for item in values:
        name = _require_str(item, f"{field_name}[]")
        if name in result:
            raise _err(f"{field_name} 含重复项: {name!r}")
        result.append(name)
    if not result and not allow_empty:
        raise _err(f"{field_name} 不能为空")
    return tuple(result)


def _parse_tasks(raw: Any, root: Path) -> tuple[TaskSpecV2, ...]:
    """Parse routed per-task class tables (mutually exclusive with classes)."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise _err(
            "tasks 必须是 [{name, path, classes}, ...] 列表",
            hint="每个任务有独立类别表；顺序即任务内 label id",
        )
    tasks: list[TaskSpecV2] = []
    seen_names: set[str] = set()
    for index, item in enumerate(raw):
        context = f"tasks[{index}]"
        mapping = _require_mapping(item, context)
        _reject_unknown(mapping, {"name", "path", "classes"}, context)
        name = _require_str(mapping.get("name"), f"{context}.name")
        if name in seen_names:
            raise _err(
                f"任务名重复: {name!r}",
                hint="task.name 必须唯一；样本按 name 归属任务",
            )
        seen_names.add(name)
        path = _require_str(mapping.get("path"), f"{context}.path")
        if os.path.isabs(path) or Path(path).is_absolute():
            raise _err(
                f"{context}.path 必须是相对 root 的目录: {path!r}",
                hint="task.path 相对 spec.root；不能写绝对路径或逃逸到 root 外",
            )
        resolve_root_subpath(root, path, f"{context}.path")
        classes = _parse_str_list(mapping.get("classes"), f"{context}.classes", allow_empty=False)
        tasks.append(TaskSpecV2(name=name, path=path, classes=classes))
    if not tasks:
        raise _err(
            "tasks 不能为空列表",
            hint="多任务分类至少需要一个 {name, path, classes} 任务",
        )
    return tuple(tasks)


def _parse_labelme_options(raw: Any) -> LabelmeSpecV2:
    """Parse the explicit LabelMe options; shape_types is mandatory."""
    mapping = _require_mapping(raw, "source.labelme")
    _reject_unknown(
        mapping,
        {
            "shape_types",
            "ignore_labels",
            "void_labels",
            "image_data",
            "pred_score_field",
            "pred_score_min",
            "image_size_check",
        },
        "source.labelme",
    )
    if "shape_types" not in mapping:
        raise _err(
            "source.labelme 缺少 shape_types",
            hint="显式声明允许的 LabelMe 形状列表，例如 [rectangle]（检测）或 [polygon]（语义分割）；"
            "不根据训练任务名推断解析",
        )
    shape_types = _parse_str_list(
        mapping["shape_types"], "source.labelme.shape_types", allow_empty=False
    )
    for shape in shape_types:
        if shape not in LABELME_SHAPE_TYPES:
            raise _err(
                f"source.labelme.shape_types 含不支持形状: {shape!r}",
                hint=f"v2 仅支持 {list(LABELME_SHAPE_TYPES)}：检测矩形、语义分割多边形；"
                "其它形状不解析也不静默当框/多边形",
            )
    image_data = mapping.get("image_data", "ignore")
    image_data = _require_str(image_data, "source.labelme.image_data")
    if image_data not in LABELME_IMAGE_DATA_MODES:
        raise _err(
            f"source.labelme.image_data 非法: {image_data!r}",
            hint=f"可选值: {list(LABELME_IMAGE_DATA_MODES)}",
        )
    pred_score_field = mapping.get("pred_score_field", "pred_score")
    pred_score_field = _require_str(pred_score_field, "source.labelme.pred_score_field")
    pred_score_min_raw = mapping.get("pred_score_min", None)
    pred_score_min: Optional[float] = None
    if pred_score_min_raw is not None:
        if isinstance(pred_score_min_raw, bool) or not isinstance(pred_score_min_raw, (int, float)):
            raise _err(
                "source.labelme.pred_score_min 必须是数字或 null",
                hint="例如 0.5；null 表示不过滤",
            )
        pred_score_min = float(pred_score_min_raw)
        if not 0.0 <= pred_score_min <= 1.0:
            raise _err(
                f"source.labelme.pred_score_min 必须在 [0, 1] 内: {pred_score_min!r}",
                hint="pred_score 是 [0, 1] 置信度；越界阈值会错误丢弃/保留伪标签",
            )
    image_size_check = mapping.get("image_size_check", "error")
    image_size_check = _require_str(image_size_check, "source.labelme.image_size_check")
    if image_size_check not in LABELME_IMAGE_SIZE_CHECK_MODES:
        raise _err(
            f"source.labelme.image_size_check 非法: {image_size_check!r}",
            hint=f"可选值: {list(LABELME_IMAGE_SIZE_CHECK_MODES)}；"
            "error=声明与图片实际尺寸不一致即拒绝，warn=汇总诊断，ignore=不校验",
        )
    ignore_labels = _parse_str_list(
        mapping.get("ignore_labels", ["__ignore__", "__background__"]),
        "source.labelme.ignore_labels",
    )
    void_labels = _parse_str_list(
        mapping.get("void_labels", ["__ignore__"]),
        "source.labelme.void_labels",
    )
    return LabelmeSpecV2(
        shape_types=shape_types,
        ignore_labels=ignore_labels,
        void_labels=void_labels,
        image_data=image_data,
        pred_score_field=pred_score_field,
        pred_score_min=pred_score_min,
        image_size_check=image_size_check,
    )


def _parse_source(raw: Any, base: Path, root: Path) -> SourceSpec:
    mapping = _require_mapping(raw, "source")
    source_format = _require_str(mapping.get("format"), "source.format")
    if source_format not in ("folder", "csv", "jsonl", "yolo", "labelme"):
        raise _err(
            f"source.format 不支持: {source_format!r}",
            hint="v2 支持 folder / csv / jsonl / yolo / labelme；"
            "COCO 等留给后续工作包，不静默降级",
        )
    layout = _require_str(mapping.get("layout"), "source.layout")
    relations = _optional_relations_path_raw(mapping)
    if relations is not None:
        resolve_spec_file(base, relations, "source.relations")

    if source_format == "folder":
        if layout not in ("per_class", "flat"):
            raise _err(
                f"source.layout 对 folder 不支持: {layout!r}",
                hint="folder 仅支持 per_class / flat",
            )
        _reject_unknown(
            mapping,
            {"format", "layout", "recursive", "image_ext", "relations"},
            "source",
        )
        recursive = _require_bool(mapping.get("recursive", True), "source.recursive")
        image_ext = _normalize_image_ext(mapping.get("image_ext"), "source.image_ext")
        return SourceSpec(
            format=source_format,
            layout=layout,
            recursive=recursive,
            image_ext=image_ext,
            relations=relations,
        )

    if source_format == "csv":
        if layout != "table":
            raise _err(
                f"source.layout 对 csv 不支持: {layout!r}",
                hint="csv 仅支持 layout: table",
            )
        _reject_unknown(mapping, {"format", "layout", "table", "relations"}, "source")
        table = _require_str(mapping.get("table"), "source.table")
        resolve_spec_file(base, table, "source.table")
        return SourceSpec(
            format=source_format,
            layout=layout,
            table=table,
            relations=relations,
        )

    if source_format == "jsonl":
        if layout != "manifest":
            raise _err(
                f"source.layout 对 jsonl 不支持: {layout!r}",
                hint="jsonl 仅支持 layout: manifest",
            )
        _reject_unknown(mapping, {"format", "layout", "manifest", "relations"}, "source")
        manifest = _require_str(mapping.get("manifest"), "source.manifest")
        resolve_spec_file(base, manifest, "source.manifest")
        return SourceSpec(
            format=source_format,
            layout=layout,
            manifest=manifest,
            relations=relations,
        )

    if source_format == "labelme":
        if layout != "labelme":
            raise _err(
                f"source.layout 对 labelme 不支持: {layout!r}",
                hint="labelme 仅支持 layout: labelme（图片与同名 .json 同目录）",
            )
        _reject_unknown(
            mapping,
            {"format", "layout", "recursive", "image_ext", "labelme", "relations"},
            "source",
        )
        if "labelme" not in mapping:
            raise _err(
                "source.labelme 缺少 labelme 解析选项",
                hint="显式给出 labelme: {shape_types: [rectangle|polygon], ...}；"
                "不从训练任务名推断形状解析",
            )
        labelme = _parse_labelme_options(mapping["labelme"])
        recursive = _require_bool(mapping.get("recursive", True), "source.recursive")
        image_ext = _normalize_image_ext(mapping.get("image_ext"), "source.image_ext")
        return SourceSpec(
            format=source_format,
            layout=layout,
            recursive=recursive,
            image_ext=image_ext,
            labelme=labelme,
            relations=relations,
        )

    if layout != "split_dirs":
        raise _err(
            f"source.layout 对 yolo 不支持: {layout!r}",
            hint="yolo 仅支持 layout: split_dirs（images/labels 下按 train/val/test 分目录）",
        )
    _reject_unknown(
        mapping,
        {
            "format",
            "layout",
            "images",
            "labels",
            "class_map",
            "image_ext",
            "relations",
        },
        "source",
    )
    images = _require_str(mapping.get("images", "images"), "source.images")
    labels = _require_str(mapping.get("labels", "labels"), "source.labels")
    resolve_root_subpath(root, images, "source.images")
    resolve_root_subpath(root, labels, "source.labels")
    class_map_raw = mapping.get("class_map")
    if not isinstance(class_map_raw, Mapping) or not class_map_raw:
        raise _err(
            "yolo 来源必须显式声明非空 source.class_map",
            hint="稀疏类别映射必须显式给出源 class id -> 类别名；不推断类别名或授权",
        )
    class_map: dict[int, str] = {}
    for raw_id, raw_name in class_map_raw.items():
        if isinstance(raw_id, bool):
            raise _err("source.class_map 的源 class id 不能是布尔值")
        try:
            class_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise _err(f"source.class_map 的源 class id 非法: {raw_id!r}") from exc
        if isinstance(raw_id, str) and str(class_id) != raw_id.strip():
            raise _err(f"source.class_map 的源 class id 非法: {raw_id!r}")
        if class_id < 0:
            raise _err(f"source.class_map 的源 class id 不能为负: {class_id}")
        name = _require_str(raw_name, f"source.class_map[{raw_id!r}]")
        if class_id in class_map:
            raise _err(f"source.class_map 归一化后类别 id 重复: {class_id}")
        class_map[class_id] = name
    image_ext = _normalize_image_ext(mapping.get("image_ext"), "source.image_ext")
    return SourceSpec(
        format=source_format,
        layout=layout,
        image_ext=image_ext,
        images=images,
        labels=labels,
        class_map=dict(sorted(class_map.items())),
        relations=relations,
    )


def _parse_grouping(
    mapping: Mapping[str, Any],
    *,
    where: str,
    fields: Mapping[str, FieldSpec],
    native_meta_keys: frozenset[str] = frozenset(),
) -> tuple[Optional[str], Optional[str]]:
    """Validate v1-compatible ``group_by`` / ``group_regex`` options."""
    group_by = mapping.get("group_by")
    if group_by is not None:
        group_by = _require_str(group_by, f"{where}.group_by")
        if group_by not in SPLIT_GROUP_BY_MODES:
            raise _err(
                f"{where}.group_by 非法: {group_by!r}",
                hint=f"可选值: None 或 {list(SPLIT_GROUP_BY_MODES)}",
            )
    group_regex = mapping.get("group_regex")
    if group_regex is None:
        if group_by == "meta":
            raise _err(
                f"{where}.group_by=meta 时必须同时配置 group_regex（属性字段名）",
                hint="例如 group_regex: session_id；字段需在顶层 fields 声明",
            )
        return group_by, None
    if not isinstance(group_regex, str) or not group_regex.strip():
        raise _err(
            f"{where}.group_regex 必须是非空字符串: {group_regex!r}",
            hint="filename/dir 写正则（取首个捕获组），meta 写 fields 中的字段名",
        )
    if group_by is None:
        raise _err(
            f"{where} 配置了 group_regex 但没有 group_by",
            hint="同时配置 group_by: dir / filename / meta，或删除 group_regex",
        )
    if group_by == "meta":
        if group_regex not in fields and group_regex not in native_meta_keys:
            raise _err(
                f"{where}.group_regex={group_regex!r} 既不是源原生元数据字段"
                f"（{sorted(native_meta_keys)}），也未在顶层 fields 声明",
                hint="group_by=meta 优先使用源原生 SampleRef.meta 等价字段"
                "（folder: class_name；LabelMe: 诊断键）；用户自定义字段需在 fields 声明",
            )
        return group_by, group_regex
    try:
        re.compile(group_regex)
    except re.error as exc:
        raise _err(
            f"{where}.group_regex 不是合法正则: {group_regex!r}（{exc}）",
            hint="例如 filename 模式可用 ^(\\d{4}-\\d{2}-\\d{2}_\\d{2}-\\d{2})",
        ) from exc
    return group_by, group_regex


def _normalize_dir_map_value(value: Any, name: str) -> str:
    """Normalize one ``dir_map`` relative directory; reject absolute/escape."""
    text = _require_str(value, f"splits.dir_map[{name!r}]").strip().replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise _err(
            f"splits.dir_map[{name!r}] 必须是相对目录: {value!r}",
            hint="dir_map 相对 root（多任务时相对 task.path），不能写绝对路径",
        )
    normalized = posixpath.normpath(text)
    if normalized == ".":
        return ""
    if normalized == ".." or normalized.startswith("../"):
        raise _err(
            f"splits.dir_map[{name!r}] 逃逸出 root: {value!r}",
            hint="只允许 root/task 目录下的相对目录；不接受 ..",
        )
    return normalized


def _native_meta_keys(source: SourceSpec) -> frozenset[str]:
    """Source-native meta keys usable by ``group_by=meta`` (v1 parity)."""
    if source.format == "folder" and source.layout == "per_class":
        return FOLDER_NATIVE_META_KEYS
    if source.format == "labelme":
        return LABELME_NATIVE_META_KEYS
    return frozenset()


def _parse_split_config(
    raw: Any,
    base: Path,
    source: SourceSpec,
    *,
    fields: Mapping[str, FieldSpec],
    default_stratify: str,
) -> Optional[SplitSpecV2]:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "splits")
    split_type = _require_str(mapping.get("type"), "splits.type")
    if split_type not in ("source", "manifest", "group_ratio"):
        raise _err(
            f"splits.type 不支持: {split_type!r}",
            hint="v2 支持 source / manifest / group_ratio",
        )
    if "media_hash" in mapping:
        media_hash = _require_bool(mapping["media_hash"], "splits.media_hash")
    else:
        media_hash = False
    native_meta_keys = _native_meta_keys(source)
    if split_type == "source":
        _reject_unknown(
            mapping,
            {"type", "media_hash", "dir_map", "group_by", "group_regex"},
            "splits",
        )
        group_by, group_regex = _parse_grouping(
            mapping, where="splits", fields=fields, native_meta_keys=native_meta_keys
        )
        dir_map_raw = mapping.get("dir_map")
        dir_map: Optional[dict[str, str]] = None
        if dir_map_raw is not None:
            if source.format == "yolo" and source.layout == "split_dirs":
                raise _err(
                    "splits.dir_map 不能与 yolo split_dirs 原生分区同时使用",
                    hint="YOLO 的 train/val/test 目录已是来源分区；二选一，不合并猜测",
                )
            dir_map_mapping = _require_mapping(dir_map_raw, "splits.dir_map")
            if not dir_map_mapping:
                raise _err(
                    "splits.dir_map 不能为空",
                    hint="例如 dir_map: {train: train_data/train, val: train_data/val}",
                )
            unknown = [name for name in dir_map_mapping if name not in SPLIT_NAMES]
            if unknown:
                raise _err(
                    f"splits.dir_map 含非法切分名: {unknown}",
                    hint=f"只允许 {list(SPLIT_NAMES)}",
                )
            if "train" not in dir_map_mapping:
                raise _err(
                    "splits.dir_map 缺少 train",
                    hint="来源目录划分必须包含 train 目录",
                )
            dir_map = {
                name: _normalize_dir_map_value(dir_map_mapping[name], name)
                for name in SPLIT_NAMES
                if name in dir_map_mapping
            }
        elif not (source.format == "yolo" and source.layout == "split_dirs"):
            raise _err(
                "splits.type=source 需要 dir_map 或来源原生分区",
                hint="folder/labelme/csv/jsonl 用 splits.dir_map 显式声明目录划分；"
                "yolo split_dirs 自带分区",
            )
        return SplitSpecV2(
            type=split_type,
            media_hash=media_hash,
            group_by=group_by,
            group_regex=group_regex,
            dir_map=dir_map,
        )
    if split_type == "manifest":
        _reject_unknown(mapping, {"type", "path", "group_by", "group_regex"}, "splits")
        path = _require_str(mapping.get("path"), "splits.path")
        resolve_spec_file(base, path, "splits.path")
        group_by, group_regex = _parse_grouping(
            mapping, where="splits", fields=fields, native_meta_keys=native_meta_keys
        )
        return SplitSpecV2(
            type=split_type,
            path=path,
            group_by=group_by,
            group_regex=group_regex,
        )
    _reject_unknown(
        mapping,
        {"type", "ratios", "seed", "media_hash", "stratify", "group_by", "group_regex"},
        "splits",
    )
    ratios_raw = _require_mapping(mapping.get("ratios"), "splits.ratios")
    ratios: dict[str, float] = {}
    for name, value in ratios_raw.items():
        if name not in SPLIT_NAMES:
            raise _err(
                f"splits.ratios 含非法分区名: {name!r}",
                hint=f"仅允许 {list(SPLIT_NAMES)}",
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _err(f"splits.ratios[{name!r}] 必须是数字")
        ratio = float(value)
        if not math.isfinite(ratio) or ratio <= 0 or ratio > 1:
            raise _err(
                f"splits.ratios[{name!r}] 必须在 (0, 1] 内: {value!r}",
                hint="比率必须为正且总和为 1；不生成空正例分区",
            )
        ratios[name] = ratio
    if not ratios:
        raise _err("splits.ratios 不能为空")
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-6):
        raise _err(
            f"splits.ratios 总和必须为 1，实际为 {total}",
            hint="修正比率；group_ratio 不做隐式归一化",
        )
    seed_raw = mapping.get("seed", 42)
    seed = _require_int(seed_raw, "splits.seed")
    stratify_raw = mapping.get("stratify")
    if stratify_raw is None:
        stratify = default_stratify
    else:
        stratify = _require_str(stratify_raw, "splits.stratify")
        if stratify not in ("class", "none"):
            raise _err(
                f"splits.stratify 非法: {stratify!r}",
                hint="可选值: class / none；不写默认按分类/多任务=class、检测/分割=别的语义=none",
            )
    group_by, group_regex = _parse_grouping(
        mapping, where="splits", fields=fields, native_meta_keys=native_meta_keys
    )
    return SplitSpecV2(
        type=split_type,
        media_hash=media_hash,
        ratios=dict(sorted(ratios.items())),
        seed=seed,
        stratify=stratify,
        group_by=group_by,
        group_regex=group_regex,
    )


def _parse_protocol(
    raw: Any,
    base: Path,
    source: SourceSpec,
    splits: Optional[SplitSpecV2],
    annotations: tuple[str, ...],
    relation_types: tuple[str, ...],
    identities: Optional[IdentitySpec],
) -> Optional[RetrievalSpec]:
    if raw is None:
        return None
    mapping = _require_mapping(raw, "protocols")
    _reject_unknown(mapping, {"retrieval"}, "protocols")
    if "retrieval" not in mapping:
        return None
    retrieval = _require_mapping(mapping["retrieval"], "protocols.retrieval")
    allowed = {
        "query",
        "gallery",
        "positive_rule",
        "exclude_self",
        "eval_split",
        "no_positive",
        "pair_relations",
    }
    _reject_unknown(retrieval, allowed, "protocols.retrieval")
    query = _require_str(retrieval.get("query"), "protocols.retrieval.query")
    gallery = _require_str(retrieval.get("gallery"), "protocols.retrieval.gallery")
    resolve_spec_file(base, query, "protocols.retrieval.query")
    resolve_spec_file(base, gallery, "protocols.retrieval.gallery")
    positive_rule = _require_str(
        retrieval.get("positive_rule"), "protocols.retrieval.positive_rule"
    )
    if positive_rule != "same_identity":
        raise _err(
            f"protocols.retrieval.positive_rule 不支持: {positive_rule!r}",
            hint="v2仅支持显式 positive_rule: same_identity",
        )
    exclude_self = _require_bool(retrieval.get("exclude_self"), "protocols.retrieval.exclude_self")
    eval_split = _require_str(retrieval.get("eval_split"), "protocols.retrieval.eval_split")
    if eval_split not in SPLIT_NAMES:
        raise _err(
            f"protocols.retrieval.eval_split 非法: {eval_split!r}",
            hint=f"仅允许 {list(SPLIT_NAMES)}",
        )
    no_positive = _require_str(retrieval.get("no_positive"), "protocols.retrieval.no_positive")
    if no_positive != "report":
        raise _err(
            f"protocols.retrieval.no_positive 不支持: {no_positive!r}",
            hint="v2仅支持显式 no_positive: report；不得静默改变查询分母",
        )
    pair_relations = _require_bool(
        retrieval.get("pair_relations", False), "protocols.retrieval.pair_relations"
    )
    if "identity" not in annotations:
        raise _err(
            "protocols.retrieval 需要 semantics.annotations 含 identity",
            hint="positive_rule: same_identity 需要显式身份语义与身份命名空间",
        )
    if identities is None:
        raise _err(
            "protocols.retrieval 需要顶层 identities.namespace",
            hint="身份以命名空间与 ID 标识，不能与类别 ID 混用",
        )
    if splits is None:
        raise _err(
            "protocols.retrieval 需要 splits",
            hint="eval_split 必须来自显式切分；不按文件顺序猜测评价分区",
        )
    if splits.type == "group_ratio" and eval_split not in splits.ratios:
        raise _err(
            f"protocols.retrieval.eval_split={eval_split!r} 未出现在 splits.ratios",
            hint="评价分区必须是切分生成的分区之一",
        )
    if pair_relations:
        if source.relations is None:
            raise _err(
                "protocols.retrieval.pair_relations=true 需要 source.relations 清单",
                hint="三态关系修正必须显式声明关系文件；缺省只按 same_identity 规则",
            )
        if not relation_types:
            raise _err(
                "protocols.retrieval.pair_relations=true 需要 semantics.relations",
                hint=f"声明使用到的关系类型（{list(SUPPORTED_RELATIONS)}）",
            )
    return RetrievalSpec(
        query=query,
        gallery=gallery,
        positive_rule=positive_rule,
        exclude_self=exclude_self,
        eval_split=eval_split,
        no_positive=no_positive,
        pair_relations=pair_relations,
    )


def _validate_cross_fields(
    source: SourceSpec,
    classes: tuple[str, ...],
    tasks: tuple[TaskSpecV2, ...],
    identities: Optional[IdentitySpec],
    annotations: tuple[str, ...],
    relation_types: tuple[str, ...],
) -> None:
    if identities is not None and "identity" not in annotations:
        raise _err(
            "identities.namespace 已声明但 semantics.annotations 未含 identity",
            hint="身份字段需显式声明；不要在未声明时静默忽略",
        )
    if tasks and classes:
        raise _err(
            "tasks 与顶层 classes 互斥",
            hint="多任务分类的类别表写在 tasks[*].classes；删除顶层 classes",
        )
    if tasks:
        if "class" not in annotations:
            raise _err(
                "tasks 需要 semantics.annotations 含 class",
                hint="多任务按任务内类别表映射记录级 label",
            )
        if "box" in annotations or "polygon" in annotations:
            raise _err(
                "tasks 不能与 box/polygon 标注同时声明",
                hint="路由式多任务分类仅支持记录级 class；检测/分割任务族不在 A 等价范围",
            )
        if source.format == "labelme" or source.format == "yolo":
            raise _err(
                f"source.format={source.format} 不能提供路由任务字段",
                hint="多任务 tasks 仅支持 folder / csv / jsonl 来源",
            )
        if source.format == "folder" and source.layout != "per_class":
            raise _err(
                "folder tasks 需要 layout: per_class",
                hint="多任务按 <task.path>/<class>/*.jpg 路由；flat 不携带类别与任务",
            )
    if "class" in annotations and not classes and not tasks:
        raise _err(
            "semantics.annotations 声明了 class 但 classes 为空",
            hint="有序 classes 决定训练标签 ID；多任务请改用 tasks",
        )
    if "box" in annotations and not classes:
        raise _err(
            "semantics.annotations 声明了 box 但 classes 为空",
            hint="框标注的 class 必须映射到有序 classes 的标签 ID",
        )
    if "polygon" in annotations and not classes:
        raise _err(
            "semantics.annotations 声明了 polygon 但 classes 为空",
            hint="语义分割需要有序 classes，且 classes[0] 必须是 __background__",
        )
    if "polygon" in annotations and classes and classes[0] != SEGMENTATION_BACKGROUND_CLASS:
        raise _err(
            f"polygon 语义分割的 classes[0] 必须是 {SEGMENTATION_BACKGROUND_CLASS!r}",
            hint="栅格化背景固定填 0；把 __background__ 放在首位，顺序即 label id",
        )
    if source.format in ("folder", "yolo", "labelme") and "identity" in annotations:
        raise _err(
            f"source.format={source.format} 的来源适配器不能提供 identity",
            hint="身份来自 CSV/JSONL 显式字段；folder/YOLO/LabelMe 不推断身份，" "类目录不等于身份",
        )
    if source.format in ("folder", "csv") and "box" in annotations:
        raise _err(
            f"source.format={source.format} 的来源适配器不能提供 box 标注",
            hint="box 来自 YOLO/JSONL/LabelMe 矩形；不把其他来源猜成框",
        )
    if source.format in ("folder", "csv", "yolo") and "polygon" in annotations:
        raise _err(
            f"source.format={source.format} 的适配器不能提供 polygon 标注",
            hint="语义多边形来自 LabelMe 或标准化后的 JSONL；不把其他来源猜成多边形",
        )
    if source.format == "labelme":
        assert source.labelme is not None
        if "class" in annotations:
            raise _err(
                "labelme 来源不支持记录级 class 语义",
                hint="LabelMe 类别来自每个形状的 label；检测用 box、语义分割用 polygon",
            )
        shape_targets = {"rectangle": "box", "polygon": "polygon"}
        for shape in source.labelme.shape_types:
            target = shape_targets[shape]
            if target not in annotations:
                raise _err(
                    f"source.labelme.shape_types 含 {shape!r} 但 semantics.annotations 未声明 {target}",
                    hint="shape_types 必须与样本语义相容，不靠训练任务名决定解析",
                )
        for target, shape in (("box", "rectangle"), ("polygon", "polygon")):
            if target in annotations and shape not in source.labelme.shape_types:
                raise _err(
                    f"semantics.annotations 声明了 {target} 但 source.labelme.shape_types 未包含 {shape!r}",
                    hint="显式列出允许的 LabelMe 形状：[rectangle]（检测）或 [polygon]（语义分割）",
                )
        if "polygon" not in annotations and source.labelme.void_labels != ("__ignore__",):
            raise _err(
                "source.labelme.void_labels 仅对 polygon（语义分割）生效",
                hint="检测不使用 void 栅格化；删除自定义 void_labels 或改用 polygon 语义",
            )
    if source.format == "folder":
        if source.layout == "per_class":
            if not classes and not tasks:
                raise _err(
                    "folder per_class 需要非空 classes",
                    hint="per_class 按 classes 中的类别目录归属；类序即标签 ID",
                )
            if "class" not in annotations:
                raise _err(
                    "folder per_class 推断类别，需要 semantics.annotations 含 class",
                )
        else:
            if "class" in annotations:
                raise _err(
                    "folder flat 不推断类别，semantics.annotations 不能声明 class",
                    hint="需要类别请使用 per_class，或在 CSV/JSONL 显式提供类别",
                )
    if source.format == "yolo":
        if "box" not in annotations:
            raise _err(
                "yolo 来源需要 semantics.annotations 含 box",
                hint="YOLO 5 列检测标签只在 box 语义下适配；不把多边形/分割标签当框",
            )
        if not source.class_map:
            raise _err("yolo 来源缺少显式 class_map")
        unknown = sorted({name for name in source.class_map.values() if name not in classes})
        if unknown:
            raise _err(
                f"source.class_map 含不在顶层 classes 的类别: {unknown}",
                hint="先确定有序 classes，再显式映射源 class id 到其中类别名",
            )
    if source.format == "jsonl" and "box" in annotations and not classes:
        raise _err("JSONL box 标注需要 classes")
    if relation_types and source.relations is None:
        raise _err(
            "semantics.relations 已声明但 source.relations 未给出清单",
            hint="三态关系来自独立清单；不要把关系嵌入记录或静默忽略",
        )


def load_v2_spec(path: str | os.PathLike[str]) -> V2DatasetSpec:
    """Load and validate a strict ``version: 2`` DVX spec.

    Args:
        path: Spec file path.  Only v2 specs are accepted; v1 files are
            rejected without reading them through the v1 loader.

    Returns:
        Validated :class:`V2DatasetSpec` with resolved root/spec paths.

    Raises:
        DatasetSpecError: Any version/schema/path violation, with a hint.
    """
    try:
        spec_path = Path(os.fspath(path)).expanduser().resolve()
    except (TypeError, OSError, ValueError) as exc:
        raise _err(f"v2 spec 路径非法: {path!r}") from exc
    if not spec_path.is_file():
        raise _err(
            f"v2 spec 文件不存在或不是文件: {spec_path}",
            hint="提供 v2 规格文件；v1 文件在本唯一入口拒读，不能双读",
        )
    try:
        raw = load_yaml_strict(spec_path.read_text(encoding="utf-8"), source=str(spec_path))
    except DuplicateKeyError as exc:
        raise _err(
            f"v2 spec 重复映射键: {describe_duplicate(exc)}",
            hint="YAML/JSON 映射键（含嵌套）只能出现一次；"
            "v2 严格拒绝歧义输入，保留 v1/non-DVX 原解析路径",
        ) from None
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise _err(
            f"无法解析 v2 spec: {spec_path}: {exc}",
            hint="检查 UTF-8 编码与 YAML 语法",
        ) from exc
    mapping = _require_mapping(raw, "spec")

    if "version" not in mapping:
        raise _err(
            f"v2 spec 缺少 version: {spec_path}",
            hint="唯一支持 version: 2；缺版本/旧版/混合旧键一律拒绝",
        )
    version = mapping["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 2:
        if version == 1:
            raise _err(
                f"仅支持 version: 2，拒绝旧版 version: 1: {spec_path}",
                hint="旧 v1 规格不双读、不降级、不迁移；唯一 v2 入口直接拒读旧格式",
            )
        raise _err(
            f"v2 spec 的 version 必须是整数 2，实际为 {version!r}: {spec_path}",
            hint="唯一支持 version: 2",
        )

    legacy = sorted(key for key in mapping if key in _V1_KEYS)
    if legacy:
        raise _err(
            f"v2 spec 混入 v1/旧键: {legacy}: {spec_path}",
            hint=_V2_ONLY_V1_HINT,
        )
    unsupported = sorted(key for key in mapping if key in _UNSUPPORTED_V2_KEYS)
    if unsupported:
        raise _err(
            f"v2 spec 使用v2尚未实现的键: {unsupported}: {spec_path}",
            hint="不在本期静默忽略；按已批准字段显式声明",
        )
    _reject_unknown(mapping, _V2_TOP_KEYS, "spec")

    for required in ("name", "root", "source", "media", "semantics"):
        if required not in mapping:
            raise _err(
                f"v2 spec 缺少必填字段 {required!r}: {spec_path}",
                hint="顶层字段: version/name/root/source/media/semantics；"
                "classes/identities/fields/splits/protocols/provenance 可选",
            )
    name = _require_str(mapping["name"], "name")
    root_raw = _require_str(mapping["root"], "root")
    root_candidate = Path(root_raw)
    if root_candidate.is_absolute() or os.path.isabs(root_raw):
        raise _err(
            f"root 必须是相对规格目录的路径: {root_raw!r}",
            hint="root 相对规格目录解析；媒体 URI 再相对 root 解析且不得逃逸",
        )
    base_dir = spec_path.parent
    root_path = (base_dir / root_candidate).resolve()
    if not root_path.is_dir():
        raise _err(
            f"root 不存在或不是目录: {root_raw!r}（解析为 {root_path}）",
            hint="root 相对规格目录；参考转换可指向源媒体 root，复制转换写到独立目录",
        )

    media = _require_mapping(mapping["media"], "media")
    _reject_unknown(media, {"type"}, "media")
    media_type = _require_str(media.get("type"), "media.type")
    if media_type != "image":
        raise _err(
            f"media.type v2仅支持 image，实际为 {media_type!r}: {spec_path}",
            hint="视频/文本/多模态不在当前 S1-D 范围",
        )

    annotations, relation_types, ignore_index = _parse_semantics(mapping["semantics"])
    classes = _parse_classes(mapping.get("classes"))
    tasks = _parse_tasks(mapping.get("tasks"), root_path)
    identities = _parse_identities(mapping.get("identities"))
    fields = _parse_fields(mapping.get("fields"))
    source = _parse_source(mapping["source"], base_dir, root_path)
    _validate_cross_fields(source, classes, tasks, identities, annotations, relation_types)
    data_type = infer_data_type(annotations, tasks)
    default_stratify = (
        "class" if data_type in ("classification", "multi_task_classification") else "none"
    )
    splits = _parse_split_config(
        mapping.get("splits"),
        base_dir,
        source,
        fields=fields,
        default_stratify=default_stratify,
    )
    retrieval = _parse_protocol(
        mapping.get("protocols"),
        base_dir,
        source,
        splits,
        annotations,
        relation_types,
        identities,
    )
    provenance_raw = mapping.get("provenance", {})
    if provenance_raw is None:
        provenance_raw = {}
    provenance = _require_mapping(provenance_raw, "provenance")
    return V2DatasetSpec(
        spec_path=spec_path,
        base_dir=base_dir,
        name=name,
        root=root_raw,
        root_path=root_path,
        source=source,
        media_type=media_type,
        annotations=annotations,
        relation_types=relation_types,
        classes=classes,
        tasks=tasks,
        identities=identities,
        fields=fields,
        splits=splits,
        retrieval=retrieval,
        provenance=dict(provenance),
        ignore_index=ignore_index,
    )
