# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的只读来源适配（folder/csv/jsonl/yolo）与三态关系清单。
"""Read-only source adapters for the v2 core.

Supported sources: folder (per_class/flat), minimal CSV, JSONL manifest and
YOLO 5-column detection (split_dirs + explicit sparse class_map).  Every
adapter reads media and labels without writing to the source tree; media
content is hashed with :mod:`hashlib` for separate provenance.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from dvisionix.data.parsers.folder import (
    check_stem_conflicts,
    iter_dirs,
    list_image_names,
    rel_path_posix,
)
from dvisionix.data.parsers.labelme import (
    _read_image_size,
    _read_labelme,
    _verify_image_size,
)
from dvisionix.data.spec.classes import ClassTable
from dvisionix.errors import AnnotationError, DatasetSpecError

from .diagnostics import Diagnostic
from .records import (
    _ALLOWED_RECORD_KEYS,
    BoxAnnotation,
    CanonicalRecord,
    MediaRef,
    PairRelation,
    PolygonAnnotation,
    normalize_attributes,
    parse_annotations,
    parse_class,
    parse_groups,
    parse_identity,
    validate_records,
)
from .schema import (
    SPLIT_NAMES,
    SUPPORTED_RELATIONS,
    V2DatasetSpec,
    resolve_media_path,
    resolve_root_subpath,
    resolve_spec_file,
)
from .strict import DuplicateKeyError, describe_duplicate, load_json_line_strict

__all__ = ["SourceData", "adapt_source"]


@dataclass(frozen=True)
class SourceData:
    """Source adaptation result (in-memory, read-only)."""

    records: tuple[CanonicalRecord, ...]
    media_hashes: Mapping[str, str]
    relations: tuple[PairRelation, ...]
    source_splits: Optional[Mapping[str, tuple[str, ...]]]
    warnings: tuple[Diagnostic, ...]
    report: Mapping[str, Any]
    #: Per-sample source-native metadata mirroring v1 ``SampleRef.meta``
    #: (folder: class_name; LabelMe: parse diagnostics).  It is not part of
    #: canonical records or the source fingerprint; it feeds group_by=meta
    #: and the read-only ``refs`` projection.
    native_meta: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _ann(message: str, hint: Optional[str] = None) -> AnnotationError:
    return AnnotationError(message, hint=hint)


def _spec_err(message: str, hint: Optional[str] = None) -> DatasetSpecError:
    return DatasetSpecError(message, hint=hint)


def _read_media(
    spec: V2DatasetSpec,
    uri: str,
    *,
    context: str,
    declared_width: Any = None,
    declared_height: Any = None,
) -> tuple[MediaRef, str]:
    """Hash and inspect an image referenced by a canonical media URI."""
    path = resolve_media_path(spec.root_path, uri, field_name="media.uri")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise _ann(f"{context}: 无法读取媒体 {path}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception as exc:  # Pillow raises several decoder-specific errors
        raise _ann(
            f"{context}: 无法解析图像 {path}: {exc}",
            hint="v2要求可读取的图像媒体；损坏/非图像文件不得静默跳过",
        ) from exc
    if declared_width is not None:
        if (
            isinstance(declared_width, bool)
            or not isinstance(declared_width, int)
            or declared_width <= 0
        ):
            raise _ann(f"{context}: media.width 必须是正整数，实际为 {declared_width!r}")
        if declared_width != width:
            raise _ann(f"{context}: media.width={declared_width} 与实际图像宽度 {width} 不一致")
    if declared_height is not None:
        if (
            isinstance(declared_height, bool)
            or not isinstance(declared_height, int)
            or declared_height <= 0
        ):
            raise _ann(f"{context}: media.height 必须是正整数，实际为 {declared_height!r}")
        if declared_height != height:
            raise _ann(f"{context}: media.height={declared_height} 与实际图像高度 {height} 不一致")
    return MediaRef(uri=uri, width=width, height=height), digest


def _walk_files(
    base: Path,
    *,
    recursive: bool,
    image_ext: Sequence[str],
    one_level_children: bool = False,
):
    """Yield image files under base in deterministic order, counting skips.

    Returns ``(files, skipped_hidden, skipped_non_image)`` where files are
    ``(relative_posix_path, absolute_path)`` pairs.
    """
    files: list[tuple[str, Path]] = []
    skipped_hidden = 0
    skipped_non_image = 0
    if recursive:
        for current_dir, dir_names, file_names in os.walk(base, followlinks=False):
            dir_names[:] = sorted(name for name in dir_names if not name.startswith("."))
            current = Path(current_dir)
            for file_name in sorted(file_names):
                if file_name.startswith("."):
                    skipped_hidden += 1
                    continue
                candidate = current / file_name
                rel = candidate.relative_to(base).as_posix()
                if candidate.suffix.lower() in image_ext:
                    files.append((rel, candidate))
                else:
                    skipped_non_image += 1
    else:
        scan_dirs = [base]
        if one_level_children:
            # v1 folder_per_class semantics: recursive=False still scans the
            # class directories directly under the base (one level only).
            for entry in sorted(base.iterdir(), key=lambda item: item.name):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    scan_dirs.append(entry)
        for directory in scan_dirs:
            for candidate in sorted(directory.iterdir(), key=lambda item: item.name):
                if candidate.name.startswith("."):
                    skipped_hidden += 1
                    continue
                if candidate.is_dir():
                    continue
                rel = candidate.relative_to(base).as_posix()
                if candidate.suffix.lower() in image_ext:
                    files.append((rel, candidate))
                else:
                    skipped_non_image += 1
    files.sort(key=lambda item: item[0])
    return files, skipped_hidden, skipped_non_image


def _walk_root_loose(
    root: Path,
    task_bases: Sequence[Path],
    *,
    recursive: bool,
    image_ext: Sequence[str],
) -> list[str]:
    """Return root-relative image paths outside every declared task path.

    These files were ignored by the legacy multi-task folder scanner (which
    only scans each ``task.path``).  v2 keeps that behaviour and counts them as
    a visible source-level KPI instead of failing the whole dataset.
    """
    task_resolved = [base.resolve() for base in task_bases]
    extensions = {extension.lower() for extension in image_ext}

    def under_task(path: Path) -> bool:
        resolved = path.resolve()
        return any(resolved == base or base in resolved.parents for base in task_resolved)

    loose: list[str] = []
    if recursive:
        for dirpath, dir_names, file_names in os.walk(root, followlinks=False):
            current = Path(dirpath)
            kept_dirs: list[str] = []
            for name in sorted(dir_names):
                if name.startswith("."):
                    continue
                candidate = current / name
                if under_task(candidate):
                    continue
                kept_dirs.append(name)
            dir_names[:] = kept_dirs
            for name in sorted(file_names):
                if name.startswith("."):
                    continue
                candidate = current / name
                if candidate.suffix.lower() not in extensions:
                    continue
                if under_task(candidate):
                    continue
                loose.append(candidate.relative_to(root).as_posix())
    else:
        for name in sorted(os.listdir(root)):
            if name.startswith("."):
                continue
            candidate = root / name
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in extensions:
                continue
            if under_task(candidate):
                continue
            loose.append(name)
    return sorted(loose)


def _adapt_folder_tasks(spec: V2DatasetSpec) -> SourceData:
    """Route folder images through ``tasks[*].path`` and per-task class tables."""
    assert spec.tasks
    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    class_counts: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    native_meta: dict[str, dict[str, Any]] = {}
    skipped_hidden = 0
    skipped_non_image = 0
    image_files = 0
    root_loose: set[str] = set()
    unclassified: set[str] = set()
    unclassified_by_task: dict[str, int] = {task.name: 0 for task in spec.tasks}
    task_bases: list[Path] = []
    for task in spec.tasks:
        base = resolve_root_subpath(spec.root_path, task.path, f"tasks[{task.name}].path")
        task_bases.append(base)
        if not base.is_dir():
            raise _ann(
                f"任务类别根目录不存在或不是目录: {base}",
                hint=f"tasks[{task.name!r}].path 相对 root，按 <task.path>/<class>/*.<ext> 布局；"
                "请检查任务目录与类别目录",
            )
        class_index = {name: index for index, name in enumerate(task.classes)}
        files, hidden, non_image = _walk_files(
            base,
            recursive=spec.source.recursive,
            image_ext=spec.source.image_ext,
            one_level_children=True,
        )
        skipped_hidden += hidden
        skipped_non_image += non_image
        image_files += len(files)
        for rel, absolute in files:
            context = f"task {task.name} media {absolute}"
            relative = Path(rel)
            class_id: Optional[int] = None
            for parent in relative.parents:
                if parent == Path("."):
                    continue
                if parent.name in class_index:
                    class_id = class_index[parent.name]
                    break
            if class_id is None:
                # v1 folder semantics: images not inside a declared class
                # directory are ignored (not a failure); keep them visible as
                # source-level KPI/diagnostics without dropping valid samples.
                unclassified.add(posixpath.normpath(posixpath.join(task.path, rel)))
                unclassified_by_task[task.name] += 1
                continue
            media_uri = posixpath.normpath(posixpath.join(task.path, rel))
            sample_id = media_uri.rsplit(".", 1)[0]
            if sample_id in seen_ids:
                raise _ann(
                    f"重复 sample_id={sample_id!r}: {seen_ids[sample_id]} 与 {media_uri}",
                    hint="任务目录重叠或同一 stem 多扩展名会重复样本；任务路径不得覆盖同一文件",
                )
            seen_ids[sample_id] = media_uri
            media, digest = _read_media(spec, media_uri, context=context)
            hashes[sample_id] = digest
            class_name = task.classes[class_id]
            key = f"{task.name}:{class_name}"
            class_counts[key] = class_counts.get(key, 0) + 1
            task_counts[task.name] = task_counts.get(task.name, 0) + 1
            native_meta[sample_id] = {"class_name": class_name}
            records.append(
                CanonicalRecord(
                    sample_id=sample_id,
                    media=media,
                    task=task.name,
                    class_id=class_id,
                )
            )
    loose_files = _walk_root_loose(
        spec.root_path,
        task_bases,
        recursive=spec.source.recursive,
        image_ext=spec.source.image_ext,
    )
    root_loose.update(loose_files)
    image_files += len(root_loose)
    warnings: list[Diagnostic] = []
    if root_loose:
        preview = ", ".join(sorted(root_loose)[:10])
        suffix = "；其余省略" if len(root_loose) > 10 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="folder_root_loose_images",
                message=f"{len(root_loose)} 张图片位于 root 顶层或任务目录之外，"
                f"已按 folder_per_class 语义忽略（示例：{preview}{suffix}）",
                path=str(spec.root_path),
            )
        )
    if unclassified:
        preview = ", ".join(sorted(unclassified)[:10])
        suffix = "；其余省略" if len(unclassified) > 10 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="folder_unclassified_images",
                message=f"{len(unclassified)} 张图片不在任务声明类别目录下，"
                f"已按 folder_per_class 语义忽略（示例：{preview}{suffix}）",
                path=str(spec.root_path),
            )
        )
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits=None,
        warnings=tuple(warnings),
        report={
            "format": "folder",
            "layout": spec.source.layout,
            "parameters": {
                "recursive": spec.source.recursive,
                "image_ext": list(spec.source.image_ext),
                "tasks": [task.to_report_dict() for task in spec.tasks],
            },
            "counts": {
                "samples": len(records),
                "image_files": image_files,
                "skipped_hidden_entries": skipped_hidden,
                "skipped_non_image_files": skipped_non_image,
                "class_counts": dict(sorted(class_counts.items())),
                "task_counts": dict(sorted(task_counts.items())),
                "skipped_root_loose_images": len(root_loose),
                "skipped_unclassified_images": len(unclassified),
                "skipped_unclassified_images_by_task": {
                    name: unclassified_by_task[name] for name in sorted(unclassified_by_task)
                },
            },
        },
        native_meta=native_meta,
    )


def _adapt_folder(spec: V2DatasetSpec) -> SourceData:
    if spec.tasks:
        return _adapt_folder_tasks(spec)
    return _adapt_folder_single(spec)


def _adapt_folder_single(spec: V2DatasetSpec) -> SourceData:
    classes = spec.classes
    class_index = {name: index for index, name in enumerate(classes)}
    files, hidden, non_image = _walk_files(
        spec.root_path,
        recursive=spec.source.recursive,
        image_ext=spec.source.image_ext,
        one_level_children=spec.source.layout == "per_class",
    )
    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    class_counts: dict[str, int] = {}
    seen_ids: dict[str, str] = {}
    native_meta: dict[str, dict[str, Any]] = {}
    root_loose: set[str] = set()
    unclassified: set[str] = set()
    for rel, absolute in files:
        context = f"folder media {absolute}"
        class_id: Optional[int] = None
        if spec.source.layout == "per_class":
            class_name: Optional[str] = None
            relative = Path(rel)
            for parent in relative.parents:
                if parent == Path("."):
                    continue
                if parent.name in class_index:
                    class_name = parent.name
                    break
            if class_name is None:
                # v1 folder semantics: ignore images outside declared class
                # directories, but expose each ignored category as KPI/warning.
                if len(Path(rel).parts) == 1:
                    root_loose.add(rel)
                else:
                    unclassified.add(rel)
                continue
            class_id = class_index[class_name]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            native_meta_extra = {"class_name": class_name}
        else:
            native_meta_extra = {}
        sample_id = rel.rsplit(".", 1)[0]
        if sample_id in seen_ids:
            raise _ann(
                f"重复 sample_id={sample_id!r}: {seen_ids[sample_id]} 与 {rel}",
                hint="同一 stem 多扩展名会生成重复稳定 ID；请只保留一个媒体文件",
            )
        seen_ids[sample_id] = rel
        if native_meta_extra:
            native_meta[sample_id] = native_meta_extra
        media, digest = _read_media(spec, rel, context=context)
        hashes[sample_id] = digest
        records.append(
            CanonicalRecord(
                sample_id=sample_id,
                media=media,
                class_id=class_id,
            )
        )
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    warnings: list[Diagnostic] = []
    if root_loose:
        preview = ", ".join(sorted(root_loose)[:10])
        suffix = "；其余省略" if len(root_loose) > 10 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="folder_root_loose_images",
                message=f"{len(root_loose)} 张图片位于 root 顶层、不属于任何类别目录，"
                f"已按 folder_per_class 语义忽略（示例：{preview}{suffix}）",
                path=str(spec.root_path),
            )
        )
    if unclassified:
        preview = ", ".join(sorted(unclassified)[:10])
        suffix = "；其余省略" if len(unclassified) > 10 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="folder_unclassified_images",
                message=f"{len(unclassified)} 张图片不在 classes 的类别目录下，"
                f"已按 folder_per_class 语义忽略（示例：{preview}{suffix}）",
                path=str(spec.root_path),
            )
        )
    report: dict[str, Any] = {
        "format": "folder",
        "layout": spec.source.layout,
        "parameters": {
            "recursive": spec.source.recursive,
            "image_ext": list(spec.source.image_ext),
        },
        "counts": {
            "samples": len(records),
            "image_files": len(files),
            "skipped_hidden_entries": hidden,
            "skipped_non_image_files": non_image,
            "class_counts": dict(sorted(class_counts.items())),
            "skipped_root_loose_images": len(root_loose),
            "skipped_unclassified_images": len(unclassified),
        },
    }
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits=None,
        warnings=tuple(warnings),
        report=report,
        native_meta=native_meta,
    )


def _csv_bool(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise ValueError(f"布尔值非法: {text!r}")


def _parse_csv_scalar(text: str, field_type: str) -> Any:
    if field_type == "str":
        return text
    if field_type == "int":
        return int(text)
    if field_type == "float":
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"非有限浮点值: {text!r}")
        return value
    if field_type == "bool":
        return _csv_bool(text)
    raise ValueError(f"未知字段类型: {field_type!r}")


def _adapt_csv(spec: V2DatasetSpec) -> SourceData:
    path = resolve_spec_file(spec.base_dir, spec.source.table, "source.table")
    if not path.is_file():
        raise _ann(
            f"CSV 表不存在: {path}",
            hint="source.table 相对规格目录；不在 source 上创建文件",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
        rows = list(csv.reader(io.StringIO(text)))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise _ann(f"无法读取 CSV {path}: {exc}") from exc
    if not rows:
        raise _ann(f"CSV 表为空（缺少表头）: {path}")
    header = [name.strip() for name in rows[0]]
    if not all(header):
        raise _ann(f"CSV 表头含空列名: {path}", hint="列名必须非空且唯一")
    if len(set(header)) != len(header):
        duplicates = sorted({name for name in header if header.count(name) > 1})
        raise _ann(f"CSV 表头重复列: {duplicates}: {path}")
    required = {"sample_id", "media_uri"}
    missing_required = sorted(required - set(header))
    if missing_required:
        raise _ann(
            f"CSV 缺少最小列 {missing_required}: {path}",
            hint="最小平面 CSV 至少需要 sample_id,media_uri",
        )
    allowed = set(required) | {"task", "class_name", "identity_namespace", "identity_id"}
    allowed |= set(spec.fields)
    unknown = sorted(set(header) - allowed)
    if unknown:
        raise _ann(
            f"CSV 含未知列 {unknown}: {path}",
            hint="非 core 列必须在 fields 声明；不静默忽略未知列",
        )
    if "class" in spec.annotations and "class_name" not in header:
        raise _ann(
            f"CSV 声明 class 语义但缺少 class_name 列: {path}",
            hint="class_name 映射到有序 classes；没有列不能静默产生缺失标签",
        )
    if "class" not in spec.annotations and "class_name" in header:
        raise _ann(f"CSV 含 class_name 列但 semantics.annotations 未声明 class: {path}")
    if spec.tasks:
        if "task" not in header:
            raise _ann(
                f"CSV 声明 tasks 但缺少 task 列: {path}",
                hint="多任务按 task 列选择任务内类别表；task 必须逐行给出",
            )
        if "class_name" not in header:
            raise _ann(
                f"CSV 声明 tasks 但缺少 class_name 列: {path}",
                hint="多任务标签按 task 内 classes 名称映射",
            )
    elif "task" in header:
        raise _ann(f"CSV 含 task 列但顶层未声明 tasks: {path}")
    if "identity" in spec.annotations:
        if "identity_namespace" not in header or "identity_id" not in header:
            raise _ann(
                f"CSV 声明 identity 语义但缺少 identity_namespace/identity_id 列: {path}",
                hint="身份列可留空表示该样本无身份（由协议显式报告不可计算）",
            )
    elif "identity_namespace" in header or "identity_id" in header:
        raise _ann(f"CSV 含身份列但 semantics.annotations 未声明 identity: {path}")

    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    class_counts: dict[str, int] = {}
    for line_number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(header):
            raise _ann(
                f"CSV 行 {line_number} 列数不符: 期望 {len(header)}，实际 {len(row)}: {path}",
                hint="每行列数必须与表头一致；拒绝隐式补空",
            )
        row_map = dict(zip(header, row))
        context = f"CSV {path}:{line_number}"
        sample_id = row_map["sample_id"].strip()
        if not sample_id:
            raise _ann(f"{context}: sample_id 不能为空")
        if sample_id in seen_ids:
            raise _ann(f"{context}: 重复 sample_id={sample_id!r}")
        seen_ids[sample_id] = context
        media_uri = row_map["media_uri"].strip()
        media, digest = _read_media(spec, media_uri, context=context)
        hashes[sample_id] = digest

        task_name: Optional[str] = None
        task_classes: tuple[str, ...] = spec.classes
        if spec.tasks:
            task_name = row_map["task"].strip()
            if not task_name:
                raise _ann(f"{context}: task 不能为空（tasks 已声明）")
            known = {item.name: item for item in spec.tasks}
            if task_name not in known:
                raise _ann(
                    f"{context}: 未知 task={task_name!r}",
                    hint=f"可选任务: {[item.name for item in spec.tasks]}",
                )
            task_classes = known[task_name].classes
        class_id: Optional[int] = None
        if "class" in spec.annotations:
            class_name = row_map["class_name"].strip()
            if not class_name:
                raise _ann(f"{context}: class_name 不能为空（class 语义已声明）")
            if class_name not in task_classes:
                where = f"任务 {task_name!r} 的 classes" if task_name else "classes"
                raise _ann(
                    f"{context}: class_name={class_name!r} 不在 {where} 中",
                    hint=f"可选类别: {list(task_classes)}",
                )
            class_id = task_classes.index(class_name)
            count_key = f"{task_name}:{class_name}" if task_name else class_name
            class_counts[count_key] = class_counts.get(count_key, 0) + 1

        identity = None
        if "identity" in spec.annotations:
            namespace = row_map["identity_namespace"].strip()
            identity_id = row_map["identity_id"].strip()
            if namespace or identity_id:
                if not (namespace and identity_id):
                    raise _ann(f"{context}: identity_namespace/identity_id 必须同时填写或同时留空")
                identity = parse_identity(
                    spec,
                    {"namespace": namespace, "id": identity_id},
                    context=f"{context} identity",
                )

        raw_attributes: dict[str, Any] = {}
        for field_name in spec.fields:
            if field_name not in row_map:
                continue
            cell = row_map[field_name].strip()
            if not cell:
                continue
            try:
                raw_attributes[field_name] = _parse_csv_scalar(cell, spec.fields[field_name].type)
            except (TypeError, ValueError) as exc:
                raise _ann(
                    f"{context}: fields[{field_name!r}] 值 {cell!r} 解析失败: {exc}",
                    hint="按 fields 声明类型填写；不执行用户校验代码",
                ) from exc
        attributes = normalize_attributes(spec, raw_attributes, context=f"{context} attributes")
        records.append(
            CanonicalRecord(
                sample_id=sample_id,
                media=media,
                task=task_name,
                identity=identity,
                class_id=class_id,
                annotations=None,
                attributes=attributes,
            )
        )
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits=None,
        warnings=(),
        report={
            "format": "csv",
            "layout": "table",
            "parameters": {"table": spec.source.table, "fields": sorted(spec.fields)},
            "counts": {
                "samples": len(records),
                "rows": len(records),
                "class_counts": dict(sorted(class_counts.items())),
            },
        },
    )


def _parse_jsonl_record(
    spec: V2DatasetSpec,
    raw: Any,
    *,
    context: str,
    sample_ids: set[str],
) -> tuple[CanonicalRecord, str]:
    if not isinstance(raw, Mapping):
        raise _ann(f"{context}: JSONL 行必须是对象，实际为 {type(raw).__name__}")
    unknown = sorted(str(key) for key in raw if key not in _ALLOWED_RECORD_KEYS)
    if unknown:
        raise _ann(
            f"{context}: 规范记录含未知字段 {unknown}",
            hint="记录字段仅 sample_id/media/task/identity/groups/class/annotations/attributes",
        )
    sample_id = raw.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise _ann(f"{context}: sample_id 必须是非空字符串")
    if sample_id in sample_ids:
        raise _ann(f"{context}: 重复 sample_id={sample_id!r}")
    media_raw = raw.get("media")
    if not isinstance(media_raw, Mapping):
        raise _ann(f"{context}: media 必须是对象 {{uri, width?, height?}}")
    media_unknown = sorted(str(key) for key in media_raw if key not in {"uri", "width", "height"})
    if media_unknown:
        raise _ann(f"{context}: media 含未知字段: {media_unknown}")
    uri = media_raw.get("uri")
    if not isinstance(uri, str) or not uri.strip():
        raise _ann(f"{context}: media.uri 必须是非空相对路径")
    media, digest = _read_media(
        spec,
        uri,
        context=context,
        declared_width=media_raw.get("width"),
        declared_height=media_raw.get("height"),
    )
    identity = parse_identity(spec, raw.get("identity"), context=f"{context} identity")
    groups = parse_groups(raw.get("groups"), context=f"{context} groups")
    if spec.tasks:
        task_name = raw.get("task")
        if not isinstance(task_name, str) or not task_name.strip():
            raise _ann(
                f"{context}: tasks 已声明，记录必须带非空 task",
                hint=f"可选任务: {[item.name for item in spec.tasks]}",
            )
    else:
        task_name = None
        if "task" in raw:
            raise _ann(
                f"{context}: 记录含 task 但顶层未声明 tasks",
                hint="单任务记录不携带 task；删除该字段或声明 tasks",
            )
    class_id = parse_class(spec, raw.get("class"), context=f"{context} class", task=task_name)
    if "annotations" in raw:
        annotations = parse_annotations(
            spec,
            raw["annotations"],
            media=media,
            context=f"{context} annotations",
        )
    else:
        annotations = parse_annotations(spec, None, media=media, context=f"{context} annotations")
    attributes = normalize_attributes(spec, raw.get("attributes"), context=f"{context} attributes")
    return (
        CanonicalRecord(
            sample_id=sample_id,
            media=media,
            task=task_name,
            identity=identity,
            groups=groups,
            class_id=class_id,
            annotations=annotations,
            attributes=attributes,
        ),
        digest,
    )


def _adapt_jsonl(spec: V2DatasetSpec) -> SourceData:
    path = resolve_spec_file(spec.base_dir, spec.source.manifest, "source.manifest")
    if not path.is_file():
        raise _ann(
            f"JSONL 清单不存在: {path}",
            hint="source.manifest 相对规格目录",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise _ann(f"无法读取 JSONL 清单 {path}: {exc}") from exc
    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    seen: set[str] = set()
    blank_lines = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            blank_lines += 1
            continue
        context = f"{path}:{line_number}"
        try:
            raw = load_json_line_strict(line, source=str(path), line=line_number)
        except DuplicateKeyError as exc:
            raise _ann(
                f"JSONL 记录重复映射键: {describe_duplicate(exc, source=str(path), line=line_number)}",
                hint="每个映射键（含嵌套对象）只能出现一次；拒绝歧义覆盖",
            ) from None
        except json.JSONDecodeError as exc:
            raise _ann(
                f"{context}: JSON 解析失败: {exc.msg}",
                hint="JSONL 每行一个完整 JSON 对象；不接受注释或拼接对象",
            ) from exc
        record, digest = _parse_jsonl_record(spec, raw, context=context, sample_ids=seen)
        seen.add(record.sample_id)
        hashes[record.sample_id] = digest
        records.append(record)
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits=None,
        warnings=(),
        report={
            "format": "jsonl",
            "layout": "manifest",
            "parameters": {
                "manifest": spec.source.manifest,
                "fields": sorted(spec.fields),
            },
            "counts": {
                "samples": len(records),
                "blank_lines": blank_lines,
            },
        },
    )


def _labels_for_image(labels_split: Path, rel: Path) -> Path:
    return labels_split / rel.with_suffix(".txt")


def _find_orphan_labels(
    labels_split: Path, image_split: Path, image_ext: Sequence[str]
) -> list[str]:
    orphans: list[str] = []
    if not labels_split.is_dir():
        return orphans
    for current_dir, dir_names, file_names in os.walk(labels_split, followlinks=False):
        dir_names[:] = sorted(name for name in dir_names if not name.startswith("."))
        current = Path(current_dir)
        for file_name in sorted(file_names):
            if file_name.startswith(".") or not file_name.endswith(".txt"):
                continue
            label_rel = (current / file_name).relative_to(labels_split)
            stem = label_rel.with_suffix("")
            if not any((image_split / stem.with_suffix(ext)).is_file() for ext in image_ext):
                orphans.append(label_rel.as_posix())
    return orphans


def _labelme_shape_count(parsed: Any, *, detection: bool) -> int:
    """Number of retained shapes for report counts (v1 meta shape_count)."""
    return len(parsed.box_labels) if detection else len(parsed.polygons)


def _adapt_labelme(spec: V2DatasetSpec) -> SourceData:
    """Read-only LabelMe adapter for rectangle detection and polygon segmentation.

    The geometry/label parsing, pseudo-label filtering, ignore/void handling,
    shape skipping and image-size semantics are delegated to the same helpers
    used by the public ``parse_labelme_file`` primitive; this adapter only
    walks the directory, builds canonical v2 records and reports source-level
    diagnostics separately from record content.
    """
    assert spec.source.labelme is not None
    options = spec.source.labelme
    detection = "box" in spec.annotations
    segmentation = "polygon" in spec.annotations
    if detection == segmentation:
        raise _spec_err(
            "labelme 需要且只能声明 box 或 polygon 之一作为样本语义",
            hint="检测用 semantics.annotations: [box] + shape_types: [rectangle]；"
            "语义分割用 [polygon] + [polygon]",
        )
    class_table = ClassTable(list(spec.classes))
    allowed_shape_types = tuple(options.shape_types)
    void_labels = tuple(options.void_labels) if segmentation else ()
    ignore_labels = tuple(options.ignore_labels)
    root = spec.root_path
    image_ext = {extension.lower() for extension in spec.source.image_ext}
    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    native_meta: dict[str, dict[str, Any]] = {}
    warnings: list[Diagnostic] = []
    skipped_missing_json: list[str] = []
    image_size_mismatches: list[dict[str, Any]] = []
    fallback_size_samples: list[str] = []
    skipped_shapes = 0
    shapes_used = 0
    boxes_used = 0
    polygons_used = 0
    ignore_polygons_used = 0
    image_data_count = 0
    pseudo_total = 0
    pseudo_dropped = 0
    images_with_json = 0
    scan_dirs = iter_dirs(str(root), True) if spec.source.recursive else [str(root)]
    for dirpath in scan_dirs:
        names = list_image_names(dirpath, image_ext)
        check_stem_conflicts(dirpath, names)
        for name in names:
            image_path = os.path.join(dirpath, name)
            json_path = os.path.splitext(image_path)[0] + ".json"
            rel = rel_path_posix(image_path, str(root))
            if not os.path.isfile(json_path):
                skipped_missing_json.append(rel)
                continue
            images_with_json += 1
            parsed = _read_labelme(
                json_path,
                class_table,
                ignore_labels,
                allowed_shape_types,
                void_labels=void_labels,
                pred_score_field=options.pred_score_field,
                pred_score_min=options.pred_score_min,
            )
            skipped_shapes += int(parsed.skipped_shapes)
            pseudo_total += int(parsed.pseudo_total)
            pseudo_dropped += int(parsed.pseudo_dropped)
            if parsed.image_data_present:
                if options.image_data == "error":
                    raise AnnotationError(
                        f"labelme JSON 内嵌了 imageData（source.labelme.image_data=error）: "
                        f"{json_path}",
                        hint="请在 labelme 中关闭'保存图像数据'后重新导出，"
                        "或把 source.labelme.image_data 设为 ignore",
                    )
                image_data_count += 1
            mismatch = _verify_image_size(
                parsed.image_size, image_path, json_path, options.image_size_check
            )
            if mismatch is not None:
                image_size_mismatches.append(
                    {
                        "rel_path": rel,
                        "declared": mismatch["declared"],
                        "actual": mismatch["actual"],
                    }
                )
            actual_size = _read_image_size(image_path)
            if parsed.image_size is not None:
                height, width = int(parsed.image_size[0]), int(parsed.image_size[1])
            else:
                if actual_size is None:
                    raise AnnotationError(
                        f"labelme JSON 缺少 imageWidth/imageHeight 且无法读取图片尺寸: {json_path}",
                        hint="补全 JSON 的尺寸字段或修复图片；v2 记录需要可验证的媒体尺寸",
                    )
                fallback_size_samples.append(rel)
                height, width = int(actual_size[0]), int(actual_size[1])
            try:
                raw_bytes = Path(image_path).read_bytes()
            except OSError as exc:
                raise AnnotationError(
                    f"无法读取 labelme 媒体 {image_path}: {exc}",
                    hint="媒体必须可读，才能记录内容哈希与逻辑来源指纹",
                ) from exc
            digest = hashlib.sha256(raw_bytes).hexdigest()
            sample_id = rel.rsplit(".", 1)[0]
            if sample_id in seen_ids:
                raise AnnotationError(
                    f"重复 sample_id={sample_id!r}: {seen_ids[sample_id]} 与 {rel}",
                    hint="同一 stem 多扩展名会生成重复稳定 ID；请只保留一个媒体文件",
                )
            seen_ids[sample_id] = rel
            media = MediaRef(uri=rel, width=width, height=height)
            if detection:
                annotations = tuple(
                    BoxAnnotation(
                        class_id=int(label),
                        xyxy=(
                            float(box[0]),
                            float(box[1]),
                            float(box[2]),
                            float(box[3]),
                        ),
                    )
                    for box, label in zip(parsed.boxes, parsed.box_labels)
                )
                boxes_used += len(annotations)
            else:
                class_polygons = [
                    PolygonAnnotation(
                        points=tuple((float(x), float(y)) for x, y in polygon),
                        class_id=int(label),
                    )
                    for polygon, label in zip(parsed.polygons, parsed.polygon_labels)
                ]
                ignore_polygons = [
                    PolygonAnnotation(
                        points=tuple((float(x), float(y)) for x, y in polygon),
                        ignore=True,
                    )
                    for polygon in parsed.void_polygons
                ]
                # v1 rasterization draws class polygons in order and then void
                # polygons on top; the view enforces the same void-priority rule.
                annotations = tuple(class_polygons + ignore_polygons)
                polygons_used += len(class_polygons)
                ignore_polygons_used += len(ignore_polygons)
            shapes_used += _labelme_shape_count(parsed, detection=detection)
            hashes[sample_id] = digest
            native_meta[sample_id] = {
                "skipped_shapes": int(parsed.skipped_shapes),
                "shape_count": int(_labelme_shape_count(parsed, detection=detection)),
                "ignore_segment_count": (len(parsed.void_polygons) if segmentation else 0),
                "image_data_present": bool(parsed.image_data_present),
                "pseudo_total": int(parsed.pseudo_total),
                "pseudo_dropped": int(parsed.pseudo_dropped),
                "image_size_mismatch": mismatch,
            }
            records.append(
                CanonicalRecord(
                    sample_id=sample_id,
                    media=media,
                    annotations=annotations,
                )
            )
    if skipped_missing_json:
        preview = ", ".join(skipped_missing_json[:10])
        suffix = "；其余省略" if len(skipped_missing_json) > 10 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="labelme_missing_json",
                message=f"{len(skipped_missing_json)} 张图片缺少同名 labelme JSON，已跳过"
                f"（示例：{preview}{suffix}）",
                path=str(root),
            )
        )
    if image_data_count:
        warnings.append(
            Diagnostic(
                level="warning",
                code="labelme_image_data",
                message=f"{image_data_count} 个 labelme JSON 内嵌了 imageData，"
                "已按 source.labelme.image_data=ignore 忽略",
                path=str(root),
            )
        )
    if pseudo_dropped:
        warnings.append(
            Diagnostic(
                level="warning",
                code="labelme_pseudo_label_dropped",
                message=f"{pseudo_total} 个标注形状带自动标注置信度"
                f"（{options.pred_score_field}），其中 {pseudo_dropped} 个低于阈值 "
                f"{options.pred_score_min} 已作为伪标签丢弃",
                path=str(root),
            )
        )
    if fallback_size_samples:
        preview = ", ".join(fallback_size_samples[:5])
        warnings.append(
            Diagnostic(
                level="warning",
                code="labelme_image_size_fallback",
                message=f"{len(fallback_size_samples)} 个 labelme JSON 缺少 "
                f"imageWidth/imageHeight，已用图片实际尺寸兜底（示例：{preview}）",
                path=str(root),
            )
        )
    if image_size_mismatches:
        previews = []
        for item in image_size_mismatches[:5]:
            declared = item.get("declared")
            actual = item.get("actual")
            declared_text = f"{declared[1]}×{declared[0]}" if declared else "未知"
            actual_text = f"{actual[1]}×{actual[0]}" if actual else "无法读取"
            previews.append(f"{item['rel_path']}（JSON 声明 {declared_text}，实际 {actual_text}）")
        suffix = "；其余省略" if len(image_size_mismatches) > 5 else ""
        warnings.append(
            Diagnostic(
                level="warning",
                code="labelme_image_size_mismatch",
                message=f"{len(image_size_mismatches)} 个样本的 labelme JSON 声明尺寸与"
                "图片实际尺寸不一致（按 source.labelme.image_size_check=warn 放行）："
                + "；".join(previews)
                + suffix,
                path=str(root),
            )
        )
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits=None,
        warnings=tuple(warnings),
        report={
            "format": "labelme",
            "layout": "labelme",
            "parameters": {
                "recursive": spec.source.recursive,
                "image_ext": list(spec.source.image_ext),
                "labelme": options.to_report_dict(),
            },
            "counts": {
                "samples": len(records),
                "image_files_with_json": images_with_json,
                "skipped_missing_json": len(skipped_missing_json),
                "skipped_shapes": skipped_shapes,
                "shapes_used": shapes_used,
                "boxes": boxes_used,
                "polygons": polygons_used,
                "ignore_polygons": ignore_polygons_used,
                "image_data_samples": image_data_count,
                "pseudo_total": pseudo_total,
                "pseudo_dropped": pseudo_dropped,
                "image_size_mismatch_samples": len(image_size_mismatches),
                "image_size_mismatches": image_size_mismatches,
                "missing_declared_size_samples": len(fallback_size_samples),
            },
        },
        native_meta=native_meta,
    )


def _adapt_yolo(spec: V2DatasetSpec) -> SourceData:
    images_root = resolve_root_subpath(spec.root_path, spec.source.images, "source.images")
    labels_root = resolve_root_subpath(spec.root_path, spec.source.labels, "source.labels")
    if not images_root.is_dir():
        raise _ann(
            f"YOLO images 目录不存在: {images_root}",
            hint="source.images 相对 root；期望 <images>/<split>/... 布局",
        )
    if not labels_root.is_dir():
        raise _ann(
            f"YOLO labels 目录不存在: {labels_root}",
            hint="source.labels 相对 root；期望 <labels>/<split>/... 布局",
        )
    split_names: list[str] = []
    for entry in sorted(images_root.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir():
            raise _ann(
                f"YOLO images 根下存在非 split 目录项: {entry}",
                hint="layout: split_dirs 要求 images/<train|val|test>/...",
            )
        if entry.name not in SPLIT_NAMES:
            raise _ann(
                f"YOLO 未知 split 目录: {entry.name!r}",
                hint=f"仅允许 {list(SPLIT_NAMES)}；不猜测自定义分区名",
            )
        split_names.append(entry.name)
    if not split_names:
        raise _ann(
            f"YOLO images 下未找到 split 目录: {images_root}",
            hint="期望 images/train 或 images/val；空 split_dirs 不能作为数据集",
        )

    records: list[CanonicalRecord] = []
    hashes: dict[str, str] = {}
    source_splits: dict[str, tuple[str, ...]] = {}
    warnings: list[Diagnostic] = []
    seen_ids: dict[str, str] = {}
    skipped_hidden = 0
    skipped_non_image = 0
    empty_label_files = 0
    box_count = 0
    split_counts: dict[str, int] = {}
    for split in split_names:
        image_split = images_root / split
        labels_split = labels_root / split
        files, hidden, non_image = _walk_files(
            image_split,
            recursive=True,
            image_ext=spec.source.image_ext,
        )
        skipped_hidden += hidden
        skipped_non_image += non_image
        split_ids: list[str] = []
        for rel_posix, absolute in files:
            relative = Path(rel_posix)
            sample_id = f"{split}/{rel_posix.rsplit('.', 1)[0]}"
            if sample_id in seen_ids:
                raise _ann(
                    f"YOLO 重复 sample_id={sample_id!r}: {seen_ids[sample_id]} 与 {absolute}",
                    hint="同一 stem 多扩展名会生成重复稳定 ID；请只保留一个媒体文件",
                )
            seen_ids[sample_id] = str(absolute)
            raw_images_dir = Path(spec.source.images)
            media_uri = (raw_images_dir / split / relative).as_posix()
            context = f"YOLO image {absolute}"
            media, digest = _read_media(spec, media_uri, context=context)
            hashes[sample_id] = digest
            label_path = _labels_for_image(labels_split, relative)
            try:
                label_resolved = label_path.resolve()
            except OSError as exc:
                raise _ann(f"{context}: 无法解析标签路径 {label_path}: {exc}") from exc
            labels_root_resolved = labels_root.resolve()
            if (
                label_resolved != labels_root_resolved
                and labels_root_resolved not in label_resolved.parents
            ):
                raise _ann(
                    f"{context}: 标签路径逃逸 labels 目录: {label_path}",
                    hint="拒绝经符号链接逃逸源目录",
                )
            if not label_resolved.is_file():
                raise _ann(
                    f"{context}: 缺少 YOLO 标签文件 {label_path}",
                    hint="空标注请提供空 .txt（合法负样本）；缺失与空标注严格区分，不静默当空",
                )
            try:
                label_text = label_resolved.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                raise _ann(f"{context}: 无法读取标签 {label_path}: {exc}") from exc
            boxes: list[BoxAnnotation] = []
            non_empty_lines = 0
            for line_number, line in enumerate(label_text.splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                non_empty_lines += 1
                label_context = f"{label_resolved}:{line_number}"
                columns = stripped.split()
                if len(columns) != 5:
                    if len(columns) > 5:
                        hint = "检测 box 适配器仅接受 5 列 YOLO 框；多边形/分割标签不按框读取"
                    else:
                        hint = "YOLO 框每行必须为 class cx cy w h 共 5 列"
                    raise _ann(
                        f"{label_context}: 期望 5 列 YOLO 框，实际 {len(columns)} 列",
                        hint=hint,
                    )
                try:
                    source_class = int(columns[0])
                except ValueError as exc:
                    raise _ann(f"{label_context}: 类别列不是整数: {columns[0]!r}") from exc
                if source_class not in spec.source.class_map:
                    raise _ann(
                        f"{label_context}: 源 class id {source_class} 未在显式 source.class_map 中",
                        hint=f"已声明 class_map 键: {sorted(spec.source.class_map)}；"
                        "不推断类别名或授权",
                    )
                class_name = spec.source.class_map[source_class]
                class_id = spec.classes.index(class_name)
                try:
                    values = [float(value) for value in columns[1:]]
                except ValueError as exc:
                    raise _ann(f"{label_context}: 坐标列含非数字: {columns[1:]}") from exc
                if not all(math.isfinite(value) for value in values):
                    raise _ann(f"{label_context}: 坐标含非有限值: {values}")
                cx, cy, width_norm, height_norm = values
                if not all(0.0 <= value <= 1.0 for value in values):
                    raise _ann(
                        f"{label_context}: 归一化坐标必须在 [0, 1] 内: {values}",
                        hint="YOLO 框采用归一化 cx cy w h；越界标注不得静默裁剪",
                    )
                if width_norm <= 0 or height_norm <= 0:
                    raise _ann(
                        f"{label_context}: YOLO 框宽/高必须为正: w={width_norm}, h={height_norm}",
                        hint="拒绝退化框；不静默丢弃异常标注",
                    )
                xmin = (cx - width_norm / 2.0) * media.width
                ymin = (cy - height_norm / 2.0) * media.height
                xmax = (cx + width_norm / 2.0) * media.width
                ymax = (cy + height_norm / 2.0) * media.height
                eps = 1e-6 * max(media.width, media.height)
                if (
                    xmin < -eps
                    or ymin < -eps
                    or xmax > media.width + eps
                    or ymax > media.height + eps
                ):
                    raise _ann(
                        f"{label_context}: 绝对像素框越界: "
                        f"({xmin}, {ymin}, {xmax}, {ymax})，"
                        f"图像尺寸 ({media.width}, {media.height})",
                        hint="归一化 cx/w 使框超出图像；不静默裁剪越界标注",
                    )
                xmin = min(max(xmin, 0.0), float(media.width))
                ymin = min(max(ymin, 0.0), float(media.height))
                xmax = min(max(xmax, 0.0), float(media.width))
                ymax = min(max(ymax, 0.0), float(media.height))
                if not (xmin < xmax and ymin < ymax):
                    raise _ann(f"{label_context}: 转换后框退化: {(xmin, ymin, xmax, ymax)}")
                boxes.append(
                    BoxAnnotation(
                        class_id=class_id,
                        xyxy=(xmin, ymin, xmax, ymax),
                    )
                )
                box_count += 1
            if non_empty_lines == 0:
                empty_label_files += 1
            records.append(
                CanonicalRecord(
                    sample_id=sample_id,
                    media=media,
                    class_id=None,
                    annotations=tuple(boxes),
                    attributes={},
                )
            )
            split_ids.append(sample_id)
        source_splits[split] = tuple(sorted(split_ids))
        split_counts[split] = len(split_ids)
        for orphan in _find_orphan_labels(labels_split, image_split, spec.source.image_ext):
            warnings.append(
                Diagnostic(
                    level="warning",
                    code="orphan_label_file",
                    message=f"YOLO 标签文件没有对应图像: {orphan}",
                    path=str(labels_split / orphan),
                )
            )
    validate_records(spec, records)
    records.sort(key=lambda record: record.sample_id)
    return SourceData(
        records=tuple(records),
        media_hashes=hashes,
        relations=(),
        source_splits={name: tuple(ids) for name, ids in source_splits.items()},
        warnings=tuple(warnings),
        report={
            "format": "yolo",
            "layout": "split_dirs",
            "parameters": {
                "images": spec.source.images,
                "labels": spec.source.labels,
                "image_ext": list(spec.source.image_ext),
                "class_map": {str(k): v for k, v in sorted(spec.source.class_map.items())},
            },
            "counts": {
                "samples": len(records),
                "boxes": box_count,
                "empty_label_files": empty_label_files,
                "splits": dict(sorted(split_counts.items())),
                "skipped_hidden_entries": skipped_hidden,
                "skipped_non_image_files": skipped_non_image,
                "orphan_label_files": len(warnings),
            },
        },
    )


def _load_relations(spec: V2DatasetSpec, sample_ids: set[str]) -> tuple[PairRelation, ...]:
    rel_name = spec.source.relations
    if rel_name is None:
        return ()
    path = resolve_spec_file(spec.base_dir, rel_name, "source.relations")
    if not path.is_file():
        raise _ann(
            f"关系清单不存在: {path}",
            hint="source.relations 相对规格目录；关系来自独立清单",
        )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise _ann(f"无法读取关系清单 {path}: {exc}") from exc
    seen_pairs: dict[frozenset[str], tuple[str, int]] = {}
    relations: list[PairRelation] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        context = f"{path}:{line_number}"
        try:
            raw = load_json_line_strict(line, source=str(path), line=line_number)
        except DuplicateKeyError as exc:
            raise _ann(
                f"关系清单重复映射键: {describe_duplicate(exc, source=str(path), line=line_number)}",
                hint="每个映射键（含嵌套对象）只能出现一次；拒绝歧义覆盖",
            ) from None
        except json.JSONDecodeError as exc:
            raise _ann(f"{context}: JSON 解析失败: {exc.msg}") from exc
        if not isinstance(raw, Mapping):
            raise _ann(f"{context}: 关系行必须是对象")
        unknown = sorted(str(key) for key in raw if key not in {"type", "left", "right"})
        if unknown:
            raise _ann(
                f"{context}: 关系行含未知字段 {unknown}",
                hint="每行字段为 type/left/right",
            )
        kind = raw.get("type")
        if kind not in SUPPORTED_RELATIONS:
            raise _ann(
                f"{context}: 关系 type 非法: {kind!r}",
                hint=f"仅支持 {list(SUPPORTED_RELATIONS)}",
            )
        if kind not in spec.relation_types:
            raise _ann(
                f"{context}: 关系类型 {kind!r} 未在 semantics.relations 声明",
                hint=f"先声明关系类型（{list(spec.relation_types)}）再提供清单",
            )
        left = raw.get("left")
        right = raw.get("right")
        if not isinstance(left, str) or not left.strip():
            raise _ann(f"{context}: left 必须是非空 sample_id")
        if not isinstance(right, str) or not right.strip():
            raise _ann(f"{context}: right 必须是非空 sample_id")
        if left == right:
            raise _ann(
                f"{context}: 关系两端不能是同一 sample_id: {left!r}",
                hint="自配对关系无定义；查询自身排除由协议 exclude_self 显式处理",
            )
        missing = [sample_id for sample_id in (left, right) if sample_id not in sample_ids]
        if missing:
            raise _ann(
                f"{context}: 悬空关系引用不存在的 sample_id: {missing}",
                hint="关系两端必须存在；不静默忽略悬空引用",
            )
        pair = frozenset({left, right})
        if pair in seen_pairs:
            previous_kind, previous_line = seen_pairs[pair]
            reason = "重复" if previous_kind == kind else f"冲突（先前 {previous_kind}）"
            raise _ann(
                f"{context}: 关系对 {sorted(pair)} {reason}，首次出现于第 {previous_line} 行",
                hint="同一无序样本对只允许一条 positive/negative/ignore 关系",
            )
        seen_pairs[pair] = (kind, line_number)
        first, second = sorted((left, right))
        relations.append(PairRelation(kind=kind, left=first, right=second))
    relations.sort(key=lambda item: (item.left, item.right, item.kind))
    return tuple(relations)


def adapt_source(spec: V2DatasetSpec) -> SourceData:
    """Adapt the declared source into canonical records/relations (read-only)."""
    if spec.source.format == "folder":
        data = _adapt_folder(spec)
    elif spec.source.format == "csv":
        data = _adapt_csv(spec)
    elif spec.source.format == "jsonl":
        data = _adapt_jsonl(spec)
    elif spec.source.format == "yolo":
        data = _adapt_yolo(spec)
    elif spec.source.format == "labelme":
        data = _adapt_labelme(spec)
    else:  # pragma: no cover - schema already rejects unknown formats
        raise _spec_err(f"不支持的 source.format: {spec.source.format!r}")
    records = data.records
    relations = _load_relations(spec, {record.sample_id for record in records})
    report = dict(data.report)
    counts = dict(report.get("counts", {}))
    counts["relations"] = len(relations)
    report["counts"] = counts
    return SourceData(
        records=records,
        media_hashes=dict(data.media_hashes),
        relations=relations,
        source_splits=(
            None
            if data.source_splits is None
            else {name: tuple(ids) for name, ids in data.source_splits.items()}
        ),
        warnings=data.warnings,
        report=report,
        native_meta={sample_id: dict(values) for sample_id, values in data.native_meta.items()},
    )
