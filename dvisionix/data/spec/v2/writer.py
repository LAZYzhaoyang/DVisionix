# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的引用/复制 Writer（独立输出、路径保护、三路保真）。
"""Reference/copy conversion writer for the v2 core.

The writer never overwrites a non-empty output, never writes into the source
root, rejects absolute/escape/symlink destination tricks and keeps conversion
mode/source paths in the report rather than logical fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from dvisionix.errors import DatasetError

from .dataset import V2Dataset, build_v2_dataset
from .diagnostics import Diagnostic
from .fingerprints import Fingerprints
from .schema import V2DatasetSpec, load_v2_spec, resolve_spec_file

__all__ = ["ConversionResult", "convert_v2_dataset"]


@dataclass(frozen=True)
class ConversionResult:
    """Result of a reference/copy conversion."""

    mode: str
    out_dir: str
    spec_path: str
    report_path: Optional[str]
    fingerprints: Fingerprints
    dataset: V2Dataset
    warnings: tuple[Diagnostic, ...]
    report: dict[str, Any]


def _conv_err(message: str, hint: Optional[str] = None) -> DatasetError:
    return DatasetError(message, hint=hint)


def _input_paths(spec: V2DatasetSpec) -> set[Path]:
    paths: set[Path] = {spec.spec_path.resolve()}
    source = spec.source
    if source.manifest is not None:
        paths.add(resolve_spec_file(spec.base_dir, source.manifest, "source.manifest"))
    if source.table is not None:
        paths.add(resolve_spec_file(spec.base_dir, source.table, "source.table"))
    if source.relations is not None:
        paths.add(resolve_spec_file(spec.base_dir, source.relations, "source.relations"))
    if spec.splits is not None and spec.splits.path is not None:
        paths.add(resolve_spec_file(spec.base_dir, spec.splits.path, "splits.path"))
    if spec.retrieval is not None:
        paths.add(
            resolve_spec_file(spec.base_dir, spec.retrieval.query, "protocols.retrieval.query")
        )
        paths.add(
            resolve_spec_file(spec.base_dir, spec.retrieval.gallery, "protocols.retrieval.gallery")
        )
    return paths


def _resolve_destination(value: Any, label: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise _conv_err(f"{label} 必须是路径字符串或 PathLike，实际为 {type(value).__name__}")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip():
        raise _conv_err(f"{label} 不能为空")
    path = Path(raw)
    if path.is_symlink():
        raise _conv_err(
            f"{label} 不能是符号链接: {path}",
            hint="拒绝 symlink 目标；输出/报告必须落在明确独立的真实路径上",
        )
    try:
        return path.resolve()
    except (OSError, RuntimeError) as exc:
        raise _conv_err(f"{label} 路径无法解析: {raw!r}: {exc}") from exc


def _has_symlink_component(value: Any) -> bool:
    """Return True if any existing component of the lexical path is a symlink."""
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw:
        return False
    candidate = Path(os.path.abspath(raw))
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _validate_parent_directory(path: Path, label: str) -> None:
    current = path.parent
    while not current.exists():
        if current.parent == current:
            break
        current = current.parent
    if not current.is_dir():
        raise _conv_err(
            f"{label} 的父路径不是目录: {current}",
            hint="目标父路径必须是真实目录；拒绝在文件下创建输出/报告",
        )


def _validate_out_path(out: Any, spec: V2DatasetSpec) -> Path:
    out_resolved = _resolve_destination(out, "输出目录 out")
    source_root = spec.root_path.resolve()
    if out_resolved == source_root or _is_within(out_resolved, source_root):
        raise _conv_err(
            f"输出目录不能等于或位于源 root 内: {out_resolved}",
            hint=f"源 root={source_root}；输出必须位于独立位置，不得写源目录",
        )
    if source_root in out_resolved.parents:
        raise _conv_err(f"输出目录不能位于源 root 内: {out_resolved}")
    if _is_within(source_root, out_resolved):
        raise _conv_err(
            f"输出目录不能包含源 root: {out_resolved}",
            hint="选择与源 root 分离的新目录；拒绝覆盖/嵌套源目录",
        )
    if _has_symlink_component(out):
        raise _conv_err(
            f"输出路径含符号链接: {out!r}",
            hint="拒绝 symlink 路径组件；请使用真实独立目录，避免逃逸到源或外部",
        )
    spec_file = spec.spec_path.resolve()
    if out_resolved == spec_file:
        raise _conv_err(
            f"输出目录不能是输入 spec 文件: {out_resolved}",
            hint="输出必须写入独立目录，不改写源规格",
        )
    if out_resolved.exists():
        if not out_resolved.is_dir():
            raise _conv_err(
                f"输出路径已存在且不是目录: {out_resolved}",
                hint="拒绝覆盖文件或非空输出",
            )
        try:
            if any(out_resolved.iterdir()):
                raise _conv_err(
                    f"输出目录非空，拒绝覆盖: {out_resolved}",
                    hint="拒绝借用重试覆盖非空输出；请提供新的独立输出目录",
                )
        except OSError as exc:
            raise _conv_err(f"无法检查输出目录 {out_resolved}: {exc}") from exc
    else:
        _validate_parent_directory(out_resolved, "输出目录 out")
    return out_resolved


def _planned_outputs(dataset: V2Dataset) -> tuple[set[str], bool]:
    files = {"dvx_dataset.yaml", "records.jsonl"}
    if dataset.splits:
        files.add("splits.json")
    write_relations = (
        dataset.spec.source.relations is not None
        or bool(dataset.relations)
        or (dataset.retrieval is not None and dataset.retrieval.pair_relations)
    )
    if write_relations:
        files.add("relations.jsonl")
    if dataset.retrieval is not None:
        files.update({"query.jsonl", "gallery.jsonl"})
    return files, write_relations


def _validate_report_path(
    report_path: Any,
    dataset: V2Dataset,
    out_resolved: Path,
    planned_files: set[str],
) -> Optional[Path]:
    if report_path is None:
        return None
    resolved = _resolve_destination(report_path, "报告文件 report")
    spec = dataset.spec
    source_root = spec.root_path.resolve()
    if resolved == source_root or _is_within(resolved, source_root):
        raise _conv_err(
            f"报告文件不能写入或位于源 root 内: {resolved}",
            hint=f"源 root={source_root}；报告同样受只读路径保护",
        )
    protected = _input_paths(spec)
    if resolved in protected:
        raise _conv_err(
            f"报告文件不能覆盖输入文件: {resolved}",
            hint="报告路径不得是 spec/清单/划分/协议/关系输入文件",
        )
    if resolved == out_resolved:
        raise _conv_err(f"报告文件不能等于输出目录: {resolved}")
    if _is_within(resolved, out_resolved):
        data_root = out_resolved / "data"
        if _is_within(resolved, data_root):
            raise _conv_err(
                f"报告文件不能位于输出媒体目录内: {resolved}",
                hint="避免与复制媒体/输出文件冲突",
            )
        if resolved.parent == out_resolved and resolved.name in planned_files:
            raise _conv_err(
                f"报告文件与计划输出文件冲突: {resolved}",
                hint=f"计划输出文件: {sorted(planned_files)}",
            )
    if _has_symlink_component(report_path):
        raise _conv_err(
            f"报告路径含符号链接: {report_path!r}",
            hint="拒绝 symlink 路径组件；请使用真实独立路径，避免逃逸到源或外部",
        )
    if resolved.exists():
        kind = "目录" if resolved.is_dir() else "文件"
        raise _conv_err(
            f"报告目标已存在（{kind}），拒绝覆盖: {resolved}",
            hint="报告采用排他新建；已有普通文件（包括空文件）、目录或符号链接一律拒绝，"
            "请更换目标路径",
        )
    _validate_parent_directory(resolved, "报告文件 report")
    return resolved


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _write_text(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def _write_yaml(path: Path, payload: Any) -> None:
    text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, default_flow_style=False)
    _write_text(path, text)


def _copy_media(dataset: V2Dataset, out_resolved: Path) -> int:
    spec = dataset.spec
    data_root = (out_resolved / "data").resolve()
    copied: set[str] = set()
    count = 0
    for record in dataset.records:
        uri = record.media.uri
        if uri in copied:
            continue
        source_media = spec.resolve_media(uri)
        try:
            content = source_media.read_bytes()
        except OSError as exc:
            raise _conv_err(
                f"无法读取源媒体 {source_media}: {exc}",
                hint="源目录只读；检查媒体是否在适配后被移动/删除",
            ) from exc
        digest = hashlib.sha256(content).hexdigest()
        expected = dataset.media_hashes[record.sample_id]
        if digest != expected:
            raise _conv_err(
                f"源媒体在适配后发生变化: {source_media}（样本 {record.sample_id!r}）",
                hint="复制前重新校对内容哈希；拒绝写出与规范记录不一致的媒体",
            )
        destination = data_root.joinpath(*uri.split("/"))
        if not _is_within(destination.resolve(), data_root):
            raise _conv_err(f"复制目标逃逸输出媒体目录: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing = destination.read_bytes()
            if existing != content:
                raise _conv_err(
                    f"输出媒体目标已存在且内容不同: {destination}",
                    hint="拒绝覆盖非空输出中的冲突文件",
                )
        else:
            with open(destination, "xb") as handle:
                handle.write(content)
            count += 1
        copied.add(uri)
    return count


def _build_output_spec(
    dataset: V2Dataset,
    out_resolved: Path,
    mode: str,
    write_relations: bool,
) -> tuple[dict[str, Any], str]:
    spec = dataset.spec
    if mode == "reference":
        output_root = os.path.relpath(str(spec.root_path), str(out_resolved)).replace(os.sep, "/")
    else:
        output_root = "data"
    source_payload: dict[str, Any] = {
        "format": "jsonl",
        "layout": "manifest",
        "manifest": "records.jsonl",
    }
    if write_relations:
        source_payload["relations"] = "relations.jsonl"
    output_spec: dict[str, Any] = {
        "version": 2,
        "name": spec.name,
        "root": output_root,
        "source": source_payload,
        "media": {"type": spec.media_type},
        "semantics": {
            "annotations": list(spec.annotations),
            "relations": list(spec.relation_types),
        },
    }
    if "polygon" in spec.annotations:
        output_spec["semantics"]["ignore_index"] = spec.ignore_index
    if spec.classes:
        output_spec["classes"] = list(spec.classes)
    if spec.tasks:
        output_spec["tasks"] = [task.to_report_dict() for task in spec.tasks]
    if spec.identities is not None:
        output_spec["identities"] = {"namespace": spec.identities.namespace}
    if spec.fields:
        output_spec["fields"] = {name: spec.fields[name].to_dict() for name in sorted(spec.fields)}
    if dataset.splits:
        output_spec["splits"] = {"type": "manifest", "path": "splits.json"}
    if dataset.retrieval is not None:
        retrieval = dataset.retrieval
        output_spec["protocols"] = {
            "retrieval": {
                "query": "query.jsonl",
                "gallery": "gallery.jsonl",
                "positive_rule": retrieval.positive_rule,
                "exclude_self": retrieval.exclude_self,
                "eval_split": retrieval.eval_split,
                "no_positive": retrieval.no_positive,
                "pair_relations": retrieval.pair_relations,
            }
        }
    if spec.provenance:
        output_spec["provenance"] = dict(spec.provenance)
    return output_spec, output_root


def convert_v2_dataset(
    spec: V2DatasetSpec | str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    mode: str = "reference",
    report_path: Optional[str | os.PathLike[str]] = None,
) -> ConversionResult:
    """Convert a v2 spec to an independent reference or copy dataset.

    Args:
        spec: Loaded v2 spec or path to one.
        out: New or empty output directory; must not be inside the source root
            and must not be a symlink/non-empty directory.
        mode: ``"reference"`` (root points to source media; no media copy) or
            ``"copy"`` (media bytes copied to ``<out>/data``).
        report_path: Optional JSON report destination outside the source root;
            validated before any output is written.

    Returns:
        ConversionResult with the output spec path and the same logical
        fingerprints as direct adaptation.

    Raises:
        DatasetError: Invalid destination, source mutation detected or I/O
            failure.  Source files are never written.
    """
    if mode not in ("reference", "copy"):
        raise _conv_err(
            f"不支持的转换模式: {mode!r}",
            hint="仅支持 reference（仅索引/引用源媒体）或 copy（复制媒体）",
        )
    loaded = spec if isinstance(spec, V2DatasetSpec) else load_v2_spec(spec)
    out_resolved = _validate_out_path(out, loaded)
    dataset = build_v2_dataset(loaded)
    if dataset.splits and dataset.split_manifest is None:
        raise _conv_err(
            "内部错误：切分缺少规范清单元数据，拒绝写出裸 splits 映射",
            hint="只写唯一 v2 清单结构；不产生旧/裸格式",
        )
    planned_files, write_relations = _planned_outputs(dataset)
    report_resolved = _validate_report_path(report_path, dataset, out_resolved, planned_files)

    out_resolved.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        (out_resolved / "data").mkdir(exist_ok=True)
    record_rows = [record.to_dict() for record in dataset.records]
    _write_jsonl(out_resolved / "records.jsonl", record_rows)
    if dataset.splits:
        assert dataset.split_manifest is not None
        _write_json(out_resolved / "splits.json", dataset.split_manifest.to_dict())
    if write_relations:
        relation_rows = [relation.to_dict() for relation in dataset.relations]
        _write_jsonl(out_resolved / "relations.jsonl", relation_rows)
    if dataset.retrieval is not None:
        _write_jsonl(
            out_resolved / "query.jsonl",
            [{"sample_id": sample_id} for sample_id in dataset.retrieval.query_ids],
        )
        _write_jsonl(
            out_resolved / "gallery.jsonl",
            [{"sample_id": sample_id} for sample_id in dataset.retrieval.gallery_ids],
        )
    media_copied = _copy_media(dataset, out_resolved) if mode == "copy" else 0
    output_spec, output_root = _build_output_spec(dataset, out_resolved, mode, write_relations)
    out_spec_path = out_resolved / "dvx_dataset.yaml"
    _write_yaml(out_spec_path, output_spec)

    conversion_info: dict[str, Any] = {
        "mode": mode,
        "source_spec": str(loaded.spec_path),
        "source_root": str(loaded.root_path),
        "source_format": loaded.source.format,
        "source_layout": loaded.source.layout,
        "out_dir": str(out_resolved),
        "out_spec": str(out_spec_path),
        "copy_media": mode == "copy",
        "output_root": output_root,
        "media_copied": media_copied,
    }
    report_payload: dict[str, Any] = {
        "conversion": conversion_info,
        "fingerprints": dataset.fingerprints.to_dict(),
        "report": dataset.report,
        "warnings": [diagnostic.to_dict() for diagnostic in dataset.warnings],
        "errors": [],
    }
    if report_resolved is not None:
        report_text = (
            json.dumps(report_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        try:
            report_resolved.parent.mkdir(parents=True, exist_ok=True)
            with open(report_resolved, "x", encoding="utf-8") as handle:
                handle.write(report_text)
        except FileExistsError as exc:
            raise _conv_err(
                f"报告目标在写入前出现，拒绝覆盖: {report_resolved}",
                hint="报告排他新建；已有文件（包括空文件）不得覆盖",
            ) from exc
        except OSError as exc:
            raise _conv_err(f"无法写入报告 {report_resolved}: {exc}") from exc
    return ConversionResult(
        mode=mode,
        out_dir=str(out_resolved),
        spec_path=str(out_spec_path),
        report_path=str(report_resolved) if report_resolved is not None else None,
        fingerprints=dataset.fingerprints,
        dataset=dataset,
        warnings=dataset.warnings,
        report=report_payload,
    )
