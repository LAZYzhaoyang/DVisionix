# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 数据集体检工具（唯一 v2 读取；只读；旧 v1 spec 明确拒读）。
"""DVX v2 数据集体检工具（只读；契约 C-DATA-13 / CLI）。

对一份 ``version: 2`` 的 ``dvx_dataset.yaml`` 执行"读取 + 统计 + 可选切分/分组审计"，
不移动任何文件、不写源树：

- 基本信息：spec 派生的 data_type / source format/layout / root / 类别/任务表 /
  样本数与每类样本/目标数；
- 标注质量：
  - detection：框总数、每样本框数、空标注、跳过形状（v2 规范记录已严格校验越界/退化框）；
  - segmentation：多边形数、面积覆盖率估算、越界顶点、空标注、跳过形状/void；
  - classification / multi-task：目录型类别统计 + folder 未分类/root-loose 忽略计数；
  - LabelMe 尺寸：以 warn 模式收集全部 JSON 声明尺寸与图片实际尺寸不一致样本，计入
    ``quality`` 并作为 errors（退出码 1）；
  - 伪标签审计：LabelMe 的自动标注置信度计数/阈值过滤统计；``--pred-score-min``
    临时覆盖本次审计阈值（不改 spec 文件）；
- ``--split-preview``：显示 v2 切分（source/manifest/group_ratio）的 split 计数与报告；
- ``--group-audit``（或 spec 已配置 ``splits.group_by`` 自动启用）：按 dir/filename/meta
  或文件名启发式统计 group 跨 split；group_ratio 断言 0 跨 split，source/manifest 仅审计；
- ``--json``：同一份结果输出 JSON（stdout 只有 JSON）；
- ``--preset NAME --preset-root DIR``：公开数据集预设模式（非 DVX，行为保持）。

严重问题（spec/标注读取失败、未知类别、空数据、尺寸不一致等）退出码 1；warning 不影响
退出码。v1 spec 在 ``load_spec`` 处明确拒绝（无 v1 reader/回退/迁移，ADR-0018）。
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# 让 `python tools/check_dataset.py` 在仓库根目录之外也能 import 到本仓库的 dvisionix
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dvisionix.data.spec import V2DatasetSpec, build_v2_dataset, load_spec  # noqa: E402
from dvisionix.data.spec.grouping import (  # noqa: E402
    heuristic_filename_group,
    suggest_filename_regex,
)
from dvisionix.data.spec.v2.records import (  # noqa: E402
    BoxAnnotation,
    CanonicalRecord,
    PolygonAnnotation,
)
from dvisionix.data.spec.v2.schema import (  # noqa: E402
    infer_data_type as _infer_data_type,
)
from dvisionix.data.spec.v2.splits import _group_keys_for  # noqa: E402
from dvisionix.errors import (  # noqa: E402
    DatasetSpecError,
    DVisionixError,
    SplitError,
)

#: 浮点统计值的保留位数（只影响可读性，不影响判定）
ROUND_DIGITS = 6


def _score_threshold(raw: str) -> float:
    """argparse 类型：伪标签置信度阈值，必须是 [0, 1] 内的数字。"""
    try:
        value = float(raw)
    except ValueError as exc:  # pragma: no cover - argparse 会先拦截明显非法输入
        raise argparse.ArgumentTypeError(f"阈值必须是数字（收到 {raw!r}）") from exc
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"阈值必须在 [0, 1] 内（收到 {raw!r}）")
    return value


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="检查 DVX v2 数据集规格、标注质量与切分结果（只读）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--spec", default=None, help="version: 2 dvx_dataset.yaml 路径（与 --preset 二选一）"
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出（stdout 只有 JSON）")
    parser.add_argument(
        "--preset",
        default=None,
        metavar="NAME",
        help="公开数据集预设注册名（如 coco / voc_detection / cityscapes / ade20k / "
        "voc_segmentation），与 --spec 二选一",
    )
    parser.add_argument("--preset-root", default=None, metavar="DIR", help="--preset 的数据根目录")
    parser.add_argument(
        "--preset-split",
        default="train",
        choices=("train", "val"),
        help="--preset 使用的 split（train/val，由 train=True/False 推导）",
    )
    parser.add_argument("--preset-year", default=None, metavar="YEAR", help="--preset 的年份覆盖")
    parser.add_argument(
        "--split-preview",
        action="store_true",
        help="显示 v2 spec 切分的每个 split 样本数与（分类/多任务）每类分布",
    )
    parser.add_argument(
        "--pred-score-min",
        type=_score_threshold,
        default=None,
        metavar="FLOAT",
        help="临时覆盖 source.labelme.pred_score_min 做伪标签阈值审计（不改 spec 文件）",
    )
    parser.add_argument(
        "--group-audit",
        action="store_true",
        help="审计 group/session 跨 split（未配置 splits.group_by 时用文件名启发式）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口；返回进程退出码（0 通过 / 1 存在严重问题）。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.preset and args.spec:
        parser.error("--spec 与 --preset 不能同时使用（二选一）")
    if not args.preset and not args.spec:
        parser.error("必须提供 --spec（DVX 规格）或 --preset（公开数据集预设）")
    if args.preset:
        if not args.preset_root:
            parser.error("--preset 必须同时提供 --preset-root（预设数据根目录）")
        return _run_preset(args)

    try:
        spec = load_spec(args.spec)
    except DatasetSpecError as exc:
        return _report_fatal(args, os.path.abspath(args.spec), exc)
    try:
        spec = _apply_overrides(spec, args)
    except DVisionixError as exc:
        return _report_fatal(args, str(spec.spec_path), exc, spec=spec)
    try:
        dataset = build_v2_dataset(spec)
    except (DVisionixError, OSError) as exc:
        return _report_fatal(args, str(spec.spec_path), exc, spec=spec)
    try:
        report = _build_report(args, spec, dataset)
    except DVisionixError as exc:
        return _report_fatal(args, str(spec.spec_path), exc, spec=spec)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0 if report["ok"] else 1


def _apply_overrides(spec: V2DatasetSpec, args: argparse.Namespace) -> V2DatasetSpec:
    """Apply read-only audit overrides (pred-score threshold, size-check=warn)."""
    source = spec.source
    if args.pred_score_min is not None:
        if source.labelme is None:
            raise DatasetSpecError(
                "--pred-score-min 仅适用于 source.format=labelme 的数据集",
                hint="非 labelme 来源没有 pred_score 字段；去掉该参数或改用 labelme 规格",
            )
        source = dataclasses.replace(
            source,
            labelme=dataclasses.replace(source.labelme, pred_score_min=float(args.pred_score_min)),
        )
    if source.labelme is not None and source.labelme.image_size_check != "warn":
        source = dataclasses.replace(
            source,
            labelme=dataclasses.replace(source.labelme, image_size_check="warn"),
        )
    if source is spec.source:
        return spec
    return dataclasses.replace(spec, source=source)


def _report_fatal(
    args: argparse.Namespace,
    spec_path: str,
    exc: BaseException,
    spec: V2DatasetSpec | None = None,
) -> int:
    """输出致命错误（--json 时仍保证 stdout 是合法 JSON），返回 1。"""
    error = str(exc)
    payload: dict[str, Any] = {"ok": False, "spec_path": spec_path, "errors": [error]}
    if spec is not None:
        payload.update(
            {
                "root": str(spec.root_path),
                "data_type": _infer_data_type(spec.annotations, spec.tasks),
                "layout": spec.source.layout,
                "source_format": spec.source.format,
            }
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[check_dataset] 检查失败：\n{error}", file=sys.stderr)
        print("结论: 失败（退出码 1）", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# 公开数据集预设模式（非 DVX，行为保持）
# ---------------------------------------------------------------------------


def _run_preset(args: argparse.Namespace) -> int:
    """公开数据集预设模式入口：构建预设数据集 -> 校验 label 映射 -> 输出报告。"""
    from dvisionix.data import build_dataset

    preset = str(args.preset)
    root = args.preset_root
    build_cfg: dict[str, Any] = {"type": preset, "train": args.preset_split == "train"}
    if root is not None:
        build_cfg["root"] = root
    if args.preset_year is not None:
        build_cfg["year"] = args.preset_year
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dataset = build_dataset(build_cfg)
        report = _build_preset_report(args, dataset)
    except (DVisionixError, OSError, ImportError, KeyError) as exc:
        return _report_preset_fatal(args, preset, root, exc)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_preset_report(report)
    return 0 if report["ok"] else 1


def _report_preset_fatal(args: argparse.Namespace, preset: str, root: Any, exc: Exception) -> int:
    """输出预设模式的致命错误（--json 时 stdout 仍为合法 JSON），返回 1。"""
    payload: dict[str, Any] = {
        "ok": False,
        "preset": preset,
        "preset_root": root,
        "errors": [str(exc)],
        "warnings": [],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[check_dataset] 预设 {preset} 检查失败：\n{exc}", file=sys.stderr)
        print("结论: 失败（退出码 1）", file=sys.stderr)
    return 1


def _predicate_label_counts(
    dataset: Any, num_classes: int, ignore_index: Any, distribution: dict, errors: list
) -> tuple[set, int, str]:
    """统计预设标注的 label 分布，返回 (越界 label 集合, ignore 计数, 统计单位)。"""
    import numpy as np

    task_type = str(getattr(dataset, "task_type", "") or "")
    samples = list(getattr(dataset, "samples", []) or [])
    out_of_range: set = set()
    ignored = 0
    if task_type == "segmentation":
        for ref in samples:
            try:
                mask = dataset.load_mask(ref)
            except DVisionixError as exc:
                errors.append(f"mask 校验失败: {exc.message}")
                continue
            values, counts = np.unique(np.asarray(mask).reshape(-1), return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                value, count = int(value), int(count)
                if ignore_index is not None and value == int(ignore_index):
                    ignored += count
                elif 0 <= value < num_classes:
                    distribution[dataset.classes[value]] += count
                else:
                    out_of_range.add(value)
        return out_of_range, ignored, "pixels"

    unit = "instances" if task_type == "detection" else "samples"
    for ref in samples:
        labels = ref.get("labels") if task_type == "detection" else [ref.get("label")]
        if labels is None:
            continue
        for value in list(labels):
            if value is None:
                continue
            value = int(value)
            if 0 <= value < num_classes:
                distribution[dataset.classes[value]] += 1
            else:
                out_of_range.add(value)
    return out_of_range, ignored, unit


def _build_preset_report(args: argparse.Namespace, dataset: Any) -> dict:
    """组装预设模式的检查报告（可 JSON 序列化）。"""
    errors: list[str] = []
    warnings: list[str] = []
    classes = list(getattr(dataset, "classes", []) or [])
    num_classes = int(getattr(dataset, "num_classes", len(classes)))
    ignore_index = getattr(dataset, "ignore_index", None)
    raw_id_to_label = getattr(dataset, "raw_id_to_label", None)
    id2label = getattr(dataset, "id2label", None)
    label2id = getattr(dataset, "label2id", None)

    if not classes or id2label is None or label2id is None:
        errors.append("预设未暴露完整类别表（classes/id2label/label2id，BUG-048 契约）")
    elif num_classes != len(classes):
        errors.append(f"num_classes={num_classes} 与 classes 长度 {len(classes)} 不一致")

    distribution = {name: 0 for name in classes}
    out_of_range, ignored, unit = _predicate_label_counts(
        dataset, num_classes, ignore_index, distribution, errors
    )
    if out_of_range:
        allowed = f"0..{num_classes - 1}"
        if ignore_index is not None:
            allowed += f" 或 ignore_index={ignore_index}"
        errors.append(
            f"发现 {len(out_of_range)} 个越界/未映射 label id: "
            f"{sorted(out_of_range)[:20]}（合法范围 {allowed}）"
        )
    if not getattr(dataset, "samples", None):
        errors.append("未构造到任何样本")

    return {
        "ok": not errors,
        "preset": args.preset,
        "preset_root": args.preset_root,
        "split": args.preset_split,
        "dataset_type": str(getattr(dataset, "task_type", "") or ""),
        "num_classes": num_classes,
        "classes": classes,
        "id2label": id2label,
        "label2id": label2id,
        "raw_id_to_label": raw_id_to_label,
        "ignore_index": ignore_index,
        "total_samples": len(list(getattr(dataset, "samples", []) or [])),
        "class_distribution": distribution,
        "distribution_unit": unit,
        "ignored_pixels": ignored,
        "errors": errors,
        "warnings": _dedupe(warnings),
    }


def _print_preset_report(report: dict) -> None:
    """人类可读输出：类别表 / id 映射 / 类别分布 / 结论。"""
    print(
        f"[check_dataset] 预设数据集: {report['preset']} "
        f"(root={report['preset_root']}, split={report['split']}, "
        f"type={report['dataset_type']})"
    )
    id2label = report.get("id2label") or {}
    print(f"类别数: {report['num_classes']}")
    if id2label:
        pairs = [f"{int(index)}={name}" for index, name in sorted(id2label.items())]
        print("id2label: " + ", ".join(pairs[:30]) + (" ..." if len(pairs) > 30 else ""))
    raw_id_to_label = report.get("raw_id_to_label")
    if raw_id_to_label:
        pairs = [f"{int(raw)}->{int(label)}" for raw, label in sorted(raw_id_to_label.items())]
        print(
            "原生 id -> 连续 label id: "
            + ", ".join(pairs[:30])
            + (" ..." if len(pairs) > 30 else "")
        )
    print(f"样本数: {report['total_samples']}")
    unit = report["distribution_unit"]
    print(f"类别分布（{unit}）:")
    for name, count in report["class_distribution"].items():
        print(f"  {name}: {count}")
    if report.get("ignore_index") is not None:
        print(f"ignore_index: {report['ignore_index']}，忽略像素: {report['ignored_pixels']}")
    for warning in report["warnings"]:
        print(f"[warning] {warning}")
    for error in report["errors"]:
        print(f"[error] {error}", file=sys.stderr)
    if report["ok"]:
        print("结论: 通过（退出码 0）")
    else:
        print("结论: 失败（退出码 1）", file=sys.stderr)


# ---------------------------------------------------------------------------
# v2 报告组装
# ---------------------------------------------------------------------------


def _task_classes(spec: V2DatasetSpec) -> dict[str, tuple[str, ...]]:
    return {task.name: task.classes for task in spec.tasks}


def _record_label_name(spec: V2DatasetSpec, record: CanonicalRecord) -> Any:
    if record.class_id is None:
        return None
    if record.task is not None:
        names = _task_classes(spec).get(record.task, ())
    else:
        names = spec.classes
    return _label_name(names, record.class_id)


def _build_report(args: argparse.Namespace, spec: V2DatasetSpec, dataset: Any) -> dict:
    """组装完整报告（可 JSON 序列化）。"""
    errors: list[str] = []
    warnings: list[str] = []
    for diagnostic in dataset.warnings:
        warnings.append(diagnostic.message)

    records = list(dataset.records)
    if not records:
        errors.append("未读取到任何样本")

    classes_report = _classes_report(spec, dataset)
    warnings.extend(classes_report.pop("_warnings", []))

    quality = _quality_report(spec, dataset)
    warnings.extend(quality.pop("_warnings", []))
    size_mismatch_count = int(quality.get("image_size_mismatch_samples", 0) or 0)
    if size_mismatch_count:
        examples = list(quality.get("image_size_mismatch_examples") or [])[:3]
        detail = "；".join(
            f"{item['rel_path']}（JSON 声明 {item['declared']}，图片实际 {item['actual']}）"
            for item in examples
        )
        errors.append(
            f"发现 {size_mismatch_count} 个样本的 labelme JSON 声明尺寸与图片实际尺寸不一致"
            f"（标注坐标将整体错位；请修标/重导后重跑）: {detail}"
        )

    split_report = None
    if args.split_preview:
        split_report = _split_report(spec, dataset)

    configured_group = spec.splits is not None and spec.splits.group_by is not None
    audit_report = None
    if args.group_audit or configured_group:
        audit_report = _group_audit(spec, dataset)
        warnings.extend(audit_report["warnings"])
        errors.extend(audit_report["errors"])

    report = {
        "ok": not errors,
        "spec_path": str(spec.spec_path),
        "root": str(spec.root_path),
        "data_type": _infer_data_type(spec.annotations, spec.tasks),
        "source_format": spec.source.format,
        "layout": spec.source.layout,
        "ignore_index": spec.ignore_index,
        "num_classes": classes_report["num_classes"],
        "classes": classes_report,
        "total_samples": len(records),
        "quality": quality,
        "split_preview": split_report,
        "errors": errors,
        "warnings": _dedupe(warnings),
    }
    if audit_report is not None:
        report["group_audit"] = audit_report
    return report


def _classes_report(spec: V2DatasetSpec, dataset: Any) -> dict:
    """统计类别表、每类样本数/目标数与缺失类别。"""
    warnings: list[str] = []
    records = list(dataset.records)
    data_type = _infer_data_type(spec.annotations, spec.tasks)
    if data_type == "multi_task_classification":
        task_reports = []
        total_classes = 0
        for task in spec.tasks:
            counts = {name: 0 for name in task.classes}
            for record in records:
                if record.task != task.name or record.class_id is None:
                    continue
                name = _label_name(task.classes, record.class_id)
                counts[name] = counts.get(name, 0) + 1
            missing = [name for name, count in counts.items() if count == 0]
            warnings.extend(f"任务 {task.name} 的类别 {name} 没有样本" for name in missing)
            task_reports.append(
                {
                    "name": task.name,
                    "path": task.path,
                    "num_classes": len(task.classes),
                    "per_class_samples": counts,
                    "per_class_objects": {},
                    "missing": missing,
                }
            )
            total_classes += len(task.classes)
        return {
            "num_classes": total_classes,
            "per_class_samples": {},
            "per_class_objects": {},
            "missing": [
                f"{item['name']}:{name}" for item in task_reports for name in item["missing"]
            ],
            "tasks": task_reports,
            "_warnings": warnings,
        }

    names = spec.classes
    if data_type == "classification":
        counts = {name: 0 for name in names}
        unlabeled = 0
        for record in records:
            if record.class_id is None:
                unlabeled += 1
                continue
            counts[_label_name(names, record.class_id)] += 1
        if unlabeled:
            warnings.append(f"{unlabeled} 个分类样本没有 label")
        missing = [name for name, count in counts.items() if count == 0]
        warnings.extend(f"类别 {name} 没有样本" for name in missing)
        return {
            "num_classes": len(names),
            "per_class_samples": counts,
            "per_class_objects": {},
            "missing": missing,
            "_warnings": warnings,
        }

    objects = {name: 0 for name in names}
    for record in records:
        annotations = record.annotations or ()
        if data_type == "detection":
            for item in annotations:
                if isinstance(item, BoxAnnotation):
                    objects[_label_name(names, item.class_id)] += 1
        else:
            for item in annotations:
                if isinstance(item, PolygonAnnotation) and not item.ignore:
                    if item.class_id is not None:
                        objects[_label_name(names, item.class_id)] += 1
    missing = [name for name, count in objects.items() if count == 0]
    if data_type == "segmentation" and names:
        # 背景类由栅格化填充，不要求有形状
        missing = [name for name in missing if name != names[0]]
    warnings.extend(f"类别 {name} 没有目标" for name in missing)
    return {
        "num_classes": len(names),
        "per_class_samples": {},
        "per_class_objects": objects,
        "missing": missing,
        "_warnings": warnings,
    }


def _source_count(dataset: Any, key: str, default: Any = 0) -> Any:
    return dataset.report.get("source", {}).get("counts", {}).get(key, default)


def _image_size_mismatch_stats(dataset: Any) -> dict:
    count = int(_source_count(dataset, "image_size_mismatch_samples", 0) or 0)
    raw = _source_count(dataset, "image_size_mismatches", []) or []
    examples = [
        {
            "rel_path": item.get("rel_path"),
            "declared": item.get("declared"),
            "actual": item.get("actual"),
        }
        for item in list(raw)[:10]
    ]
    return {
        "image_size_mismatch_samples": count,
        "image_size_mismatch_examples": examples,
    }


def _skipped_stats(dataset: Any) -> tuple[int, int]:
    total = 0
    samples = 0
    for record in dataset.records:
        meta = dataset.native_meta.get(record.sample_id, {})
        skipped = int(meta.get("skipped_shapes", 0) or 0)
        if skipped:
            total += skipped
            samples += 1
    return total, samples


def _image_counts(dataset: Any) -> int:
    return sum(
        1
        for record in dataset.records
        if dataset.native_meta.get(record.sample_id, {}).get("image_data_present")
    )


def _quality_report(spec: V2DatasetSpec, dataset: Any) -> dict:
    """按数据类型统计标注质量；不适用时返回空量指标。"""
    data_type = _infer_data_type(spec.annotations, spec.tasks)
    source_counts = dataset.report.get("source", {}).get("counts", {})
    warnings: list[str] = []
    skipped, samples_with_skipped = _skipped_stats(dataset)
    common = {
        "applicable": spec.source.labelme is not None,
        "source_format": spec.source.format,
        "skipped_shapes": skipped,
        "samples_with_skipped_shapes": samples_with_skipped,
        "samples_with_image_data": _image_counts(dataset),
        **_image_size_mismatch_stats(dataset),
        "ignored_root_loose_images": source_counts.get("skipped_root_loose_images", 0),
        "ignored_unclassified_images": source_counts.get("skipped_unclassified_images", 0),
        "ignored_unclassified_images_by_task": dict(
            source_counts.get("skipped_unclassified_images_by_task", {})
        ),
    }
    if data_type == "detection":
        boxes_per_sample: list[int] = []
        total_boxes = 0
        empty_samples = 0
        for record in dataset.records:
            boxes = [item for item in (record.annotations or ()) if isinstance(item, BoxAnnotation)]
            boxes_per_sample.append(len(boxes))
            total_boxes += len(boxes)
            if not boxes:
                empty_samples += 1
        histogram: dict[str, int] = {}
        for count in sorted(set(boxes_per_sample)):
            histogram[str(count)] = boxes_per_sample.count(count)
        quality = {
            "kind": "detection",
            **common,
            "total_boxes": total_boxes,
            "samples_without_boxes": empty_samples,
            "box_count": _distribution(boxes_per_sample, as_int=True),
            "box_count_histogram": histogram,
            # v2 canonical box validation rejects out-of-bounds/degenerate boxes at read time.
            "out_of_bounds_boxes": 0,
            "samples_with_out_of_bounds": 0,
            "degenerate_boxes": 0,
            "missing_image_size_samples": 0,
        }
    elif data_type == "segmentation":
        polygons_per_sample: list[int] = []
        coverage: list[float] = []
        oob_vertices = 0
        samples_with_oob = 0
        empty_samples = 0
        for record in dataset.records:
            polygons = [
                item
                for item in (record.annotations or ())
                if isinstance(item, PolygonAnnotation) and not item.ignore
            ]
            polygons_per_sample.append(len(polygons))
            if not polygons:
                empty_samples += 1
            area = sum(_polygon_area(polygon.points) for polygon in polygons)
            if record.media.height and record.media.width:
                coverage.append(area / float(record.media.height * record.media.width))
            sample_oob = 0
            for polygon in polygons:
                for x, y in polygon.points:
                    if x < 0 or y < 0 or x > record.media.width or y > record.media.height:
                        oob_vertices += 1
                        sample_oob += 1
            if sample_oob:
                samples_with_oob += 1
        over_one = sum(1 for value in coverage if value > 1.0)
        if oob_vertices:
            warnings.append(f"发现 {oob_vertices} 个越界多边形顶点（共 {samples_with_oob} 个样本）")
        if over_one:
            warnings.append(
                f"{over_one} 个样本的多边形面积和超过图像面积（覆盖率为估算值，重叠部分重复计入）"
            )
        quality = {
            "kind": "segmentation",
            **common,
            "total_polygons": sum(polygons_per_sample),
            "samples_without_polygons": empty_samples,
            "polygon_count": _distribution(polygons_per_sample, as_int=True),
            "pixel_coverage": _distribution(coverage),
            "samples_coverage_gt_one": over_one,
            "out_of_bounds_vertices": oob_vertices,
            "samples_with_out_of_bounds": samples_with_oob,
            "missing_image_size_samples": 0,
        }
    else:
        quality = {
            "kind": "folder_per_class",
            **common,
            "applicable": False,
            "skipped_shapes": 0,
            "samples_with_skipped_shapes": 0,
            "samples_with_image_data": 0,
            "missing_image_size_samples": 0,
        }

    if spec.source.labelme is not None:
        quality["pseudo_labels"] = _pseudo_label_report(spec, dataset)
    quality["_warnings"] = warnings
    return quality


def _pseudo_label_report(spec: V2DatasetSpec, dataset: Any) -> dict:
    """LabelMe 伪标签审计（来自源原生 meta；阈值过滤只读）。"""
    options = spec.source.labelme
    assert options is not None
    samples_with_score = 0
    samples_with_dropped = 0
    shapes_with_score = 0
    shapes_dropped = 0
    for record in dataset.records:
        meta = dataset.native_meta.get(record.sample_id, {})
        total = int(meta.get("pseudo_total", 0) or 0)
        dropped = int(meta.get("pseudo_dropped", 0) or 0)
        if total:
            samples_with_score += 1
        if dropped:
            samples_with_dropped += 1
        shapes_with_score += total
        shapes_dropped += dropped
    total_samples = len(dataset.records)
    shapes_kept = shapes_with_score - shapes_dropped
    return {
        "applicable": True,
        "field": options.pred_score_field,
        "threshold": options.pred_score_min,
        "samples_total": total_samples,
        "samples_with_score": samples_with_score,
        "samples_with_score_ratio": _round(
            samples_with_score / total_samples if total_samples else 0.0
        ),
        "samples_partially_dropped": samples_with_dropped,
        "shapes_with_score": shapes_with_score,
        "shapes_dropped": shapes_dropped,
        "shapes_kept": shapes_kept,
        "kept_ratio": _round(shapes_kept / shapes_with_score if shapes_with_score else 1.0),
    }


def _group_stats_from_keys(keys: Mapping[str, str], splits: Mapping[str, Sequence[str]]) -> dict:
    """Compute group distribution/cross-split stats from sample-ID splits."""
    split_of = {sample_id: name for name, ids in splits.items() for sample_id in ids}
    group_splits: dict[str, set[str]] = {}
    group_sizes: dict[str, int] = {}
    for sample_id, key in keys.items():
        group_sizes[key] = group_sizes.get(key, 0) + 1
        if sample_id in split_of:
            group_splits.setdefault(key, set()).add(split_of[sample_id])
    cross = sorted(
        (key for key, hit in group_splits.items() if len(hit) > 1),
        key=lambda key: (-group_sizes.get(key, 0), key),
    )
    sizes = list(group_sizes.values())
    distribution = {
        "min": min(sizes) if sizes else 0,
        "median": statistics.median(sizes) if sizes else 0,
        "mean": round(sum(sizes) / len(sizes), 6) if sizes else 0,
        "max": max(sizes) if sizes else 0,
    }
    if isinstance(distribution["median"], float) and distribution["median"].is_integer():
        distribution["median"] = int(distribution["median"])
    per_split: dict[str, dict[str, int]] = {}
    for name, ids in splits.items():
        present = {keys[sample_id] for sample_id in ids if sample_id in keys}
        per_split[name] = {"samples": len(list(ids)), "groups": len(present)}
    return {
        "total_groups": len(group_sizes),
        "group_size": distribution,
        "splits": per_split,
        "cross_split": len(cross),
        "cross_split_samples": sum(group_sizes.get(key, 0) for key in cross),
        "examples": [
            {
                "group": key,
                "splits": sorted(group_splits.get(key, set())),
                "samples": group_sizes.get(key, 0),
            }
            for key in cross[:5]
        ],
    }


def _group_audit(spec: V2DatasetSpec, dataset: Any) -> dict:
    """近重复 / group 审计（v2；只读）。"""
    config = spec.splits
    configured = config is not None and config.group_by is not None
    report: dict[str, Any] = {
        "source": "configured" if configured else "heuristic",
        "mode": None,
        "regex": None,
        "total_samples": len(dataset.records),
        "total_groups": 0,
        "group_size": {},
        "splits": {},
        "cross_split_groups": 0,
        "cross_split_samples": 0,
        "examples": [],
        "suggested_regex": suggest_filename_regex([record.media.uri for record in dataset.records]),
        "errors": [],
        "warnings": [],
    }
    if not dataset.records:
        report["warnings"].append("没有样本，跳过近重复 / group 审计")
        return report
    if configured:
        assert config is not None and config.group_by is not None
        report["mode"] = config.group_by
        report["regex"] = config.group_regex
        try:
            keys, group_warnings = _group_keys_for(
                spec,
                dataset.records,
                mode=config.group_by,
                regex=config.group_regex,
                native_meta=dataset.native_meta,
            )
        except SplitError as exc:
            report["errors"].append(f"group 审计失败: {exc}")
            return report
        report["warnings"].extend(item.message for item in group_warnings)
    else:
        report["mode"] = "filename（启发式，spec 未配置 splits.group_by）"
        keys = {
            record.sample_id: heuristic_filename_group(record.media.uri)
            for record in dataset.records
        }
    stats = _group_stats_from_keys(keys, dataset.splits)
    report["total_groups"] = int(stats["total_groups"])
    report["group_size"] = dict(stats["group_size"])
    report["splits"] = dict(stats["splits"])
    report["cross_split_groups"] = int(stats["cross_split"])
    report["cross_split_samples"] = int(stats["cross_split_samples"])
    report["examples"] = list(stats["examples"])

    cross_groups = report["cross_split_groups"]
    if cross_groups:
        message = (
            f"近重复分组下有 {cross_groups} 个 group 跨 split"
            f"（涉及 {report['cross_split_samples']} 个样本）；"
            f"示例 group={[item['group'] for item in report['examples'][:3]]}"
        )
        if configured and config is not None and config.type == "group_ratio":
            report["errors"].append(
                f"{message}（splits.group_by={config.group_by!r} 断言 0 跨 split 失败）"
            )
        elif configured:
            report["warnings"].append(
                f"{message}（切分类型={config.type!r}，source/manifest 归属由用户决定，仅报告）"
            )
        else:
            report["warnings"].append(
                f"{message}；若确认同源，建议配置 splits.group_by: filename"
                f"（可选 group_regex: {report['suggested_regex']}）强制同组不跨 split"
            )
    return report


def _per_class_by_split(spec: V2DatasetSpec, dataset: Any, split: str) -> dict[str, int]:
    data_type = _infer_data_type(spec.annotations, spec.tasks)
    if data_type not in ("classification", "multi_task_classification"):
        return {}
    by_id = {record.sample_id: record for record in dataset.records}
    counts: dict[str, int] = {}
    for sample_id in dataset.splits.get(split, ()):
        record = by_id.get(sample_id)
        if record is None or record.class_id is None:
            continue
        name = _record_label_name(spec, record)
        if isinstance(name, str):
            key = f"{record.task}:{name}" if record.task else name
            counts[key] = counts.get(key, 0) + 1
    return counts


def _split_report(spec: V2DatasetSpec, dataset: Any) -> dict:
    """v2 切分预览（来自已解析的 canonical dataset）。"""
    if spec.splits is None:
        return {
            "configured": False,
            "ok": True,
            "mode": None,
            "seed": None,
            "stratify": None,
            "total": len(dataset.records),
            "splits": {},
            "warnings": ["spec 未配置 splits，已跳过切分预览"],
            "error": None,
        }
    split_report = dataset.report.get("splits", {})
    warnings = [item.get("message", "") for item in split_report.get("warnings", []) if item]
    groups = split_report.get("groups")
    splits = {
        name: {
            "count": len(ids),
            "per_class": _per_class_by_split(spec, dataset, name),
        }
        for name, ids in dataset.splits.items()
    }
    return {
        "configured": True,
        "ok": True,
        "mode": spec.splits.type,
        "seed": split_report.get("seed"),
        "stratify": spec.splits.stratify,
        "total": len(dataset.records),
        "splits": splits,
        "groups": groups,
        "warnings": warnings,
        "error": None,
    }


# ---------------------------------------------------------------------------
# 人类可读输出
# ---------------------------------------------------------------------------


def _print_report(report: dict) -> None:
    """把报告打印为多段中文文本。"""
    print("DVX 数据集检查")
    print(f"  规格文件: {report['spec_path']}")
    print(
        f"  数据类型: {report['data_type']}    "
        f"来源: {report['source_format']}/{report['layout']}"
    )
    if report["data_type"] == "segmentation":
        print(f"  ignore_index: {report['ignore_index']}")
    print(f"  根目录: {report['root']}")
    print(f"  类别数: {report['num_classes']}")
    print(f"  样本总数: {report['total_samples']}")

    classes = report["classes"]
    if classes.get("tasks"):
        for task in classes["tasks"]:
            print(f"  任务 {task['name']}（{task['path']}）：{task['num_classes']} 类")
            for name, count in task["per_class_samples"].items():
                print(f"    {name}: {count}")
    elif report["data_type"] == "classification":
        print("  每类样本数:")
        for name, count in classes["per_class_samples"].items():
            ratio = count / report["total_samples"] if report["total_samples"] else 0.0
            print(f"    {name}: {count} ({ratio:.1%})")
    elif report["data_type"] in ("detection", "segmentation"):
        print("  每类目标数:")
        for name, count in classes["per_class_objects"].items():
            print(f"    {name}: {count}")

    _print_quality(report["quality"], report["data_type"])
    if report["split_preview"] is not None:
        _print_split_preview(report["split_preview"])
    if report.get("group_audit") is not None:
        _print_group_audit(report["group_audit"])

    warnings = report["warnings"]
    if warnings:
        print(f"警告（{len(warnings)}）:")
        for item in warnings:
            print(f"  - {item}")
    if report["errors"]:
        print(f"错误（{len(report['errors'])}）:")
        for item in report["errors"]:
            print(f"  - {item}")
    print("结论: " + ("通过" if report["ok"] else "失败（存在严重问题）"))


def _print_quality(quality: dict, data_type: str) -> None:
    """打印标注质量段落。"""
    if data_type not in ("detection", "segmentation"):
        print("标注质量: 无（folder_per_class 目录型分类没有独立标注文件）")
        loose = quality.get("ignored_root_loose_images", 0)
        unclassified = quality.get("ignored_unclassified_images", 0)
        if loose or unclassified:
            print(
                f"  忽略的非类别图片: root-loose={loose}，unclassified={unclassified}（按 v1 语义保留有效样本）"
            )
        return
    print("标注质量:")
    if data_type == "detection":
        dist = quality["box_count"]
        print(f"  检测框总数: {quality['total_boxes']}")
        print(
            "  每样本框数: "
            f"min={dist['min']} median={dist['median']} mean={dist['mean']} max={dist['max']}"
        )
        histogram = ", ".join(
            f"{key}={value}" for key, value in quality["box_count_histogram"].items()
        )
        print(f"  框数分布: {histogram}")
        print(f"  空 shapes 样本: {quality['samples_without_boxes']}")
        print("  越界/退化框: 0（v2 规范记录严格拒绝非法框）")
        print(f"  内嵌 imageData 样本: {quality['samples_with_image_data']}")
    else:
        dist = quality["polygon_count"]
        coverage = quality["pixel_coverage"]
        print(f"  多边形总数: {quality['total_polygons']}")
        print(
            "  每样本多边形数: "
            f"min={dist['min']} median={dist['median']} mean={dist['mean']} max={dist['max']}"
        )
        print(
            "  像素覆盖率（按多边形面积估算）: "
            f"mean={coverage['mean']} min={coverage['min']} max={coverage['max']}"
        )
        print(f"  覆盖率 > 1 的样本: {quality['samples_coverage_gt_one']}")
        print(f"  空 polygons 样本: {quality['samples_without_polygons']}")
        print(
            f"  越界顶点: {quality['out_of_bounds_vertices']}"
            f"（涉及 {quality['samples_with_out_of_bounds']} 个样本）"
        )
        print(f"  内嵌 imageData 样本: {quality['samples_with_image_data']}")
    mismatch_count = int(quality.get("image_size_mismatch_samples", 0) or 0)
    print(f"  JSON 声明尺寸与图片实际尺寸不一致样本: {mismatch_count}")
    for item in (quality.get("image_size_mismatch_examples") or [])[:3]:
        print(
            f"    - {item['rel_path']}: JSON 声明 {item['declared']}，" f"图片实际 {item['actual']}"
        )
    print(
        f"  跳过的形状: {quality['skipped_shapes']}"
        f"（涉及 {quality['samples_with_skipped_shapes']} 个样本）"
    )
    pseudo = quality.get("pseudo_labels")
    if isinstance(pseudo, Mapping):
        field = pseudo["field"]
        threshold = pseudo["threshold"]
        print("  伪标签（自动标注置信度）:")
        threshold_text = "未启用（全部保留）" if threshold is None else f">= {threshold}"
        print(f"    字段: {field}    阈值: {threshold_text}")
        print(
            f"    带 {field} 的样本: {pseudo['samples_with_score']}/{pseudo['samples_total']}"
            f"（{pseudo['samples_with_score_ratio']:.1%}）"
        )
        line = (
            f"    带 {field} 的形状: {pseudo['shapes_with_score']}"
            f"，阈值过滤后保留 {pseudo['shapes_kept']}"
            f"（{pseudo['kept_ratio']:.1%}）"
        )
        line += f"，丢弃 {pseudo['shapes_dropped']}"
        if pseudo["samples_partially_dropped"]:
            line += f"（涉及 {pseudo['samples_partially_dropped']} 个样本）"
        print(line)


def _print_split_preview(split: dict) -> None:
    """打印切分预览段落。"""
    if not split["configured"]:
        print("切分预览: 未配置（spec.splits 为空）")
        return
    if not split["ok"]:
        print("切分预览: 失败")
        print(f"  {split['error']}")
        return
    print("切分预览:")
    detail = f"  类型: {split['mode']}"
    if split["seed"] is not None:
        detail += f"（seed={split['seed']}"
        detail += f"，stratify={split['stratify']}）" if split["stratify"] else "）"
    print(detail)
    for name, info in split["splits"].items():
        print(f"  {name}: {info['count']} 个样本")
        if info["per_class"]:
            per_class = ", ".join(f"{key}={value}" for key, value in info["per_class"].items())
            print(f"    每类分布: {per_class}")
    groups = split.get("groups")
    if isinstance(groups, Mapping):
        detail = f"  模式: {groups.get('mode')}"
        if groups.get("regex"):
            detail += f"（group_regex={groups['regex']}）"
        print("  group 切分: " + detail)
        print(f"    group 数: {groups.get('groups')}")
        per_split = groups.get("per_split") or {}
        if per_split:
            counts = ", ".join(f"{name}={value}" for name, value in per_split.items())
            print(f"    各 split group 数: {counts}")
        cross = int(groups.get("cross_split", 0) or 0)
        if cross:
            print(
                f"    跨 split 的 group: {cross}" f"（{groups.get('cross_split_samples')} 个样本）"
            )
        else:
            print("    跨 split 的 group: 0（断言通过）")
    warnings = split["warnings"]
    if warnings:
        print(f"  切分警告（{len(warnings)}）:")
        for item in warnings:
            print(f"    - {item}")
    else:
        print("  切分警告: 无")


def _print_group_audit(audit: dict) -> None:
    """打印近重复 / group 审计段落。"""
    print("近重复 / group 审计:")
    print(
        f"  分组来源: {'spec.splits.group_by' if audit['source'] == 'configured' else '文件名启发式'}"
    )
    detail = f"  分组依据: {audit['mode']}"
    if audit.get("regex"):
        detail += f"（group_regex={audit['regex']}）"
    print(detail)
    print(f"  样本数: {audit['total_samples']}    group 数: {audit['total_groups']}")
    size = audit.get("group_size") or {}
    if size:
        print(
            "  group 大小: "
            f"min={size.get('min')} median={size.get('median')} "
            f"mean={size.get('mean')} max={size.get('max')}"
        )
    per_split = audit.get("splits") or {}
    if per_split:
        counts = ", ".join(
            f"{name}={info.get('samples')} 样本/{info.get('groups')} group"
            for name, info in per_split.items()
        )
        print(f"  各 split: {counts}")
        cross = int(audit.get("cross_split_groups", 0) or 0)
        if cross:
            print(
                f"  跨 split 的 group: {cross}"
                f"（涉及 {audit.get('cross_split_samples')} 个样本）"
            )
            examples = ", ".join(
                f"{item['group']!r}->{item['splits']}" for item in audit.get("examples", [])[:3]
            )
            if examples:
                print(f"    示例: {examples}")
        else:
            print("  跨 split 的 group: 0")
    if audit["source"] != "configured":
        print(f"  建议: splits.group_by: filename；可选 group_regex: {audit['suggested_regex']}")
    for item in audit.get("warnings", []):
        print(f"  审计警告: {item}")
    for item in audit.get("errors", []):
        print(f"  审计错误: {item}")


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _label_name(names: Sequence[str], index: int) -> str:
    """把类别 id 映射为名字；越界时返回可读占位符。"""
    if 0 <= index < len(names):
        return names[index]
    return f"<label:{index}>"


def _polygon_area(polygon: Any) -> float:
    """用鞋带公式计算多边形面积（像素²，取绝对值；少于 3 点记 0）。"""
    points = list(polygon)
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, point in enumerate(points):
        x1, y1 = float(point[0]), float(point[1])
        nxt = points[(index + 1) % len(points)]
        x2, y2 = float(nxt[0]), float(nxt[1])
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _distribution(values: Iterable[float], *, as_int: bool = False) -> dict[str, float | int]:
    """返回 min / median / mean / max / count（空序列返回全 0）。"""

    def _cast(value: float) -> float | int:
        rounded = _round(value)
        if as_int and float(rounded).is_integer():
            return int(rounded)
        return rounded

    items = [float(value) for value in values]
    if not items:
        return {"min": 0, "median": 0, "mean": 0, "max": 0, "count": 0}
    return {
        "min": _cast(min(items)),
        "median": _cast(statistics.median(items)),
        "mean": _cast(sum(items) / len(items)),
        "max": _cast(max(items)),
        "count": len(items),
    }


def _round(value: float) -> float:
    """把浮点统计值四舍五入到固定小数位。"""
    return round(float(value), ROUND_DIGITS)


def _dedupe(items: Sequence[str]) -> list[str]:
    """按首次出现顺序去重。"""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
