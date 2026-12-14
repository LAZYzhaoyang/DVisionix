# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX 数据集体检工具（契约 P1-9）。
"""DVX 数据集体检工具（契约 P1-9）。

对一份 ``dvx_dataset.yaml`` 执行"扫描 + 统计 + 可选切分预览"，只读，不移动任何文件：

- 基本信息：data_type / layout / root / 类别数 / 样本总数 / 每类样本数（检测、分割为
  每类目标数）。
- 标注质量：
  - detection：框总数、每样本框数分布、空 shapes、越界框、退化框、跳过形状；
  - segmentation：多边形数、按多边形面积估算的像素覆盖率、越界顶点、空 polygons、
    跳过形状；
  - classification：目录型数据无独立标注，只报告跳过形状为 0。
- ``--split-preview``：按 ``spec.splits`` 调用 ``build_splits``，打印每个 split 的样本数、
  每类分布与 warning。
- 伪标签审计（``BUG-012``）：labelme 数据输出「带自动标注置信度的样本/形状比例」；
  ``--pred-score-min FLOAT`` 临时覆盖 ``parse.labelme.pred_score_min`` 做阈值审计
  （不改 spec 文件），并报告阈值过滤后的保留比例。
- 近重复 / group 审计（``BUG-013``）：``--group-audit``（或 spec 已配置
  ``splits.group_by`` 时自动启用）按 group/session 统计近重复组与「跨 split 的 group」。
  未配置 ``splits.group_by`` 时用文件名启发式，**只报告不失败**；配置了
  ``splits.group_by`` 时 ratio 模式断言 0 跨 split（违反计 error），dir/list 模式仅报告。
- 尺寸一致性（``BUG-052``）：比对 labelme JSON 的 ``imageWidth/imageHeight`` 与图片实际
  尺寸；体检模式强制以 ``warn`` 扫描收集**全部**不一致样本，写入
  ``quality["image_size_mismatch_samples"]`` / ``image_size_mismatch_examples``，
  计入 errors 并返回退出码 1。
- ``--json``：把同一份结果输出为 JSON（stdout 只有 JSON）。
- ``--preset NAME --preset-root DIR``：公开数据集预设模式（BUG-048）——构建预设数据集并
  校验所有 label ∈ ``[0, num_classes)``（分割额外允许 ``ignore_index``），输出
  ``id2label`` / 原生 id → 连续 label id 映射与类别分布；越界/未映射 id 退出码 1。

严重问题（spec/标注扫描失败、未知类别、类别表为空、切分为空 train、JSON 声明尺寸与图片
实际尺寸不一致等）会以退出码 1 结束；缺 JSON 的图片会被跳过并告警、warning 均不影响退出码。

用法::

    python tools/check_dataset.py --spec project/data/det/dvx_dataset.yaml
    python tools/check_dataset.py --spec project/data/cls/dvx_dataset.yaml --split-preview
    python tools/check_dataset.py --spec project/data/seg/dvx_dataset.yaml --json
    python tools/check_dataset.py --spec project/data/det/dvx_dataset.yaml --pred-score-min 0.5
    python tools/check_dataset.py --spec project/data/det/dvx_dataset.yaml --group-audit
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys
from typing import Any, Iterable, Mapping, Sequence

# 让 `python tools/check_dataset.py` 在仓库根目录之外也能 import 到本仓库的 dvisionix
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dvisionix.data.spec.grouping import (  # noqa: E402
    compute_group_stats,
    heuristic_filename_group,
    resolve_group_keys,
    suggest_filename_regex,
)
from dvisionix.data.spec.scan import SampleRef, scan_samples  # noqa: E402
from dvisionix.data.spec.schema import DVXDatasetSpec, load_spec  # noqa: E402
from dvisionix.data.spec.split import build_splits  # noqa: E402
from dvisionix.errors import (  # noqa: E402
    AnnotationError,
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
        description="检查 DVX 数据集规格、标注质量与切分结果（只读）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--spec", default=None, help="dvx_dataset.yaml 路径（与 --preset 二选一）")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出（stdout 只有 JSON）")
    # BUG-048：公开数据集预设模式，复用同一套 label 越界/映射校验
    parser.add_argument(
        "--preset",
        default=None,
        metavar="NAME",
        help="公开数据集预设注册名（如 coco / voc_detection / cityscapes / ade20k / "
        "voc_segmentation），与 --spec 二选一",
    )
    parser.add_argument(
        "--preset-root",
        default=None,
        metavar="DIR",
        help="--preset 的数据根目录（预设 root）",
    )
    parser.add_argument(
        "--preset-split",
        default="train",
        choices=("train", "val"),
        help="--preset 使用的 split（train/val，由 train=True/False 推导）",
    )
    parser.add_argument(
        "--preset-year",
        default=None,
        metavar="YEAR",
        help="--preset 的年份覆盖（COCO/VOC 的 year 参数）",
    )
    parser.add_argument(
        "--split-preview",
        action="store_true",
        help="按 spec.splits 构建切分并打印每个 split 的样本数与每类分布",
    )
    parser.add_argument(
        "--pred-score-min",
        type=_score_threshold,
        default=None,
        metavar="FLOAT",
        help="临时覆盖 parse.labelme.pred_score_min 做伪标签阈值审计（不改 spec 文件）",
    )
    parser.add_argument(
        "--group-audit",
        action="store_true",
        help="按 group/session 审计近重复泄漏（未配置 splits.group_by 时用文件名启发式）",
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
    if args.pred_score_min is not None:
        # 只影响本次审计的扫描行为，不写回 spec 文件（DR-DATA-03 只读）
        spec.parse.labelme_pred_score_min = float(args.pred_score_min)
    # BUG-052：体检必须统计「JSON 声明尺寸 vs 图片实际尺寸」不一致的**全部**样本；spec 为
    # error（默认）时扫描会在首个不一致处中断，因此本次进程内改用 warn 扫描，
    # 不一致随后计入 errors 并使退出码为 1（不写回 spec 文件）。
    if spec.parse.labelme_image_size_check != "warn":
        spec.parse.labelme_image_size_check = "warn"

    try:
        refs = scan_samples(spec)
    except (DatasetSpecError, AnnotationError) as exc:
        return _report_fatal(args, spec.spec_path, exc, spec=spec)

    try:
        report = _build_report(
            spec,
            refs,
            split_preview=args.split_preview,
            group_audit=args.group_audit,
        )
    except DVisionixError as exc:
        return _report_fatal(args, spec.spec_path, exc, spec=spec)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 0 if report["ok"] else 1


def _report_fatal(
    args: argparse.Namespace,
    spec_path: str,
    exc: DVisionixError,
    spec: DVXDatasetSpec | None = None,
) -> int:
    """输出致命错误（--json 时仍保证 stdout 是合法 JSON），返回 1。"""
    error = str(exc)
    payload: dict[str, Any] = {
        "ok": False,
        "spec_path": spec_path,
        "errors": [error],
    }
    if spec is not None:
        payload.update(
            {
                "root": spec.root,
                "data_type": spec.data_type,
                "layout": spec.layout,
            }
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[check_dataset] 检查失败：\n{error}", file=sys.stderr)
        print("结论: 失败（退出码 1）", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# 公开数据集预设模式（BUG-048）
# ---------------------------------------------------------------------------


def _run_preset(args: argparse.Namespace) -> int:
    """公开数据集预设模式入口：构建预设数据集 -> 校验 label 映射 -> 输出报告。"""
    from dvisionix.data import build_dataset
    from dvisionix.errors import DVisionixError

    preset = str(args.preset)
    root = args.preset_root
    build_cfg: dict[str, Any] = {"type": preset, "train": args.preset_split == "train"}
    if root is not None:
        build_cfg["root"] = root
    if args.preset_year is not None:
        build_cfg["year"] = args.preset_year
    try:
        # pycocotools 等第三方加载器会向 stdout 打印日志；--json 契约要求 stdout 只有 JSON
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

    report = {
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
    return report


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
# 报告组装
# ---------------------------------------------------------------------------


def _build_report(
    spec: DVXDatasetSpec,
    refs: list[SampleRef],
    split_preview: bool,
    group_audit: bool = False,
) -> dict:
    """组装完整报告（可 JSON 序列化）。"""
    errors: list[str] = []
    warnings: list[str] = []
    if not refs:
        errors.append("未扫描到任何样本")

    classes_report = _classes_report(spec, refs)
    warnings.extend(classes_report.pop("_warnings", []))

    quality = _quality_report(spec, refs)
    warnings.extend(quality.pop("_warnings", []))
    # BUG-052：JSON 声明尺寸与图片实际尺寸不一致 → 计入 errors（退出码非 0）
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
    if quality.get("applicable"):
        # 伪标签审计只对 labelme 布局（检测/分割）有意义（BUG-012）
        quality["pseudo_labels"] = _pseudo_label_report(spec, refs)

    split_report = None
    if split_preview:
        split_report = _split_report(spec, refs)
        warnings.extend(split_report["warnings"])
        if not split_report["ok"]:
            errors.append(f"切分失败: {split_report['error']}")
        elif split_report["configured"]:
            train_count = split_report["splits"].get("train", {}).get("count", 0)
            if train_count == 0:
                errors.append("切分产生的 train 为空")

    # 近重复 / group 审计：显式开关，或 spec 已配置 group_by 时自动启用（BUG-013）
    configured_group = spec.splits is not None and spec.splits.group_by is not None
    audit_report = None
    if group_audit or configured_group:
        audit_report = _group_audit(spec, refs)
        warnings.extend(audit_report["warnings"])
        errors.extend(audit_report["errors"])

    report = {
        "ok": not errors,
        "spec_path": spec.spec_path,
        "root": spec.root,
        "data_type": spec.data_type,
        "layout": spec.layout,
        "seg_mode": spec.seg_mode,
        "ignore_index": spec.ignore_index,
        "num_classes": classes_report["num_classes"],
        "classes": classes_report,
        "total_samples": len(refs),
        "quality": quality,
        "split_preview": split_report,
        "errors": errors,
        "warnings": _dedupe(warnings),
    }
    if audit_report is not None:
        report["group_audit"] = audit_report
    return report


def _classes_report(spec: DVXDatasetSpec, refs: list[SampleRef]) -> dict:
    """统计类别表、每类样本数/目标数与缺失类别。"""
    warnings: list[str] = []
    if spec.data_type == "multi_task_classification":
        task_reports = []
        total_classes = 0
        for task in spec.tasks or []:
            counts = {name: 0 for name in task.classes}
            for ref in refs:
                if ref.task != task.name or ref.label is None:
                    continue
                name = _label_name(task.classes, ref.label)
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

    names = spec.class_names()
    if spec.data_type == "classification":
        counts = {name: 0 for name in names}
        unlabeled = 0
        for ref in refs:
            if ref.label is None:
                unlabeled += 1
                continue
            name = _label_name(names, ref.label)
            counts[name] = counts.get(name, 0) + 1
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
    unknown = 0
    for ref in refs:
        labels = ref.labels if spec.data_type == "detection" else ref.segment_labels
        if labels is None:
            continue
        for raw in labels:
            index = int(raw)
            if 0 <= index < len(names):
                objects[names[index]] += 1
            else:
                unknown += 1
    if unknown:
        warnings.append(f"{unknown} 个标注的类别 id 超出类别表范围（0..{len(names) - 1}）")
    ignored = set(spec.parse.labelme_ignore_labels) if spec.data_type == "segmentation" else set()
    # __background__ 等忽略标签不参与标注目标统计，缺目标不算异常
    missing = [name for name, count in objects.items() if count == 0 and name not in ignored]
    warnings.extend(f"类别 {name} 没有目标" for name in missing)
    return {
        "num_classes": len(names),
        "per_class_samples": {},
        "per_class_objects": objects,
        "missing": missing,
        "_warnings": warnings,
    }


def _quality_report(spec: DVXDatasetSpec, refs: list[SampleRef]) -> dict:
    """按数据类型统计标注质量；不适用时返回空量指标。"""
    if spec.data_type == "detection":
        return _detection_quality(refs)
    if spec.data_type == "segmentation":
        return _segmentation_quality(refs)
    return {
        "kind": "folder_per_class",
        "applicable": False,
        "skipped_shapes": 0,
        "samples_with_skipped_shapes": 0,
        "_warnings": [],
    }


def _pseudo_label_report(spec: DVXDatasetSpec, refs: list[SampleRef]) -> dict:
    """统计自动标注伪标签比例与阈值过滤效果（``BUG-012``，只读审计）。

    口径：

    - ``samples_with_score``：至少有一个形状带置信度字段的样本数；比例用
      「本 split 的全部样本」作分母（扫描后仍是全部样本，过滤只丢形状/整图变负样本）；
    - ``shapes_with_score``：带置信度字段的形状数（扫描前的伪标签总数，来自
      ``meta.pseudo_total``）；
    - ``shapes_dropped``：因低于 ``pred_score_min`` 被整条丢弃的形状数
      （``meta.pseudo_dropped``）；未配置阈值时恒为 0；
    - ``kept_ratio``：阈值过滤后保留的带分数形状占比，无伪标签时为 1.0。
    """
    field = spec.parse.labelme_pred_score_field
    threshold = spec.parse.labelme_pred_score_min
    samples_with_score = 0
    samples_with_dropped = 0
    shapes_with_score = 0
    shapes_dropped = 0
    for ref in refs:
        total = int(ref.meta.get("pseudo_total", 0) or 0)
        dropped = int(ref.meta.get("pseudo_dropped", 0) or 0)
        if total:
            samples_with_score += 1
        if dropped:
            samples_with_dropped += 1
        shapes_with_score += total
        shapes_dropped += dropped
    total_samples = len(refs)
    shapes_kept = shapes_with_score - shapes_dropped
    return {
        "applicable": True,
        "field": field,
        "threshold": threshold,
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


def _group_audit(spec: DVXDatasetSpec, refs: list[SampleRef]) -> dict:
    """近重复 / group 审计（``BUG-013``，只读）。

    分组来源：

    - spec 配置了 ``splits.group_by``：用配置的 dir/filename/meta 规则；并且
      ratio 模式下切分器已强制「同 group 不跨 split」，这里做断言（违反计 error）；
      dir/list 模式归属由用户决定，跨 split 只报告不失败。
    - 未配置：用文件名启发式（:func:`heuristic_filename_group`），**只报告不失败**，
      并给出 ``group_by: filename`` / 正则建议。

    报告字段：``source`` / ``mode`` / ``regex`` / ``total_groups`` / ``group_size`` /
    ``splits``（各 split 的样本数与 group 数）/ ``cross_split_groups`` /
    ``cross_split_samples`` / ``examples`` / ``suggested_regex`` / ``errors`` / ``warnings``。
    """
    config = spec.splits
    configured = config is not None and config.group_by is not None
    report: dict[str, Any] = {
        "source": "configured" if configured else "heuristic",
        "mode": None,
        "regex": None,
        "total_samples": len(refs),
        "total_groups": 0,
        "group_size": {},
        "splits": {},
        "cross_split_groups": 0,
        "cross_split_samples": 0,
        "examples": [],
        "suggested_regex": suggest_filename_regex([ref.rel_path for ref in refs]),
        "errors": [],
        "warnings": [],
    }
    if not refs:
        report["warnings"].append("没有样本，跳过近重复 / group 审计")
        return report

    if configured:
        report["mode"] = config.group_by
        report["regex"] = config.group_regex
        try:
            keys = resolve_group_keys(refs, config, spec)
        except SplitError as exc:
            report["errors"].append(f"group 审计失败: {exc}")
            return report
    else:
        report["mode"] = "filename（启发式，spec 未配置 splits.group_by）"
        keys = {index: heuristic_filename_group(ref.rel_path) for index, ref in enumerate(refs)}

    result = None
    if config is not None:
        try:
            result = build_splits(refs, config, spec)
        except SplitError as exc:
            report["warnings"].append(f"切分构建失败，跳过跨 split 统计: {exc}")

    if result is not None:
        result_stats = result.stats if isinstance(result.stats, Mapping) else {}
        group_stats = result_stats.get("groups")
        if not isinstance(group_stats, Mapping):
            group_stats = compute_group_stats(refs, result.splits, keys, list(result.splits))
        report["total_groups"] = int(group_stats.get("total_groups", 0))
        report["group_size"] = dict(group_stats.get("group_size") or {})
        report["splits"] = dict(group_stats.get("splits") or {})
        report["cross_split_groups"] = int(group_stats.get("cross_split", 0))
        report["cross_split_samples"] = int(group_stats.get("cross_split_samples", 0))
        report["examples"] = list(group_stats.get("examples") or [])
    else:
        size_values: dict[str, int] = {}
        for key in keys.values():
            size_values[key] = size_values.get(key, 0) + 1
        report["total_groups"] = len(size_values)
        distribution = _distribution(size_values.values(), as_int=True)
        report["group_size"] = {
            name: distribution[name] for name in ("min", "median", "mean", "max")
        }

    cross_groups = report["cross_split_groups"]
    if cross_groups:
        message = (
            f"近重复分组下有 {cross_groups} 个 group 跨 split"
            f"（涉及 {report['cross_split_samples']} 个样本）；"
            f"示例 group={[item['group'] for item in report['examples'][:3]]}"
        )
        if configured and config is not None and config.mode == "ratio":
            report["errors"].append(
                f"{message}（splits.group_by={config.group_by!r} 断言 0 跨 split 失败）"
            )
        elif configured:
            report["warnings"].append(
                f"{message}（mode={config.mode!r}，dir/list 归属由用户决定，仅报告）"
            )
        else:
            report["warnings"].append(
                f"{message}；若确认同源，建议配置 splits.group_by: filename"
                f"（可选 group_regex: {report['suggested_regex']}）强制同组不跨 split"
            )
    return report


def _detection_quality(refs: list[SampleRef]) -> dict:
    """统计检测框数量分布、越界/退化框、空 shapes 与跳过形状。"""
    box_counts: list[int] = []
    out_of_bounds = 0
    samples_with_oob = 0
    degenerate = 0
    missing_size = 0
    image_data = 0
    for ref in refs:
        boxes = ref.boxes if ref.boxes is not None else []
        count = len(boxes)
        box_counts.append(count)
        height, width = _image_size(ref)
        if height is None or width is None:
            missing_size += 1
        sample_oob = 0
        for box in boxes:
            x1, y1, x2, y2 = (float(box[index]) for index in range(4))
            if x2 <= x1 or y2 <= y1:
                degenerate += 1
            if height is not None and width is not None:
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    out_of_bounds += 1
                    sample_oob += 1
        if sample_oob:
            samples_with_oob += 1
        if ref.meta.get("image_data_present"):
            image_data += 1

    skipped, samples_with_skipped = _skipped_stats(refs)
    warnings: list[str] = []
    if missing_size:
        warnings.append(f"{missing_size} 个样本缺少图像尺寸，无法判断越界框")
    if degenerate:
        warnings.append(f"发现 {degenerate} 个退化框（x2<=x1 或 y2<=y1）")
    if out_of_bounds:
        warnings.append(f"发现 {out_of_bounds} 个越界框（共 {samples_with_oob} 个样本）")

    histogram = {}
    for count in sorted(set(box_counts)):
        histogram[str(count)] = box_counts.count(count)
    return {
        "kind": "detection",
        "applicable": True,
        "total_boxes": sum(box_counts),
        "samples_without_boxes": sum(1 for count in box_counts if count == 0),
        "box_count": _distribution(box_counts, as_int=True),
        "box_count_histogram": histogram,
        "out_of_bounds_boxes": out_of_bounds,
        "samples_with_out_of_bounds": samples_with_oob,
        "degenerate_boxes": degenerate,
        "missing_image_size_samples": missing_size,
        **_image_size_mismatch_stats(refs),
        "skipped_shapes": skipped,
        "samples_with_skipped_shapes": samples_with_skipped,
        "samples_with_image_data": image_data,
        "_warnings": warnings,
    }


def _segmentation_quality(refs: list[SampleRef]) -> dict:
    """统计多边形数量、面积覆盖率估算、越界顶点、空 polygons 与跳过形状。"""
    polygon_counts: list[int] = []
    coverage: list[float] = []
    out_of_bounds_vertices = 0
    samples_with_oob = 0
    missing_size = 0
    image_data = 0
    for ref in refs:
        polygons = ref.segments or []
        polygon_counts.append(len(polygons))
        height, width = _image_size(ref)
        if height is None or width is None:
            missing_size += 1
        area = sum(_polygon_area(polygon) for polygon in polygons)
        if height is not None and width is not None and height > 0 and width > 0:
            coverage.append(area / float(height * width))
        sample_oob = 0
        for polygon in polygons:
            for point in polygon:
                x, y = float(point[0]), float(point[1])
                if height is not None and width is not None:
                    if x < 0 or y < 0 or x > width or y > height:
                        out_of_bounds_vertices += 1
                        sample_oob += 1
        if sample_oob:
            samples_with_oob += 1
        if ref.meta.get("image_data_present"):
            image_data += 1

    skipped, samples_with_skipped = _skipped_stats(refs)
    warnings: list[str] = []
    if missing_size:
        warnings.append(f"{missing_size} 个样本缺少图像尺寸，无法估算像素覆盖率")
    if out_of_bounds_vertices:
        warnings.append(
            f"发现 {out_of_bounds_vertices} 个越界多边形顶点（共 {samples_with_oob} 个样本）"
        )
    over_one = sum(1 for value in coverage if value > 1.0)
    if over_one:
        warnings.append(
            f"{over_one} 个样本的多边形面积和超过图像面积（覆盖率为估算值，重叠部分重复计入）"
        )

    return {
        "kind": "segmentation",
        "applicable": True,
        "total_polygons": sum(polygon_counts),
        "samples_without_polygons": sum(1 for count in polygon_counts if count == 0),
        "polygon_count": _distribution(polygon_counts, as_int=True),
        "pixel_coverage": _distribution(coverage),
        "samples_coverage_gt_one": over_one,
        "out_of_bounds_vertices": out_of_bounds_vertices,
        "samples_with_out_of_bounds": samples_with_oob,
        "missing_image_size_samples": missing_size,
        **_image_size_mismatch_stats(refs),
        "skipped_shapes": skipped,
        "samples_with_skipped_shapes": samples_with_skipped,
        "samples_with_image_data": image_data,
        "_warnings": warnings,
    }


def _split_report(spec: DVXDatasetSpec, refs: list[SampleRef]) -> dict:
    """按 spec.splits 构建切分并提取每个 split 的统计与 warning。"""
    if spec.splits is None:
        return {
            "configured": False,
            "ok": True,
            "mode": None,
            "seed": None,
            "stratify": None,
            "total": len(refs),
            "splits": {},
            "warnings": ["spec 未配置 splits，已跳过切分预览"],
            "error": None,
        }
    try:
        result = build_splits(refs, spec.splits, spec)
    except SplitError as exc:
        return {
            "configured": True,
            "ok": False,
            "mode": spec.splits.mode,
            "seed": spec.splits.seed,
            "stratify": spec.splits.stratify,
            "total": len(refs),
            "splits": {},
            "warnings": [],
            "error": str(exc),
        }

    stats = result.stats if isinstance(result.stats, Mapping) else {}
    split_stats = stats.get("splits") if isinstance(stats.get("splits"), Mapping) else {}
    splits: dict[str, dict[str, Any]] = {}
    for name, indices in result.splits.items():
        info = split_stats.get(name) if isinstance(split_stats, Mapping) else None
        info = info if isinstance(info, Mapping) else {}
        per_class = info.get("per_class")
        splits[name] = {
            "count": int(info.get("count", len(indices))),
            "per_class": dict(per_class) if isinstance(per_class, Mapping) else {},
        }
    return {
        "configured": True,
        "ok": True,
        "mode": result.mode,
        "seed": result.seed,
        "stratify": spec.splits.stratify,
        "total": len(refs),
        "splits": splits,
        "groups": stats.get("groups"),
        "warnings": [str(item) for item in (stats.get("warnings") or [])],
        "error": None,
    }


# ---------------------------------------------------------------------------
# 人类可读输出
# ---------------------------------------------------------------------------


def _print_report(report: dict) -> None:
    """把报告打印为多段中文文本。"""
    print("DVX 数据集检查")
    print(f"  规格文件: {report['spec_path']}")
    print(f"  数据类型: {report['data_type']}    布局: {report['layout']}")
    if report["data_type"] == "segmentation":
        print(f"  分割模式: {report['seg_mode']}    ignore_index: {report['ignore_index']}")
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
    else:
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
        print(
            f"  越界框: {quality['out_of_bounds_boxes']}"
            f"（涉及 {quality['samples_with_out_of_bounds']} 个样本）"
        )
        print(f"  退化框（x2<=x1 或 y2<=y1）: {quality['degenerate_boxes']}")
        print(f"  缺失图像尺寸样本: {quality['missing_image_size_samples']}")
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
        print(f"  缺失图像尺寸样本: {quality['missing_image_size_samples']}")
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
    detail = f"  模式: {split['mode']}"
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
        print(f"    group 数: {groups.get('total_groups')}")
        per_split = groups.get("splits") or {}
        if per_split:
            counts = ", ".join(f"{name}={info.get('groups')}" for name, info in per_split.items())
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
    """打印近重复 / group 审计段落（``BUG-013``）。"""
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
    """把类别 id 映射为名字；越界时返回可读占位符（扫描器正常不会产生越界 id）。"""
    if 0 <= index < len(names):
        return names[index]
    return f"<label:{index}>"


def _image_size_mismatch_stats(refs: Sequence[SampleRef]) -> dict:
    """统计 JSON 声明尺寸与图片实际尺寸不一致的样本（``BUG-052``，来自 SampleRef.meta）。"""
    examples: list[dict[str, Any]] = []
    for ref in refs:
        meta = ref.meta if isinstance(ref.meta, Mapping) else {}
        info = meta.get("image_size_mismatch")
        if not isinstance(info, Mapping):
            continue
        declared = info.get("declared")
        actual = info.get("actual")
        examples.append(
            {
                "rel_path": ref.rel_path,
                "declared": (
                    [int(value) for value in declared]
                    if isinstance(declared, Sequence)
                    and not isinstance(declared, (str, bytes, bytearray))
                    and len(declared) == 2
                    else None
                ),
                "actual": (
                    [int(value) for value in actual]
                    if isinstance(actual, Sequence)
                    and not isinstance(actual, (str, bytes, bytearray))
                    and len(actual) == 2
                    else None
                ),
            }
        )
    return {
        "image_size_mismatch_samples": len(examples),
        "image_size_mismatch_examples": examples[:10],
    }


def _image_size(ref: SampleRef) -> tuple[int | None, int | None]:
    """返回 ``(H, W)``；缺失时用 ``(None, None)``。"""
    if ref.image_size is None:
        return None, None
    try:
        height, width = ref.image_size
    except (TypeError, ValueError):
        return None, None
    return int(height), int(width)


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
    """返回 min / median / mean / max / count（空序列返回全 0）。

    Args:
        values: 待统计的数值序列。
        as_int: 为 True 时把整数结果还原为 ``int``（框数/多边形数等计数更易读）。
    """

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


def _skipped_stats(refs: Sequence[SampleRef]) -> tuple[int, int]:
    """返回 ``(跳过的形状总数, 涉及样本数)``。"""
    total = 0
    samples = 0
    for ref in refs:
        skipped = int(ref.meta.get("skipped_shapes", 0) or 0)
        if skipped:
            total += skipped
            samples += 1
    return total, samples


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
