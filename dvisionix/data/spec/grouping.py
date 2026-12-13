# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX 切分的 group/session 分组与近重复审计辅助（BUG-013）。
"""DVX 切分的 group/session 分组与近重复审计辅助（``BUG-013``）。

真实工业数据存在「同帧多相机」「连续帧」「跨任务同源」的近重复样本：只保证
**样本下标**不重叠（``DR-DATA-03``）不足以阻止语义泄漏。本模块把样本归并成
group/session，供 :func:`dvisionix.data.spec.split.build_splits` 做 group 感知切分，
以及 :mod:`tools.check_dataset` 做只读近重复审计。

三种分组依据（``splits.group_by``）：

- ``dir``：样本相对路径的父目录（根目录样本归 ``"<root>"``）。多任务数据里不同
  ``task.path`` 会自然分开；同一目录内的连续帧仍是一个 group。
- ``filename``：从文件名提取 group 键。``splits.group_regex`` 给定时，正则作用在
  **去掉扩展名与末尾帧号后的文件名主体**（见 :func:`filename_stem`），取首个捕获组
  （无捕获组时取整段匹配）；未给定时用启发式 :func:`heuristic_filename_group`。
- ``meta``：``splits.group_regex`` 被解释为 ``SampleRef.meta`` 的字段名（不是正则），
  值转成字符串作为 group 键；扫描器需要先把该键写进 ``meta``。

文件名启发式（无 ``group_regex`` 时的默认规则，稳定且可解释）：

1. 取 basename 去掉扩展名，再去掉末尾帧号：``(123)`` / `` [123]`` / ``_123``；
2. 若主体含完整时间戳 ``YYYY-MM-DD_HH-MM-SS``（也接受 ``HH:MM:SS`` / ``T`` 分隔），
   按 **分钟** 截断（``YYYY-MM-DD_HH:MM``）——同一分钟内同一机位的连续帧归为一组；
3. 否则若含紧凑日期 ``YYYYMMDD``（无时分秒，如 ``CVEP_..._20261012_STY1_1_CCD1.1``），
   整段主体即一个 group（一次采集会话 + 机位）；
4. 否则回退为「最后一个 ``_`` / ``-`` 之前的公共前缀」（例如 ``cat_001`` -> ``cat``），
   没有分隔符时整段即 group（单样本组）。

注意：启发式键**不含目录**，因此跨任务（``licence/`` 与 ``logo/``）同源同帧样本会
落到同一 group——这是防泄漏想要的效果。需要更精确控制时请显式配置 ``group_regex``。
"""

from __future__ import annotations

import os
import posixpath
import re
import statistics
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from dvisionix.errors import SplitError

from .schema import SPLIT_GROUP_BY_MODES

if TYPE_CHECKING:
    from dvisionix.data.spec.schema import DVXDatasetSpec, SplitConfig

    from .scan import SampleRef

__all__ = [
    "compute_group_stats",
    "filename_group_key",
    "filename_stem",
    "heuristic_filename_group",
    "resolve_group_keys",
    "suggest_filename_regex",
]

#: 末尾帧号：``(123)`` / ``[123]``（labelme 导出常见）或 ``_123`` / ``-123`` / ``.123``
_FRAME_INDEX_RE = re.compile(r"\s*[\(\[]\s*\d+\s*[\)\]]\s*$")
_TRAILING_NUMBER_RE = re.compile(r"[_\-.\s]\d+$")
#: 完整时间戳：日期 + 时分（秒可省略，分隔符兼容 ``_``/``T``/空格 与 ``-``/``:``）
_FULL_DATETIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[_\sT](\d{2})[-:](\d{2})")
#: 紧凑日期：``YYYYMMDD``（前后不能再是数字，避免命中更长的数字串）
_COMPACT_DATE_RE = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def _rel_path_of(ref: "SampleRef") -> str:
    """取样本 posix 风格相对路径（切分/审计的唯一稳定标识）。"""
    value = getattr(ref, "rel_path", None)
    if not isinstance(value, str) or not value:
        raise SplitError(
            f"样本缺少 rel_path，无法计算 group: {ref!r}",
            hint="SampleRef.rel_path 必须是非空字符串（扫描器保证 posix 风格）",
        )
    return value.replace("\\", "/").strip()


def filename_stem(rel_path: str) -> str:
    """返回用于分组提取的文件名主体：basename - 扩展名 - 末尾帧号。

    Args:
        rel_path: 样本相对路径（posix 风格）。

    Returns:
        去掉目录、扩展名与末尾帧号（``(123)`` / `` [123]`` / ``_123``）后的主体；
        例如 ``A/2026-10-10_19-27-02_6_CCD1.1 (157).jpg`` ->
        ``2026-10-10_19-27-02_6_CCD1.1``。
    """
    name = posixpath.basename(_rel_path_of_text(rel_path))
    stem = os.path.splitext(name)[0]
    stripped = _FRAME_INDEX_RE.sub("", stem)
    if stripped == stem:
        # 没有括号帧号时再尝试去掉末尾 ``_123`` 形式的序号
        stripped = _TRAILING_NUMBER_RE.sub("", stem)
    return stripped.strip() or stem


def _rel_path_of_text(rel_path: str) -> str:
    """``filename_stem`` 的纯字符串入口（参数已是 rel_path 文本）。"""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise SplitError(
            f"rel_path 必须是非空字符串（当前为 {rel_path!r}）",
            hint="请检查扫描得到的 SampleRef.rel_path",
        )
    return rel_path.replace("\\", "/").strip()


def heuristic_filename_group(rel_path: str) -> str:
    """无 ``group_regex`` 时的文件名启发式分组键（规则见模块 docstring）。

    Args:
        rel_path: 样本相对路径。

    Returns:
        group 键（字符串）：分钟级时间戳 / 采集会话主体 / 最后分隔符前缀 / 文件主体。
    """
    stem = filename_stem(rel_path)
    match = _FULL_DATETIME_RE.search(stem)
    if match is not None:
        return f"{match.group(1)}_{match.group(2)}:{match.group(3)}"
    if _COMPACT_DATE_RE.search(stem):
        return stem
    parts = [part for part in re.split(r"[_\-]+", stem) if part]
    if len(parts) > 1:
        return "_".join(parts[:-1])
    return stem


def _compile_regex(pattern: str, where: str) -> re.Pattern[str]:
    """编译配置正则；非法时抛 ``SplitError``（schema 已提前校验，这里兜底）。"""
    try:
        return re.compile(pattern)
    except re.error as exc:  # pragma: no cover - schema 校验已覆盖
        raise SplitError(
            f"{where} 不是合法正则: {pattern!r}（{exc}）",
            hint="请检查 splits.group_regex",
        ) from exc


def filename_group_key(rel_path: str, pattern: re.Pattern[str] | None = None) -> str:
    """按 ``filename`` 模式计算 group 键。

    Args:
        rel_path: 样本相对路径。
        pattern: 已编译的正则；``None`` 时用 :func:`heuristic_filename_group`。
            正则作用在 :func:`filename_stem` 的结果上，取首个捕获组（无捕获组取整段）。

    Raises:
        SplitError: 正则不匹配（显式配置了规则却无法提取 group）。
    """
    if pattern is None:
        return heuristic_filename_group(rel_path)
    stem = filename_stem(rel_path)
    match = pattern.search(stem)
    if match is None:
        raise SplitError(
            f"文件名不匹配 splits.group_regex: {rel_path!r}（主体 {stem!r}）",
            hint="正则作用在去掉扩展名与末尾帧号的文件名主体上；"
            "请确认 group_regex，或改用 group_by: dir / meta",
        )
    if pattern.groups:
        captured = match.group(1)
        if captured is not None:
            return captured
    return match.group(0)


def _dir_group_key(rel_path: str, pattern: re.Pattern[str] | None) -> str:
    """按 ``dir`` 模式计算 group 键（父目录；根目录样本用 ``"<root>"``）。"""
    parent = posixpath.dirname(_rel_path_of_text(rel_path)) or "<root>"
    if pattern is None:
        return parent
    match = pattern.search(parent)
    if match is None:
        raise SplitError(
            f"目录不匹配 splits.group_regex: {parent!r}（样本 {rel_path!r}）",
            hint="group_by=dir 时正则作用在样本的父目录路径上；请检查 group_regex",
        )
    if pattern.groups:
        captured = match.group(1)
        if captured is not None:
            return captured
    return match.group(0)


def _meta_group_key(ref: "SampleRef", field: str) -> str:
    """按 ``meta`` 模式计算 group 键（``field`` 是 ``SampleRef.meta`` 的字段名）。"""
    meta = getattr(ref, "meta", None)
    if not isinstance(meta, Mapping):
        raise SplitError(
            f"group_by=meta 需要 SampleRef.meta，但样本没有 meta: {ref!r}",
            hint="请让扫描器把分组字段写入 SampleRef.meta，再配置 group_regex 为该字段名",
        )
    if field not in meta:
        raise SplitError(
            f"样本 meta 缺少分组字段 {field!r}: {getattr(ref, 'rel_path', ref)!r}",
            hint="请检查 splits.group_regex（meta 模式下它是 meta 字段名）"
            "与扫描器写入的 meta 键",
        )
    value = meta[field]
    if value is None or isinstance(value, (dict, list, tuple, set)):
        raise SplitError(
            f"样本 meta[{field!r}] 不能作为 group 键: {value!r}",
            hint="分组字段必须是标量（str / int），且不能为 None",
        )
    return str(value)


def resolve_group_keys(
    refs: "Sequence[SampleRef]",
    config: "SplitConfig",
    spec: "DVXDatasetSpec | None" = None,
) -> dict[int, str]:
    """计算每个样本的 group 键。

    Args:
        refs: ``scan_samples`` 的输出（下标与 ``build_splits`` 一致）。
        config: 切分配置，``config.group_by`` 决定分组依据。
        spec: 数据集规格（当前仅用于错误提示/扩展，可为 None）。

    Returns:
        ``{样本下标: group 键}``。

    Raises:
        SplitError: 未配置 ``group_by``、正则不匹配、meta 字段缺失或值不可用。
    """
    mode = config.group_by
    if mode is None:
        raise SplitError(
            "未配置 splits.group_by，无法计算 group 键",
            hint="请先配置 group_by: dir / filename / meta",
        )
    if mode not in SPLIT_GROUP_BY_MODES:
        raise SplitError(
            f"非法的 splits.group_by: {mode!r}",
            hint=f"可选值: {list(SPLIT_GROUP_BY_MODES)}",
        )
    regex = config.group_regex
    pattern: re.Pattern[str] | None = None
    if regex is not None and mode != "meta":
        pattern = _compile_regex(regex, "splits.group_regex")
    keys: dict[int, str] = {}
    for index, ref in enumerate(refs):
        rel_path = _rel_path_of(ref)
        if mode == "filename":
            keys[index] = filename_group_key(rel_path, pattern)
        elif mode == "dir":
            keys[index] = _dir_group_key(rel_path, pattern)
        else:  # meta
            if not isinstance(regex, str) or not regex.strip():
                raise SplitError(
                    "group_by=meta 需要 splits.group_regex 作为 meta 字段名",
                    hint="例如 group_regex: session_id",
                )
            keys[index] = _meta_group_key(ref, regex)
    _ = spec  # 预留给未来按 spec 解析路径前缀的需求，保持签名稳定
    return keys


def compute_group_stats(
    refs: "Sequence[SampleRef]",
    splits: Mapping[str, Sequence[int]],
    keys: Mapping[int, str],
    names: Sequence[str],
) -> dict[str, Any]:
    """按 group 键统计切分结果的 group 分布与跨 split 泄漏。

    Args:
        refs: 全量样本（下标基准）。
        splits: ``{split: [样本下标, ...]}``。
        keys: ``{样本下标: group 键}``。
        names: 切分名（只统计这些 split；其余下标视为未分配）。

    Returns:
        JSON 可序列化统计：

        - ``total_groups`` / ``group_size``：group 数与大小分布；
        - ``splits``：``{split: {"samples": n, "groups": m}}``；
        - ``cross_split`` / ``cross_split_samples``：跨 split 的 group 数与样本数；
        - ``examples``：最多 5 个跨 split group 的 ``{group, splits, samples}``。
    """
    split_of: dict[int, str] = {}
    for name in names:
        for index in splits.get(name, ()):
            split_of[int(index)] = name
    group_splits: dict[str, set[str]] = {}
    group_sizes: dict[str, int] = {}
    for index, key in keys.items():
        group_sizes[key] = group_sizes.get(key, 0) + 1
        name = split_of.get(index)
        if name is not None:
            group_splits.setdefault(key, set()).add(name)

    cross: list[str] = [key for key, hit in group_splits.items() if len(hit) > 1]
    cross.sort(key=lambda key: (-group_sizes.get(key, 0), key))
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
    for name in names:
        indices = list(splits.get(name, ()))
        present = {keys[int(index)] for index in indices if int(index) in keys}
        per_split[name] = {"samples": len(indices), "groups": len(present)}
    return {
        "total_groups": len(group_sizes),
        "group_size": distribution,
        "splits": per_split,
        "cross_split": len(cross),
        "cross_split_samples": sum(group_sizes.get(key, 0) for key in cross),
        "examples": [
            {
                "group": key,
                "splits": (
                    sorted(group_splits.get(key, set()), key=names.index)
                    if all(name in names for name in group_splits.get(key, set()))
                    else sorted(group_splits.get(key, set()))
                ),
                "samples": group_sizes.get(key, 0),
            }
            for key in cross[:5]
        ],
    }


def suggest_filename_regex(rel_paths: Sequence[str]) -> str:
    """按真实文件名给出可直接使用的 ``group_by: filename`` 正则建议。

    Args:
        rel_paths: 样本相对路径集合（通常直接传 ``[ref.rel_path for ref in refs]``）。

    Returns:
        - 含完整时间戳（``YYYY-MM-DD_HH-MM-SS``）时：``^(YYYY-MM-DD_HH-MM)`` 分钟桶；
        - 含紧凑日期（``YYYYMMDD``）时：``^(.+)$``（整段主体 = 一次采集会话/机位）；
        - 都没有时：``^([^_\\-]+)``（首个分隔符前的前缀）。
    """
    stems = [filename_stem(rel_path) for rel_path in rel_paths]
    if any(_FULL_DATETIME_RE.search(stem) for stem in stems):
        return r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})"
    if any(_COMPACT_DATE_RE.search(stem) for stem in stems):
        return r"^(.+)$"
    return r"^([^_\-]+)"
