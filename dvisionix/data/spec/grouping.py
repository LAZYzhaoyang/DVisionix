# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: v2 切分的文件名 group/session 分组辅助（纯函数；无 v1 reader/下标）。
"""Filename group-key helpers shared by v2 splits and read-only audits.

The v1 index-based splitter and its ``SampleRef.meta`` resolver were retired in
the single v2 switch (ADR-0018).  This module keeps only the pure filename
heuristics used by ``splits.group_by: filename`` and ``tools/check_dataset``:

- ``filename``: the regex (when configured) is applied to the filename stem
  after removing the extension and trailing frame number; the first capture group
  (or the whole match) is the group key; otherwise the heuristic below is used.
- ``dir``/``meta`` grouping is implemented directly in ``v2.splits`` using the
  canonical media URI / source-native metadata.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Sequence

from dvisionix.errors import SplitError

__all__ = [
    "filename_group_key",
    "filename_stem",
    "heuristic_filename_group",
    "suggest_filename_regex",
]

#: 末尾帧号：``(123)`` / ``[123]``（labelme 导出常见）或 ``_123`` / ``-123`` / ``.123``
_FRAME_INDEX_RE = re.compile(r"\s*[\(\[]\s*\d+\s*[\)\]]\s*$")
_TRAILING_NUMBER_RE = re.compile(r"[_\-.\s]\d+$")
#: 完整时间戳：日期 + 时分（秒可省略，分隔符兼容 ``_``/``T``/空格 与 ``-``/``:``）
_FULL_DATETIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[_\sT](\d{2})[-:](\d{2})")
#: 紧凑日期：``YYYYMMDD``（前后不能再是数字，避免命中更长的数字串）
_COMPACT_DATE_RE = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def _rel_path_of_text(rel_path: str) -> str:
    """Normalize a posix-style relative path string (non-empty)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise SplitError(
            f"rel_path 必须是非空字符串（当前为 {rel_path!r}）",
            hint="group 键来自规范媒体 URI/相对路径",
        )
    return rel_path.replace("\\", "/").strip()


def filename_stem(rel_path: str) -> str:
    """Return basename minus extension and trailing frame index.

    Example: ``A/2026-10-10_19-27-02_6_CCD1.1 (157).jpg`` ->
    ``2026-10-10_19-27-02_6_CCD1.1``.
    """
    name = posixpath.basename(_rel_path_of_text(rel_path))
    stem = os.path.splitext(name)[0]
    stripped = _FRAME_INDEX_RE.sub("", stem)
    if stripped == stem:
        stripped = _TRAILING_NUMBER_RE.sub("", stem)
    return stripped.strip() or stem


def heuristic_filename_group(rel_path: str) -> str:
    """Group key without an explicit regex (minute bucket / session / prefix)."""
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


def filename_group_key(rel_path: str, pattern: re.Pattern[str] | None = None) -> str:
    """Return the filename group key (regex on the stem, first capture group)."""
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


def suggest_filename_regex(rel_paths: Sequence[str]) -> str:
    """Suggest a ``group_by: filename`` regex for the given relative paths."""
    stems = [filename_stem(rel_path) for rel_path in rel_paths]
    if any(_FULL_DATETIME_RE.search(stem) for stem in stems):
        return r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})"
    if any(_COMPACT_DATE_RE.search(stem) for stem in stems):
        return r"^(.+)$"
    return r"^([^_\-]+)"
