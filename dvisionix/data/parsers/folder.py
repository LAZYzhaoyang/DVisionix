# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: folder 目录遍历helper（v2 来源适配复用；旧 scan_folder_per_class 已退出）。
"""Shared deterministic folder-scanning helpers used by the v2 source adapter.

The legacy ``scan_folder_per_class`` reader (and its v1 spec dispatch) was
retired in the single v2 switch (ADR-0018).  Only pure, read-only directory
helpers remain here; samples/records are produced by
:mod:`dvisionix.data.spec.v2.sources`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from dvisionix.errors import AnnotationError

__all__ = [
    "check_stem_conflicts",
    "iter_dirs",
    "list_image_names",
    "rel_path_posix",
]


def iter_dirs(base: str, recursive: bool) -> Iterator[str]:
    """Yield directories under ``base`` (skip hidden dirs), deterministic order."""
    if recursive:
        for dirpath, dirnames, _filenames in os.walk(base):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            yield dirpath
        return
    yield base
    try:
        entries = sorted(os.scandir(base), key=lambda entry: entry.name)
    except OSError as exc:
        raise AnnotationError(
            f"无法读取目录: {base}（{exc}）",
            hint="请检查目录权限，或确认它是一个目录而不是文件",
        ) from exc
    for entry in entries:
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        yield entry.path


def list_image_names(dirpath: str, extensions: set[str]) -> list[str]:
    """List image file names in ``dirpath`` (skip hidden, sorted)."""
    try:
        names = sorted(os.listdir(dirpath))
    except OSError as exc:
        raise AnnotationError(
            f"无法读取目录: {dirpath}（{exc}）",
            hint="请检查目录权限",
        ) from exc
    images: list[str] = []
    for name in names:
        if name.startswith("."):
            continue
        path = os.path.join(dirpath, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() not in extensions:
            continue
        images.append(name)
    return images


def check_stem_conflicts(dirpath: str, names: list[str]) -> None:
    """Reject multiple image formats sharing one stem in the same directory."""
    by_stem: dict[str, list[str]] = {}
    for name in names:
        by_stem.setdefault(os.path.splitext(name)[0], []).append(name)
    for stem, group in by_stem.items():
        if len(group) < 2:
            continue
        paths = [os.path.join(dirpath, name) for name in sorted(group)]
        raise AnnotationError(
            f"同一 stem 的图片格式冲突: {stem!r} -> {paths}",
            hint="同一张图只应保留一种格式（.jpg 或 .png），否则会被当成两个样本，"
            "请删除多余文件后重新扫描",
        )


def rel_path_posix(path: str, spec_root: str) -> str:
    """Return a posix relative path under ``spec_root`` (reject escape)."""
    root = os.path.abspath(os.fspath(spec_root)) if spec_root else ""
    base = root or os.path.abspath(os.fspath(path))
    relative = os.path.relpath(os.path.abspath(os.fspath(path)), base)
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        raise AnnotationError(
            f"扫描到的图片不在 spec.root 之下: {path}（spec.root={root}）",
            hint="请把 root 指向数据根目录或其子目录；rel_path 必须相对 root",
        )
    return relative.replace(os.sep, "/")
