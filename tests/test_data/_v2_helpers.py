# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 专项测试的 tmp_path 小型夹具（不读取仓外工业原件/归档）。
"""Synthetic-only helpers for the v2 tests.

These helpers write tiny generated images/manifests under pytest ``tmp_path``.
Production-like COIL-20/COCO8 verification lives in external evidence only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image


def write_image(
    path: Path,
    *,
    size: tuple[int, int] = (8, 6),
    color: tuple[int, int, int] = (255, 0, 0),
) -> Path:
    """Write a tiny deterministic RGB image to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Write deterministic JSONL rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        lines.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """Write a v2 spec / manifest YAML file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def tree_hashes(root: Path) -> dict[str, str]:
    """Return relative path -> sha256 for every regular file under ``root``."""
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            result[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
