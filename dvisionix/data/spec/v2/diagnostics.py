# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 核心的结构化诊断记录（只读审计与转换报告共用）。
"""Structured diagnostics for the DVX v2 core.

The v2 core never imports the v1 data reader.  Diagnostics are plain
standard-library dataclasses so they can be serialized into an audit or
conversion report without adding a dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["Diagnostic"]


@dataclass(frozen=True)
class Diagnostic:
    """One structured warning/error emitted by v2.

    Args:
        level: ``"error"``, ``"warning"`` or ``"info"``.
        code: Stable machine-readable code (for example ``spec_error``).
        message: Human-readable explanation (should include paths/IDs).
        hint: Optional repair suggestion.
        path: Optional file/field path that triggered the diagnostic.
        sample_id: Optional sample ID for record-level diagnostics.
    """

    level: str
    code: str
    message: str
    hint: Optional[str] = None
    path: Optional[str] = None
    sample_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping (omitting unset optional fields)."""
        payload: dict[str, Any] = {
            "level": self.level,
            "code": self.code,
            "message": self.message,
        }
        if self.hint is not None:
            payload["hint"] = self.hint
        if self.path is not None:
            payload["path"] = self.path
        if self.sample_id is not None:
            payload["sample_id"] = self.sample_id
        return payload
