# -*- coding: utf-8 -*-
"""运行端统一异常。

所有可预期的运行端失败都抛 :class:`DVXRuntimeError`，带阶段、入口/字段或样本
位置、期望、实际与可行修正。CLI 只把它的字符串写到 stderr，stdout 保持为空。
"""

from __future__ import annotations

from typing import Any, Optional


def _brief(value: Any, limit: int = 240) -> str:
    """把期望/实际值压成有界可读文本（避免把整个张量或清单灌进诊断）。"""
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    text = repr(value)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


class DVXRuntimeError(RuntimeError):
    """dvx_runtime 的统一公开异常。

    Attributes:
        message: 核心失败描述（不含上下文装饰）。
        stage: 失败阶段（``package``/``manifest``/``checksums``/``verification``/
            ``resources``/``algorithms``/``provenance``/``dependencies``/``graph``/
            ``session``/``run``/``predict``/``verify``/``output``/``environment``）。
        entry: 相关入口名（``predict``/``embed``），无则 None。
        field: 相关字段、图名或样例行标识，无则 None。
        sample_index: 全请求零基样本下标（如适用），无则 None。
        expected / actual: 期望与实际（已截断的简短表示）。
        hint: 可行修正建议。
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        entry: Optional[str] = None,
        field: Optional[str] = None,
        sample_index: Optional[int] = None,
        expected: Any = None,
        actual: Any = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.stage = str(stage)
        self.entry = entry
        self.field = field
        self.sample_index = sample_index
        self.expected = expected
        self.actual = actual
        self.hint = hint

    def __str__(self) -> str:
        parts = [f"[{self.stage}] {self.message}"]
        if self.entry is not None:
            parts.append(f"entry={self.entry}")
        if self.field is not None:
            parts.append(f"field={self.field}")
        if self.sample_index is not None:
            parts.append(f"sample_index={self.sample_index}")
        if self.expected is not None:
            parts.append(f"expected={_brief(self.expected)}")
        if self.actual is not None:
            parts.append(f"actual={_brief(self.actual)}")
        if self.hint:
            parts.append(f"hint={self.hint}")
        return "; ".join(parts)

    def __repr__(self) -> str:  # pragma: no cover - 便于调试
        return (
            f"DVXRuntimeError(stage={self.stage!r}, message={self.message!r}, "
            f"entry={self.entry!r}, field={self.field!r}, "
            f"sample_index={self.sample_index!r})"
        )


__all__ = ["DVXRuntimeError"]
