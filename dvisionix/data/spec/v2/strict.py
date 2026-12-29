# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: v2 YAML/JSON/JSONL 严格重复映射键检测（带文件/行/字段定位）。
"""Strict duplicate-key loaders for v2.

Only v2 uses these helpers.  The retired v1 spec/loader and non-DVX YAML
configuration paths keep their existing parsing behavior.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import yaml

__all__ = [
    "DuplicateKeyError",
    "describe_duplicate",
    "load_json_line_strict",
    "load_yaml_strict",
]


class DuplicateKeyError(ValueError):
    """A mapping contained the same key more than once."""

    def __init__(
        self,
        key: Any,
        *,
        path: Optional[str] = None,
        line: Optional[int] = None,
        column: Optional[int] = None,
        source: Optional[str] = None,
    ) -> None:
        self.key = str(key)
        self.path = path if path is not None else self.key
        self.line = line
        self.column = column
        self.source = source
        super().__init__(self._message())

    def _message(self) -> str:
        location = self.source or "<input>"
        if self.line is not None:
            location += f":{self.line}"
            if self.column is not None:
                location += f":{self.column}"
        return f"{location}: 字段 {self.path!r} 重复映射键"


def describe_duplicate(
    exc: DuplicateKeyError,
    *,
    source: Optional[str] = None,
    line: Optional[int] = None,
) -> str:
    """Format a duplicate-key error with file, line/column and field path."""
    location = source or exc.source or "<input>"
    line_number = line if line is not None else exc.line
    if line_number is not None:
        location += f":{line_number}"
        if exc.column is not None:
            location += f":{exc.column}"
    return f"{location}: 字段 {exc.path!r} 重复映射键"


class _StrictSafeLoader(yaml.SafeLoader):
    """PyYAML SafeLoader subclass rejecting duplicate mapping keys."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise yaml.constructor.ConstructorError(
                None,
                None,
                f"expected a mapping node, but found {node.id}",
                node.start_mark,
            )
        self.flatten_mapping(node)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in mapping
            except TypeError as exc:  # pragma: no cover - unhashable complex key
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found unhashable key ({key!r})",
                    key_node.start_mark,
                ) from exc
            if duplicate:
                raise DuplicateKeyError(
                    key,
                    line=key_node.start_mark.line + 1,
                    column=key_node.start_mark.column + 1,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_yaml_strict(text: str, *, source: str) -> Any:
    """Parse YAML/JSON text while rejecting duplicate mapping keys at any depth."""
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if node is not None:
            _find_node_duplicate(node, prefix="", active=set(), source=source)
        return yaml.load(text, Loader=_StrictSafeLoader)  # noqa: S506 - SafeLoader subclass
    except DuplicateKeyError as exc:
        raise DuplicateKeyError(
            exc.key,
            path=exc.path,
            line=exc.line,
            column=exc.column,
            source=source,
        ) from None


def _find_node_duplicate(
    node: Any,
    *,
    prefix: str,
    active: set[int],
    source: str,
) -> None:
    """Compose-tree duplicate scan; gives full field paths for YAML mappings."""
    if id(node) in active:
        return
    active.add(id(node))
    try:
        if isinstance(node, yaml.MappingNode):
            seen: set[tuple[str, str]] = set()
            for key_node, value_node in node.value:
                key_path = prefix
                if isinstance(key_node, yaml.ScalarNode):
                    key_label = str(key_node.value)
                    key_identity = (key_node.tag, key_node.value)
                    key_path = f"{prefix}.{key_label}" if prefix else key_label
                    if key_identity in seen:
                        raise DuplicateKeyError(
                            key_label,
                            path=key_path,
                            line=key_node.start_mark.line + 1,
                            column=key_node.start_mark.column + 1,
                            source=source,
                        )
                    seen.add(key_identity)
                _find_node_duplicate(
                    value_node,
                    prefix=key_path,
                    active=active,
                    source=source,
                )
        elif isinstance(node, yaml.SequenceNode):
            for index, child in enumerate(node.value):
                _find_node_duplicate(
                    child,
                    prefix=f"{prefix}[{index}]",
                    active=active,
                    source=source,
                )
    finally:
        active.remove(id(node))


class _TrackedDict(dict):
    """JSON object that remembers duplicate keys while preserving last-wins values."""

    __slots__ = ("duplicate_keys",)

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        super().__init__()
        seen: set[str] = set()
        duplicates: list[str] = []
        for key, value in pairs:
            if key in seen:
                duplicates.append(key)
            else:
                seen.add(key)
            self[key] = value
        self.duplicate_keys = tuple(duplicates)


def _find_duplicate(value: Any, prefix: str = "") -> Optional[tuple[str, str]]:
    if isinstance(value, _TrackedDict):
        if value.duplicate_keys:
            key = value.duplicate_keys[0]
            path = f"{prefix}.{key}" if prefix else key
            return path, key
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            found = _find_duplicate(child, child_prefix)
            if found is not None:
                return found
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found = _find_duplicate(child, f"{prefix}[{index}]")
            if found is not None:
                return found
    return None


def load_json_line_strict(text: str, *, source: str, line: int) -> Any:
    """Parse one JSONL line, rejecting duplicate keys in any nested object."""
    parsed = json.loads(text, object_pairs_hook=_TrackedDict)
    duplicate = _find_duplicate(parsed)
    if duplicate is not None:
        path, key = duplicate
        raise DuplicateKeyError(key, path=path, line=line, source=source)
    return parsed
