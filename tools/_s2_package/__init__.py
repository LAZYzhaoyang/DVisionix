# -*- coding: utf-8 -*-
"""S2 源码侧构包私有适配器（不入任何 wheel / sdist）。

只被 ``tools/build_model_package.py`` 与主包测试导入；负责 route/参数/权重
信任、复用既有导出装配、PT 黄金参考、ONNX 构建侧硬检查、清单/摘要写入、
staging 校验与无覆盖发布。不实现训练/推理算法，不修改旧导出/CLI/Results。
"""

from __future__ import annotations

from typing import Any, Optional


class BuildError(RuntimeError):
    """构包失败（统一阶段/字段/期望/实际/提示；CLI 只写 stderr 并退出 1）。"""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "build",
        field: Optional[str] = None,
        expected: Any = None,
        actual: Any = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.stage = str(stage)
        self.field = field
        self.expected = expected
        self.actual = actual
        self.hint = hint

    def __str__(self) -> str:
        parts = [f"[{self.stage}] {self.message}"]
        if self.field is not None:
            parts.append(f"field={self.field}")
        if self.expected is not None:
            parts.append(f"expected={self.expected!r}")
        if self.actual is not None:
            actual = repr(self.actual)
            if len(actual) > 240:
                actual = actual[:237] + "..."
            parts.append(f"actual={actual}")
        if self.hint:
            parts.append(f"hint={self.hint}")
        return "; ".join(parts)


__all__ = ["BuildError"]
