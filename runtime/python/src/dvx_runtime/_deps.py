# -*- coding: utf-8 -*-
"""延迟依赖导入失败的统一包装。

``import dvx_runtime`` 本身不导入 NumPy/OpenCV/onnxruntime；真正的重依赖在
``load``/CLI/图会话边界内按需导入。任何 ``ImportError``（含 ``sys.modules`` 中
被屏蔽的模块、缺失共享库导致的导入失败）都在边界处转成带阶段/字段/期望/实际/
提示的 :class:`DVXRuntimeError`，不泄漏原生 ``ModuleNotFoundError``。
"""

from __future__ import annotations

from typing import Optional

from ._errors import DVXRuntimeError

#: 顶层模块名 -> (依赖字段, 人类可读发行物/模块)
_MODULE_DEPENDENCIES = {
    "cv2": ("dependencies.distributions.opencv-python-headless", "opencv-python-headless (cv2)"),
    "numpy": ("dependencies.distributions.numpy", "numpy"),
    "onnxruntime": ("dependencies.distributions.onnxruntime", "onnxruntime"),
    "flatbuffers": ("dependencies.distributions.flatbuffers", "flatbuffers"),
    "google": ("dependencies.distributions.protobuf", "protobuf"),
    "protobuf": ("dependencies.distributions.protobuf", "protobuf"),
    "packaging": ("dependencies.distributions.packaging", "packaging"),
}


def dependency_import_error(
    exc: BaseException,
    *,
    context: str,
    field: Optional[str] = None,
    label: Optional[str] = None,
) -> DVXRuntimeError:
    """把导入期异常包装为依赖阶段错误；缺失模块名映射到清单依赖字段。"""
    module_name = getattr(exc, "name", None)
    if not isinstance(module_name, str) or not module_name:
        module_name = ""
        message = str(exc)
        for candidate in _MODULE_DEPENDENCIES:
            if (
                f"'{candidate}'" in message
                or f'"{candidate}"' in message
                or message.startswith(f"No module named {candidate}")
            ):
                module_name = candidate
                break
    mapped = _MODULE_DEPENDENCIES.get(module_name.split(".")[0])
    if field is None:
        field = mapped[0] if mapped else "dependencies"
    if label is None:
        label = mapped[1] if mapped else "locked runtime dependencies"
    return DVXRuntimeError(
        f"required runtime dependency is not importable while loading {context}",
        stage="dependencies",
        field=field,
        expected=f"importable {label} from the locked runtime environment",
        actual=f"{type(exc).__name__}: {exc}",
        hint=(
            "install the dvx-runtime wheel and its hashed runtime lock into a clean "
            "Python 3.11 environment; runtime never auto-installs or falls back"
        ),
    )


__all__ = ["dependency_import_error"]
