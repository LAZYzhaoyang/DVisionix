# -*- coding: utf-8 -*-
"""dvx_runtime：DVisionix 独立本地推理运行端（只读模型包 v1）。

公共入口：

    s = dvx_runtime.load(package_dir)      # 校验包并创建 CPU ORT 会话
    manifest = s.describe()                # 清单深拷贝
    raw = s.run(entry, {"image": tensor})  # 已预处理 float32 张量进 -> raw 张量出
    results = s.predict(images, tasks=None, batch_size=4)  # 路径/uint8 数组 -> 结果列表
    s.close()                              # 幂等；关闭后 run/predict 拒绝

所有可预期失败统一抛 :class:`DVXRuntimeError`。运行端只用标准库、NumPy、OpenCV
的 cv2 与 onnxruntime CPU；不 import torch、torchvision、dvisionix、onnx Python、
Pillow 或训练配置。

``import dvx_runtime`` 本身不导入 NumPy/cv2/onnxruntime；重依赖在 ``load()``/
CLI/图会话边界按需加载，任何导入失败都包装为依赖阶段的 :class:`DVXRuntimeError`。
"""

from __future__ import annotations

from typing import Any

from ._deps import dependency_import_error
from ._errors import DVXRuntimeError
from ._version import RUNTIME_VERSION

__version__ = RUNTIME_VERSION


def load(package_dir: Any):
    """校验只读目录模型包并创建 CPU 会话。

    Args:
        package_dir: 包目录路径（str/os.PathLike）；根和内部均不得含符号链接。

    Returns:
        :class:`Session`，提供 ``describe/run/predict/close``。

    Raises:
        DVXRuntimeError: 包/清单/摘要/资源/算法/provenance/依赖/图签名任一校验失败。
    """
    try:
        from ._package import load_package
        from ._session import Session
    except ImportError as exc:
        raise dependency_import_error(exc, context="dvx_runtime.load") from exc

    return Session(load_package(package_dir))


def __getattr__(name: str):
    """按需暴露 ``Session``；重依赖缺失时仍抛带诊断的 DVXRuntimeError。"""
    if name == "Session":
        try:
            from ._session import Session
        except ImportError as exc:
            raise dependency_import_error(exc, context="dvx_runtime.Session") from exc
        globals()["Session"] = Session
        return Session
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["DVXRuntimeError", "Session", "__version__", "RUNTIME_VERSION", "load"]
