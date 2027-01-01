# -*- coding: utf-8 -*-
"""dvx_runtime 版本读取。

版本唯一来源是独立项目的元数据（runtime/python/pyproject.toml 的
``[project].version``），通过 ``importlib.metadata`` 读取；不从主库
``dvisionix`` 取版本，也不在源码里再写一份。
"""

from importlib import metadata as _metadata

from ._errors import DVXRuntimeError


def distribution_version(name: str = "dvx-runtime") -> str:
    """返回已安装发行物的版本；未安装时给出可操作的 DVXRuntimeError。"""
    try:
        return _metadata.version(name)
    except _metadata.PackageNotFoundError as exc:
        raise DVXRuntimeError(
            "dvx-runtime distribution metadata not found",
            stage="environment",
            field="dependencies.runtime",
            expected="installed distribution 'dvx-runtime'",
            actual="not installed",
            hint=(
                "install the local dvx-runtime wheel into this interpreter "
                "(do not run from the source tree without installing)"
            ),
        ) from exc


RUNTIME_VERSION = distribution_version()
