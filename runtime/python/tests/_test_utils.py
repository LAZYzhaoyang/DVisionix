# -*- coding: utf-8 -*-
"""子进程测试辅助：隔离模式运行 CLI / 脚本，模拟缺依赖与原生异常逃逸。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

BLOCKABLE_MODULES = ("numpy", "cv2", "onnxruntime")

#: 子进程一律导入当前 ``src/``（``-I`` 会忽略 PYTHONPATH；避免误测 venv 里的旧 wheel）
SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
_CLI_BOOTSTRAP = (
    "import runpy, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "sys.argv = ['dvx_runtime'] + sys.argv[2:]\n"
    "runpy.run_module('dvx_runtime', run_name='__main__')\n"
)


def run_cli(*args: str, cwd: str | None = None, timeout: int = 180) -> subprocess.CompletedProcess:
    """以用户等价方式运行 ``python -I -B -m dvx_runtime ...``（捕获 stdout/stderr）。"""
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", _CLI_BOOTSTRAP, SRC_DIR, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_python(
    code: str, *args: str, cwd: str | None = None, timeout: int = 180
) -> subprocess.CompletedProcess:
    prefix = f"import sys as _dvx_sys; _dvx_sys.path.insert(0, {SRC_DIR!r})\n"
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", prefix + code, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def blocked_modules_prefix(modules: tuple[str, ...]) -> str:
    return "\n".join(f"sys.modules[{name!r}] = None" for name in modules)


def load_with_blocked_module(module: str, package: str) -> dict[str, Any]:
    """在子进程中屏蔽一个运行依赖并尝试 load；返回诊断字典（不抛原生异常）。"""
    code = (
        "import json, sys\n" + blocked_modules_prefix((module,)) + "\nimport dvx_runtime\n"
        "try:\n"
        "    session = dvx_runtime.load(sys.argv[1])\n"
        "    session.close()\n"
        "    result = {'accepted': True}\n"
        "except dvx_runtime.DVXRuntimeError as exc:\n"
        "    result = {'stage': exc.stage, 'field': exc.field, 'message': exc.message,\n"
        "              'expected': str(exc.expected), 'actual': str(exc.actual), 'hint': exc.hint}\n"
        "except BaseException as exc:\n"
        "    result = {'native': type(exc).__name__, 'message': str(exc)}\n"
        "print(json.dumps(result, ensure_ascii=False))\n"
    )
    completed = run_python(code, package)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def cli_with_blocked_module(module: str, *args: str) -> subprocess.CompletedProcess:
    """在子进程中屏蔽依赖后按 ``python -m dvx_runtime`` 等价路径运行 CLI。"""
    code = (
        "import runpy, sys\n"
        + blocked_modules_prefix((module,))
        + "\nsys.argv = ['dvx_runtime'] + sys.argv[1:]\n"
        "runpy.run_module('dvx_runtime', run_name='__main__')\n"
    )
    return run_python(code, *args)


def parse_single_json_stdout(completed: subprocess.CompletedProcess) -> Any:
    assert completed.stdout.endswith("\n"), "successful CLI stdout must end with a newline"
    lines = completed.stdout.splitlines()
    assert len(lines) == 1, f"expected exactly one JSON line, got {len(lines)}"
    return json.loads(lines[0])


def temp_files(directory: str) -> list[str]:
    return [name for name in os.listdir(directory) if name.startswith(".dvx_runtime_out.")]
