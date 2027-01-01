# -*- coding: utf-8 -*-
"""S2 反向打包配置断言：主包不携带运行端/构包器；运行端项目独立且只依赖锁定运行栈。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import tomllib

from tools._s2_package import profiles

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_PYPROJECT = REPO_ROOT / "pyproject.toml"
RUNTIME_DIR = REPO_ROOT / "runtime" / "python"
RUNTIME_PYPROJECT = RUNTIME_DIR / "pyproject.toml"
MANIFEST_IN = REPO_ROOT / "MANIFEST.in"


def _read_toml(path):
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_strings(item)


def test_manifest_prunes_runtime_project_from_main_sdist():
    lines = [line.strip() for line in MANIFEST_IN.read_text(encoding="utf-8").splitlines()]
    assert "prune runtime" in lines
    for prefix in ("prune tests", "prune docs", "prune .github", "prune tools"):
        assert prefix in lines


def test_main_distribution_does_not_ship_or_depend_on_runtime_builder():
    payload = _read_toml(MAIN_PYPROJECT)
    project = payload["project"]
    assert project["name"] == "dvisionix"
    assert (
        "version" not in project and "dynamic" in project
    )  # 版本唯一来源仍是 dvisionix/__init__.py

    find = payload["tool"]["setuptools"]["packages"]["find"]
    assert find["include"] == ["dvisionix*"]
    assert set(find["exclude"]) >= {"tests*", "tools*", "configs*", "docs*"}
    assert not any("runtime" in pattern for pattern in find["include"] + find["exclude"])

    dependencies = list(_all_strings(project.get("dependencies", [])))
    dependencies += list(_all_strings(project.get("optional-dependencies", {})))
    assert not [item for item in dependencies if "dvx-runtime" in item or "dvx_runtime" in item]
    assert not [item for item in dependencies if item.startswith("runtime")]

    assert not (REPO_ROOT / "dvx_runtime").exists()
    assert not (REPO_ROOT / "dvisionix" / "runtime").exists()
    assert (RUNTIME_DIR / "src" / "dvx_runtime").is_dir()


def test_runtime_project_is_independent_and_uses_locked_versions():
    payload = _read_toml(RUNTIME_PYPROJECT)
    project = payload["project"]
    version = profiles.read_runtime_version()
    assert project["name"] == "dvx-runtime"
    assert project["version"] == version
    assert project["requires-python"] == ">=3.11,<3.12"
    assert project["dependencies"] == [
        "numpy==2.4.6",
        "opencv-python-headless==5.0.0.93",
        "onnxruntime==1.31.0",
    ]
    find = payload["tool"]["setuptools"]["packages"]["find"]
    assert find == {"where": ["src"], "include": ["dvx_runtime*"]}

    runtime_strings = list(_all_strings(project)) + list(_all_strings(payload.get("project", {})))
    for forbidden in ("torch", "torchvision", "dvisionix", "Pillow", "onnx==", "onnx>="):
        assert not [item for item in runtime_strings if forbidden in item]

    pins = profiles.parse_runtime_lock()
    distributions = profiles.runtime_distributions()
    for dependency in project["dependencies"]:
        name, pin = dependency.split("==")
        assert pins[name]["version"] == pin
        assert distributions.get(name) == pin
    assert "opencv-python" not in pins

    for relative in (
        "README.md",
        "LICENSE",
        "locks/linux-x86_64-cp311.txt",
        "integration/README.md",
        "integration/clean_check.py",
        "src/dvx_runtime/__init__.py",
        "src/dvx_runtime/__main__.py",
        "src/dvx_runtime/_deps.py",
        "src/dvx_runtime/_package.py",
        "tests/_onnx_fixture.py",
        "tests/_package_fixture.py",
    ):
        assert (RUNTIME_DIR / relative).is_file(), relative


def test_runtime_has_no_repo_source_imports_or_console_entrypoints():
    payload = _read_toml(RUNTIME_PYPROJECT)
    project = payload["project"]
    assert "scripts" not in project
    assert "entry-points" not in project
    assert "gui-scripts" not in project

    forbidden = {"torch", "torchvision", "dvisionix", "onnx", "PIL"}
    source_dir = RUNTIME_DIR / "src" / "dvx_runtime"
    for path in sorted(source_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            roots = []
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = [(node.module or "").split(".")[0]]
            for root in roots:
                assert root not in forbidden, f"{path}: imports forbidden module {root}"


def test_builder_private_adapter_is_not_declared_as_runtime_dependency():
    payload = _read_toml(MAIN_PYPROJECT)
    project = payload["project"]
    scripts = project.get("scripts", {})
    assert not [name for name in scripts if "s2" in name or "package" in name]
    runtime_strings = list(_all_strings(payload))
    assert not [item for item in runtime_strings if "s2_package" in item]
    assert (REPO_ROOT / "tools" / "build_model_package.py").is_file()
    assert not (RUNTIME_DIR / "src" / "dvx_runtime" / "s2_package").exists()
