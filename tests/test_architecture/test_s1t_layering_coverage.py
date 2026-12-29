# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 证明 S1-T assembly/extensions 被分层清单实际登记，且扩展契约不反向依赖训练/模型。
"""S1-T 分层覆盖与依赖方向测试。"""

import ast
import os

import pytest

from tools import check_layering

pytestmark = pytest.mark.unit


def _top_level_imports(path):
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    return modules


def test_s1t_modules_are_mapped_and_checked(repo_root):
    manifest = check_layering.load_manifest(
        os.path.join(repo_root, "docs", "architecture", "layers.yaml")
    )
    assembly_layer = manifest.find_layer("dvisionix.assembly")
    extensions_layer = manifest.find_layer("dvisionix.extensions")
    assert assembly_layer is not None and assembly_layer.level == 0
    assert extensions_layer is not None and extensions_layer.level == 3

    report = check_layering.check_repository(repo_root)
    assert report["violations"] == []
    # 基线 S1-D 为 208 个文件；新增 assembly.py 与 extensions.py 必须进入扫描。
    assert report["checked_files"] >= 210


def test_extensions_has_no_training_or_assembly_dependency(repo_root):
    imports = _top_level_imports(os.path.join(repo_root, "dvisionix", "extensions.py"))
    forbidden = {
        "torch",
        "dvisionix.training",
        "dvisionix.assembly",
        "dvisionix.models",
        "dvisionix.data",
        ".training",
        ".assembly",
        ".models",
        ".data",
    }
    assert not (
        imports & forbidden
    ), f"extensions 不得依赖训练/模型/数据/torch: {imports & forbidden}"


def test_training_does_not_import_assembly(repo_root):
    training_root = os.path.join(repo_root, "dvisionix", "training")
    offenders = []
    for dirpath, _dirnames, filenames in os.walk(training_root):
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            imports = _top_level_imports(path)
            if any(item in {"dvisionix.assembly", "..assembly", ".assembly"} for item in imports):
                offenders.append(os.path.relpath(path, repo_root))
    assert offenders == [], f"training 不得反向依赖 assembly: {offenders}"
