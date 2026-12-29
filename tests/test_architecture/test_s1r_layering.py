# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R 新模块分层登记、窄例外与惰性加载守卫。
"""S1-R layering coverage and lazy built-in resolution tests."""

import ast
import os
import subprocess
import sys

import pytest

from tools import check_layering

pytestmark = pytest.mark.unit


def test_s1r_modules_are_mapped_and_narrow_exception_is_registered(repo_root):
    manifest = check_layering.load_manifest(
        os.path.join(repo_root, "docs", "architecture", "layers.yaml")
    )
    embedding_layer = manifest.find_layer("dvisionix.models.embedding")
    retrieval_layer = manifest.find_layer("dvisionix.training.tasks.retrieval")
    assert embedding_layer is not None and embedding_layer.level == 0
    assert retrieval_layer is not None and retrieval_layer.level == 2

    report = check_layering.check_repository(repo_root)
    assert report["violations"] == []
    # S1-T基线 210 个文件；S1-R 新模块必须实际进入扫描。
    assert report["checked_files"] >= 213
    used = {
        (item.get("from"), item.get("to"), item["rule"]): item["hits"]
        for item in report["exceptions_used"]
    }
    assert used.get(("dvisionix/models/embedding.py", "dvisionix/models/composer.py", "R2")) == 1


def test_retrieval_task_does_not_import_assembly_models_or_plugins(repo_root):
    path = os.path.join(repo_root, "dvisionix", "training", "tasks", "retrieval.py")
    tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
    package = "dvisionix.training.tasks"
    targets = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = check_layering.resolve_relative_import(package, node.level, node.module)
                if base:
                    targets.add(base)
            elif node.module:
                targets.add(node.module)
    assert "dvisionix.assembly" not in targets
    assert "dvisionix.models" not in targets
    assert "importlib" not in targets
    # The extension contract is the only shared framework module used here.
    assert "dvisionix.extensions" in targets


def test_importing_assembly_does_not_import_retrieval_task_or_register_it(repo_root):
    code = (
        "import sys\n"
        "import dvisionix.assembly\n"
        "assert 'dvisionix.training.tasks.retrieval' not in sys.modules\n"
        "from dvisionix.registry import TASKS\n"
        "assert 'retrieval' not in TASKS\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
