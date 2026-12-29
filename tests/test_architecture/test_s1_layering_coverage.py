# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 证明 S1-M 新模块被 layers.yaml 实际登记并纳入分层扫描。
"""S1-M 分层覆盖测试：新增模块必须被 manifest 映射，检查器覆盖文件数增加。"""

import os

import pytest

from tools import check_layering

pytestmark = pytest.mark.unit


def test_s1_modules_are_mapped_and_checked(repo_root):
    manifest = check_layering.load_manifest(
        os.path.join(repo_root, "docs", "architecture", "layers.yaml")
    )
    spec_layer = manifest.find_layer("dvisionix.models.spec")
    composer_layer = manifest.find_layer("dvisionix.models.composer")
    assert spec_layer is not None and spec_layer.level == 3
    assert composer_layer is not None and composer_layer.level == 0

    report = check_layering.check_repository(repo_root)
    assert report["violations"] == []
    # 基线 S0 为 195 个文件；S1-M 新增 spec.py + composer.py 必须实际进入扫描。
    assert report["checked_files"] >= 197
