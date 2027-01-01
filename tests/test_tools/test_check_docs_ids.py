# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: tools/check_docs.py 稳定 ID 正则支持含数字域名（C-S2-*）的自测。
"""``tools/check_docs.py`` 的 C-ID 正则修复（``C-S2-*``）测试。

背景：S2 域名含数字，旧正则 ``C-[A-Z]+-\\d{2}`` 无法索引/校验 ``C-S2-01``…``C-S2-05``。
修复后统一为 ``C-[A-Z][A-Z0-9]*-\\d{2}``（``ID_PATTERNS`` 与两处定义/引用正则）。

覆盖：

1. 正则匹配/不匹配边界（含 ``C-MPKG``/``C-DVXR``/``C-BLD`` 不回归）；
2. 迷你仓库中 ``C-S2-01``…``C-S2-05`` 的定义（标题/表格行）与引用均可识别、零错误；
3. 未知 ``C-S2-06`` 引用报 ``id.unknown``；
4. 重复 ``C-S2-01`` 定义报 ``id.duplicate``（覆盖定义扫描与逐文件匹配两条路径）；
5. 真实仓库：``Checker().run()`` 零错误，且定义 universe 含 ``C-S2-01``…``C-S2-05``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools import check_docs

#: S2 契约中 5 条含数字域名的 C-ID
C_S2_IDS = tuple(f"C-S2-{n:02d}" for n in range(1, 6))

#: 迷你仓库中的 S2 契约定义（标题定义；另含 3 条既有域名的表格/标题定义作对照）
_S2_DEFINITIONS = """\
# 模型包契约

### C-S2-01 独立交付物
### C-S2-02 支持矩阵
### C-S2-03 平台与干净环境
### C-S2-04 验收矩阵
### C-S2-05 许可与权重边界

| ID | 约定 |
|---|---|
| C-MPKG-01 | 目录结构 |
| C-DVXR-06 | 独立 CLI |
| C-BLD-04 | 构包流程 |
"""


def _write(root: Path, rel_path: str, body: str) -> Path:
    """在迷你仓库里写一个文件，返回路径。"""
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _run_check_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]
) -> check_docs.Checker:
    """构造迷你仓库并只跑 ``check_ids``（定义扫描固定读模块级 ``REPO_ROOT``）。"""
    root = tmp_path / "repo"
    paths = [_write(root, rel_path, body) for rel_path, body in files.items()]
    monkeypatch.setattr(check_docs, "REPO_ROOT", root)
    checker = check_docs.Checker(root=root)
    checker.check_ids(paths)
    return checker


def _codes(bucket: list[dict]) -> list[str]:
    return [item["code"] for item in bucket]


# ---------------------------------------------------------------------------
# 1. 正则边界
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_c_id_pattern_accepts_digit_domains():
    """``C-S2-NN``（数字域名）与既有 ``C-MPKG``/``C-DVXR``/``C-BLD`` 均匹配。"""
    pattern = check_docs.ID_PATTERNS["C"]
    for ident in (*C_S2_IDS, "C-MPKG-01", "C-DVXR-06", "C-BLD-04"):
        assert pattern.fullmatch(ident), ident
    for ident in ("C-s2-01", "C-2S-01", "C--01", "C-S2-1", "C-S2-001"):
        assert pattern.fullmatch(ident) is None, ident


# ---------------------------------------------------------------------------
# 2. 迷你仓库：C-S2 定义/引用、未知引用、重复定义
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_s2_definitions_and_references_are_recognized(tmp_path, monkeypatch):
    """C-S2-01..05 的标题定义与正文引用都能被识别且不报错。"""
    refs = "、".join(f"`{ident}`" for ident in C_S2_IDS)
    checker = _run_check_ids(
        tmp_path,
        monkeypatch,
        {
            "docs/contracts/11-model-package-runtime.md": _S2_DEFINITIONS,
            "docs/guides/x.md": f"见 {refs}、`C-MPKG-01`、`C-DVXR-06`、`C-BLD-04`。\n",
        },
    )
    assert checker.errors == []
    assert checker.stats["ids_unknown_refs"] == 0
    universe = checker._definition_universe()["C"]
    assert set(C_S2_IDS) <= universe
    assert {"C-MPKG-01", "C-DVXR-06", "C-BLD-04"} <= universe


@pytest.mark.unit
def test_unknown_s2_reference_is_error(tmp_path, monkeypatch):
    """未定义的 C-S2-06 引用（旧正则下会被静默忽略）现在报 ``id.unknown``。"""
    checker = _run_check_ids(
        tmp_path,
        monkeypatch,
        {
            "docs/contracts/11-model-package-runtime.md": _S2_DEFINITIONS,
            "docs/guides/bad.md": "见 `C-S2-06` 与 `C-S2-01`。\n",
        },
    )
    assert _codes(checker.errors) == ["id.unknown"]
    assert "C-S2-06" in checker.errors[0]["message"]
    assert checker.errors[0]["line"] == 1
    assert checker.stats["ids_unknown_refs"] == 1


@pytest.mark.unit
def test_duplicate_s2_definition_is_error(tmp_path, monkeypatch):
    """同一 C-S2-01 在两个契约文件定义 → ``id.duplicate``（覆盖逐文件匹配正则）。"""
    checker = _run_check_ids(
        tmp_path,
        monkeypatch,
        {
            "docs/contracts/a.md": "# A\n\n### C-S2-01 甲\n",
            "docs/contracts/b.md": "# B\n\n### C-S2-01 乙\n",
        },
    )
    assert _codes(checker.errors) == ["id.duplicate"]
    assert "C-S2-01" in checker.errors[0]["message"]


# ---------------------------------------------------------------------------
# 3. 真实仓库门禁
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_repository_indexes_c_s2_definitions():
    """真实仓库：文档体系零错误，C-S2-01..05 进入定义 universe，无未知引用。"""
    checker = check_docs.Checker()
    checker.run()
    assert checker.errors == []
    universe = checker._definition_universe()["C"]
    assert [ident for ident in C_S2_IDS if ident not in universe] == []
    assert checker.stats["ids_unknown_refs"] == 0
