#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 文档体系校验工具（链接 / 元信息 / 索引 / 稳定 ID / AGENTS 规模 / status 版本一致性）。
"""文档体系校验工具。

用法::

    python tools/check_docs.py              # 人类可读输出
    python tools/check_docs.py --json       # 机器可读 JSON（stdout 只有 JSON）
    python tools/check_docs.py --no-fail    # 有问题也返回 0（仅报告用）

检查项（对应 ``docs/README.md`` §5 与 ``AGENTS.md`` 第 6 节）：

1. 元信息头：``docs/`` 下当前文档（排除 ``archive/``、``_plan/``、``_templates/``）
   H1 之后必须出现 4 行 ``> 状态/受众/更新触发/相关``。
2. 相对 Markdown 链接与图片路径存在（跳过 http(s)/mailto/纯锚点）。
3. 索引完整性：当前文档必须在 ``docs/README.md`` 出现；归档文件必须在
   ``docs/archive/README.md`` 出现。
4. 稳定 ID：``DR-xxx``/``ADR-xxxx``/``BUG-xxx``/``TD-xxx``/``LIM-xxx``/``C-xxx``
   定义唯一、且被引用的 ID 必须有定义（``docs/_plan/`` 与 ``docs/archive/`` 不参与引用检查）。
5. ``AGENTS.md``：行数 ≤150 且包含 6 个必需章节标题。
6. ``docs/todo/status.md`` 的版本号与 ``dvisionix/__init__.py`` 的 ``__version__`` 一致。

退出码：0 = 通过；1 = 存在错误；2 = 仓库结构/参数错误。
本工具只读，不修改任何文件，不 import torch。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: 不要求元信息头的目录（相对仓库根）
SKIP_META_PREFIXES = (
    "docs/archive/",
    "docs/_plan/",
    "docs/_templates/",
)

#: 不参与「被引用 ID 必须存在」检查的目录
SKIP_REF_PREFIXES = (
    "docs/archive/",
    "docs/_plan/",
    "docs/_templates/",
)

#: 根级文件不要求元信息头
ROOT_DOCS = ("README.md", "AGENTS.md", "CHANGELOG.md")

#: 元信息头字段
META_FIELDS = ("状态", "受众", "更新触发", "相关")

#: AGENTS.md 必需章节标题
AGENTS_REQUIRED_HEADINGS = (
    "## 1. 一分钟认识项目",
    "## 2. 环境与常用命令",
    "## 3. 目录地图与必读文档",
    "## 4. 硬性工程约束",
    "## 5. 高风险停手条件",
    "## 6. PR 前检查清单",
)
AGENTS_MAX_LINES = 150
LOCAL_AGENTS_MAX_LINES = 15

#: 稳定 ID 正则
ID_PATTERNS = {
    "DR": re.compile(r"\bDR-[A-Z]+-\d{2}\b"),
    "ADR": re.compile(r"\bADR-\d{4}\b"),
    "BUG": re.compile(r"\bBUG-\d{3}\b"),
    "TD": re.compile(r"\bTD-\d{3}\b"),
    "LIM": re.compile(r"\bLIM-\d{3}\b"),
    "C": re.compile(r"\bC-[A-Z]+-\d{2}\b"),
}

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
H1_RE = re.compile(r"^#\s+")
VERSION_RE = re.compile(r"\bv?(\d+\.\d+\.\d+)\b")


class Checker:
    """收集错误/警告并按类别输出。"""

    def __init__(self) -> None:
        self.errors: list[dict] = []
        self.warnings: list[dict] = []
        self.stats: dict[str, int] = {}

    # ------------------------------------------------------------------
    def _add(self, bucket: list, code: str, path: Path | str, line: int, message: str) -> None:
        rel = str(Path(path).relative_to(REPO_ROOT)) if Path(path).is_absolute() else str(path)
        bucket.append({"code": code, "path": rel, "line": line, "message": message})

    def error(self, code: str, path, line: int, message: str) -> None:
        self._add(self.errors, code, path, line, message)

    def warning(self, code: str, path, line: int, message: str) -> None:
        self._add(self.warnings, code, path, line, message)

    # ------------------------------------------------------------------
    def local_agent_files(self) -> list[Path]:
        """非根级的目录局部导航 ``AGENTS.md``。"""
        skip_parts = {
            ".git",
            "node_modules",
            "build",
            "dist",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "__pycache__",
            "dvisionix.egg-info",
        }
        result = []
        for candidate in sorted(REPO_ROOT.rglob("AGENTS.md")):
            if candidate == REPO_ROOT / "AGENTS.md":
                continue
            if skip_parts & set(candidate.parts):
                continue
            result.append(candidate)
        return result

    def md_files(self) -> list[Path]:
        files = sorted(REPO_ROOT.glob("docs/**/*.md"))
        for name in ROOT_DOCS:
            candidate = REPO_ROOT / name
            if candidate.is_file():
                files.append(candidate)
        files.extend(self.local_agent_files())
        return files

    def is_current_doc(self, path: Path) -> bool:
        """``docs/`` 下需要遵守元信息/索引规则的当前文档。"""
        rel = path.relative_to(REPO_ROOT).as_posix()
        if not rel.startswith("docs/"):
            return False
        if rel == "docs/README.md":
            return False
        return not rel.startswith(SKIP_META_PREFIXES)

    # ------------------------------------------------------------------
    def check_meta_headers(self, files: list[Path]) -> None:
        self.stats["current_docs"] = 0
        for path in files:
            if not self.is_current_doc(path):
                continue
            self.stats["current_docs"] += 1
            lines = path.read_text(encoding="utf-8").splitlines()
            h1 = next((i for i, ln in enumerate(lines) if H1_RE.match(ln)), None)
            if h1 is None:
                self.error("meta.no_h1", path, 0, "文档缺少 H1 标题")
                continue
            window = lines[h1 + 1 : h1 + 8]
            for field in META_FIELDS:
                hit = next((ln for ln in window if ln.lstrip("> ").startswith(field + ":")), None)
                if hit is None:
                    self.error("meta.missing", path, h1 + 1, f"缺少元信息头字段「{field}」")
            status_line = next((ln for ln in window if ln.lstrip("> ").startswith("状态:")), None)
            if status_line is not None:
                value = status_line.split(":", 1)[1].strip()
                # 允许「生效（P2 建立；…）」这类带备注的写法，取括号前的基值
                base_value = re.split(r"[（(]", value, 1)[0].strip()
                if base_value not in {"草稿", "生效", "归档"}:
                    self.warning(
                        "meta.status_value",
                        path,
                        h1 + 1,
                        f"状态取值应为 草稿/生效/归档（可带备注），当前为 {value!r}",
                    )
            trig = next((ln for ln in window if ln.lstrip("> ").startswith("更新触发:")), None)
            if trig is not None and len(trig.split(":", 1)[1].strip()) < 2:
                self.error("meta.trigger_empty", path, h1 + 1, "更新触发为空")

    # ------------------------------------------------------------------
    def check_links(self, files: list[Path]) -> None:
        checked = 0
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith("docs/_plan/"):
                # 临时工作区允许引用尚未生成的文件（P2–P5 期间）
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for target in LINK_RE.findall(line):
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    local = target.split("#", 1)[0]
                    if not local:
                        continue
                    resolved = (path.parent / local).resolve()
                    checked += 1
                    if not resolved.exists():
                        self.error("link.broken", path, lineno, f"链接目标不存在: {target}")
        self.stats["links_checked"] = checked

    # ------------------------------------------------------------------
    def check_index(self, files: list[Path]) -> None:
        index = REPO_ROOT / "docs" / "README.md"
        archive_index = REPO_ROOT / "docs" / "archive" / "README.md"
        index_text = index.read_text(encoding="utf-8") if index.is_file() else ""
        archive_text = archive_index.read_text(encoding="utf-8") if archive_index.is_file() else ""
        missing = 0
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            if not rel.startswith("docs/") or rel == "docs/README.md":
                continue
            basename = path.name
            if rel.startswith("docs/archive/"):
                if rel == "docs/archive/README.md":
                    continue
                if basename not in archive_text:
                    self.error("index.archive_missing", path, 0, "归档文件未登记到 archive/README")
                    missing += 1
                continue
            if rel.startswith(("docs/_plan/", "docs/_templates/")):
                continue
            # 索引里允许写带/不带 docs/ 前缀的路径或文件名
            if basename not in index_text and rel not in index_text:
                self.error("index.missing", path, 0, "文档未登记到 docs/README 索引")
                missing += 1
        self.stats["index_missing"] = missing

    # ------------------------------------------------------------------
    def _definition_universe(self) -> dict[str, set[str]]:
        universe: dict[str, set[str]] = {key: set() for key in ID_PATTERNS}
        # ADR 由文件名定义
        for path in (REPO_ROOT / "docs" / "decisions").glob("[0-9][0-9][0-9][0-9]-*.md"):
            universe["ADR"].add("ADR-" + path.name[:4])
        # 表格行/标题行中的定义
        definition_re = re.compile(
            r"^\s*(?:\|\s*|#{2,4}\s+)`?"
            r"(DR-[A-Z]+-\d{2}|BUG-\d{3}|TD-\d{3}|LIM-\d{3}|C-[A-Z]+-\d{2})`?\b"
        )
        scan_roots = {
            "DR": REPO_ROOT / "docs" / "domain",
            "BUG": REPO_ROOT / "docs" / "todo",
            "TD": REPO_ROOT / "docs" / "todo",
            "LIM": REPO_ROOT / "docs" / "todo",
            "C": REPO_ROOT / "docs" / "contracts",
        }
        for kind, root in scan_roots.items():
            if not root.is_dir():
                continue
            for path in root.glob("*.md"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    match = definition_re.search(line)
                    if match and ID_PATTERNS[kind].fullmatch(match.group(1)):
                        universe[kind].add(match.group(1))
        return universe

    def check_ids(self, files: list[Path]) -> None:
        universe = self._definition_universe()
        seen: dict[str, str] = {}
        # 定义唯一性（同一 ID 不允许在两个文件里被定义）
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith(SKIP_REF_PREFIXES):
                continue
            kind_root = None
            for kind, prefix in (
                ("DR", "docs/domain/"),
                ("BUG", "docs/todo/"),
                ("TD", "docs/todo/"),
                ("LIM", "docs/todo/"),
                ("C", "docs/contracts/"),
            ):
                if rel.startswith(prefix) and path.name != "README.md":
                    kind_root = kind
                    break
            if kind_root is None:
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                match = re.match(
                    r"^\s*(?:\|\s*|#{2,4}\s+)`?"
                    r"(DR-[A-Z]+-\d{2}|BUG-\d{3}|TD-\d{3}|LIM-\d{3}|C-[A-Z]+-\d{2})`?\b",
                    line,
                )
                if not match:
                    continue
                ident = match.group(1)
                if not ID_PATTERNS[kind_root].fullmatch(ident):
                    continue
                if ident in seen and seen[ident] != rel:
                    self.error("id.duplicate", path, lineno, f"{ident} 已在 {seen[ident]} 定义过")
                seen[ident] = rel
        # 引用可解析（当前文档 + 根级文档；跳过 archive/_plan/_templates）
        unknown = 0
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith(SKIP_REF_PREFIXES):
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for kind, pattern in ID_PATTERNS.items():
                    for ident in pattern.findall(line):
                        if ident not in universe[kind]:
                            # 定义行自身已在 universe 中，这里只会是引用
                            self.error(
                                "id.unknown",
                                path,
                                lineno,
                                f"引用的 {ident} 没有定义（定义应在 {kind} 对应目录）",
                            )
                            unknown += 1
        self.stats["ids_defined"] = sum(len(v) for v in universe.values())
        self.stats["ids_unknown_refs"] = unknown

    # ------------------------------------------------------------------
    def check_local_agents(self) -> None:
        """目录局部导航：≤15 行、4 行元信息、且登记在 docs/README。"""
        index_text = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
        navs = self.local_agent_files()
        self.stats["local_navs"] = len(navs)
        for path in navs:
            rel = path.relative_to(REPO_ROOT).as_posix()
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) > LOCAL_AGENTS_MAX_LINES:
                self.error(
                    "local_nav.too_long",
                    path,
                    0,
                    f"局部导航超过 {LOCAL_AGENTS_MAX_LINES} 行（当前 {len(lines)}）",
                )
            h1 = next((i for i, ln in enumerate(lines) if H1_RE.match(ln)), None)
            if h1 is None:
                self.error("local_nav.no_h1", path, 0, "缺少 H1 标题")
            else:
                window = lines[h1 + 1 : h1 + 8]
                for field in META_FIELDS:
                    if not any(ln.lstrip("> ").startswith(field + ":") for ln in window):
                        self.error("local_nav.meta", path, h1 + 1, f"缺少元信息字段「{field}」")
            if rel not in index_text:
                self.error("local_nav.unregistered", path, 0, "局部导航未登记到 docs/README 索引")

    # ------------------------------------------------------------------
    def check_agents(self) -> None:
        path = REPO_ROOT / "AGENTS.md"
        if not path.is_file():
            self.error("agents.missing", path, 0, "缺少根级 AGENTS.md")
            return
        lines = path.read_text(encoding="utf-8").splitlines()
        self.stats["agents_lines"] = len(lines)
        if len(lines) > AGENTS_MAX_LINES:
            self.error(
                "agents.too_long",
                path,
                0,
                f"AGENTS.md 超过 {AGENTS_MAX_LINES} 行（当前 {len(lines)}）",
            )
        text = "\n".join(lines)
        for heading in AGENTS_REQUIRED_HEADINGS:
            if heading not in text:
                self.error("agents.heading", path, 0, f"缺少必需章节: {heading}")

    # ------------------------------------------------------------------
    def check_status_version(self) -> None:
        status_path = REPO_ROOT / "docs" / "todo" / "status.md"
        init_path = REPO_ROOT / "dvisionix" / "__init__.py"
        if not status_path.is_file() or not init_path.is_file():
            self.warning(
                "status.missing", status_path, 0, "status.md 或 __init__.py 不存在，跳过版本校验"
            )
            return
        init_text = init_path.read_text(encoding="utf-8")
        match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", init_text)
        if not match:
            self.error("status.version_source", init_path, 0, "未找到 __version__")
            return
        version = match.group(1)
        status_text = status_path.read_text(encoding="utf-8")
        versions = set(re.findall(r"\bv?(\d+\.\d+\.\d+)\b", status_text))
        if version not in versions:
            self.error(
                "status.version_mismatch",
                status_path,
                0,
                f"status.md 未出现当前版本 {version}（找到: {sorted(versions)}）",
            )

    # ------------------------------------------------------------------
    def run(self) -> None:
        files = self.md_files()
        self.check_meta_headers(files)
        self.check_links(files)
        self.check_index(files)
        self.check_ids(files)
        self.check_agents()
        self.check_local_agents()
        self.check_status_version()


def main() -> int:
    parser = argparse.ArgumentParser(description="DVisionix 文档体系校验")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--no-fail", action="store_true", help="有问题也返回 0")
    args = parser.parse_args()

    if not (REPO_ROOT / "docs").is_dir():
        print(f"错误：{REPO_ROOT}/docs 不存在", file=sys.stderr)
        return 2

    checker = Checker()
    checker.run()

    payload = {
        "ok": not checker.errors,
        "errors": checker.errors,
        "warnings": checker.warnings,
        "stats": checker.stats,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"仓库根：{REPO_ROOT}")
        print("统计：" + ", ".join(f"{k}={v}" for k, v in sorted(checker.stats.items())))
        for bucket, title in ((checker.errors, "错误"), (checker.warnings, "警告")):
            if not bucket:
                continue
            print(f"\n{title}（{len(bucket)}）:")
            for item in bucket:
                print(f"  [{item['code']}] {item['path']}:{item['line']} - {item['message']}")
        print(
            "\n[通过] 文档体系检查无错误。"
            if not checker.errors
            else f"\n[失败] 共 {len(checker.errors)} 个错误。"
        )

    if checker.errors and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
