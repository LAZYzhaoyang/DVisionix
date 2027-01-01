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
7. 文档-实现口径（``BUG-054``；错误/警告 code 以 ``stale_claim.`` 开头）：扫描当前
   文档（``docs/`` 下排除 ``archive/``、``_plan/``、``_templates/``、``decisions/``、
   ``todo/``，另含根级 ``README.md``/``AGENTS.md``）中把**已失效的配置键 / 旧限制**
   当作现状的声明——``training.callbacks``/``training.gradient_clip_value`` 作为
   YAML 键或配置路径、旧 DDP「需要 2+ CUDA 卡」要求、DINO 去噪「未修复」残留、
   未限定「仅任务指标」的「rank≠0 的 ``val_*`` 恒为 0」、``ema_last.pt`` 仍
   「无 rank0 守卫 / 多 rank 竞争写」的过时声明（``BUG-055`` 已 fixed，现仅 rank0
   原子写盘；正向「仅 rank0 写」为真、不报错）。同一段落含否定/历史语境（「旧/无效/
   不要写/声称/已过时」等，见 :data:`STALE_CLAIM_NEGATION_HINTS`）视为合法说明并
   跳过；合法警告语境缺少 ``BUG-``/``TD-`` 链接时只报 ``stale_claim.missing_link``
   警告（不阻断）。规则与白名单取舍见 :meth:`Checker.check_stale_claims` 的 docstring。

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
    "C": re.compile(r"\bC-[A-Z][A-Z0-9]*-\d{2}\b"),
}

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
H1_RE = re.compile(r"^#\s+")
VERSION_RE = re.compile(r"\bv?(\d+\.\d+\.\d+)\b")

# ---------------------------------------------------------------------------
# 「文档-实现口径」校验（BUG-054）的扫描范围、规则与白名单
# ---------------------------------------------------------------------------

#: 不参与「文档-实现口径」校验的目录（相对仓库根）。理由：这些位置出现旧键/旧说法
#: 属于合法历史语境——``archive/`` 是历史快照、``_plan/`` 是临时工作区、``_templates/``
#: 是模板、``decisions/`` 是只增不改的 ADR、``todo/`` 是缺陷/债清单（本来就要引用
#: 错误键与旧说法）。``CHANGELOG.md`` 按版本记录历史行为，同样不在 ``current`` 集。
STALE_CLAIM_SKIP_PREFIXES = (
    "docs/archive/",
    "docs/_plan/",
    "docs/_templates/",
    "docs/decisions/",
    "docs/todo/",
)

#: 参与「文档-实现口径」校验的根级文档（docs/ 下当前文档全部参与）。
STALE_CLAIM_ROOT_DOCS = ("README.md", "AGENTS.md")

#: 否定/历史/限定语境提示：同一段落（空行分隔）内出现任一提示，即视为「合法说明」
#: 而不是「把错误键当现状」，跳过硬错误判定。宁可漏报也把误报压到 0。
STALE_CLAIM_NEGATION_HINTS = (
    "不要写",
    "不要用",
    "不能",
    "无法",
    "无效",
    "不生效",
    "不识别",
    "不读取",
    "旧键",
    "旧文档",
    "旧写法",
    "旧说法",
    "旧断言",
    "旧版本",
    "旧口径",
    "历史",
    "作废",
    "已过时",
    "错误",
    "不是",
    "并非",
    "不得",
    "禁止",
    "忽略",
    "声称",
    "只对",
    "不要求",
    "无需",
    "不适用",
    "不必须",
    "任务指标",
)

#: 「rank≠0 的 ``val_*`` 恒为 0」类规则额外白名单：限定为任务指标/全局/单卡说明即合法。
RANK_VAL_ZERO_ALLOW_HINTS = (
    "仍为 0",
    "均为 0",
    "全局",
    "不完整",
    "仅任务",
    "单卡",
    "任务指标",
)

#: 失效配置键的「配置路径」形态（点号写法）。``gradient_clip_value`` 只是 Trainer
#: 的 Python 参数（已校验确有该形参），不算配置键，故只认 ``training.`` 前缀形态。
STALE_CONFIG_KEY_PATTERNS = (
    ("training.callbacks", re.compile(r"\btraining\.callbacks\b")),
    ("training.gradient_clip_value", re.compile(r"\btraining\.gradient_clip_value\b")),
)

FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
YAML_CALLBACK_KEY_RE = re.compile(r"^\s*callbacks\s*:")
YAML_GRADIENT_VALUE_KEY_RE = re.compile(r"^\s*gradient_clip_value\s*:")
YAML_TRAINING_SECTION_RE = re.compile(r"^training\s*:\s*$")
YAML_INLINE_TRAINING_MAPPING_RE = re.compile(r"\btraining\s*:\s*\{[^}\n]*\bcallbacks\s*:")

#: 旧 DDP 卡数要求（当前实现：CPU gloo 2 进程即可；torchrun/N 卡只是可选形态之一）。
DDP_CARD_CLAIM_PATTERNS = (
    re.compile(
        r"(?:必须|需要|须|要求|需)[^。；;，,\n]{0,12}(?:2|两)\s*(?:\+|个|张|块)?\s*"
        r"(?:张|块)?\s*(?:以上)?\s*(?:的)?\s*(?:CUDA|GPU)\s*卡"
    ),
    re.compile(
        r"(?:必须|需要|须|要求)[^。；;，,\n]{0,12}(?:2|两)\s*(?:\+|个|张|块)?\s*(?:张|块)?\s*卡"
    ),
    re.compile(r"(?:2|两)\s*\+\s*(?:张|块)?\s*(?:CUDA|GPU)\s*卡"),
)
#: 具体测试文件的 GPU 前置条件（如 ``test_ddp_smoke.py``）不是「DDP 现状」声明。
DDP_CARD_CLAIM_ALLOW_HINTS = ("test_", "CPU gloo", "gloo")

#: DINO 去噪「未修复」的过时声明：P0 已修（``BUG-005`` fixed@52a621b），现在为真。
DINO_UNFIXED_PATTERNS = (
    re.compile(r"(?:DINO|去噪)[^\n]{0,60}(?:未修复|尚未修复|仍未修|仍错误|仍为错误|还是错的)"),
    re.compile(r"(?:未修复|尚未修复)[^\n]{0,60}(?:DINO|去噪)"),
)
DINO_UNFIXED_ALLOW_HINTS = ("已修复", "fixed@", "已修正", "现已修复")

#: 「rank≠0 的 ``val_*`` 恒为 0」未限定「仅任务指标」的旧口径（v2.0.2 起验证标量是全局值）。
RANK_ZERO_MARKER_RE = re.compile(r"rank\s*[≠!=]+\s*0|非\s*rank\s*0")
RANK_VAL_ZERO_CLAIM_RE = re.compile(r"(?:恒为|恒等于|始终为|永远是|一律为|全为|全是)\s*0")

#: ``ema_last.pt`` 的 rank0 守卫已由 ``BUG-055`` 修复（fixed@bd419ec：仅 rank0 原子写盘，
#: 非 rank0 跳过并记录 info，``on_train_end`` 末尾 barrier）。因此「仍无 rank0 守卫 /
#: 多 rank 竞争写」是**过时声明**；正向「仅 rank0 写」现在为真，不报错。
#: 只在 ``ema_last`` 所在分句内匹配（按分号/句号切分），避免把同一行描述
#: ``best.onnx``/``history.csv`` 的「仅 rank0 写」误算到 ``ema_last.pt`` 头上。
EMA_LAST_NO_GUARD_PATTERNS = (
    re.compile(
        r"(?:仍|还|尚)?(?:无|没有|缺少|缺乏|未加|未设置|不存在|缺)[^\n]{0,10}rank\s*0\s*守卫"
    ),
    re.compile(r"rank\s*0\s*守卫[^\n]{0,10}(?:缺失|未生效|未加|不存在|待补|仍无|没有)"),
    re.compile(
        r"(?:多\s*rank|各\s*rank|所有\s*rank|每个\s*rank|非\s*rank\s*0)[^\n]{0,8}"
        r"(?:并发|竞争|同时|都|各自|也)[^\n]{0,6}(?:写|落盘|导出)"
    ),
    re.compile(
        r"(?:并发|竞争)(?:写|写盘|落盘)[^\n]{0,10}ema_last|"
        r"ema_last[^\n]{0,12}(?:并发|竞争)(?:写|写盘|落盘)"
    ),
)
#: ``ema_last`` 规则的历史语境白名单：把旧说法标为已修复/过时/历史/旧文档等。
#: 只作用于 ``ema_last`` 所在分句，避免一条旧说法被同段的无关词掩盖；正向
#: 「仅 rank0 写」本身不命中 :data:`EMA_LAST_NO_GUARD_PATTERNS`，无需白名单。
EMA_LAST_ALLOW_HINTS = (
    "已修复",
    "fixed@",
    "过时",
    "已作废",
    "已改为",
    "不再",
    "旧文档",
    "旧说法",
    "旧口径",
    "旧版",
    "旧实现",
    "旧行为",
    "历史",
    "声称",
    "此前",
)

#: 合法警告语境需引用的稳定 ID（BUG-054 的 DoD：每条冲突有 BUG/TD 链接）。
TRACEABILITY_ID_RE = re.compile(r"\bBUG-\d{3}\b|\bTD-\d{3}\b")


def _ema_last_lacks_rank_guard_claim(line: str) -> bool:
    """判断一行是否在 ``ema_last`` 所在分句内声明「仍无 rank0 守卫/多 rank 竞争写」。

    先按分号/句号切分句，避免把同一行描述 ``best.onnx``/``history.csv`` 的
    「仅 rank0 写」误算到 ``ema_last.pt`` 头上；分句命中 :data:`EMA_LAST_ALLOW_HINTS`
    （已修复/旧说法已过时/历史说明等）时跳过，避免把历史说明当成现状声明。
    """
    for chunk in re.split(r"[；;。]", line):
        if "ema_last" not in chunk:
            continue
        if _has_hint(chunk, EMA_LAST_ALLOW_HINTS):
            continue
        if any(pattern.search(chunk) for pattern in EMA_LAST_NO_GUARD_PATTERNS):
            return True
    return False


def _blank_line_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """按空行切分段落，返回 1-based 闭区间 ``[(start, end), ...]``。"""
    blocks: list[tuple[int, int]] = []
    start: int | None = None
    for lineno, line in enumerate(lines, start=1):
        if line.strip():
            if start is None:
                start = lineno
        elif start is not None:
            blocks.append((start, lineno - 1))
            start = None
    if start is not None:
        blocks.append((start, len(lines)))
    return blocks


def _fenced_blocks(lines: list[str]) -> list[tuple[int, list[str]]]:
    """返回 Markdown fenced code block：``(内容首行行号, 内容行列表)``。"""
    blocks: list[tuple[int, list[str]]] = []
    fence_char = ""
    fence_len = 0
    start = 0
    buf: list[str] = []
    for lineno, line in enumerate(lines, start=1):
        match = FENCE_RE.match(line)
        if not fence_char:
            if match:
                marker = match.group(1)
                fence_char, fence_len = marker[0], len(marker)
                start = lineno + 1
                buf = []
            continue
        if match and match.group(1)[0] == fence_char and len(match.group(1)) >= fence_len:
            blocks.append((start, buf))
            fence_char, fence_len = "", 0
            buf = []
        else:
            buf.append(line)
    return blocks


def _has_hint(text: str, hints: tuple[str, ...]) -> bool:
    return any(hint in text for hint in hints)


class Checker:
    """收集错误/警告并按类别输出。"""

    def __init__(self, root: Path | str | None = None) -> None:
        #: 仓库根目录；默认真实仓库，测试可传 ``tmp_path`` 造迷你文档树。
        self.root = Path(root).resolve() if root is not None else REPO_ROOT
        self.errors: list[dict] = []
        self.warnings: list[dict] = []
        self.stats: dict[str, int] = {}

    # ------------------------------------------------------------------
    def _add(self, bucket: list, code: str, path: Path | str, line: int, message: str) -> None:
        resolved = Path(path)
        rel = str(resolved.relative_to(self.root)) if resolved.is_absolute() else str(path)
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
            r"(DR-[A-Z]+-\d{2}|BUG-\d{3}|TD-\d{3}|LIM-\d{3}|C-[A-Z][A-Z0-9]*-\d{2})`?\b"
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
                    r"(DR-[A-Z]+-\d{2}|BUG-\d{3}|TD-\d{3}|LIM-\d{3}|C-[A-Z][A-Z0-9]*-\d{2})`?\b",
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
    def is_stale_claim_doc(self, path: Path) -> bool:
        """是否属于「文档-实现口径」校验的当前文档集合。"""
        try:
            rel = path.relative_to(self.root).as_posix()
        except ValueError:
            return False
        if rel.startswith(STALE_CLAIM_SKIP_PREFIXES):
            return False
        if rel.startswith("docs/"):
            return True
        return rel in STALE_CLAIM_ROOT_DOCS

    def check_stale_claims(self, files: list[Path] | None = None) -> None:
        """文档-实现口径（BUG-054）：把已失效键/旧限制当现状的声明判 error。

        扫描对象：``docs/`` 下当前文档（排除 :data:`STALE_CLAIM_SKIP_PREFIXES`）加根级
        ``README.md``/``AGENTS.md``；``CHANGELOG.md`` 属历史版本记录，不扫描。

        规则（低误报，命中即 error）：

        - ``stale_claim.invalid_config_key``：``training.callbacks`` /
          ``training.gradient_clip_value`` 作为 YAML 键（``training:`` 下的
          ``callbacks:``/``gradient_clip_value:``）或点号配置路径出现；
        - ``stale_claim.ddp_card_requirement``：「DDP 必须 2+ CUDA 卡」类旧卡数要求
          （具体测试文件的 GPU 前置条件，如 ``test_ddp_smoke.py``，不算现状声明）；
        - ``stale_claim.dino_denoising_unfixed``：DINO 去噪「未修复」残留——P0 已修
          （``BUG-005`` fixed@52a621b），故「已修复」方向现在为真、不校验，只防反向残留；
        - ``stale_claim.rank_val_zero``：未限定「仅任务指标/全局值」的
          「rank≠0 的 ``val_*`` 恒为 0」旧口径（验证标量自 v2.0.2 起是全局加权值）；
        - ``stale_claim.artifact_rank_guard``：``ema_last.pt`` 「仍无 rank0 守卫 /
          多 rank 竞争写」的过时声明（``BUG-055`` 已 fixed@bd419ec：现仅 rank0 原子
          写盘，非 rank0 跳过并在 ``on_train_end`` 末尾 barrier；正向「仅 rank0 写」
          为真，不报错；``best.onnx`` 守卫 ``BUG-010`` 同理不校验）。

        白名单：同一段落（空行分隔，fenced code block 视为段落的一部分）出现
        :data:`STALE_CLAIM_NEGATION_HINTS` 任一否定/历史语境即视为合法说明；代码块
        内注释（如 ``# 错误示例``）同样生效。``artifact_rank_guard`` 例外：只按
        ``ema_last`` 所在分句匹配 :data:`EMA_LAST_ALLOW_HINTS`（避免整段无关词掩盖
        旧说法）。宁可漏报，把误报压到 0。

        另有 ``stale_claim.missing_link`` **警告**（不阻断）：合法的警告语境提到失效
        配置键却缺 ``BUG-``/``TD-`` 链接时报告，对应 BUG-054 DoD「每条冲突有 BUG/TD
        链接」。当前仓库历史说明已基本补链，个别漏链由 P3 文档同步批次处理。
        """
        files = self.md_files() if files is None else files
        checked = 0
        findings = 0
        for path in files:
            if not self.is_stale_claim_doc(path):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            checked += 1
            before = len(self.errors) + len(self.warnings)
            self._check_stale_claim_doc(path, text)
            findings += len(self.errors) + len(self.warnings) - before
        self.stats["stale_claim_docs"] = checked
        self.stats["stale_claim_findings"] = findings

    def _check_stale_claim_doc(self, path: Path, text: str) -> None:
        lines = text.splitlines()
        blocks = _blank_line_blocks(lines)
        context_by_line: dict[int, str] = {}
        for start, end in blocks:
            context = "\n".join(lines[start - 1 : end])
            for lineno in range(start, end + 1):
                context_by_line[lineno] = context

        for lineno, line in enumerate(lines, start=1):
            context = context_by_line.get(lineno, line)
            negated = _has_hint(context, STALE_CLAIM_NEGATION_HINTS)
            # a) 失效配置键的点号形态（代码块内的 YAML 键形态在下面单独扫描）
            if not negated:
                for key_path, pattern in STALE_CONFIG_KEY_PATTERNS:
                    if pattern.search(line):
                        self.error(
                            "stale_claim.invalid_config_key",
                            path,
                            lineno,
                            f"`{key_path}` 不是有效配置键（实际键为 "
                            "`training.gradient_clip_val`/`training.ema`；见 `BUG-054`）",
                        )
            # b) 旧 DDP 卡数要求
            if not _has_hint(line, DDP_CARD_CLAIM_ALLOW_HINTS) and not _has_hint(
                context, STALE_CLAIM_NEGATION_HINTS
            ):
                if any(pattern.search(line) for pattern in DDP_CARD_CLAIM_PATTERNS):
                    self.error(
                        "stale_claim.ddp_card_requirement",
                        path,
                        lineno,
                        "旧口径：DDP 不要求 2+ CUDA 卡（CPU gloo 双进程即可），"
                        "torchrun/N 卡只是可选形态（见 `BUG-054`/`DR-TRAIN-07`）",
                    )
            # c) DINO 去噪「未修复」残留（P0 已修 BUG-005）
            if not _has_hint(context, DINO_UNFIXED_ALLOW_HINTS) and not _has_hint(
                context, STALE_CLAIM_NEGATION_HINTS
            ):
                if any(pattern.search(line) for pattern in DINO_UNFIXED_PATTERNS):
                    self.error(
                        "stale_claim.dino_denoising_unfixed",
                        path,
                        lineno,
                        "DINO 去噪目标/负样本/注意力隔离已由 P0 修复"
                        "（`BUG-005` fixed@52a621b），「未修复」是过时声明；"
                        "历史不可比说明请标注 `ADR-0012`",
                    )
            # d) rank≠0 的 val_* 恒为 0（未限定「仅任务指标」的旧口径）
            rank_zero_allowed = _has_hint(context, STALE_CLAIM_NEGATION_HINTS) or _has_hint(
                line, RANK_VAL_ZERO_ALLOW_HINTS
            )
            if (
                not rank_zero_allowed
                and RANK_ZERO_MARKER_RE.search(line)
                and "val_" in line
                and RANK_VAL_ZERO_CLAIM_RE.search(line)
            ):
                self.error(
                    "stale_claim.rank_val_zero",
                    path,
                    lineno,
                    "旧口径：rank≠0 的 `val_*` 恒为 0 只对**任务指标**成立，"
                    "`val_loss` 等验证标量自 v2.0.2 起是全局按样本加权值"
                    "（`BUG-054`/`DR-TRAIN-13`）",
                )
            # e) ema_last.pt「仍无 rank0 守卫/多 rank 竞争写」的过时声明
            #    （BUG-055 fixed@bd419ec：现仅 rank0 原子写盘 + 非 rank0 跳过 + barrier）
            if "ema_last" in line and _ema_last_lacks_rank_guard_claim(line):
                self.error(
                    "stale_claim.artifact_rank_guard",
                    path,
                    lineno,
                    "`ema_last.pt` 自 `BUG-055` fixed@bd419ec 起由 rank0 原子写盘"
                    "（非 rank0 跳过并记录 info、`on_train_end` 末尾 barrier），"
                    "「无 rank0 守卫 / 多 rank 竞争写」是过时声明",
                )

        # a) 失效配置键的 YAML 代码块形态（training: 下的 callbacks:/gradient_clip_value:）
        for start, block_lines in _fenced_blocks(lines):
            context_lines = ["\n".join(block_lines)]
            if start >= 2:
                context_lines.append(lines[start - 2])  # fence 行（含语言标注）
            # 回溯到 fence 前最近的非空行，允许「错误示例：」这类说明与代码块之间有空行
            probe = start - 3
            while probe >= 0 and not lines[probe].strip():
                probe -= 1
            if probe >= 0:
                context_lines.append(lines[probe])
            if _has_hint("\n".join(context_lines), STALE_CLAIM_NEGATION_HINTS):
                continue
            in_training_section = any(YAML_TRAINING_SECTION_RE.match(ln) for ln in block_lines)
            for offset, block_line in enumerate(block_lines):
                lineno = start + offset
                if any(pattern.search(block_line) for _, pattern in STALE_CONFIG_KEY_PATTERNS):
                    continue  # 点号形态已在上面的逐行扫描报过
                if in_training_section and YAML_CALLBACK_KEY_RE.match(block_line):
                    self.error(
                        "stale_claim.invalid_config_key",
                        path,
                        lineno,
                        "`training.callbacks` 不是有效配置键（实际键为 `training.ema`；"
                        "见 `BUG-054`）",
                    )
                elif YAML_GRADIENT_VALUE_KEY_RE.match(block_line):
                    self.error(
                        "stale_claim.invalid_config_key",
                        path,
                        lineno,
                        "`training.gradient_clip_value` 不是有效配置键（实际键为 "
                        "`training.gradient_clip_val`；见 `BUG-054`）",
                    )
                elif YAML_INLINE_TRAINING_MAPPING_RE.search(block_line):
                    self.error(
                        "stale_claim.invalid_config_key",
                        path,
                        lineno,
                        "`training.callbacks` 不是有效配置键（实际键为 `training.ema`；"
                        "见 `BUG-054`）",
                    )

        # f) 合法的警告语境提到失效配置键，但缺 BUG-/TD- 链接 → 警告（不阻断）
        for start, end in blocks:
            block_lines = lines[start - 1 : end]
            block_text = "\n".join(block_lines)
            mention_line = next(
                (
                    start + offset
                    for offset, block_line in enumerate(block_lines)
                    if any(pattern.search(block_line) for _, pattern in STALE_CONFIG_KEY_PATTERNS)
                    or YAML_INLINE_TRAINING_MAPPING_RE.search(block_line)
                ),
                None,
            )
            if mention_line is None:
                continue
            if not _has_hint(block_text, STALE_CLAIM_NEGATION_HINTS):
                continue  # 无否定语境的是硬错误，由规则 a 报
            if TRACEABILITY_ID_RE.search(block_text):
                continue
            self.warning(
                "stale_claim.missing_link",
                path,
                mention_line,
                "冲突项的合法说明缺少 BUG-/TD- 链接（BUG-054 DoD：每条冲突有 BUG/TD 链接）",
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
        self.check_stale_claims(files)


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
