#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 生成 docs/contracts/_inventory.md（注册表 / 公开导出 / CLI / 异常 / 配置键 / 测试口径）。
"""生成 API 资产清单。

``docs/contracts/_inventory.md`` 是「契约文档是否覆盖全部公开 API」的兜底清单：
它由本脚本从**运行时**（注册表、公开导出）与 **AST**（CLI、异常、配置键、测试统计）
自动生成，人工不直接编辑（只在文件末尾「人工维护区」补充稳定性标签）。

用法::

    python tools/gen_docs_inventory.py                 # 生成/覆盖 docs/contracts/_inventory.md
    python tools/gen_docs_inventory.py --check         # 校验现有文件是否与代码一致（漂移则退出 1）
    python tools/gen_docs_inventory.py --output PATH   # 自定义输出路径

注意：本脚本需要导入 ``dvisionix``（会加载 torch），必须在项目 conda 环境内运行。
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "contracts" / "_inventory.md"

EXPORT_PACKAGES = [
    "dvisionix",
    "dvisionix.config",
    "dvisionix.data",
    "dvisionix.models",
    "dvisionix.training",
    "dvisionix.metrics",
    "dvisionix.inference",
    "dvisionix.export",
    "dvisionix.utils",
]

INVENTORY_RE = re.compile(r"^\s*(?:\|\s*|#{2,4}\s+)`?([A-Z]+)")


def _import_trigger_modules() -> None:
    """导入触发注册的子模块（惰性导入设计要求）。"""
    import dvisionix.data  # noqa: F401
    import dvisionix.export  # noqa: F401
    import dvisionix.inference  # noqa: F401
    import dvisionix.metrics  # noqa: F401
    import dvisionix.models  # noqa: F401
    import dvisionix.training  # noqa: F401


def discover_registries() -> dict[str, Any]:
    """发现全部 Registry 实例（按属性名排序）。"""
    from dvisionix.registry import Registry

    modules = [
        importlib.import_module("dvisionix.registry"),
        importlib.import_module("dvisionix.export.base"),
        importlib.import_module("dvisionix.training.optim.optimizers"),
        importlib.import_module("dvisionix.training.optim.schedulers"),
    ]
    found: dict[str, Any] = {}
    for module in modules:
        for name, obj in vars(module).items():
            if isinstance(obj, Registry):
                found.setdefault(name, obj)
    return dict(sorted(found.items()))


def _target_info(target: Any) -> tuple[str, str]:
    """返回 (target 描述, 所在位置)。"""
    if inspect.isclass(target) or inspect.isfunction(target):
        desc = target.__name__
    else:
        desc = type(target).__name__
    try:
        source_file = inspect.getsourcefile(target)
        line = inspect.getsourcelines(target)[1]
        if source_file is None:
            return desc, "external"
        rel = Path(source_file).resolve().relative_to(REPO_ROOT)
        return desc, f"{rel.as_posix()}:{line}"
    except (TypeError, OSError, ValueError):
        return desc, "external"


def _docstring_first_line(target: Any) -> str:
    doc = inspect.getdoc(target) or ""
    return doc.splitlines()[0].strip() if doc else "—"


def section_registries(registries: dict[str, Any]) -> list[str]:
    lines = ["## 1. 注册表（运行时 `Registry.keys()`，唯一计数口径）", ""]
    total_keys = sum(len(r._registry) for r in registries.values())
    unique = len({id(v) for r in registries.values() for v in r._registry.values()})
    lines.append(
        f"- 注册表 **{len(registries)}** 个；注册键 **{total_keys}** 条；唯一实现 **{unique}** 个。"
    )
    lines.append(
        "- 计数以运行时为准：装饰器行数 ≠ 注册键数（TASKS 为循环注册）；别名键与类名键并存。"
    )
    lines.append("")
    for name, registry in registries.items():
        lines.append(f"### {name}（{len(registry._registry)} 键）")
        lines.append("")
        lines.append("| 注册键 | 目标 | 位置 | docstring 首行 |")
        lines.append("|---|---|---|---|")
        groups: dict[int, list[str]] = {}
        for key in sorted(registry._registry):
            groups.setdefault(id(registry._registry[key]), []).append(key)
        for keys in groups.values():
            target = registry._registry[keys[0]]
            target_desc, location = _target_info(target)
            # 同实现的多键合并展示
            key_text = " / ".join(f"`{k}`" for k in keys)
            lines.append(
                f"| {key_text} | {target_desc} | `{location}` | {_docstring_first_line(target)} |"
            )
        lines.append("")
    return lines


def section_exports() -> list[str]:
    lines = ["## 2. 公开导出（各包 `__all__`）", ""]
    for pkg_name in EXPORT_PACKAGES:
        try:
            pkg = importlib.import_module(pkg_name)
        except Exception as exc:  # pragma: no cover - 导入失败属环境问题
            lines.append(f"### `{pkg_name}`\n\n导入失败：{exc}\n")
            continue
        exported = list(getattr(pkg, "__all__", []) or [])
        missing = [name for name in exported if not hasattr(pkg, name)]
        duplicates = sorted({n for n in exported if exported.count(n) > 1})
        lines.append(f"### `{pkg_name}`（{len(exported)} 项）")
        lines.append("")
        lines.append(
            "- 导出："
            + ("、".join(f"`{name}`" for name in exported) if exported else "（无 `__all__`）")
        )
        if missing:
            lines.append(f"- ⚠️ 声明但不存在：{'、'.join(f'`{m}`' for m in missing)}")
        if duplicates:
            lines.append(f"- ⚠️ 重复项：{'、'.join(f'`{d}`' for d in duplicates)}")
        lines.append("")
    return lines


def _scan_cli() -> list[dict[str, Any]]:
    """AST 扫描 tools/*.py 的 argparse 参数。"""
    rows: list[dict[str, Any]] = []
    for path in sorted((REPO_ROOT / "tools").glob("*.py")):
        if path.name == "check_docs.py" or path.name == "gen_docs_inventory.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr != "add_argument":
                continue
            options = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ]
            kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            default = "—"
            if "default" in kwargs:
                try:
                    default = repr(ast.literal_eval(kwargs["default"]))
                except (ValueError, SyntaxError):
                    default = "（动态）"
            required = (
                "是"
                if isinstance(kwargs.get("required"), ast.Constant) and kwargs["required"].value
                else ""
            )
            help_text = ""
            if "help" in kwargs:
                try:
                    help_text = str(ast.literal_eval(kwargs["help"])).split("。")[0][:40]
                except (ValueError, SyntaxError):
                    help_text = ""
            rows.append(
                {
                    "cli": path.name,
                    "option": " / ".join(options),
                    "default": default,
                    "required": required,
                    "help": help_text,
                }
            )
    return rows


def section_cli() -> list[str]:
    rows = _scan_cli()
    lines = ["## 3. CLI 参数（AST 扫描 `tools/*.py`）", ""]
    lines.append("| 脚本 | 参数 | 默认 | 必填 | 说明（首句） |")
    lines.append("|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| `{row['cli']}` | `{row['option']}` | {row['default']} | {row['required']} | {row['help']} |"
        )
    lines.append("")
    lines.append(
        "> 退出码与错误契约属人工维护，见 `docs/contracts/09-tools-cli.md`（无统一「成功 0/失败 1」契约）。"
    )
    lines.append("")
    return lines


def section_exceptions() -> list[str]:
    """AST 解析异常族层次 + 全库 raise 计数。"""
    lines = ["## 4. 异常族（`dvisionix/errors.py` + 全库 raise 统计）", ""]
    errors_path = REPO_ROOT / "dvisionix" / "errors.py"
    tree = ast.parse(errors_path.read_text(encoding="utf-8"))
    classes: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(base.attr)
            classes.append((node.name, ", ".join(bases) or "—"))
    lines.append("| 异常类 | 基类 |")
    lines.append("|---|---|")
    for name, base in classes:
        lines.append(f"| `{name}` | {base} |")
    lines.append("")
    # raise 计数
    counts: dict[str, int] = {}
    for path in list((REPO_ROOT / "dvisionix").rglob("*.py")) + list(
        (REPO_ROOT / "tools").glob("*.py")
    ):
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:  # pragma: no cover
            continue
        for match in re.finditer(r"raise\s+([A-Z][A-Za-z0-9_]*)", source):
            counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    known = {name for name, _ in classes}
    lines.append("| 异常 | raise 次数 |")
    lines.append("|---|---|")
    for name in sorted(known):
        marker = "⚠️ 定义未使用" if counts.get(name, 0) == 0 else ""
        lines.append(f"| `{name}` | {counts.get(name, 0)} {marker} |")
    lines.append("")
    return lines


def section_config() -> list[str]:
    """AST 读取 schema 白名单常量 + 默认 YAML 键集合，输出差集。"""
    import yaml

    lines = ["## 5. 配置键（schema 白名单 vs 默认 YAML）", ""]
    schema_path = REPO_ROOT / "dvisionix" / "config" / "schema.py"
    tree = ast.parse(schema_path.read_text(encoding="utf-8"))
    constants: dict[str, Any] = {}
    wanted = {
        "KNOWN_TOP_LEVEL",
        "TRAINING_KEYS",
        "CHECKPOINT_KEYS",
        "EARLY_STOPPING_KEYS",
        "TASK_TYPES",
        "DATA_TYPES",
    }
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in wanted:
                try:
                    constants[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass
    for name in sorted(constants):
        value = constants[name]
        if isinstance(value, dict):
            value = sorted(value)
        elif isinstance(value, (set, frozenset)):
            value = sorted(value)
        lines.append(f"### `{name}`（{len(value)} 项）")
        lines.append("")
        lines.append("、".join(f"`{item}`" for item in value))
        lines.append("")
    # 默认 YAML 键（合并 _base_ 后仅列顶层与 training 一级键）
    defaults_dir = REPO_ROOT / "dvisionix" / "config" / "defaults"
    try:
        base = yaml.safe_load((defaults_dir / "base.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        base = {}
    default_keys = {
        "top": set(base),
        "training": set((base.get("training") or {})),
    }
    for name in ("classification.yaml", "detection.yaml", "segmentation.yaml"):
        path = defaults_dir / name
        if not path.is_file():
            continue
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        merged = dict(base)
        merged.update({k: v for k, v in cfg.items() if k != "_base_"})
        default_keys[f"{name}:top"] = set(merged)
        default_keys[f"{name}:training"] = set((merged.get("training") or {}))
    lines.append("### 默认 YAML 键（顶层 / training）")
    lines.append("")
    for name, keys in default_keys.items():
        lines.append(f"- `{name}`（{len(keys)}）：" + "、".join(f"`{k}`" for k in sorted(keys)))
    lines.append("")
    lines.append(
        "> 注意：`model`/`data`/`loss`/`metrics` 子键已由 schema 动态/封闭白名单校验（`BUG-049` fixed）；`training.ema`/optimizer/scheduler 子键与 `task` 段仍未校验（已知缺口：`BUG-062`、`BUG-069`、`BUG-072`）。"
    )
    lines.append("")
    return lines


def section_tests() -> list[str]:
    """测试规模静态统计。"""
    test_dir = REPO_ROOT / "tests"
    files = sorted(test_dir.rglob("test_*.py"))
    funcs = 0
    parametrize = 0
    skipif = 0
    importorskip = 0
    markers: dict[str, int] = {}
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                funcs += 1
            if isinstance(node, ast.Call):
                func_name = None
                if isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    func_name = node.func.id
                if func_name == "parametrize":
                    parametrize += 1
                elif func_name == "importorskip":
                    importorskip += 1
                if func_name == "mark" and isinstance(node.func, ast.Attribute):
                    pass
        text = path.read_text(encoding="utf-8")
        skipif += len(re.findall(r"pytest\.mark\.skipif", text))
        for marker in re.findall(r"pytest\.mark\.([a-z_]+)", text):
            markers[marker] = markers.get(marker, 0) + 1
    lines = ["## 6. 测试口径（静态统计，供 `status.md` 复算）", ""]
    lines.append(f"- 测试文件：{len(files)} 个 `test_*.py`")
    lines.append(
        f"- `def test_`：{funcs} 条；`parametrize` 装饰器：{parametrize} 处；`skipif`：{skipif} 处；`importorskip`：{importorskip} 处"
    )
    lines.append(
        "- marker 出现次数：" + "、".join(f"`{k}`×{v}" for k, v in sorted(markers.items()))
    )
    lines.append("")
    lines.append(
        "> 收集数公式：功能参数化展开需运行 pytest 才能精确；本清单只提供静态可复算项，最终数字以 `docs/todo/status.md` 与 CI 产物为准。"
    )
    lines.append("")
    return lines


def build_inventory() -> str:
    _import_trigger_modules()
    registries = discover_registries()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    timestamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = [
        "# API 资产清单（自动生成，勿手改）",
        "",
        "> 状态: 生效（由 `tools/gen_docs_inventory.py` 自动生成）",
        "> 受众: agent / maintainer",
        "> 更新触发: 注册表 / 公开导出 / CLI / 异常 / 配置键变化后，运行 `python tools/gen_docs_inventory.py` 重新生成",
        "> 相关: `docs/contracts/README.md`、`docs/todo/status.md`",
        "> 生成: `python tools/gen_docs_inventory.py`",
        f"> 基线: commit `{commit}`，生成于 {timestamp}",
        "",
        "本文件是契约文档的**覆盖兜底**：契约按模块手写（`01-config.md`…`09-tools-cli.md`），本清单由代码自动生成，",
        "用于核对「代码里存在的公开 API 是否都在契约/inventory 中出现」。**不要手工编辑本文件**（末尾人工维护区除外）。",
        "",
    ]
    lines += section_registries(registries)
    lines += section_exports()
    lines += section_cli()
    lines += section_exceptions()
    lines += section_config()
    lines += section_tests()
    lines += [
        "## 7. 人工维护区",
        "",
        "以下信息无法从代码稳定生成，由维护者在契约文档中维护：",
        "",
        "- API 稳定性标签（stable / experimental / deprecated）",
        "- 契约条目 ID（`C-xxx`）与语义说明",
        "- CLI 退出码语义（哪些异常未捕获、哪些吞失败）",
        "- 配置键的意图/迁移说明（含已废弃键）",
        "- 注册别名是否为兼容层的说明",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 docs/contracts/_inventory.md")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出路径")
    parser.add_argument("--check", action="store_true", help="校验现有文件是否与代码一致")
    args = parser.parse_args()

    if not (REPO_ROOT / "dvisionix").is_dir():
        print(f"错误：找不到 {REPO_ROOT}/dvisionix", file=sys.stderr)
        return 2

    content = build_inventory()
    output = Path(args.output)
    if args.check:
        if not output.is_file():
            print(
                f"[失败] {output} 不存在；请运行 python tools/gen_docs_inventory.py",
                file=sys.stderr,
            )
            return 1

        # 忽略生成时间/commit 行的差异
        def normalize(text: str) -> list[str]:
            return [ln for ln in text.splitlines() if not ln.startswith("> 基线:")]

        if normalize(content) != normalize(output.read_text(encoding="utf-8")):
            print(
                f"[失败] {output} 与当前代码不一致；请运行 python tools/gen_docs_inventory.py 重新生成",
                file=sys.stderr,
            )
            return 1
        print("[通过] inventory 与代码一致。")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(f"已生成 {output}（{len(content.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
