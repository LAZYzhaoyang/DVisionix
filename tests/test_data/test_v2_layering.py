# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: DVX v2 专项：窄层登记覆盖、R1 约束实际命中与旧入口隔离。
"""Layering coverage tests for the single v2 reader (task-11 / task-12)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.test_data._v2_helpers import write_yaml
from tools import check_layering

pytestmark = pytest.mark.unit


def _candidate_files(repo_root: str) -> list[Path]:
    return sorted((Path(repo_root) / "dvisionix/data/spec/v2").glob("*.py"))


#: Explicit allowlist for the v2 import closure.  ``check_layering`` skips
#: modules without a manifest entry, so this local guard walks the *real*
#: resolved import targets recursively (including unmapped data modules) and
#: rejects anything outside this list / any reverse-layer dependency.
_INFRA_ALLOWLIST = frozenset(
    {
        "dvisionix.errors",
        "dvisionix.registry",
        "dvisionix.utils",
        "dvisionix.utils.device",
        "dvisionix.utils.logging",
        "dvisionix.utils.logging.logger",
        "dvisionix.utils.logging.tensorboard",
        "dvisionix.utils.logging.training",
    }
)
_DATA_ALLOWLIST = frozenset(
    {
        "dvisionix.data.base",
        "dvisionix.data.collate",
        "dvisionix.data.sample",
        "dvisionix.data.parsers.folder",
        "dvisionix.data.parsers.labelme",
        "dvisionix.data.parsers.rasterize",
        "dvisionix.data.spec.classes",
        "dvisionix.data.spec.grouping",
        "dvisionix.data.spec.refs",
        "dvisionix.data.transforms",
        "dvisionix.data.transforms.base",
        "dvisionix.data.transforms.builder",
        "dvisionix.data.transforms.geometric",
        "dvisionix.data.transforms.image",
        "dvisionix.data.transforms.labels",
        "dvisionix.data.transforms.normalization",
        "dvisionix.data.transforms.simclr",
        "dvisionix.data.transforms.third_party",
    }
)
_FORBIDDEN_PREFIXES = (
    "dvisionix.models",
    "dvisionix.training",
    "dvisionix.tools",
    "dvisionix.config",
    "dvisionix.metrics",
    "dvisionix.inference",
    "dvisionix.export",
)


def _known_modules(root: Path) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    package = root / "dvisionix"
    for path in sorted(package.rglob("*.py")):
        module = check_layering.module_name(path.relative_to(root).as_posix())
        modules[module] = path
    return modules


def _import_targets(node: ast.AST, module: str, path: Path, known: dict[str, Path]) -> set[str]:
    """Resolve one import node to the real module targets it touches."""
    # package for relative resolution: __init__.py is the package itself;
    # other modules use their parent package (same rule as check_layering).
    rel = path.as_posix()
    package = module if rel.endswith("/__init__.py") else module.rsplit(".", 1)[0]
    targets: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "dvisionix" or alias.name.startswith("dvisionix."):
                targets.add(alias.name)
        return targets
    if not isinstance(node, ast.ImportFrom):
        return targets
    if node.level:
        base = check_layering.resolve_relative_import(package, node.level, node.module)
    else:
        base = node.module
    if not base or not (base == "dvisionix" or base.startswith("dvisionix.")):
        return targets
    base_path = known.get(base)
    is_package = base_path is not None and base_path.name == "__init__.py"
    if base in known and is_package:
        targets.add(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        candidate = f"{base}.{alias.name}"
        if candidate in known:
            targets.add(candidate)
    if base in known and not is_package:
        targets.add(base)
    if not targets:
        # Unresolvable/non-existent dvisionix target: keep it visible so the
        # audit can report it instead of silently skipping an unmapped node.
        targets.add(base)
    return targets


def _import_closure(root: Path) -> dict[str, object]:
    """Recursively resolve dvisionix imports starting from all v2 modules."""
    known = _known_modules(root)
    v2_modules = sorted(
        module
        for module in known
        if module == "dvisionix.data.spec.v2" or module.startswith("dvisionix.data.spec.v2.")
    )
    closure: set[str] = set(v2_modules)
    edges: dict[str, list[str]] = {}
    unresolved: list[tuple[str, str]] = []
    queue = list(v2_modules)
    while queue:
        module = queue.pop()
        path = known.get(module)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                targets.update(_import_targets(node, module, path, known))
        edges[module] = sorted(targets)
        for target in targets:
            if target not in known:
                unresolved.append((module, target))
                continue
            if target not in closure:
                closure.add(target)
                queue.append(target)
    return {
        "known": known,
        "closure": closure,
        "edges": edges,
        "unresolved": sorted(set(unresolved)),
    }


def audit_v2_import_closure(repo_root: str | Path) -> list[str]:
    """Return closure problems (empty list = v2 stays inside its allowlist)."""
    root = Path(repo_root)
    data = _import_closure(root)
    closure = data["closure"]
    edges = data["edges"]
    problems: list[str] = []
    allowed = _INFRA_ALLOWLIST | _DATA_ALLOWLIST
    for module in sorted(closure):
        if module == "dvisionix.data.spec.v2" or module.startswith("dvisionix.data.spec.v2."):
            continue
        if any(
            module == prefix or module.startswith(prefix + ".") for prefix in _FORBIDDEN_PREFIXES
        ):
            problems.append(f"reverse-layer import in closure: {module}")
        elif module not in allowed:
            problems.append(f"unordered closure module (not in allowlist): {module}")
    for source, target in data["unresolved"]:
        problems.append(f"unresolved dvisionix import: {source} -> {target}")
    # Also use the repository manifest for mapped reverse-layer edges, so a
    # future mapped target cannot slip through just because it is allowlisted.
    manifest_path = root / "docs" / "architecture" / "layers.yaml"
    if manifest_path.is_file():
        manifest = check_layering.load_manifest(str(manifest_path))
        for source, targets in sorted(edges.items()):
            source_layer = manifest.find_layer(source)
            if source_layer is None:
                continue
            for target in targets:
                target_layer = manifest.find_layer(target)
                if target_layer is None:
                    continue
                if target_layer.level < source_layer.level and target_layer.level not in (3, 4):
                    problems.append(
                        f"reverse-layer edge: {source} (level {source_layer.level}) -> "
                        f"{target} (level {target_layer.level})"
                    )
    return problems


def test_v2_candidate_files_are_mapped_to_shared_layer(repo_root):
    files = _candidate_files(repo_root)
    assert files
    manifest = check_layering.load_manifest(str(Path(repo_root) / "docs/architecture/layers.yaml"))
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        module = check_layering.module_name(rel)
        layer = manifest.find_layer(module)
        assert layer is not None, f"{module} 未被 layers.yaml 映射"
        assert layer.name == "shared" and layer.level == 3
    report = check_layering.check_repository(repo_root)
    assert report["violations"] == []
    # S1-M baseline was 197 scanned files; the v2 files must add to
    # the real scan count (not just be present on disk).
    assert report["checked_files"] >= 197 + len(files) - 2


def test_v2_candidate_import_closure_stays_isolated(repo_root):
    problems = audit_v2_import_closure(repo_root)
    assert problems == [], "\n".join(problems)
    closure = _import_closure(Path(repo_root))["closure"]
    # Expected explicit data modules must actually be in the closure (not just
    # allowlisted), and no mapped/unmapped external layer may sneak in.
    assert {
        "dvisionix.data.parsers.labelme",
        "dvisionix.data.parsers.rasterize",
        "dvisionix.data.spec.refs",
        "dvisionix.data.base",
        "dvisionix.data.collate",
        "dvisionix.registry",
        "dvisionix.errors",
    } <= closure
    assert not any(
        module.startswith(prefix) for module in closure for prefix in _FORBIDDEN_PREFIXES
    )
    assert "dvisionix.data" not in closure  # no old reader/package-init pull-in
    known = _import_closure(Path(repo_root))["known"]
    expected_v2 = {
        module
        for module in known
        if module == "dvisionix.data.spec.v2" or module.startswith("dvisionix.data.spec.v2.")
    }
    assert closure == expected_v2 | _INFRA_ALLOWLIST | _DATA_ALLOWLIST


def test_v2_import_closure_detects_reverse_import_through_unmapped_module(tmp_path):
    """The closure guard must see through unmapped data modules (unlike check_layering)."""
    (tmp_path / "dvisionix" / "models").mkdir(parents=True)
    (tmp_path / "dvisionix" / "data" / "spec" / "v2").mkdir(parents=True)
    (tmp_path / "dvisionix" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "errors.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "models" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "models" / "composer.py").write_text(
        "class ChainModel:\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "dvisionix" / "data" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "data" / "helper.py").write_text(
        "from dvisionix.models.composer import ChainModel\n", encoding="utf-8"
    )
    (tmp_path / "dvisionix" / "data" / "spec" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "data" / "spec" / "v2" / "__init__.py").write_text(
        "from .absolute import X\nfrom .relative import Y\n", encoding="utf-8"
    )
    (tmp_path / "dvisionix" / "data" / "spec" / "v2" / "absolute.py").write_text(
        "from dvisionix.data.helper import ChainModel\n",
        encoding="utf-8",
    )
    (tmp_path / "dvisionix" / "data" / "spec" / "v2" / "relative.py").write_text(
        "from ...helper import ChainModel\n",
        encoding="utf-8",
    )
    problems = audit_v2_import_closure(tmp_path)
    text = "\n".join(problems)
    # Reverse dependency is found at the real target, through the unmapped
    # helper module, and both absolute and relative imports resolve to it.
    assert "reverse-layer import in closure: dvisionix.models.composer" in text
    assert "dvisionix.data.helper" in text
    closure = _import_closure(tmp_path)
    assert "dvisionix.models.composer" in closure["closure"]
    assert "dvisionix.data.helper" in closure["closure"]
    edges = closure["edges"]
    assert "dvisionix.data.helper" in edges["dvisionix.data.spec.v2.absolute"]
    assert "dvisionix.data.helper" in edges["dvisionix.data.spec.v2.relative"]
    assert "dvisionix.models.composer" in edges["dvisionix.data.helper"]


def test_v2_import_closure_reports_unresolved_and_unlisted_modules(tmp_path):
    (tmp_path / "dvisionix" / "data" / "spec" / "v2").mkdir(parents=True)
    (tmp_path / "dvisionix" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "data" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "data" / "spec" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "data" / "spec" / "v2" / "__init__.py").write_text(
        "from dvisionix.data.mystery import X\nfrom dvisionix.registry import Y\n",
        encoding="utf-8",
    )
    (tmp_path / "dvisionix" / "data" / "mystery.py").write_text("", encoding="utf-8")
    (tmp_path / "dvisionix" / "registry.py").write_text("", encoding="utf-8")
    problems = audit_v2_import_closure(tmp_path)
    text = "\n".join(problems)
    assert "unordered closure module (not in allowlist): dvisionix.data.mystery" in text
    assert "unresolved dvisionix import" not in text
    (tmp_path / "dvisionix" / "data" / "spec" / "v2" / "broken.py").write_text(
        "from dvisionix.models.missing import X\n", encoding="utf-8"
    )
    problems = audit_v2_import_closure(tmp_path)
    assert any("unresolved dvisionix import" in item for item in problems)


def test_v2_is_the_only_public_reader(repo_root):
    """After the single v2 switch: public entries use v2 only; v1 modules are gone."""
    import importlib.util

    import dvisionix.data as data_pkg
    import dvisionix.data.spec as spec_pkg

    root = Path(repo_root)
    assert data_pkg.DVXDataset.__name__ == "DVXDataset"
    assert data_pkg.load_spec is spec_pkg.load_spec
    assert data_pkg.DVXDatasetSpec is spec_pkg.V2DatasetSpec
    assert not hasattr(data_pkg, "SplitResult")
    assert not hasattr(data_pkg, "scan_samples")
    # retired v1 reader/split modules must not exist (no fallback/dual read)
    for old in ("dvisionix.data.spec.scan", "dvisionix.data.spec.split"):
        assert importlib.util.find_spec(old) is None, old
    public_files = [
        "dvisionix/data/__init__.py",
        "dvisionix/data/spec/__init__.py",
        "dvisionix/data/dvx_dataset.py",
        "tools/train.py",
        "tools/check_dataset.py",
        "tools/init_dataset.py",
    ]
    for rel in public_files:
        path = root / rel
        assert path.is_file(), path
        text = path.read_text(encoding="utf-8")
        assert "dvisionix.data.spec.scan" not in text, rel
        assert "dvisionix.data.spec.split" not in text, rel


def test_v2_layer_mapping_enforces_r1_in_synthetic_repo(tmp_path):
    (tmp_path / "docs/architecture").mkdir(parents=True)
    write_yaml(
        tmp_path / "docs/architecture/layers.yaml",
        {
            "version": 1,
            "layers": [
                {
                    "level": 0,
                    "name": "assembly",
                    "modules": ["dvisionix.models.composer"],
                },
                {
                    "level": 3,
                    "name": "shared",
                    "modules": ["dvisionix.data.spec.v2"],
                },
                {
                    "level": 4,
                    "name": "infrastructure",
                    "modules": ["dvisionix.errors"],
                },
            ],
            "rules": {
                "R1": "只允许 import 同级或更底层（target level >= source level）",
            },
            "exceptions": [],
        },
    )
    package = tmp_path / "dvisionix"
    (package / "models").mkdir(parents=True)
    (package / "models/__init__.py").write_text("", encoding="utf-8")
    (package / "models/composer.py").write_text("class ChainModel:\n    pass\n", encoding="utf-8")
    (package / "errors.py").write_text(
        "class DatasetError(Exception):\n    pass\n", encoding="utf-8"
    )
    v2 = package / "data/spec/v2"
    v2.mkdir(parents=True)
    (v2 / "__init__.py").write_text("", encoding="utf-8")
    (v2 / "bad.py").write_text(
        "from dvisionix.models.composer import ChainModel\n", encoding="utf-8"
    )
    (v2 / "allowed.py").write_text("from dvisionix.errors import DatasetError\n", encoding="utf-8")

    report = check_layering.check_repository(str(tmp_path))
    violations = [
        item for item in report["violations"] if item["file"] == "dvisionix/data/spec/v2/bad.py"
    ]
    assert violations, report["violations"]
    assert any(item["rule"] == "R1" for item in violations)
    assert "dvisionix.models.composer" in violations[0]["target"]
    assert not any(
        item["file"] == "dvisionix/data/spec/v2/allowed.py" for item in report["violations"]
    )
