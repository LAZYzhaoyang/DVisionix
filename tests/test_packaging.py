# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 打包契约测试：wheel/sdist 内容、版本一致性、干净安装后可用性。
"""打包契约测试（ADR-0009 / 7.1.2 D14 + D15 / ADR-0014）。

v1.0.0 的 `setup.py` 用 `find_packages()` 且没有任何 `package_data` /
`include_package_data` / `MANIFEST.in`，结果是：

- `dvisionix/config/defaults/*.yaml` **不进 wheel**，而 `Config.from_default()`
  从**安装目录**读取它们 → 非 editable 安装下必然失败；
- `tests*` 反而会被打进 wheel。

这两个问题都不会被 CI 发现，因为 CI 用的是 `pip install -e .`（editable，读源码树）。
本文件把 wheel/sdist 的内容、版本号与「装完能不能用」变成可执行断言。

sdist 部分（ADR-0014）在 v2.0.2 补齐：此前 sdist 会带入顶层 `tests/test*.py` 且没有
断言；现在由 `MANIFEST.in` 定义内容契约，本文件用 `python -m build --sdist` 复核。
构建用 `--no-isolation`（离线：不联网解析构建依赖），所需 `build`/`setuptools`/`wheel`
已声明在 `pyproject.toml` 的 `dev` extras。
"""

import os
import re
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: wheel 里必须存在的内置默认配置（Config.from_default 依赖它们）
REQUIRED_DEFAULT_CONFIGS = (
    "dvisionix/config/defaults/base.yaml",
    "dvisionix/config/defaults/classification.yaml",
    "dvisionix/config/defaults/detection.yaml",
    "dvisionix/config/defaults/segmentation.yaml",
)

#: sdist 必须包含的文件（源码包使用者需要的元数据/许可证/变更日志/官方配置）
REQUIRED_SDIST_FILES = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "dvisionix/config/defaults/classification.yaml",
    "configs/classification/demo_synthetic.yaml",
)

#: sdist 不得包含的顶层目录（测试/文档/CI/工具不属于发行物）
FORBIDDEN_SDIST_PREFIXES = ("tests", "docs", ".github", "tools")


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory):
    """构建一次 wheel，供本模块的用例复用。"""
    out_dir = tmp_path_factory.mktemp("wheel")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            ".",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:  # pragma: no cover - 仅在构建环境损坏时触发
        pytest.fail(f"构建 wheel 失败（exit {proc.returncode}）：\n{proc.stderr[-2000:]}")
    wheels = sorted(out_dir.glob("*.whl"))
    assert wheels, f"pip wheel 未产出任何 wheel，输出：\n{proc.stdout[-2000:]}"
    return wheels[-1]


@pytest.fixture(scope="module")
def built_sdist(tmp_path_factory):
    """构建一次 sdist，供本模块的用例复用。

    使用 ``python -m build --sdist --no-isolation``：离线构建（不联网解析构建依赖），
    需要 ``build`` 前端与 ``setuptools>=77`` / ``wheel``（``pyproject.toml`` 的
    ``dev`` extras 已声明，与 ``[build-system].requires`` 对齐）。
    构建 cwd 放在仓库外，避免本地 ``build/`` 构建产物目录遮蔽 ``build`` 前端模块。
    """
    pytest.importorskip(
        "build",
        reason="sdist 内容契约需要 PyPI 的 `build` 包（dev extras 已声明 build）",
    )
    out_dir = tmp_path_factory.mktemp("sdist")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--no-isolation",
            "--outdir",
            str(out_dir),
            ROOT,
        ],
        cwd=str(tmp_path_factory.mktemp("sdist-cwd")),
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:  # pragma: no cover - 仅在构建环境损坏时触发
        pytest.fail(f"构建 sdist 失败（exit {proc.returncode}）：\n{proc.stderr[-2000:]}")
    sdists = sorted(out_dir.glob("*.tar.gz"))
    assert sdists, f"build 未产出任何 sdist，输出：\n{proc.stdout[-2000:]}"
    return sdists[-1]


@pytest.mark.integration
@pytest.mark.slow
def test_wheel_ships_default_configs_and_excludes_tests(built_wheel):
    """D14：内置默认配置必须进 wheel，tests 必须不进。"""
    names = zipfile.ZipFile(built_wheel).namelist()

    missing = [name for name in REQUIRED_DEFAULT_CONFIGS if name not in names]
    assert not missing, (
        f"wheel 缺少内置默认配置 {missing}；"
        f"Config.from_default() 从安装目录读取它们，非 editable 安装会直接失败"
    )

    test_entries = [n for n in names if n.startswith("tests/")]
    assert not test_entries, f"wheel 不应包含测试代码，但发现 {len(test_entries)} 个条目"

    assert any("LICENSE" in n.upper() for n in names), "wheel 应包含 LICENSE"


@pytest.mark.integration
@pytest.mark.slow
def test_wheel_declares_runtime_dependencies(built_wheel):
    """D15：依赖必须由 pyproject 单一声明并进 METADATA（不再依赖 requirements.txt）。"""
    with zipfile.ZipFile(built_wheel) as archive:
        metadata_name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")

    for dep in ("torch", "torchvision", "numpy", "opencv-python", "pyyaml"):
        assert f"Requires-Dist: {dep}" in metadata, f"METADATA 缺少运行时依赖 {dep}"
    assert "Requires-Python: >=3.10" in metadata, "Requires-Python 应为 >=3.10"


@pytest.mark.integration
@pytest.mark.slow
def test_installed_wheel_loads_default_config(built_wheel, tmp_path):
    """把 wheel 装进干净目录后，`Config.from_default()` 必须真的可用。

    用 ``--no-deps`` 安装（避免再去下载 torch），只验证 wheel 自身的载荷。
    子进程的 cwd 设在仓库之外，确保 `dvisionix` 解析到的是**安装副本**而不是源码树。
    """
    target = tmp_path / "site-packages"
    install = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--quiet",
            "--target",
            str(target),
            str(built_wheel),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert install.returncode == 0, f"安装 wheel 失败：\n{install.stderr[-2000:]}"

    probe = tmp_path / "probe_wheel.py"
    probe.write_text(
        "import sys\n"
        "import importlib.util\n"
        "sys.modules['timm'] = None\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from dvisionix.config import Config\n"
        "from dvisionix.models import build_model\n"
        "from dvisionix.registry import HEADS, MODELS\n"
        "import dvisionix.models\n"
        "assert importlib.util.find_spec('dvisionix.models.toy') is None\n"
        "exited_models = ('SimpleCNN', 'simple_cnn', 'SimpleSegmentationModel',\n"
        "                 'simple_segmentation', 'GridDetectionModel', 'grid_detection')\n"
        "exited_heads = ('DetHead', 'det_head')\n"
        "assert not [k for k in exited_models if k in MODELS]\n"
        "assert not [k for k in exited_heads if k in HEADS]\n"
        "for task, expected in (('classification', 10), ('detection', 3), ('segmentation', 19)):\n"
        "    cfg = Config.from_default(task)\n"
        "    assert cfg.task_type == task, cfg.task_type\n"
        "    assert cfg.model.num_classes == expected, (task, cfg.model.num_classes)\n"
        "    model = build_model(cfg.model.to_dict())\n"
        "    assert model.num_classes == expected, (task, model.num_classes)\n"
        "print('FROM_DEFAULT_OK')\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(target)
    # cwd 放到仓库之外：否则源码树里的 dvisionix 会先被解析到
    proc = subprocess.run(
        [sys.executable, str(probe), str(target)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, f"安装后加载默认配置失败：\n{proc.stdout}\n{proc.stderr}"
    assert "FROM_DEFAULT_OK" in proc.stdout


@pytest.mark.integration
@pytest.mark.slow
def test_sdist_content_contract(built_sdist):
    """sdist 内容契约（ADR-0014）：含元数据/许可证/CHANGELOG/官方配置，不含 tests/docs/CI。

    背景：setuptools 的 sdist 默认会带入顶层 ``tests/test*.py``（ADR-0010 §4 已记录该
    边界）；v2.0.2 起由 ``MANIFEST.in`` 显式 prune，本用例防止回归。
    """
    from dvisionix import __version__

    root = f"dvisionix-{__version__}"
    with tarfile.open(built_sdist) as archive:
        names = archive.getnames()
    assert names, "sdist 为空"

    tops = {name.split("/", 1)[0] for name in names if "/" in name}
    assert tops == {root}, f"sdist 顶层目录应只含 {root}，实际 {sorted(tops)}"

    rel = [
        name.split("/", 1)[1]
        for name in names
        if name.startswith(root + "/") and len(name) > len(root) + 1
    ]
    missing = [path for path in REQUIRED_SDIST_FILES if path not in rel]
    assert not missing, f"sdist 缺少 {missing}（源码包使用者需要这些文件）"

    leaked = [path for path in rel if path.split("/", 1)[0] in FORBIDDEN_SDIST_PREFIXES]
    assert not leaked, (
        f"sdist 不应包含 {FORBIDDEN_SDIST_PREFIXES}，但发现 {leaked[:10]}；"
        f"检查 MANIFEST.in 的 prune 规则"
    )


@pytest.mark.integration
@pytest.mark.slow
def test_distributions_contain_no_retired_toy_module(built_wheel, built_sdist):
    """S0-B 退出锁定：wheel/sdist 不含已退出的 ``dvisionix/models/toy``。"""
    with zipfile.ZipFile(built_wheel) as archive:
        wheel_names = archive.namelist()
    assert not [
        n for n in wheel_names if n.startswith("dvisionix/models/toy/")
    ], "wheel 不应包含已退出的 dvisionix.models.toy"
    from dvisionix import __version__

    root = f"dvisionix-{__version__}"
    with tarfile.open(built_sdist) as archive:
        sdist_names = archive.getnames()
    assert not [
        n for n in sdist_names if n.startswith(f"{root}/dvisionix/models/toy/")
    ], "sdist 不应包含已退出的 dvisionix.models.toy"


@pytest.mark.integration
@pytest.mark.slow
def test_artifact_versions_match_package(built_wheel, built_sdist):
    """wheel/sdist 的版本号必须与唯一版本源 `dvisionix.__version__` 一致（ADR-0010/0014）。"""
    from dvisionix import __version__

    assert built_wheel.name.startswith(
        f"dvisionix-{__version__}-"
    ), f"wheel 文件名 {built_wheel.name} 与版本 {__version__} 不一致"
    assert (
        built_sdist.name == f"dvisionix-{__version__}.tar.gz"
    ), f"sdist 文件名 {built_sdist.name} 与版本 {__version__} 不一致"

    with zipfile.ZipFile(built_wheel) as archive:
        metadata_name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")
    version_lines = [line for line in metadata.splitlines() if line.startswith("Version:")]
    assert version_lines, "wheel METADATA 缺少 Version 字段"
    assert (
        version_lines[0].split(":", 1)[1].strip() == __version__
    ), f"wheel METADATA {version_lines[0]!r} 与 dvisionix.__version__ {__version__} 不一致"


def _normalized_distribution_name(requirement):
    match = re.match(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)", requirement)
    name = match.group(1) if match else requirement.strip()
    return re.sub(r"[-_.]+", "-", name).lower()


def _metadata_requirement_names(metadata):
    """只解析 METADATA 头（首个空行前）中 Requires-Dist/Provides-Dist 的发行物名。

    长描述正文（README 等）可以提及 ``dvx-runtime``；反向契约约束的是主发行物的
    载荷与依赖/提供关系，不是文档措辞。名称按 PEP 503 规范化（``-``/``_``/大小写等价）。
    """
    header = metadata.split("\n\n", 1)[0]
    unfolded = []
    for line in header.splitlines():
        if line[:1] in (" ", "\t") and unfolded:
            unfolded[-1] += " " + line.strip()
        else:
            unfolded.append(line)
    names = set()
    for line in unfolded:
        key, separator, value = line.partition(":")
        if not separator or key.strip().lower() not in ("requires-dist", "provides-dist"):
            continue
        for requirement in value.split(","):
            if requirement.strip():
                names.add(_normalized_distribution_name(requirement))
    return names


@pytest.mark.integration
@pytest.mark.slow
def test_distributions_exclude_runtime_project_and_model_packages(built_wheel, built_sdist):
    """S2 反向契约：主发行物不携带 dvx-runtime 项目、构包器、锁、模型包或合成样例。

    运行端是独立发行物（``runtime/python``，名称 ``dvx-runtime``）；主 wheel 仍只含
    ``dvisionix*``，主 sdist 由 ``MANIFEST.in`` 的 ``prune runtime`` 排除。任何模型包
    标识文件（manifest/checksums/graph/cases/PNG 样例）或 golden ``.f32le`` 都不应出现。
    """
    with zipfile.ZipFile(built_wheel) as archive:
        wheel_names = archive.namelist()
        metadata_name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(metadata_name).decode("utf-8")
    assert not [n for n in wheel_names if n.startswith(("runtime/", "dvx_runtime/"))]
    assert not [n for n in wheel_names if n.startswith("tools/")]
    assert not [n for n in wheel_names if n.endswith((".f32le", "graphs/model.onnx"))]
    assert not [
        n
        for n in wheel_names
        if n.endswith(("manifest.json", "checksums.json", "verification/cases.json"))
    ]
    # 反向契约针对“载荷/依赖/提供关系”：主发行物不得依赖或提供 dvx-runtime；
    # README/文档正文可提及运行端名称（METADATA 长描述来自 README），不属载荷。
    runtime_name = "dvx-runtime"
    requirement_names = _metadata_requirement_names(metadata)
    assert runtime_name not in requirement_names, sorted(requirement_names)
    # 名称规范化自检：-/_/大小写等价；正文中的 Require-Dist 行不参与解析。
    assert runtime_name in _metadata_requirement_names(
        "Metadata-Version: 2.1\nRequires-Dist: DVX_Runtime>=0.1\n\nbody"
    )
    assert runtime_name in _metadata_requirement_names(
        "Metadata-Version: 2.1\nProvides-Dist: dvx-runtime (0.1.0)\n\nbody"
    )
    assert runtime_name not in _metadata_requirement_names(
        "Metadata-Version: 2.1\n\nRequires-Dist: dvx-runtime\n"
    )

    from dvisionix import __version__

    root = f"dvisionix-{__version__}"
    with tarfile.open(built_sdist) as archive:
        names = archive.getnames()
    rel = [
        name.split("/", 1)[1]
        for name in names
        if name.startswith(root + "/") and len(name) > len(root) + 1
    ]
    assert not [
        path
        for path in rel
        if path.startswith(("runtime/", "tools/_s2_package/", "tools/build_model_package.py"))
    ]
    assert not [path for path in rel if path.startswith("delivery-evidence/")]
    assert not [path for path in rel if path.startswith("locks/") or "/locks/" in path]
    assert not [path for path in rel if path.endswith((".f32le", "graphs/model.onnx"))]
    assert not [
        path
        for path in rel
        if path.endswith(("manifest.json", "checksums.json", "verification/cases.json"))
    ]
    assert not [path for path in rel if "_seed" in path.rsplit("/", 1)[-1] and path.endswith(".pt")]
    assert not [path for path in rel if "dvx_runtime" in path]
