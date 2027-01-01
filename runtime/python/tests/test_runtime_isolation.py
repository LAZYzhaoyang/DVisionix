# -*- coding: utf-8 -*-
"""重依赖懒加载与导入失败包装：import dvx_runtime 不需要 numpy/cv2/onnxruntime。"""

from __future__ import annotations

import json

import _package_fixture as fixture
import _test_utils as util
import pytest

import dvx_runtime
from dvx_runtime._deps import dependency_import_error

DEPENDENCY_CASES = [
    pytest.param("numpy", "dependencies.distributions.numpy", id="missing-numpy"),
    pytest.param(
        "cv2",
        "dependencies.distributions.opencv-python-headless",
        id="missing-cv2",
    ),
    pytest.param("onnxruntime", "dependencies.distributions.onnxruntime", id="missing-onnxruntime"),
]


def test_import_dvx_runtime_does_not_load_heavy_modules():
    code = (
        "import json, sys\n"
        "for name in ('numpy', 'cv2', 'onnxruntime'):\n"
        "    sys.modules.pop(name, None)\n"
        "import dvx_runtime\n"
        "loaded = sorted(name for name in ('numpy', 'cv2', 'onnxruntime') if name in sys.modules)\n"
        "print(json.dumps({'version': dvx_runtime.__version__, 'loaded': loaded}))\n"
    )
    completed = util.run_python(code)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload == {"version": dvx_runtime.__version__, "loaded": []}


def test_import_dvx_runtime_works_with_all_heavy_modules_blocked():
    code = (
        "import sys\n"
        + "\n".join(f"sys.modules[{name!r}] = None" for name in util.BLOCKABLE_MODULES)
        + "\nimport dvx_runtime\n"
        "print(dvx_runtime.__version__)\n"
    )
    completed = util.run_python(code)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == dvx_runtime.__version__


@pytest.mark.parametrize("module,field", DEPENDENCY_CASES)
def test_load_missing_dependency_is_wrapped_api(tmp_path, module, field):
    info = fixture.make_package(str(tmp_path / "pkg"), "classification")
    result = util.load_with_blocked_module(module, info["root"])
    assert "native" not in result, result
    assert result["stage"] == "dependencies", result
    assert result["field"] == field, result
    assert result["expected"].startswith("importable "), result
    assert "ModuleNotFoundError" in result["actual"] or "ImportError" in result["actual"]
    assert result["hint"] and "never auto-installs" in result["hint"]


@pytest.mark.parametrize("module,field", DEPENDENCY_CASES)
def test_cli_missing_dependency_is_wrapped(tmp_path, module, field):
    info = fixture.make_package(str(tmp_path / "pkg"), "classification")
    root = info["root"]
    paths = [f"{root}/{item['path']}" for item in info["images"]]
    for args in (
        ("describe", root),
        ("verify", root),
        ("predict", root, paths[0]),
    ):
        completed = util.cli_with_blocked_module(module, *args)
        assert completed.returncode == 1, (args, completed.stderr)
        assert completed.stdout == ""
        assert "[dependencies]" in completed.stderr
        assert field in completed.stderr
        assert "internal error" not in completed.stderr
        assert "Traceback" not in completed.stderr


def test_session_attribute_with_missing_dependency_raises_wrapped_error():
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "import dvx_runtime\n"
        "try:\n"
        "    from dvx_runtime import Session\n"
        "    print('native-ok')\n"
        "except dvx_runtime.DVXRuntimeError as exc:\n"
        "    print('wrapped', exc.stage, exc.field)\n"
        "except BaseException as exc:\n"
        "    print('native', type(exc).__name__, exc)\n"
    )
    completed = util.run_python(code)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "wrapped dependencies dependencies.distributions.numpy"


def test_session_attribute_with_cv2_missing_raises_wrapped_error():
    code = (
        "import sys\n"
        "sys.modules['cv2'] = None\n"
        "import dvx_runtime\n"
        "try:\n"
        "    dvx_runtime.Session\n"
        "    print('native-ok')\n"
        "except dvx_runtime.DVXRuntimeError as exc:\n"
        "    print('wrapped', exc.stage, exc.field)\n"
        "except BaseException as exc:\n"
        "    print('native', type(exc).__name__, exc)\n"
    )
    completed = util.run_python(code)
    assert completed.returncode == 0, completed.stderr
    assert (
        completed.stdout.strip()
        == "wrapped dependencies dependencies.distributions.opencv-python-headless"
    )


def test_dependency_import_error_mapping_unit():
    cv2_error = ModuleNotFoundError("No module named 'cv2'", name="cv2")
    wrapped = dependency_import_error(cv2_error, context="unit")
    assert wrapped.stage == "dependencies"
    assert wrapped.field == "dependencies.distributions.opencv-python-headless"
    assert "cv2" in wrapped.actual

    unknown = ImportError("cannot import name 'thing' from 'dvx_runtime._internal'")
    wrapped_unknown = dependency_import_error(unknown, context="unit")
    assert wrapped_unknown.stage == "dependencies"
    assert wrapped_unknown.field == "dependencies"
    assert (
        wrapped_unknown.expected
        == "importable locked runtime dependencies from the locked runtime environment"
    )

    overridden = dependency_import_error(
        RuntimeError("shared library failed to load"),
        context="unit",
        field="dependencies.distributions.onnxruntime",
        label="onnxruntime",
    )
    assert overridden.field == "dependencies.distributions.onnxruntime"
    assert "onnxruntime" in overridden.expected
