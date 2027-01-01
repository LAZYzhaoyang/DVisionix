# -*- coding: utf-8 -*-
"""S2 构包器受控运行绑定：DVX_RUNTIME_PYTHON 探测协议与 runtime verify 文档检查。"""

from __future__ import annotations

import json
import os
import shlex

import pytest

from tests.test_tools._s2_support import CLASSIFICATION_CONFIG, REPO_ROOT  # noqa: F401
from tools._s2_package import BuildError, profiles, writer

pytestmark = pytest.mark.unit

EXPECTED_VERSION = profiles.read_runtime_version()


def write_fake_interpreter(
    tmp_path,
    name,
    stdout_text,
    *,
    exit_code=0,
    argv_log=None,
    stderr_text="",
    executable=True,
):
    """写一个忽略参数、固定输出的 /bin/sh 替身解释器。"""
    lines = ["#!/bin/sh"]
    if argv_log is not None:
        lines.append(f"printf '%s\\0' \"$@\" > {shlex.quote(str(argv_log))}")
    if stderr_text:
        lines.append(f"cat <<'DVX_FAKE_ERR_EOF' >&2\n{stderr_text}\nDVX_FAKE_ERR_EOF")
    if stdout_text:
        lines.append(f"cat <<'DVX_FAKE_OUT_EOF'\n{stdout_text}\nDVX_FAKE_OUT_EOF")
    if exit_code:
        lines.append(f"exit {exit_code}")
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)
    return str(path)


def probe_payload(**overrides):
    payload = {
        "ok": True,
        "runtime_version": EXPECTED_VERSION,
        "dist_version": EXPECTED_VERSION,
        "file": "/tmp/dvx-clean/lib/python3.11/site-packages/dvx_runtime/__init__.py",
        "python": [3, 11],
        "forbidden_modules": [],
        "gui_opencv": None,
        "ort_providers": ["CPUExecutionProvider"],
        "ort_device": "CPU",
    }
    payload.update(overrides)
    return json.dumps(payload, sort_keys=True)


def run_probe(tmp_path, monkeypatch, payload, *, name="fake-python", **kwargs):
    interpreter = write_fake_interpreter(tmp_path, name, payload, **kwargs)
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", interpreter)
    return writer.resolve_runtime_python(EXPECTED_VERSION)


# ---------------------------------------------------------------------------
# resolve_runtime_python
# ---------------------------------------------------------------------------
def test_probe_accepts_clean_runtime_interpreter(tmp_path, monkeypatch):
    argv_log = tmp_path / "argv.log"
    interpreter = write_fake_interpreter(
        tmp_path, "fake-python", probe_payload(), argv_log=argv_log
    )
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", interpreter)
    assert writer.resolve_runtime_python(EXPECTED_VERSION) == os.path.abspath(interpreter)
    argv = argv_log.read_bytes().split(b"\0")
    assert argv[:3] == [b"-I", b"-B", b"-c"]
    assert argv[3].decode("utf-8") == writer._PROBE_PYTHON


def test_probe_requires_env_and_absolute_existing_executable(tmp_path, monkeypatch):
    monkeypatch.delenv("DVX_RUNTIME_PYTHON", raising=False)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    exc = excinfo.value
    assert (exc.stage, exc.field, exc.actual) == ("runtime", "DVX_RUNTIME_PYTHON", "unset")
    assert exc.expected.startswith("absolute path")
    assert "never" in exc.hint.lower() or "clean" in exc.hint.lower()

    monkeypatch.setenv("DVX_RUNTIME_PYTHON", "python")
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "must be an absolute interpreter path" in excinfo.value.message
    assert excinfo.value.actual == "python"

    missing = str(tmp_path / "missing-python")
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", missing)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "does not point to an existing file" in excinfo.value.message

    not_executable = write_fake_interpreter(
        tmp_path, "not-executable", probe_payload(), executable=False
    )
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", not_executable)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "is not executable" in excinfo.value.message


@pytest.mark.parametrize(
    "overrides,message_fragment",
    [
        (
            {"runtime_version": "9.9.9"},
            "different or missing dvx-runtime version",
        ),
        ({"dist_version": None}, "different or missing dvx-runtime version"),
        ({"python": [3, 12]}, "must be CPython 3.11"),
        ({"forbidden_modules": ["torch"]}, "not a clean runtime venv"),
        ({"gui_opencv": "5.0.0.93"}, "GUI OpenCV installed"),
        ({"ort_providers": ["CUDAExecutionProvider"]}, "does not expose the CPU provider"),
        ({"ort_device": "GPU"}, "does not expose the CPU provider"),
        (
            {"ok": False, "error": "ModuleNotFoundError: dvx_runtime"},
            "could not import the runtime stack",
        ),
        (
            {"file": "/opt/dvx-runtime/dvx_runtime/__init__.py"},
            "does not import dvx_runtime from an installed distribution",
        ),
        (
            {"file": str(REPO_ROOT / "runtime" / "python" / "src" / "dvx_runtime" / "__init__.py")},
            "imports dvx_runtime from the repository source tree",
        ),
        ({"file": ""}, "has no importable package file"),
    ],
)
def test_probe_rejects_dirty_or_mismatched_environments(
    tmp_path, monkeypatch, overrides, message_fragment
):
    payload = (
        probe_payload(**overrides)
        if overrides.get("ok", True)
        else json.dumps({"ok": False, "error": overrides["error"]})
    )
    with pytest.raises(BuildError) as excinfo:
        run_probe(tmp_path, monkeypatch, payload)
    exc = excinfo.value
    assert exc.stage == "runtime"
    assert exc.field == "DVX_RUNTIME_PYTHON"
    assert message_fragment in exc.message


def test_probe_process_failures_are_not_ignored(tmp_path, monkeypatch):
    failing = write_fake_interpreter(
        tmp_path, "failing", "", exit_code=7, stderr_text="boom from interpreter"
    )
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", failing)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "probing DVX_RUNTIME_PYTHON failed" in excinfo.value.message
    assert "exit 7" in str(excinfo.value.actual)
    assert "boom from interpreter" in str(excinfo.value.actual)

    empty = write_fake_interpreter(tmp_path, "empty", "")
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", empty)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "returned no output" in excinfo.value.message

    garbage = write_fake_interpreter(tmp_path, "garbage", "this is not json")
    monkeypatch.setenv("DVX_RUNTIME_PYTHON", garbage)
    with pytest.raises(BuildError) as excinfo:
        writer.resolve_runtime_python(EXPECTED_VERSION)
    assert "probe output is not strict JSON" in excinfo.value.message


# ---------------------------------------------------------------------------
# run_runtime_verify
# ---------------------------------------------------------------------------
def _verify_document(case_count=3, *, passed=True):
    return json.dumps(
        {
            "kind": "dvx_verification",
            "schema_version": 1,
            "passed": passed,
            "case_count": case_count,
        },
        separators=(",", ":"),
    )


def test_run_runtime_verify_runs_the_clean_runtime_command(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    argv_log = tmp_path / "argv.log"
    interpreter = write_fake_interpreter(
        tmp_path, "fake-python", _verify_document(3), argv_log=argv_log
    )
    document = writer.run_runtime_verify(interpreter, str(package), 3)
    assert document == {
        "kind": "dvx_verification",
        "schema_version": 1,
        "passed": True,
        "case_count": 3,
    }
    argv = [item.decode("utf-8") for item in argv_log.read_bytes().split(b"\0") if item]
    assert argv[:2] == ["-I", "-B"]
    assert argv[2:6] == ["-m", "dvx_runtime", "verify", str(package.resolve())]


@pytest.mark.parametrize(
    "stdout_text,exit_code,message_fragment",
    [
        (_verify_document(2), 0, "does not confirm every golden case"),
        (_verify_document(3, passed=False), 0, "does not confirm every golden case"),
        ("", 0, "printed no JSON document"),
        ("not json", 0, "not strict UTF-8 JSON"),
        (
            '{"kind":"dvx_verification","schema_version":1,"passed":true,"case_count":3}',
            1,
            "runtime verification failed",
        ),
    ],
)
def test_run_runtime_verify_rejects_unconfirmed_or_failed_verification(
    tmp_path, stdout_text, exit_code, message_fragment
):
    package = tmp_path / "pkg"
    package.mkdir()
    interpreter = write_fake_interpreter(
        tmp_path,
        "fake-python",
        stdout_text,
        exit_code=exit_code,
        stderr_text="verify failed: raw output differs" if exit_code else "",
    )
    with pytest.raises(BuildError) as excinfo:
        writer.run_runtime_verify(interpreter, str(package), 3)
    exc = excinfo.value
    assert exc.stage == "verify"
    assert message_fragment in exc.message
    if exit_code:
        assert "exit 1" in str(exc.actual)
        assert "verify failed" in str(exc.actual)


@pytest.mark.parametrize("case_count", [0, -1, True, None, "3"])
def test_run_runtime_verify_requires_positive_case_count(tmp_path, case_count):
    package = tmp_path / "pkg"
    package.mkdir()
    interpreter = write_fake_interpreter(tmp_path, "fake-python", _verify_document(1))
    with pytest.raises(BuildError) as excinfo:
        writer.run_runtime_verify(interpreter, str(package), case_count)
    exc = excinfo.value
    assert exc.stage == "verify"
    assert exc.field == "verification/cases.json"
    assert exc.expected == "case_count >= 1"
