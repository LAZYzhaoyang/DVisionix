# -*- coding: utf-8 -*-
"""S2 构包 CLI：负向参数/路线/绑定失败不发布，以及 stub 干净解释器的正链路构包。"""

from __future__ import annotations

import argparse
import json
import os

import pytest
import torch

from tests.test_tools._s2_support import (
    CLASSIFICATION_CONFIG,
    DETECTION_CONFIG,
    MULTI_TASK_CONFIG,
    SEGMENTATION_CONFIG,
    run_builder,
    staging_entries,
    temporary_base_config,
    write_classes,
    write_json_payload,
    write_retrieval_config,
)
from tools import build_model_package as builder
from tools._s2_package import export_plan, profiles
from tools._s2_package.profiles import route_for

pytestmark = pytest.mark.unit


def _assert_failed_without_output(completed, fragments, output):
    assert completed.returncode == 1, completed.stderr
    assert completed.stdout == ""
    for fragment in fragments:
        assert fragment in completed.stderr, completed.stderr
    assert not os.path.lexists(output)
    assert staging_entries(os.path.dirname(output)) == []


def test_cli_output_validation_refuses_overwrite_and_missing_parent(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    completed = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, ["a", "b", "c", "d"]),
            "--output",
            str(existing),
        ]
    )
    assert completed.returncode == 1, completed.stderr
    assert completed.stdout == ""
    assert "[output]" in completed.stderr
    assert "refusing to overwrite an existing output path" in completed.stderr
    assert os.path.isdir(existing)
    assert os.listdir(existing) == []
    assert staging_entries(str(tmp_path)) == []

    missing_parent = tmp_path / "no-parent" / "out"
    completed = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(missing_parent),
        ]
    )
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "[output]" in completed.stderr
    assert "output parent directory does not exist" in completed.stderr
    assert not os.path.lexists(missing_parent)


def test_cli_missing_runtime_binding_fails_without_falling_back(tmp_path):
    output = tmp_path / "out"
    completed = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, ["a", "b", "c", "d"]),
            "--output",
            str(output),
        ]
    )
    _assert_failed_without_output(
        completed, ["[runtime]", "DVX_RUNTIME_PYTHON is not set"], str(output)
    )

    relative = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, ["a", "b", "c", "d"], "classes2.json"),
            "--output",
            str(output),
        ],
        env={"DVX_RUNTIME_PYTHON": "bin/python"},
    )
    _assert_failed_without_output(relative, ["must be an absolute interpreter path"], str(output))


def test_cli_config_errors_are_reported_before_any_work(tmp_path):
    output = tmp_path / "out"
    completed = run_builder(
        [
            "--config",
            str(tmp_path / "missing.yaml"),
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(output),
        ]
    )
    _assert_failed_without_output(
        completed, ["[config]", "config file does not exist"], str(output)
    )


@pytest.mark.parametrize("name", ["score_threshold", "iou_threshold"])
@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_cli_huge_yaml_threshold_integers_fail_structurally_without_output(tmp_path, name, value):
    """task-67：YAML 巨大整数阈值经 CLI 走结构化 BuildError，exit 1、stdout 空、无输出/staging。"""
    config = temporary_base_config(
        tmp_path,
        DETECTION_CONFIG,
        f"task:\n  {name}: {value}\n",
        f"detection-huge-{name}-{'neg' if value < 0 else 'pos'}.yaml",
    )
    output = tmp_path / "out"
    completed = run_builder(
        [
            "--config",
            config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, ["car", "person", "bike"]),
            "--output",
            str(output),
        ]
    )
    _assert_failed_without_output(
        completed,
        [
            "[route]",
            f"detection task.{name} must be a finite number in [0, 1]",
            f"field=task.{name}",
        ],
        str(output),
    )
    assert "OverflowError" not in completed.stderr
    assert "Traceback" not in completed.stderr


def test_cli_slice2_routes_require_classes_and_runtime_binding(tmp_path):
    """三路线不再被“未实现”拒绝：先要求 --classes，再在绑定阶段失败。"""
    routes = [
        (
            DETECTION_CONFIG,
            "detection",
            write_classes(tmp_path, ["car", "person", "bike"], "det-classes.json"),
        ),
        (
            SEGMENTATION_CONFIG,
            "segmentation",
            write_classes(tmp_path, ["road", "sky", "tree"], "seg-classes.json"),
        ),
        (
            MULTI_TASK_CONFIG,
            "multi_task_classification",
            write_json_payload(
                tmp_path,
                {
                    "heads": [
                        {"name": "licence", "classes": ["ok", "bad", "none"]},
                        {"name": "logo", "classes": ["x", "y"]},
                    ]
                },
                "mt-classes.json",
            ),
        ),
    ]
    for config_path, task, classes_path in routes:
        output = tmp_path / f"out-{task}"
        missing = run_builder(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--output",
                str(output),
            ]
        )
        _assert_failed_without_output(
            missing, ["[args]", "--classes is required for this task route"], str(output)
        )
        assert "not implemented" not in missing.stderr

        unbound = run_builder(
            [
                "--config",
                config_path,
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--classes",
                classes_path,
                "--output",
                str(output),
            ]
        )
        _assert_failed_without_output(
            unbound, ["[runtime]", "DVX_RUNTIME_PYTHON is not set"], str(output)
        )
        assert "[capabilities]" not in unbound.stderr


def test_cli_class_requirements_are_enforced(tmp_path):
    output = tmp_path / "out"
    missing = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(output),
        ]
    )
    _assert_failed_without_output(
        missing, ["[args]", "--classes is required for this task route"], str(output)
    )

    retrieval_config = write_retrieval_config(tmp_path)
    forbidden = run_builder(
        [
            "--config",
            retrieval_config,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--classes",
            write_classes(tmp_path, ["a", "b", "c", "d"]),
            "--output",
            str(output),
        ]
    )
    _assert_failed_without_output(
        forbidden, ["--classes is forbidden for retrieval packages"], str(output)
    )


def test_cli_argparse_errors_exit_with_code_2(tmp_path):
    completed = run_builder([])
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "usage:" in completed.stderr
    assert "--config" in completed.stderr

    completed = run_builder(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(tmp_path / "out"),
            "--unknown",
            "x",
        ]
    )
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "unrecognized arguments" in completed.stderr


# ---------------------------------------------------------------------------
# 正链路：真实导出/PT 参考/清单/发布，但干净解释器绑定用替身
# （真实 clean venv 闭环由 runtime/python/integration/clean_check.py 与证据日志覆盖）
# ---------------------------------------------------------------------------
def _save_model_checkpoint(tmp_path, config_path, *, wrapper=False, name="model.pt"):
    cfg = profiles.load_config(config_path)
    profile, _ = route_for(cfg)
    model = export_plan.build_route_model(cfg, profile)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    payload = {"model_state_dict": state, "optimizer": {}, "epoch": 1} if wrapper else state
    path = tmp_path / name
    torch.save(payload, path)
    return str(path), cfg


def _stub_clean_runtime(monkeypatch):
    calls = {"resolve": [], "verify": []}

    def fake_resolve(expected_version):
        calls["resolve"].append(expected_version)
        return "/fake/clean-runtime/bin/python"

    def fake_verify(runtime_python, package_dir, case_count):
        calls["verify"].append((runtime_python, package_dir, case_count))
        return {
            "kind": "dvx_verification",
            "schema_version": 1,
            "passed": True,
            "case_count": case_count,
        }

    monkeypatch.setattr(builder, "_resolve_runtime_python", fake_resolve)
    monkeypatch.setattr(builder, "_run_runtime_verify", fake_verify)
    return calls


def test_builder_classification_chain_publishes_only_after_stub_verify(
    tmp_path, monkeypatch, capsys
):
    checkpoint, _ = _save_model_checkpoint(tmp_path, CLASSIFICATION_CONFIG)
    classes_path = write_classes(tmp_path, ["alpha", "beta", "gamma", "delta"])
    output = tmp_path / "package"
    calls = _stub_clean_runtime(monkeypatch)

    exit_code = builder.main(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    summary = json.loads(lines[0])
    assert summary["kind"] == "dvx_model_package"
    assert summary["task_type"] == "classification"
    assert summary["entry"] == "predict"
    assert summary["weight_source"] == "state_dict"
    assert summary["verified"] is True
    assert summary["case_count"] >= 1
    assert os.path.isdir(output)
    assert staging_entries(str(tmp_path)) == []
    assert len(calls["resolve"]) == 1
    assert calls["resolve"][0] == profiles.read_runtime_version()
    assert len(calls["verify"]) == 1
    runtime_python, staging_dir, case_count = calls["verify"][0]
    assert runtime_python == "/fake/clean-runtime/bin/python"
    assert case_count == summary["case_count"]
    assert os.path.basename(staging_dir).startswith(".package.staging-")
    assert not os.path.exists(staging_dir)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_type"] == "classification"
    assert manifest["entries"]["predict"]["graph"] == "graphs/model.onnx"
    assert manifest["resources"] == [{"role": "classes", "path": "resources/classes.json"}]
    assert manifest["verification"] == "verification/cases.json"
    classes = json.loads((output / "resources" / "classes.json").read_text(encoding="utf-8"))
    assert classes["classes"] == ["alpha", "beta", "gamma", "delta"]
    assert (output / "graphs" / "model.onnx").is_file()
    assert (output / "verification" / "cases.json").is_file()
    assert sorted(os.listdir(output)) == [
        "checksums.json",
        "graphs",
        "manifest.json",
        "resources",
        "verification",
    ]


def test_builder_trusted_wrapper_reports_trainer_checkpoint(tmp_path, monkeypatch):
    checkpoint, _ = _save_model_checkpoint(tmp_path, CLASSIFICATION_CONFIG, wrapper=True)
    output = tmp_path / "package-trusted"
    calls = _stub_clean_runtime(monkeypatch)
    args = argparse.Namespace(
        config=CLASSIFICATION_CONFIG,
        checkpoint=checkpoint,
        classes=write_classes(tmp_path, ["alpha", "beta", "gamma", "delta"], "classes.json"),
        output=str(output),
        trusted=True,
    )
    summary = builder.build_package(args)
    assert summary["weight_source"] == "trainer_checkpoint"
    assert summary["verified"] is True
    assert calls["verify"][0][2] == summary["case_count"]
    assert os.path.isdir(output)


def test_builder_retrieval_chain_uses_embed_entry_and_no_classes(tmp_path, monkeypatch):
    retrieval_config = write_retrieval_config(tmp_path)
    checkpoint, _ = _save_model_checkpoint(tmp_path, retrieval_config)
    output = tmp_path / "package-retrieval"
    monkeypatch.setattr(
        builder,
        "_resolve_runtime_python",
        lambda expected_version: "/fake/clean-runtime/bin/python",
    )
    verify_calls = []
    monkeypatch.setattr(
        builder,
        "_run_runtime_verify",
        lambda runtime_python, package_dir, case_count: (
            verify_calls.append((runtime_python, package_dir, case_count))
            or {
                "kind": "dvx_verification",
                "schema_version": 1,
                "passed": True,
                "case_count": case_count,
            }
        ),
    )
    args = argparse.Namespace(
        config=retrieval_config,
        checkpoint=checkpoint,
        classes=None,
        output=str(output),
        trusted=False,
    )
    summary = builder.build_package(args)
    assert summary["task_type"] == "retrieval"
    assert summary["entry"] == "embed"
    assert summary["weight_source"] == "state_dict"
    assert summary["verified"] is True
    assert verify_calls and verify_calls[0][2] == summary["case_count"]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["resources"] == []
    assert manifest["postprocess"]["params"]["feature_space"] == "unit_test_embedding_v1"
    assert manifest["preprocess"]["order"] == [
        "decode",
        "color_convert",
        "resize",
        "to_float32",
        "scale",
        "normalize",
        "to_chw",
    ]
    assert manifest["provenance"]["legacy"]["s1r"]["entry"] == "embed"
    assert not (output / "resources").exists()
    assert os.path.isdir(output)


def test_builder_failure_after_export_keeps_stdout_empty_and_removes_staging(
    tmp_path, monkeypatch, capsys
):
    checkpoint, _ = _save_model_checkpoint(tmp_path, CLASSIFICATION_CONFIG)
    classes_path = write_classes(tmp_path, ["alpha", "beta", "gamma", "delta"])
    output = tmp_path / "package-fail"
    _stub_clean_runtime(monkeypatch)
    monkeypatch.setattr(
        builder,
        "_run_runtime_verify",
        lambda runtime_python, package_dir, case_count: {
            "kind": "dvx_verification",
            "schema_version": 1,
            "passed": False,
            "case_count": case_count,
        },
    )
    exit_code = builder.main(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "runtime verification return value does not confirm success" in captured.err
    assert not os.path.lexists(output)


@pytest.mark.parametrize(
    "verify_document",
    [
        None,
        {"kind": "dvx_verification", "schema_version": 1, "passed": True},
        {"kind": "dvx_verification", "schema_version": 1, "passed": True, "case_count": 99},
    ],
)
def test_builder_verify_none_or_incomplete_result_is_fail_closed(
    tmp_path, monkeypatch, capsys, verify_document
):
    """task-61 P3：None/缺失 case_count/错误 case_count 都不得当作成功发布。"""
    checkpoint, _ = _save_model_checkpoint(tmp_path, CLASSIFICATION_CONFIG)
    classes_path = write_classes(tmp_path, ["alpha", "beta", "gamma", "delta"])
    output = tmp_path / "package-unconfirmed"
    _stub_clean_runtime(monkeypatch)
    monkeypatch.setattr(
        builder,
        "_run_runtime_verify",
        lambda runtime_python, package_dir, case_count: verify_document,
    )
    exit_code = builder.main(
        [
            "--config",
            CLASSIFICATION_CONFIG,
            "--checkpoint",
            checkpoint,
            "--classes",
            classes_path,
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "runtime verification return value does not confirm success" in captured.err
    assert not os.path.lexists(output)
    assert staging_entries(str(tmp_path)) == []
    assert staging_entries(str(tmp_path)) == []
