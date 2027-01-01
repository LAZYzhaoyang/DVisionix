# -*- coding: utf-8 -*-
"""独立 CLI：成功 stdout 文档、退出码 0/1/2、空 stdout 诊断、--output 原子不覆盖。"""

from __future__ import annotations

import json
import os
import shutil
import stat

import _package_fixture as fixture
import _test_utils as util

import dvx_runtime

CASE_COUNT = len(fixture.REFERENCE_CASES)


def _paths(info):
    return [os.path.join(info["root"], item["path"]) for item in info["images"]]


def _reference_results(info, count=4, batch_size=2):
    session = dvx_runtime.load(info["root"])
    try:
        return session.predict(_paths(info)[:count], batch_size=batch_size)
    finally:
        session.close()


def _reference_results_with_tasks(info, paths, tasks, batch_size=2):
    session = dvx_runtime.load(info["root"])
    try:
        return session.predict(paths, tasks=tasks, batch_size=batch_size)
    finally:
        session.close()


def test_cli_describe_and_verify_success(any_package):
    root = any_package["root"]
    describe = util.run_cli("describe", root)
    assert describe.returncode == 0, describe.stderr
    assert describe.stderr == ""
    assert util.parse_single_json_stdout(describe) == fixture.read_manifest(root)

    verify = util.run_cli("verify", root)
    assert verify.returncode == 0, verify.stderr
    assert verify.stderr == ""
    assert util.parse_single_json_stdout(verify) == {
        "kind": "dvx_verification",
        "schema_version": 1,
        "passed": True,
        "case_count": CASE_COUNT,
    }
    assert verify.stdout == (
        '{"kind":"dvx_verification","schema_version":1,"passed":true,"case_count":'
        f"{CASE_COUNT}}}\n"
    )

    # cwd 不影响绝对包路径；相对包路径也可用
    other_cwd = util.run_cli("describe", root, cwd="/tmp")
    assert other_cwd.returncode == 0
    assert util.parse_single_json_stdout(other_cwd) == fixture.read_manifest(root)


def test_cli_describe_relative_package_path(any_package, tmp_path):
    root = any_package["root"]
    parent = os.path.dirname(root)
    relative = os.path.basename(root)
    completed = util.run_cli("describe", relative, cwd=parent)
    assert completed.returncode == 0, completed.stderr
    assert util.parse_single_json_stdout(completed) == fixture.read_manifest(root)
    assert tmp_path.exists()


def test_cli_predict_success_and_output(any_package, tmp_path):
    root = any_package["root"]
    paths = _paths(any_package)
    expected = _reference_results(any_package, count=4, batch_size=2)

    completed = util.run_cli("predict", root, *paths[:4], "--batch-size", "2")
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    assert util.parse_single_json_stdout(completed) == expected

    output = tmp_path / "prediction.json"
    success = util.run_cli(
        "predict", root, *paths[:3], "--batch-size", "2", "--output", str(output)
    )
    assert success.returncode == 0, success.stderr
    assert success.stdout == ""
    assert success.stderr == ""
    assert output.is_file()
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == _reference_results(any_package, count=3, batch_size=2)
    assert output.read_bytes().endswith(b"\n")
    assert util.temp_files(str(tmp_path)) == []


def test_cli_output_refuses_overwrite_missing_parent_and_inside_package(any_package, tmp_path):
    root = any_package["root"]
    paths = _paths(any_package)
    output = tmp_path / "keep.json"
    first = util.run_cli("predict", root, paths[0], "--output", str(output))
    assert first.returncode == 0, first.stderr
    original = output.read_bytes()

    second = util.run_cli("predict", root, paths[0], "--output", str(output))
    assert second.returncode == 1
    assert second.stdout == ""
    assert "refusing to overwrite" in second.stderr
    assert "[output]" in second.stderr
    assert output.read_bytes() == original

    missing_parent = tmp_path / "missing-dir" / "out.json"
    missing = util.run_cli("predict", root, paths[0], "--output", str(missing_parent))
    assert missing.returncode == 1
    assert missing.stdout == ""
    assert "parent directory does not exist" in missing.stderr
    assert not missing_parent.parent.exists()

    inside = os.path.join(root, "predictions.json")
    refused = util.run_cli("predict", root, paths[0], "--output", inside)
    assert refused.returncode == 1
    assert refused.stdout == ""
    assert "read-only package" in refused.stderr
    assert not os.path.exists(inside)

    directory_target = tmp_path / "target-dir"
    directory_target.mkdir()
    refused_dir = util.run_cli("predict", root, paths[0], "--output", str(directory_target))
    assert refused_dir.returncode == 1
    assert refused_dir.stdout == ""
    assert "already exists" in refused_dir.stderr

    dangling = tmp_path / "dangling-link.json"
    os.symlink(tmp_path / "does-not-exist.json", dangling)
    refused_link = util.run_cli("predict", root, paths[0], "--output", str(dangling))
    assert refused_link.returncode == 1
    assert refused_link.stdout == ""
    assert "already exists" in refused_link.stderr
    assert dangling.is_symlink()

    # 父目录经符号链接指向包根：同样拒绝写入只读包
    link_parent = tmp_path / "link-to-package"
    os.symlink(root, link_parent)
    refused_symlink_parent = util.run_cli(
        "predict", root, paths[0], "--output", str(link_parent / "x.json")
    )
    assert refused_symlink_parent.returncode == 1
    assert refused_symlink_parent.stdout == ""
    assert "read-only package" in refused_symlink_parent.stderr
    assert not os.path.exists(os.path.join(root, "x.json"))


def test_cli_output_failure_leaves_no_file_or_temp(any_package, tmp_path):
    root = any_package["root"]
    paths = _paths(any_package)
    broken = str(tmp_path / "broken")
    shutil.copytree(root, broken)
    fixture.corrupt_tensor(broken, "b2_00", "raw", delta=0.25)
    target = tmp_path / "should-not-exist.json"
    completed = util.run_cli("verify", broken)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "[verify]" in completed.stderr
    assert "cases[b2_00].raw." in completed.stderr

    failed_predict = util.run_cli("predict", broken, paths[0], "--output", str(target))
    # load 本身仍成功（raw 只在 verify 时执行）；predict 不需要 raw 容差，但图与包有效。
    assert failed_predict.returncode in (0, 1)
    if target.exists():
        target.unlink()
    assert util.temp_files(str(tmp_path)) == []

    missing_image = util.run_cli(
        "predict", root, str(tmp_path / "nope.png"), "--output", str(target)
    )
    assert missing_image.returncode == 1
    assert missing_image.stdout == ""
    assert not target.exists()
    assert util.temp_files(str(tmp_path)) == []


def test_cli_output_unwritable_parent_is_wrapped(any_package, tmp_path):
    root = any_package["root"]
    paths = _paths(any_package)
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, stat.S_IRUSR | stat.S_IXUSR)
    target = locked / "out.json"
    try:
        completed = util.run_cli("predict", root, paths[0], "--output", str(target))
    finally:
        os.chmod(locked, stat.S_IRWXU)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "[output]" in completed.stderr
    assert "internal error" not in completed.stderr
    assert not target.exists()
    assert util.temp_files(str(locked)) == []


def test_cli_batch_size_and_argument_errors_exit_2(any_package):
    root = any_package["root"]
    paths = _paths(any_package)
    bad_values = ["0", "5", "-1", "abc", "1.5", "2.0", "", "true"]
    for value in bad_values:
        completed = util.run_cli("predict", root, paths[0], "--batch-size", value)
        assert completed.returncode == 2, (value, completed.stderr)
        assert completed.stdout == ""
        assert completed.stderr.strip() != ""
        assert util.temp_files(os.path.dirname(root)) == []

    for args in (
        (),
        ("bogus",),
        ("describe",),
        ("verify",),
        ("predict", root),
        ("predict", root, paths[0], "--batch-size"),
        ("predict", root, paths[0], "--unknown-flag"),
    ):
        completed = util.run_cli(*args)
        assert completed.returncode == 2, (args, completed.stderr)
        assert completed.stdout == ""
        assert completed.stderr.strip() != ""


def test_cli_runtime_failures_exit_1_with_empty_stdout(any_package, tmp_path):
    root = any_package["root"]
    paths = _paths(any_package)

    missing_package = util.run_cli("describe", str(tmp_path / "missing"))
    assert missing_package.returncode == 1
    assert missing_package.stdout == ""
    assert "[package]" in missing_package.stderr
    assert "internal error" not in missing_package.stderr

    missing_image = util.run_cli("predict", root, str(tmp_path / "nope.png"))
    assert missing_image.returncode == 1
    assert missing_image.stdout == ""
    assert "[predict]" in missing_image.stderr
    assert "images[0]" in missing_image.stderr
    assert "internal error" not in missing_image.stderr

    tasks = util.run_cli("predict", root, paths[0], "--tasks", "head")
    assert tasks.returncode == 1
    assert tasks.stdout == ""
    assert "[predict]" in tasks.stderr
    assert "field=tasks" in tasks.stderr

    corrupted = str(tmp_path / "corrupted")
    shutil.copytree(root, corrupted)
    fixture.write_file(corrupted, "resources/classes.json", json.dumps({"classes": []}) + "\n")
    if any_package["task_type"] == "retrieval":
        # 检索任务本不允许 classes 资源；让清单引用该文件，才能到达 resources 阶段。
        fixture.mutate_manifest(
            corrupted,
            lambda manifest: manifest.__setitem__(
                "resources", [{"role": "classes", "path": "resources/classes.json"}]
            ),
        )
    verify = util.run_cli("verify", corrupted)
    assert verify.returncode == 1
    assert verify.stdout == ""
    assert "[resources]" in verify.stderr
    assert "internal error" not in verify.stderr


def test_cli_multi_task_tasks_default_routing_and_output(
    multi_task_package, classification_package, detection_package, tmp_path
):
    info = multi_task_package
    root = info["root"]
    paths = _paths(info)

    # 不传 --tasks：每图全部头（any_package 已覆盖五类默认行为；这里显式断言头序）
    default = util.run_cli("predict", root, *paths[:4], "--batch-size", "2")
    assert default.returncode == 0, default.stderr
    assert default.stderr == ""
    default_payload = util.parse_single_json_stdout(default)
    assert default_payload == _reference_results(info, count=4, batch_size=2)
    assert [[head["name"] for head in item["result"]["heads"]] for item in default_payload] == [
        ["licence", "logo"]
    ] * 4

    # 逐图 tasks：5 图 4+1 跨批，按整个请求对位（batch_size=2）
    five_paths = paths + [paths[0]]
    tasks = ["logo", "licence", "logo", "licence", "logo"]
    expected_routed = _reference_results_with_tasks(info, five_paths, tasks, batch_size=2)
    routed = util.run_cli("predict", root, *five_paths, "--batch-size", "2", "--tasks", *tasks)
    assert routed.returncode == 0, routed.stderr
    assert routed.stderr == ""
    routed_payload = util.parse_single_json_stdout(routed)
    assert routed_payload == expected_routed
    assert [[head["name"] for head in item["result"]["heads"]] for item in routed_payload] == [
        [name] for name in tasks
    ]

    # --output 与逐图 tasks 组合：原子写入、stdout 空
    output = tmp_path / "routed.json"
    success = util.run_cli(
        "predict",
        root,
        *paths[:2],
        "--tasks",
        "licence",
        "logo",
        "--output",
        str(output),
    )
    assert success.returncode == 0, success.stderr
    assert success.stdout == ""
    assert success.stderr == ""
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == _reference_results_with_tasks(
        info, paths[:2], ["licence", "logo"], batch_size=2
    )
    assert output.read_bytes().endswith(b"\n")
    assert util.temp_files(str(tmp_path)) == []

    # 参数拒绝：长度错/未知头/空字符串头 → 退出 1、stdout 空、field=tasks
    rejected = [
        (paths[:2], ["logo"], "tasks length must equal"),
        (paths[:1], ["logo", "licence"], "tasks length must equal"),
        (paths[:1], ["bogus"], "not declared by this multi-task package"),
        (paths[:1], [""], "not declared by this multi-task package"),
    ]
    for images, bad_tasks, needle in rejected:
        completed = util.run_cli("predict", root, *images, "--tasks", *bad_tasks)
        assert completed.returncode == 1, (bad_tasks, completed.stderr)
        assert completed.stdout == ""
        assert "[predict]" in completed.stderr
        assert "field=tasks" in completed.stderr
        assert needle in completed.stderr

    # --tasks 无值 → argparse 参数错误（退出 2）
    missing_value = util.run_cli("predict", root, paths[0], "--tasks")
    assert missing_value.returncode == 2
    assert missing_value.stdout == ""
    assert missing_value.stderr.strip() != ""

    # 非多任务包传 --tasks → 退出 1、field=tasks（含空列表不可能的 CLI 形态）
    for package in (classification_package, detection_package):
        refused = util.run_cli("predict", package["root"], _paths(package)[0], "--tasks", "head")
        assert refused.returncode == 1
        assert refused.stdout == ""
        assert "[predict]" in refused.stderr
        assert "field=tasks" in refused.stderr
        assert "only valid for multi_task_classification" in refused.stderr
    assert util.temp_files(str(tmp_path)) == []
