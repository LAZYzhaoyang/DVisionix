# -*- coding: utf-8 -*-
"""合法包路径：load/describe/run/predict/verify、路径与黄金数据边界。"""

from __future__ import annotations

import json
import os
import shutil

import _package_fixture as fixture
import _test_utils as util
import numpy as np
import pytest

import dvx_runtime
from dvx_runtime._verify import verify_package

CASE_COUNT = len(fixture.REFERENCE_CASES)
TOLERANCE = fixture.TOLERANCE


def _paths(info):
    return [os.path.join(info["root"], item["path"]) for item in info["images"]]


def _reference_predictions(info, indices, *, tasks=None):
    items = [info["images"][index] for index in indices]
    tensors = [fixture.preprocess_rgb(item["rgb"], info["task_type"]) for item in items]
    raw = fixture.reference_raw(
        np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32), info["task_type"]
    )
    return fixture.expected_results(
        raw,
        info["task_type"],
        [[item["height"], item["width"]] for item in items],
        info["entry"],
        tasks=tasks,
    )


def _assert_close(actual, expected, path="root"):
    """独立于运行端 compare_predictions 的比较器（离散字段严格、浮点按固定容差）。"""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: type"
        assert set(actual) == set(expected), f"{path}: keys"
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), f"{path}: length"
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_close(left, right, f"{path}[{index}]")
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
        return
    if isinstance(expected, int):
        assert type(actual) is int and actual == expected, f"{path}: {actual!r} != {expected!r}"
        return
    assert isinstance(actual, (int, float)) and not isinstance(actual, bool), f"{path}: number"
    difference = abs(float(actual) - float(expected))
    allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * abs(float(expected))
    assert difference <= allowed, f"{path}: |{actual} - {expected}| > {allowed}"


def test_import_does_not_require_heavy_dependencies():
    code = (
        "import sys\n"
        + "\n".join(f"sys.modules[{name!r}] = None" for name in util.BLOCKABLE_MODULES)
        + "\nimport dvx_runtime\n"
        "print(dvx_runtime.__version__)\n"
    )
    completed = util.run_python(code)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == dvx_runtime.__version__


def test_load_describe_verify_close(any_package):
    root = any_package["root"]
    manifest = fixture.read_manifest(root)
    session = dvx_runtime.load(root)
    try:
        assert session.package.root == os.path.abspath(root)
        assert os.path.isabs(session.package.root)
        assert session.describe() == manifest
        assert verify_package(session) == CASE_COUNT
    finally:
        session.close()
    assert session.closed
    session.close()  # 幂等
    assert session.describe() == manifest
    tensor = np.zeros((1, 3, fixture.SIZE, fixture.SIZE), dtype=np.float32)
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        session.run(any_package["entry"], {"image": tensor})
    assert excinfo.value.stage == "session"
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        session.predict([])
    assert excinfo.value.stage == "session"


def test_run_matches_golden_raw_tensors(any_package):
    session = dvx_runtime.load(any_package["root"])
    try:
        assert session.package.cases, "fixture must carry cases"
        for case in session.package.cases:
            raw = session.run(any_package["entry"], {"image": case.input_array})
            assert set(raw) == set(case.outputs)
            for name, expected in case.outputs.items():
                assert raw[name].dtype == np.float32
                assert raw[name].flags["C_CONTIGUOUS"]
                assert raw[name].shape == expected.shape
                difference = np.abs(raw[name].astype(np.float64) - expected.astype(np.float64))
                allowed = TOLERANCE["atol"] + TOLERANCE["rtol"] * np.abs(
                    expected.astype(np.float64)
                )
                assert bool((difference <= allowed).all())
    finally:
        session.close()


def test_run_rejects_bad_inputs(classification_package):
    session = dvx_runtime.load(classification_package["root"])
    entry = classification_package["entry"]
    good = np.zeros((1, 3, fixture.SIZE, fixture.SIZE), dtype=np.float32)
    try:
        bad_calls = [
            ({"entry": 7, "tensors": {"image": good}}, "run", "entry"),
            ({"entry": "embed", "tensors": {"image": good}}, "run", "entry"),
            ({"entry": entry, "tensors": []}, "run", "inputs"),
            ({"entry": entry, "tensors": {"other": good}}, "run", "inputs"),
            ({"entry": entry, "tensors": {"image": [[0.0]]}}, "run", "inputs.image"),
            (
                {"entry": entry, "tensors": {"image": good.astype(np.float64)}},
                "run",
                "inputs.image",
            ),
            ({"entry": entry, "tensors": {"image": good[0]}}, "run", "inputs.image"),
        ]
        for call, stage, field in bad_calls:
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.run(call["entry"], call["tensors"])
            assert excinfo.value.stage == stage
            assert excinfo.value.field == field
        bad_tensors = [
            np.zeros((0, 3, fixture.SIZE, fixture.SIZE), dtype=np.float32),
            np.zeros((5, 3, fixture.SIZE, fixture.SIZE), dtype=np.float32),
            np.zeros((1, 4, fixture.SIZE, fixture.SIZE), dtype=np.float32),
            np.zeros((1, 3, fixture.SIZE, fixture.SIZE + 1), dtype=np.float32),
        ]
        for tensor in bad_tensors:
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.run(entry, {"image": tensor})
            assert excinfo.value.stage == "run"
        base = np.zeros((1, 3, fixture.SIZE, fixture.SIZE), dtype=np.float32)
        non_contiguous = base.transpose(0, 1, 3, 2)
        assert not non_contiguous.flags["C_CONTIGUOUS"]
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            session.run(entry, {"image": non_contiguous})
        assert excinfo.value.stage == "run"
        non_finite = good.copy()
        non_finite[0, 0, 0, 0] = np.nan
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            session.run(entry, {"image": non_finite})
        assert excinfo.value.stage == "run"
        assert "non-finite" in excinfo.value.message
    finally:
        session.close()


def test_predict_paths_arrays_batching_and_schema(any_package):
    info = any_package
    root = info["root"]
    paths = _paths(info)
    session = dvx_runtime.load(root)
    try:
        assert session.predict([]) == []
        expected = _reference_predictions(info, [0, 1, 2, 3])
        for batch_size in (1, 2, 3, 4):
            results = session.predict(paths, batch_size=batch_size)
            _assert_close(results, expected)
            assert [item["index"] for item in results] == [0, 1, 2, 3]
        array_results = session.predict([item["rgb"] for item in info["images"]], batch_size=2)
        _assert_close(array_results, expected)
        # 5 张图：batch_size=4 时跨批 4+1，index 连续且 original_hw 保序
        five_paths = paths + [paths[0]]
        five_expected = _reference_predictions(info, [0, 1, 2, 3, 0])
        five_results = session.predict(five_paths, batch_size=4)
        _assert_close(five_results, five_expected)
        assert [item["index"] for item in five_results] == [0, 1, 2, 3, 4]
        for result in five_results:
            assert result["kind"] == "dvx_prediction"
            assert result["schema_version"] == 1
            assert result["task_type"] == info["task_type"]
            assert result["entry"] == info["entry"]
            assert len(result) == 7
    finally:
        session.close()


def test_predict_rejects_bad_inputs(classification_package):
    session = dvx_runtime.load(classification_package["root"])
    paths = _paths(classification_package)
    good_array = classification_package["images"][0]["rgb"]
    try:
        for tasks in ([], ["head"], "head"):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.predict(paths[:1], tasks=tasks)
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "tasks"
        for batch_size in (0, 5, -1, True, 1.5, "4", None):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.predict(paths[:1], batch_size=batch_size)
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "batch_size"
        for images in (paths[0], b"x", np.zeros((1, 1, 1), dtype=np.uint8), None, 42):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.predict(images)
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "images"
        bad_images = [
            [os.path.join(classification_package["root"], "missing.png")],
            [0],
            [{"path": "x"}],
            [good_array.astype(np.float32)],
            [np.zeros((4, 4), dtype=np.uint8)],
            [np.zeros((4, 4, 4), dtype=np.uint8)],
            [b"not bytes image"],
            [""],
        ]
        for images in bad_images:
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.predict(images)
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "images[0]"
            assert excinfo.value.sample_index == 0
        # 第 2 张图坏掉时定位到 images[1]
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            session.predict([paths[0], 7])
        assert excinfo.value.field == "images[1]"
        assert excinfo.value.sample_index == 1
        # 非图像文件、目录路径都应是 predict 诊断
        text_file = os.path.join(classification_package["root"], "verification", "cases.json")
        for bad_path in (text_file, classification_package["root"]):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                session.predict([bad_path])
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "images[0]"
    finally:
        session.close()


def test_predict_empty_detection_result_is_three_empty_lists(empty_detection_package):
    info = empty_detection_package
    session = dvx_runtime.load(info["root"])
    try:
        paths = _paths(info)
        results = session.predict(paths, batch_size=2)
        assert [result["index"] for result in results] == [0, 1, 2, 3]
        for result in results:
            assert len(result) == 7
            assert result["kind"] == "dvx_prediction"
            assert result["task_type"] == "detection"
            assert result["entry"] == "predict"
            assert result["result"] == {"boxes": [], "scores": [], "labels": []}
        assert verify_package(session) == CASE_COUNT
    finally:
        session.close()


def test_detection_predict_nonempty_boxes_and_result_schema(detection_package):
    info = detection_package
    paths = _paths(info)
    session = dvx_runtime.load(info["root"])
    try:
        expected = _reference_predictions(info, [0, 1, 2, 3])
        results = session.predict(paths, batch_size=3)
        _assert_close(results, expected)
        for result, image in zip(results, info["images"]):
            assert len(result) == 7
            body = result["result"]
            assert set(body) == {"boxes", "scores", "labels"}
            assert len(body["boxes"]) == len(body["scores"]) == len(body["labels"]) == 1
            assert body["labels"][0] == 1
            assert 0.0 < body["scores"][0] <= 1.0
            x1, y1, x2, y2 = body["boxes"][0]
            assert 0.0 <= x1 <= x2 <= image["width"] - 1
            assert 0.0 <= y1 <= y2 <= image["height"] - 1
    finally:
        session.close()


def test_multi_task_tasks_default_all_partial_and_per_image(multi_task_package):
    info = multi_task_package
    paths = _paths(info)
    session = dvx_runtime.load(info["root"])
    try:
        # 默认：每图输出全部头，按类别文件顺序
        default_expected = _reference_predictions(info, [0, 1, 2, 3])
        default_results = session.predict(paths, batch_size=3)
        _assert_close(default_results, default_expected)
        assert [
            [head["name"] for head in result["result"]["heads"]] for result in default_results
        ] == [["licence", "logo"]] * 4
        for result in default_results:
            assert len(result) == 7
            assert set(result["result"]) == {"heads"}
            for head in result["result"]["heads"]:
                assert set(head) == {"name", "probs", "topk"}

        # 逐图 tasks：按整个请求对位，跨批（batch_size=3 → 3+1）不广播、不重置
        tasks = ["logo", "licence", "logo", "licence"]
        routed_expected = _reference_predictions(info, [0, 1, 2, 3], tasks=tasks)
        routed = session.predict(paths, tasks=tasks, batch_size=3)
        _assert_close(routed, routed_expected)
        assert [[head["name"] for head in result["result"]["heads"]] for result in routed] == [
            [name] for name in tasks
        ]
        for result, selected in zip(routed, tasks):
            assert [head["name"] for head in result["result"]["heads"]] == [selected]

        # 数组输入同样按请求对位
        array_results = session.predict(
            [item["rgb"] for item in info["images"]], tasks=tasks, batch_size=1
        )
        _assert_close(array_results, routed_expected)

        # 空请求 + 空 tasks 仍是合法任务请求（不执行图，返回 []）
        assert session.predict([], tasks=[]) == []
    finally:
        session.close()


def test_predict_tasks_rejections(multi_task_package, classification_package, detection_package):
    multi = dvx_runtime.load(multi_task_package["root"])
    multi_paths = _paths(multi_task_package)
    try:
        length_bad = [
            (multi_paths[:2], ["logo"]),
            (multi_paths[:1], ["logo", "licence"]),
            (multi_paths[:1], []),
        ]
        for images, tasks in length_bad:
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                multi.predict(images, tasks=tasks)
            exc = excinfo.value
            assert exc.stage == "predict"
            assert exc.field == "tasks"
            assert "tasks length must equal" in exc.message
        for tasks in (["bogus"], [""], ["logo", "bogus"]):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                multi.predict(multi_paths[: len(tasks)], tasks=tasks)
            exc = excinfo.value
            assert exc.stage == "predict"
            assert exc.field == "tasks"
            assert "not declared by this multi-task package" in exc.message
        for tasks in ("logo", b"logo", [1], [None], ["logo", 2]):
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                multi.predict(multi_paths[: len(tasks)], tasks=tasks)
            exc = excinfo.value
            assert exc.stage == "predict"
            assert exc.field == "tasks"
            assert "must be a list of head-name strings" in exc.message
    finally:
        multi.close()

    for package in (classification_package, detection_package):
        other = dvx_runtime.load(package["root"])
        try:
            paths = _paths(package)
            for tasks in (["head"], [], ["a", "b"]):
                with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                    other.predict(paths[:1], tasks=tasks)
                exc = excinfo.value
                assert exc.stage == "predict"
                assert exc.field == "tasks"
                assert "only valid for multi_task_classification" in exc.message
            # 空请求也先拒绝 tasks
            with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
                other.predict([], tasks=[])
            assert excinfo.value.stage == "predict"
            assert excinfo.value.field == "tasks"
        finally:
            other.close()


def test_verified_bytes_survive_disk_changes_and_cwd_change(
    tmp_path, monkeypatch, classification_package
):
    source = classification_package["root"]
    copy_root = str(tmp_path / "relative-copy")
    shutil.copytree(source, copy_root)
    monkeypatch.chdir(tmp_path)
    session = dvx_runtime.load("relative-copy")
    try:
        assert session.package.root == os.path.abspath(copy_root)
        assert verify_package(session) == CASE_COUNT
        # 加载后破坏磁盘上的图像：verify 必须只用 load 时校验并保留的字节
        for item in classification_package["images"]:
            with open(os.path.join(copy_root, item["path"]), "wb") as handle:
                handle.write(b"not an image anymore")
        monkeypatch.chdir("/")
        assert verify_package(session) == CASE_COUNT
        assert session.package.root == os.path.abspath(copy_root)
        # 整包移走也不影响已加载会话的 verify（图/样例均来自内存中的已校验字节）
        moved = str(tmp_path / "moved-copy")
        os.rename(copy_root, moved)
        assert verify_package(session) == CASE_COUNT
        # run 仍用内存图字节工作
        case = session.package.cases[0]
        raw = session.run(session.package.entry, {"image": case.input_array})
        assert set(raw) == set(case.outputs)
    finally:
        session.close()


def test_verify_detects_tampered_raw_input_expected_and_image(tmp_path, classification_package):
    source = classification_package["root"]

    def fresh(name):
        target = str(tmp_path / name)
        shutil.copytree(source, target)
        return target

    # raw 超出容差
    raw_root = fresh("raw-tampered")
    fixture.corrupt_tensor(raw_root, "b2_00", "raw", delta=0.25)
    session = dvx_runtime.load(raw_root)
    try:
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            verify_package(session)
        exc = excinfo.value
        assert exc.stage == "verify"
        assert exc.field == "cases[b2_00].raw.output"
        assert exc.entry == "predict"
        assert "beyond tolerance" in exc.message
        assert isinstance(exc.actual, dict) and "max_abs_diff" in exc.actual
    finally:
        session.close()

    # 预处理输入逐值不一致
    input_root = fresh("input-tampered")
    fixture.corrupt_tensor(input_root, "b2_00", "input", delta=0.01)
    session = dvx_runtime.load(input_root)
    try:
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            verify_package(session)
        exc = excinfo.value
        assert exc.stage == "verify"
        assert exc.field == "cases[b2_00].inputs.image"
        assert "exact float32 match" in exc.expected
        assert exc.actual["mismatch_count"] >= 1
    finally:
        session.close()

    # expected 仍能通过静态 schema，但与真实 original_hw 不一致 → verify 比较失败
    expected_root = fresh("expected-tampered")
    fixture.mutate_expected(
        expected_root, "b1_00", lambda payload: payload[0].__setitem__("original_hw", [99, 99])
    )
    session = dvx_runtime.load(expected_root)
    try:
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            verify_package(session)
        exc = excinfo.value
        assert exc.stage == "verify"
        assert exc.field == "cases[b1_00].expected[0].original_hw[0]"
        assert "integer value differs" in exc.message
    finally:
        session.close()

    # 图像字节在 load 时通过 checksum，但内容不是可解码图像：load 成功、verify 失败
    image_root = fresh("image-tampered")
    fixture.write_file(
        image_root, "verification/images/img_00.png", b"\x89PNG\r\n\x1a\nnot-a-real-image"
    )
    session = dvx_runtime.load(image_root)
    try:
        with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
            verify_package(session)
        exc = excinfo.value
        assert exc.stage == "verify"
        assert exc.field == "cases[b1_00].images[0]"
        assert "decodable image" in exc.message
    finally:
        session.close()


def test_load_rejects_invalid_expected_predictions(tmp_path, classification_package):
    target = str(tmp_path / "bad-expected")
    shutil.copytree(classification_package["root"], target)

    def corrupt(payload):
        payload[0]["result"]["probs"][0] = 1.5

    fixture.mutate_expected(target, "b1_00", corrupt)
    with pytest.raises(dvx_runtime.DVXRuntimeError) as excinfo:
        session = dvx_runtime.load(target)
        session.close()
    exc = excinfo.value
    assert exc.stage == "verification"
    assert exc.field.startswith("cases[b1_00].expected[0]")


def test_runtime_does_not_import_forbidden_modules(any_package):
    code = (
        "import json, sys\n"
        "import dvx_runtime\n"
        "session = dvx_runtime.load(sys.argv[1])\n"
        "from dvx_runtime._verify import verify_package\n"
        "count = verify_package(session)\n"
        "path = sys.argv[2]\n"
        "results = session.predict([path], batch_size=1)\n"
        "session.close()\n"
        "forbidden = ['torch', 'torchvision', 'dvisionix', 'onnx', 'PIL']\n"
        "loaded = sorted(name for name in forbidden if name in sys.modules)\n"
        "print(json.dumps({'count': count, 'results': len(results), 'forbidden': loaded}))\n"
    )
    first_image = os.path.join(any_package["root"], any_package["images"][0]["path"])
    completed = util.run_python(code, any_package["root"], first_image)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload == {"count": CASE_COUNT, "results": 1, "forbidden": []}
