# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-052 回归测试：labelme JSON 声明尺寸与图片实际尺寸一致性校验。
"""BUG-052 回归测试：图片实际尺寸 vs labelme JSON ``imageWidth/imageHeight``。

背景：此前扫描阶段完全不比对 JSON 声明尺寸与图片实际尺寸，坐标按错误的
``imageWidth/imageHeight`` 解释 → 框/掩码整体错位；``check_dataset`` 也只统计不判定，
不一致仍然「通过」并返回 0。

修复后的契约（``parse.labelme.image_size_check``）：

- ``error``（默认）：扫描阶段发现不一致立即抛 ``AnnotationError``（含 JSON 路径、
  JSON 声明尺寸 vs 图片实际尺寸、修标/重导 hint），训练前即拦截；
- ``warn``：汇总为一次 ``UserWarning``，并在 ``SampleRef.meta["image_size_mismatch"]``
  记录明细（``{"declared": [H, W], "actual": [H, W] | None}``）；
- ``ignore``：不读取图片尺寸、不校验（保留旧行为）；
- JSON 缺 ``imageWidth/imageHeight`` 时仍走既有「读图兜底 + 告警」，不算尺寸不一致；
- ``check_dataset``：以 ``warn`` 模式扫描收集**全部**不一致样本，统计进
  ``quality["image_size_mismatch_samples"]`` / ``image_size_mismatch_examples``，计入
  ``errors`` 并返回退出码 1（``--json`` 同样带该字段）。
"""

import json
import os
import warnings

import cv2
import numpy as np
import pytest
import yaml

from dvisionix.data.spec.scan import scan_samples
from dvisionix.data.spec.schema import ParseConfig, load_spec
from dvisionix.errors import AnnotationError, DatasetSpecError

pytestmark = pytest.mark.unit

REAL_DATA_ROOT = "/data/lzy/DVisionix/project/data"


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


def _write_image(path, width=64, height=64):
    """写一张指定宽高的可解码 jpg/png。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(path.suffix.lower(), image)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


def _rect(label, x1, y1, x2, y2):
    return {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}


def _polygon(label, points):
    return {"label": label, "shape_type": "polygon", "points": points}


def _write_labelme(path, shapes, *, declared=None):
    """写 labelme JSON；``declared=(W, H)`` 为 None 时不写尺寸字段。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": path.with_suffix(".jpg").name,
        "imageData": None,
    }
    if declared is not None:
        width, height = declared
        document["imageWidth"] = width
        document["imageHeight"] = height
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def _write_spec(tmp_path, *, image_size_check=None, data_type="detection", classes=("cat",)):
    """写一份最小 dvx_dataset.yaml（默认 ratio=1.0 全进 train）；返回 (spec_path, spec)。"""
    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    labelme = {}
    if image_size_check is not None:
        labelme["image_size_check"] = image_size_check
    payload = {
        "version": 1,
        "data_type": data_type,
        "layout": "labelme",
        "root": "data",
        "classes": list(classes),
        "parse": {"recursive": True, "image_ext": [".jpg", ".png"], "labelme": labelme},
        "splits": {"mode": "ratio", "ratio": {"train": 1.0}, "seed": 42, "stratify": "none"},
    }
    spec_path = tmp_path / "dvx_dataset.yaml"
    spec_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return str(spec_path), load_spec(str(spec_path))


def _mismatched_detection_dataset(tmp_path, *, declared=(1000, 1000), actual=(500, 500)):
    """构造一张实际 500×500、JSON 声明 1000×1000 的检测样本。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg", width=actual[0], height=actual[1])
    _write_labelme(
        root / "A" / "x.json",
        [_rect("cat", 1, 1, 100, 100)],
        declared=declared,
    )
    return root


def _consistent_detection_dataset(tmp_path, *, width=320, height=240):
    root = tmp_path / "data"
    _write_image(root / "B" / "y.jpg", width=width, height=height)
    _write_labelme(root / "B" / "y.json", [_rect("cat", 1, 1, 100, 100)], declared=(width, height))
    return root


# ---------------------------------------------------------------------------
# schema：新配置键 image_size_check
# ---------------------------------------------------------------------------


def test_image_size_check_defaults_to_error(tmp_path):
    _spec_path, spec = _write_spec(tmp_path)
    assert spec.parse.labelme_image_size_check == "error"
    assert ParseConfig().labelme_image_size_check == "error"


@pytest.mark.parametrize("mode", ["error", "warn", "ignore"])
def test_yaml_image_size_check_modes_are_accepted(tmp_path, mode):
    _spec_path, spec = _write_spec(tmp_path, image_size_check=mode)
    assert spec.parse.labelme_image_size_check == mode


def test_invalid_image_size_check_raises_spec_error(tmp_path):
    with pytest.raises(DatasetSpecError, match="image_size_check") as excinfo:
        _write_spec(tmp_path, image_size_check="strict")
    assert "error" in (excinfo.value.hint or "") or "warn" in (excinfo.value.hint or "")


# ---------------------------------------------------------------------------
# 扫描期：error / warn / ignore / 一致 / 缺字段 / 不可读图片
# ---------------------------------------------------------------------------


def test_error_mode_raises_annotation_error_with_declared_and_actual(tmp_path):
    _mismatched_detection_dataset(tmp_path)
    spec_path, spec = _write_spec(tmp_path)

    with pytest.raises(AnnotationError) as excinfo:
        scan_samples(spec)
    message = str(excinfo.value)
    hint = excinfo.value.hint or ""
    assert "尺寸不一致" in message
    assert "x.json" in message
    # JSON 声明 1000×1000 与实际 500×500 都要出现
    assert "1000" in message and "500" in message
    assert "重新" in hint or "修正" in hint
    assert "image_size_check" in hint

    # DVXDataset / 训练入口走同一扫描路径：默认 error 下同样在构造期失败
    from dvisionix.data import DVXDataset

    with pytest.raises(AnnotationError, match="尺寸不一致"):
        DVXDataset(spec)


def test_error_mode_raises_before_missing_json_or_other_errors(tmp_path):
    """错误消息必须带 JSON 文件路径，便于定位是哪个标注需要修。"""
    _mismatched_detection_dataset(tmp_path)
    _spec_path, spec = _write_spec(tmp_path)
    with pytest.raises(AnnotationError) as excinfo:
        scan_samples(spec)
    assert os.path.join("A", "x.json") in str(excinfo.value)
    assert (
        "width" in (excinfo.value.hint or "")
        or "imageWidth" in (excinfo.value.hint or "")
        or "重新" in (excinfo.value.hint or "")
    )


def test_consistent_sizes_pass_in_error_and_warn_modes(tmp_path):
    _consistent_detection_dataset(tmp_path)
    for mode in ("error", "warn"):
        _spec_path, spec = _write_spec(tmp_path, image_size_check=mode)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            refs = scan_samples(spec)
        assert len(refs) == 1
        assert not any("尺寸不一致" in str(item.message) for item in caught)
        assert refs[0].image_size == (240, 320)
        assert refs[0].meta["image_size_mismatch"] is None


def test_warn_mode_records_meta_and_aggregates_warning(tmp_path):
    root = tmp_path / "data"
    # 两个不一致 + 一个一致
    _write_image(root / "A" / "a.jpg", width=500, height=500)
    _write_labelme(root / "A" / "a.json", [_rect("cat", 1, 1, 100, 100)], declared=(1000, 1000))
    _write_image(root / "A" / "b.jpg", width=64, height=32)
    _write_labelme(root / "A" / "b.json", [_rect("cat", 1, 1, 30, 20)], declared=(128, 64))
    _write_image(root / "B" / "c.jpg", width=80, height=60)
    _write_labelme(root / "B" / "c.json", [_rect("cat", 1, 1, 30, 20)], declared=(80, 60))
    _spec_path, spec = _write_spec(tmp_path, image_size_check="warn")

    with pytest.warns(UserWarning, match="尺寸不一致") as record:
        refs = scan_samples(spec)
    messages = [str(item.message) for item in record if "尺寸不一致" in str(item.message)]
    assert len(messages) == 1  # 聚合为一次 warning
    assert "2 个样本" in messages[0]
    assert "a.json" in messages[0] or "A/a.jpg" in messages[0]

    by_rel = {ref.rel_path: ref for ref in refs}
    assert by_rel["A/a.jpg"].meta["image_size_mismatch"] == {
        "declared": [1000, 1000],
        "actual": [500, 500],
    }
    assert by_rel["A/b.jpg"].meta["image_size_mismatch"] == {
        "declared": [64, 128],
        "actual": [32, 64],
    }
    assert by_rel["B/c.jpg"].meta["image_size_mismatch"] is None
    # 兼容语义：warn 模式仍按 JSON 声明尺寸作为 SampleRef.image_size（仅告警+记账）
    assert by_rel["A/a.jpg"].image_size == (1000, 1000)


def test_ignore_mode_skips_check_and_meta(tmp_path):
    _mismatched_detection_dataset(tmp_path)
    _spec_path, spec = _write_spec(tmp_path, image_size_check="ignore")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        refs = scan_samples(spec)
    assert len(refs) == 1
    assert not any("尺寸不一致" in str(item.message) for item in caught)
    assert refs[0].meta["image_size_mismatch"] is None


def test_missing_declared_size_keeps_fallback_semantics(tmp_path):
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg", width=12, height=10)
    _write_labelme(root / "A" / "x.json", [_rect("cat", 1, 1, 4, 4)], declared=None)
    _spec_path, spec = _write_spec(tmp_path)

    with pytest.warns(UserWarning, match="imageWidth/imageHeight"):
        refs = scan_samples(spec)
    assert refs[0].image_size == (10, 12)  # 读图兜底
    assert refs[0].meta["image_size_mismatch"] is None


def test_unreadable_image_with_declared_size_errors_or_warns(tmp_path):
    root = tmp_path / "data"
    (root / "A").mkdir(parents=True, exist_ok=True)
    # 扩展名是 .jpg 但内容不是图片：PIL/cv2 都读不出实际尺寸
    (root / "A" / "x.jpg").write_text("not an image", encoding="utf-8")
    _write_labelme(root / "A" / "x.json", [_rect("cat", 1, 1, 4, 4)], declared=(8, 8))

    _spec_path, error_spec = _write_spec(tmp_path, image_size_check="error")
    with pytest.raises(AnnotationError) as excinfo:
        scan_samples(error_spec)
    assert "无法读取" in str(excinfo.value) or "尺寸" in str(excinfo.value)

    _spec_path, warn_spec = _write_spec(tmp_path, image_size_check="warn")
    with pytest.warns(UserWarning, match="尺寸不一致"):
        refs = scan_samples(warn_spec)
    assert refs[0].meta["image_size_mismatch"] == {"declared": [8, 8], "actual": None}


def test_segmentation_mismatch_is_also_detected(tmp_path):
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg", width=32, height=32)
    _write_labelme(
        root / "A" / "x.json",
        [_polygon("cat", [[1, 1], [20, 1], [20, 20], [1, 20]])],
        declared=(64, 64),
    )
    _spec_path, error_spec = _write_spec(
        tmp_path, data_type="segmentation", classes=("__background__", "cat")
    )
    with pytest.raises(AnnotationError, match="尺寸不一致"):
        scan_samples(error_spec)

    _spec_path, warn_spec = _write_spec(
        tmp_path,
        image_size_check="warn",
        data_type="segmentation",
        classes=("__background__", "cat"),
    )
    with pytest.warns(UserWarning, match="尺寸不一致"):
        refs = scan_samples(warn_spec)
    assert refs[0].meta["image_size_mismatch"] == {"declared": [64, 64], "actual": [32, 32]}


# ---------------------------------------------------------------------------
# check_dataset：统计进 errors、JSON 字段、退出码非 0
# ---------------------------------------------------------------------------


def _run_check(capsys, args):
    from tools import check_dataset

    capsys.readouterr()
    exit_code = check_dataset.main(args)
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def test_check_dataset_reports_mismatch_as_error_and_returns_nonzero(tmp_path, capsys):
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg", width=500, height=500)
    _write_labelme(root / "A" / "x.json", [_rect("cat", 1, 1, 100, 100)], declared=(1000, 1000))
    _write_image(root / "B" / "y.jpg", width=80, height=60)
    _write_labelme(root / "B" / "y.json", [_rect("cat", 1, 1, 30, 20)], declared=(80, 60))
    spec_path, _spec = _write_spec(tmp_path)  # 默认 error

    exit_code, stdout, _stderr = _run_check(
        capsys, ["--spec", spec_path, "--json", "--split-preview"]
    )
    report = json.loads(stdout)

    assert exit_code == 1
    assert report["ok"] is False
    quality = report["quality"]
    assert quality["image_size_mismatch_samples"] == 1
    examples = quality["image_size_mismatch_examples"]
    assert len(examples) == 1
    assert examples[0]["rel_path"] == "A/x.jpg"
    assert examples[0]["declared"] == [1000, 1000]
    assert examples[0]["actual"] == [500, 500]
    assert any("尺寸不一致" in item for item in report["errors"]), report["errors"]
    assert any("A/x.jpg" in item for item in report["errors"])


def test_check_dataset_collects_all_mismatches_even_with_error_mode_spec(tmp_path, capsys):
    """spec 默认 error 时，check_dataset 仍应收集全部不一致（首个样本不中断）。"""
    root = tmp_path / "data"
    for index in range(2):
        _write_image(root / "A" / f"x{index}.jpg", width=500, height=500)
        _write_labelme(
            root / "A" / f"x{index}.json",
            [_rect("cat", 1, 1, 100, 100)],
            declared=(1000, 1000),
        )
    spec_path, _spec = _write_spec(tmp_path)

    exit_code, stdout, _stderr = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)
    assert exit_code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 2
    assert len(report["quality"]["image_size_mismatch_examples"]) == 2


def test_check_dataset_consistent_dataset_passes_with_zero_field(tmp_path, capsys):
    _consistent_detection_dataset(tmp_path)
    spec_path, _spec = _write_spec(tmp_path)

    exit_code, stdout, _stderr = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)
    assert exit_code == 0
    assert report["ok"] is True
    assert report["quality"]["image_size_mismatch_samples"] == 0
    assert report["quality"]["image_size_mismatch_examples"] == []
    assert report["errors"] == []


def test_check_dataset_audits_mismatch_even_when_spec_sets_ignore(tmp_path, capsys):
    """检查工具始终审计尺寸不一致（spec 写 ignore 只影响训练扫描，不影响体检判定）。"""
    _mismatched_detection_dataset(tmp_path)
    spec_path, _spec = _write_spec(tmp_path, image_size_check="ignore")

    exit_code, stdout, _stderr = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)
    assert exit_code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 1
    assert any("尺寸不一致" in item for item in report["errors"])


def test_check_dataset_text_output_mentions_mismatch(tmp_path, capsys):
    _mismatched_detection_dataset(tmp_path)
    spec_path, _spec = _write_spec(tmp_path)

    exit_code, stdout, stderr = _run_check(capsys, ["--spec", spec_path])
    combined = stdout + stderr
    assert exit_code == 1
    assert "尺寸不一致" in combined
    assert "不一致样本" in combined
    assert "结论: 失败" in combined


def test_check_dataset_segmentation_mismatch_counts(tmp_path, capsys):
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg", width=32, height=32)
    _write_labelme(
        root / "A" / "x.json",
        [_polygon("cat", [[1, 1], [20, 1], [20, 20], [1, 20]])],
        declared=(64, 64),
    )
    spec_path, _spec = _write_spec(
        tmp_path, data_type="segmentation", classes=("__background__", "cat")
    )
    exit_code, stdout, _stderr = _run_check(capsys, ["--spec", spec_path, "--json"])
    report = json.loads(stdout)
    assert exit_code == 1
    assert report["quality"]["image_size_mismatch_samples"] == 1
    assert any("尺寸不一致" in item for item in report["errors"])


# ---------------------------------------------------------------------------
# 真实数据只读回归：4 套数据 check_dataset 仍 exit 0 且 0 不一致
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(
    not os.path.isdir(REAL_DATA_ROOT),
    reason="真实数据 /data/lzy/DVisionix/project/data 仅本机存在（TD-029：CI 无 project/data）",
)
def test_real_data_check_dataset_zero_size_mismatch(capsys):
    for name in ("cls", "det", "multicls", "seg"):
        spec_path = os.path.join(REAL_DATA_ROOT, name, "dvx_dataset.yaml")
        assert os.path.isfile(spec_path), spec_path
        exit_code, stdout, stderr = _run_check(
            capsys, ["--spec", spec_path, "--json", "--split-preview"]
        )
        assert exit_code == 0, f"{name}: exit={exit_code}\nstdout={stdout}\nstderr={stderr}"
        report = json.loads(stdout)
        assert report["ok"] is True, f"{name}: errors={report['errors']}"
        if name in ("det", "seg"):
            quality = report["quality"]
            assert quality["image_size_mismatch_samples"] == 0, f"{name}: {quality}"
            assert quality["image_size_mismatch_examples"] == []
