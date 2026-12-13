# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-012 回归测试：labelme 伪标签（pred_score）阈值过滤与 check_dataset 审计。
"""BUG-012 回归测试：labelme 伪标签（``pred_score``）阈值过滤与 ``check_dataset`` 审计。

背景：真实 det 数据 624/1646（37.9%）个 labelme JSON 含自动标注形状（``pred_score``），
修复前解析器完全不读该字段，训练/评估把伪标签当 GT。修复后可配置
``parse.labelme.pred_score_min`` 按置信度整条丢弃低分形状，且默认（None）行为不变。

覆盖：

- 默认不过滤（向后兼容）：所有形状保留，``meta.pseudo_total`` 记账、``pseudo_dropped=0``；
- 矩形/多边形一致过滤；阈值语义 ``score < min`` 丢弃（``score == min`` 保留）；
- 可配置字段名 ``pred_score_field``（默认 ``pred_score``）；
- 过滤对负样本/类别表无副作用；低分形状不参与未知 label / points 校验；
- 非法 schema 值（越界/类型错/空字段名）报 ``DatasetSpecError``；非法数据值报
  ``AnnotationError``；``pred_score: null`` 视为人工标注（保留）；
- ``tools/check_dataset.py`` 报告伪标签比例 / 过滤后保留比例，``--pred-score-min``
  覆盖 spec 配置（不改 spec 文件）。

全部夹具用 ``tmp_path`` + numpy + cv2 现场生成，**不依赖** ``project/data``。
"""

import json

import cv2
import numpy as np
import pytest
import yaml

from dvisionix.data.parsers.labelme import parse_labelme_file
from dvisionix.data.spec.classes import ClassTable
from dvisionix.data.spec.scan import scan_samples
from dvisionix.data.spec.schema import ParseConfig, load_spec
from dvisionix.errors import AnnotationError, DatasetSpecError

pytestmark = pytest.mark.unit

IGNORE_LABELS = ("__ignore__", "__background__")

#: 测试用类别表（顺序即 label id）
DET_CLASSES = ["cat", "dog"]
SEG_CLASSES = ["__background__", "cat", "dog"]


# ---------------------------------------------------------------------------
# 夹具辅助
# ---------------------------------------------------------------------------


def _write_image(path, height=16, width=16):
    """写一张真实可解码的小图（用 imencode 避免非 ASCII 路径写入失败）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(path.suffix.lower(), image)
    assert ok, f"cv2.imencode 失败: {path}"
    path.write_bytes(buffer.tobytes())
    return path


def _shape(label, shape_type, points, score=None, score_field="pred_score"):
    """构造一个 labelme shape 字典；``score`` 为 None 时不写置信度字段。"""
    payload = {"label": label, "shape_type": shape_type, "points": points}
    if score is not None:
        payload[score_field] = score
    return payload


def _rect(label, score=None, score_field="pred_score", x1=1, y1=1, x2=8, y2=8):
    """构造一个两点矩形 shape（labelme 默认导出形式）。"""
    return _shape(
        label,
        "rectangle",
        [[x1, y1], [x2, y2]],
        score=score,
        score_field=score_field,
    )


def _polygon(label, score=None, score_field="pred_score"):
    """构造一个三角形多边形 shape。"""
    return _shape(
        label,
        "polygon",
        [[1, 1], [10, 1], [10, 10]],
        score=score,
        score_field=score_field,
    )


def _write_labelme(path, shapes, height=16, width=16):
    """写一个手写 labelme JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": path.stem + ".jpg",
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def _write_spec(tmp_path, *, data_type="detection", classes=DET_CLASSES, labelme=None):
    """写一份指向 ``<tmp_path>/data`` 的 DVX spec，返回 spec 路径。"""
    root = tmp_path / "data"
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "data_type": data_type,
        "layout": "labelme",
        "root": "data",
        "classes": list(classes),
        "splits": {"mode": "ratio", "ratio": {"train": 0.8, "val": 0.2}, "seed": 42},
    }
    if labelme is not None:
        payload["parse"] = {"labelme": labelme}
    path = tmp_path / "dvx_dataset.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return str(path)


def _det_dataset(tmp_path, shapes, *, labelme=None):
    """构造单样本检测数据集并扫描，返回 ``(ref, spec)``。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg")
    _write_labelme(root / "A" / "x.json", shapes)
    spec = load_spec(_write_spec(tmp_path, labelme=labelme))
    refs = scan_samples(spec)
    assert len(refs) == 1
    return refs[0], spec


def _seg_dataset(tmp_path, shapes, *, labelme=None):
    """构造单样本分割数据集并扫描，返回 ``(ref, spec)``。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg")
    _write_labelme(root / "A" / "x.json", shapes)
    spec = load_spec(
        _write_spec(tmp_path, data_type="segmentation", classes=SEG_CLASSES, labelme=labelme)
    )
    refs = scan_samples(spec)
    assert len(refs) == 1
    return refs[0], spec


# ---------------------------------------------------------------------------
# 默认不过滤（向后兼容）
# ---------------------------------------------------------------------------


def test_default_keeps_all_shapes_and_records_pseudo_counts(tmp_path):
    """默认 ``pred_score_min=None``：所有形状保留，只记账不过滤（修复前也会失败：meta 无计数）。"""
    ref, spec = _det_dataset(
        tmp_path,
        [_rect("cat", score=0.2), _rect("dog", score=0.9), _rect("cat")],
    )

    assert spec.parse.labelme_pred_score_field == "pred_score"
    assert spec.parse.labelme_pred_score_min is None
    assert ref.boxes.shape == (3, 4)
    assert ref.labels.tolist() == [0, 1, 0]
    assert ref.meta["pseudo_total"] == 2
    assert ref.meta["pseudo_dropped"] == 0
    assert ref.meta["shape_count"] == 3


# ---------------------------------------------------------------------------
# 阈值过滤：矩形 / 多边形一致
# ---------------------------------------------------------------------------


def test_threshold_drops_low_score_boxes(tmp_path):
    """带 ``pred_score`` 的矩形：低于阈值整条丢弃，人工框（无字段）始终保留。"""
    ref, _ = _det_dataset(
        tmp_path,
        [_rect("cat", score=0.2), _rect("dog", score=0.9), _rect("cat")],
        labelme={"pred_score_min": 0.5},
    )

    assert ref.boxes.shape == (2, 4)
    assert ref.labels.tolist() == [1, 0]  # 0.9 的 dog + 人工 cat
    assert ref.meta["pseudo_total"] == 2
    assert ref.meta["pseudo_dropped"] == 1
    assert ref.meta["shape_count"] == 2


def test_threshold_drops_low_score_polygons(tmp_path):
    """多边形与矩形一致处理：低于阈值整条丢弃，标签数组同步。"""
    ref, _ = _seg_dataset(
        tmp_path,
        [_polygon("cat", score=0.3), _polygon("dog", score=0.8), _polygon("cat")],
        labelme={"pred_score_min": 0.5},
    )

    assert len(ref.segments) == 2
    assert ref.segment_labels.tolist() == [2, 1]  # dog(2) + 人工 cat(1)
    assert ref.meta["pseudo_total"] == 2
    assert ref.meta["pseudo_dropped"] == 1


def test_threshold_is_inclusive_lower_bound(tmp_path):
    """阈值语义：``score < min`` 丢弃；``score == min`` 保留。"""
    ref, _ = _det_dataset(
        tmp_path,
        [_rect("cat", score=0.5), _rect("dog", score=0.4999)],
        labelme={"pred_score_min": 0.5},
    )

    assert ref.boxes.shape == (1, 4)
    assert ref.labels.tolist() == [0]
    assert ref.meta["pseudo_dropped"] == 1


def test_parse_labelme_file_optional_threshold_kwargs(tmp_path):
    """公开 API ``parse_labelme_file`` 的默认行为不变，新增阈值 kwargs 可选生效。"""
    json_path = tmp_path / "data" / "A" / "x.json"
    _write_labelme(
        json_path,
        [_rect("cat", score=0.2), _rect("dog", score=0.9), _polygon("cat")],
    )
    kwargs = dict(
        class_table=ClassTable(["cat", "dog"]),
        ignore_labels=IGNORE_LABELS,
        allowed_shape_types=("polygon", "rectangle"),
    )

    polygons, polygon_labels, rectangle_labels, _ = parse_labelme_file(str(json_path), **kwargs)
    assert len(polygons) == 1
    assert rectangle_labels == [0, 1]

    polygons, _, rectangle_labels, _ = parse_labelme_file(
        str(json_path), pred_score_min=0.5, **kwargs
    )
    assert len(polygons) == 1
    assert rectangle_labels == [1]


# ---------------------------------------------------------------------------
# 可配置字段名
# ---------------------------------------------------------------------------


def test_pred_score_field_is_configurable(tmp_path):
    """``pred_score_field`` 可指向其它置信度字段名；默认字段名时不读自定义字段。"""
    shapes = [
        _rect("cat", score=0.2, score_field="score"),
        _rect("dog", score=0.9, score_field="score"),
    ]

    ref, _ = _det_dataset(tmp_path, shapes)
    # 默认字段名为 pred_score：自定义 score 字段不参与过滤/统计
    assert ref.boxes.shape == (2, 4)
    assert ref.meta["pseudo_total"] == 0

    ref, spec = _det_dataset(
        tmp_path,
        shapes,
        labelme={"pred_score_field": "score", "pred_score_min": 0.5},
    )
    assert spec.parse.labelme_pred_score_field == "score"
    assert ref.boxes.shape == (1, 4)
    assert ref.labels.tolist() == [1]
    assert ref.meta["pseudo_total"] == 2
    assert ref.meta["pseudo_dropped"] == 1


# ---------------------------------------------------------------------------
# 无副作用：负样本 / 类别表 / 过滤顺序
# ---------------------------------------------------------------------------


def test_all_shapes_dropped_keeps_sample_as_negative(tmp_path):
    """全部形状都是低分伪标签时，样本仍保留为合法负样本（空 boxes），类别表不变。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg")
    _write_labelme(
        root / "A" / "x.json",
        [_rect("cat", score=0.1), _rect("dog", score=0.2)],
    )
    spec = load_spec(_write_spec(tmp_path, labelme={"pred_score_min": 0.5}))
    refs = scan_samples(spec)

    assert spec.class_names() == DET_CLASSES  # 过滤不影响类别表语义
    assert len(refs) == 1
    ref = refs[0]
    assert ref.boxes.shape == (0, 4)
    assert ref.boxes.dtype == np.float32
    assert ref.labels.shape == (0,)
    assert ref.meta["shape_count"] == 0
    assert ref.meta["pseudo_total"] == 2
    assert ref.meta["pseudo_dropped"] == 2


def test_empty_shapes_negative_sample_unaffected_by_filter(tmp_path):
    """``"shapes": []`` 负样本与阈值配置无交互：始终保留。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "empty.jpg")
    _write_labelme(root / "A" / "empty.json", [])
    spec = load_spec(_write_spec(tmp_path, labelme={"pred_score_min": 0.7}))
    refs = scan_samples(spec)

    assert len(refs) == 1
    assert refs[0].boxes.shape == (0, 4)
    assert refs[0].meta["pseudo_total"] == 0


def test_low_score_shape_is_dropped_before_label_and_points_validation(tmp_path):
    """过滤发生在未知 label / points 校验之前：低分伪标签不阻塞扫描，阈值关闭时必须报错。"""
    bad = [
        _rect("fish", score=0.1),  # 未登记类别
        _shape("cat", "rectangle", [[0, 0]], score=0.1),  # 顶点不足
    ]
    ref, _ = _det_dataset(tmp_path, bad, labelme={"pred_score_min": 0.5})
    assert ref.boxes.shape == (0, 4)
    assert ref.meta["pseudo_dropped"] == 2

    with pytest.raises(AnnotationError):
        _det_dataset(tmp_path / "nodef", bad)


# ---------------------------------------------------------------------------
# schema / 数据值校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (-0.1, "pred_score_min"),
        (1.5, "pred_score_min"),
        ("0.5", "pred_score_min"),
        (True, "pred_score_min"),
        ({"x": 1}, "pred_score_min"),
    ],
)
def test_schema_rejects_invalid_pred_score_min(tmp_path, value, message):
    spec_path = _write_spec(tmp_path, labelme={"pred_score_min": value})
    with pytest.raises(DatasetSpecError, match=message):
        load_spec(spec_path)


@pytest.mark.parametrize("value", ["", 123, None])
def test_schema_rejects_invalid_pred_score_field(tmp_path, value):
    spec_path = _write_spec(tmp_path, labelme={"pred_score_field": value})
    with pytest.raises(DatasetSpecError, match="pred_score_field"):
        load_spec(spec_path)


def test_schema_accepts_null_min_as_disabled(tmp_path):
    spec = load_spec(_write_spec(tmp_path, labelme={"pred_score_min": None}))
    assert spec.parse.labelme_pred_score_min is None


@pytest.mark.parametrize(
    ("score", "match"),
    [
        (1.5, r"\[0, 1\]"),
        (-0.2, r"\[0, 1\]"),
        ("0.9", "数值"),
        (float("nan"), "有限"),
    ],
)
def test_invalid_score_value_raises_annotation_error(tmp_path, score, match):
    with pytest.raises(AnnotationError, match=match):
        _det_dataset(tmp_path, [_rect("cat", score=score)])


def test_null_score_is_treated_as_manual_annotation(tmp_path):
    """``pred_score: null`` 视为没有置信度的人工标注：保留且不计入伪标签统计。"""
    ref, _ = _det_dataset(
        tmp_path,
        [_shape("cat", "rectangle", [[1, 1], [8, 8]], score=None) | {"pred_score": None}],
        labelme={"pred_score_min": 0.5},
    )
    assert ref.boxes.shape == (1, 4)
    assert ref.meta["pseudo_total"] == 0


# ---------------------------------------------------------------------------
# check_dataset 审计口径端到端
# ---------------------------------------------------------------------------


def _check_dataset_fixture(tmp_path):
    """构造 2 个检测样本：A 带伪装标签、B 全人工；返回 (spec 路径, B 的图片名)。"""
    root = tmp_path / "data"
    _write_image(root / "A" / "with_score.jpg")
    _write_labelme(
        root / "A" / "with_score.json",
        [_rect("cat", score=0.2), _rect("dog", score=0.9), _rect("cat")],
    )
    _write_image(root / "B" / "manual.jpg")
    _write_labelme(root / "B" / "manual.json", [_rect("cat"), _rect("dog")])
    return _write_spec(tmp_path)


def _run_check(tmp_path, capsys, extra_args=()):
    from tools import check_dataset

    capsys.readouterr()
    exit_code = check_dataset.main(
        ["--spec", _check_dataset_fixture(tmp_path), "--json", *extra_args]
    )
    report = json.loads(capsys.readouterr().out)
    return exit_code, report


def test_check_dataset_reports_pseudo_label_ratio(tmp_path, capsys):
    exit_code, report = _run_check(tmp_path, capsys)

    assert exit_code == 0
    pseudo = report["quality"]["pseudo_labels"]
    assert pseudo["field"] == "pred_score"
    assert pseudo["threshold"] is None
    assert pseudo["samples_total"] == 2
    assert pseudo["samples_with_score"] == 1
    assert pseudo["samples_with_score_ratio"] == 0.5
    assert pseudo["shapes_with_score"] == 2
    assert pseudo["shapes_dropped"] == 0
    assert pseudo["kept_ratio"] == 1.0
    # 默认行为不变：全部框都保留（3 + 2）
    assert report["quality"]["total_boxes"] == 5


def test_check_dataset_pred_score_min_filters_and_reports(tmp_path, capsys):
    exit_code, report = _run_check(tmp_path, capsys, extra_args=("--pred-score-min", "0.5"))

    assert exit_code == 0
    pseudo = report["quality"]["pseudo_labels"]
    assert pseudo["threshold"] == 0.5
    assert pseudo["shapes_with_score"] == 2
    assert pseudo["shapes_dropped"] == 1
    assert pseudo["shapes_kept"] == 1
    assert pseudo["kept_ratio"] == 0.5
    assert pseudo["samples_partially_dropped"] == 1
    assert report["quality"]["total_boxes"] == 4


def test_check_dataset_cli_threshold_overrides_spec(tmp_path, capsys):
    """CLI 阈值覆盖 spec 配置（审计用，不改 spec 文件）。"""
    from tools import check_dataset

    root = tmp_path / "data"
    _write_image(root / "A" / "x.jpg")
    _write_labelme(root / "A" / "x.json", [_rect("cat", score=0.6), _rect("dog", score=0.8)])
    spec_path = _write_spec(tmp_path, labelme={"pred_score_min": 0.9})
    before = (tmp_path / "dvx_dataset.yaml").read_text(encoding="utf-8")

    capsys.readouterr()
    exit_code = check_dataset.main(["--spec", spec_path, "--json", "--pred-score-min", "0.5"])
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert report["quality"]["pseudo_labels"]["threshold"] == 0.5
    # spec 里配的是 0.9（会丢弃两个形状），CLI 0.5 覆盖后两个形状都保留 → 证明覆盖生效
    assert report["quality"]["pseudo_labels"]["shapes_dropped"] == 0
    assert report["quality"]["total_boxes"] == 2
    # 只读：spec 文件内容不变
    assert (tmp_path / "dvx_dataset.yaml").read_text(encoding="utf-8") == before

    capsys.readouterr()
    assert check_dataset.main(["--spec", spec_path, "--json"]) == 0
    without_override = json.loads(capsys.readouterr().out)
    assert without_override["quality"]["pseudo_labels"]["shapes_dropped"] == 2
    assert without_override["quality"]["total_boxes"] == 0


def test_check_dataset_default_text_output_has_pseudo_section(tmp_path, capsys):
    from tools import check_dataset

    capsys.readouterr()
    exit_code = check_dataset.main(["--spec", _check_dataset_fixture(tmp_path)])
    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "伪标签" in stdout
    assert "带 pred_score 的样本: 1/2（50.0%）" in stdout


def test_check_dataset_classification_has_no_pseudo_section(tmp_path, capsys):
    """folder_per_class 数据没有 labelme 标注：不输出伪标签段（默认结构兼容）。"""
    from tools import check_dataset

    root = tmp_path / "data"
    _write_image(root / "cat" / "a.jpg")
    payload = {
        "version": 1,
        "data_type": "classification",
        "layout": "folder_per_class",
        "root": "data",
        "classes": ["cat"],
        "splits": {"mode": "ratio", "ratio": {"train": 0.8, "val": 0.2}, "seed": 42},
    }
    spec_path = tmp_path / "dvx_dataset.yaml"
    spec_path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    capsys.readouterr()
    exit_code = check_dataset.main(["--spec", str(spec_path), "--json"])
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert "pseudo_labels" not in report["quality"]


def test_check_dataset_rejects_out_of_range_cli_threshold(tmp_path, capsys):
    from tools import check_dataset

    with pytest.raises(SystemExit) as excinfo:
        check_dataset.main(["--spec", _write_spec(tmp_path), "--pred-score-min", "1.5"])
    assert excinfo.value.code == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 解析器直接 API 的字段语义（sample 级 meta 是 check_dataset 的数据源）
# ---------------------------------------------------------------------------


def test_parse_config_dataclass_defaults_are_backward_compatible():
    """新字段全部可选且默认等于修复前行为：字段名默认 ``pred_score``、默认不启用阈值。"""
    config = ParseConfig()
    assert config.labelme_pred_score_field == "pred_score"
    assert config.labelme_pred_score_min is None
    # 旧字段默认值不受影响
    assert config.labelme_image_data == "ignore"
    assert config.labelme_shape_types == {"rectangle": "detection", "polygon": "segmentation"}
