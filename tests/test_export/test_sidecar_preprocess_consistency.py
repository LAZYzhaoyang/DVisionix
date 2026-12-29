# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-045 回归测试：训练/导出/推理共用同一归一化数据源（data.mean/std）。
"""BUG-045 回归测试：训练预处理、导出 sidecar 与推理 ``preprocess`` 统一数据源。

修复前的问题：

- 训练 transforms（``Task.build_transforms`` → ``*Transforms`` 预设）不消费
  ``data.mean/std``，始终写死 ImageNet 均值/标准差；
- ``tools/export.py`` 的 sidecar ``preprocess`` 却直接读 ``data.mean/std``；
- 于是配置自定义归一化时，训练实际用 ImageNet，sidecar 却记录自定义值，部署端
  按 sidecar 预处理必然与训练分布不一致（``BUG-045``）；
- ``export_best_onnx`` 不传 ``normalize``，sidecar 记录 ImageNet，与自定义配置脱节；
- ``PreprocessPipeline.from_task`` 无法按自定义均值/方差构建，推理侧无法复现训练。

修复后（单一事实来源）：

1. ``dvisionix/data/transforms/normalization.py`` 的 ``resolve_normalization`` 是
   ``data.mean/std`` 的唯一解析入口（缺省 → ImageNet）；
2. 8 个内置 Task 的 ``build_transforms(train, image_size, mean=None, std=None)``
   把归一化参数传给实际变换；``tools/train.py::build_data`` 从配置解析并传入；
3. ``tools/export.py`` 与 ``tools/train.py::export_best_onnx`` 从任务实际预设流水线
   提取 ``PreprocessSpec``（``PreprocessPipeline.from_task(...).spec``），不再独立读键；
4. 推理 ``PreprocessPipeline.from_task(..., mean=..., std=...)`` 与
   ``PreprocessPipeline(PreprocessSpec(...))`` 都按同一组均值/方差归一化；
   ``tools/infer.py`` 从配置解析后传入。

本文件锁定：自定义 ``data.mean=[0.1,0.2,0.3]`` / ``std=[0.4,0.5,0.6]`` 时，训练
transforms 的 ``ImageNormalize`` 参数、导出 sidecar 的 ``preprocess``、推理预处理
三者一致；默认配置三者仍为 ImageNet。
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from dvisionix.config import Config
from dvisionix.data.transforms import ImageNormalize
from dvisionix.inference import PreprocessPipeline, PreprocessSpec
from dvisionix.training import (
    ClassificationTask,
    DetectionTask,
    LinearEvalTask,
    MaskFormerTask,
    MultiLabelTask,
    SegmentationTask,
    SimCLRTask,
    build_task,
)
from dvisionix.training.tasks import MultiTaskClassificationTask
from tests.fixtures.isolated_models import IsolatedSimpleCNN
from tools import train as train_tool

try:
    import onnx  # noqa: F401

    HAS_ONNX = True
except ImportError:  # pragma: no cover - 可选依赖
    HAS_ONNX = False

pytestmark = pytest.mark.unit

#: 测试用输入边长 / 类别数（与测试夹具 IsolatedSimpleCNN 对齐）
_IMAGE_SIZE = 32
_NUM_CLASSES = 3

#: 自定义归一化参数（刻意远离 ImageNet）
_CUSTOM_MEAN = (0.1, 0.2, 0.3)
_CUSTOM_STD = (0.4, 0.5, 0.6)
#: ImageNet 默认（与训练/推理预设一致）
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

#: 全部内置任务类（含各自预设 transforms；build_transforms 必须透传 mean/std）
_ALL_TASKS = (
    ClassificationTask,
    MultiLabelTask,
    LinearEvalTask,
    MultiTaskClassificationTask,
    DetectionTask,
    SegmentationTask,
    MaskFormerTask,
    SimCLRTask,
)


def _config_text(mean=None, std=None):
    """构造最小导出/推理配置文本（可选自定义 mean/std）。"""
    lines = [
        "task_type: classification",
        "model:",
        "  type: isolated_simple_cnn",
        f"  num_classes: {_NUM_CLASSES}",
        "data:",
        f"  image_size: {_IMAGE_SIZE}",
    ]
    if mean is not None:
        lines.append(f"  mean: {list(mean)}")
    if std is not None:
        lines.append(f"  std: {list(std)}")
    return "\n".join(lines) + "\n"


def _write_config(tmp_path, *, mean=None, std=None):
    """写出配置并返回路径字符串。"""
    path = tmp_path / "config.yaml"
    path.write_text(_config_text(mean=mean, std=std), encoding="utf-8")
    return str(path)


def _write_checkpoint(tmp_path):
    """保存与最小配置同构的 IsolatedSimpleCNN 纯 state_dict。"""
    path = tmp_path / "model.pt"
    torch.save(IsolatedSimpleCNN(num_classes=_NUM_CLASSES).state_dict(), path)
    return str(path)


def _find_normalization(pipeline):
    """从 transforms 流水线里找到实际归一化参数（返回 (mean, std) 一维数组）。"""
    transforms = getattr(pipeline, "transforms", None)
    candidates = list(transforms) if transforms is not None else [pipeline]
    for transform in candidates:
        if isinstance(transform, ImageNormalize) or (
            hasattr(transform, "mean") and hasattr(transform, "std")
        ):
            mean = np.asarray(transform.mean, dtype=np.float64).reshape(-1)
            std = np.asarray(transform.std, dtype=np.float64).reshape(-1)
            return mean, std
    raise AssertionError(f"流水线中未找到归一化变换：{pipeline!r}")


def _assert_normalization(pipeline, expected_mean, expected_std):
    """断言流水线的归一化参数等于期望值。"""
    mean, std = _find_normalization(pipeline)
    np.testing.assert_allclose(mean, expected_mean, atol=1e-6)
    np.testing.assert_allclose(std, expected_std, atol=1e-6)


def _make_image(seed=0):
    """生成确定性的 uint8 RGB 测试图。"""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8)


def _manual_normalize(image, mean, std):
    """按 ImageNormalize 公式手工计算期望输入（HWC float32）。"""
    scaled = image.astype(np.float32) * (1.0 / 255.0)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (scaled - mean_arr) / std_arr


# ---------------------------------------------------------------------------
# 1. 训练 transforms 消费 data.mean/std
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_cls", _ALL_TASKS, ids=lambda cls: cls.__name__)
def test_task_build_transforms_consumes_configured_normalization(task_cls):
    """8 个内置任务的 build_transforms 必须把 mean/std 透传给实际归一化算子。"""
    for train in (True, False):
        pipeline = task_cls.build_transforms(
            train=train,
            image_size=_IMAGE_SIZE,
            mean=_CUSTOM_MEAN,
            std=_CUSTOM_STD,
        )
        _assert_normalization(pipeline, _CUSTOM_MEAN, _CUSTOM_STD)


def test_task_build_transforms_defaults_to_imagenet():
    """不传 mean/std 时保持历史 ImageNet 行为不变。"""
    for task_cls in _ALL_TASKS:
        pipeline = task_cls.build_transforms(train=False, image_size=_IMAGE_SIZE)
        _assert_normalization(pipeline, _IMAGENET_MEAN, _IMAGENET_STD)


def test_build_data_wires_custom_mean_std_into_train_and_val_transforms(tmp_path):
    """tools/train.py::build_data 必须把 data.mean/std 接入 train/val 变换。"""
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": _NUM_CLASSES},
            "data": {
                "dataset": "synthetic",
                "image_size": _IMAGE_SIZE,
                "num_samples": 4,
                "val_samples": 2,
                "mean": list(_CUSTOM_MEAN),
                "std": list(_CUSTOM_STD),
            },
            "training": {"batch_size": 2, "num_epochs": 1},
        }
    )
    task = build_task({"type": "ClassificationTask", "num_classes": _NUM_CLASSES})

    train_loader, val_loader = train_tool.build_data(cfg, task, work_dir=str(tmp_path))

    for loader in (train_loader, val_loader):
        _assert_normalization(loader.dataset.transforms, _CUSTOM_MEAN, _CUSTOM_STD)

    # 真实取一个 validation batch（shuffle=False，样本顺序确定），确认数值确实按
    # 自定义参数归一化（而非只是对象属性）。
    batch = next(iter(val_loader))
    sample_index = 0
    first_path = val_loader.dataset.samples[sample_index]["image"]
    raw = cv2.cvtColor(cv2.imread(first_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    expected = _manual_normalize(raw, _CUSTOM_MEAN, _CUSTOM_STD).transpose(2, 0, 1)
    np.testing.assert_allclose(batch["image"][sample_index].numpy(), expected, atol=1e-5, rtol=1e-5)


def test_build_data_default_config_keeps_imagenet(tmp_path):
    """未配置 data.mean/std 时 build_data 仍使用 ImageNet（历史行为不变）。"""
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": _NUM_CLASSES},
            "data": {
                "dataset": "synthetic",
                "image_size": _IMAGE_SIZE,
                "num_samples": 4,
                "val_samples": 2,
            },
            "training": {"batch_size": 2, "num_epochs": 1},
        }
    )
    task = build_task({"type": "ClassificationTask", "num_classes": _NUM_CLASSES})

    train_loader, val_loader = train_tool.build_data(cfg, task, work_dir=str(tmp_path))

    for loader in (train_loader, val_loader):
        _assert_normalization(loader.dataset.transforms, _IMAGENET_MEAN, _IMAGENET_STD)


# ---------------------------------------------------------------------------
# 2. 导出 sidecar 从实际 pipeline 解析 preprocess
# ---------------------------------------------------------------------------


def test_export_cli_sidecar_preprocess_matches_custom_mean_std(tmp_path):
    """tools/export.py：sidecar preprocess 必须等于自定义归一化（来自实际 pipeline）。"""
    from tools.export import main as export_main

    config = _write_config(tmp_path, mean=_CUSTOM_MEAN, std=_CUSTOM_STD)
    checkpoint = _write_checkpoint(tmp_path)
    output = str(tmp_path / "exports" / "model.onnx")

    export_main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--output",
            output,
            "--device",
            "cpu",
        ]
    )

    payload = json.loads(Path(f"{output}.json").read_text(encoding="utf-8"))
    preprocess = payload["preprocess"]
    assert tuple(preprocess["mean"]) == pytest.approx(_CUSTOM_MEAN)
    assert tuple(preprocess["std"]) == pytest.approx(_CUSTOM_STD)
    assert preprocess["scale"] == pytest.approx(1.0 / 255.0)
    assert preprocess["image_size"] == _IMAGE_SIZE

    if HAS_ONNX:
        import onnx

        model = onnx.load(output)
        props = {prop.key: prop.value for prop in model.metadata_props}
        assert json.loads(props["normalize_mean"]) == pytest.approx(list(_CUSTOM_MEAN))
        assert json.loads(props["normalize_std"]) == pytest.approx(list(_CUSTOM_STD))
        embedded = json.loads(props["dvisionix_export"])
        assert tuple(embedded["preprocess"]["mean"]) == pytest.approx(_CUSTOM_MEAN)
        assert tuple(embedded["preprocess"]["std"]) == pytest.approx(_CUSTOM_STD)


def test_export_cli_sidecar_preprocess_defaults_to_imagenet(tmp_path):
    """tools/export.py：未配置 mean/std 时 sidecar 仍为 ImageNet（历史行为不变）。"""
    from tools.export import main as export_main

    config = _write_config(tmp_path)
    checkpoint = _write_checkpoint(tmp_path)
    output = str(tmp_path / "model.onnx")

    export_main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--output",
            output,
            "--device",
            "cpu",
        ]
    )

    preprocess = json.loads(Path(f"{output}.json").read_text(encoding="utf-8"))["preprocess"]
    assert tuple(preprocess["mean"]) == pytest.approx(_IMAGENET_MEAN)
    assert tuple(preprocess["std"]) == pytest.approx(_IMAGENET_STD)


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_export_best_onnx_sidecar_preprocess_matches_custom_mean_std(tmp_path):
    """tools/train.py::export_best_onnx：自动导出的 sidecar 也必须用自定义归一化。"""
    from tools import train as train_tool

    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": _NUM_CLASSES, "in_channels": 3},
            "data": {
                "image_size": _IMAGE_SIZE,
                "mean": list(_CUSTOM_MEAN),
                "std": list(_CUSTOM_STD),
            },
        }
    )
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    torch.save(
        {"model_state_dict": IsolatedSimpleCNN(num_classes=_NUM_CLASSES).state_dict()},
        ckpt_dir / "best.pt",
    )

    output = train_tool.export_best_onnx(cfg, str(tmp_path))

    assert output is not None and os.path.exists(output)
    preprocess = json.loads(Path(f"{output}.json").read_text(encoding="utf-8"))["preprocess"]
    assert tuple(preprocess["mean"]) == pytest.approx(_CUSTOM_MEAN)
    assert tuple(preprocess["std"]) == pytest.approx(_CUSTOM_STD)


@pytest.mark.skipif(not HAS_ONNX, reason="onnx 未安装")
def test_export_best_onnx_sidecar_defaults_to_imagenet(tmp_path):
    """export_best_onnx：默认配置的 sidecar 保持 ImageNet（历史行为不变）。"""
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": _NUM_CLASSES, "in_channels": 3},
            "data": {"image_size": _IMAGE_SIZE},
        }
    )
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    torch.save(
        {"model_state_dict": IsolatedSimpleCNN(num_classes=_NUM_CLASSES).state_dict()},
        ckpt_dir / "best.pt",
    )

    output = train_tool.export_best_onnx(cfg, str(tmp_path))

    assert output is not None
    preprocess = json.loads(Path(f"{output}.json").read_text(encoding="utf-8"))["preprocess"]
    assert tuple(preprocess["mean"]) == pytest.approx(_IMAGENET_MEAN)
    assert tuple(preprocess["std"]) == pytest.approx(_IMAGENET_STD)


# ---------------------------------------------------------------------------
# 3. 推理预处理与配置一致
# ---------------------------------------------------------------------------


def test_preprocess_from_task_uses_custom_normalization():
    """PreprocessPipeline.from_task：自定义 mean/std 必须进入实际变换与 spec。"""
    prep = PreprocessPipeline.from_task(
        "classification", _IMAGE_SIZE, mean=_CUSTOM_MEAN, std=_CUSTOM_STD
    )
    assert tuple(prep.spec.mean) == pytest.approx(_CUSTOM_MEAN)
    assert tuple(prep.spec.std) == pytest.approx(_CUSTOM_STD)

    image = _make_image()
    tensor, _meta = prep(image)
    actual = tensor[0].permute(1, 2, 0).numpy()
    expected = _manual_normalize(image, _CUSTOM_MEAN, _CUSTOM_STD)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_preprocess_spec_only_pipeline_matches_spec_normalization():
    """直接传 PreprocessSpec（不传 pipeline）时，实际归一化必须与 spec 一致。"""
    spec = PreprocessSpec(
        task_type="classification",
        image_size=_IMAGE_SIZE,
        mean=_CUSTOM_MEAN,
        std=_CUSTOM_STD,
    )
    prep = PreprocessPipeline(spec)

    image = _make_image(seed=1)
    tensor, _meta = prep(image)
    actual = tensor[0].permute(1, 2, 0).numpy()
    expected = _manual_normalize(image, _CUSTOM_MEAN, _CUSTOM_STD)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_preprocess_from_task_defaults_to_imagenet():
    """未传 mean/std 时推理预处理仍为 ImageNet（历史行为不变）。"""
    prep = PreprocessPipeline.from_task("classification", _IMAGE_SIZE)
    assert tuple(prep.spec.mean) == pytest.approx(_IMAGENET_MEAN)
    assert tuple(prep.spec.std) == pytest.approx(_IMAGENET_STD)

    image = _make_image(seed=2)
    tensor, _meta = prep(image)
    actual = tensor[0].permute(1, 2, 0).numpy()
    expected = _manual_normalize(image, _IMAGENET_MEAN, _IMAGENET_STD)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_infer_cli_uses_configured_normalization(tmp_path):
    """tools/infer.py：CLI 结果必须与「自定义归一化 + 同一权重」的手算结果一致。"""
    from tools.infer import main as infer_main

    config = _write_config(tmp_path, mean=_CUSTOM_MEAN, std=_CUSTOM_STD)
    checkpoint = _write_checkpoint(tmp_path)
    rgb = _make_image(seed=3)
    image_path = tmp_path / "sample.png"
    # cv2 按 BGR 写盘；推理链路 imread（BGR）→ RGB，故写入时反序以保证读回为 rgb。
    assert cv2.imwrite(str(image_path), rgb[..., ::-1])
    output_dir = tmp_path / "outputs"

    infer_main(
        [
            "--config",
            config,
            "--checkpoint",
            checkpoint,
            "--input",
            str(image_path),
            "--output",
            str(output_dir),
            "--device",
            "cpu",
        ]
    )

    payload = json.loads((output_dir / "sample.json").read_text(encoding="utf-8"))
    inference_probs = np.asarray(payload["probs"], dtype=np.float32)

    model = IsolatedSimpleCNN(num_classes=_NUM_CLASSES)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    normalized = _manual_normalize(rgb, _CUSTOM_MEAN, _CUSTOM_STD).transpose(2, 0, 1)
    with torch.no_grad():
        logits = model(torch.from_numpy(normalized).unsqueeze(0))
        expected_probs = torch.softmax(logits[0], dim=0).numpy()

    np.testing.assert_allclose(inference_probs, expected_probs, atol=1e-5)
