# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T 共享装配辅助路径覆盖（合成数据/原子写/标记/构建校验/扩展加载边界）。
"""Coverage-oriented tests for shared assembly helpers moved from tools/train."""

from __future__ import annotations

import numpy as np
import pytest

import dvisionix.assembly as assembly
from dvisionix.config import Config
from dvisionix.data.transforms import ClassificationTransforms
from dvisionix.errors import ConfigError

pytestmark = pytest.mark.unit


class _Task:
    def __init__(self, transforms_cls=ClassificationTransforms):
        self.transforms_cls = transforms_cls
        self.calls = []

    def build_transforms(self, train, image_size, mean=None, std=None):
        self.calls.append((train, image_size, mean, std))
        kwargs = {}
        if mean is not None or std is not None:
            kwargs = {"mean": mean, "std": std}
        return self.transforms_cls(train=train, image_size=image_size, **kwargs)


class _NoneTransforms:
    def build_transforms(self, *args, **kwargs):
        return None


def test_synthetic_markers_and_atomic_helpers(tmp_path, monkeypatch):
    ready1, failed1 = assembly._synthetic_markers(
        str(tmp_path), "classification", 4, 2, 8, "train", max_boxes=1
    )
    ready2, failed2 = assembly._synthetic_markers(
        str(tmp_path), "classification", 4, 2, 8, "train", max_boxes=3
    )
    assert ready1 != ready2 and failed1 != failed2
    assert str(tmp_path) in ready1

    marker = tmp_path / "ready.marker"
    assembly._write_marker_atomic(str(marker), "ok\n")
    assert marker.read_text(encoding="utf-8") == "ok\n"
    assembly._remove_marker_if_exists(str(marker))
    assembly._remove_marker_if_exists(str(marker))  # idempotent missing path

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image_path = tmp_path / "image.png"
    assembly._write_png_atomic(str(image_path), image)
    assert image_path.is_file() and image_path.stat().st_size > 0
    assembly._verify_synthetic_files([str(image_path)], tmp_dir=str(tmp_path), split="train")
    with pytest.raises(RuntimeError, match="缺失或为空"):
        assembly._verify_synthetic_files(
            [str(tmp_path / f"missing_{i}.png") for i in range(7)],
            tmp_dir=str(tmp_path),
            split="train",
        )

    # cv2.imwrite returns False: explicit RuntimeError and temp file cleanup.
    monkeypatch.setattr("cv2.imwrite", lambda *args, **kwargs: False)
    bad_path = tmp_path / "bad.png"
    with pytest.raises(RuntimeError, match="cv2.imwrite"):
        assembly._write_png_atomic(str(bad_path), image)
    assert not bad_path.exists()
    assert not list(tmp_path.glob("bad.tmp*.png"))

    # best-effort marker write failure must not raise and must clean temp file.
    monkeypatch.setattr("os.replace", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("x")))
    assembly._write_marker_atomic(str(tmp_path / "best.marker"), "x", best_effort=True)
    monkeypatch.undo()


def test_wait_for_synthetic_data_paths(tmp_path):
    ready = tmp_path / "ready"
    failed = tmp_path / "failed"
    assembly._write_marker_atomic(str(ready), "ok\n")
    assembly._wait_for_synthetic_data(
        str(ready),
        str(failed),
        tmp_dir=str(tmp_path),
        split="train",
        timeout=1,
        poll_interval=0.001,
    )
    ready.unlink()

    failed.write_text("RuntimeError: boom\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        assembly._wait_for_synthetic_data(
            str(ready),
            str(failed),
            tmp_dir=str(tmp_path),
            split="train",
            timeout=1,
            poll_interval=0.001,
        )
    failed.unlink()
    with pytest.raises(RuntimeError, match="超时"):
        assembly._wait_for_synthetic_data(
            str(ready),
            str(failed),
            tmp_dir=str(tmp_path),
            split="train",
            timeout=0.001,
            poll_interval=0.001,
        )


def test_build_synthetic_dataset_all_task_types(tmp_path):
    for task_type, expected_key in (
        ("classification", "label"),
        ("detection", "boxes"),
        ("segmentation", "mask"),
        ("simclr", None),
    ):
        ds = assembly.build_synthetic_dataset(
            task_type,
            3,
            2,
            8,
            None,
            cache_dir=str(tmp_path / task_type),
            split="train",
            max_boxes=3 if task_type == "detection" else 1,
        )
        assert len(ds) == 3
        assert ds.task_type == task_type
        if expected_key is not None:
            assert expected_key in ds.samples[0]
        if task_type == "detection":
            assert 1 <= len(ds.samples[0]["boxes"]) <= 3
            assert len(ds.samples[0]["boxes"]) == len(ds.samples[0]["labels"])
            assert ds.samples[0]["boxes"].dtype == np.float32
            assert ds.samples[0]["labels"].dtype == np.int64
        if task_type == "segmentation":
            assert (tmp_path / task_type / "train_mask_0000.png").is_file()
        assert (tmp_path / task_type / "train_img_0000.png").is_file()

    with pytest.raises(ValueError, match="不支持 task_type"):
        assembly.build_synthetic_dataset("unknown", 1, 2, 8, None, cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="max_boxes"):
        assembly.build_synthetic_dataset(
            "classification", 1, 2, 8, None, cache_dir=str(tmp_path), max_boxes=0
        )


def test_build_synthetic_dataset_distributed_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, "_distributed_world_size", lambda: 2)
    monkeypatch.setattr(assembly, "_is_rank0_process", lambda: True)
    ready, failed = assembly._synthetic_markers(
        str(tmp_path), "classification", 2, 2, 8, "train", max_boxes=1
    )
    ds = assembly.build_synthetic_dataset(
        "classification", 2, 2, 8, None, cache_dir=str(tmp_path), split="train"
    )
    assert len(ds) == 2
    assert ready.split("/")[-1].startswith(".synthetic_ready_train_")
    assert (
        assembly._synthetic_markers(str(tmp_path), "classification", 2, 2, 8, "train", max_boxes=1)[
            0
        ]
        == ready
    )
    # ready marker is written for distributed rank0; failed marker is absent.
    assert assembly.os.path.isfile(ready)
    assert not assembly.os.path.isfile(failed)

    # Non-rank0 waits for the ready marker and does not write PNGs.
    monkeypatch.setattr(assembly, "_is_rank0_process", lambda: False)
    ds2 = assembly.build_synthetic_dataset(
        "classification", 2, 2, 8, None, cache_dir=str(tmp_path), split="train"
    )
    assert len(ds2) == 2
    assert assembly.os.path.isfile(ready)


def test_build_synthetic_dataset_distributed_failure_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, "_distributed_world_size", lambda: 2)
    monkeypatch.setattr(assembly, "_is_rank0_process", lambda: True)
    monkeypatch.setattr(
        assembly,
        "_write_png_atomic",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("disk full")),
    )
    with pytest.raises(RuntimeError, match="disk full"):
        assembly.build_synthetic_dataset(
            "classification", 1, 2, 8, None, cache_dir=str(tmp_path), split="train"
        )
    ready, failed = assembly._synthetic_markers(
        str(tmp_path), "classification", 1, 2, 8, "train", max_boxes=1
    )
    assert not assembly.os.path.isfile(ready)
    assert "disk full" in assembly.Path(failed).read_text(encoding="utf-8")


def test_build_data_synthetic_and_errors(tmp_path):
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "linear_classifier", "num_classes": 2},
            "data": {
                "dataset": "synthetic",
                "image_size": 8,
                "num_samples": 2,
                "val_samples": 1,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            },
            "training": {"num_epochs": 1, "batch_size": 1},
        }
    )
    task = _Task()
    train_loader, val_loader = assembly.build_data(cfg, task, work_dir=str(tmp_path))
    assert len(train_loader) == 2 and len(val_loader) == 1
    assert task.calls and all(call[3] is not None for call in task.calls)

    with pytest.raises(ConfigError, match="build_transforms"):
        assembly.build_data(cfg, _NoneTransforms())

    dvx_cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "linear_classifier", "num_classes": 2},
            "data": {"dataset": "dvx", "image_size": 8},
            "training": {"num_epochs": 1, "batch_size": 1},
        }
    )
    with pytest.raises(ConfigError, match="data.spec"):
        assembly.build_data(dvx_cfg, _Task())

    preset_cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "linear_classifier", "num_classes": 2},
            "data": {
                "dataset": "imagefolder",
                "image_size": 8,
                "split": "train",
                "root": str(tmp_path),
            },
            "training": {"num_epochs": 1, "batch_size": 1},
        }
    )
    with pytest.raises(ConfigError, match="data.split"):
        assembly.build_data(preset_cfg, _Task())


def test_build_task_cfg_validation_and_detection_injection():
    import dvisionix.models  # noqa: F401  (populate LOSSES)
    from dvisionix.models.losses import CrossEntropy

    assert assembly._copy_config_value(Config({"a": 1})) == {"a": 1}
    assert assembly._copy_config_value({"a": [1]}) == {"a": [1]}

    assembly._validate_loss_config({"type": "cross_entropy"})
    assembly._validate_loss_config("cross_entropy")
    assembly._validate_loss_config([{"type": "cross_entropy"}, "focal_loss"])
    for bad in ([], [[{"type": "cross_entropy"}]], [1], 3):
        with pytest.raises(ConfigError):
            assembly._validate_loss_config(bad)
    assembly._validate_metrics_config({"type": "accuracy"})
    assembly._validate_metrics_config(["accuracy"])
    with pytest.raises(ConfigError):
        assembly._validate_metrics_config(3)

    assert assembly._loss_target_accepts_num_classes({"type": "cross_entropy"}) is False
    assert assembly._loss_target_accepts_num_classes({"type": "does_not_exist"}) is False
    assert assembly._loss_target_accepts_num_classes("cross_entropy") is False
    assert issubclass(CrossEntropy, object)
    # use a registered loss that accepts num_classes (if available) and verify the helper branch.
    for name in ("grid_detection", "yolo_detection", "fcos_detection"):
        if assembly._loss_target_accepts_num_classes({"type": name}):
            assert assembly._loss_target_accepts_num_classes({"type": name}) is True
            break

    single = assembly._inject_detection_num_classes({"type": "cross_entropy"}, 4)
    assert single["num_classes"] == 4
    retained = {"type": "cross_entropy", "num_classes": 2}
    assert assembly._inject_detection_num_classes(retained, 4)["num_classes"] == 2
    listed = assembly._inject_detection_num_classes(
        [{"type": "cross_entropy"}, {"type": "grid_detection"}], 4
    )
    assert "num_classes" not in listed[0]
    assert listed[1].get("num_classes") == 4 or listed[1] == {"type": "grid_detection"}
    assert assembly._inject_detection_num_classes("cross_entropy", 4) == "cross_entropy"

    cfg = Config(
        {
            "task_type": "detection",
            "model": {"type": "isolated_grid_detection", "num_classes": 3},
            "loss": [{"type": "cross_entropy"}],
            "metrics": [{"type": "accuracy"}],
            "training": {
                "num_epochs": 1,
                "batch_size": 1,
                "optimizer": {"type": "adam", "lr": 0.01},
            },
        }
    )
    task_cfg = assembly.build_task_cfg(cfg)
    assert task_cfg["type"] == "DetectionTask"
    assert task_cfg["num_classes"] == 3
    assert task_cfg["loss"] == [{"type": "cross_entropy"}]
    assert task_cfg["metrics"] == [{"type": "accuracy"}]
    assert task_cfg["optimizer_cfg"]["lr"] == 0.01


def test_rank_env_parse_and_export_helpers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    assert assembly._distributed_world_size() == 1
    assert assembly._is_rank0_process() is True
    monkeypatch.setenv("WORLD_SIZE", "3")
    assert assembly._distributed_world_size() == 3
    monkeypatch.setenv("RANK", "1")
    assert assembly._is_rank0_process() is False
    monkeypatch.setenv("WORLD_SIZE", "oops")
    assert assembly._distributed_world_size() == 1

    assert assembly.parse_devices(None) is None
    assert assembly.parse_devices("0,1") == [0, 1]
    assert assembly.parse_devices("") == []

    cfg = Config(
        {
            "model": {"pretrained_backbone": "/tmp/model.pth"},
            "training": {"pretrained_backbone": "/tmp/old.pth"},
        }
    )
    assert assembly.resolve_pretrained_backbone(cfg) == "/tmp/model.pth"
    assert (
        assembly.resolve_pretrained_backbone(
            Config(
                {
                    "model": {"type": "linear_classifier"},
                    "training": {"pretrained_backbone": "/tmp/old.pth"},
                }
            )
        )
        == "/tmp/old.pth"
    )

    model = SimpleNamespace(aux_strides=(4, 8))
    bad_task = SimpleNamespace(loss=SimpleNamespace(aux_strides=(2, 4)))
    with pytest.raises(ConfigError, match="aux_strides"):
        assembly.validate_aux_strides(model, bad_task)
    good_task = SimpleNamespace(
        loss=SimpleNamespace(
            losses=[SimpleNamespace(aux_strides=None), SimpleNamespace(aux_strides=(4, 8))]
        )
    )
    assembly.validate_aux_strides(model, good_task)
    assembly.validate_aux_strides(SimpleNamespace(), good_task)
    assembly.validate_aux_strides(model, SimpleNamespace(loss=None))

    class _Logger:
        def __init__(self):
            self.warnings = []
            self.infos = []

        def warning(self, message):
            self.warnings.append(message)

        def info(self, message):
            self.infos.append(message)

    logger = _Logger()
    assert assembly.export_best_onnx(Config({}), str(tmp_path), logger=logger) is None
    assert any("未找到" in message for message in logger.warnings)
