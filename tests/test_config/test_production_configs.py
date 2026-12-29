# -*- coding: utf-8 -*-
# 用途: S0-B 生产默认/演示配置的模板契约、类数注入、无 timm 与 CPU 离线验证。
"""生产默认与演示配置契约（S0-B）。

锁定：

- 六个路径固定的默认/demo 配置使用内置组件（MobileNetV3 / MiT / sequential+PANet+YOLO），
  不含已退出的 Toy 选择器与旧 ``in_channels``/``width`` 顶层键；
- 三族默认 head **不写死** ``num_classes``，由 ``model.num_classes`` 注入；demo 覆盖与
  显式 ``model.num_classes`` 覆盖都必须实际到达模型/head/前向输出/适用损失；
- 在 ``timm`` 不可用的条件下完成 schema 校验、构建、前向与单步训练（CPU 离线）；
- 验证默认/demo 的类别数与合成数据标签、检测损失键/``strides``、分割输出尺寸一致。
"""

import copy
import os
import sys

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader  # noqa: E402

from dvisionix.config import Config  # noqa: E402
from dvisionix.models import build_model  # noqa: E402
from dvisionix.models.losses import YOLOLoss  # noqa: E402
from dvisionix.training import build_task  # noqa: E402
from tools import train as train_tool  # noqa: E402

pytestmark = pytest.mark.integration

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: (task, kind, 相对路径, 期望模型类型, 期望 backbone, 期望 head, 期望类别数, 期望 loss)
CASES = (
    (
        "classification",
        "default",
        "dvisionix/config/defaults/classification.yaml",
        "linear_classifier",
        "mobilenetv3_backbone",
        "cls_head",
        10,
        "cross_entropy",
    ),
    (
        "classification",
        "demo",
        "configs/classification/demo_synthetic.yaml",
        "linear_classifier",
        "mobilenetv3_backbone",
        "cls_head",
        4,
        "cross_entropy",
    ),
    (
        "detection",
        "default",
        "dvisionix/config/defaults/detection.yaml",
        "yolo",
        "sequential_backbone",
        "yolo_head",
        3,
        "yolo_detection",
    ),
    (
        "detection",
        "demo",
        "configs/detection/demo_synthetic.yaml",
        "yolo",
        "sequential_backbone",
        "yolo_head",
        3,
        "yolo_detection",
    ),
    (
        "segmentation",
        "default",
        "dvisionix/config/defaults/segmentation.yaml",
        "segmentation_model",
        "mit_backbone",
        "segformer_head",
        19,
        "cross_entropy",
    ),
    (
        "segmentation",
        "demo",
        "configs/segmentation/demo_synthetic.yaml",
        "segmentation_model",
        "mit_backbone",
        "segformer_head",
        3,
        "cross_entropy",
    ),
)

CASE_PARAMS = [pytest.param(*case, id=f"{case[0]}-{case[1]}") for case in CASES]

FORBIDDEN_IN_CONFIG = (
    "simple_cnn",
    "simple_segmentation",
    "grid_detection",
    "det_head",
    "timm_backbone",
    "timm_classifier",
)


def _load(rel_path: str) -> Config:
    return Config.from_yaml(os.path.join(ROOT, rel_path))


def _offline_synthetic_cfg(cfg: Config, task: str, kind: str) -> Config:
    """把配置数据源改为离线合成小样本（默认配置原来是公开数据集预设）。"""
    payload = copy.deepcopy(cfg.to_dict())
    data = payload["data"]
    data["dataset"] = "synthetic"
    data["image_size"] = 32 if task == "classification" else 64
    data["num_samples"] = 4
    data["val_samples"] = 2
    if task == "detection":
        data["max_boxes"] = 2
    payload["training"]["batch_size"] = 2
    payload["training"]["num_workers"] = 0
    return Config(payload)


@pytest.mark.parametrize(
    "task,kind,rel_path,model_type,backbone_type,head_type,num_classes,loss_type",
    CASE_PARAMS,
)
def test_production_config_template_contract(
    task, kind, rel_path, model_type, backbone_type, head_type, num_classes, loss_type
):
    """六模板：路径/组件/类数/loss/旧键/无 timm/无 Toy 选择器。"""
    cfg = _load(rel_path)
    assert cfg.task_type == task
    assert cfg.validate_schema(task) == []
    assert cfg.model.type == model_type
    assert cfg.model.backbone.type == backbone_type
    assert cfg.model.head.type == head_type
    assert cfg.model.num_classes == num_classes
    assert cfg.loss.type == loss_type
    # 默认 head 不写死类别数：必须由 model.num_classes 注入
    assert "num_classes" not in cfg.model.head
    # 旧 Toy 模型顶层键与 width 不残留（in_channels 如需要只在 backbone 内）
    assert "in_channels" not in cfg.model
    assert "width" not in cfg.model
    dumped = str(cfg.to_dict())
    for forbidden in FORBIDDEN_IN_CONFIG:
        assert forbidden not in dumped, forbidden


@pytest.mark.parametrize(
    "task,kind,rel_path,model_type,backbone_type,head_type,num_classes,loss_type",
    CASE_PARAMS,
)
def test_production_configs_cpu_offline_step(
    task,
    kind,
    rel_path,
    model_type,
    backbone_type,
    head_type,
    num_classes,
    loss_type,
    tmp_path,
    monkeypatch,
):
    """六模板在 timm 不可用时完成构建、类别一致、合成标签/损失/输出与 CPU 一步训练。"""
    # 可用性门禁：六配置全部使用内置组件，不应触发 timm 导入
    monkeypatch.setitem(sys.modules, "timm", None)

    cfg = _load(rel_path)
    offline_cfg = _offline_synthetic_cfg(cfg, task, kind)
    assert offline_cfg.validate_schema(task) == []

    model = build_model(offline_cfg.model.to_dict())
    task_obj = build_task(train_tool.build_task_cfg(offline_cfg))
    assert model.num_classes == num_classes == offline_cfg.model.num_classes
    assert task_obj.num_classes == num_classes
    assert getattr(model.head, "num_classes", None) == num_classes
    if task == "detection":
        assert isinstance(task_obj.loss, YOLOLoss)
        assert task_obj.loss.num_classes == num_classes
        assert task_obj.loss.strides == [4, 8, 16, 32]

    # 真实合成数据（train/val 分离）与标签范围
    train_loader, _val_loader = train_tool.build_data(
        offline_cfg, task_obj, work_dir=str(tmp_path / kind)
    )
    assert isinstance(train_loader, DataLoader)
    batch = next(iter(train_loader))
    image_size = offline_cfg.data.image_size
    assert tuple(batch["image"].shape[1:]) == (3, image_size, image_size)
    if task == "classification":
        assert int(batch["label"].max()) < num_classes
        assert int(batch["label"].min()) >= 0
    elif task == "detection":
        assert isinstance(batch["boxes"], list) and len(batch["boxes"]) == batch["image"].shape[0]
        assert isinstance(batch["labels"], list)
        for labels in batch["labels"]:
            assert labels.numel() > 0
            assert int(labels.max()) < num_classes and int(labels.min()) >= 0
    else:
        assert tuple(batch["mask"].shape) == (
            batch["image"].shape[0],
            image_size,
            image_size,
        )
        assert int(batch["mask"].max()) < num_classes
        assert int(batch["mask"].min()) >= 0

    # 前向输出尺寸/通道
    model.eval()
    with torch.no_grad():
        outs = model(batch["image"])
    if task == "classification":
        assert tuple(outs.shape) == (batch["image"].shape[0], num_classes)
    elif task == "detection":
        assert isinstance(outs, dict)
        assert all(cls.shape[1] == num_classes for cls in outs["cls"])
        assert all(reg.shape[1] == 4 for reg in outs["reg"])
        assert len(outs["cls"]) == 4
    else:
        assert tuple(outs.shape[:2]) == (batch["image"].shape[0], num_classes)
        assert tuple(outs.shape[2:]) == (image_size, image_size)

    # CPU 单步训练：有限损失/梯度与适用损失键
    model.train()
    step = task_obj.training_step(model, batch, torch.device("cpu"))
    assert torch.isfinite(step["loss"])
    assert step["loss"].requires_grad
    if task == "detection":
        for key in ("cls_loss", "reg_loss", "num_pos"):
            assert key in step
        assert step["loss"].requires_grad


@pytest.mark.parametrize("task", ["classification", "detection", "segmentation"])
def test_explicit_model_num_classes_override_reaches_model_head_output_and_loss(task, monkeypatch):
    """显式覆盖 model.num_classes 必须同步驱动 head 输出与适用损失类别数。"""
    monkeypatch.setitem(sys.modules, "timm", None)
    override = {"classification": 7, "detection": 5, "segmentation": 6}[task]
    image_size = 32 if task == "classification" else 64

    payload = copy.deepcopy(Config.from_default(task).to_dict())
    payload["model"]["num_classes"] = override
    cfg = Config(payload)
    assert cfg.validate_schema(task) == []

    model = build_model(cfg.model.to_dict())
    task_obj = build_task(train_tool.build_task_cfg(cfg))
    assert model.num_classes == override
    assert getattr(model.head, "num_classes", None) == override
    assert task_obj.num_classes == override
    if task == "detection":
        assert isinstance(task_obj.loss, YOLOLoss)
        assert task_obj.loss.num_classes == override
        assert task_obj.loss.strides == [4, 8, 16, 32]

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, image_size, image_size))
    if task == "classification":
        assert tuple(out.shape) == (1, override)
    elif task == "detection":
        assert all(cls.shape[1] == override for cls in out["cls"])
        assert all(reg.shape[1] == 4 for reg in out["reg"])
    else:
        assert tuple(out.shape[:2]) == (1, override)
        assert tuple(out.shape[2:]) == (image_size, image_size)
