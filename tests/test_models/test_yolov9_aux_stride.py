# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-011 回归测试：YOLOv9 PGI 辅助头必须按 aux_stage_index 对应特征的真实 stride 监督。
"""BUG-011 回归测试：YOLOv9 PGI 辅助头按真实特征 stride 监督。

修复前：辅助头作用在 stride 8 特征上，但 ``aux_head.strides`` / ``loss.aux_strides``
写死 ``[4]``，检测器不校验、训练入口也不校验 → PGI 辅助损失位置错位。
修复后：

- 骨干层暴露真实 ``out_strides``（``FeatureBackboneBase`` / ``SequentialBackbone``）；
- ``YOLOv9Detector`` 按真实 stride 注入/校验 ``aux_head.strides``（不一致抛
  ``ConfigError``）并暴露只读 ``aux_strides``；
- ``tools/train.py`` 在装配期校验模型 ``aux_strides`` 与任务损失 ``aux_strides``
  一致（不一致抛 ``ConfigError``）；
- 官方配置 ``configs/detection/yolov9_synthetic.yaml`` 改为真实值 ``[8]``。

反向验证（修复前应失败）：直接运行本文件，断言 ``out_strides`` / ``aux_strides``
存在与取值、两处 ``ConfigError``、以及损失端位置对齐的用例都会失败
（AttributeError / 未抛出 ConfigError / 位置断言不符）。
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.models import SequentialBackbone, build_model
from dvisionix.models.losses import YOLOv9Loss, build_loss

CONFIG_PATH = os.path.join(ROOT, "configs", "detection", "yolov9_synthetic.yaml")

#: 官方配置（yolov9_synthetic.yaml）的 stage 配置：累计 stride 4 -> 8 -> 16 -> 32。
OFFICIAL_STAGES = [
    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 4},
    {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
    [
        {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
        {"type": "eelan_layer", "in_channels": 64, "out_channels": 64, "num_blocks": 2},
    ],
    [
        {"type": "conv_norm_act", "in_channels": 64, "out_channels": 128, "stride": 2},
        {"type": "reversible_block", "channels": 128, "num_layers": 2},
    ],
]

#: 官方配置里 aux_stage_index 指向的特征层真实 stride。
OFFICIAL_AUX_STRIDE = 8


def _official_config():
    return Config.from_yaml(CONFIG_PATH)


def _official_model_cfg():
    return _official_config().model.to_dict()


def _official_model():
    return build_model(_official_model_cfg())


def _official_loss():
    """按官方配置构造损失（训练入口同样会从 model.num_classes 注入类别数）。"""
    cfg = _official_config()
    loss_cfg = cfg.loss.to_dict()
    loss_cfg.setdefault("num_classes", cfg.model.num_classes)
    return build_loss(loss_cfg)


def _synthetic_batch():
    """两张 64x64 图、框坐标在图像像素空间（与真实 stride 对齐的检测损失输入）。"""
    return {
        "boxes": [
            torch.tensor([[8.0, 8.0, 56.0, 56.0]]),
            torch.tensor([[20.0, 24.0, 44.0, 60.0]]),
        ],
        "labels": [torch.tensor([0]), torch.tensor([1])],
    }


# ---------- 骨干 stride 元数据 ----------


def test_sequential_backbone_exposes_real_out_strides():
    """SequentialBackbone 必须按 stage 下采样累乘暴露真实 out_strides。"""
    backbone = SequentialBackbone(OFFICIAL_STAGES, features_only=True)
    assert backbone.out_channels == [16, 32, 64, 128]
    assert backbone.out_strides == [4, 8, 16, 32]

    feats = backbone(torch.zeros(1, 3, 64, 64))
    assert [64 // int(feat.shape[-1]) for feat in feats] == backbone.out_strides


def test_out_strides_follow_out_indices():
    """out_strides 必须与过滤后的 out_indices / out_channels 一一对齐。"""
    backbone = SequentialBackbone(OFFICIAL_STAGES, features_only=True, out_indices=[1, 3])
    assert backbone.out_channels == [32, 128]
    assert backbone.out_strides == [8, 32]
    assert len(backbone(torch.zeros(1, 3, 64, 64))) == 2


def test_backbone_without_metadata_returns_none():
    """无法推导 stride 的骨干（timm/自定义）不得伪造元数据。"""
    timm = pytest.importorskip("timm")  # noqa: F841 - 未安装时跳过（可选依赖）
    from dvisionix.models import TimmBackbone

    backbone = TimmBackbone("resnet18", pretrained=False, features_only=True)
    assert getattr(backbone, "out_strides", None) is None


# ---------- 构建期校验（detector） ----------


def test_official_config_aux_head_uses_real_stride():
    """官方配置：detector 暴露的 aux_strides 必须等于 aux_stage_index 特征的真实 stride。"""
    model = _official_model()
    assert model.backbone.out_strides == [4, 8, 16, 32]
    assert model.aux_stage_index == 1
    assert model.aux_strides == [model.backbone.out_strides[model.aux_stage_index]]
    assert model.aux_strides == [OFFICIAL_AUX_STRIDE]
    # 检测器把真实 stride 注入辅助头，而不是信任配置
    assert model.aux_head.strides == [OFFICIAL_AUX_STRIDE]


def test_aux_head_without_strides_gets_real_stride_injected():
    """aux_head 未显式声明 strides 时，detector 也必须按真实 stride 注入。"""
    cfg = _official_model_cfg()
    cfg["aux_head"] = {"type": "yolo_head", "num_classes": 3}
    model = build_model(cfg)
    assert model.aux_head.strides == [OFFICIAL_AUX_STRIDE]
    assert model.aux_strides == [OFFICIAL_AUX_STRIDE]


def test_aux_head_stride_mismatch_raises_at_build():
    """构建期：aux_head.strides 与真实 stride 不一致必须抛 ConfigError。"""
    cfg = _official_model_cfg()
    cfg["aux_head"] = {**cfg["aux_head"], "strides": [4]}
    with pytest.raises(ConfigError, match="aux_head.strides"):
        build_model(cfg)


def test_aux_stage_index_out_of_range_raises_config_error():
    """构建期：aux_stage_index 越界必须给出 ConfigError（而不是 IndexError）。"""
    cfg = _official_model_cfg()
    cfg["aux_stage_index"] = 9
    with pytest.raises(ConfigError, match="aux_stage_index"):
        build_model(cfg)


# ---------- 装配期校验（tools/train.py） ----------


def test_official_config_loss_and_model_aux_strides_agree():
    """官方配置的 loss.aux_strides 必须与模型真实 aux_stride 一致，装配校验放行。"""
    cfg = _official_config()
    model = build_model(cfg.model.to_dict())
    loss = _official_loss()
    assert loss.aux_strides == model.aux_strides == [OFFICIAL_AUX_STRIDE]

    from dvisionix.training import build_task
    from tools import train as train_tool

    task = build_task(train_tool.build_task_cfg(cfg))
    # 不抛异常即通过
    assert train_tool.validate_aux_strides(model, task) is None


def test_loss_aux_stride_mismatch_raises_at_assembly():
    """装配期：loss.aux_strides 与模型真实 stride 不一致必须抛 ConfigError。"""
    from dvisionix.training import build_task
    from tools import train as train_tool

    cfg = _official_config()
    cfg.update_from_cli(["loss.aux_strides=[4]"])
    model = build_model(cfg.model.to_dict())
    task = build_task(train_tool.build_task_cfg(cfg))

    with pytest.raises(ConfigError, match="aux_strides"):
        train_tool.validate_aux_strides(model, task)


def test_train_entry_rejects_loss_aux_stride_mismatch(tmp_path, monkeypatch):
    """训练入口（tools/train.py main）必须在 trainer.fit 之前拦截错位配置。"""
    from tools import train as train_tool

    work_dir = str(tmp_path / "run")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tools/train.py",
            "--config",
            CONFIG_PATH,
            "--work-dir",
            work_dir,
            "--force",
            "--cfg-options",
            "loss.aux_strides=[4]",
            "training.num_epochs=1",
        ],
    )
    with pytest.raises(ConfigError, match="aux_strides"):
        train_tool.main()
    # 必须在训练开始前失败：没有任何 history.csv 产物
    assert not list((tmp_path / "run").rglob("history.csv"))


# ---------- 损失端位置对齐 ----------


def test_aux_loss_locations_use_real_feature_stride():
    """aux 损失的定位网格必须按真实 stride 覆盖整幅图像（旧 stride=4 只覆盖 [0,32)）。"""
    loss = YOLOv9Loss(num_classes=3, strides=(4, 8, 16, 32), aux_strides=(OFFICIAL_AUX_STRIDE,))
    assert loss.aux_strides == [OFFICIAL_AUX_STRIDE]
    assert loss.aux.strides == [OFFICIAL_AUX_STRIDE]

    device = torch.device("cpu")
    locs = loss.aux._locations(8, 8, OFFICIAL_AUX_STRIDE, device)
    assert locs.shape == (64, 2)
    expected = (torch.arange(8, dtype=torch.float32) + 0.5) * OFFICIAL_AUX_STRIDE
    assert torch.allclose(locs[:, 0].unique(), expected)
    assert torch.allclose(locs[0], torch.tensor([4.0, 4.0]))
    assert torch.allclose(locs[-1], torch.tensor([60.0, 60.0]))

    # 旧配置 [4] 的网格最大中心只有 30，图像右/下 32px 完全错位
    misaligned = loss.aux._locations(8, 8, 4, device)
    assert float(misaligned[:, 0].max()) == 30.0
    assert not torch.allclose(locs, misaligned)


def test_aux_positive_positions_follow_real_stride():
    """受控输入：aux 正样本中心落在 stride-8 网格、且与 GT 框对齐（旧 stride-4 会错位）。"""
    loss = YOLOv9Loss(num_classes=3, strides=(4, 8, 16, 32), aux_strides=(OFFICIAL_AUX_STRIDE,))
    gt = torch.tensor([[8.0, 8.0, 56.0, 56.0]])
    batch = {"boxes": [gt.clone()], "labels": [torch.tensor([0])]}

    # aux 预测：cls 置高；reg 令预测框 == GT（任意中心处的 ltrb 都还原 GT 框）
    aux_h = aux_w = 8
    centers_x = (torch.arange(aux_w, dtype=torch.float32) + 0.5) * OFFICIAL_AUX_STRIDE
    centers_y = (torch.arange(aux_h, dtype=torch.float32) + 0.5) * OFFICIAL_AUX_STRIDE
    cx = centers_x.repeat(aux_h)
    cy = centers_y.repeat_interleave(aux_w)
    ltrb = torch.stack([cx - gt[0, 0], cy - gt[0, 1], gt[0, 2] - cx, gt[0, 3] - cy], dim=0)
    aux_reg = (ltrb / OFFICIAL_AUX_STRIDE).reshape(1, 4, aux_h, aux_w)
    aux_cls = torch.full((1, 3, aux_h, aux_w), 10.0)

    # 主头预测：与官方 strides 对齐的尺寸（64 / stride），内容无关紧要
    main_shapes = [(16, 16), (8, 8), (4, 4), (2, 2)]
    preds = {
        "cls": [torch.zeros(1, 3, h, w) for h, w in main_shapes],
        "reg": [torch.zeros(1, 4, h, w) for h, w in main_shapes],
        "aux_cls": [aux_cls],
        "aux_reg": [aux_reg],
    }

    captured = {}
    original_assign = loss.aux.assigner.assign

    def _spy(pred_boxes, pred_scores, centers, strides, gt_boxes, gt_labels):
        labels_l, bbox_l = original_assign(
            pred_boxes, pred_scores, centers, strides, gt_boxes, gt_labels
        )
        captured.update(strides=list(strides), centers=centers, labels=labels_l, bbox=bbox_l)
        return labels_l, bbox_l

    # 捕获 aux 损失实际传给分配器的中心网格与 strides
    loss.aux.assigner.assign = _spy
    out = loss(preds, batch, image_hw=(64, 64))

    assert captured["strides"] == [OFFICIAL_AUX_STRIDE]
    centers = captured["centers"][0]
    assert centers.shape == (aux_h * aux_w, 2)
    assert torch.allclose(centers[:, 0].unique(), centers_x)
    assert float(centers[:, 0].max()) == 60.0  # stride-4 网格会是 30.0

    pos = captured["labels"][0] > 0
    n_pos = int(pos.sum())
    assert n_pos == 13  # topk=13，GT 框内 stride-8 中心足够多
    idx = pos.nonzero(as_tuple=False).flatten()
    assert torch.allclose(centers[pos, 0], (idx % aux_w).float() * 8 + 4)
    assert torch.allclose(centers[pos, 1], (idx // aux_w).float() * 8 + 4)
    # 正样本中心必须落在 GT 框内，且回归目标是干净 GT
    assert bool(((centers[pos, 0] >= 8) & (centers[pos, 0] <= 56)).all())
    assert bool(((centers[pos, 1] >= 8) & (centers[pos, 1] <= 56)).all())
    assert torch.allclose(captured["bbox"][0][pos], gt.expand(n_pos, 4))

    for key in ("loss", "aux_cls_loss", "aux_reg_loss"):
        assert torch.isfinite(out[key]), key


# ---------- 训练步 ----------


def test_yolov9_training_step_aux_loss_is_finite_and_trains_aux_head():
    """官方配置同款模型：aux 输出尺寸 x 真实 stride == 图像尺寸，loss 有限且辅助头有梯度。"""
    model = _official_model()
    model.train()
    images = torch.randn(2, 3, 64, 64)
    batch = _synthetic_batch()

    preds = model(images)
    assert {"aux_cls", "aux_reg"} <= set(preds)
    aux_h = int(preds["aux_cls"][0].shape[-2])
    assert aux_h * model.aux_strides[0] == 64

    loss_fn = _official_loss()
    assert loss_fn.aux_strides == model.aux_strides == [OFFICIAL_AUX_STRIDE]
    out = loss_fn(preds, batch, image_hw=(64, 64))
    for key in ("loss", "aux_cls_loss", "aux_reg_loss"):
        assert torch.isfinite(out[key]), key

    out["loss"].backward()
    grads = [p.grad for p in model.aux_head.parameters() if p.grad is not None]
    assert grads, "aux head 未收到梯度：辅助分支没有参与损失"
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)
