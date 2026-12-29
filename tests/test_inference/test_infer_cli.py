# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: tools/infer.py 命令行入口测试（P4-B）。
"""``tools/infer.py`` 命令行入口测试。

用测试夹具 ``IsolatedSimpleCNN`` + 纯 state_dict checkpoint + 最小配置，在 tmp 目录中
端到端跑一遍 ``main()``（通过 monkeypatch ``sys.argv`` 注入参数），
验证 JSON / 可视化产物的数量与基本内容。
"""

import json
import os
import sys

import cv2
import numpy as np
import torch

from tests.fixtures.isolated_models import IsolatedSimpleCNN
from tools.infer import main

#: 测试用输入图片边长
_IMAGE_SIZE = 32
#: 测试用类别数
_NUM_CLASSES = 3

#: 最小推理配置：只保留模型结构与预处理尺寸，不依赖仓库内任何数据
_CONFIG_TEXT = """\
task_type: classification
model:
  type: isolated_simple_cnn
  num_classes: 3
data:
  image_size: 32
"""


def _prepare_cli_inputs(tmp_path):
    """在 tmp 目录造 2 张图片、1 个纯 state_dict checkpoint、1 个最小配置。

    Returns:
        (config_path, checkpoint_path, input_dir, output_dir) 四个字符串路径。
    """
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    for index in range(2):
        image = np.random.default_rng(index).integers(
            0, 255, (_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8
        )
        cv2.imwrite(str(input_dir / f"sample_{index}.png"), image)

    checkpoint = tmp_path / "model.pt"
    torch.save(IsolatedSimpleCNN(num_classes=_NUM_CLASSES).state_dict(), checkpoint)

    config = tmp_path / "config.yaml"
    config.write_text(_CONFIG_TEXT, encoding="utf-8")
    return str(config), str(checkpoint), str(input_dir), str(tmp_path / "outputs")


def _run_cli(monkeypatch, config, checkpoint, input_path, output_dir, *extra_args):
    """以给定参数调用 CLI 主函数（main 读 sys.argv）。"""
    argv = [
        "infer.py",
        "--config",
        config,
        "--checkpoint",
        checkpoint,
        "--input",
        input_path,
        "--output",
        output_dir,
        "--device",
        "cpu",
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()


def test_infer_cli_writes_one_json_per_image(tmp_path, monkeypatch):
    """目录输入：每张图片产出 1 个同名 JSON，且内容为分类结果。"""
    config, checkpoint, input_dir, output_dir = _prepare_cli_inputs(tmp_path)

    _run_cli(monkeypatch, config, checkpoint, input_dir, output_dir)

    names = sorted(os.listdir(output_dir))
    assert names == ["sample_0.json", "sample_1.json"]

    with open(os.path.join(output_dir, "sample_0.json"), encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["task_type"] == "classification"
    assert len(payload["probs"]) == _NUM_CLASSES
    assert len(payload["topk"]) == _NUM_CLASSES
    # 分类概率之和为 1，top-k 按概率降序
    assert abs(sum(payload["probs"]) - 1.0) < 1e-5
    assert [score for _idx, score in payload["topk"]] == sorted(
        (score for _idx, score in payload["topk"]), reverse=True
    )


def test_infer_cli_save_vis_writes_jpg(tmp_path, monkeypatch):
    """--save-vis：在 JSON 之外额外为每张图片产出 1 张可视化 JPG。"""
    config, checkpoint, input_dir, output_dir = _prepare_cli_inputs(tmp_path)

    _run_cli(
        monkeypatch,
        config,
        checkpoint,
        input_dir,
        output_dir,
        "--save-vis",
        "--cfg-options",
        "data.image_size=32",
    )

    names = sorted(os.listdir(output_dir))
    assert names == [
        "sample_0.json",
        "sample_0_vis.jpg",
        "sample_1.json",
        "sample_1_vis.jpg",
    ]
    for name in names:
        if name.endswith(".jpg"):
            # cv2.imwrite 成功时文件非空
            assert os.path.getsize(os.path.join(output_dir, name)) > 0


#: MaskFormer full 模式最小配置（dict 输出 + decode，BUG-044 CLI E2E）
_MASKFORMER_CONFIG_TEXT = """\
task_type: segmentation
model:
  type: segmentation_model
  num_classes: 3
  backbone:
    type: sequential_backbone
    features_only: true
    stages:
      - {type: conv_norm_act, in_channels: 3, out_channels: 16, stride: 2}
      - {type: conv_norm_act, in_channels: 16, out_channels: 32, stride: 2}
      - {type: conv_norm_act, in_channels: 32, out_channels: 64, stride: 2}
  head:
    type: maskformer_head
    num_classes: 3
    d_model: 32
    num_queries: 8
    output_mode: full
data:
  image_size: 64
"""

#: MaskFormer 测试图片尺寸（非正方形，便于检查反变换）
_MASKFORMER_IMAGE_HW = (37, 53)


def _prepare_maskformer_cli_inputs(tmp_path):
    """在 tmp 目录造 1 张图、1 个纯 state_dict checkpoint、1 个 MaskFormer full 配置。"""
    import numpy as np
    import torch

    from dvisionix.models import build_model

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    image = np.random.default_rng(0).integers(0, 255, (*_MASKFORMER_IMAGE_HW, 3), dtype=np.uint8)
    cv2.imwrite(str(input_dir / "full.png"), image)

    model = build_model(
        {
            "type": "segmentation_model",
            "num_classes": 3,
            "backbone": {
                "type": "sequential_backbone",
                "features_only": True,
                "stages": [
                    {"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2},
                    {"type": "conv_norm_act", "in_channels": 16, "out_channels": 32, "stride": 2},
                    {"type": "conv_norm_act", "in_channels": 32, "out_channels": 64, "stride": 2},
                ],
            },
            "head": {
                "type": "maskformer_head",
                "num_classes": 3,
                "d_model": 32,
                "num_queries": 8,
                "output_mode": "full",
            },
        }
    )
    checkpoint = tmp_path / "maskformer.pt"
    torch.save(model.state_dict(), checkpoint)

    config = tmp_path / "maskformer.yaml"
    config.write_text(_MASKFORMER_CONFIG_TEXT, encoding="utf-8")
    return str(config), str(checkpoint), str(input_dir), str(tmp_path / "outputs")


def test_infer_cli_maskformer_full_outputs_results(tmp_path, monkeypatch):
    """BUG-044：MaskFormer full（dict 输出）经 ``tools/infer.py`` 产出合法 Results。"""
    config, checkpoint, input_dir, output_dir = _prepare_maskformer_cli_inputs(tmp_path)

    _run_cli(
        monkeypatch,
        config,
        checkpoint,
        input_dir,
        output_dir,
        "--save-vis",
    )

    names = sorted(os.listdir(output_dir))
    assert names == ["full.json", "full_vis.jpg"]
    with open(os.path.join(output_dir, "full.json"), encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["task_type"] == "segmentation"
    assert payload["orig_size"] == list(_MASKFORMER_IMAGE_HW)
    # 语义类别图：原图尺寸的类别索引（非 None、类型为 int 列表）
    assert payload["mask"] is not None
    assert len(payload["mask"]) == _MASKFORMER_IMAGE_HW[0]
    assert len(payload["mask"][0]) == _MASKFORMER_IMAGE_HW[1]
    assert {value for row in payload["mask"] for value in row}.issubset({0, 1, 2})
    # 实例三件套形状一致（允许空预测）
    assert payload["boxes"] is not None and payload["scores"] is not None
    assert payload["labels"] is not None
    assert len(payload["boxes"]) == len(payload["scores"]) == len(payload["labels"])
    if payload["boxes"]:
        height, width = _MASKFORMER_IMAGE_HW
        for box in payload["boxes"]:
            assert 0 <= box[0] <= width - 1 and 0 <= box[2] <= width - 1
            assert 0 <= box[1] <= height - 1 and 0 <= box[3] <= height - 1
    assert os.path.getsize(os.path.join(output_dir, "full_vis.jpg")) > 0
