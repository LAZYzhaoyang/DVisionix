# -*- coding: utf-8 -*-
"""S2 构包器测试共用辅助：最小检索配置、类表写入与 CLI 子进程调用。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION_CONFIG = str(REPO_ROOT / "configs" / "classification" / "demo_synthetic.yaml")
DETECTION_CONFIG = str(REPO_ROOT / "configs" / "detection" / "demo_synthetic.yaml")
SEGMENTATION_CONFIG = str(REPO_ROOT / "configs" / "segmentation" / "demo_synthetic.yaml")
MULTI_TASK_CONFIG = str(REPO_ROOT / "configs" / "examples" / "dvx_multi_task.yaml")
BUILDER = str(REPO_ROOT / "tools" / "build_model_package.py")

MINIMAL_RETRIEVAL_YAML = textwrap.dedent("""\
    task_type: retrieval
    experiment_name: s2_builder_test
    model:
      type: embedding_model
      backbone:
        type: mobilenetv3_backbone
        in_channels: 3
        features_only: true
        width_mult: 0.125
      pooling:
      - type: select_level
        index: 5
      - type: global_avg_pool
      projection:
        type: linear_projection
        out_features: 8
      normalize:
        type: l2_normalize
      head:
        type: cls_head
      num_classes: 4
    task:
      feature_space: unit_test_embedding_v1
      similarity: cosine
      recall_at:
      - 1
      - 5
    data:
      dataset: dvx
      spec: /tmp/does-not-exist-s2-builder-dvx-dataset.yaml
      image_size: 32
    training:
      num_epochs: 1
      batch_size: 4
      device: cpu
      num_workers: 0
    export:
      entry: embed
    """)


def write_retrieval_config(tmp_path, name="retrieval.yaml", *, text=None):
    path = Path(tmp_path) / name
    path.write_text(MINIMAL_RETRIEVAL_YAML if text is None else text, encoding="utf-8")
    return str(path)


def write_classes(tmp_path, names, name="classes.json"):
    path = Path(tmp_path) / name
    path.write_text(json.dumps({"classes": list(names)}), encoding="utf-8")
    return str(path)


def write_json_payload(tmp_path, payload, name="classes.json"):
    """写入任意严格 JSON 载荷（多任务有序 heads 表、坏类表等）。"""
    path = Path(tmp_path) / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def write_yaml_text(tmp_path, text, name="config.yaml"):
    """在临时目录写一份仅测试期存在的配置（不写入仓库 configs/）。"""
    path = Path(tmp_path) / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def temporary_base_config(tmp_path, base_path, overrides_yaml, name="derived.yaml"):
    """在临时目录生成继承官方配置的配置；显式参数只存在于仓库外的 tmp_path。"""
    text = f'_base_: "{base_path}"\n\n{overrides_yaml}'
    return write_yaml_text(tmp_path, text, name)


def run_builder(args, *, env=None, timeout=900):
    """以无 DVX_RUNTIME_PYTHON 的干净环境运行构包 CLI（除非显式传入）。"""
    environment = os.environ.copy()
    environment.pop("DVX_RUNTIME_PYTHON", None)
    if env:
        environment.update(env)
    return subprocess.run(
        [sys.executable, BUILDER, *map(str, args)],
        cwd=str(REPO_ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def staging_entries(parent):
    """输出父目录中遗留的隐藏 staging（失败清理检查）。"""
    return sorted(name for name in os.listdir(parent) if ".staging-" in name)
