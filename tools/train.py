# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 配置驱动的统一训练入口（CLI 参数解析 + 转发到共享 assembly）。
"""配置驱动的统一训练入口（v0.3.0）。

用法::

    python tools/train.py --config configs/classification/demo_synthetic.yaml
    python tools/train.py --config xxx.yaml --cfg-options training.learning_rate=0.01
    python tools/train.py --config xxx.yaml --resume auto            # 续最近一次任务
    python tools/train.py --config xxx.yaml --work-dir /path/to/run  # 指定工作目录
    torchrun --nproc_per_node=2 tools/train.py --config xxx.yaml --devices 0,1
    python tools/train.py --config xxx.yaml --plugin /path/to/plugin.py  # 显式授权扩展任务

本文件只做 CLI 解析与转发；CLI 与 Python 调用
``dvisionix.assembly.train_from_config`` 走同一共享后端。为兼容既有导入，
旧辅助函数名（``build_data``/``build_task_cfg``/``_TASK_MAPPING`` 等）在此保留。
``--plugin`` 是唯一插件授权入口；配置文件、数据或 checkpoint 不会触发导入。
训练产物（日志 / TensorBoard / 检查点 / 最终配置）全部落在 work_dir（默认在代码库外）。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dvisionix.assembly import (  # noqa: E402
    _MULTI_TASK_CLASSIFICATION,
    _TASK_MAPPING,
    _distributed_world_size,
    _is_rank0_process,
    _synthetic_markers,
    build_task_cfg,
    export_best_onnx,
    parse_devices,
    resolve_pretrained_backbone,
    train_from_config,
    validate_aux_strides,
)
from dvisionix.assembly import (
    build_data as _assembly_build_data,
)
from dvisionix.assembly import (
    build_synthetic_dataset as _assembly_build_synthetic_dataset,
)
from dvisionix.assembly import (
    build_transforms as _assembly_build_transforms,
)
from dvisionix.training import build_task  # noqa: E402,F401  (legacy import compatibility)

#: 兼容既有测试/调用方对 ``tools.train`` 辅助符号的导入（实现已移至共享 assembly）。
__all__ = [
    "_MULTI_TASK_CLASSIFICATION",
    "_TASK_MAPPING",
    "_distributed_world_size",
    "_is_rank0_process",
    "_synthetic_markers",
    "build_data",
    "build_synthetic_dataset",
    "build_task",
    "build_task_cfg",
    "build_transforms",
    "export_best_onnx",
    "main",
    "parse_devices",
    "resolve_pretrained_backbone",
    "train_from_config",
    "validate_aux_strides",
]


def build_transforms(task, image_size, train, mean=None, std=None):
    """兼容旧导入：转发共享 assembly 的任务预设变换解析。"""
    return _assembly_build_transforms(task, image_size, train, mean=mean, std=std)


def build_synthetic_dataset(*args, **kwargs):
    """兼容旧导入：转发共享 assembly 的合成数据构造（保留 monkeypatch 入口）。"""
    return _assembly_build_synthetic_dataset(*args, **kwargs)


def build_data(cfg, task, work_dir=None):
    """兼容旧导入：转发共享 assembly；保留对旧 build_synthetic_dataset 的 monkeypatch。

    测试/旧代码可能在 ``tools.train`` 上替换 ``build_synthetic_dataset``；转发时把
    当前模块符号显式注入共享实现，避免旧调用点在被 import 后失效。
    """
    return _assembly_build_data(
        cfg,
        task,
        work_dir=work_dir,
        _synthetic_builder=build_synthetic_dataset,
        _transforms_builder=build_transforms,
    )


def main():
    """配置驱动训练入口：解析参数 -> 转发共享 ``train_from_config``。"""
    parser = argparse.ArgumentParser(description="DVisionix config-driven training")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument(
        "--cfg-options",
        nargs="*",
        default=[],
        help="override config, e.g. training.learning_rate=0.01",
    )
    parser.add_argument(
        "--resume", default=None, help="resume mode: auto / latest / <checkpoint path>"
    )
    parser.add_argument(
        "--work-dir", default=None, help="explicit work dir (default: ~/dvisionix_runs/<exp>/<ts>)"
    )
    parser.add_argument("--devices", default=None, help="devices for DDP, e.g. '0,1'")
    parser.add_argument("--strategy", default=None, help="auto / ddp / none")
    parser.add_argument("--force", action="store_true", help="force fresh run (ignore resume)")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE_OR_FILE",
        help="explicitly authorize an extension plugin (repeatable; config/data/checkpoint never import)",
    )
    args = parser.parse_args()
    train_from_config(
        args.config,
        plugins=args.plugin,
        cfg_options=args.cfg_options,
        resume=args.resume,
        work_dir=args.work_dir,
        devices=args.devices,
        strategy=args.strategy,
        force=args.force,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
