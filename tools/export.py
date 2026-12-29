# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 配置驱动的模型导出命令行入口（P5）。
"""配置驱动的模型导出命令行入口（P5）。

用法::

    python tools/export.py --config configs/classification/demo_synthetic.yaml \\
        --checkpoint best.pt --output model.onnx
    python tools/export.py --config xxx.yaml --checkpoint best.pt --output model.onnx \\
        --dynamic-batch --verify
    python tools/export.py --config xxx.yaml --checkpoint best.pt --output model.onnx \\
        --format onnx --opset 17 --device cpu --cfg-options data.image_size=32

导出流程：读配置 -> 构建模型 -> 载入 checkpoint -> 按 ``--format`` 取导出器 -> 导出并
落盘 ``<output>.json`` sidecar；``--verify`` 时再用 onnxruntime 与 PyTorch 逐输出比对，
未通过以退出码 1 结束。

``--trusted`` 与推理命令行语义一致：默认 ``torch.load(weights_only=True)``，只允许
张量与基本容器；完整 Trainer checkpoint（含优化器 / RNG 等非张量状态）必须显式加
``--trusted`` 才能反序列化。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from dvisionix.assembly import (
    _is_builtin_retrieval_descriptor,
    _is_embedding_model_config,
    _is_embedding_model_target,
    _resolve_task_descriptor,
    _resolve_tool_task,
)
from dvisionix.config import Config
from dvisionix.data.transforms import resolve_normalization
from dvisionix.errors import CheckpointError, ConfigError, ExtensionError
from dvisionix.export import build_exporter
from dvisionix.extensions import load_plugins
from dvisionix.inference.preprocess import resolve_preprocess_spec_from_config
from dvisionix.models import build_model
from dvisionix.training.checkpoint import strip_wrapper_prefixes

#: 默认导出的 ONNX opset 版本
_DEFAULT_OPSET = 17
#: 配置缺少 ``data.image_size`` 时的默认输入边长（与默认分类配置 32×32 对齐）
_DEFAULT_IMAGE_SIZE = 32


def parse_args(argv=None):
    """解析命令行参数。

    Args:
        argv: 参数列表；为 None 时读取 ``sys.argv[1:]``（便于测试注入）。

    Returns:
        argparse.Namespace。
    """
    parser = argparse.ArgumentParser(description="DVisionix config-driven model export")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--checkpoint", required=True, help="model checkpoint path (.pt/.pth)")
    parser.add_argument("--output", required=True, help="output model path, e.g. model.onnx")
    parser.add_argument("--format", default="onnx", help="export format (default: onnx)")
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="export dynamic batch dimension (default: static batch)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=_DEFAULT_OPSET,
        help=f"ONNX opset version (default: {_DEFAULT_OPSET})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify ONNX outputs against PyTorch (exit code 1 on mismatch)",
    )
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="allow loading a full Trainer checkpoint (torch.load weights_only=False)",
    )
    parser.add_argument("--device", default="cpu", help="export device: cpu / cuda")
    parser.add_argument(
        "--cfg-options",
        nargs="*",
        default=[],
        help="override config, e.g. data.image_size=32",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE_OR_FILE",
        help="explicitly authorize an extension plugin (repeatable; config never imports)",
    )
    return parser.parse_args(argv)


def load_checkpoint(model, checkpoint, *, trusted=False):
    """把 checkpoint 中的模型权重载入 ``model``。

    checkpoint 兼容两种格式：纯 state_dict，或含 ``model_state_dict`` 的完整
    Trainer checkpoint（后者携带非张量状态，只有 ``trusted=True`` 才能反序列化）。
    键上的 DDP / torch.compile 包装前缀会先被 ``strip_wrapper_prefixes`` 剥离。

    Args:
        model: 已按配置构建的模型（``load_state_dict(strict=True)`` 校验结构）。
        checkpoint: checkpoint 路径。
        trusted: **安全开关**。默认 ``False``，即 ``torch.load(weights_only=True)``；
            仅当你确认文件来源可信、且它确实携带非张量状态时才置为 ``True``。

    Returns:
        已剥离包装前缀的 state_dict（便于调用方回溯实际加载的键）。

    Raises:
        CheckpointError: 文件无法反序列化、内容不是 state_dict，或与模型结构不匹配。
    """
    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=not trusted)
    except Exception as exc:
        if trusted:
            raise CheckpointError(
                f"无法加载 checkpoint: {checkpoint}（{type(exc).__name__}: {exc}）",
                hint="确认文件是 torch.save 产物且未损坏；只需权重时建议保存纯 state_dict。",
            ) from exc
        raise CheckpointError(
            f"以安全模式（weights_only=True）加载 checkpoint 失败: {checkpoint}"
            f"（{type(exc).__name__}: {exc}）",
            hint="该文件可能携带非张量状态（完整 Trainer checkpoint 含优化器 / RNG "
            "状态）。确认文件来源可信后请加 --trusted 重新导出。",
        ) from exc

    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise CheckpointError(
            f"checkpoint 内容不是 state_dict: {checkpoint}（实际类型 {type(state).__name__}）",
            hint="checkpoint 应为纯 state_dict，或含 model_state_dict 字段的完整 Trainer "
            "checkpoint（后者需 --trusted）。",
        )

    try:
        state = strip_wrapper_prefixes(state)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise CheckpointError(
            f"checkpoint 与模型结构不匹配: {checkpoint}（{type(exc).__name__}: {exc}）",
            hint="确认 --config 的 model 段与训练时一致（层名 / 类别数 / in_channels）；"
            "若该文件是完整 Trainer checkpoint 且报错来自安全模式，请加 --trusted。",
        ) from exc
    return state


def resolve_export_spec(cfg):
    """从配置解析导出所需的输入形状、归一化元数据与预处理规格。

    ``preprocess`` 从与训练相同的任务预设流水线提取（``data.mean/std`` 经
    ``resolve_normalization`` 解析后传入 ``Task.build_transforms``），不再独立读
    未接线的配置键，保证 sidecar 与训练实际归一化一致（`BUG-045` / ``DR-ART-07``）。
    ``normalize`` 元数据与 ``preprocess`` 同源，避免 metadata 与 sidecar 漂移。

    Args:
        cfg: 完整的 :class:`~dvisionix.config.Config`。

    Returns:
        ``(input_shape, normalize, preprocess)``。``input_shape`` 为不含 batch 的
        ``(C, H, W)``；``normalize`` 为 ``{"mean", "std", "scale"}``；``preprocess``
        为 ``PreprocessSpec``，配置无 ``task_type`` 时为 ``None``。
    """
    model_cfg = cfg.get("model") or {}
    data_cfg = cfg.get("data") or {}
    in_channels = int(model_cfg.get("in_channels", 3))
    image_size = int(data_cfg.get("image_size", _DEFAULT_IMAGE_SIZE))
    input_shape = (in_channels, image_size, image_size)

    preprocess = resolve_preprocess_spec_from_config(
        cfg.get("task_type"),
        data_cfg,
        image_size=image_size,
        fallback_unknown_task=True,
    )
    mean, std = resolve_normalization(data_cfg.get("mean"), data_cfg.get("std"))
    if preprocess is not None:
        normalize = {
            "mean": list(preprocess.mean),
            "std": list(preprocess.std),
            "scale": preprocess.scale,
        }
    else:
        normalize = {"mean": list(mean), "std": list(std), "scale": 1.0 / 255.0}
    return input_shape, normalize, preprocess


def build_input_spec(cfg):
    """从配置提取导出所需的输入形状与归一化元数据（兼容旧调用）。

    Args:
        cfg: 完整的 :class:`~dvisionix.config.Config`。

    Returns:
        ``(input_shape, normalize)``。``input_shape`` 为不含 batch 的 ``(C, H, W)``；
        ``normalize`` 为 ``{"mean", "std", "scale"}`` 形式的归一化元数据。
    """
    input_shape, normalize, _preprocess = resolve_export_spec(cfg)
    return input_shape, normalize


def print_summary(result, sidecar_path, dynamic_batch):
    """打印导出摘要：路径 / 输入输出名 / 预处理规格。

    Args:
        result: 导出器返回的 :class:`~dvisionix.export.ExportResult`。
        sidecar_path: ``result.save`` 落盘的 JSON sidecar 路径。
        dynamic_batch: 是否导出了动态 batch 维度。
    """
    print(f"导出完成: {result.path}")
    print(f"元数据: {sidecar_path}")
    print(f"格式: {result.format}（opset={result.opset}，动态 batch={dynamic_batch}）")
    print(f"输入: {result.input_names} 形状: {result.input_shapes}")
    print(f"输出: {result.output_names}")
    preprocess = result.preprocess
    if preprocess is None:
        print("预处理: 无（配置未提供 task_type / normalize）")
    else:
        print(f"预处理: {json.dumps(preprocess.to_dict(), ensure_ascii=False)}")


def run_verify(exporter, result, *, rtol=None, atol=None):
    """执行 ONNX Runtime 一致性校验并打印逐输出明细。

    Args:
        exporter: 导出器实例。
        result: 导出结果（``ExportResult`` 或路径，由导出器自行接受）。
        rtol / atol: 可选数值容差；None 时沿用导出器默认值。

    Returns:
        是否全部输出在所有样本上通过。
    """
    tolerance = {}
    if rtol is not None:
        tolerance["rtol"] = rtol
    if atol is not None:
        tolerance["atol"] = atol
    report = exporter.verify(result, **tolerance)
    max_diff = report.max_abs_diff
    max_diff_text = "n/a" if max_diff is None else f"{max_diff:.3e}"
    status = "通过" if report.passed else "未通过"
    print(f"一致性校验: {status}，全局 max_abs_diff={max_diff_text}")
    for item in report.outputs:
        item_diff = item.get("max_abs_diff")
        item_diff_text = "n/a" if item_diff is None else f"{item_diff:.3e}"
        print(
            f"  - {item.get('name')}: shape={item.get('shape')} "
            f"max_abs_diff={item_diff_text} passed={item.get('passed')}"
        )
    return report.passed


def _raise_invalid_embedding_export_plan() -> None:
    raise ConfigError(
        "embedding_model 仅允许通过受信 retrieval embed 计划导出："
        "必须使用精确 task_type: retrieval 且 export.entry: embed",
        hint="写出 task_type: retrieval 与 export: {entry: embed}；"
        "缺 task_type、大小写变体（如 'Retrieval'）以及 classification 等其他任务"
        "不得走通用导出。",
    )


def main(argv=None):
    """导出入口：解析参数 -> 构建模型/载入权重 -> 导出 -> 摘要 -> 可选校验。

    Args:
        argv: 参数列表；为 None 时读取 ``sys.argv[1:]``。

    Raises:
        ConfigError: 配置缺少 ``model`` 段，或 ``--format`` 未注册。
        CheckpointError: checkpoint 无法加载或与模型结构不匹配。
    """
    args = parse_args(argv)

    cfg = Config.from_yaml(args.config)
    if args.cfg_options:
        cfg.update_from_cli(args.cfg_options)

    if "model" not in cfg:
        raise ConfigError(
            "配置缺少 model 段",
            hint="在 YAML 中提供 model: {type: ..., num_classes: ...}，"
            "例如 model: {type: linear_classifier, num_classes: 3, backbone: {...}, head: {...}}",
        )
    if args.plugin:
        load_plugins(args.plugin)
    task_type = cfg.get("task_type")
    if _is_embedding_model_config(cfg) and task_type != "retrieval":
        # Authorized external plugins keep their existing rejection path below;
        # everything else must not fall back to the generic ONNX exporter.
        if _resolve_task_descriptor(task_type) is None:
            _raise_invalid_embedding_export_plan()
    descriptor = _resolve_tool_task(task_type, tool="export", allow_missing=True)
    retrieval_task = _is_builtin_retrieval_descriptor(descriptor)
    if descriptor is not None and not retrieval_task:
        # Capability/action rejection happens BEFORE build_model / checkpoint load.
        if descriptor.actions.export is None:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 未声明 export 动作，拒绝导出",
                hint="S1-T 不承诺任意扩展导出；如需导出请实现并显式声明 export",
            )
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 声明了 export，但 S1-T CLI 尚未提供通用扩展导出执行",
            hint="S1-T 只冻结动作声明与拒绝边界；扩展导出执行不在此范围，内置任务导出保持原样",
        )
    if retrieval_task:
        from dvisionix.retrieval.pipeline import _validate_retrieval_export_config

        # Approved built-in embed plan is validated before model/checkpoint IO.
        _validate_retrieval_export_config(cfg)

    model = build_model(cfg.model.to_dict())
    if not retrieval_task and _is_embedding_model_target(type(model)):
        # Defense for callable builders whose config selector could not be
        # resolved statically; still reject before checkpoint IO or artifacts.
        _raise_invalid_embedding_export_plan()
    load_checkpoint(model, args.checkpoint, trusted=args.trusted)

    input_shape, normalize, preprocess = resolve_export_spec(cfg)
    retrieval_extra = None
    if retrieval_task:
        from dvisionix.retrieval.pipeline import _build_retrieval_provenance

        if preprocess is None or not preprocess.extra.get("fingerprint"):
            raise ConfigError(
                "retrieval 导出缺少完整预处理描述符/指纹",
                hint="检查 retrieval 预处理配置与 inference.preprocess 对接",
            )
        provenance = _build_retrieval_provenance(cfg, model, preprocessing=preprocess.extra)
        retrieval_extra = {
            "entry": "embed",
            "feature_space": provenance["feature_space"],
            "embedding_dim": provenance["embedding_dim"],
            "similarity": provenance["similarity"],
            "normalization": provenance["normalization"],
            "model_type": provenance["model_type"],
            "model_id": provenance["model_id"],
            "model_structure_sha256": provenance["model_structure_sha256"],
            "model_weights_sha256": provenance["model_weights_sha256"],
            "model_weights_scope": provenance["model_weights_scope"],
            "preprocessing": provenance["preprocessing"],
            "provenance": provenance,
        }
    exporter = build_exporter(
        args.format,
        model,
        input_shape=input_shape,
        device=args.device,
        task_type=cfg.get("task_type"),
        normalize=normalize,
        preprocess=preprocess,
    )
    export_kwargs = {
        "dynamic_batch": args.dynamic_batch,
        "opset_version": args.opset,
    }
    if retrieval_task:
        export_kwargs.update(
            {
                "input_names": ["image"],
                "output_names": ["embedding"],
                "result_extra": retrieval_extra,
            }
        )
    result = exporter.export(args.output, **export_kwargs)

    sidecar_path = f"{args.output}.json"
    verified = True
    if args.verify:
        verified = run_verify(
            exporter,
            result,
            rtol=1e-4 if retrieval_task else None,
            atol=1e-5 if retrieval_task else None,
        )
    # sidecar 必须在校验之后落盘：``verify`` 会把 ``parity_max_abs_diff`` 回填到
    # ``ExportResult``，先保存会得到 parity=null 的元数据（与导出产物不一致）。
    result.save(sidecar_path)
    print_summary(result, sidecar_path, args.dynamic_batch)
    if not verified:
        sys.exit(1)


if __name__ == "__main__":
    main()
