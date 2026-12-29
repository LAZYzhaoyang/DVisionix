# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: 配置驱动的推理命令行入口（P4）。
"""配置驱动的推理命令行入口（P4）。

用法::

    python tools/infer.py --config configs/classification/demo_synthetic.yaml \
        --checkpoint best.pt --input imgs/ --output outputs/
    python tools/infer.py --config xxx.yaml --checkpoint best.pt --input a.jpg \
        --output out --task-type classification --device cpu --save-vis
    python tools/infer.py --config xxx.yaml --checkpoint best.pt --input imgs/ \
        --output out --cfg-options data.image_size=64

输入可以是单张图片，也可以是目录（递归收集 ``.jpg/.jpeg/.png/.bmp``，按路径排序）。
目录输入的输出路径镜像输入的相对目录：``output/<相对目录>/<stem>.json``；单文件与
单层目录输入保持 ``output/<stem>.json``（向后兼容）。``--save-vis`` 时额外输出
``<stem>_vis.jpg``；同一相对目录下同名不同扩展名（如 ``x.jpg``/``x.png``）会在写盘前
报 ``ConfigError``，不再静默覆盖（`BUG-047`）。

阈值/后处理参数优先级：显式 CLI（``--score-threshold`` / ``--iou-threshold`` /
``--mask-threshold`` / ``--max-detections``）> 配置 ``task.*`` > 预测器默认值；
``Results`` JSON 由 :class:`~dvisionix.inference.Results` 写盘并带 ``schema_version``。

预处理 / 前向 / 后处理与反变换全部复用 ``dvisionix.inference.predictors``，
本入口只负责装配与落盘。
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from dvisionix.assembly import _resolve_tool_task
from dvisionix.config import Config
from dvisionix.errors import ConfigError, ExtensionError
from dvisionix.extensions import load_plugins
from dvisionix.inference.predictors import build_predictor
from dvisionix.inference.preprocess import PreprocessPipeline, resolve_preprocess_spec_from_config
from dvisionix.models import build_model

#: 支持推理的图片扩展名（小写，含点）
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

#: 各任务预测器接受的后处理/阈值构造参数（与 ``dvisionix.inference.predictors`` 一致）
_PREDICTOR_THRESHOLD_KEYS = {
    "classification": (),
    "detection": ("score_threshold", "iou_threshold", "max_detections"),
    "segmentation": ("score_threshold", "mask_threshold", "max_detections"),
}

#: 预测器参数 -> CLI 选项（仅用于错误提示与优先级说明）
_THRESHOLD_FLAGS = {
    "score_threshold": "--score-threshold",
    "iou_threshold": "--iou-threshold",
    "mask_threshold": "--mask-threshold",
    "max_detections": "--max-detections",
}


def parse_args(argv=None):
    """解析命令行参数。

    Args:
        argv: 参数列表；为 None 时读取 ``sys.argv[1:]``（便于测试注入）。

    Returns:
        argparse.Namespace。
    """
    parser = argparse.ArgumentParser(description="DVisionix config-driven inference")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--checkpoint", required=True, help="model checkpoint path (.pt/.pth)")
    parser.add_argument("--input", required=True, help="image file or directory")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument(
        "--task-type",
        default=None,
        help="task type (default: config's task_type), e.g. classification",
    )
    parser.add_argument("--device", default="auto", help="inference device: auto / cpu / cuda")
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="allow loading a full Trainer checkpoint (torch.load weights_only=False)",
    )
    parser.add_argument(
        "--save-json",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save <stem>.json per image (default: enabled)",
    )
    parser.add_argument("--save-vis", action="store_true", help="save <stem>_vis.jpg per image")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="override score_threshold (priority: CLI > config task.* > predictor default)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="override iou_threshold for detection (CLI > config task.* > predictor default)",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=None,
        help="override mask_threshold for segmentation (CLI > config task.* > predictor default)",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=None,
        help="override max_detections (CLI > config task.* > predictor default)",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="*",
        default=[],
        help="override config, e.g. data.image_size=64",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE_OR_FILE",
        help="explicitly authorize an extension plugin (repeatable; config never imports)",
    )
    return parser.parse_args(argv)


def collect_images(input_path):
    """收集待推理图片路径。

    Args:
        input_path: 单张图片路径，或包含图片的目录（递归扫描）。

    Returns:
        图片路径列表；目录输入按路径排序以保证可复现。

    Raises:
        FileNotFoundError: 路径不存在，或目录中没有任何支持的图片。
    """
    if os.path.isfile(input_path):
        return [input_path]

    if os.path.isdir(input_path):
        images = []
        for root, _dirs, files in os.walk(input_path):
            for name in files:
                if os.path.splitext(name)[1].lower() in _IMAGE_EXTENSIONS:
                    images.append(os.path.join(root, name))
        if not images:
            raise FileNotFoundError(
                f"输入目录中没有找到支持的图片（{', '.join(_IMAGE_EXTENSIONS)}）: {input_path}"
            )
        return sorted(images)

    raise FileNotFoundError(f"输入路径不存在: {input_path}")


def _validate_threshold_param(key, value, source):
    """校验单个阈值/后处理参数，返回规范化后的值（`BUG-047`）。"""
    if key == "max_detections":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(
                f"{source} 必须是正整数，实际为 {value!r}",
                hint="max_detections 表示每张图最多保留的框/实例数，必须为正整数",
            )
        if value < 1:
            raise ConfigError(
                f"{source} 必须 >= 1，实际为 {value}",
                hint="max_detections 至少为 1；若要过滤全部检测请调高 score_threshold",
            )
        return int(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{source} 必须是 [0, 1] 内的数值，实际为 {value!r}",
            hint=f"{key} 是阈值参数（0~1 之间的浮点数）",
        )
    number = float(value)
    if not math.isfinite(number) or not (0.0 <= number <= 1.0):
        raise ConfigError(
            f"{source} 必须在 [0, 1] 内，实际为 {value!r}",
            hint=f"{key} 是阈值参数（0~1 之间的浮点数）",
        )
    return number


def resolve_predictor_thresholds(task_type, task_cfg, cli_values):
    """解析预测器阈值/后处理参数（`BUG-047`）。

    优先级：**显式 CLI > 配置 ``task.*`` > 预测器默认值**（未配置/未传时不下发该键，
    由预测器构造函数默认值生效）。只下发当前任务预测器构造签名接受的键；显式 CLI
    指定了该任务不支持的参数时抛 ``ConfigError``（避免「配了不生效」）。

    Args:
        task_type: 任务类型（classification / detection / segmentation）。
        task_cfg: 配置的 ``task`` 段（dict）；可含 ``score_threshold`` /
            ``iou_threshold`` / ``mask_threshold`` / ``max_detections``。
        cli_values: CLI 显式值映射，键同 ``_THRESHOLD_FLAGS``；``None`` 表示未指定。

    Returns:
        可直接并入 ``build_predictor`` 关键字参数的 dict。

    Raises:
        ConfigError: ``task`` 段非 dict、显式 CLI 参数不被当前任务支持，或取值非法。
    """
    canonical = str(task_type).strip().lower()
    allowed = _PREDICTOR_THRESHOLD_KEYS.get(canonical, ())
    cli_values = cli_values or {}
    if task_cfg is None:
        task_cfg = {}
    if not isinstance(task_cfg, dict):
        raise ConfigError(
            f"配置 task 段必须是 dict，实际为 {type(task_cfg).__name__}",
            hint="task 段声明任务构造参数，例如 task: {score_threshold: 0.5, max_detections: 50}",
        )
    unsupported = [
        key for key in _THRESHOLD_FLAGS if cli_values.get(key) is not None and key not in allowed
    ]
    if canonical in _PREDICTOR_THRESHOLD_KEYS and unsupported:
        raise ConfigError(
            f"任务类型 {task_type!r} 的预测器不支持参数：{', '.join(unsupported)}",
            hint=f"该任务支持的阈值参数：{list(allowed) or '无'}",
        )

    resolved = {}
    for key in allowed:
        cli_value = cli_values.get(key)
        if cli_value is not None:
            value, source = cli_value, f"CLI {_THRESHOLD_FLAGS[key]}"
        elif task_cfg.get(key) is not None:
            value, source = task_cfg[key], f"task.{key}"
        else:
            continue
        resolved[key] = _validate_threshold_param(key, value, source)
    return resolved


def _relative_output_stem(image_path, input_root):
    """计算输出相对路径（不含扩展名）。

    目录输入镜像输入相对目录（``a/x.png`` -> ``a/x``）；单文件输入取文件名（``x``）。
    """
    if input_root is not None:
        relative = os.path.relpath(image_path, input_root)
        return os.path.splitext(relative)[0]
    return os.path.splitext(os.path.basename(image_path))[0]


def plan_output_paths(inputs, input_path, output_dir):
    """为每张输入图规划 ``(image_path, json_path, vis_path)``（`BUG-047`）。

    - 目录输入：输出镜像相对目录（``output/a/x.json``），修复按 stem 平铺互相覆盖；
    - 单文件输入：输出 ``output/<stem>.json``（历史行为不变）；
    - 同一相对目录下同名不同扩展名（如 ``a/x.jpg`` 与 ``a/x.png``）会写到同一路径：
      写盘前抛 ``ConfigError``，不静默覆盖。

    Args:
        inputs: :func:`collect_images` 收集的有序图片路径列表。
        input_path: 用户传入的 ``--input``（单文件或目录）。
        output_dir: 输出目录。

    Returns:
        与 ``inputs`` 等长的 ``(image_path, json_path, vis_path)`` 列表。

    Raises:
        ConfigError: 多个输入会写入同一输出路径（相对目录 + stem 冲突）。
    """
    input_root = input_path if os.path.isdir(input_path) else None
    planned = []
    seen = {}
    for image_path in inputs:
        stem = _relative_output_stem(image_path, input_root)
        normalized = os.path.normpath(stem)
        if normalized in seen:
            raise ConfigError(
                f"输出路径冲突：{seen[normalized]} 与 {image_path} 会写入同一输出 "
                f"{os.path.join(output_dir, normalized + '.json')}",
                hint="同一相对目录下文件名（不含扩展名）相同会互相覆盖；"
                "请重命名文件后重试，或分批输入（可保留相对目录隔离同名图）",
            )
        seen[normalized] = image_path
        planned.append(
            (
                image_path,
                os.path.join(output_dir, f"{stem}.json"),
                os.path.join(output_dir, f"{stem}_vis.jpg"),
            )
        )
    return planned


def build_predictor_from_checkpoint(
    model,
    task_type,
    checkpoint,
    *,
    trusted,
    device,
    image_size,
    class_names,
    data_cfg=None,
    predictor_kwargs=None,
):
    """构建任务预测器并载入 checkpoint 权重。

    先用 ``build_predictor`` 取得任务对应的具体预测器子类（分类/检测/分割），
    再通过其 ``from_checkpoint`` 载入权重 —— 预处理与后处理只依赖预测器实现，
    本入口不重复实现任何前后处理逻辑。

    ``data_cfg`` 中的 ``mean/std`` 经 ``resolve_preprocess_spec_from_config``
    解析后构造预处理流水线（与训练/导出同一数据源，`BUG-045`）；未配置时回退
    ImageNet 默认值（兼容旧模型/旧配置）。

    Args:
        model: 已构建的模型（结构由 ``model.load_state_dict`` 校验）。
        task_type: 任务类型。
        checkpoint: checkpoint 路径。
        trusted: 是否信任 checkpoint（完整 Trainer checkpoint 需要 True）。
        device: 推理设备。
        image_size: 预处理输入边长。
        class_names: 类别名列表；无则为 None。
        data_cfg: 配置的 ``data`` 段（读取 ``mean/std``）；``None`` 时用 ImageNet。
        predictor_kwargs: 额外预测器构造参数（如 ``task`` 段/CLI 解析出的阈值）。

    Returns:
        对应的 ``BasePredictor`` 子类实例。
    """
    kwargs = {
        "device": device,
        "image_size": image_size,
        "class_names": class_names,
        **(predictor_kwargs or {}),
    }
    # 先构造一次以校验任务类型（不支持的 task_type 仍抛 ConfigError，语义不变）。
    predictor = build_predictor(model, task_type, **kwargs)
    spec = resolve_preprocess_spec_from_config(
        task_type,
        data_cfg or {},
        image_size=int(image_size),
        fallback_unknown_task=False,
    )
    if spec is not None:
        kwargs["preprocess"] = PreprocessPipeline(spec)
    return type(predictor).from_checkpoint(
        model,
        checkpoint,
        task_type,
        trusted=trusted,
        **kwargs,
    )


def main(argv=None):
    """推理入口：解析参数 -> 构建模型/预测器 -> 逐图推理 -> JSON/可视化落盘。

    Args:
        argv: 参数列表；为 None 时读取 ``sys.argv[1:]``。

    Raises:
        ConfigError: 配置缺少 ``task_type`` 或 ``model``。
        FileNotFoundError: checkpoint / 输入路径不存在。
    """
    args = parse_args(argv)

    cfg = Config.from_yaml(args.config)
    if args.cfg_options:
        cfg.update_from_cli(args.cfg_options)

    task_type = args.task_type or cfg.get("task_type")
    if not task_type:
        raise ConfigError(
            "配置缺少 task_type，且命令行未提供 --task-type",
            hint="在 YAML 中设置 task_type: classification/detection/segmentation，"
            "或使用 --task-type 指定",
        )
    if "model" not in cfg:
        raise ConfigError(
            "配置缺少 model 段",
            hint="在 YAML 中提供 model: {type: ..., num_classes: ...}，"
            "例如 model: {type: linear_classifier, num_classes: 3, backbone: {...}, head: {...}}",
        )
    if args.plugin:
        load_plugins(args.plugin)
    descriptor = _resolve_tool_task(task_type, tool="infer")
    if descriptor is not None:
        # Capability/action rejection happens BEFORE build_model / checkpoint load.
        if descriptor.actions.predict is None:
            raise ExtensionError(
                f"扩展任务 {descriptor.name!r} 未声明 predict 动作，拒绝推理",
                hint="S1-T 不承诺任意扩展推理；如需推理请实现并显式声明 predict",
            )
        raise ExtensionError(
            f"扩展任务 {descriptor.name!r} 声明了 predict，但 S1-T CLI 尚未提供通用扩展推理执行",
            hint="S1-T 只冻结动作声明与拒绝边界；扩展推理执行不在此范围，内置任务推理保持原样",
        )
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"checkpoint 不存在: {args.checkpoint}")

    data_cfg = cfg.get("data") or {}
    image_size = data_cfg.get("image_size", 224)
    class_names = data_cfg.get("classes")
    # `BUG-047`：阈值优先级 显式 CLI > cfg.task > 预测器默认。
    predictor_kwargs = resolve_predictor_thresholds(
        task_type,
        cfg.get("task") or {},
        {
            "score_threshold": args.score_threshold,
            "iou_threshold": args.iou_threshold,
            "mask_threshold": args.mask_threshold,
            "max_detections": args.max_detections,
        },
    )

    model = build_model(cfg.model.to_dict())
    predictor = build_predictor_from_checkpoint(
        model,
        task_type,
        args.checkpoint,
        trusted=args.trusted,
        device=args.device,
        image_size=image_size,
        class_names=class_names,
        data_cfg=data_cfg,
        predictor_kwargs=predictor_kwargs,
    )

    inputs = collect_images(args.input)
    planned = plan_output_paths(inputs, args.input, args.output)
    os.makedirs(args.output, exist_ok=True)

    start = time.perf_counter()
    for index, (image_path, json_path, vis_path) in enumerate(planned, start=1):
        results = predictor.predict(image_path)
        if args.save_json:
            results.save(json_path)
        if args.save_vis:
            vis_parent = os.path.dirname(vis_path)
            if vis_parent:
                os.makedirs(vis_parent, exist_ok=True)
            vis = results.visualize(
                image=cv2.imread(image_path),
                class_names=class_names,
            )
            cv2.imwrite(vis_path, vis)
        print(f"[{index}/{len(inputs)}] {image_path}")

    elapsed = time.perf_counter() - start
    print(
        f"完成：任务 {task_type}，共处理 {len(inputs)} 张图片，"
        f"耗时 {elapsed:.3f}s，输出目录 {os.path.abspath(args.output)}"
    )


if __name__ == "__main__":
    main()
