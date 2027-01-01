#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""S2 源码侧构包器：从配置 + 新权重生成只读目录模型包 v1。

用法::

    export DVX_RUNTIME_PYTHON=/path/to/clean-runtime-venv/bin/python
    python tools/build_model_package.py \\
        --config configs/classification/demo_synthetic.yaml \\
        --checkpoint /path/to/pure_state_dict.pt \\
        --classes /path/to/classes.json \\
        --output /path/to/new-package-dir

构包流程：配置/路线/能力与类表校验 -> 读取纯权重（默认 ``weights_only=True``；完整
Trainer checkpoint 必须显式 ``--trusted``）-> 从实际模型重算结构/内容摘要 -> 用既有
``ONNXExporter`` 导出 trace/opset 17/动态 batch 图 -> 构建侧硬检查并去除/相对化本机
路径 -> 生成新合成图样例的 PT 黄金参考 -> 写资源/样例/清单/校验和 -> 用
``DVX_RUNTIME_PYTHON`` 绑定的干净运行环境执行 ``dvx_runtime verify`` -> 用
``renameat2(RENAME_NOREPLACE)`` 一次性发布。每一步失败都不产生正式包、不覆盖已有
输出、不写 sidecar，也不修改旧导出/推理/Results/CLI 行为。

环境绑定：认包器只认环境变量 ``DVX_RUNTIME_PYTHON``（绝对路径），且探测其指向干净
运行 venv（已安装同版本 ``dvx-runtime`` wheel、无 torch/torchvision/dvisionix/onnx/PIL、
无 GUI OpenCV）；不回落解释器/源码路径，也不增加公共 CLI 参数。验证失败即构包失败。

退出码：成功 0（stdout 一行 JSON 摘要）；参数错误（argparse）2；构包/验证/发布失败 1
（诊断仅写 stderr，stdout 为空）。本工具不实现训练/推理算法，不下载数据或权重。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import sys
import tempfile
import traceback
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools._s2_package import BuildError, export_plan, golden_pt, profiles, writer
from tools._s2_package.profiles import RouteProfile, require_implemented, route_for
from tools._s2_package.writer import (
    GRAPH_REL_PATH,
    MODEL_WEIGHTS_SCOPE,
    resolve_runtime_python,
    run_runtime_verify,
)


def parse_args(argv: Any = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_model_package.py",
        description=(
            "Build a read-only DVisionix model package v1 from a config and newly "
            "initialized/loaded weights (five approved routes: classification, detection, "
            "segmentation, multi_task_classification, retrieval)."
        ),
    )
    parser.add_argument(
        "--config", required=True, help="YAML config (approved representative route)"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="pure state_dict .pt/.pth (or --trusted full checkpoint)",
    )
    parser.add_argument(
        "--output", required=True, help="new package directory (must not exist; parent must exist)"
    )
    parser.add_argument(
        "--classes",
        default=None,
        help=(
            "classes JSON (required for classification/detection/segmentation and ordered "
            "heads JSON for multi_task_classification; forbidden for retrieval)"
        ),
    )
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="explicitly allow deserializing a full Trainer checkpoint (default: pure tensor state_dict only)",
    )
    return parser.parse_args(argv)


def _resolve_runtime_python(expected_version: str) -> str:
    """构包器对受控运行解释器的引用点（单测可注入替身；真实实现只认唯一环境变量）。"""
    return resolve_runtime_python(expected_version)


def _run_runtime_verify(runtime_python: str, package_dir: str, expected_case_count: int) -> dict:
    """构包器对运行端验证的引用点（单测可注入替身；真实闭环必须执行干净解释器）。"""
    return run_runtime_verify(runtime_python, package_dir, expected_case_count)


def _validate_output_argument(raw_output: str) -> str:
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise BuildError(
            "--output must be a non-empty path to a new directory",
            stage="args",
            field="--output",
            expected="new directory path",
            actual=raw_output,
        )
    output = os.path.abspath(raw_output)
    parent = os.path.dirname(output)
    if not os.path.isdir(parent):
        raise BuildError(
            "output parent directory does not exist",
            stage="output",
            field="--output",
            expected="existing parent directory",
            actual=parent,
            hint="create the parent directory first; the builder never creates it",
        )
    if os.path.lexists(output):
        raise BuildError(
            "refusing to overwrite an existing output path",
            stage="output",
            field="--output",
            expected="path that does not exist",
            actual=output,
            hint="the builder never deletes, merges or overwrites an existing output",
        )
    return output


def _set_offline_environment() -> None:
    """构建/导出过程禁止隐式下载（配置层的 pretrained/download 已在 route 检查拒绝）。"""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _model_provenance(model: Any) -> dict[str, Any]:
    from dvisionix.retrieval.pipeline import _model_weight_provenance

    try:
        provenance = _model_weight_provenance(model)
    except Exception as exc:
        raise BuildError(
            "failed to compute the conservative model structure/weight digests",
            stage="provenance",
            actual=f"{type(exc).__name__}: {exc}",
            hint="the approved routes require tensor-only parameters/buffers; no files are hashed as weights",
        ) from exc
    if not isinstance(provenance, dict):
        raise BuildError(
            "model provenance helper did not return an object",
            stage="provenance",
            actual=type(provenance).__name__,
        )
    return provenance


def _load_classes_or_none(
    args: argparse.Namespace, profile: RouteProfile, cfg: Any, class_count: int
):
    if profile.classes_mode == "forbidden":
        if args.classes is not None:
            raise BuildError(
                "--classes is forbidden for retrieval packages",
                stage="args",
                field="--classes",
                expected="omitted",
                actual=args.classes,
            )
        return None, None
    if profile.classes_mode != "required":
        raise BuildError(
            "unsupported classes mode for the approved route",
            stage="classes",
            field="--classes",
            expected=["required", "forbidden"],
            actual=profile.classes_mode,
        )
    payload = profiles.load_classes(args.classes, profile=profile, cfg=cfg, class_count=class_count)
    if profile.task_type == "multi_task_classification":
        # 多任务没有单表：头名/每头类表由 classes 文件与 model.heads 顺序交叉校验。
        return payload, None
    return payload, payload["classes"]


def _multi_task_tables(
    cfg: Any, classes_payload: Any
) -> tuple[list[tuple[str, int]], list[tuple[str, list[str]]]]:
    """返回 ``(model_heads, [(name, classes), ...])``；顺序/数量与配置逐项交叉核对。"""
    model_heads = profiles.multi_task_heads(cfg)
    if not isinstance(classes_payload, dict) or set(classes_payload) != {"heads"}:
        raise BuildError(
            "multi-task packages require an ordered heads classes payload",
            stage="classes",
            field="--classes",
            expected={"heads": [{"name": "...", "classes": ["..."]}]},
            actual=classes_payload,
        )
    payload_heads = classes_payload.get("heads")
    if not isinstance(payload_heads, list) or len(payload_heads) != len(model_heads):
        raise BuildError(
            "multi-task classes heads must match model.heads one-to-one",
            stage="classes",
            field="--classes",
            expected=[name for name, _ in model_heads],
            actual=(
                [item.get("name") for item in payload_heads if isinstance(item, dict)]
                if isinstance(payload_heads, list)
                else payload_heads
            ),
        )
    tables: list[tuple[str, list[str]]] = []
    for (name, count), item in zip(model_heads, payload_heads):
        if (
            not isinstance(item, dict)
            or item.get("name") != name
            or not isinstance(item.get("classes"), list)
            or len(item["classes"]) != count
        ):
            raise BuildError(
                "multi-task classes heads must follow model.heads order and class counts",
                stage="classes",
                field="--classes",
                expected={"name": name, "class_count": count},
                actual=item,
            )
        tables.append((name, list(item["classes"])))
    return model_heads, tables


def _validate_classes_against_layout(
    task_type: str,
    layout: list[dict[str, Any]],
    classes: list[str] | None,
    tables: list[tuple[str, list[str]]] | None,
) -> None:
    """类表长度/头名必须与已声明输出布局逐项一致（图生成后再次硬核对）。"""
    if task_type == "retrieval":
        return
    if task_type == "multi_task_classification":
        if not tables:
            raise BuildError(
                "multi-task package is missing its ordered head class tables",
                stage="classes",
                field="resources/classes.json",
                expected="ordered heads",
                actual=tables,
            )
        by_name = {spec["name"]: spec for spec in layout}
        if [name for name, _ in tables] != [spec["name"] for spec in layout]:
            raise BuildError(
                "multi-task head order differs from the declared outputs",
                stage="classes",
                field="resources/classes.json",
                expected=[spec["name"] for spec in layout],
                actual=[name for name, _ in tables],
            )
        for name, names in tables:
            expected = int(by_name[name]["shape_suffix"][0])
            if len(names) != expected:
                raise BuildError(
                    "multi-task head class count does not match the output dimension",
                    stage="classes",
                    field=f"resources/classes.json.heads.{name}",
                    expected=expected,
                    actual=len(names),
                )
        return
    if classes is None:
        raise BuildError(
            "this route requires a class table",
            stage="classes",
            field="--classes",
            expected="classes table",
            actual=None,
        )
    if task_type == "detection":
        expected = next(
            (
                int(spec["shape_suffix"][0])
                for spec in layout
                if spec["name"] == writer.DETECTION_CLS_FORMAT.format(level=0)
            ),
            None,
        )
    else:
        expected = int(layout[0]["shape_suffix"][0])
    if expected is None or len(classes) != expected:
        raise BuildError(
            "classes table length must equal the declared class dimension",
            stage="classes",
            field="--classes",
            expected=expected,
            actual=len(classes),
        )


@contextlib.contextmanager
def _build_stdout_is_stderr():
    """构包期间把库日志/打印统一改道 stderr。

    成功时 stdout 只留给 ``main`` 的一行 JSON 摘要，失败时 stdout 必须为空；导出器
    等库会通过 ``get_logger`` 向 stdout 写 INFO 日志，因此这里同时改道当前绑定到
    stdout 的日志 handler 与 ``sys.stdout``。
    """
    original_stdout = sys.stdout
    moved = []
    loggers = [logging.getLogger()] + [
        logger
        for logger in logging.Logger.manager.loggerDict.values()
        if isinstance(logger, logging.Logger)
    ]
    for logger in loggers:
        for handler in list(logger.handlers):
            if (
                isinstance(handler, logging.StreamHandler)
                and getattr(handler, "stream", None) is original_stdout
            ):
                handler.stream = sys.stderr
                moved.append(handler)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        for handler in moved:
            handler.stream = original_stdout


def build_package(args: argparse.Namespace) -> dict[str, Any]:
    """执行完整构包链；返回成功摘要（stdout 由 ``main`` 打印）。"""
    with _build_stdout_is_stderr():
        return _build_package_impl(args)


def _build_package_impl(args: argparse.Namespace) -> dict[str, Any]:
    output = _validate_output_argument(args.output)

    cfg = profiles.load_config(args.config)
    profile, class_count = route_for(cfg)
    require_implemented(profile)
    classes_payload, classes = _load_classes_or_none(args, profile, cfg, class_count)

    runtime_version = profiles.read_runtime_version()
    distributions = profiles.runtime_distributions()
    # 受控干净解释器绑定：缺失/不可用直接失败（不跳过 verify，不回落其他解释器）。
    runtime_python = _resolve_runtime_python(runtime_version)

    input_shape, normalize, preprocess, image_size = export_plan.validate_capabilities(cfg, profile)
    if list(input_shape) != [3, image_size, image_size]:
        raise BuildError(
            "resolved input shape is not (3, S, S)",
            stage="capabilities",
            field="model",
            expected=[3, image_size, image_size],
            actual=list(input_shape),
        )
    _set_offline_environment()
    model = export_plan.build_route_model(cfg, profile)
    weight_source = export_plan.load_weights(model, args.checkpoint, trusted=args.trusted)

    model_prov = _model_provenance(model)
    model_type = model_prov.get("model_type")
    structure_sha = model_prov.get("model_structure_sha256")
    weights_sha = model_prov.get("model_weights_sha256")
    weights_scope = model_prov.get("model_weights_scope")
    if (
        not isinstance(model_type, str)
        or not model_type
        or not isinstance(structure_sha, str)
        or not isinstance(weights_sha, str)
        or weights_scope != MODEL_WEIGHTS_SCOPE
        or model_prov.get("training_head_included_in_weight_fingerprint") is not True
    ):
        raise BuildError(
            "model provenance is not the approved conservative structure/weights/scope record",
            stage="provenance",
            field="provenance",
            expected={
                "model_type": "non-empty",
                "model_structure_sha256": "64 hex",
                "model_weights_sha256": "64 hex",
                "model_weights_scope": MODEL_WEIGHTS_SCOPE,
                "training_head_included_in_weight_fingerprint": True,
            },
            actual={
                "model_type": model_type,
                "structure": bool(structure_sha),
                "weights": bool(weights_sha),
                "scope": weights_scope,
                "training_head_included_in_weight_fingerprint": model_prov.get(
                    "training_head_included_in_weight_fingerprint"
                ),
            },
        )

    legacy = None
    retrieval_extra = None
    feature_space = None
    expected_output_dim = 0
    heads_spec: list[tuple[str, int]] = []
    tables: list[tuple[str, list[str]]] | None = None
    if profile.task_type == "multi_task_classification":
        if classes is not None:
            raise BuildError(
                "multi-task packages must not flatten the class table",
                stage="classes",
                field="--classes",
                expected={"heads": [{"name": "...", "classes": ["..."]}]},
                actual={"classes": classes},
            )
        heads_spec, tables = _multi_task_tables(cfg, classes_payload)
    if profile.task_type == "retrieval":
        retrieval_extra = export_plan.retrieval_extra(cfg, model, preprocess)
        legacy = retrieval_extra["provenance"]
        feature_space = retrieval_extra["feature_space"]
        expected_output_dim = retrieval_extra["embedding_dim"]
        writer.validate_legacy_provenance(
            legacy,
            model_type=model_type,
            structure_sha256=structure_sha,
            weights_sha256=weights_sha,
            weights_scope=weights_scope,
            feature_space=feature_space,
            embedding_dim=expected_output_dim,
            preprocessing=preprocess.extra,
            expected_descriptor_size=image_size,
        )
        if legacy["model_id"] != f"{model_type}:{weights_sha}":
            raise BuildError(
                "legacy model_id is not '<model_type>:<model_weights_sha256>'",
                stage="provenance",
                field="legacy.s1r.model_id",
                expected=f"{model_type}:{weights_sha}",
                actual=legacy["model_id"],
            )
        if "sha256:" + legacy["model_structure_sha256"] != "sha256:" + structure_sha:
            raise BuildError(
                "legacy structure digest differs from the actual model structure digest",
                stage="provenance",
                field="legacy.s1r.model_structure_sha256",
                expected=structure_sha,
                actual=legacy["model_structure_sha256"],
            )
        if "sha256:" + legacy["model_weights_sha256"] != "sha256:" + weights_sha:
            raise BuildError(
                "legacy weight digest differs from the actual model weight digest",
                stage="provenance",
                field="legacy.s1r.model_weights_sha256",
                expected=weights_sha,
                actual=legacy["model_weights_sha256"],
            )
    elif profile.task_type != "multi_task_classification":
        if classes is None or len(classes) != class_count:
            raise BuildError(
                f"{profile.task_type} requires exactly model.num_classes class names",
                stage="classes",
                field="--classes",
                expected=class_count,
                actual=(len(classes) if classes is not None else None),
            )
        expected_output_dim = class_count
    if profile.task_type not in ("retrieval", "multi_task_classification") and (
        not isinstance(expected_output_dim, int)
        or isinstance(expected_output_dim, bool)
        or expected_output_dim <= 0
    ):
        raise BuildError(
            "expected output dimension must be a positive integer",
            stage="manifest",
            field="entries.outputs[0].shape[1]",
            expected="int > 0",
            actual=expected_output_dim,
        )

    detection_params = (
        profiles.detection_task_params(cfg) if profile.task_type == "detection" else None
    )
    layout = writer.expected_output_layout(
        profile.task_type,
        image_size=image_size,
        class_count=(
            None if profile.task_type in ("retrieval", "multi_task_classification") else class_count
        ),
        detection_params=detection_params,
        heads=heads_spec if profile.task_type == "multi_task_classification" else None,
        embedding_dim=expected_output_dim if profile.task_type == "retrieval" else None,
    )
    _validate_classes_against_layout(profile.task_type, layout, classes, tables)

    config_sha = export_plan.config_sha256(cfg)
    preprocess_block = writer.build_preprocess_block(
        preprocess, task_type=profile.task_type, image_size=image_size
    )
    postprocess_block = writer.build_postprocess_block(
        profile.task_type,
        feature_space=feature_space,
        embedding_dim=(expected_output_dim if profile.task_type == "retrieval" else None),
        detection_params=detection_params,
        heads=(heads_spec if profile.task_type == "multi_task_classification" else None),
    )
    provenance = writer.build_provenance_block(
        model_type=model_type,
        structure_sha256=structure_sha,
        weights_sha256=weights_sha,
        weights_scope=weights_scope,
        config_sha256=config_sha,
        preprocess_block=preprocess_block,
        producer_version=runtime_version,
        weight_source=weight_source,
        legacy=legacy,
    )
    if profile.task_type == "retrieval":
        assert legacy is not None
        if provenance["legacy"]["s1r"]["model_id"] != f"{model_type}:{weights_sha}":
            raise BuildError(
                "legacy model_id copy was not preserved verbatim",
                stage="provenance",
                field="provenance.legacy.s1r.model_id",
                expected=legacy["model_id"],
                actual=provenance["legacy"]["s1r"]["model_id"],
            )
        if (
            provenance["legacy"]["s1r"]["feature_space"]
            != postprocess_block["params"]["feature_space"]
        ):
            raise BuildError(
                "legacy feature_space must equal the package postprocess feature_space",
                stage="provenance",
                field="postprocess.params.feature_space",
                expected=legacy["feature_space"],
                actual=postprocess_block["params"]["feature_space"],
            )
    dependencies = writer.build_dependencies_block(
        runtime_version=runtime_version, distributions=distributions
    )

    parent = os.path.dirname(output)
    try:
        staging = tempfile.mkdtemp(prefix=f".{os.path.basename(output)}.staging-", dir=parent)
    except OSError as exc:
        raise BuildError(
            "cannot create a private staging directory in the output parent",
            stage="output",
            field="--output",
            expected="writable existing parent directory",
            actual=f"{parent}: {type(exc).__name__}: {exc}",
        ) from exc
    staging = os.path.abspath(staging)
    published = False
    try:
        os.makedirs(os.path.join(staging, "graphs"), exist_ok=True)
        export_path = os.path.join(staging, GRAPH_REL_PATH)
        export_result = export_plan.export_graph(
            model,
            cfg,
            profile,
            input_shape=input_shape,
            normalize=normalize,
            preprocess=preprocess,
            output_path=export_path,
            extra=retrieval_extra,
        )
        writer.validate_export_result(
            export_result,
            route=profile,
            preprocess=preprocess,
            image_size=image_size,
            expected_extra=retrieval_extra,
            export_path=export_path,
            layout=layout,
        )
        graph_info = writer.inspect_and_scrub_graph(
            export_path,
            graph_path=GRAPH_REL_PATH,
            route=profile,
            layout=layout,
            expected_preprocess=preprocess.to_dict(),
            expected_extra=retrieval_extra,
            expected_image_size=image_size,
            forbidden_substrings=(
                staging,
                str(profiles.REPO_ROOT),
                os.path.abspath(args.config),
                os.path.abspath(args.checkpoint),
            ),
        )
        if graph_info["size"] != image_size:
            raise BuildError(
                "graph input spatial size does not match data.image_size",
                stage="graph",
                field="graphs/model.onnx.inputs[0].shape",
                expected=image_size,
                actual=graph_info["size"],
            )
        if graph_info.get("layout") != layout:
            raise BuildError(
                "graph output layout differs from the model/config declaration",
                stage="graph",
                field="graphs/model.onnx.outputs",
                expected=layout,
                actual=graph_info.get("layout"),
            )
        for spec, info in zip(layout, graph_info["outputs"]):
            expected_shape = ["B"] + [int(value) for value in spec["shape_suffix"]]
            if info["shape"] != expected_shape:
                raise BuildError(
                    "graph output shape does not match the declared output layout",
                    stage="graph",
                    field=f"graphs/model.onnx.outputs.{spec['name']}.shape",
                    expected=expected_shape,
                    actual=info["shape"],
                )
        if profile.task_type == "retrieval":
            assert legacy is not None
            if legacy["embedding_dim"] != graph_info["output_dim"]:
                raise BuildError(
                    "legacy embedding_dim does not match the graph embedding dimension",
                    stage="provenance",
                    field="legacy.s1r.embedding_dim",
                    expected=graph_info["output_dim"],
                    actual=legacy["embedding_dim"],
                )
        _validate_classes_against_layout(profile.task_type, layout, classes, tables)

        reference = golden_pt.build_reference(
            staging,
            model=model,
            preprocess=preprocess,
            task_type=profile.task_type,
            classes=(
                classes
                if profile.task_type in ("classification", "detection", "segmentation")
                else None
            ),
            heads=tables if profile.task_type == "multi_task_classification" else None,
            layout=layout,
            postprocess_params=postprocess_block["params"],
            entry=profile.entry,
            image_size=image_size,
        )
        cases_payload = reference["cases"]
        case_count = reference["case_count"]
        if not isinstance(case_count, int) or isinstance(case_count, bool) or case_count < 1:
            raise BuildError(
                "PT reference did not produce any golden verification cases",
                stage="reference",
                field="verification/cases.json",
                expected=">= 1 case",
                actual=case_count,
            )
        if len(cases_payload.get("cases", [])) != case_count:
            raise BuildError(
                "PT reference case count does not match its payload",
                stage="reference",
                field="verification/cases.json",
                expected=case_count,
                actual=len(cases_payload.get("cases", [])),
            )

        entries = writer.build_entry_block(route=profile, graph_info=graph_info)
        resources = writer.build_resources_block(profile.task_type)
        manifest = writer.build_manifest(
            task_type=profile.task_type,
            provenance=provenance,
            entries=entries,
            preprocess_block=preprocess_block,
            postprocess_block=postprocess_block,
            resources=resources,
            dependencies=dependencies,
        )
        if profile.task_type == "retrieval":
            assert legacy is not None
            if manifest["model_id"] != "sha256:" + legacy["model_structure_sha256"]:
                raise BuildError(
                    "manifest.model_id does not match the legacy structure digest",
                    stage="provenance",
                    field="model_id",
                    expected="sha256:" + legacy["model_structure_sha256"],
                    actual=manifest["model_id"],
                )
            if manifest["weights_id"] != "sha256:" + legacy["model_weights_sha256"]:
                raise BuildError(
                    "manifest.weights_id does not match the legacy weight digest",
                    stage="provenance",
                    field="weights_id",
                    expected="sha256:" + legacy["model_weights_sha256"],
                    actual=manifest["weights_id"],
                )
        else:
            if manifest["model_id"] != "sha256:" + structure_sha:
                raise BuildError(
                    "manifest.model_id does not match the actual structure digest",
                    stage="provenance",
                    field="model_id",
                    expected="sha256:" + structure_sha,
                    actual=manifest["model_id"],
                )
            if manifest["weights_id"] != "sha256:" + weights_sha:
                raise BuildError(
                    "manifest.weights_id does not match the actual weight digest",
                    stage="provenance",
                    field="weights_id",
                    expected="sha256:" + weights_sha,
                    actual=manifest["weights_id"],
                )
        finalized = writer.finalize_package(
            staging,
            task_type=profile.task_type,
            manifest=manifest,
            cases_payload=cases_payload,
            classes_payload=classes_payload,
        )
        # 真实闭环门禁：用受控干净解释器运行 dvx_runtime verify；失败/None 一律不发布。
        verify_doc = _run_runtime_verify(runtime_python, staging, case_count)
        expected_verify = {
            "kind": writer.VERIFICATION_KIND,
            "schema_version": writer.SCHEMA_VERSION,
            "passed": True,
            "case_count": case_count,
        }
        if not isinstance(verify_doc, dict) or verify_doc != expected_verify:
            raise BuildError(
                "runtime verification return value does not confirm success",
                stage="verify",
                field="dvx_verification",
                expected=expected_verify,
                actual=verify_doc,
                hint=(
                    "verification must return exactly the dvx_verification document; "
                    "None, partial or failed results are fail-closed and never publish"
                ),
            )
        summary = {
            "kind": writer.PACKAGE_KIND,
            "output": output,
            "task_type": profile.task_type,
            "entry": profile.entry,
            "runtime_version": runtime_version,
            "weight_source": weight_source,
            "model_id": manifest["model_id"],
            "weights_id": manifest["weights_id"],
            "case_count": case_count,
            "verified": True,
            "files": finalized["file_count"],
            "graph_sha256": finalized["graph_sha256"],
            "manifest_sha256": finalized["manifest_sha256"],
            "checksums_sha256": finalized["checksums_sha256"],
        }
        writer.publish_no_replace(staging, output)
        published = True
        return summary
    finally:
        if not published:
            # 隐藏 staging 仅在失败时清理；正式包必须不存在（发布是一次 renameat2）。
            shutil.rmtree(staging, ignore_errors=True)


def main(argv: Any = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_package(args)
    except BuildError as exc:
        print(f"build_model_package: {exc}", file=sys.stderr)
        return 1
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - CLI 边界：意外失败也走 stderr + 退出 1
        traceback.print_exc(file=sys.stderr)
        print(
            f"build_model_package: internal error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
