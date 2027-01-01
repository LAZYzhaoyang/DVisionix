# -*- coding: utf-8 -*-
"""CPU ORT 会话与公共 ``load/describe/run/predict/close``。

图签名与可见元数据（ORT 输入/输出、provider、``dvisionix_export`` metadata、
``output_path_map``）在这里与清单声明交叉核对；图内算子域/opset 由构包端硬检查，
运行端不装 onnx Python 包。``run`` 只做输入/输出契约检查，不转换、归一化或解码；
``predict`` 才是「像素 → 预处理 → 分批 run → 图外解码 → 结果」的完整链。
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._deps import dependency_import_error
from ._errors import DVXRuntimeError
from ._images import load_rgb_image, preprocess_rgb, stack_batch
from ._package import Package
from ._results import decode_outputs, make_prediction, validate_prediction
from ._schema import (
    fail,
    is_finite_float,
    is_int,
    loads_strict,
    strict_equal,
)

_GRAPH_EXPORT_KEYS = [
    "path",
    "format",
    "input_names",
    "input_shapes",
    "output_names",
    "opset",
    "dynamic_axes",
    "preprocess",
    "parity_max_abs_diff",
    "extra",
]

#: 图输出非 batch 维允许作为符号维（延后到 ``run`` 逐批核对）的许可位置，
#: 与构包器 ``tools/_s2_package/writer.py::symbolic_positions`` 保持同一允许集。
#: 具体图维仍须等于清单常量；清单本身已由 ``_package.py`` 强制为固定正整数。
_SYMBOLIC_OUTPUT_POSITIONS = {
    "classification": (),
    "retrieval": (1,),
    "multi_task_classification": (),
    "segmentation": (1, 2, 3),
    "detection": (2, 3),
}


def _graph_fail(
    message: str,
    *,
    field: str,
    expected: Any = None,
    actual: Any = None,
    add_hint: str | None = None,
    entry: str | None = None,
):
    fail(
        message,
        stage="graph",
        entry=entry,
        field=field,
        expected=expected,
        actual=actual,
        hint=add_hint,
    )


def _open_onnx_session(package: Package):
    """用已校验图字节建 CPU 会话，并核对 ORT 可见 I/O、metadata、provider 与声明。"""
    entry_name = package.entry
    declared_input = package.input_tensor
    declared_outputs = {tensor["name"]: tensor for tensor in package.output_tensors}
    declared_output_names = [tensor["name"] for tensor in package.output_tensors]
    size = int(declared_input["shape"][2])

    try:
        import onnxruntime as ort
    except Exception as exc:
        err = dependency_import_error(
            exc,
            context="dvx_runtime CPU session",
            field="dependencies.distributions.onnxruntime",
            label="onnxruntime",
        )
        err.entry = entry_name
        raise err from exc

    try:
        session = ort.InferenceSession(package.graph_bytes, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise DVXRuntimeError(
            "failed to create the CPU inference session from verified graph bytes",
            stage="graph",
            entry=entry_name,
            field="graphs/model.onnx",
            expected="valid ONNX graph accepted by onnxruntime CPU",
            actual=f"{type(exc).__name__}: {exc}",
            hint="the package graph is corrupt or incompatible with the pinned onnxruntime",
        ) from exc
    providers = list(session.get_providers())
    if providers != ["CPUExecutionProvider"]:
        _graph_fail(
            "session must expose exactly the CPUExecutionProvider",
            field="dependencies.provider",
            expected=["CPUExecutionProvider"],
            actual=providers,
            entry=entry_name,
        )

    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        _graph_fail(
            "graph must declare exactly one input",
            field="entries.inputs",
            expected=1,
            actual=[item.name for item in inputs],
            entry=entry_name,
        )
    input_info = inputs[0]
    if input_info.name != "image":
        _graph_fail(
            "graph input name must be 'image'",
            field="entries.inputs[0].name",
            expected="image",
            actual=input_info.name,
            entry=entry_name,
        )
    if input_info.type != "tensor(float)":
        _graph_fail(
            "graph input must be float32",
            field="entries.inputs[0].dtype",
            expected="tensor(float)",
            actual=input_info.type,
            entry=entry_name,
        )
    input_shape = list(input_info.shape)
    if (
        len(input_shape) != 4
        or not isinstance(input_shape[0], str)
        or input_shape[1:] != [3, size, size]
    ):
        _graph_fail(
            "graph input signature does not match ['B', 3, S, S]",
            field="entries.inputs[0].shape",
            expected=["<symbolic batch>", 3, size, size],
            actual=input_shape,
            entry=entry_name,
        )

    outputs = list(session.get_outputs())
    graph_output_names = [item.name for item in outputs]
    if len(set(graph_output_names)) != len(graph_output_names):
        _graph_fail(
            "graph output names must be unique",
            field="entries.outputs",
            expected="unique names",
            actual=graph_output_names,
            entry=entry_name,
        )
    if set(graph_output_names) != set(declared_output_names):
        _graph_fail(
            "graph outputs do not match the manifest declaration",
            field="entries.outputs",
            expected=declared_output_names,
            actual=graph_output_names,
            entry=entry_name,
        )
    symbolic_positions = _SYMBOLIC_OUTPUT_POSITIONS.get(package.task_type, ())
    for info in outputs:
        declared = declared_outputs[info.name]
        expected_shape = list(declared["shape"][1:])
        actual_shape = list(info.shape)
        if (
            info.type != "tensor(float)"
            or len(actual_shape) != len(declared["shape"])
            or not isinstance(actual_shape[0], str)
            or not actual_shape[0]
        ):
            _graph_fail(
                "graph output signature does not match the manifest declaration",
                field=f"entries.outputs.{info.name}",
                expected=["<symbolic batch>"] + expected_shape,
                actual={"type": info.type, "shape": actual_shape},
                entry=entry_name,
            )
        for offset, expected_dim in enumerate(expected_shape, start=1):
            actual_dim = actual_shape[offset]
            if isinstance(actual_dim, bool):
                known_match = False
            elif isinstance(actual_dim, int):
                known_match = actual_dim == int(expected_dim)
            elif isinstance(actual_dim, str) and actual_dim:
                # 符号输出维允许加载，但只限该路线许可的位置；逐批固定形状由 run 核对。
                known_match = offset in symbolic_positions
            else:
                # 未知/缺失维度（如 ORT 给出 None）fail-closed。
                known_match = False
            if not known_match:
                _graph_fail(
                    "graph output signature does not match the manifest declaration",
                    field=f"entries.outputs.{info.name}",
                    expected=["<symbolic batch>"] + expected_shape,
                    actual={"type": info.type, "shape": actual_shape},
                    entry=entry_name,
                    add_hint=(
                        "non-batch output dimensions must equal the manifest declaration; "
                        "symbolic dimensions are accepted only where the route allows and are "
                        "checked against the declared fixed shape on every batch"
                    ),
                )

    model_meta = session.get_modelmeta()
    metadata = dict(model_meta.custom_metadata_map)
    if "dvisionix_export" not in metadata:
        _graph_fail(
            "graph metadata is missing 'dvisionix_export'",
            field="graphs/model.onnx.metadata.dvisionix_export",
            expected="export record written by the approved exporter",
            actual=sorted(metadata),
            entry=entry_name,
        )
    export = loads_strict(metadata["dvisionix_export"], stage="graph", field="dvisionix_export")
    if not isinstance(export, dict) or sorted(export) != sorted(_GRAPH_EXPORT_KEYS):
        _graph_fail(
            "dvisionix_export metadata does not have the exporter record shape",
            field="dvisionix_export",
            expected=sorted(_GRAPH_EXPORT_KEYS),
            actual=sorted(export) if isinstance(export, dict) else type(export).__name__,
            entry=entry_name,
        )
    if not strict_equal(export["format"], "onnx") or not strict_equal(export["opset"], 17):
        _graph_fail(
            "graph metadata must declare format='onnx' and opset=17",
            field="dvisionix_export",
            expected={"format": "onnx", "opset": 17},
            actual={"format": export["format"], "opset": export["opset"]},
            entry=entry_name,
        )
    if export["path"] != package.graph_path:
        _graph_fail(
            "analytical export path must be relativized to the package graph path",
            field="dvisionix_export.path",
            expected=package.graph_path,
            actual=export["path"],
            entry=entry_name,
            add_hint="builder must scrub local absolute paths before hashing the package",
        )
    if not strict_equal(export["input_names"], ["image"]):
        _graph_fail(
            "graph metadata input names must be ['image']",
            field="dvisionix_export.input_names",
            expected=["image"],
            actual=export["input_names"],
            entry=entry_name,
        )
    if not strict_equal(export["output_names"], graph_output_names):
        _graph_fail(
            "graph metadata output order must equal the graph output order",
            field="dvisionix_export.output_names",
            expected=graph_output_names,
            actual=export["output_names"],
            entry=entry_name,
        )
    if not strict_equal(export["input_shapes"], [[1, 3, size, size]]):
        _graph_fail(
            "graph metadata input shape must be [[1,3,S,S]] (B=1 dummy declaration)",
            field="dvisionix_export.input_shapes",
            expected=[[1, 3, size, size]],
            actual=export["input_shapes"],
            entry=entry_name,
        )
    dynamic_axes = export["dynamic_axes"]
    if not isinstance(dynamic_axes, dict) or set(dynamic_axes) != set(
        ["image"] + graph_output_names
    ):
        _graph_fail(
            "graph metadata dynamic_axes must cover the input and every output",
            field="dvisionix_export.dynamic_axes",
            expected=sorted(["image"] + graph_output_names),
            actual=(
                sorted(dynamic_axes)
                if isinstance(dynamic_axes, dict)
                else type(dynamic_axes).__name__
            ),
            entry=entry_name,
        )
    for name in ["image"] + graph_output_names:
        axes = dynamic_axes[name]
        if not strict_equal(axes, {"0": "batch_size"}):
            _graph_fail(
                "only batch axis 0 may be dynamic in v1",
                field=f"dvisionix_export.dynamic_axes.{name}",
                expected={"0": "batch_size"},
                actual=axes,
                entry=entry_name,
            )

    manifest_entry = package.manifest["entries"][entry_name]
    entry_param = manifest_entry["output_path_map"]
    export_extra = export["extra"]
    if not isinstance(export_extra, dict):
        _graph_fail(
            "dvisionix_export.extra must be an object",
            field="dvisionix_export.extra",
            expected="object",
            actual=type(export_extra).__name__,
            entry=entry_name,
        )
    if export_extra.get("backend") != "trace" or export_extra.get("simplify") is not False:
        _graph_fail(
            "graph must be exported with the trace backend and without simplification",
            field="dvisionix_export.extra",
            expected={"backend": "trace", "simplify": False},
            actual={
                "backend": export_extra.get("backend"),
                "simplify": export_extra.get("simplify"),
            },
            entry=entry_name,
        )
    if export_extra.get("output_path_map") != entry_param:
        _graph_fail(
            "graph metadata output_path_map must match the manifest",
            field="dvisionix_export.extra.output_path_map",
            expected=entry_param,
            actual=export_extra.get("output_path_map"),
            entry=entry_name,
        )
    if "output_path_map" not in metadata:
        _graph_fail(
            "graph metadata is missing the top-level output_path_map property",
            field="graphs/model.onnx.metadata.output_path_map",
            expected=entry_param,
            actual=sorted(metadata),
            entry=entry_name,
        )
    top_map = loads_strict(metadata["output_path_map"], stage="graph", field="output_path_map")
    if top_map != entry_param:
        _graph_fail(
            "top-level output_path_map metadata must match the manifest",
            field="output_path_map",
            expected=entry_param,
            actual=top_map,
            entry=entry_name,
        )

    # 旧导出记录与清单 preprocess 的语义交叉核对
    export_pre = export["preprocess"]
    if not isinstance(export_pre, dict):
        _graph_fail(
            "dvisionix_export.preprocess must be an object",
            field="dvisionix_export.preprocess",
            expected="legacy PreprocessSpec dict",
            actual=type(export_pre).__name__,
            entry=entry_name,
        )
    required_pre_keys = {"task_type", "image_size", "mean", "std", "scale"}
    if not required_pre_keys.issubset(export_pre) or set(export_pre) - (
        required_pre_keys | {"extra"}
    ):
        _graph_fail(
            "dvisionix_export.preprocess fields are not the legacy PreprocessSpec shape",
            field="dvisionix_export.preprocess",
            expected=sorted(required_pre_keys) + ["optional extra"],
            actual=sorted(export_pre),
            entry=entry_name,
        )
    manifest_params = package.preprocess["params"]
    if export_pre["task_type"] != package.task_type:
        _graph_fail(
            "graph metadata task_type must equal the package task_type",
            field="dvisionix_export.preprocess.task_type",
            expected=package.task_type,
            actual=export_pre["task_type"],
            entry=entry_name,
        )
    if export_pre["image_size"] != size or not is_int(export_pre["image_size"]):
        _graph_fail(
            "graph metadata image_size must equal S",
            field="dvisionix_export.preprocess.image_size",
            expected=size,
            actual=export_pre["image_size"],
            entry=entry_name,
        )
    if not strict_equal(export_pre["mean"], manifest_params["mean"]) or not strict_equal(
        export_pre["std"], manifest_params["std"]
    ):
        _graph_fail(
            "graph metadata mean/std must equal the manifest preprocess mean/std",
            field="dvisionix_export.preprocess",
            expected={"mean": manifest_params["mean"], "std": manifest_params["std"]},
            actual={"mean": export_pre["mean"], "std": export_pre["std"]},
            entry=entry_name,
        )
    legacy_scale = 1.0 / 255.0
    export_scale = export_pre["scale"]
    if not is_finite_float(export_scale) or export_scale != legacy_scale:
        _graph_fail(
            "graph metadata scale must be the verified 1/255 transform",
            field="dvisionix_export.preprocess.scale",
            expected=legacy_scale,
            actual=export_scale,
            entry=entry_name,
        )
    if manifest_params["scale_op"] == "multiply" and not strict_equal(
        manifest_params["scale"], export_scale
    ):
        _graph_fail(
            "graph metadata scale must equal the manifest multiply scale",
            field="preprocess.params.scale",
            expected=manifest_params["scale"],
            actual=export_scale,
            entry=entry_name,
        )
    if package.task_type == "retrieval":
        legacy_preprocessing = package.manifest["provenance"]["legacy"]["s1r"]["preprocessing"]
        if export_pre.get("extra") != legacy_preprocessing:
            _graph_fail(
                "graph metadata retrieval preprocessing descriptor must equal legacy.s1r.preprocessing",
                field="dvisionix_export.preprocess.extra",
                expected=legacy_preprocessing,
                actual=export_pre.get("extra"),
                entry=entry_name,
            )
        legacy = package.manifest["provenance"]["legacy"]["s1r"]
        for key in (
            "entry",
            "feature_space",
            "embedding_dim",
            "similarity",
            "normalization",
            "model_type",
            "model_id",
            "model_structure_sha256",
            "model_weights_sha256",
            "model_weights_scope",
            "preprocessing",
        ):
            if export_extra.get(key) != legacy[key]:
                _graph_fail(
                    f"graph metadata retrieval extra {key} must equal legacy.s1r.{key}",
                    field=f"dvisionix_export.extra.{key}",
                    expected=legacy[key],
                    actual=export_extra.get(key),
                    entry=entry_name,
                )
        if export_extra.get("provenance") != legacy:
            _graph_fail(
                "graph metadata retrieval provenance must equal legacy.s1r",
                field="dvisionix_export.extra.provenance",
                expected="legacy.s1r",
                actual="different provenance",
                entry=entry_name,
            )
    else:
        extra_without_legacy = export_pre.get("extra", {})
        if extra_without_legacy not in ({}, None):
            _graph_fail(
                "classification graph metadata must not carry retrieval preprocessing extras",
                field="dvisionix_export.preprocess.extra",
                expected=None,
                actual=extra_without_legacy,
                entry=entry_name,
            )
    return session, "image", graph_output_names


class Session:
    """已校验模型包的 CPU 运行会话。

    通过 :func:`dvx_runtime.load` 创建；不要直接构造。
    """

    def __init__(self, package: Package) -> None:
        self._package = package
        self._closed = False
        self._session, self._input_name, self._output_names = _open_onnx_session(package)

    # ------------------------------------------------------------------
    @property
    def package(self) -> Package:
        """内部/测试使用的已校验包视图（不要修改）。"""
        return self._package

    def describe(self) -> dict:
        """返回清单的深拷贝（完整 manifest 对象，不依赖会话执行）。"""
        return copy.deepcopy(self._package.manifest)

    def close(self) -> None:
        """幂等关闭；关闭后 run/predict 拒绝，describe 仍返回清单副本。"""
        if self._closed:
            return
        self._closed = True
        self._session = None

    @property
    def closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------------
    def _require_open(self, *, entry: str | None = None) -> None:
        if self._closed:
            raise DVXRuntimeError(
                "session is closed",
                stage="session",
                entry=entry,
                expected="open session",
                actual="closed",
                hint="call dvx_runtime.load(package_dir) again",
            )

    def run(self, entry: str, named_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """用一批已预处理的具名 float32 张量执行 ``entry``，返回具名 raw 输出。

        不转换 dtype/布局、不归一化、不解码；输入必须恰好是声明的名称集合，形状
        ``[B, 3, S, S]`` 且 B 在声明的 bounds 内，C 连续、有限。
        """
        self._require_open(entry=entry if isinstance(entry, str) else None)
        package = self._package
        if not isinstance(entry, str):
            fail(
                "entry must be a string",
                stage="run",
                field="entry",
                expected=[package.entry],
                actual=entry,
            )
        if entry not in package.manifest["entries"]:
            fail(
                "unknown entry for this package",
                stage="run",
                field="entry",
                expected=list(package.manifest["entries"]),
                actual=entry,
            )
        if entry != package.entry:
            fail(
                "entry does not match the package entry",
                stage="run",
                field="entry",
                expected=package.entry,
                actual=entry,
            )
        if not isinstance(named_tensors, Mapping):
            fail(
                "named_tensors must be a mapping of input name to numpy array",
                stage="run",
                entry=entry,
                field="inputs",
                expected={self._input_name: "float32 [B,3,S,S] ndarray"},
                actual=type(named_tensors).__name__,
            )
        input_name = self._input_name
        if set(named_tensors) != {input_name}:
            fail(
                "named_tensors keys must equal the graph input names",
                stage="run",
                entry=entry,
                field="inputs",
                expected=[input_name],
                actual=sorted(str(key) for key in named_tensors),
            )
        tensor = named_tensors[input_name]
        declared_input = package.input_tensor
        size = int(declared_input["shape"][2])
        if not isinstance(tensor, np.ndarray):
            fail(
                "run input must be a numpy ndarray",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected="np.ndarray float32 [B,3,S,S]",
                actual=type(tensor).__name__,
                hint="use predict() for raw uint8 images; run() takes already preprocessed tensors",
            )
        if tensor.dtype != np.float32:
            fail(
                "run input dtype must be float32",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected="float32",
                actual=str(tensor.dtype),
                hint="runtime never silently casts run inputs",
            )
        if tensor.ndim != 4:
            fail(
                "run input must be a 4-D NCHW tensor",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected="[B, 3, S, S]",
                actual=list(tensor.shape),
            )
        batch = int(tensor.shape[0])
        if batch < 1 or batch > 4:
            fail(
                "run batch size must be within the declared bounds [1, 4]",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}.shape[0]",
                expected="1 <= B <= 4",
                actual=batch,
                hint="B=0 is illegal for run; use predict([]) for an empty request",
            )
        if tuple(tensor.shape[1:]) != (3, size, size):
            fail(
                "run input channels/spatial size do not match the declared input",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected=[batch, 3, size, size],
                actual=list(tensor.shape),
            )
        if not tensor.flags["C_CONTIGUOUS"]:
            fail(
                "run input must be C-contiguous",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected="C-contiguous float32 ndarray",
                actual="non-contiguous view",
                hint="pass np.ascontiguousarray(tensor) explicitly; run never silently converts",
            )
        if not bool(np.isfinite(tensor).all()):
            fail(
                "run input contains non-finite values",
                stage="run",
                entry=entry,
                field=f"inputs.{input_name}",
                expected="all finite float32 values",
                actual="non-finite values present",
            )

        try:
            outputs = self._session.run(None, {input_name: tensor})
        except Exception as exc:
            raise DVXRuntimeError(
                "onnxruntime execution failed",
                stage="run",
                entry=entry,
                field="outputs",
                expected="successful CPUExecutionProvider run",
                actual=f"{type(exc).__name__}: {exc}",
                hint="check the input tensor and that the graph is compatible with the pinned onnxruntime",
            ) from exc
        declared_outputs = {item["name"]: item for item in package.output_tensors}
        result: dict[str, np.ndarray] = {}
        for name, array in zip(self._output_names, outputs):
            declared = declared_outputs[name]
            expected_shape = [batch] + [int(dim) for dim in declared["shape"][1:]]
            if not isinstance(array, np.ndarray) or array.dtype != np.float32:
                fail(
                    "graph output must be float32",
                    stage="run",
                    entry=entry,
                    field=f"outputs.{name}",
                    expected="float32 ndarray",
                    actual=f"{getattr(array, 'dtype', None)}",
                )
            if list(array.shape) != expected_shape:
                fail(
                    "graph output shape does not match the manifest declaration",
                    stage="run",
                    entry=entry,
                    field=f"outputs.{name}",
                    expected=expected_shape,
                    actual=list(array.shape),
                    hint="symbolic graph dimensions must resolve to the declared fixed sizes for every batch",
                )
            if not bool(np.isfinite(array).all()):
                fail(
                    "graph output contains non-finite values",
                    stage="run",
                    entry=entry,
                    field=f"outputs.{name}",
                    expected="all finite float32 values",
                    actual="non-finite values present",
                )
            result[name] = np.ascontiguousarray(array)
        for name in declared_outputs:
            if name not in result:  # pragma: no cover - 初始化时已核对名称集
                fail(
                    "graph output is missing after execution",
                    stage="run",
                    entry=entry,
                    field=f"outputs.{name}",
                    expected=sorted(declared_outputs),
                    actual=sorted(result),
                )
        return result

    # ------------------------------------------------------------------
    def predict(
        self,
        images: Sequence[Any],
        *,
        tasks: Sequence[str] | None = None,
        batch_size: int = 4,
    ) -> list[dict]:
        """对有序图像序列执行完整预测链，返回同序 ``dvx_prediction`` 列表。

        ``images`` 为本地路径或 RGB uint8 HWC 数组序列；``tasks`` 仅多任务可给，
        为与整个请求等长的头名列表（每图恰好一个，按请求位置对位，不广播）；
        非多任务指定（含空列表）、单字符串、未知头或长度错误在推理前拒绝。
        ``batch_size`` 为整数 1–4。空序列返回 ``[]`` 且不执行图。
        """
        self._require_open()
        package = self._package
        if isinstance(batch_size, bool) or not is_int(batch_size) or not (1 <= batch_size <= 4):
            fail(
                "batch_size must be an integer in 1..4",
                stage="predict",
                field="batch_size",
                expected="int 1..4 (bool is rejected)",
                actual=batch_size,
                hint="the CLI rejects invalid --batch-size with exit code 2",
            )
        if tasks is not None:
            if package.task_type != "multi_task_classification":
                fail(
                    "tasks routing is only valid for multi_task_classification packages",
                    stage="predict",
                    field="tasks",
                    entry=package.entry,
                    expected=None,
                    actual=tasks,
                    hint="omit tasks or pass None for non-multi-task packages; an empty list is still a task request",
                )
            if (
                isinstance(tasks, (str, bytes, bytearray))
                or not isinstance(tasks, (list, tuple))
                or any(not isinstance(item, str) for item in tasks)
            ):
                fail(
                    "tasks must be a list of head-name strings (a single string is not accepted)",
                    stage="predict",
                    field="tasks",
                    expected="list[str]",
                    actual=tasks,
                )
        if (
            isinstance(images, (str, bytes, bytearray, os.PathLike))
            or isinstance(images, np.ndarray)
            or not isinstance(images, Sequence)
        ):
            fail(
                "images must be an ordered sequence of paths or RGB uint8 arrays",
                stage="predict",
                field="images",
                expected="list/tuple of path-like or uint8 HWC RGB ndarray",
                actual=type(images).__name__,
                hint="a single string/array is not a sequence of images",
            )
        image_list = list(images)
        if tasks is not None:
            if len(tasks) != len(image_list):
                fail(
                    "tasks length must equal the number of images in the request",
                    stage="predict",
                    entry=package.entry,
                    field="tasks",
                    expected=len(image_list),
                    actual=len(tasks),
                    hint="pass one head name per image in request order; tasks are not broadcast or reset per batch",
                )
            head_order = [name for name, _ in (package.heads or ())]
            unknown = [name for name in tasks if name not in head_order]
            if unknown:
                fail(
                    "tasks contains head names not declared by this multi-task package",
                    stage="predict",
                    entry=package.entry,
                    field="tasks",
                    expected=head_order,
                    actual=unknown[:8],
                )

        prepared: list[tuple[np.ndarray, tuple[int, int]]] = []
        for index, image in enumerate(image_list):
            rgb, original_hw = load_rgb_image(image, index=index)
            prepared.append((preprocess_rgb(rgb, package.preprocess, index=index), original_hw))

        results: list[dict] = []
        if not prepared:
            return results

        entry = package.entry
        embedding_dim = (
            int(package.postprocess["params"]["embedding_dim"])
            if package.task_type == "retrieval"
            else None
        )
        feature_space = (
            package.postprocess["params"]["feature_space"]
            if package.task_type == "retrieval"
            else None
        )
        size = int(package.input_tensor["shape"][2])
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            batch_tensor = stack_batch([item[0] for item in chunk])
            raw = self.run(entry, {self._input_name: batch_tensor})
            chunk_tasks = None if tasks is None else list(tasks[start : start + len(chunk)])
            decoded = decode_outputs(
                package.task_type,
                raw,
                postprocess=package.postprocess,
                classes=package.classes,
                first_index=start,
                heads=package.heads,
                tasks=chunk_tasks,
                original_hws=[item[1] for item in chunk],
                size=size,
            )
            if len(decoded) != len(chunk):  # pragma: no cover - 防御实现漂移
                fail(
                    "decoder returned a different number of results than inputs",
                    stage="postprocess",
                    entry=entry,
                    expected=len(chunk),
                    actual=len(decoded),
                )
            for offset, result in enumerate(decoded):
                index = start + offset
                original_hw = chunk[offset][1]
                prediction = make_prediction(package.task_type, entry, index, original_hw, result)
                validate_prediction(
                    prediction,
                    task_type=package.task_type,
                    classes=package.classes,
                    heads=package.heads,
                    tasks=(None if tasks is None else tasks[index]),
                    embedding_dim=embedding_dim,
                    feature_space=feature_space,
                    stage="result",
                    field=f"predictions[{index}]",
                    expected_index=index,
                )
                results.append(prediction)
        return results


__all__ = ["Session"]
