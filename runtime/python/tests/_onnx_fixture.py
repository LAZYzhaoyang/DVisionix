# -*- coding: utf-8 -*-
"""测试用最小 ONNX ModelProto 编码器（仅标准库；不依赖 onnx Python 包）。

运行端不安装 onnx，因此小图夹具由手工 protobuf wire 编码生成。图固定为：

    image (NCHW float32) -> GlobalAveragePool -> Flatten(axis=1)
      classification: -> Identity -> "output"      ([B, 3] logits)
      retrieval:      -> LpNormalization -> "embedding"  ([B, 3] unit vectors)

字段号来自 onnx.proto：ModelProto.opset_import=8、metadata_props=14、graph=7；
GraphProto.node=1/name=2/input=11/output=12；NodeProto.input=1/output=2/name=3/
op_type=4/attribute=5；AttributeProto.name=1/i=3/type=20；ValueInfoProto.name=1/
type=2；TypeProto.tensor_type=1；TypeProto.Tensor.elem_type=1/shape=2；
TensorShapeProto.dim=1；Dimension.dim_value=1/dim_param=2；
OperatorSetIdProto.domain=1/version=2；StringStringEntryProto.key=1/value=2。
"""

from __future__ import annotations

import struct
from typing import Iterable, Optional, Sequence, Tuple

_FLOAT = 1
_ATTRIBUTE_INT = 2
_ATTRIBUTE_TENSOR = 4
_INT64 = 3
_STRING = 9
_BYTES = 12
_MESSAGE = 11
_FLOAT32 = 1


def _varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("wire varints in this fixture are non-negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(field: int, wire_type: int) -> bytes:
    return _varint((field << 3) | wire_type)


def _varint_field(field: int, value: int) -> bytes:
    return _tag(field, 0) + _varint(int(value))


def _bytes_field(field: int, data: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(data)) + data


def _str_field(field: int, text: str) -> bytes:
    return _bytes_field(field, text.encode("utf-8"))


def _dimension(dim: object) -> bytes:
    if dim is None:
        # 既无 dim_value 也无 dim_param 的未知维度（protobuf 空 Dimension）。
        return b""
    if isinstance(dim, str):
        return _str_field(2, dim)
    return _varint_field(1, int(dim))


def _tensor_type(dims: Sequence[object], elem_type: int = _FLOAT32) -> bytes:
    shape = b"".join(_bytes_field(1, _dimension(dim)) for dim in dims)
    return _varint_field(1, elem_type) + _bytes_field(2, shape)


def _value_info(name: str, dims: Sequence[object], elem_type: int = _FLOAT32) -> bytes:
    type_proto = _bytes_field(1, _tensor_type(dims, elem_type))
    return _str_field(1, name) + _bytes_field(2, type_proto)


def _attribute_int(name: str, value: int) -> bytes:
    return _str_field(1, name) + _varint_field(3, int(value)) + _varint_field(20, _ATTRIBUTE_INT)


def _attribute_tensor(name: str, tensor: bytes) -> bytes:
    return _str_field(1, name) + _bytes_field(5, tensor) + _varint_field(20, _ATTRIBUTE_TENSOR)


def _float32_tensor(dims: Sequence[int], values: Sequence[float]) -> bytes:
    """常量 TensorProto（float32 raw_data）；dims 只用于形状声明与校验。"""
    raw = b"".join(struct.pack("<f", float(value)) for value in values)
    out = bytearray()
    for dim in dims:
        out += _varint_field(1, int(dim))
    out += _varint_field(2, _FLOAT32)
    out += _bytes_field(9, raw)
    return bytes(out)


def _int64_tensor(dims: Sequence[int], values: Sequence[int]) -> bytes:
    """常量 TensorProto（int64 raw_data），用于 Reshape 的目标形状。"""
    raw = b"".join(struct.pack("<q", int(value)) for value in values)
    out = bytearray()
    for dim in dims:
        out += _varint_field(1, int(dim))
    out += _varint_field(2, 7)  # TensorProto.DataType.INT64
    out += _bytes_field(9, raw)
    return bytes(out)


def _node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    name: str,
    attributes: Sequence[bytes] = (),
) -> bytes:
    out = bytearray()
    for item in inputs:
        out += _str_field(1, item)
    for item in outputs:
        out += _str_field(2, item)
    out += _str_field(3, name)
    out += _str_field(4, op_type)
    for attribute in attributes:
        out += _bytes_field(5, attribute)
    return bytes(out)


def _metadata_prop(key: str, value: str) -> bytes:
    return _str_field(1, key) + _str_field(2, value)


def _dynamic_target_nodes(
    index: int,
    input_name: str,
    source: str,
    target_name: str,
    *,
    concrete_suffix: Sequence[int],
) -> list[bytes]:
    """构造 ``[batch, *concrete_suffix]`` 的动态目标形状并 ``Reshape``。

    后缀由 ``Shape(input)`` 取样乘 0 再加常量得到，ORT 形状推断无法静态折叠，
    因此图里声明的符号输出体会保留在 ``get_outputs()`` 中；运行时实际形状仍是
    ``[batch, *concrete_suffix]``，数值与直接 ``Reshape`` 完全一致。
    """
    suffix = [int(value) for value in concrete_suffix]
    return [
        _node("Shape", [input_name], [f"image_shape_{index}"], name=f"shape_{index}"),
        _node(
            "Constant",
            [],
            [f"batch_index_{index}"],
            name=f"constant_batch_index_{index}",
            attributes=[_attribute_tensor("value", _int64_tensor([1], [0]))],
        ),
        _node(
            "Gather",
            [f"image_shape_{index}", f"batch_index_{index}"],
            [f"batch_dim_{index}"],
            name=f"gather_batch_{index}",
            attributes=[_attribute_int("axis", 0)],
        ),
        _node(
            "Constant",
            [],
            [f"spatial_index_{index}"],
            name=f"constant_spatial_index_{index}",
            attributes=[
                _attribute_tensor("value", _int64_tensor([len(suffix)], [2] * len(suffix)))
            ],
        ),
        _node(
            "Gather",
            [f"image_shape_{index}", f"spatial_index_{index}"],
            [f"spatial_sample_{index}"],
            name=f"gather_spatial_{index}",
            attributes=[_attribute_int("axis", 0)],
        ),
        _node(
            "Constant",
            [],
            [f"zero_{index}"],
            name=f"constant_zero_{index}",
            attributes=[_attribute_tensor("value", _int64_tensor([1], [0]))],
        ),
        _node(
            "Mul",
            [f"spatial_sample_{index}", f"zero_{index}"],
            [f"spatial_zero_{index}"],
            name=f"zero_spatial_{index}",
        ),
        _node(
            "Constant",
            [],
            [f"spatial_base_{index}"],
            name=f"constant_spatial_base_{index}",
            attributes=[_attribute_tensor("value", _int64_tensor([len(suffix)], suffix))],
        ),
        _node(
            "Add",
            [f"spatial_base_{index}", f"spatial_zero_{index}"],
            [f"spatial_{index}"],
            name=f"add_spatial_{index}",
        ),
        _node(
            "Concat",
            [f"batch_dim_{index}", f"spatial_{index}"],
            [f"target_shape_{index}"],
            name=f"concat_shape_{index}",
            attributes=[_attribute_int("axis", 0)],
        ),
        _node(
            "Reshape",
            [source, f"target_shape_{index}"],
            [target_name],
            name=f"reshape_{index}",
        ),
    ]


def _cast_node(index: int, source: str, target: str, elem_type: int) -> bytes:
    return _node(
        "Cast",
        [source],
        [target],
        name=f"cast_{index}",
        attributes=[_attribute_int("to", int(elem_type))],
    )


def model_bytes(
    *,
    task_type: str,
    input_dims: Sequence[object],
    output_dims: Sequence[object],
    metadata_props: Iterable[Tuple[str, str]],
    projection_dim: Optional[int] = None,
    input_name: str = "image",
    output_name: str | None = None,
    opset: int = 17,
    ir_version: int = 8,
    producer: str = "dvx-fixture",
    outputs_spec: Optional[Sequence[dict]] = None,
    output_elem_type: int = _FLOAT32,
    dynamic_reshape_suffix: Optional[Sequence[int]] = None,
) -> bytes:
    """编码一个只含 GlobalAveragePool + Flatten (+ 投影 / LpNormalization) 的小图。

    ``projection_dim`` 非空时在 Flatten 后接 ``Constant(3 x N) -> MatMul``，使真实
    输出维度变为 N（用于“图输出维度与清单声明不一致”的负向夹具）；默认为空时
    保持 GlobalAveragePool 的通道数。
    """
    if outputs_spec is not None:
        return _multi_output_model_bytes(
            input_dims=input_dims,
            metadata_props=metadata_props,
            outputs_spec=outputs_spec,
            input_name=input_name,
            opset=opset,
            ir_version=ir_version,
            producer=producer,
            output_elem_type=output_elem_type,
        )
    if task_type not in ("classification", "retrieval"):
        raise ValueError(f"unsupported fixture task_type: {task_type!r}")
    if output_name is None:
        output_name = "output" if task_type == "classification" else "embedding"
    nodes = [
        _node("GlobalAveragePool", [input_name], ["pooled"], name="global_average_pool"),
        _node(
            "Flatten",
            ["pooled"],
            ["flat"],
            name="flatten",
            attributes=[_attribute_int("axis", 1)],
        ),
    ]
    feature_source = "flat"
    if projection_dim is not None:
        dimension = int(projection_dim)
        if dimension <= 0:
            raise ValueError("projection_dim must be positive")
        weights = [
            ((index * 7 + row * 3) % 11 - 5) / 10.0
            for row in range(3)
            for index in range(dimension)
        ]
        nodes.append(
            _node(
                "Constant",
                [],
                ["projection_weight"],
                name="constant_weight",
                attributes=[_attribute_tensor("value", _float32_tensor([3, dimension], weights))],
            )
        )
        nodes.append(
            _node(
                "MatMul",
                ["flat", "projection_weight"],
                ["projected"],
                name="project_channels",
            )
        )
        feature_source = "projected"
    needs_cast = output_elem_type != _FLOAT32
    final_producer = (
        "pre_output" if (needs_cast or dynamic_reshape_suffix is not None) else output_name
    )
    if task_type == "retrieval":
        nodes.append(
            _node(
                "LpNormalization",
                [feature_source],
                [final_producer],
                name="l2_normalize",
            )
        )
    else:
        nodes.append(_node("Identity", [feature_source], [final_producer], name="identity"))
    if dynamic_reshape_suffix is not None:
        dynamic_output = "post_dynamic" if needs_cast else output_name
        nodes.extend(
            _dynamic_target_nodes(
                0,
                input_name,
                final_producer,
                dynamic_output,
                concrete_suffix=dynamic_reshape_suffix,
            )
        )
        final_producer = dynamic_output
    if needs_cast:
        nodes.append(_cast_node(0, final_producer, output_name, output_elem_type))

    graph = bytearray()
    for node in nodes:
        graph += _bytes_field(1, node)
    graph += _str_field(2, "dvx_fixture")
    graph += _bytes_field(11, _value_info(input_name, input_dims))
    graph += _bytes_field(12, _value_info(output_name, output_dims, output_elem_type))

    model = bytearray()
    model += _varint_field(1, ir_version)
    model += _str_field(2, producer)
    model += _str_field(3, "0.1")
    model += _bytes_field(7, bytes(graph))
    model += _bytes_field(8, _str_field(1, "") + _varint_field(2, int(opset)))
    for key, value in metadata_props:
        model += _bytes_field(14, _metadata_prop(str(key), str(value)))
    return bytes(model)


def _multi_output_model_bytes(
    *,
    input_dims: Sequence[object],
    metadata_props: Iterable[Tuple[str, str]],
    outputs_spec: Sequence[dict],
    input_name: str,
    opset: int,
    ir_version: int,
    producer: str,
    output_elem_type: int = _FLOAT32,
) -> bytes:
    """多输出/自定义输出小图：``identity``（图像直通）或 ``bias``（常量广播）。

    ``bias`` 输出 = ``GlobalAveragePool -> Flatten`` 与零权重矩阵相乘后加一个
    batch 广播的常量偏置，因此数值完全确定且与输入无关（避免浮点漂移引入
    并列翻转）；``reshape`` 非空时再接 ``Reshape`` 成 ``[0, C, h, w]``。

    ``dynamic`` 输出与 ``bias`` 相同，但目标形状由 ``Shape(input)`` 的 batch 维与
    常量后缀动态拼接后 ``Reshape``；ORT 无法静态推断这些维，因此图里声明的符号
    输出维会保留在 ``get_outputs()`` 中（用于真实覆盖符号输出维加载）。
    """
    nodes = [
        _node("GlobalAveragePool", [input_name], ["pooled"], name="global_average_pool"),
        _node(
            "Flatten",
            ["pooled"],
            ["flat"],
            name="flatten",
            attributes=[_attribute_int("axis", 1)],
        ),
    ]
    output_infos: list[Tuple[str, Sequence[object]]] = []
    for index, spec in enumerate(outputs_spec):
        kind = spec["kind"]
        name = str(spec["name"])
        dims = list(spec["dims"])
        needs_cast = output_elem_type != _FLOAT32
        producer = f"precast_{index}" if needs_cast else name
        if kind == "identity":
            nodes.append(_node("Identity", [input_name], [producer], name=f"identity_{index}"))
        elif kind in ("bias", "dynamic"):
            bias = [float(value) for value in spec["bias"]]
            width = len(bias)
            nodes.append(
                _node(
                    "Constant",
                    [],
                    [f"weight_{index}"],
                    name=f"constant_weight_{index}",
                    attributes=[
                        _attribute_tensor("value", _float32_tensor([3, width], [0.0] * (3 * width)))
                    ],
                )
            )
            nodes.append(
                _node(
                    "MatMul",
                    ["flat", f"weight_{index}"],
                    [f"projected_{index}"],
                    name=f"project_channels_{index}",
                )
            )
            nodes.append(
                _node(
                    "Constant",
                    [],
                    [f"bias_{index}"],
                    name=f"constant_bias_{index}",
                    attributes=[_attribute_tensor("value", _float32_tensor([1, width], bias))],
                )
            )
            nodes.append(
                _node(
                    "Add",
                    [f"projected_{index}", f"bias_{index}"],
                    [f"biased_{index}"],
                    name=f"add_bias_{index}",
                )
            )
            reshape = spec.get("reshape")
            if kind == "dynamic":
                nodes.extend(
                    _dynamic_target_nodes(
                        index,
                        input_name,
                        f"biased_{index}",
                        producer,
                        concrete_suffix=spec["concrete"][1:],
                    )
                )
            elif reshape:
                shape = [int(value) for value in reshape]
                nodes.append(
                    _node(
                        "Constant",
                        [],
                        [f"shape_{index}"],
                        name=f"constant_shape_{index}",
                        attributes=[_attribute_tensor("value", _int64_tensor([len(shape)], shape))],
                    )
                )
                nodes.append(
                    _node(
                        "Reshape",
                        [f"biased_{index}", f"shape_{index}"],
                        [producer],
                        name=f"reshape_{index}",
                    )
                )
            else:
                nodes.append(
                    _node("Identity", [f"biased_{index}"], [producer], name=f"identity_{index}")
                )
        else:  # pragma: no cover - 测试夹具参数错误
            raise ValueError(f"unsupported fixture output kind: {kind!r}")
        if needs_cast:
            nodes.append(_cast_node(index, producer, name, output_elem_type))
        output_infos.append((name, dims))

    graph = bytearray()
    for node in nodes:
        graph += _bytes_field(1, node)
    graph += _str_field(2, "dvx_fixture")
    graph += _bytes_field(11, _value_info(input_name, input_dims))
    for name, dims in output_infos:
        graph += _bytes_field(12, _value_info(name, dims, output_elem_type))

    model = bytearray()
    model += _varint_field(1, ir_version)
    model += _str_field(2, producer)
    model += _str_field(3, "0.1")
    model += _bytes_field(7, bytes(graph))
    model += _bytes_field(8, _str_field(1, "") + _varint_field(2, int(opset)))
    for key, value in metadata_props:
        model += _bytes_field(14, _metadata_prop(str(key), str(value)))
    return bytes(model)


__all__ = ["model_bytes"]
