# -*- coding: utf-8 -*-
"""rgb_stretch/v1：像素解码、几何与归一化（图外预处理）。

只使用 cv2 的无 GUI 接口（``imread``/``cvtColor``/``resize``）；路径按
``IMREAD_COLOR`` 读取后 BGR→RGB，数组按 RGB 解释，不猜 BGR。无 letterbox/pad/
增强；分类/多任务的同尺寸中心裁剪是恒等操作（尺寸恒等，直接返回）。数值运算
顺序与训练/推理的 ``ImageNormalize`` / ``_RetrievalImageTransform`` 一致（float32，
普通任务乘 ``1/255``，检索除 ``255.0``）。
"""

from __future__ import annotations

import os
from typing import Any, Tuple

import cv2
import numpy as np

from ._errors import DVXRuntimeError
from ._schema import fail

__all__ = ["decode_rgb_image_bytes", "load_rgb_image", "preprocess_rgb", "stack_batch"]

_PATH_TYPES = (str, os.PathLike)


def _image_field(index: int) -> str:
    return f"images[{index}]"


def load_rgb_image(image: Any, *, index: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """把有序输入（路径或 RGB uint8 HWC 数组）转成连续 RGB uint8 HWC 与原始 (H,W)。

    Raises:
        DVXRuntimeError: 类型/通道/dtype/尺寸非法或读图失败。
    """
    field = _image_field(index)
    if isinstance(image, _PATH_TYPES):
        try:
            text = os.fspath(image)
        except (TypeError, ValueError, OSError) as exc:  # pragma: no cover - 防御异常 PathLike
            raise DVXRuntimeError(
                "image path could not be resolved",
                stage="predict",
                field=field,
                sample_index=index,
                expected="str/os.PathLike path",
                actual=type(image).__name__,
                hint="pass a local readable PNG/JPEG path",
            ) from exc
        if isinstance(text, bytes):
            fail(
                "bytes paths are not supported",
                stage="predict",
                field=field,
                sample_index=index,
                expected="str/os.PathLike path",
                actual="bytes",
                hint="pass a decoded string path",
            )
        if not text:
            fail(
                "empty image path",
                stage="predict",
                field=field,
                sample_index=index,
                expected="non-empty path",
                actual="",
            )
        try:
            array = cv2.imread(text, cv2.IMREAD_COLOR)
            if array is None:
                fail(
                    "failed to read image",
                    stage="predict",
                    field=field,
                    sample_index=index,
                    expected="readable PNG/JPEG image",
                    actual=text,
                    hint="confirm the file exists and is a supported local image",
                )
            rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        except DVXRuntimeError:
            raise
        except Exception as exc:  # cv2.error / OSError / 解码异常都不泄漏原生异常
            fail(
                "failed to read image",
                stage="predict",
                field=field,
                sample_index=index,
                expected="readable PNG/JPEG image",
                actual=f"{text}: {type(exc).__name__}: {exc}",
                hint="confirm the file exists and is a supported local image",
            )
        rgb = np.ascontiguousarray(rgb)
        return rgb, (int(rgb.shape[0]), int(rgb.shape[1]))

    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            fail(
                "image array must be uint8",
                stage="predict",
                field=field,
                sample_index=index,
                expected="numpy uint8",
                actual=str(image.dtype),
                hint="pass RGB uint8 HWC (do not convert to float before predict)",
            )
        if image.ndim != 3 or image.shape[2] != 3:
            fail(
                "image array must be RGB uint8 HWC with 3 channels",
                stage="predict",
                field=field,
                sample_index=index,
                expected="shape (H, W, 3)",
                actual=tuple(image.shape),
                hint="pass a three-channel RGB array; no grayscale/BGR guessing",
            )
        height, width = int(image.shape[0]), int(image.shape[1])
        if height <= 0 or width <= 0:
            fail(
                "image array has an empty spatial dimension",
                stage="predict",
                field=field,
                sample_index=index,
                expected="H > 0 and W > 0",
                actual=(height, width),
            )
        return np.ascontiguousarray(image), (height, width)

    fail(
        "unsupported image input type",
        stage="predict",
        field=field,
        sample_index=index,
        expected="path-like or RGB uint8 HWC numpy array",
        actual=type(image).__name__,
        hint="pass local image paths or RGB uint8 arrays",
    )


def decode_rgb_image_bytes(
    data: Any, *, index: int, stage: str, field: str
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """把已校验的图像字节按 ``cv2.imdecode(..., IMREAD_COLOR)`` 解码为 RGB uint8 HWC。

    供 ``verify`` 使用：图像字节在 load 时已按包内摘要校验并保存在内存中，因此
    verify 不依赖 cwd、不按路径重读、也不受加载后磁盘替换/移包影响。

    Raises:
        DVXRuntimeError: 空字节、非图像字节或解码失败；cv2/numpy 异常不泄漏。
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        fail(
            "image payload must be bytes",
            stage=stage,
            field=field,
            sample_index=index,
            expected="non-empty PNG/JPEG bytes",
            actual=type(data).__name__,
        )
    payload = bytes(data)
    if not payload:
        fail(
            "image payload is empty",
            stage=stage,
            field=field,
            sample_index=index,
            expected="non-empty PNG/JPEG bytes",
            actual="0 bytes",
            hint="verification images must be checksummed non-empty image files",
        )
    try:
        buffer = np.frombuffer(payload, dtype=np.uint8)
        bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or bgr.shape[0] <= 0
            or bgr.shape[1] <= 0
        ):
            fail(
                "verification image bytes are not a decodable image",
                stage=stage,
                field=field,
                sample_index=index,
                expected="PNG/JPEG bytes decodable to RGB uint8 HWC",
                actual="decoder returned no RGB image",
                hint="the checksummed verification image must be a supported image file",
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except DVXRuntimeError:
        raise
    except Exception as exc:  # cv2.error / numpy 异常统一为 verify 诊断
        fail(
            "verification image bytes are not a decodable image",
            stage=stage,
            field=field,
            sample_index=index,
            expected="PNG/JPEG bytes decodable to RGB uint8 HWC",
            actual=f"{type(exc).__name__}: {exc}",
            hint="the checksummed verification image must be a supported image file",
        )
    rgb = np.ascontiguousarray(rgb)
    return rgb, (int(rgb.shape[0]), int(rgb.shape[1]))


def preprocess_rgb(rgb: np.ndarray, preprocess: dict, *, index: int | None = None) -> np.ndarray:
    """按已校验的 ``rgb_stretch/v1`` 参数把 RGB uint8 HWC 变为 float32 CHW。

    返回值是 C 连续 float32 ``(3, S, S)``；不修改输入数组。
    """
    params = preprocess["params"]
    try:
        size_hw = params["size_hw"]
        target_h, target_w = int(size_hw[0]), int(size_hw[1])
        resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        if params["crop"].get("enabled"):
            # 契约固定：同尺寸中心裁剪为恒等；resize 后已严格为 (target_h, target_w)。
            if resized.shape[0] != target_h or resized.shape[1] != target_w:
                fail(
                    "identity center crop is not applicable to the resized image",
                    stage="predict",
                    field="preprocess.params.crop",
                    sample_index=index,
                    expected=[target_h, target_w],
                    actual=[int(resized.shape[0]), int(resized.shape[1])],
                )
        array = resized.astype(np.float32)
        scale = np.float32(params["scale"])
        if params["scale_op"] == "multiply":
            array = array * scale
        else:
            array = array / scale
        mean = np.asarray(params["mean"], dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(params["std"], dtype=np.float32).reshape(1, 1, 3)
        array = (array - mean) / std
        if not bool(np.isfinite(array).all()):
            fail(
                "preprocessed tensor contains non-finite values",
                stage="preprocess",
                field="preprocess",
                sample_index=index,
                expected="all finite float32 values",
                actual="non-finite values present",
            )
        chw = np.ascontiguousarray(array.transpose(2, 0, 1))
        return chw
    except DVXRuntimeError:
        raise
    except Exception as exc:  # pragma: no cover - 防御 cv2/numpy 异常
        raise DVXRuntimeError(
            "preprocessing failed",
            stage="preprocess",
            field="preprocess",
            sample_index=index,
            expected="valid rgb_stretch/v1 parameters and RGB uint8 input",
            actual=f"{type(exc).__name__}: {exc}",
        ) from exc


def stack_batch(tensors: list[np.ndarray]) -> np.ndarray:
    """把同形状 float32 CHW 列表堆成 C 连续 NCHW；不拷贝时也保证连续。"""
    return np.ascontiguousarray(np.stack(tensors, axis=0))
