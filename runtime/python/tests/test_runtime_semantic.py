# -*- coding: utf-8 -*-
"""``semantic_argmax_nearest`` 图外解码定向单测（手算 raw；契约 §3 分割规则）。"""

from __future__ import annotations

import numpy as np
import pytest

from dvx_runtime import _semantic
from dvx_runtime._errors import DVXRuntimeError

CLASSES = ["a", "b", "c"]


def _one_hot(class_map: np.ndarray, class_count: int) -> np.ndarray:
    """把 H×W 类别图编码为 [1,C,H,W] logits（正确类 logit=5，其余 0）。"""
    class_map = np.asarray(class_map, dtype=np.int64)
    logits = np.zeros((1, class_count) + class_map.shape, dtype=np.float32)
    for class_id in range(class_count):
        logits[0, class_id][class_map == class_id] = np.float32(5.0)
    return logits


def _decode(raw, *, original_hws, size=None, classes=CLASSES):
    return _semantic.decode_batch(
        raw,
        params={},
        classes=None if classes is None else list(classes),
        first_index=0,
        original_hws=[list(item) for item in original_hws],
        size=int(size if size is not None else raw.shape[-1]),
    )


def test_argmax_then_nearest_resize_for_odd_non_square_original():
    class_map = np.array([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]])
    raw = _one_hot(class_map, 3)
    # H=5 rows -> floor(dst*4/5) = [0,0,1,2,3]
    # W=3 cols -> floor(dst*4/3) = [0,1,2]
    result = _decode(raw, original_hws=((5, 3),))
    assert result == [
        {
            "mask": [
                [0, 1, 2],
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [0, 1, 2],
            ]
        }
    ]


def test_downsample_and_non_square_sizes_use_floor_index():
    class_map = np.array([[0, 2], [1, 1]])
    raw = _one_hot(class_map, 3)
    # S=2 -> H=3,W=3: rows [0,0,1], cols [0,0,1]
    result = _decode(raw, original_hws=((3, 3),), size=2)
    assert result == [{"mask": [[0, 0, 2], [0, 0, 2], [1, 1, 1]]}]
    # rows floor(dst*2/1)? original 1x1 -> single source index 0
    assert _decode(raw, original_hws=((1, 1),), size=2) == [{"mask": [[0]]}]


def test_argmax_tie_takes_lowest_class_id_and_does_not_resize_logits():
    # (0,0): classes 0/1 tie -> 0; (0,1): classes 1/2 tie -> 1;
    # (1,0): classes 0/2 tie -> 0; (1,1): all equal -> 0.
    raw = np.zeros((1, 3, 2, 2), dtype=np.float32)
    raw[0, :, 0, 0] = [1.0, 1.0, 0.0]
    raw[0, :, 0, 1] = [0.0, 1.0, 1.0]
    raw[0, :, 1, 0] = [1.0, 0.0, 1.0]
    raw[0, :, 1, 1] = [2.0, 2.0, 2.0]
    result = _decode(raw, original_hws=((2, 2),), size=2)
    assert result == [{"mask": [[0, 1], [0, 0]]}]


def test_all_equal_logits_map_entire_mask_to_class_zero():
    raw = np.full((1, 3, 2, 2), 0.25, dtype=np.float32)
    result = _decode(raw, original_hws=((3, 3),), size=2)
    assert result == [{"mask": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}]


def test_per_sample_original_hw_in_one_batch():
    class_map = np.array([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]])
    raw = np.concatenate([_one_hot(class_map, 3), _one_hot(class_map, 3)], axis=0)
    result = _decode(raw, original_hws=((2, 3), (3, 2)))
    # H=2 rows: floor([0,4]/2)=[0,2]; W=3 cols=[0,1,2]
    assert result[0] == {"mask": [[0, 1, 2], [2, 0, 1]]}
    # H=3 rows: floor([0,4,8]/3)=[0,1,2]; W=2 cols: floor([0,4]/2)=[0,2]
    assert result[1] == {"mask": [[0, 2], [1, 0], [2, 1]]}


def test_rejects_channel_class_mismatch_non_finite_and_bad_shapes():
    raw = _one_hot(np.zeros((4, 4), dtype=np.int64), 3)
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, original_hws=((4, 4),), classes=["a", "b"])
    assert excinfo.value.stage == "postprocess"
    assert excinfo.value.field == "raw.output"

    bad = raw.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(bad, original_hws=((4, 4),))
    assert excinfo.value.field == "raw.output"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, original_hws=((4, 4),), size=5)
    assert excinfo.value.field == "raw.output"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, original_hws=((4, 4), (4, 4)))
    assert excinfo.value.field == "original_hw"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, original_hws=((4, 0),))
    assert excinfo.value.field == "original_hw"

    with pytest.raises(DVXRuntimeError) as excinfo:
        _decode(raw, original_hws=((4, 4),), classes=None)
    assert excinfo.value.field == "resources/classes.json"
