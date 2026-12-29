# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-T D/T 交界只读接缝与类策略门控的契约单测。
"""S1-T D/T boundary + class policy gating tests (no data code modified)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dvisionix.errors import TaskDataMismatchError
from dvisionix.extensions import ClassPolicy
from dvisionix.training.contract import check_task_data, check_task_model

pytestmark = pytest.mark.unit


def _task(*, accepted=(), annotations=(), class_policy="none"):
    descriptor = SimpleNamespace(
        name="ext_bridge",
        accepted_data_types=tuple(accepted),
        required_annotations=tuple(annotations),
        class_policy=ClassPolicy(class_policy),
    )
    return SimpleNamespace(
        extension_descriptor=descriptor,
        accepted_data_types=tuple(accepted),
        required_annotations=tuple(annotations),
        accepted_model_tasks=(),
    )


def _dvx_dataset(data_type="classification", annotations=("labels",)):
    semantics = SimpleNamespace(data_type=data_type, annotations=tuple(annotations))
    return SimpleNamespace(
        canonical=SimpleNamespace(data_semantics=semantics),
        data_type=data_type,
        num_classes=2,
    )


def test_extension_dvx_requires_explicit_semantics():
    with pytest.raises(TaskDataMismatchError, match="必须显式声明语义"):
        check_task_data(_task(), _dvx_dataset())


def test_extension_dvx_rejects_unaccepted_data_type():
    with pytest.raises(TaskDataMismatchError, match="不接受 DVX 派生"):
        check_task_data(
            _task(accepted=("detection",), annotations=("labels",)),
            _dvx_dataset(data_type="classification"),
        )


def test_extension_dvx_requires_all_annotations():
    with pytest.raises(TaskDataMismatchError, match="需要的 DVX 标注"):
        check_task_data(
            _task(accepted=("classification",), annotations=("labels", "boxes")),
            _dvx_dataset(annotations=("labels",)),
        )


def test_extension_dvx_accepts_declared_data_type_and_annotations():
    check_task_data(
        _task(accepted=("classification",), annotations=("labels",)),
        _dvx_dataset(),
    )
    # The same seam works when data_semantics is exposed directly on the dataset.
    direct = SimpleNamespace(
        data_semantics=SimpleNamespace(data_type="classification", annotations=("labels",)),
        data_type="classification",
    )
    check_task_data(_task(accepted=("classification",), annotations=("labels",)), direct)


def test_extension_custom_dataset_keeps_progressive_contract():
    # No data_type/data_semantics: progressive non-DVX path stays allowed.
    check_task_data(_task(accepted=("detection",)), SimpleNamespace())
    # Legacy data_type checks still apply for non-DVX datasets that expose one.
    with pytest.raises(TaskDataMismatchError, match="不匹配"):
        check_task_data(
            _task(accepted=("detection",)),
            SimpleNamespace(data_type="classification"),
        )


def test_class_policy_none_skips_class_space_check_but_required_does_not():
    model = SimpleNamespace(num_classes=3, supported_tasks=())
    dataset = SimpleNamespace(num_classes=4, data_type="classification")
    # Pair-like none: model/data num_classes may exist but are not compared.
    check_task_model(_task(class_policy="none"), model, dataset)
    # required: the original class-space check still catches mismatch.
    with pytest.raises(TaskDataMismatchError, match="类别数"):
        check_task_model(_task(class_policy="required"), model, dataset)
    # optional/per_task still enable class supervision checks.
    with pytest.raises(TaskDataMismatchError, match="类别数"):
        check_task_model(_task(class_policy="optional"), model, dataset)
