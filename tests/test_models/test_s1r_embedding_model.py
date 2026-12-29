# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: S1-R embedding_model 受控组合、向量/头隔离与严格规格正反例。
"""S1-R embedding_model tests (vectors never invoke the training head)."""

import pytest
import torch

from dvisionix.errors import ConfigError
from dvisionix.models import MODELS, EmbeddingModel

pytestmark = pytest.mark.unit


def _backbone(features_only=True):
    return {
        "type": "mobilenetv3_backbone",
        "in_channels": 3,
        "features_only": features_only,
        "width_mult": 0.125,
    }


def _pooling():
    return [{"type": "select_level", "index": 5}, {"type": "global_avg_pool"}]


def _model_kwargs(**overrides):
    values = {
        "backbone": _backbone(),
        "pooling": _pooling(),
        "projection": {"type": "linear_projection", "out_features": 4},
        "normalize": {"type": "l2_normalize"},
    }
    values.update(overrides)
    return values


def test_embedding_model_registered_and_vector_forward_never_calls_head():
    assert "embedding_model" in MODELS and "EmbeddingModel" in MODELS
    model = EmbeddingModel(
        head={"type": "cls_head"},
        num_classes=2,
        **_model_kwargs(),
    )
    assert model.embedding_dim == 4
    assert model.num_classes == 2 and model.head.num_classes == 2

    backbone_calls = []
    head_calls = []
    handle_b = model.backbone.register_forward_hook(lambda *args: backbone_calls.append(1))
    handle_h = model.head.register_forward_hook(lambda *args: head_calls.append(1))
    try:
        images = torch.randn(2, 3, 32, 32)
        vector = model(images)
        assert vector.shape == (2, 4) and head_calls == [] and len(backbone_calls) == 1
        assert torch.allclose(torch.linalg.norm(vector, dim=1), torch.ones(2), atol=1e-5)
        embedded = model.embed(images)
        assert torch.allclose(vector, embedded)
        assert head_calls == [] and len(backbone_calls) == 2

        labels = torch.tensor([0, 1], dtype=torch.long)
        logits = model.forward_with_head(images, labels=labels)
        assert logits.shape == (2, 2)
        assert head_calls == [1] and len(backbone_calls) == 3
    finally:
        handle_b.remove()
        handle_h.remove()


def test_embedding_model_headless_is_valid_vector_model_but_not_supervised():
    model = EmbeddingModel(**_model_kwargs())
    assert not hasattr(model, "num_classes")
    model.eval()
    vector = model(torch.randn(2, 3, 32, 32))
    assert vector.shape == (2, 4)
    assert torch.allclose(torch.linalg.norm(vector, dim=1), torch.ones(2), atol=1e-5)
    with pytest.raises(ConfigError, match="没有 head"):
        model.forward_with_head(torch.randn(2, 3, 32, 32), labels=torch.tensor([0, 1]))


def test_embedding_model_rejects_multilevel_without_explicit_select_level():
    with pytest.raises(ConfigError, match="单级|num_levels|连接检查"):
        EmbeddingModel(**_model_kwargs(pooling={"type": "global_avg_pool"}))


def test_embedding_model_requires_explicit_l2_normalize():
    with pytest.raises(ConfigError, match="L2 归一化|连接检查"):
        EmbeddingModel(
            **_model_kwargs(normalize={"type": "identity"}),
        )


def test_embedding_model_rejects_backbone_component_in_wrong_field():
    with pytest.raises(ConfigError, match="backbone 注册组件|连接检查"):
        EmbeddingModel(**_model_kwargs(backbone={"type": "global_avg_pool"}))


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"head": {"type": "cls_head"}}, "必须提供 num_classes"),
        ({"num_classes": 2}, "必须同时提供 head"),
        (
            {"head": {"type": "cls_head", "num_classes": 3}, "num_classes": 2},
            "不一致",
        ),
    ],
)
def test_embedding_model_rejects_inconsistent_head_and_classes(overrides, match):
    with pytest.raises(ConfigError, match=match):
        EmbeddingModel(**_model_kwargs(**overrides))


def test_embedding_model_accepts_head_declared_num_classes_without_top_level():
    kwargs = _model_kwargs()
    kwargs["head"] = {"type": "cls_head", "num_classes": 3}
    model = EmbeddingModel(**kwargs)
    assert model.num_classes == 3 and model.head.num_classes == 3
    logits = model.forward_with_head(torch.randn(2, 3, 32, 32), labels=torch.tensor([0, 1]))
    assert logits.shape == (2, 3)


def test_embedding_model_rejects_explicit_wrong_head_input_dimension_at_construction():
    with pytest.raises(ConfigError, match="expected=4, actual=99"):
        EmbeddingModel(**_model_kwargs(head={"type": "cls_head", "in_channels": 99}, num_classes=2))
    with pytest.raises(ConfigError, match="expected=4, actual=99"):
        EmbeddingModel(
            **_model_kwargs(head={"type": "arcface_head", "in_channels": 99}, num_classes=2)
        )


def test_embedding_model_head_input_dimension_defaults_and_matches_vector_width():
    cls_model = EmbeddingModel(**_model_kwargs(head={"type": "cls_head"}, num_classes=2))
    first_linear = next(m for m in cls_model.head.modules() if isinstance(m, torch.nn.Linear))
    assert first_linear.in_features == cls_model.embedding_dim == 4
    mat_model = EmbeddingModel(
        **_model_kwargs(head={"type": "arcface_head", "in_channels": 4}, num_classes=2)
    )
    assert tuple(mat_model.head.weight.shape) == (2, 4)
    # Headless vector model still never creates a head or a fake input dimension.
    headless = EmbeddingModel(**_model_kwargs())
    assert headless.head is None and headless(torch.randn(2, 3, 32, 32)).shape == (2, 4)
