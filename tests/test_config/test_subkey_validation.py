# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-049 回归测试：config schema 校验 model/data/loss/metrics 子键。
"""BUG-049 回归测试：config schema 校验 model/data/loss/metrics 子键。

背景：``validate_schema`` 此前只校验一层键（顶层 + training/checkpoint/early_stopping/
ema），``model`` / ``data`` / ``loss`` / ``metrics`` 的子键**完全不校验** ——
``model.num_class``、``data.roots``、``loss.weiight``、``metrics.accuraccy`` 这类拼写
错误会被静默忽略/透传，训练照跑但行为与配置不符。

修复后的契约：

- 四个 section 的未知键 → ``ConfigError``（消息含错误键，hint 给出合法键/注册名/拼写建议）；
- 组件专属参数是**动态白名单**：按 ``type``/``name`` 从注册表取目标类，用
  ``inspect.signature`` 得到可接受参数；``backbone``/``neck``/``head``/``heads``/
  ``aux_head``/``layers(stages)`` 递归校验；
- 组件类声明 ``**kwargs`` 时未知键只告警（避免误伤合法扩展），不报错；
- 官方 ``configs/**`` 全部可训练配置构建零 error / 零 warning；
- 校验依赖组件注册表：本文件显式导入 ``dvisionix.models`` / ``dvisionix.metrics``
  填充注册表（训练入口本身必然已导入它们）。
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 触发 MODELS/BACKBONES/NECKS/HEADS/LAYERS/LOSSES/METRICS 注册（动态白名单的数据来源）
import dvisionix.metrics  # noqa: E402,F401
import dvisionix.models  # noqa: E402,F401
from dvisionix.config import Config  # noqa: E402
from dvisionix.config.schema import TASK_TYPES  # noqa: E402
from dvisionix.errors import ConfigError  # noqa: E402

pytestmark = pytest.mark.unit


def _config(**overrides) -> dict:
    """最小合法分类配置（可直接被 Config.validate_schema 接受）。"""
    payload = {
        "task_type": "classification",
        "model": {"type": "isolated_simple_cnn", "num_classes": 4, "in_channels": 3},
        "data": {"image_size": 32, "dataset": "synthetic"},
        "training": {"num_epochs": 1, "batch_size": 2},
    }
    payload.update(overrides)
    return payload


def _validate(payload) -> list:
    cfg = Config(payload)
    return cfg.validate_schema(cfg.get("task_type"))


# ---------------------------------------------------------------------------
# 四个 section 的拼写错误必须报错（修复前静默通过）
# ---------------------------------------------------------------------------


class TestUnknownSubkeysRaise:
    def test_model_typo_raises(self):
        with pytest.raises(ConfigError, match="num_class"):
            _validate(_config(model={"type": "isolated_simple_cnn", "num_class": 4}))

    def test_model_typo_hint_suggests_correct_key(self):
        with pytest.raises(ConfigError) as excinfo:
            _validate(_config(model={"type": "isolated_simple_cnn", "num_class": 4}))
        assert "num_classes" in (excinfo.value.hint or "")

    def test_data_typo_raises(self):
        with pytest.raises(ConfigError, match="roots"):
            _validate(_config(data={"image_size": 32, "roots": "./data"}))

    def test_data_typo_hint_suggests_correct_key(self):
        with pytest.raises(ConfigError) as excinfo:
            _validate(_config(data={"image_size": 32, "imag_size": 64}))
        assert "image_size" in (excinfo.value.hint or "")

    def test_loss_typo_raises(self):
        with pytest.raises(ConfigError, match="weiight"):
            _validate(_config(loss={"type": "cross_entropy", "weiight": 0.5}))

    def test_loss_typo_hint_suggests_correct_key(self):
        with pytest.raises(ConfigError) as excinfo:
            _validate(_config(loss={"type": "cross_entropy", "weiight": 0.5}))
        assert "weight" in (excinfo.value.hint or "")

    def test_metrics_typo_raises(self):
        # BUG-030 映射形态：{指标名: 参数}
        with pytest.raises(ConfigError, match="accuraccy"):
            _validate(_config(metrics={"accuraccy": {}}))

    def test_metrics_typo_in_list_form_raises(self):
        with pytest.raises(ConfigError, match="accuraccy"):
            _validate(_config(metrics=[{"type": "accuraccy"}]))

    def test_unknown_metric_parameter_raises(self):
        with pytest.raises(ConfigError, match="ignore_indx"):
            _validate(_config(metrics=[{"type": "mean_iou", "ignore_indx": 255}]))


# ---------------------------------------------------------------------------
# 嵌套组件递归校验
# ---------------------------------------------------------------------------


def _detector_model(**head_overrides):
    head = {"type": "yolo_head", "num_classes": 3, "strides": [8, 16, 32]}
    head.update(head_overrides)
    return {
        "type": "yolo",
        "num_classes": 3,
        "backbone": {
            "type": "timm_backbone",
            "name": "resnet18",
            "pretrained": False,
            "features_only": True,
            "out_indices": [1, 2, 3, 4],
        },
        "neck": {"type": "fpn", "out_channels": 64},
        "head": head,
    }


class TestNestedComponentSubkeys:
    def test_backbone_typo_raises(self):
        model = _detector_model()
        model["backbone"]["in_channel"] = 3  # 正确键是 in_channels
        with pytest.raises(ConfigError, match="backbone.in_channel"):
            _validate(_config(model=model))

    def test_head_typo_raises(self):
        with pytest.raises(ConfigError, match="head.num_class"):
            _validate(_config(model=_detector_model(num_class=3)))

    def test_unknown_backbone_type_raises_with_registered_names(self):
        model = _detector_model()
        model["backbone"] = {"type": "no_such_backbone"}
        with pytest.raises(ConfigError) as excinfo:
            _validate(_config(model=model))
        assert "timm_backbone" in (excinfo.value.hint or "")

    def test_stages_layers_are_validated(self):
        model = {
            "type": "yolo",
            "num_classes": 3,
            "backbone": {
                "type": "sequential_backbone",
                "features_only": True,
                "stages": [
                    [{"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "strid": 2}]
                ],
            },
            "head": {"type": "yolo_head", "num_classes": 3, "strides": [4]},
        }
        with pytest.raises(ConfigError, match="strid"):
            _validate(_config(model=model))


# ---------------------------------------------------------------------------
# 选择器/类型错误
# ---------------------------------------------------------------------------


class TestComponentSelectorErrors:
    def test_unknown_model_type_raises_with_hint(self):
        with pytest.raises(ConfigError) as excinfo:
            _validate(_config(model={"type": "no_such_model", "num_classes": 3}))
        assert "isolated_simple_cnn" in (excinfo.value.hint or "")

    def test_missing_model_type_raises(self):
        with pytest.raises(ConfigError, match="type"):
            _validate(_config(model={"num_classes": 3}))

    def test_unknown_loss_type_raises(self):
        with pytest.raises(ConfigError, match="no_such_loss"):
            _validate(_config(loss={"type": "no_such_loss"}))

    def test_unknown_metric_type_raises(self):
        with pytest.raises(ConfigError, match="no_such_metric"):
            _validate(_config(metrics={"type": "no_such_metric"}))


# ---------------------------------------------------------------------------
# 动态白名单：真实参数必须放行（含 list/dict 形态与嵌套 heads）
# ---------------------------------------------------------------------------


class TestDynamicWhitelistAcceptsRealParams:
    def test_detector_with_backbone_neck_head(self):
        assert _validate(_config(model=_detector_model())) == []

    def test_sequential_backbone_stages(self):
        model = {
            "type": "yolo",
            "num_classes": 3,
            "backbone": {
                "type": "sequential_backbone",
                "features_only": True,
                "stages": [
                    [{"type": "conv_norm_act", "in_channels": 3, "out_channels": 16, "stride": 2}],
                    {"type": "csp_layer", "in_channels": 16, "out_channels": 32, "num_blocks": 1},
                ],
            },
            "head": {"type": "yolo_head", "num_classes": 3, "strides": [4, 8]},
        }
        assert _validate(_config(model=model)) == []

    def test_segmentation_model_head_params(self):
        model = {
            "type": "segmentation_model",
            "num_classes": 4,
            "backbone": {"type": "mit_backbone", "embed_dims": [32, 64, 128], "depths": [1, 1, 1]},
            "head": {"type": "segformer_head", "num_classes": 4, "channels": 64},
        }
        assert _validate(_config(task_type="segmentation", model=model)) == []

    def test_multi_task_heads_mapping(self):
        model = {
            "type": "multi_task_classifier",
            "backbone": {"type": "mobilenetv3_backbone", "features_only": False},
            "heads": {
                "licence": {"type": "cls_head", "num_classes": 3},
                # 兼容语义：heads 值未写 type 时默认 cls_head
                "logo": {"num_classes": 2},
            },
        }
        cfg = _config(task_type="multi_task_classification", model=model)
        assert _validate(cfg) == []

    def test_loss_and_metrics_real_params(self):
        assert (
            _validate(
                _config(
                    loss={"type": "cross_entropy", "ignore_index": 255, "label_smoothing": 0.1},
                    metrics=[
                        {"type": "accuracy"},
                        {"type": "mean_iou", "ignore_index": 255},
                        {"f1_score": {"average": "macro"}},
                        "precision",
                    ],
                )
            )
            == []
        )

    def test_model_level_extension_key_on_model_is_still_error(self):
        """模型类虽声明 **kwargs，但第一方模型的 **kwargs 会静默丢弃 → 仍然报错。"""
        with pytest.raises(ConfigError, match="unused_key"):
            _validate(
                _config(model={"type": "isolated_simple_cnn", "num_classes": 4, "unused_key": 1})
            )


# ---------------------------------------------------------------------------
# **kwargs 组件：未知键只告警，不报错
# ---------------------------------------------------------------------------


class TestKwargsComponentsWarnOnly:
    def test_head_with_kwargs_warns_not_errors(self):
        head = {
            "type": "dino_head",
            "num_classes": 3,
            "d_model": 64,
            "num_queries": 20,
            "num_encoder_layers": 1,
            "num_decoder_layers": 2,
            "num_heads": 4,
            "num_points": 2,
            "topk": 10,
            "extension_key": 1,
        }
        warnings = _validate(_config(model=_detector_model()))
        assert warnings == []
        model = {
            "type": "dinodetr",
            "num_classes": 3,
            "backbone": {
                "type": "sequential_backbone",
                "features_only": True,
                "stages": [[{"type": "conv_norm_act", "in_channels": 3, "out_channels": 8}]],
            },
            "head": head,
        }
        warnings = _validate(_config(task_type="detection", model=model))
        assert any("extension_key" in warning for warning in warnings)


# ---------------------------------------------------------------------------
# 官方配置零误报（DoD）
# ---------------------------------------------------------------------------

CONFIGS_ROOT = os.path.join(ROOT, "configs")

#: ``configs/datasets/`` 是 DVX 数据规格示例（不是训练配置），不参与；
#: ``hparam_search.yaml`` 由 tools/hparam_search.py 消费且没有 task_type，也不参与。
#: ``configs/examples/`` 与 ``linear_eval.yaml`` 虽然需要外部数据/权重才能训练，但
#: 它们是合法训练配置，**必须**参与 schema 零误报门禁。
_NON_TRAINING_DIR_PREFIXES = ("datasets/",)
_TEMPLATE_CONFIGS = frozenset({"classification/hparam_search.yaml"})


def _discover_official_configs() -> list:
    found = []
    for dirpath, _dirnames, filenames in os.walk(CONFIGS_ROOT):
        for name in sorted(filenames):
            if not name.endswith(".yaml"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, name), CONFIGS_ROOT).replace(os.sep, "/")
            if rel in _TEMPLATE_CONFIGS or rel.startswith(_NON_TRAINING_DIR_PREFIXES):
                continue
            found.append(rel)
    return sorted(found)


OFFICIAL_CONFIGS = _discover_official_configs()


def test_official_config_discovery_is_sane():
    assert len(OFFICIAL_CONFIGS) >= 15, OFFICIAL_CONFIGS


@pytest.mark.parametrize("rel", OFFICIAL_CONFIGS, ids=lambda rel: rel.replace("/", "__"))
def test_official_configs_have_zero_schema_errors_or_warnings(rel):
    cfg = Config.from_yaml(os.path.join(CONFIGS_ROOT, rel))
    task_type = cfg.get("task_type")
    assert task_type in TASK_TYPES, f"{rel}: task_type={task_type!r}"
    assert cfg.validate_schema(task_type) == [], f"{rel}: 官方配置不得有 schema 告警"


def test_unknown_training_key_still_warns_for_backward_compatibility():
    """训练段未知键保持旧语义：只告警（BUG-049 只收紧四个组件 section）。"""
    warnings = _validate(_config(training={"num_epochs": 1, "num_epcohs": 2}))
    assert any("num_epcohs" in warning for warning in warnings)


def test_fresh_process_validate_schema_catches_typo_without_manual_imports():
    """直接调用 Config.validate_schema 也必须生效（首次校验按需加载组件注册表）。"""
    import subprocess

    code = (
        "from dvisionix.config import Config\n"
        "from dvisionix.errors import ConfigError\n"
        "payload = {'task_type': 'classification',\n"
        "            'model': {'type': 'linear_classifier', 'num_class': 4}}\n"
        "try:\n"
        "    Config(payload).validate_schema('classification')\n"
        "except ConfigError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
