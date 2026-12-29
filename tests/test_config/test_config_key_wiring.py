# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-050 回归测试：配置白名单键与消费点单一来源，禁止「接受但静默无效」。
"""BUG-050 回归测试：配置键与消费点对齐。

背景：schema 白名单此前只保证「键名存在」，不保证「键被消费」：

- ``training.pretrained_backbone`` 被 ``tools/train.py`` 读取，却不在 ``TRAINING_KEYS``
  白名单 → 每次运行都误报「未知 training 配置键」；
- ``checkpoint.filename`` 等 ``ModelCheckpoint`` 构造参数未接到 ``build_callbacks``
  → 写了只被告警忽略（静默无效）；
- ``data.max_boxes`` 在官方检测配置里使用，但合成数据生成器不读它 → 写了不生效；
- ``data.return_meta`` 无任何配置消费点 → 写了不生效。

修复后的契约：

- 每个白名单键都必须有明确消费点（本文件用「白名单集合 == 消费审计表」守护）：
  新增白名单键而不登记消费点、或删除消费点而不改白名单，测试都会失败；
- ``checkpoint.*`` 与 ``ModelCheckpoint`` 构造签名一一对应并接线；
- ``training.pretrained_backbone`` 兼容旧位置（仍被读取），但给出迁移到
  ``model.pretrained_backbone`` 的提示；两者同时存在时 model 位置优先；
- ``data.max_boxes`` 接入合成检测数据生成（每样本 1..max_boxes 个框）；
- ``data.return_meta`` 无训练入口消费 → 构建期 ``ConfigError`` 并提示改用数据集
  构造参数（编程 API）。
"""

import inspect
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 触发注册表填充（Validate_schema 的动态组件校验需要）
import dvisionix.metrics  # noqa: E402,F401
import dvisionix.models  # noqa: E402,F401
from dvisionix.config import Config  # noqa: E402
from dvisionix.config.schema import (  # noqa: E402
    CHECKPOINT_KEYS,
    DATA_KEYS,
    EARLY_STOPPING_KEYS,
    KNOWN_TOP_LEVEL,
    TASK_TYPES,
    TRAINING_KEYS,
)
from dvisionix.errors import ConfigError  # noqa: E402

pytestmark = pytest.mark.unit

CONFIGS_ROOT = os.path.join(ROOT, "configs")

# ---------------------------------------------------------------------------
# 消费审计表：白名单键 -> (消费文件, 消费点代码片段)
#
# 片段是消费处真实出现的源码子串（如 `training.get("num_epochs"`），因此
# 「键还在白名单里但消费点被删/改名」会立刻失败，而不是只检查文件存在。
# ---------------------------------------------------------------------------

_TOP_LEVEL_CONSUMERS = {
    "experiment_name": ("dvisionix/training/workdir.py", 'cfg.get("experiment_name"'),
    "task_type": ("dvisionix/assembly.py", "cfg.task_type"),
    "model": ("dvisionix/assembly.py", "cfg.model"),
    "data": ("dvisionix/assembly.py", "cfg.data"),
    "training": ("dvisionix/assembly.py", "cfg.training"),
    "checkpoint": ("dvisionix/training/builder.py", 'cfg.get("checkpoint"'),
    "loss": ("dvisionix/assembly.py", 'cfg.get("loss")'),
    "metrics": ("dvisionix/assembly.py", 'cfg.get("metrics")'),
    "task": ("dvisionix/assembly.py", 'cfg.get("task"'),
    "work_dir": ("dvisionix/training/workdir.py", 'cfg.get("work_dir")'),
    "resume": ("dvisionix/assembly.py", 'cfg.get("resume"'),
    # S1-R：仅 retrieval 的 export.entry: embed 由 retrieval pipeline/export 校验消费
    "export": ("dvisionix/retrieval/pipeline.py", 'raw.get("export")'),
}

_TRAINING_CONSUMERS = {
    "num_epochs": ("dvisionix/training/builder.py", 'training.get("num_epochs"'),
    "batch_size": ("dvisionix/assembly.py", "cfg.training.batch_size"),
    "learning_rate": ("dvisionix/assembly.py", 'training.get("learning_rate"'),
    "weight_decay": ("dvisionix/assembly.py", 'training.get("weight_decay"'),
    "optimizer": ("dvisionix/assembly.py", 'training.get("optimizer"'),
    "scheduler": ("dvisionix/assembly.py", 'training.get("scheduler"'),
    "device": ("dvisionix/training/builder.py", 'training.get("device"'),
    "num_workers": ("dvisionix/assembly.py", 'cfg.training.get("num_workers"'),
    "seed": ("dvisionix/assembly.py", 'cfg.training.get("seed"'),
    "strategy": ("dvisionix/training/builder.py", 'training.get("strategy"'),
    "devices": ("dvisionix/training/builder.py", 'training.get("devices"'),
    "amp": ("dvisionix/training/builder.py", 'training.get("amp"'),
    "accumulate_grad_batches": (
        "dvisionix/training/builder.py",
        'training.get("accumulate_grad_batches"',
    ),
    "gradient_clip_val": ("dvisionix/training/builder.py", 'training.get("gradient_clip_val"'),
    "log_interval": ("dvisionix/training/builder.py", 'training.get("log_interval"'),
    "early_stopping": ("dvisionix/training/builder.py", 'training.get("early_stopping"'),
    "ema": ("dvisionix/training/builder.py", 'training.get("ema"'),
    "resume_from": ("dvisionix/training/builder.py", 'training.get("resume_from"'),
    "find_unused_parameters": (
        "dvisionix/training/builder.py",
        'training.get("find_unused_parameters"',
    ),
    "compile": ("dvisionix/training/builder.py", 'training.get("compile"'),
    "channels_last": ("dvisionix/training/builder.py", 'training.get("channels_last"'),
    "export_best_onnx": ("dvisionix/assembly.py", 'cfg.training.get("export_best_onnx"'),
    "non_blocking": ("dvisionix/training/builder.py", 'training.get("non_blocking"'),
    "pin_memory": ("dvisionix/assembly.py", 'training_cfg.get("pin_memory"'),
    "persistent_workers": ("dvisionix/assembly.py", 'training_cfg.get("persistent_workers"'),
    "prefetch_factor": ("dvisionix/assembly.py", 'training_cfg.get("prefetch_factor"'),
    # 旧位置兼容：入口仍读取，并优先 model.pretrained_backbone（见 resolve_pretrained_backbone）
    "pretrained_backbone": ("dvisionix/assembly.py", 'training.get("pretrained_backbone"'),
}

_CHECKPOINT_CONSUMERS = {
    "save_dir": ("dvisionix/training/builder.py", 'ckpt.get("save_dir"'),
    "monitor": ("dvisionix/training/builder.py", 'ckpt.get("monitor"'),
    "mode": ("dvisionix/training/builder.py", 'ckpt.get("mode"'),
    "save_best_only": ("dvisionix/training/builder.py", 'ckpt.get("save_best_only"'),
    "save_last": ("dvisionix/training/builder.py", 'ckpt.get("save_last"'),
    "filename": ("dvisionix/training/builder.py", 'ckpt.get("filename"'),
    "save_every_n_epochs": ("dvisionix/training/builder.py", 'ckpt.get("save_every_n_epochs"'),
    "max_epoch_checkpoints": (
        "dvisionix/training/builder.py",
        'ckpt.get("max_epoch_checkpoints"',
    ),
}

_EARLY_STOPPING_CONSUMERS = {
    "enabled": ("dvisionix/training/builder.py", 'es.get("enabled"'),
    "monitor": ("dvisionix/training/builder.py", 'es.get("monitor"'),
    "mode": ("dvisionix/training/builder.py", 'es.get("mode"'),
    "patience": ("dvisionix/training/builder.py", 'es.get("patience"'),
    "min_delta": ("dvisionix/training/builder.py", 'es.get("min_delta"'),
    "restore_best_weights": ("dvisionix/training/builder.py", 'es.get("restore_best_weights"'),
}

#: EMA 的子键没有 schema 白名单常量（未知子键校验属后续批次）；这里只固定
#: 「配置消费的 EMA 键」与 EMA 构造参数一致，避免接线漂移。
_EMA_CONSUMERS = {
    "enabled": ("dvisionix/training/builder.py", 'ema.get("enabled"'),
    "decay": ("dvisionix/training/builder.py", 'ema.get("decay"'),
    "swap_for_validation": ("dvisionix/training/builder.py", 'ema.get("swap_for_validation"'),
    "decay_warmup_epochs": ("dvisionix/training/builder.py", 'ema.get("decay_warmup_epochs"'),
    "save_final": ("dvisionix/training/builder.py", 'ema.get("save_final"'),
}

_DATA_CONSUMERS = {
    "dataset": ("dvisionix/assembly.py", 'data_cfg.get("dataset"'),
    "spec": ("dvisionix/assembly.py", 'data_cfg.get("spec"'),
    "root": ("dvisionix/assembly.py", 'data_cfg.get("root"'),
    "image_size": ("dvisionix/assembly.py", "cfg.data.image_size"),
    "split": ("dvisionix/assembly.py", 'for key in ("split", "image_set")'),
    "image_set": ("dvisionix/assembly.py", 'for key in ("split", "image_set")'),
    "year": ("dvisionix/assembly.py", 'for key in ("year",)'),
    "download": ("dvisionix/assembly.py", 'data_cfg.get("download"'),
    "num_samples": ("dvisionix/assembly.py", 'data_cfg.get("num_samples"'),
    "val_samples": ("dvisionix/assembly.py", 'data_cfg.get("val_samples"'),
    "max_boxes": ("dvisionix/assembly.py", 'data_cfg.get("max_boxes"'),
    "synthetic": ("dvisionix/assembly.py", 'data_cfg.get("synthetic"'),
    "classes": ("tools/infer.py", 'data_cfg.get("classes")'),
    "mean": ("dvisionix/assembly.py", 'data_cfg.get("mean")'),
    "std": ("dvisionix/assembly.py", 'data_cfg.get("std")'),
}


def _read_source(rel_path: str) -> str:
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as handle:
        return handle.read()


def _assert_consumers(audit: dict, whitelist: set, section: str) -> None:
    """白名单集合必须与消费审计表严格相等，且每个消费片段真实存在。"""
    missing = sorted(whitelist - set(audit))
    extra = sorted(set(audit) - whitelist)
    assert not missing, f"{section} 白名单键缺少消费审计登记（新增键必须补消费点/测试）: {missing}"
    assert not extra, f"{section} 消费审计表登记了不在白名单的键: {extra}"
    cache = {}
    for key, (rel_path, snippet) in sorted(audit.items()):
        if rel_path not in cache:
            cache[rel_path] = _read_source(rel_path)
        assert snippet in cache[rel_path], (
            f"{section}.{key} 的消费点片段 {snippet!r} 不在 {rel_path} 中："
            "消费点被删除/改名后必须同步审计表"
        )


# ---------------------------------------------------------------------------
# 白名单 vs 消费点（单一来源）
# ---------------------------------------------------------------------------


def test_top_level_whitelist_matches_consumption_audit():
    _assert_consumers(_TOP_LEVEL_CONSUMERS, KNOWN_TOP_LEVEL, "顶层")


def test_training_whitelist_matches_consumption_audit():
    _assert_consumers(_TRAINING_CONSUMERS, TRAINING_KEYS, "training")
    # BUG-050：旧位置 training.pretrained_backbone 被入口读取，必须在白名单内
    assert "pretrained_backbone" in TRAINING_KEYS


def test_checkpoint_whitelist_covers_model_checkpoint_signature():
    from dvisionix.training.callbacks import ModelCheckpoint

    params = set(inspect.signature(ModelCheckpoint.__init__).parameters) - {"self"}
    assert CHECKPOINT_KEYS == params, (
        f"CHECKPOINT_KEYS 与 ModelCheckpoint 构造参数不一致："
        f"仅白名单 {sorted(CHECKPOINT_KEYS - params)}，仅构造参数 {sorted(params - CHECKPOINT_KEYS)}"
    )
    _assert_consumers(_CHECKPOINT_CONSUMERS, CHECKPOINT_KEYS, "checkpoint")


def test_early_stopping_whitelist_covers_callback_signature():
    from dvisionix.training.callbacks import EarlyStopping

    params = set(inspect.signature(EarlyStopping.__init__).parameters) - {"self"}
    assert EARLY_STOPPING_KEYS == params | {"enabled"}, (
        f"EARLY_STOPPING_KEYS 与 EarlyStopping 构造参数+enabled 不一致：{sorted(EARLY_STOPPING_KEYS)} "
        f"vs {sorted(params | {'enabled'})}"
    )
    _assert_consumers(_EARLY_STOPPING_CONSUMERS, EARLY_STOPPING_KEYS, "early_stopping")


def test_ema_consumed_keys_cover_ema_signature():
    from dvisionix.training.callbacks import EMA

    params = set(inspect.signature(EMA.__init__).parameters) - {"self"}
    _assert_consumers(_EMA_CONSUMERS, params | {"enabled"}, "ema")


def test_data_whitelist_matches_consumption_audit():
    _assert_consumers(_DATA_CONSUMERS, DATA_KEYS, "data")


def test_data_return_meta_is_not_accepted_as_config_key():
    """data.return_meta 无配置消费点（仅数据集构造参数），必须从白名单移除并报错。"""
    assert "return_meta" not in DATA_KEYS
    cfg = Config(
        {
            "task_type": "classification",
            "model": {"type": "isolated_simple_cnn", "num_classes": 4},
            "data": {"image_size": 32, "dataset": "synthetic", "return_meta": True},
            "training": {"num_epochs": 1, "batch_size": 2},
        }
    )
    with pytest.raises(ConfigError) as excinfo:
        cfg.validate_schema("classification")
    assert "return_meta" in str(excinfo.value)
    hint = excinfo.value.hint or ""
    assert "return_meta" in hint
    # hint 必须告诉用户正确用法（编程 API / 数据集构造参数），而不是只说「非法键」
    assert "BaseDataset" in hint or "构造参数" in hint or "编程" in hint


# ---------------------------------------------------------------------------
# checkpoint.* 接线行为
# ---------------------------------------------------------------------------


def _checkpoint_cfg(**checkpoint_overrides):
    checkpoint = {
        "save_dir": "checkpoints",
        "monitor": "val_loss",
        "mode": "min",
        "save_best_only": True,
        "save_last": False,
    }
    checkpoint.update(checkpoint_overrides)
    return Config(
        {
            "task_type": "classification",
            "experiment_name": "exp_ckpt",
            "model": {"type": "isolated_simple_cnn", "num_classes": 3, "in_channels": 3},
            "data": {"image_size": 32},
            "training": {"num_epochs": 1, "device": "cpu"},
            "checkpoint": checkpoint,
        }
    )


def test_build_callbacks_forwards_every_checkpoint_key(tmp_path):
    from dvisionix.training import build_callbacks
    from dvisionix.training.callbacks import ModelCheckpoint

    cfg = _checkpoint_cfg(
        save_dir="ckpt",
        monitor="val_accuracy",
        mode="max",
        save_best_only=False,
        save_last=True,
        filename="epoch-{epoch:03d}-{val_loss:.2f}.pt",
        save_every_n_epochs=2,
        max_epoch_checkpoints=3,
    )
    cbs = build_callbacks(cfg, work_dir=str(tmp_path))
    ckpt = [cb for cb in cbs if isinstance(cb, ModelCheckpoint)][0]
    assert ckpt.save_dir == tmp_path / "ckpt"
    assert ckpt.monitor == "val_accuracy"
    assert ckpt.mode == "max"
    assert ckpt.save_best_only is False
    assert ckpt.save_last is True
    assert ckpt.filename == "epoch-{epoch:03d}-{val_loss:.2f}.pt"
    assert ckpt.save_every_n_epochs == 2
    assert ckpt.max_epoch_checkpoints == 3


def test_configured_checkpoint_filename_is_actually_written(tmp_path):
    """接线后 ``checkpoint.filename`` 必须真实产出模板命名的 checkpoint（修复前静默忽略）。"""
    from dvisionix.training import build_callbacks
    from dvisionix.training.callbacks import ModelCheckpoint

    class _FakeTrainer:
        def __init__(self):
            self.saved = []

        def save_checkpoint(self, path):
            self.saved.append(path)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("stub")

    cfg = _checkpoint_cfg(
        save_last=False,
        filename="epoch-{epoch:03d}-{val_loss:.2f}.pt",
    )
    cbs = build_callbacks(cfg, work_dir=str(tmp_path))
    ckpt = [cb for cb in cbs if isinstance(cb, ModelCheckpoint)][0]
    trainer = _FakeTrainer()
    ckpt.on_epoch_end(trainer, 0, {"val_loss": 0.5})

    names = sorted(os.path.basename(path) for path in trainer.saved)
    assert names == ["best.pt", "epoch-001-0.50.pt"], names


def test_checkpoint_key_type_errors_raise_value_error():
    cfg = _checkpoint_cfg(filename=123)
    with pytest.raises(ValueError, match="checkpoint.filename"):
        cfg.validate_schema("classification")
    cfg = _checkpoint_cfg(save_every_n_epochs=0)
    with pytest.raises(ValueError, match="checkpoint.save_every_n_epochs"):
        cfg.validate_schema("classification")
    cfg = _checkpoint_cfg(max_epoch_checkpoints="two")
    with pytest.raises(ValueError, match="checkpoint.max_epoch_checkpoints"):
        cfg.validate_schema("classification")


# ---------------------------------------------------------------------------
# training.pretrained_backbone 兼容旧位置 + 迁移提示
# ---------------------------------------------------------------------------


def _backbone_cfg(*, model_pb=None, training_pb=None):
    model = {"type": "isolated_simple_cnn", "num_classes": 3, "in_channels": 3}
    training = {"num_epochs": 1, "batch_size": 2}
    if model_pb is not None:
        model["pretrained_backbone"] = model_pb
    if training_pb is not None:
        training["pretrained_backbone"] = training_pb
    return Config(
        {
            "task_type": "classification",
            "model": model,
            "data": {"image_size": 32, "dataset": "synthetic"},
            "training": training,
        }
    )


def test_training_pretrained_backbone_no_false_unknown_key_warning():
    warnings = _backbone_cfg(training_pb="weights.pth").validate_schema("classification")
    assert not any("未知 training 配置键" in warning for warning in warnings), warnings
    # 兼容旧位置但必须给出明确迁移提示（不是静默、也不是误导的「未知键」）
    migration = [warning for warning in warnings if "pretrained_backbone" in warning]
    assert len(migration) == 1, warnings
    assert "model.pretrained_backbone" in migration[0]


def test_model_pretrained_backbone_produces_no_warning():
    assert _backbone_cfg(model_pb="weights.pth").validate_schema("classification") == []


def test_pretrained_backbone_resolver_prefers_model_location():
    from tools.train import resolve_pretrained_backbone

    assert resolve_pretrained_backbone(_backbone_cfg(model_pb="m.pth")) == "m.pth"
    assert resolve_pretrained_backbone(_backbone_cfg(training_pb="t.pth")) == "t.pth"
    assert (
        resolve_pretrained_backbone(_backbone_cfg(model_pb="m.pth", training_pb="t.pth")) == "m.pth"
    )
    assert resolve_pretrained_backbone(_backbone_cfg()) is None


# ---------------------------------------------------------------------------
# data.max_boxes 接入合成检测数据生成
# ---------------------------------------------------------------------------


def test_synthetic_detection_generates_1_to_max_boxes_boxes(tmp_path):
    from tools import train as train_tool

    ds = train_tool.build_synthetic_dataset(
        "detection",
        12,
        3,
        32,
        None,
        str(tmp_path / "cache"),
        split="train",
        max_boxes=3,
    )
    assert len(ds.samples) == 12
    counts = []
    for sample in ds.samples:
        boxes = sample["boxes"]
        labels = sample["labels"]
        assert boxes.ndim == 2 and boxes.shape[1] == 4
        assert labels.shape == (boxes.shape[0],)
        assert 1 <= boxes.shape[0] <= 3
        assert ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).all()
        assert (boxes >= 0).all() and (boxes <= 32).all()
        assert set(labels.tolist()) <= {0, 1, 2}
        counts.append(int(boxes.shape[0]))
    # 12 个样本不能全部退化成 1 个框（否则 max_boxes 仍未生效）
    assert max(counts) > 1


def test_synthetic_detection_max_boxes_is_deterministic(tmp_path):
    from tools import train as train_tool

    cache = str(tmp_path / "cache")
    first = train_tool.build_synthetic_dataset(
        "detection", 6, 3, 32, None, cache, "train", max_boxes=3
    )
    second = train_tool.build_synthetic_dataset(
        "detection", 6, 3, 32, None, cache, "train", max_boxes=3
    )
    for a, b in zip(first.samples, second.samples):
        assert a["boxes"].tolist() == b["boxes"].tolist()
        assert a["labels"].tolist() == b["labels"].tolist()


def test_synthetic_detection_default_max_boxes_keeps_single_box(tmp_path):
    """未配置 data.max_boxes 时保持历史行为：每样本 1 个框。"""
    from tools import train as train_tool

    ds = train_tool.build_synthetic_dataset(
        "detection", 6, 3, 32, None, str(tmp_path / "cache"), split="train"
    )
    assert {int(sample["boxes"].shape[0]) for sample in ds.samples} == {1}


def test_synthetic_markers_include_max_boxes(tmp_path):
    """缓存标记指纹必须包含 max_boxes（否则旧批次的就绪标记会被复用）。"""
    from tools import train as train_tool

    marker_a = train_tool._synthetic_markers(
        str(tmp_path), "detection", 8, 3, 32, "train", max_boxes=1
    )
    marker_b = train_tool._synthetic_markers(
        str(tmp_path), "detection", 8, 3, 32, "train", max_boxes=3
    )
    assert marker_a != marker_b


def test_build_data_forwards_data_max_boxes(monkeypatch, tmp_path):
    from dvisionix.data import CustomDataset
    from dvisionix.data.transforms import TransformPipeline
    from tools import train as train_tool

    captured = {}

    def fake_build_synthetic(
        task_type,
        num_samples,
        num_classes,
        image_size,
        transforms,
        cache_dir=None,
        split="train",
        wait_timeout=None,
        poll_interval=None,
        **kwargs,
    ):
        captured[split] = dict(kwargs)
        return CustomDataset(
            samples=[{"image": "x.png", "label": 0}], task_type=task_type, transforms=transforms
        )

    class _Task:
        def build_transforms(self, train, image_size, **kwargs):
            return TransformPipeline([])

    monkeypatch.setattr(train_tool, "build_synthetic_dataset", fake_build_synthetic)
    cfg = Config(
        {
            "task_type": "detection",
            "model": {"type": "isolated_grid_detection", "num_classes": 3},
            "data": {
                "dataset": "synthetic",
                "image_size": 32,
                "num_samples": 4,
                "val_samples": 2,
                "max_boxes": 3,
            },
            "training": {"batch_size": 2},
        }
    )
    train_tool.build_data(cfg, _Task(), work_dir=str(tmp_path))
    assert captured["train"]["max_boxes"] == 3
    assert captured["val"]["max_boxes"] == 3


def test_data_max_boxes_type_and_range_are_validated():
    for bad in (0, -1, "3", 1.5):
        cfg = Config(
            {
                "task_type": "detection",
                "model": {"type": "isolated_grid_detection", "num_classes": 3},
                "data": {"image_size": 32, "max_boxes": bad},
                "training": {"num_epochs": 1, "batch_size": 2},
            }
        )
        with pytest.raises(ValueError, match="data.max_boxes"):
            cfg.validate_schema("detection")


# ---------------------------------------------------------------------------
# 官方配置零误报（与 test_subkey_validation 的零告警门禁一致）
# ---------------------------------------------------------------------------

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


def test_official_configs_have_no_key_wiring_warnings():
    configs = _discover_official_configs()
    assert len(configs) >= 15, configs
    for rel in configs:
        cfg = Config.from_yaml(os.path.join(CONFIGS_ROOT, rel))
        task_type = cfg.get("task_type")
        assert task_type in TASK_TYPES, f"{rel}: task_type={task_type!r}"
        assert cfg.validate_schema(task_type) == [], f"{rel}: 官方配置不得有 schema 告警"
