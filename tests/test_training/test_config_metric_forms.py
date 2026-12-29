# -*- coding: utf-8 -*-
# 作者: Zhaoyang Li
# 用途: BUG-030 回归测试：metrics / loss 的 YAML list 与 dict 配置形式。
"""BUG-030 回归测试：``metrics`` / ``loss`` 的 YAML list 与 dict 配置形式。

修复前的行为（`docs/todo/bugs.md` BUG-030）：

- ``metrics: [{type: accuracy}, ...]`` → ``tools/train.py::build_task_cfg`` 里
  ``dict(list)`` → ``ValueError``，训练入口直接退出；
- ``metrics: {type: accuracy}`` → ``dict`` 被 ``MetricCollection`` 当作成员序列逐键
  迭代 → ``KeyError``；
- ``metrics: {top_k_accuracy: {k: 2}}`` → 只按**键名**建指标，**参数被静默丢弃**；
- ``loss: [{type: cross_entropy, weight: 1.0}]`` → 同样 ``dict(list)`` 崩溃。

本文件锁定修复后的配置语义（详见 ``MetricCollection`` / ``build_task_cfg`` 的
docstring）：

``metrics``
    - ``list[dict|str]``：每项一个指标；
    - 单 ``dict`` 含 ``type``/``_name_``：单条指标配置；
    - 无选择键的 ``dict``：``{指标名: 参数}`` 映射形式（参数保留）；
    - ``str``：单条指标；
    - 其它类型：``ConfigError``（带 hint）。

``loss``
    - 单 ``dict``：单条损失（历史语义不变）；
    - ``list[dict|str]``：``build_losses`` 组合为 ``LossComposer``（单元素直接返回）；
    - 其它类型：``ConfigError`` 由 ``build_task_cfg`` 明确报错。

显式出现的 ``metrics`` / ``loss`` **覆盖**任务默认预设（不是叠加）。
"""

import os
import sys
from pathlib import Path

import pytest
import yaml

from dvisionix.config import Config
from dvisionix.errors import ConfigError
from dvisionix.metrics import Accuracy, F1Score, MetricCollection, TopKAccuracy
from dvisionix.models import build_model
from dvisionix.models.losses import CrossEntropy, FocalLoss, LossComposer
from dvisionix.training import ClassificationTask, Trainer, build_task
from tools import train as train_tool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# 测试配置
# ---------------------------------------------------------------------------
def _make_config(**overrides) -> Config:
    """构造最小可训练分类配置（不依赖官方配置文件继承链）。"""
    config = {
        "task_type": "classification",
        "experiment_name": "bug030_metric_forms",
        "model": {"type": "isolated_simple_cnn", "num_classes": 4, "in_channels": 3},
        "data": {
            "dataset": "synthetic",
            "image_size": 32,
            "num_samples": 16,
            "val_samples": 8,
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 4,
            "optimizer": {"type": "adam", "lr": 0.01},
            "scheduler": {"type": "cosine", "T_max": 1},
            "device": "cpu",
            "num_workers": 0,
            "early_stopping": {"enabled": False},
        },
        "checkpoint": {
            "save_dir": "checkpoints",
            "monitor": "val_accuracy",
            "mode": "max",
        },
    }
    config.update(overrides)
    return Config(config)


def _yaml_config(**overrides) -> str:
    """把测试配置写成 YAML 文本（CLI 端到端用）。"""
    return yaml.safe_dump(_make_config(**overrides).to_dict(), sort_keys=False)


# ---------------------------------------------------------------------------
# build_task_cfg：不丢形式、不吞参数、不篡改输入配置
# ---------------------------------------------------------------------------
class TestBuildTaskCfg:
    def test_metric_list_is_preserved(self):
        """``build_task_cfg`` 必须把 metrics list 原样保留（不再 ``dict(list)``）。"""
        metrics = [
            {"type": "accuracy"},
            {"type": "f1_score", "average": "macro"},
        ]
        cfg = _make_config(metrics=metrics)
        task_cfg = train_tool.build_task_cfg(cfg)
        assert task_cfg["metrics"] == metrics
        assert isinstance(task_cfg["metrics"], list)

    def test_loss_list_is_preserved(self):
        """``build_task_cfg`` 必须把 loss list 原样保留（多损失由 LossComposer 组合）。"""
        loss = [
            {"type": "cross_entropy", "weight": 1.0},
            {"type": "focal", "weight": 0.5},
        ]
        cfg = _make_config(loss=loss)
        task_cfg = train_tool.build_task_cfg(cfg)
        assert task_cfg["loss"] == loss
        assert isinstance(task_cfg["loss"], list)

    def test_single_dict_with_type_is_preserved(self):
        """单 dict 形式（含 ``type``）保持 dict 语义，等待 MetricCollection 构建。"""
        cfg = _make_config(metrics={"type": "top_k_accuracy", "k": 2})
        task_cfg = train_tool.build_task_cfg(cfg)
        assert task_cfg["metrics"] == {"type": "top_k_accuracy", "k": 2}

    def test_build_task_cfg_does_not_mutate_input_config(self):
        """装配过程不得改写原配置（配置需保持可编辑/可落盘）。"""
        metrics = [{"type": "accuracy"}, {"type": "f1_score", "average": "macro"}]
        loss = [{"type": "cross_entropy", "weight": 1.0}]
        cfg = _make_config(metrics=metrics, loss=loss)
        train_tool.build_task_cfg(cfg)
        assert cfg.get("metrics") == metrics
        assert cfg.get("loss") == loss

    def test_detection_single_dict_still_gets_num_classes(self):
        """检测任务单 dict 损失的 num_classes 注入是历史行为，必须保留。"""
        cfg = Config(
            {
                "task_type": "detection",
                "model": {"type": "isolated_grid_detection", "num_classes": 3, "in_channels": 3},
                "data": {"dataset": "synthetic", "image_size": 32},
                "training": {"num_epochs": 1},
                "loss": {"type": "grid_detection"},
            }
        )
        task_cfg = train_tool.build_task_cfg(cfg)
        assert task_cfg["loss"]["num_classes"] == 3
        assert cfg.get("loss") == {"type": "grid_detection"}

    def test_invalid_metrics_type_raises_config_error(self):
        """``metrics`` 类型非法时必须在装配期报 ConfigError（带 hint），而不是 TypeError。"""
        cfg = _make_config(metrics=123)
        with pytest.raises(ConfigError, match="metrics"):
            train_tool.build_task_cfg(cfg)

    def test_invalid_loss_type_raises_config_error(self):
        """``loss`` 类型非法时必须在装配期报 ConfigError（带 hint）。"""
        cfg = _make_config(loss=123)
        with pytest.raises(ConfigError, match="loss"):
            train_tool.build_task_cfg(cfg)


# ---------------------------------------------------------------------------
# MetricCollection：dict 形式的兼容语义
# ---------------------------------------------------------------------------
class TestMetricCollectionDictForms:
    def test_single_dict_with_type_builds_one_metric(self):
        """单 dict 含 ``type`` → 单个指标（不是按成员序列逐键迭代）。"""
        mc = MetricCollection(metrics={"type": "top_k_accuracy", "k": 2})
        assert len(mc) == 1
        assert isinstance(mc.metrics[0], TopKAccuracy)
        assert mc.metrics[0].k == 2

    def test_mapping_form_keeps_params(self):
        """无选择键 dict → ``{指标名: 参数}`` 映射形式，参数不得丢弃。"""
        mc = MetricCollection(metrics={"top_k_accuracy": {"k": 2}, "accuracy": {}})
        assert len(mc) == 2
        by_name = {metric.name: metric for metric in mc}
        assert by_name["top2_acc"].k == 2
        assert isinstance(by_name["accuracy"], Accuracy)

    def test_mapping_form_empty_params_value(self):
        """映射形式的参数值允许为 ``None``（等价无参构建）。"""
        mc = MetricCollection(metrics={"accuracy": None})
        assert len(mc) == 1
        assert isinstance(mc.metrics[0], Accuracy)

    def test_string_spec_builds_one_metric(self):
        """字符串必须整体作为单条指标，不能被逐字符迭代。"""
        mc = MetricCollection(metrics="accuracy")
        assert len(mc) == 1 and isinstance(mc.metrics[0], Accuracy)

    def test_single_instance_is_accepted(self):
        """单个 BaseMetric 实例直接接受（不必包 list）。"""
        mc = MetricCollection(metrics=TopKAccuracy(k=2))
        assert len(mc) == 1 and mc.metrics[0].k == 2

    def test_invalid_spec_type_raises_config_error_with_hint(self):
        """不支持的 metrics 配置类型 → ConfigError 且带修复 hint。"""
        with pytest.raises(ConfigError) as excinfo:
            MetricCollection(metrics=123)
        assert "metrics" in str(excinfo.value)
        assert excinfo.value.hint

    def test_mapping_bad_params_raises_config_error(self):
        """映射形式的参数值必须是 dict/None，否则明确报错（不静默丢参数）。"""
        with pytest.raises(ConfigError, match="metrics"):
            MetricCollection(metrics={"accuracy": 123})


# ---------------------------------------------------------------------------
# Task 装配：loss/metrics 构建与默认指标覆盖规则
# ---------------------------------------------------------------------------
class TestTaskAssembly:
    def test_metric_list_builds_collection_and_overrides_default(self):
        """显式 metrics list → 覆盖任务默认预设（不叠加），参数生效。"""
        cfg = _make_config(metrics=[{"type": "accuracy"}, {"type": "f1_score", "average": "macro"}])
        task = build_task(train_tool.build_task_cfg(cfg))
        assert isinstance(task, ClassificationTask)
        assert task.metrics is not None and len(task.metrics) == 2
        names = [metric.name for metric in task.metrics]
        assert names == ["accuracy", "f1"]
        assert all(isinstance(metric, (Accuracy, F1Score)) for metric in task.metrics)
        assert task.metrics.metrics[1].average == "macro"

    def test_single_metric_dict_builds_single_metric(self):
        """单 dict ``{type: ...}`` → 单个指标（同样覆盖默认预设）。"""
        cfg = _make_config(metrics={"type": "top_k_accuracy", "k": 2})
        task = build_task(train_tool.build_task_cfg(cfg))
        assert task.metrics is not None and len(task.metrics) == 1
        assert isinstance(task.metrics.metrics[0], TopKAccuracy)

    def test_metric_mapping_form_builds_metrics_in_order(self):
        """映射形式 → 按配置顺序构建，参数保留。"""
        cfg = _make_config(metrics={"accuracy": {}, "f1_score": {"average": "micro"}})
        task = build_task(train_tool.build_task_cfg(cfg))
        assert task.metrics is not None
        names = [metric.name for metric in task.metrics]
        assert names == ["accuracy", "f1"]
        assert task.metrics.metrics[1].average == "micro"

    def test_loss_list_builds_loss_composer(self):
        """多损失 list → LossComposer，权重与子损失类型正确。"""
        cfg = _make_config(
            loss=[
                {"type": "cross_entropy", "weight": 1.0},
                {"type": "focal", "weight": 0.5},
            ]
        )
        task = build_task(train_tool.build_task_cfg(cfg))
        assert isinstance(task.loss, LossComposer)
        assert isinstance(task.loss.losses[0], CrossEntropy)
        assert isinstance(task.loss.losses[1], FocalLoss)
        assert task.loss.losses[0].weight == pytest.approx(1.0)
        assert task.loss.losses[1].weight == pytest.approx(0.5)

    def test_single_element_loss_list_returns_loss_directly(self):
        """单元素 loss list → 直接返回该损失（与 build_losses 契约一致）。"""
        cfg = _make_config(loss=[{"type": "cross_entropy", "weight": 1.0}])
        task = build_task(train_tool.build_task_cfg(cfg))
        assert isinstance(task.loss, CrossEntropy)

    def test_no_explicit_metrics_keeps_task_default(self):
        """不写 metrics → 仍用任务默认预设（默认行为兼容）。"""
        task = build_task(train_tool.build_task_cfg(_make_config()))
        assert task.metrics is not None and len(task.metrics) == 4


# ---------------------------------------------------------------------------
# 训练循环端到端：list 形式的 metrics/loss 真实参与训练与 history
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_list_config_trains_and_reports_custom_metrics(tmp_path):
    """list 形式 metrics/loss 经 Trainer 完整跑 1 epoch，history 含自定义指标键。"""
    cfg = _make_config(
        metrics=[{"type": "accuracy"}, {"type": "f1_score", "average": "macro"}],
        loss=[
            {"type": "cross_entropy", "weight": 1.0},
            {"type": "focal", "weight": 0.5},
        ],
    )
    task = build_task(train_tool.build_task_cfg(cfg))
    train_loader, val_loader = train_tool.build_data(cfg, task, work_dir=str(tmp_path))
    model = build_model(cfg.model.to_dict())
    trainer = Trainer(
        task,
        train_loader,
        val_loader,
        max_epochs=1,
        device="cpu",
        log_interval=999,
        work_dir=str(tmp_path / "run"),
    )
    history = trainer.fit(model)["history"]
    assert len(history) == 1
    epoch = history[0]
    # 自定义指标（显式 metrics 覆盖默认预设）
    assert "val_accuracy" in epoch
    assert "val_f1" in epoch
    assert "val_precision" not in epoch and "val_recall" not in epoch
    # LossComposer 的子损失分项也进入日志
    assert "train_cross_entropy_loss" in epoch
    assert "train_focal_loss" in epoch


@pytest.mark.integration
@pytest.mark.slow
def test_cli_list_metric_config_trains_one_epoch(tmp_path, monkeypatch):
    """CLI 端到端：临时 YAML 写 list 形式 metrics/loss，跑 1 epoch 成功。

    这是 BUG-030 的 DoD 主用例：修复前 ``build_task_cfg`` 直接 ``ValueError``。
    """
    config_path = tmp_path / "bug030_list_config.yaml"
    config_path.write_text(
        _yaml_config(
            metrics=[
                {"type": "accuracy"},
                {"type": "f1_score", "average": "macro"},
            ],
            loss=[{"type": "cross_entropy", "weight": 1.0}],
        ),
        encoding="utf-8",
    )
    work_dir = str(tmp_path / "run")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tools/train.py",
            "--config",
            str(config_path),
            "--work-dir",
            work_dir,
            "--force",
        ],
    )
    train_tool.main()

    histories = sorted(Path(work_dir).rglob("history.csv"))
    assert histories, "训练结束但未产出 history.csv"
    header = histories[0].read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "val_accuracy" in header
    assert "val_f1" in header
    # monitor=val_accuracy 且指标真实存在 → best.pt 必须产出
    assert list(Path(work_dir).rglob("checkpoints/best.pt")), "monitor=val_accuracy 未产出 best.pt"
