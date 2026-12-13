# dvisionix/metrics/ — 原子指标、MetricCollection 与预设组合

> 状态: 生效
> 受众: agent
> 更新触发: 指标 API、统计口径、命名或预设变化时
> 相关: [指标契约](../../docs/contracts/06-metrics.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：原子指标（分类/分割/检测/全景）+ `MetricCollection` 组合容器 + 任务预设；所有指标注册到 `METRICS`，可配置驱动构建。
- **关键文件**：`base.py`、`collection.py`（`MetricCollection`/`build_single_metric`）、`classification.py`、`segmentation.py`、`detection.py`、`panoptic.py`、`presets.py`（`get_preset_metrics`）。
- **谁调用它 / 它调用谁**：被 `training` 的 Task 与评估逻辑调用；依赖 `registry`，不依赖 `models`/`data`。
- **不可做**：collection 内指标 `name` 不得重复（构造期即拒绝）；不得用 batch 平均冒充 epoch 口径——mIoU/mAP/macro-F1 必须先累积混淆矩阵或 TP-FP 再计算。
- **详见**：[指标契约](../../docs/contracts/06-metrics.md)、[产物契约](../../docs/domain/artifact-contract.md)
