# dvisionix/models/ — 模型基类与可组合模型组件

> 状态: 生效
> 受众: agent
> 更新触发: BaseModel 契约、组件/注册名、测试模型边界、分层规则变化时
> 相关: [模型契约](../../docs/contracts/04-models.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：`BaseModel` 契约（`task_type`/`supported_tasks`/`input_style`/`needs_batch`/`decode`）与 layers/backbones/necks/heads/losses/detectors/classifiers/segmenters；Loss 属模型层组件。测试专用模型不在本包，统一放 `tests/fixtures/isolated_models.py`（隔离注册/不打包，`DR-MODEL-09`）。
- **关键文件**：`base.py`、`__init__.py`（`build_model` 与注册链）、`layers/`（算子）、`backbones/`、`necks/`、`heads/`、`losses/`、`detectors/`、`classifiers/`、`segmenters/`、`postprocess.py`；正式库不再含 `toy/`，共享 `GridAssigner`/`GridDetectionLoss` 与 FCOS 保留。
- **谁调用它 / 它调用谁**：被 `training` 的 Task 与 `inference` 的 Predictor 构建；组合器只能经 Registry 装配下层；分层 R1-R7（R1-R3 机器检查，R4-R7 靠人工评审与专项测试）。
- **不可做**：`forward` 内不得做 decode/NMS/阈值（只返回原始预测）；不得跨层反向 import、不得兄弟组件包互相 import（例外须先登记 `docs/architecture/layers.yaml`）；不得恢复旧 toy 注册/测试模型或让生产代码 import `tests/`。
- **详见**：[模型契约](../../docs/contracts/04-models.md)、[模型开发规则](../../docs/domain/model-dev-rules.md)、[坐标与掩码](../../docs/domain/coordinates-and-masks.md)
