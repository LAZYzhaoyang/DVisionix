# dvisionix/utils/ — 设备、日志与通用工具

> 状态: 生效
> 受众: agent
> 更新触发: 设备选择/seed 策略、日志格式或产物格式变化时
> 相关: [产物契约](../../docs/domain/artifact-contract.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：设备选择与 `move_to_device`/`set_seed`、console/file 日志、指标格式化、JSONL 与 TensorBoard 写入；不负责训练流程编排。
- **关键文件**：`device.py`、`logging/logger.py`、`logging/training.py`（`TrainingLogger`）、`logging/tensorboard.py`（`TensorBoardWriter`）。
- **谁调用它 / 它调用谁**：`training`/`metrics`/`tools` 等全库共用；属基础设施层，只依赖 torch 与标准库（TensorBoard 为可选依赖）。
- **不可做**：不得 import 上层模块（`models`/`data`/`training`/`inference`/`export`）；日志 tag、JSONL 字段等产物格式变更必须同步产物契约。
- **详见**：[产物契约](../../docs/domain/artifact-contract.md)、[训练运行时](../../docs/architecture/03-training-runtime.md)
