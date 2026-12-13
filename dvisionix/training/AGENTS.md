# dvisionix/training/ — 训练引擎、Task 体系与回调系统

> 状态: 生效
> 受众: agent
> 更新触发: Trainer/Task/Callback 契约、checkpoint、workdir 或训练语义变化时
> 相关: [训练契约](../../docs/contracts/05-training.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：统一 `Trainer`（DDP/AMP/梯度累积/resume）、Task 扩展点、Callback 系统、优化器/调度器注册表、checkpoint 契约、三级契约校验、workdir、装配与检测评估；Loss 不在这里（在 `models/losses`）。
- **关键文件**：`trainer.py`、`tasks/`（`BaseTask` 与各任务）、`callbacks/`、`optim/`、`checkpoint.py`、`contract.py`、`workdir.py`、`builder.py`、`evaluation.py`。
- **谁调用它 / 它调用谁**：被 `tools/train.py` 经 `build_trainer` 装配、`tools/infer.py` 复用 checkpoint 加载；依赖 `data` 的 DataLoader、`models` 的模型/loss、`metrics` 与 `utils`。
- **不可做**：训练产物不得写进代码库（workdir 必须在库外）；写盘/早停决策/epoch 末广播只能 rank0，非 rank0 只算本地分片。
- **详见**：[训练契约](../../docs/contracts/05-training.md)、[训练语义](../../docs/domain/training-semantics.md)、[产物契约](../../docs/domain/artifact-contract.md)
