# ADR-0019: S1-T 显式任务扩展、共享装配与全量复评

> 状态: 生效（2026-12-29 负责人批准仓外 `S1-CONTRACT-REVIEW.md` 的 S1-T 公共方案；实现与证据已交付；task-22 最终独立审查 **PASS（r2，2026-12-29）**，**S1-T / AC-01 已批准范围独立通过**，r1 两项 P2 已关闭；S1-T 获批实现已随 v2.0.3 本地发布（2026-12-29；本地 tag；未 push/PyPI）；不表示完整 AC、S1-R 或真实数据/工业效果）
> 受众: maintainer / 实现团队 / agent
> 更新触发: S1-T 扩展契约/插件授权、共享装配、`extensions.json` 来源/恢复语义、扩展评估或 `tools/evaluate.py` 变化时同步；最终验收状态已于 2026-12-29 按 task-22（r2）回填
> 相关: [需求基线](../requirements.md)、[实施交接](../architecture/05-next-stage.md)、[训练契约](../contracts/05-training.md)、[注册契约](../contracts/02-registry.md)、[配置契约](../contracts/01-config.md)、[CLI 契约](../contracts/09-tools-cli.md)、[训练语义](../domain/training-semantics.md)、[ADR-0016](0016-next-stage-boundaries.md)、[ADR-0018](0018-single-dvx-v2-switch.md)、[决策索引](README.md)

## 1. 上下文

S1-CONTRACT-REVIEW 批准的 S1-T 目标（AC-01）要求：仓库外任务在**不新增固定 CLI 分支、不复制训练循环**的前提下，经标准配置与 Python 接入。最小试件 `pair_task` 的 batch 只有 `left/right/relation/sample_id`，没有 `image` 键，也没有 `num_classes`；它需要训练、保存、恢复和独立全量复评，且未授权、错误 batch、缺动作或不支持的组合必须在对应操作前失败。

现状约束：

- 唯一 `Trainer` 与训练核心（优化器/回调/AMP/DDP/RNG/checkpoint）必须保持；`Trainer.validate(model, val_loader=None) -> Dict[str, float]` 的签名与返回不能改。
- 内置 `TASK_TYPES` 为静态五值，未知 `task_type` 直接拒绝；任务注册表 `TASKS` 的 `Registry.register(force=True)` 可覆盖，扩展路径不得借此覆盖内置任务。
- 配置、数据、checkpoint 不能触发插件导入；只有显式调用参数可以授权。
- 扩展 checkpoint 不新增 schema 字段、不改 `config_hash`；来源记录与 checkpoint 信任分离；独立复评默认安全权重读取，完整 Trainer checkpoint 必须显式可信。
- S1-D 的 v2 语义只读接缝（`data_semantics`/`sample_ids`/可用 split/指纹）可用，但不得改 D 代码或绕过语义校验。

## 2. 决策

1. **显式扩展公共面**：新增 `dvisionix.extensions`，公开 `load_plugins`、`register_task`、`TaskDescriptor`、`TaskActions`、`ClassPolicy`、`BatchPolicy`、`SamplingPolicy`、`Evaluator`、`EvaluationProtocol`、`EvaluationReport`、`PluginSource`；新增 `dvisionix.assembly`，公开 `train_from_config` / `evaluate_from_config` 与共享装配辅助。上述符号不在 `dvisionix` 根包重导出，使用方从模块路径导入。
2. **授权唯一来自显式参数**：CLI `train/evaluate/infer/export --plugin MODULE_OR_FILE` 可重复；Python 使用 `load_plugins(...)` / `train_from_config(..., plugins=...)` / `evaluate_from_config(..., plugins=...)`。`load_plugins` 在进程内把入口按 module 或 `.py` 文件加载；同一进程后续显式装配可复用已加载的显式授权，新进程必须重新授权。配置文件中的 `plugin` 等未知键、数据、checkpoint、`extensions.json` 都不会导入模块；顶层未知键仍只告警。infer/export 对未授权/未知 `task_type` 在 checkpoint/模型前拒绝；显式授权后缺 `predict`/`export` 动作仍拒绝；既有内置/别名与无 `task_type` 默认保持原行为（不把训练 `TASK_TYPES` 当作工具支持矩阵）。
3. **插件事务与不覆盖**：`register_task` 拒绝内置 `TASK_TYPES` 名称与任何重复扩展名，不提供 `force`。`load_plugins` 在所有插件成功前只写暂存目录，全部成功才原子提交；任一导入/注册失败丢弃本次全部暂存注册并尽力移除本次新建的框架入口模块。回滚只承诺框架拥有的扩展注册表（`_TASKS`/`_TASK_SOURCES`/`_SOURCES`）与入口模块条目，不沙箱、也不回滚受信插件代码自身的 helper 模块/环境/文件副作用。
4. **策略只在显式声明时启用**：`ClassPolicy` 有 `none/optional/required/per_task`；`none` 表示无类别监督，不注入、不设置、不以 0 冒充 `num_classes`，训练契约跳过类别空间比较；`required` 要求配置与模型有整型 `num_classes` 并在模型构建后核对；`per_task` 要求模型暴露 `{任务: 类别数}` 映射（`optional` 仍启用类别监督校验但配置可不写）。`BatchPolicy.count(batch)` 必须是正整数；扩展路径只用它计样本数，不猜第一个 Tensor；内置任务仍沿用旧的 `_infer_batch_size` 与错误语义。`SamplingPolicy` 在构造 DataLoader/调度器之前装配，支持确定性的 sampler/batch_sampler（`set_epoch` 使用绝对 epoch）与 collate；`Trainer._set_sampler_epoch` 的单设备调用仅对扩展任务开启，内置单设备路径与 DDP 原语义不变。
5. **共享装配顺序与配置校验**：`train_from_config` 顺序为：解析配置（含 `--cfg-options`）→ 显式授权/加载插件并识别任务 → 校验任务配置（含扩展 `config_validator`，并仅在策略要求时要求 `model.num_classes`）→ 检查请求动作能力 → 检查扩展运行前置条件（DDP/unsupported resume）→ 解析 workdir/checkpoint 与扩展来源 → 构建数据/模型/任务 → 训练契约与实际 batch 校验 → 运行唯一 `Trainer`。`expected_keys` 对扩展任务允许 descriptor.name，但静态 `TASK_TYPES` 不变；配置不能通过任何字段自授权。`tools/train.py` 只做 CLI 解析并转发，保留旧辅助导入名以兼容既有调用/测试。
6. **扩展动作与评价**：`TaskActions` 按动作声明 callable；训练需要 `training_step/validation_step/build_dataset`，独立评估需要 `validation_step/build_dataset/make_evaluator`；缺少所请求动作在数据/模型/checkpoint 之前拒绝。`Evaluator.reset(protocol)/update(records)/finalize()` 与训练中验证、独立复评共用同一条 `_evaluate` 路径；`Evaluator.finalize()` 必须返回 `EvaluationReport`，报告 `sample_count` 必须等于实际遍历样本数（含末批），`sample_ids` 如提供须唯一且与计数一致。`Trainer.evaluate(model, val_loader=None, *, protocol=None)` 新增并返回报告；`Trainer.validate` 签名/字典返回保持。独立复评对扩展任务**只构建请求的评估 split**，不复制训练数据填补。
7. **全量覆盖与安全权重**：独立复评默认 `torch.load(..., weights_only=True)`；纯模型 `state_dict` 可直接加载，完整 Trainer checkpoint（含优化器/历史等非张量训练状态）必须显式 `trusted=True` / `--trusted`，否则 `CheckpointError`。评价协议记录 split、模型/预处理标识、数据/插件指纹与任务名；batch size 变化（含非整除末批）不改变全量指标、覆盖与报告。
8. **扩展恢复的来源绑定**：扩展训练成功后在工作目录写 `extensions.json`（`schema_version: 1`，任务声明、插件入口来源/版本/指纹清单与范围说明）；仅实际装入扩展任务 descriptor 的运行写 sidecar，纯内置运行不写。恢复时先重新显式授权插件，再按**所选 checkpoint 的原运行目录**（沿 checkpoint 路径向上找到最近的 `checkpoints` 目录的父目录；否则 checkpoint 父目录）读取并比对 `extensions.json`；缺失、schema/任务/插件来源或版本/文件指纹不匹配均在读取训练状态之前抛 `ExtensionError`，不从目标 workdir 的同名文件推断来源，也不从 sidecar 自动导入插件。扩展实际选中的 resume 来源按既有优先级解析：显式 `resume`/`--resume` > 顶层配置 `resume` > `training.resume_from` fallback（`--force` 忽略前两者，但现有 `build_trainer` fallback 保留；内置 fallback 原样）；所有实际选中来源（显式/顶层/`training.resume_from`）在优化器/状态读取与数据模型构建前执行 `supports_resume` 与原 run sidecar 检查，legacy 值仅接受非空路径字符串/`os.PathLike`（空/空白/布尔/非字符串前置 `ConfigError`），实际路径显式传给 `build_trainer`。扩展 checkpoint 因此不可脱离原运行目录的配套记录便携恢复；checkpoint schema、`config_hash`、内置 resume 默认 trusted 语义不变。
9. **与 D/T 交界**：扩展任务通过只读 `data_semantics` 读取声明/标注/指纹；使用 DVX 数据时必须声明 `accepted_data_types` 或 `required_annotations`（至少一个非空），否则拒绝；声明类型须匹配派生 `data_type`，所有 `required_annotations` 必须存在；非 DVX 继续旧的 `data_type` 渐进契约。数据代码与 v2 语义不改；评价协议的数据指纹优先取 `fingerprints.data/splits`，插件数据集可自报 `data_fingerprint`/`fingerprint`，否则标注 `unreported`。
10. **分层、边界与范围**：`docs/architecture/layers.yaml` 新增 `dvisionix.assembly`（level 0）与 `dvisionix.extensions`（level 3），无新增例外；`extensions` 不依赖 training/assembly/models/data/torch，`training` 不反向依赖 assembly（测试守护）。S1-T 不实现扩展 DDP（即使声明 `supports_ddp`/`sampling_policy.supports_ddp` 也提前拒绝，不静默回退普通采样）、不提供扩展 infer/export 执行（未授权/未知 `task_type`、缺少 predict/export 动作在模型构建/checkpoint 读取前拒绝；即使声明也提示 S1-T CLI 尚未提供通用执行，留给 S1-R）、不改 `dvisionix/data/**`、训练核心优化/回调/AMP/DDP/RNG 语义。没有新增 config hash、checkpoint schema 字段或公共 CLI 分支；`configs/` 不新增扩展配置。
11. **交付验证**：新增 S1-T 专属测试（扩展契约/事务/授权/拒绝矩阵、pair_task 训练/评估/恢复/CLI、D/T 交界与类策略、分层覆盖、内置 evaluate/无 sidecar）与仓库外 AC-01 证据包（CLI/Python 同路训练与中断恢复、样本 ID 序列/优化步/调度器/权重/覆盖对照、batch size 变化全量一致、拒绝矩阵）；测试与证据保留真实运行日志，不以修改预期掩盖失败。

## 3. 备选方案与取舍

| 选择 | 未选方向及优势 | 采纳原因与代价 |
|---|---|---|
| 独立扩展目录 + 显式事务加载 | 把外部任务直接注册进 `TASKS`/扩展 `TASK_TYPES` | 能复用旧注册流程，但会允许 `force`/配置自授权/重名覆盖并污染静态内置集合；代价是新增一套目录与查找，需同时守护 `TASKS` 不变 |
| 一步到位扩展 DDP/采样 | 直接支持任意分布式扩展 | 预审明确 S1-T 只承诺单设备完整复评；先拒绝可避免“先跑错再报”；代价是扩展任务需等后续批次才能多卡 |
| 声明 predict/export 即执行 | 通用扩展推理/导出 CLI | 当前没有稳定的结果/导出协议，且 S1-R 将接入检索动作；S1-T 只冻结动作声明与拒绝边界，避免把未验证执行伪装成能力；代价是已声明动作的任务仍不能直接用 CLI infer/export |
| 恢复只靠 sidecar 校验 | 把 provenance 写进 checkpoint 或允许任意目标 workdir 的 sidecar | 会改 schema/config_hash 或产生来源混淆；选择与所选 checkpoint 原运行目录绑定，代价是不可便携 |
| 来源只记录入口文件 | 递归跟踪插件 import 的 helper/哈希 | 递归跟踪会引入不确定的依赖解析与性能/安全承诺；S1-T 只承诺入口来源/版本/指纹，helper 变化不保证被检测，需在文档明示 |
| 完整 checkpoint 默认 trusted | 为方便直接复用训练 checkpoint 做 evaluate | 会违背新复评默认安全权重；选择纯 state_dict 默认可读、完整状态显式 `--trusted`，代价是用户多一个显式标志 |
| 复用 `Trainer` 同一评价路径 | 另建第二套评估循环 | 能更自由支持扩展，但会复制指标/末批/回调语义；选择 `_evaluate` 共用路径与 `Trainer.evaluate` 报告，代价是训练循环需少量受控扩展分支 |

## 4. 后果

### 正面

- 扩展任务不再需要修改固定 CLI/训练循环；`pair_task` 在无 `image`/`num_classes` 的 batch 上完成训练、恢复与全量复评，训练契约与配置校验仍明确。
- 插件授权、注册事务与拒绝时机都在数据/模型/checkpoint 之前可验证：内置名/重复注册/缺策略/缺动作/错误 batch/不支持 DDP/来源缺失或不匹配逐项有测试与仓外证据。
- 来源记录与 checkpoint 信任分离，既有 checkpoint schema v2/config_hash 与内置 resume 默认信任不变；完整状态 evaluate 需 `--trusted`，纯 state_dict 可直接安全加载。
- 全量评价按 Evaluator 生命周期与 `BatchPolicy.count` 覆盖末批；batch size 变化不改变全量指标、样本覆盖与报告，CLI/Python 报告一致。
- 新模块进入分层检查；`extensions` 保持共享层低依赖，不引入新依赖/新注册表/新例外。

### 负面与风险

- `extensions.json` 只跟踪插件入口文件与声明版本；不跟踪 helper 模块、Python 副作用、运行时环境或外部数据，来源校验不能被当作沙箱或完整供应链证明。
- 扩展 checkpoint 必须保留原运行目录的 `extensions.json` 才能恢复；复制/移动 checkpoint 而不带来源记录会被拒绝。
- 同一进程内显式 `load_plugins` 的授权对后续显式装配可见；跨进程/新配置必须重新授权。插件加载不隔离、不回滚任意 Python 副作用。
- 扩展 DDP 与扩展 infer/export 执行未实现；已声明 `predict`/`export` 的任务当前仍会被 CLI 拒绝，需后续（S1-R 等）接入。
- `data_fingerprint`/`preprocessing_id` 对扩展可能是插件自报或不完整哈希；它们用于协议记录与比较，不等同于对插件预处理实现的证明。
- 已有内部代码路径（`tools/train.py` 旧辅助名）仍为兼容导出；重命名/迁移共享装配时需保持审计测试与文档同步。

### 风险控制

- 内置任务路径、checkpoint schema/config_hash、旧 batch 错误、`Trainer.validate` 继续由既有全部回归、官方配置 E2E、打包与静态门禁覆盖；S1-T 新分支只在显式扩展任务/descriptor 下启用。
- 授权/注册/动作/恢复拒绝全部在读取训练状态或构建资源之前完成，并由仓库内外测试与 AC-01 harness 记录失败阶段与无残留。
- 文档明确不可移植/无沙箱/助手副作用不跟踪/扩展 DDP 与 infer/export 不支持；`--plugin`、sidecar 与 `--trusted` 的语义写进 CLI/训练契约与指南。

## 5. 验证与回滚

- 扩展契约/事务/授权/拒绝：`tests/test_training/test_s1t_extensions.py`、`tests/test_training/test_s1t_pair_task.py`、`tests/test_training/test_s1t_contract_bridge.py`。
- task-23 r1 P2 回归：`tests/test_tools/test_s1t_infer_export_authorization.py`、`tests/test_training/test_s1t_resume_from_builtin.py`、`tests/test_training/test_s1t_pair_task.py`（legacy resume 门控/precedence）；仓外修复证据见 `delivery-evidence/S1/T/repair/task-23-report.md`。
- 现有回归：`tests/test_training`、`tests/test_config`、`tests/test_inference`、`tests/test_export`、`tests/test_architecture`、`tests/test_e2e_configs.py`、`tests/test_packaging.py`，以及全量/含 slow/覆盖率门禁（实测数字与证据见 `docs/todo/status.md`）。
- 仓外 AC-01：`delivery-evidence/S1/T/implementation/ac01/`（harness、输入哈希、CLI/Python 训练/中断恢复/复评、trace、拒绝矩阵）；实现说明与范围限制见该目录 README/报告。
- 最终独立审查：task-22 最终 PASS（r2，2026-12-29），证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`；r1 两项 P2 均关闭（infer/export 未授权/未知任务前置拒绝；扩展 legacy `training.resume_from` 来源门控）。独立靶向验证：S1-T 聚焦 **61 passed**、task-23 新增/追加 **20 passed**、内置工具/配置 **435 passed**、AC-01 harness **50/50 PASS** 与静态门禁；执行者全量 **2147 passed / 1 skipped**、收集 **2148**、覆盖率 **91.02%**（审查员未重跑 full/coverage）；task-21 历史 **2134/1**、**90.96%**、non-slow **2107/1/27**。S1-R 当时未实现；后续 S1-R 已按获批范围独立通过并随 v2.0.3 本地发布（见 ADR-0020），不表示完整 AC、真实数据/工业效果或 GPU。
- 分层/文档：`tools/check_layering.py`、`tools/check_docs.py`、`tools/gen_docs_inventory.py --check`、`ruff`、`black --check`、`git diff --check`。
- 回滚：移除 `dvisionix/assembly.py`、`dvisionix/extensions.py`、`tools/evaluate.py`、S1-T 测试/证据与文档/清单增量；恢复 `tools/train.py`、`tools/infer.py`、`tools/export.py`、`dvisionix/training/trainer.py`、`dvisionix/training/contract.py`、`dvisionix/config/schema.py`、`dvisionix/config/config.py`、`dvisionix/errors.py`、`docs/architecture/layers.yaml` 到 S1-D 终态；不触碰 S1-D 数据代码、v2 语义或既有 checkpoint schema。

## 6. 关联

- 需求与批准：`docs/requirements.md` REQ-T01–T04/AC-01、`docs/architecture/05-next-stage.md` §4、仓外 `S1-CONTRACT-REVIEW.md` 的 S1-T 段。
- 契约：`docs/contracts/05-training.md`（扩展装配/评价/恢复）、`docs/contracts/02-registry.md`（扩展注册事务）、`docs/contracts/01-config.md`（`allowed_task_types`/校验顺序）、`docs/contracts/09-tools-cli.md`（`--plugin`/`evaluate`/`--trusted`）。
- 规则：`docs/domain/training-semantics.md`（`DR-TRAIN-15`）、`docs/domain/data-semantics.md`、`docs/domain/config-semantics.md`。
- 预审/最终审查：`delivery-evidence/S1/T/review/S1-T-pre-review.md`；最终 verdict 已由 task-22 独立审查于 2026-12-29 发布（r2 PASS，证据包 `delivery-evidence/S1/T/review/S1-T-r2-task23-final-review.md`），本 ADR 不替代该 verdict。
