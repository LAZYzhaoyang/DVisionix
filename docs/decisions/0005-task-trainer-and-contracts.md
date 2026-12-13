# ADR-0005: Task/Trainer 解耦与三级契约

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改 `BaseTask` 契约、Trainer 生命周期、任务/模型/数据校验时机或错误信息格式时（改 `dvisionix/training/contract.py` / `tasks/base.py` / `trainer.py::fit` 必须同步本 ADR 与 `contracts/05-training.md`、`domain/training-semantics.md`）
> 相关: [contracts/05-training.md](../contracts/05-training.md)、[domain/training-semantics.md](../domain/training-semantics.md)、BUG-001、DR-TRAIN-14

## 1. 上下文

v1.0.0 的 Trainer 用 `task_type` 分支硬编码任务行为，装配问题要等到前向、损失甚至训练中途
才暴露（v1.1 复盘：组件级测试全绿而部分官方配置跑不通，根因是「测试只覆盖组件、
不覆盖装配」，见 `docs/history/v1.1_plan.md:86`，P4 迁移为 `docs/archive/v1.1-plan.md`）。
v2 的 P2/P3 把任务知识与训练引擎分开，并在训练开始前做三方校验：

- **任务**知道自己的语义：任务类型、可接受的模型能力、可接受的 `data_type`、
  batch 必需字段、验证/训练步、指标、预设变换；
- **Trainer** 只做引擎：DDP / AMP / 梯度累积 / resume / 回调 / workdir，
  不再按 `task_type` 写 `if/else`；
- **契约**在 `Trainer.fit()` 里集中校验，失败即停，不留下半初始化训练状态。

真实动机：v2 引入 DVX 数据、路由式多任务与自定义任务后，错配组合呈指数增长
（分割任务配分类模型、分类任务配 detection 数据集、`num_classes` 与 spec 类别数不一致、
多任务 heads 与 spec tasks 不一致），必须有一处统一拦截。

## 2. 决策

**Task 承担任务知识，Trainer 纯引擎，三级契约在训练开始前校验。**

1. **Task 契约**：`BaseTask` 提供 `task_type` / `accepted_model_tasks` /
   `accepted_data_types` / `required_batch_fields` / `build_transforms()`，
   子类实现 `training_step` / `validation_step`，并可持有任务自己的损失、指标与状态
   （如线性评估头）。内置任务逐一声明契约并提供预设变换。
2. **构造顺序**：`config → task → transforms(task) → data → model → trainer`；
   任务未提供变换时训练入口抛 `ConfigError`，不再按 `task_type` 硬编码数据分支。
3. **三级契约**（实现见 [dvisionix/training/contract.py](../../dvisionix/training/contract.py)）：
   - **任务 ↔ 模型** `check_task_model`：模型能力（`model_task_types`：`supported_tasks`
     优先、回退 `task_type`）与 `accepted_model_tasks` 必须有交集，否则
     `TaskModelMismatchError`；数据集与模型都暴露 `num_classes` 时必须一致
     （单任务比较整数，多任务比较 `{任务: 类别数}` 字典），否则 `TaskDataMismatchError`。
   - **任务 ↔ 数据** `check_task_data`：DVX 数据集的 `data_type` 必须在
     `accepted_data_types` 内，否则 `TaskDataMismatchError`；无 `data_type` 属性的数据集放行。
   - **batch ↔ 任务** `check_batch_fields`：训练 batch 必须是 dict 且含全部
     `required_batch_fields`；在第一个训练 batch、首次前向之前检查一次。
4. **触发时机**：模型/数据校验在 `Trainer.fit()` 开始处、`_wrap_model` 之前完成
   （[dvisionix/training/trainer.py:572-573](../../dvisionix/training/trainer.py#L572-L573)）；
   batch 字段校验在首 batch（[dvisionix/training/trainer.py:716](../../dvisionix/training/trainer.py#L716)）。
   失败时 `model` 仍为 `None`、`global_step` 为 0，不执行优化步。
5. **渐进式契约**：任务未声明 `accepted_model_tasks` / `accepted_data_types` 时跳过对应校验
   （兼容既有自定义任务）；`num_classes` 校验不受影响。内置任务全部显式声明。
6. **错误消息**：领域异常 + 「发生了什么 + 提示：如何修复」，可据此直接改配置或声明。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）Task 契约 + 纯引擎 Trainer + fit 内三级校验 | 错配在训练前拦截；任务可插拔；编程式与 CLI 同一路径 | 契约声明靠约定、有渐进式漏洞；首 batch 校验仍有构造开销 | — |
| B 保留 v1.0.0 的 `task_type` if/else 分支 | 直观、报错点近 | 每加任务改 Trainer；装配错配无法提前发现；多任务/自定义任务扩展成本高 | 与「任务可插拔」目标冲突 |
| C 把契约校验放在 `tools/train.py` 构建期 | 失败更早，错误更贴近配置 | 编程式 `Trainer` 用户没有保护；入口需重复实现校验 | 选 Trainer 内部统一校验，入口只做配置必需键检查 |
| D 强契约（所有任务必须声明、不做渐进式） | 无漏网、语义干净 | 破坏既有自定义任务与第三方兼容；要求一次性补齐全部声明 | 渐进式是兼容与严格之间的折中，风险已写入负面后果 |

## 4. 后果

- **正面**：
  - 常见错配（任务/模型能力、`data_type`、类别数、batch 字段）在训练开始前以可读消息失败。
  - Trainer 不再依赖具体任务，新增任务只改任务文件 + 注册 + 配置。
  - 数据层、模型层、任务层各自声明能力，组件目录与文档可以按声明查表。
  - 契约有专项测试守护（`tests/test_training/test_contracts.py`），声明与实现不易漂移。
- **负面**（必须承认的边界）：
  - **契约有边界**：非 DVX 数据集（`CustomDataset`、公开数据集预设）没有 `data_type`，
    跳过 `data_type` 校验；自定义任务未声明能力时跳过对应校验——「错配都会被拦下」
    并不成立，只是常见错配被拦下。
  - **batch 字段在首 batch 才校验**：此时 model / optimizer 已经构造（虽未执行优化步），
    失败仍有构造开销；而且只检查一次，后续 batch 结构变化不会被发现。
  - **`num_classes` 校验有条件**：只有数据集与模型都暴露该属性时才比较；一边是字典、
    一边是整数时报错但不会推断意图。
  - **契约声明不是类型系统强制**：漏写类属性不会报错（渐进式默认），错误只能在运行期暴露。
  - **概念成本上升**：Task 契约字段、三级校验、渐进式规则、任务预设变换，对新用户与
    自定义任务作者都是额外的学习面。
- **风险**：
  - 渐进式契约被当作「无需声明」的借口，长期让自定义任务处于无保护状态。
  - 契约表与实际实现漂移（靠 `test_contracts.py` 守护，测试失效则风险回归）。
  - 引擎与任务边界仍有缺口：DDP 包装模型下检测/MaskFormer 验证步直接调 `decode` 会崩
    （BUG-001），说明「任务不感知引擎包装」的假设尚未完全成立。

## 5. 验证与回滚

- 验证方式：
  - `tests/test_training/test_contracts.py`（能力交集、类别数、字典类别数、`data_type`、
    batch 字段、渐进式规则）。
  - `tests/test_training/test_dvx_config_smoke.py`（训练入口装配，不真正训练）。
  - 官方配置 E2E 门禁；真实数据 1 epoch 作为链路证据（不作为效果结论）。
- 回滚条件与方式：
  - 回滚 = 移除契约校验并恢复 Trainer 的 `task_type` 分支，属公开行为变更，需新 ADR 并同步
    CHANGELOG / 契约；不建议回滚（会重新暴露装配期崩溃）。
  - 若某条校验误伤合法用法，优先加声明或放宽单条规则，而非整体移除。

## 6. 关联

- 契约：[contracts/05-training.md](../contracts/05-training.md)（Task/Trainer/Callback/
  checkpoint/optim/workdir/contract）。
- 领域规则：[domain/training-semantics.md](../domain/training-semantics.md)
  （DR-TRAIN-01..14，其中 DR-TRAIN-14 为契约校验时机与构造顺序）。
- 指南：`docs/guides/05-training.md`、`07-custom-tasks.md`（P3）。
- 素材：`docs/training_contracts.md`（细化为契约与指南）、
  `docs/history/design/v2_p2_contract.md`（P2 接口契约）。
- 缺陷：BUG-001（DDP 包装下 decode 调用崩溃）；BUG-054（`training.callbacks` /
  `gradient_clip_value` 等配置口径与实现冲突）。
- 后续：ADR-0006（多任务任务与字典类别数）扩展本条的三级契约。
