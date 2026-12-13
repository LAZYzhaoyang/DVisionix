# ADR-0006: 路由式多任务分类

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改 `MultiTaskClassifier` 的路由语义、多任务任务契约、字典类别数校验或 DDP 要求时（改 `models/classifiers/multi_task.py` / `training/tasks/multi_task_classification.py` / `training/contract.py` 必须同步本 ADR 与 `contracts/04-models.md`、`guides/10-task-classification-multitask.md`）
> 相关: [contracts/04-models.md](../contracts/04-models.md)、`docs/guides/10-task-classification-multitask.md`（P3）、BUG-001、DR-MODEL-11

## 1. 上下文

真实 `multicls` 数据的形态是「一张图属于**一个**任务，但不同任务的标签空间互相独立」：
`licence`（无 / 短牌照 / 长牌照）与 `logo`（一体奇瑞标 / 嵌入奇瑞标）各有自己的类表，
样本目录天然按 `<任务>/<类别>/*.jpg` 组织。这种数据不能直接套现有任务：

- `ClassificationTask` 假设全数据集一张类表，任务间 id 会混在一起；
- `MultiLabelTask` 语义是「一张图在**同一张类表**上有多个标签」，与「一图一任务、
  任务间类表独立」不符；
- 训练入口此前只有按 `task_type` 拼装的单体模型，没有「共享骨干 + 多分类头」的模型语义，
  也没有字典形态的类别数契约。

P3 的实现契约（`docs/history/design/v2_p3_contract.md`）把方案限定为**路由式分类**：
共享骨干只前向一次，按样本的 `task` 路由到对应分类头；不做跨任务共享标签空间，
也不做多任务推理/导出。

## 2. 决策

**采用路由式多任务分类：共享骨干 + 按样本路由 + 任务独立标签空间，并扩展三级契约支持字典类别数。**

1. **模型 `MultiTaskClassifier`**（注册名 `multi_task_classifier`）：
   `forward` 先对整批图片跑一次骨干，再按每个样本的 `task` 用 `index_select` 取特征子集，
   送进对应分类头（[dvisionix/models/classifiers/multi_task.py:127](../../dvisionix/models/classifiers/multi_task.py#L127)）。
   声明 `supported_tasks = ("multi_task_classification",)`；只读属性 `task_names`
   （顺序稳定的 tuple）与 `num_classes`（`{任务: 类别数}` 字典，不是整数）。
   构建期校验：heads 为空、任务名为空或含 `.`、头缺 `num_classes`、骨干无
   `num_features` / `out_channels` 均抛 `ConfigError`。
2. **任务 `MultiTaskClassificationTask`**：`required_batch_fields = ("image", "label", "task")`；
   每个任务用自己样本子集算交叉熵，总损失按 `task_loss_weights` 加权；
   `<task>_loss` 记录**未加权** CE、`<task>_acc` 记录该任务 batch 内准确率。
   验证步把 `preds` / `targets` 补齐为模型**全部任务名**的键（未出现任务用空张量占位），
   保证 DDP `all_gather` 各 rank 键一致；指标按任务惰性创建、跨 epoch 复用，
   epoch 结束返回 `<task>_<metric>` 前缀键。
3. **契约扩展**：`DVXDataset.task_num_classes` 暴露 `{任务: 类别数}`；
   `check_task_model` 增加字典类别数分支——逐任务比较任务名集合与类别数，
   缺失/多余/不一致一次列出差异并抛 `TaskDataMismatchError`；一边字典一边整数同样报错。
4. **训练入口**：`TASK_TYPES` 增加 `multi_task_classification`；不要求 `model.num_classes`，
   也不向任务注入全局类别数（类别数由 heads 自带）。
5. **DDP 要求**：每个 batch 未必覆盖全部任务，未参与前向的分类头在反向时会被 DDP 判为
   未使用参数，因此多卡训练**必须** `training.find_unused_parameters: true`；
   单卡无影响。示例配置已显式写出该键。
6. **边界**：只交付训练链路；推理、导出、跨任务共享标签空间、检索均不在范围内。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）路由式：共享骨干 + 按样本路由 + 独立类表 | 骨干计算量不随任务数增长；任务标签空间干净；指标可逐任务 | 必须路由前向、DDP 要 `find_unused_parameters`、无推理/导出 | — |
| B 多标签（`MultiLabelTask`） | 复用现有任务，改动最小 | 语义是「同一类表多标签」，不是「一图一任务」；类表不独立；指标口径不对 | 数据语义不匹配，会迫使类别 id 合并 |
| C 全局类表 + 任务前缀编码（如 licence:0、logo:0 拼成大类表） | 单任务实现简单 | 类数膨胀、任务间语义混淆、逐任务指标需拆分、配置易错 | 把多任务问题退化成单任务，丢失任务边界 |
| D 每任务一个独立模型/独立前向 | 实现与部署最直观 | 骨干重复计算（显存/吞吐代价 × 任务数）；路由与训练循环复杂 | 工业数据上共享骨干是明确收益 |
| E 跨任务共享分类器参数 | 参数少、可能正迁移 | 任务间标签空间不同，无法共享输出层；需要复杂映射 | 与「标签空间独立」的数据事实冲突 |

## 4. 后果

- **正面**：
  - 一张图只过一次骨干，任务数增加不线性增加计算量。
  - 任务间标签空间完全隔离，`licence:0` 与 `logo:0` 互不影响，逐任务指标可解释。
  - 字典类别数进入三级契约：模型 heads 与 spec tasks 不一致会在训练开始前报错。
  - 多任务指标以 `<task>_<metric>` 前缀落 `history.csv`，与单任务产物格式兼容。
- **负面**（必须承认的边界）：
  - **仅路由式分类**：margin 头（ArcFace/CosFace/SphereFace/AdaFace/CurricularFace 等）
    依赖训练时传入 `labels`，而路由前向不向 head 透传 `labels`，强行配置**不会报错**，
    而是静默退化为普通余弦/线性 logits（PartialFC 则退化为不采样）。这比报错更危险，
    目前只能靠文档警示与评审避免。
  - **无推理/导出链路**：模型输出是 `{任务: logits}` 字典，没有统一 top-k 语义，
    `Predictor` 与 `ONNXExporter` 的多任务端到端路径均未实现/验证（`docs/todo/unimplemented.md`
    记录为未实现项）。
  - **`synthetic` 数据源不支持多任务**：合成数据没有 `task` 字段，必须用 DVX 多任务规格。
  - **DDP 必须显式开 `find_unused_parameters`**：带来每次迭代额外的 autograd 图遍历开销；
    忘记开会在下一个 iteration 报难以理解的未使用参数错误。
  - **训练侧 epoch 指标是 batch size 加权平均**，不是各任务样本级汇总；任务样本比例在
    batch 间波动大时 `train_<task>_*` 有轻微口径偏差。
  - **一张图只能属于一个任务**：任务目录重叠会被扫描器报 `AnnotationError`；
    需要「一图多套标签」时必须改数据层与模型契约。
- **风险**：
  - 用户在多任务 head 上配 margin 头 → 静默失效，指标看起来正常但训练信号错误。
  - 数据任务名与模型 heads 不一致时，训练 batch 无可识别任务会返回零损失并告警，
    loss 恒 0 可能被误读为收敛问题。
  - 多任务与单任务产物共用 `history.csv` 列机制，下游解析脚本需按前缀区分。

## 5. 验证与回滚

- 验证方式：
  - `tests/test_models/test_multi_task.py`（模型构建、路由、只读属性、构建期错误）。
  - `tests/test_training/test_multi_task_task.py`（损失/指标/验证键补齐）。
  - `tests/test_training/test_contracts.py` 的字典类别数分支。
  - 真实 `multicls` 单卡与 2 卡 torchrun 各 1 epoch：只作为链路证据，不作为模型效果结论
    （文档中必须保持该声明）。
- 回滚条件与方式：
  - 功能增量、按 `task_type` 开启；回滚 = 不配置 `multi_task_classification`，
    不影响单任务路径，无需改代码。
  - 若将来改为跨任务共享标签空间或支持多任务推理，属新决策，需新 ADR 覆盖本 ADR 边界。

## 6. 关联

- 契约：[contracts/04-models.md](../contracts/04-models.md)（`MultiTaskClassifier` 与
  字典 `num_classes`）、[contracts/05-training.md](../contracts/05-training.md)
  （任务契约与 DDP 参数）。
- 领域规则：DR-MODEL-11（能力声明优先级）、DR-TRAIN-14（契约校验时机）、
  DR-DATA-11（`DVXDataset` 只读属性语义）。
- 指南：`docs/guides/10-task-classification-multitask.md`（P3）。
- 素材：`docs/multi_task.md`、`docs/history/design/v2_p3_contract.md`。
- 缺陷/限制：BUG-001（DDP 包装下 decode 崩溃，多任务任务已 unwrap，可作为正面对照）；
  多任务推理/导出未实现记入 `docs/todo/unimplemented.md`。
- 变更记录：[CHANGELOG.md](../../CHANGELOG.md) v2.0.0 P3 段。
