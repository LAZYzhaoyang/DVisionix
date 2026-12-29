# ADR-0004: DVX 标准数据集与非破坏切分

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改 `dvx_dataset.yaml` 字段语义、`data_type`/`layout` 合法组合、切分算法与不变量、`tools/init_dataset.py` / `check_dataset.py` 行为时（改 `dvisionix/data/spec/` 或 `data/parsers/` 必须同步本 ADR 与 `contracts/03-data.md`、`domain/data-semantics.md`）
> 相关: [contracts/03-data.md](../contracts/03-data.md)、[domain/data-semantics.md](../domain/data-semantics.md)、BUG-007、BUG-008、BUG-013、BUG-014、BUG-048、BUG-051

## 1. 上下文

v2.0.0 的 P1 交付了 DVX 数据集层，P2 把它接入训练入口。做这个决定的直接动因：

1. **真实数据在仓库外、只读**。汽车外观工业检测有 4 套数据（分类 / 检测 / 多任务分类 /
   分割，位于 `/data/lzy/DVisionix/project/data`，见 AGENTS.md §1），不能被训练流程移动、
   改名或复制。
2. **原有数据接入路径不可靠**。公开数据集预设存在缺陷：忽略 `train` 参数导致 val == train
   泄漏（BUG-007）、`collate_fn` 被 `BaseDataset` 实例属性遮蔽导致检测/分割首 batch 崩溃
   （BUG-008）、COCO/Cityscapes/ADE20K 的类别 id 未重映射（BUG-048）；自定义数据集则是
   「每套数据一套隐式目录约定」，无法校验也无法迁移。
3. **任务类型多**：分类、多任务分类（一图一任务但任务类表独立）、检测、分割，
   需要同一份描述格式覆盖；`data_type` 只描述「有什么标注」，不决定「训练什么」。
4. **需要可复现且非破坏的切分**：切分结果要能在内存中生成、固定 seed 可复现、
   可保存复用，且绝不移动原始文件。
5. **需要只读体检**：类别顺序、框/多边形质量、切分预览必须在训练前可见，
   `tools/init_dataset.py` 只生成规格草稿，`tools/check_dataset.py` 只做统计与判定，
   两者都不写数据。

设计原则由 P1 实现契约固定（`docs/history/design/v2_p0_p1_contract.md` §P1-0），
使用说明见 `docs/dataset_spec.md`。

## 2. 决策

**一个数据集 = 一个根目录 + 一份 `dvx_dataset.yaml`（version 1）；切分只在内存中生成索引；
配套只读体检工具。**

1. **规格最小集**：`version` / `data_type` / `layout` / `root` / `classes`（多任务为 `tasks`），
   其余字段有默认值。`data_type` ∈ {classification, multi_task_classification, detection,
   segmentation}，`layout` ∈ {folder_per_class, labelme}，组合必须合法。
2. **类别表语义**：单任务数据集的所有标注共用一张类别表，`classes` 顺序即 label id；
   多任务每个任务一张独立类别表（`tasks[*].classes`），任务目录不得重叠。
   类别顺序一旦用于训练不得随意调整。
3. **非破坏切分**：`ratio`（seed + 分层 + `rel_path` 排序 + 最大余数法）、`dir`（目录映射）、
   `list`（JSON/YAML 清单）三种模式只生成「样本下标 → split」的索引
   （v1 切分实现已按 [ADR-0018](0018-single-dvx-v2-switch.md) 退出；现行 v2 切分与 manifest 见该 ADR 与数据契约）；
   统一校验：两两不重叠、完整覆盖、`train` 必须存在且非空、每样本恰好一次。
   `SplitResult` 可保存/加载复用，但**与数据集内容绑定**，数据增删后必须重新生成。
4. **解析器**：`folder_per_class` 按「最近的类别祖先目录」归属；`labelme` 按同目录同 stem
   的 `.json` 解析，rectangle → boxes、polygon → segments，多边形按需栅格化为掩码
   （背景固定 0，后写覆盖先写，越界裁剪）。
5. **`DVXDataset`**：按 split 输出 `Sample` 契约（分类 `label`、多任务 `label`+`task`、
   检测 `boxes`+`labels`、分割 `mask`），提供 `classes` / `task_names` / `num_classes` /
   `task_num_classes` / `refs` / `split_result` 只读属性，并自带 `collate_fn`。
6. **只读工具**：`tools/init_dataset.py` 推断 layout、生成规格草稿、显式打印所有推断；
   `tools/check_dataset.py` 做类别/样本统计、框与多边形质量检查、`--split-preview` 与
   `--json`，不修改任何数据。两者都不自动改写磁盘。
7. **接入训练**：`data.dataset: dvx` + `data.spec` 专用分支构建（`DVXDataset` 未注册
   `DATASETS`，DR-DATA-11）；`configs/examples/` 提供四份外部数据模板。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）DVX schema + 非破坏切分 + 只读体检 | 四种任务统一、非破坏、可复现、可体检 | 需要维护 schema 与解析器；语义去重等不变量不在保证范围 | — |
| B 采用 COCO 格式 | 生态成熟、工具链丰富、检测/实例分割事实标准 | 只覆盖检测/实例分割；分类/多任务需另立格式；转换要复制或重写标注，破坏原始数据 | DVX 明确「不做格式转换」（dataset_spec §9） |
| C 自研目录约定（隐式，如 `train/`、`val/` 目录即切分） | 零 schema 成本、目录即文档 | 目录语义隐式、无法校验、每数据集一套；类名/顺序不可控 | 隐式约定正是 BUG-007/008 类问题的温床 |
| D 原地移动文件做 train/val 切分 | 直观、对下游透明 | 破坏原始数据；仓库外只读数据不可行；不可逆 | 违反「只读、非破坏」硬约束 |
| E 只做切分、不做体检工具 | 范围小、交付快 | 类别顺序错误/坏框/泄漏要到训练才发现 | 体检成本极低，收益直接 |

## 4. 后果

- **正面**：
  - 四套真实数据与自定义数据共用一份可校验的描述格式，类别顺序显式且可审计。
  - 切分非破坏、可复现、可保存复用；`dir`/`list` 支持数据本身已按目录或清单划分的场景。
  - 体检工具把「类别顺序、坏框、空标注、切分覆盖」问题提前到训练之前。
  - 相对 COCO 不做格式转换，原始标注保持原样，仓库外只读数据可用。
- **负面**（必须承认的边界）：
  - **切分不变量只保证「索引不重叠、完整覆盖」，不保证语义去重**。真实数据存在同帧多相机、
    连续帧等近重复，切分器没有 group/session 能力，近重复样本会跨 split 泄漏
    （BUG-013）；这是方法学风险，ADR 不承诺指标可比性。
  - **`ignore_index` 未被消费**：spec 只做校验与展示，`DVXDataset` 栅格化背景固定为 0；
    训练配置的 `ignore_index` 必须与 spec 一致，否则 void 像素会被当成类别参与 loss/指标
    （BUG-014）。
  - **公开数据集预设另有缺陷**：val == train 泄漏（BUG-007）、collate 遮蔽首 batch 崩溃
    （BUG-008）、类别 id 未重映射（BUG-048）——DVX 自身可用，不代表其它数据路径可用。
  - **dir 模式的扫描范围坑**：`dir_map` 不收敛扫描范围，同一图片可能以两个 `rel_path`
    被计入，需要 `dir_map` 覆盖全部扫描结果或只保留切片目录。
  - **schema 容错有代价**：未知字段只告警不报错（`splits` 误写成 `split` 会被忽略）；
    YAML 会把纯数字类名推断成非字符串（必须加引号）。
  - **`DVXDataset` 未注册 `DATASETS`**：只能经 `data.dataset: dvx` 专用分支构建，
    `build_dataset({...})` 不能按名字构建（DR-DATA-11）。
- **风险**：
  - 语义泄漏会让指标偏乐观而被误读为模型效果（BUG-012 的伪标签问题同理）。
  - `SplitResult` 陈旧下标只查越界不查语义错位（BUG-051），数据变更后复用旧切分可能指向
    别的样本。
  - 分割背景类两套语义（mask 背景 0 vs 训练 ignore_index 255）容易混用（DR-BOX-06/DR-DATA-08）。

## 5. 验证与回滚

- 验证方式：
  - `tests/test_data/`（spec 校验、类别表、三种切分、解析器、DVXDataset、真实数据验收）。
  - `tools/check_dataset.py --split-preview --json` 对四套真实数据体检；
    `python tools/init_dataset.py` 只生成草稿、不写数据。
  - 训练链路：`tests/test_training/test_dvx_config_smoke.py`（装配不真正训练）与
    `configs/examples/dvx_*.yaml` 模板；真实数据 1 epoch 只作为链路证据。
- 回滚条件与方式：
  - DVX 已是 v2 公开数据契约，回滚等于恢复旧的隐式目录约定，代价高于收益；如必须更换格式，
    应新增 `data_type`/adapter 而不是修改 DVX 语义。
  - 切分算法变更（如引入 group 去重）属行为变更，需新 ADR 并保留旧 `SplitResult` 的兼容读取。

## 6. 关联

- 契约：[contracts/03-data.md](../contracts/03-data.md)（`Sample`/`DVXDataset`/schema/切分 API）。
- 领域规则：[domain/data-semantics.md](../domain/data-semantics.md)
  （DR-DATA-01..11：类别顺序、`data_type` 语义、切分不变量、忽略标签、负样本）。
- 指南：`docs/guides/04-datasets.md`（P3）。
- 素材：`docs/dataset_spec.md`（细化为契约与指南）、
  `docs/history/design/v2_p0_p1_contract.md`（P1 设计原则与实现裁决）。
- 缺陷与限制：BUG-007/008/013/014/048/051；`LIM` 见 `docs/todo/unimplemented.md`（P2）。
- 后续：ADR-0005（任务 ↔ `data_type` 契约）建立在 DVX 的 `data_type` 之上。
