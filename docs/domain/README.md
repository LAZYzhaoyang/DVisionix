# 领域规则与隐性契约（domain）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 新增领域规则或改变语义时；每季度评审一次；对应文件/代码位置变化时必须同步
> 相关: `docs/contracts/00-conventions.md`、`docs/architecture/layers.yaml`、`docs/decisions/`、`docs/todo/bugs.md`（P2 交付）、`docs/archive/p2-ids-and-findings.md`（已归档）

## 1. 本目录是什么

`docs/contracts/` 回答「公开 API 长什么样」；**本目录回答「代码里没写进接口、但违反了就是 bug 的规则」**——即领域语义与隐性契约。这些规则此前只存在于代码注释、docstring、测试断言、CHANGELOG 与人的记忆里，本目录把它们显性化，并给出稳定 ID 供代码/文档引用。

每条规则都要求「回代码核实」：规则表与详情里的 `file:line` 是证据，状态列区分「生效」与「待修（BUG-xxx）」。**不得把理想写成现状**：代码没做到的一律标待修并关联 `docs/todo/bugs.md`。

## 2. 编号与文件映射

规则 ID 格式：`DR-<AREA>-<NN>`（两位数、稳定、不复用）。AREA 与文件对应：

| AREA | 文件 | 主题 |
|---|---|---|
| `BOX` | `coordinates-and-masks.md` | 坐标/框格式/mask/ignore/颜色通道/collate |
| `DATA` | `data-semantics.md` | 数据规格/类别表/切分/标注语义/预设数据集 |
| `TRAIN` | `training-semantics.md` | Trainer/DDP/resume/checkpoint/seed/契约校验 |
| `CFG` | `config-semantics.md` | 配置加载/合并/未知键/别名/哈希/workdir |
| `MODEL` | `model-dev-rules.md` | R1-R7/组件协议/注册规则/惰性导入 |
| `ART` | `artifact-contract.md` | 产物路径/日志/指标命名/rank0 归属 |
| `TEST` | `testing-rules.md` | 测试标记/环境/确定性/门禁 |
| `DOC` | 本文件 §7.1（`DR-DOC-*`） | 文档维护规则（索引/同步矩阵/归档/数字来源） |

> 说明：`DR-DOC-*`（文档维护规则）按设计由 `docs/README.md` 第 3 节定义，`tools/check_docs.py` 只扫 `docs/domain/` 作为 DR 定义目录，因此这些规则已在本页 §7.1 用规则表形式定义（`| DR-DOC-01 | …`），当前检查通过。若未来把 DOC 规则移出本目录，需要同步放宽检查器目录假设。

## 3. 规则条目格式

每条规则在对应文件中用**规则表 + 详情**两段式：

```markdown
### DR-TRAIN-03 <冻结标题：不改名、不改号>

| 字段 | 内容 |
|---|---|
| 规则 | 可执行判断（必须/禁止/只能/默认…） |
| 原因 | 为什么（引用 ADR/历史缺陷，如适用） |
| 代码位置 | 实现处 `file:line` + 消费/守护处 `file:line` |
| 检查方式 | 测试文件 / 代码断言 / 人工评审 |
| 违反后果 | 崩溃 / 静默错误 / 历史不可比 / 工程债 |
| 关联 | `C-xxx` / `ADR-xxxx` / `BUG-xxx` / 其它 `DR-*` |
```

- 规则必须**可判断**（能回答「这行代码违反了吗」），不写「注意性能」这类口号。
- 规则如果与当前代码冲突（代码未做到），状态标 `待修` 并关联 `BUG-xxx`，**不能把理想写成现状**。
- 每篇文件结构固定：`## 1. 规则总表`（含关键背景）→ `## 2. 规则详情` → `## 3. 与其他规则的关系`；H1 后 4 行元信息头（状态/受众/更新触发/相关）。

## 4. 代码/文档引用格式

```python
# 规则：DR-TRAIN-03（docs/domain/training-semantics.md）
```

- 只引用稳定 ID + 文件名，**不引用章节号/行号**（文档重排不破坏引用）。
- 标题锚点由 Markdown 标题自动生成（形如 `#dr-train-03-<标题 slug>`）；代码/配置里不必写锚点，`check_docs.py`（P6）校验的是「被引用的 `DR-xxx` 存在且 ID 唯一」。
- 引用其它文件时用相对路径 markdown 链接；引用尚不存在或 P2 并行交付的文件用行内代码路径。

## 5. 新增/修改流程

1. 新规则先判断归属 AREA；同语义已有规则则合并，不重复立规。
2. 写规则 + 证据（代码/测试 `file:line`）+ 原因；若规则改变语义，必须同时开 ADR。
3. 登记到本目录对应文件；在 `docs/README.md` 索引表无需逐条登记（按文件登记即可）。
4. 修改已有规则 = 语义变更：新开 ADR，并在规则里标注生效版本；不得直接改历史规则的含义（可标 `superseded`）。
5. 新增 DR 编号只追加不复用；本页 §7 的规则数与 ID 范围同步更新。

## 6. 与 contracts / decisions 的边界

| 问题 | 去哪 |
|---|---|
| 这个函数签名/返回值/异常是什么 | `docs/contracts/` |
| 代码里没写但必须遵守的语义规则 | 本目录 |
| 为什么当初这样设计、有哪些取舍 | `docs/decisions/` |
| 现在哪里没做到/何时修 | `docs/todo/bugs.md` / `tech-debt.md` |

## 7. 实际规则清单（P2 交付，70 条）

| 文件 | 规则数 | ID 范围 | 主要主题 | 待修条目 |
|---|---|---|---|---|
| `coordinates-and-masks.md` | 9 | `DR-BOX-01`–`DR-BOX-09` | 三层坐标语义、几何同步、decode 像素 xyxy、头格式分层、mask/ignore、DVX 栅格化、RGB、collate | `DR-BOX-06/07`→`BUG-014`（open）；`DR-BOX-09` 已生效（`BUG-008` fixed） |
| `data-semantics.md` | 11 | `DR-DATA-01`–`DR-DATA-11` | classes=label id、data_type↔layout、切分三不变量/ratio 确定性、stratify、labelme、负样本、train/val 不共享、DVXDataset | 无（`DR-DATA-01/10` 已生效：`BUG-007/008/009` fixed；关联 `BUG-012/013/048/051`） |
| `training-semantics.md` | 14 | `DR-TRAIN-01`–`DR-TRAIN-14` | rank0 职责、`train_`/`val_` 前缀、monitor、早停、EMA、累积、DDP、seed、workdir、checkpoint schema、resume、前缀剥离、DDP 标量、契约时机 | 无 BUG 待修（`DR-TRAIN-05/13` 已生效：`BUG-002/003/004` fixed；`train_*` 分片遗留 → `TD-034`） |
| `config-semantics.md` | 7 | `DR-CFG-01`–`DR-CFG-07` | 加载优先级、深合并/`_delete_`、未知键/schema 范围、别名、配置哈希、workdir、必填键/resolved | 无（关联 `BUG-049/050/054`） |
| `model-dev-rules.md` | 13 | `DR-MODEL-01`–`DR-MODEL-13` | R1-R7、decode 策略、input_style、needs_batch、out_channels、forward 契约、Registry、toy 隔离、注册命名、能力声明、惰性导入、展平索引 | `DR-MODEL-04`→`BUG-023`（open）；`DR-MODEL-03/05` 已生效（`BUG-001/005` fixed） |
| `artifact-contract.md` | 8 | `DR-ART-01`–`DR-ART-08` | work_dir 布局、history.csv、best_metrics.csv、events.jsonl、TB tag、ema_last.pt、best.onnx/sidecar、checkpoint/`--trusted` | `DR-ART-06`→`BUG-055`（open）；`DR-ART-07`→`BUG-045`（open；rank0 导出 `BUG-010` fixed） |
| `testing-rules.md` | 8 | `DR-TEST-01`–`DR-TEST-08` | markers/strict、CUDA 双标记、CPU gloo DDP、禁网络/真实数据 skip、E2E 自动发现+strict xfail、确定性/断言、PR 门禁/CI 矩阵/覆盖率、测试纪律 | 无 |
| **合计** | **70** | — | — | 5 条待修（映射 4 个 BUG：`BUG-014/023/045/055`；另 `TD-034`） |

### 7.1 文档体系规则（`DR-DOC`，定义在本文件）

> 归属：文档维护规则；具体流程见 `docs/README.md` §3。`AGENTS.md` §4.3 与各契约/待办文档引用本组规则。

| ID | 规则（可执行判断） | 检查方式 | 状态 |
|---|---|---|---|
| DR-DOC-01 | 改代码必须按 `docs/README.md` §3.1 同步矩阵更新对应文档；public API / 行为 / 指标口径变更必须同 PR 更新 `CHANGELOG` + 一条 ADR + 对应 `docs/contracts/` + `docs/todo/` | `tools/check_docs.py`（索引 / ID / 版本一致性）+ PR 清单人工确认 | 生效 |
| DR-DOC-02 | 新增 / 移动 / 删除文档必须登记 `docs/README.md` 索引并填写「更新触发」；删除前必须确认内容已合并或归档，并在 `docs/archive/README.md` 登记 | `tools/check_docs.py` 的 `index.missing` 检查 | 生效 |
| DR-DOC-03 | 项目状态数字（版本 / 测试数 / 覆盖率 / 文件数 / 组件数 / 性能值）只允许出现在 `docs/todo/status.md`；其它文档引用不复制 | 人工评审 + `tools/check_docs.py` 的版本一致性检查 | 生效 |
| DR-DOC-04 | `docs/archive/` 只读且只作历史证据；当前文档不得把归档内容作为行为依据（引用时必须标注「历史快照」） | 人工评审（P6 可加自动检查） | 生效 |

> 数字口径：本页只写规则条数（规则体系自身的计数）；测试数/覆盖率/版本等**项目状态数字**只在 `docs/todo/status.md`，不在本目录任何文件中复制。

## 8. 规则与旧文档冲突清单（P2 起以本目录为准）

以下旧文档断言与当前代码/规则冲突。**它们不是本目录的依据**；P4 归档 `docs/history/`、P5 迁移旧文档链接时按本表修正。

| # | 旧文档断言 | 代码事实 | 权威规则 | 处置 |
|---|---|---|---|---|
| 1 | `docs/logging.md:44-47`：「rank≠0 的 `val_*` 恒为 0」 | 只有**任务指标**（accuracy/mAP 等，仅 rank0 更新）为 0；`val_loss` 等验证标量自 v2.0.2 起是**全局按样本加权值**（`BUG-002` fixed@37bc823），既不是 0 也不是分片 | `DR-TRAIN-13` | 旧文档表述过宽，新文档写「仅 task 指标成立」，并注明验证标量为全局口径（`BUG-054` 的文档口径仍待逐条修正） |
| 2 | `docs/quick_start.md:64`：EMA 用 `training.callbacks: {type: ema, ...}` 配置 | 实际配置键是 `training.ema`（`training/builder.py:46-60`）；`training.callbacks` 不在 `TRAINING_KEYS` 白名单，写了只会告警且不生效 | `DR-TRAIN-05`、`DR-CFG-03` | 旧写法失效，指南必须改写为 `training.ema` |
| 3 | `docs/training_contracts.md:476`：「DDP：须由 torchrun 启动，且需要 2+ 张 CUDA 卡」 | `ddp` 用例含 CPU gloo 双进程（`tests/test_training/test_ddp_cpu.py`），无需 GPU/torchrun；GPU 冒烟另有 torchrun 前置条件 | `DR-TEST-03`、`DR-TRAIN-07` | 旧断言把「一种验证方式」写成「唯一前提」，需修正 |
| 4 | `docs/logging.md:44-47` 暗示分布式产物全部只由 rank0 写 | `ema_last.pt`（`callbacks/ema.py:152-160`）**仍没有** rank0 守卫（`BUG-055` open）；`best.onnx` 已有 rank0 守卫（`BUG-010` fixed@5c3b316，`tools/train.py:299-330`） | `DR-ART-06/07` | 旧文档遗漏 `ema_last.pt`；新文档写「`best.onnx` 已 rank0，`ema_last.pt` 待修」 |
| 5 | `docs/detection.md:277-282`：DINO 去噪框坐标「现已复用主分支转换」 | v2.0.2 已修复：去噪回归目标=干净 GT、负样本分类目标=背景类、主/DN 自注意力隔离（`models/layers/detr_denoising.py:89-149`、`heads/detection/dino.py:88-120,188-235`） | `DR-MODEL-05` | 旧文档「已修」断言现在成立（`BUG-005` fixed@52a621b）；新文档需补 train 态新输出 `dn_ref_boxes` 与推理不变的说明 |
| 6 | `docs/dataset_spec.md:520-521`：检测/分割必须显式 `DataLoader(..., collate_fn=ds.collate_fn)` | 对 DVXDataset 成立（`data/dvx_dataset.py:126-131`）；公开预设的类级 `collate_fn` 自 v2.0.2 起不再被 `BaseDataset.__init__` 的实例属性遮蔽（`data/base.py:77-87`，`BUG-008` fixed@b0dd1ee），`ds.collate_fn` 能取到 `staticmethod` 函数；`tools/train.py:222-235` 透传该值 | `DR-BOX-09`、`DR-DATA-10` | 旧文档「用户必须显式传」仍成立（DataLoader 不会自动读属性），但预设遮蔽缺陷已修，不再需要用户绕过 |
| 7 | `docs/data.md:397-398`：合成数据 train/val 使用「独立随机种子」 | 实际是 `split` 名派生确定性 `split_seed`（`tools/train.py:97-98`），不读取 `training.seed`；可复现性来自派生种子而非配置 seed | `DR-TEST-06`、`DR-DATA-10` | 表述不准确，新文档写「split 名派生确定性种子」 |
| 8 | `docs/training_contracts.md`/旧 `training` 文档：`training.gradient_clip_value`、`training.callbacks` 等键有效 | schema 白名单无 `gradient_clip_value`/`callbacks`，写了只告警不生效；Trainer 实际读 `gradient_clip_val` | `DR-CFG-03/04`、`DR-TRAIN-06` | 旧键名失效，随 P5 链接迁移修正（`BUG-050/054`） |

> 状态说明：v2.0.2 正确性批次（`ADR-0012`）修复 `BUG-001`…`BUG-010` 后，本表中第 1、4、5、6 行的「代码事实」已更新为**修复后现状**（旧文档断言原文不删，只更新事实与处置列）；仍 open 的条目（如 `BUG-054`、`BUG-055`）保留待修标记。P0 修复不改变本表「以代码为事实」的裁决原则。

## 9. 优先级与维护

- **P2 起**：本目录 + `docs/contracts/` 是规则层权威；与代码冲突时以代码为事实开 `BUG-xxx`，修代码或经 ADR 修规则，**不得两边各说一套**。
- **对 agent 的风险排序**（先读哪篇）：`training-semantics.md` → `model-dev-rules.md` → `coordinates-and-masks.md` → `data-semantics.md` → `config-semantics.md` → `artifact-contract.md` → `testing-rules.md`。
- **每季度评审一次**：核对每条规则的 `file:line` 是否仍指向实现处；行号漂移不改变规则语义，但必须更新证据。
- **并行交付注意**：本目录引用的 `docs/todo/bugs.md`、`docs/contracts/0x-*.md`、`docs/decisions/000x-*.md` 由 P2 其它子任务交付；若尚未落盘，行内以代码路径引用，索引以 `docs/README.md` 为准。
