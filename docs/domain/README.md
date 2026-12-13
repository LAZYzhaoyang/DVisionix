# 领域规则与隐性契约（domain）

> 状态: 草稿（P0 骨架；P2 用 P1 规则收割结果填充）
> 受众: agent / 维护者
> 更新触发: 新增领域规则或改变语义时；每季度评审一次
> 相关: `docs/contracts/00-conventions.md`、`docs/architecture/layers.yaml`、`docs/decisions/`

## 1. 本目录是什么

`docs/contracts/` 回答「公开 API 长什么样」；**本目录回答「代码里没写进接口、但违反了就是 bug 的规则」**——即领域语义与隐性契约。这些规则此前只存在于代码注释、docstring、测试断言、CHANGELOG 与人的记忆里，本目录把它们显性化，并给出稳定 ID 供代码/文档引用。

## 2. 编号与文件映射

规则 ID 格式：`DR-<AREA>-<NN>`（两位数、稳定、不复用）。AREA 与文件对应：

| AREA | 文件 | 主题 |
|---|---|---|
| `BOX` | `coordinates-and-masks.md` | 坐标/框格式/掩码/颜色通道 |
| `DATA` | `data-semantics.md` | 数据规格/切分/类别表/标注语义 |
| `TRAIN` | `training-semantics.md` | 训练/分布式/resume/checkpoint 语义 |
| `CFG` | `config-semantics.md` | 配置优先级/合并/未知键/哈希 |
| `MODEL` | `model-dev-rules.md` | R1-R7/组件协议/注册规则 |
| `ART` | `artifact-contract.md` | 输出产物/日志/指标命名 |
| `TEST` | `testing-rules.md` | 测试标记/环境/确定性 |
| `DOC` | `docs/README.md`（第 3 节） | 文档维护规则（索引/同步矩阵/归档） |

## 3. 规则条目格式

每条规则在对应文件中用**规则表 + 详情**两段式：

```markdown
### DR-TRAIN-03 <一句话标题>

| 字段 | 内容 |
|---|---|
| 规则 | 可执行判断（必须/禁止/只能/默认…） |
| 原因 | 为什么（引用 ADR/历史缺陷，如适用） |
| 代码位置 | `dvisionix/training/trainer.py:651` |
| 检查方式 | 测试文件名 / 代码断言 / 人工评审 |
| 违反后果 | 崩溃 / 静默错误 / 历史不可比 / 工程债 |
| 状态 | 生效 / 待修（关联 BUG-xxx） |
```

- 规则必须**可判断**（能回答「这行代码违反了吗」），不写「注意性能」这类口号。
- 规则如果与当前代码冲突（代码未做到），状态标 `待修` 并关联 `BUG-xxx`，**不能把理想写成现状**。

## 4. 代码/文档引用格式

```python
# 规则：DR-TRAIN-03（docs/domain/training-semantics.md#dr-train-03）
```

- 只引用 ID，不引用章节号/文件行号（文档重排不破坏引用）。
- `check_docs.py` 校验：被引用的 `DR-xxx` 必须存在、锚点必须可定位。

## 5. 新增/修改流程

1. 新规则先判断归属 AREA；同语义已有规则则合并，不重复立规。
2. 写规则 + 证据（代码/测试 `file:line`）+ 原因；若规则改变语义，必须同时开 ADR。
3. 登记到本目录对应文件；在 `docs/README.md` 索引表无需逐条登记（按文件登记即可）。
4. 修改已有规则 = 语义变更：新开 ADR，并在规则里标注生效版本；不得直接改历史规则的含义（可标 `superseded`）。

## 6. 与 contracts / decisions 的边界

| 问题 | 去哪 |
|---|---|
| 这个函数签名/返回值/异常是什么 | `docs/contracts/` |
| 代码里没写但必须遵守的语义规则 | 本目录 |
| 为什么当初这样设计、有哪些取舍 | `docs/decisions/` |
| 现在哪里没做到/何时修 | `docs/todo/bugs.md` / `tech-debt.md` |

## 7. 当前规则清单（P2 填充）

| 文件 | 计划规则数 | 状态 |
|---|---|---|
| `coordinates-and-masks.md` | ~8 | 待写(P2) |
| `data-semantics.md` | ~10 | 待写(P2) |
| `training-semantics.md` | ~12 | 待写(P2) |
| `config-semantics.md` | ~6 | 待写(P2) |
| `model-dev-rules.md` | ~10 | 待写(P2) |
| `artifact-contract.md` | ~7 | 待写(P2) |
| `testing-rules.md` | ~6 | 待写(P2) |

## 8. 优先级（P1 收割后确定）

P2 首先落地对 agent 风险最高的规则：DDP rank0 职责与指标口径、checkpoint/resume 语义、DVX 切分不变量、box/mask 格式、配置优先级。其余按 P1 报告排序。
