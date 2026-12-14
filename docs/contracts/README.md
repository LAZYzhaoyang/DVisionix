# 契约文档体系（contracts）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 修改契约编号规则、稳定性等级、公开 API 覆盖范围、修改流程或与 `_inventory.md` 的关系时**必须**同步
> 相关: [docs/README.md](../README.md)、[00-conventions.md](00-conventions.md)、[status.md](../todo/status.md)、`DR-DOC-01`、`DR-MODEL-02`、[_inventory.md](_inventory.md)（自动生成）

本目录把「代码实际承诺了什么」写成可评审、可机器检查的条目。**违反契约 = bug**：修代码，或经 ADR 修契约；不得两边各说一套（真相优先级见 [docs/README.md](../README.md)）。

## 1. 契约是什么 / 不是什么

契约对象 = **公开 API + 模块级规则 + 错误与降级语义**：

- 公开 API：包级 `__init__` 导出、注册表可构建的类/函数、CLI 参数与退出码、配置键、异常族、数据规格字段。
- 模块级规则：跨函数/跨类必须成立的不变量（如切分不覆盖、配置哈希参与 resume 校验）。
- 错误与降级：何时抛哪个领域异常、`hint` 文案要求、可选依赖缺失时降级还是报错。

| 内容 | 权威位置 | 契约文档不重复写 |
|---|---|---|
| 为什么这样设计 | [decisions/](../decisions/README.md)（ADR，只增不改） | 设计动机与历史权衡 |
| 代码没写进接口、但违反即 bug 的隐性语义 | [domain/](../domain/README.md)（`DR-*`） | 领域规则的完整论证 |
| 使用者怎么做 | [guides/](../guides/) | 安装 / 快速开始 / 教程 |
| 系统怎么组成、数据怎么流 | [architecture/](../architecture/) | 模块图、运行时序 |
| 现在缺什么、数字基线 | [status.md](../todo/status.md)、`docs/todo/` | 版本/测试数/覆盖率/组件数 |
| API 全集（自动生成） | `docs/contracts/_inventory.md`（P6） | 逐项清单 |

写法约束：只写公开可见行为；不写使用教程；所有签名/默认值/异常回代码核实，行号写入「实现位置」列；不写未核实的数字；不把「计划/未实现」写成「现状」（标 `状态: 待修（BUG-xxx）`）。

## 2. `C-xxx` 编号、稳定性等级与引用规则

契约条目 ID 格式 `C-<AREA>-<NN>`：两位数字、**在本文件内自增、不复用**（删除条目后编号作废）。**定义格式**：ID 必须是条目行首——`#### C-XXX-NN <对象名>` 标题，或表格首列（`| C-XXX-NN |`）；`tools/check_docs.py` 据此建立 ID 索引并校验「被引用的 ID 必须已定义」「同一 ID 不在两个文件重复定义」。正文引用可散见。

| AREA | 文件 | 覆盖对象 |
|---|---|---|
| `CONV` | `00-conventions.md` | 全局约定（命名/类型/异常/副作用/设备/降级/稳定性） |
| `CFG` | `01-config.md` | `Config`、schema、CLI 覆盖、默认配置、配置哈希 |
| `REG` | `02-registry.md` | `Registry` / `build_from_cfg`、注册名、惰性导入 |
| `DATA` | `03-data.md` | `Sample` / `BaseDataset` / transforms / DVX spec / parsers / split / collate / presets |
| `MOD`、`TRAIN`、`MET`、`INF`、`EXP`、`TOOL` | `04`–`09` | 模型 / 训练 / 指标 / 推理 / 导出 / CLI |

**跨文件引用**：引用他文件的 C-ID 时同时给出文件路径（如 `01-config.md` 的 `C-CFG-07`），不假设 ID 全局唯一；`DR-*` / `ADR-*` / `BUG-*` / `LIM-*` 才是全局稳定 ID。代码注释引用规则只用稳定 ID，不写章节号。

稳定性等级（每个公开对象必须属于其一；模块契约在 §1 范围表按对象标注，条目行可不再重复；未标注默认 `stable`）：

| 等级 | 承诺 | 变更要求 |
|---|---|---|
| `stable` | 遵循语义化版本 | 破坏性变更 → ADR + CHANGELOG + 主版本 |
| `experimental` | 可随时变更，不保证兼容 | 必须在模块契约显式标注；变更仍需 CHANGELOG |
| `deprecated` | 保留但将在下个主版本移除 | 必须给出替代方案 + 运行期告警 |

已知标记（v2.0.2 基线，P0/P1 修复批次未新增/删除标记）：`deprecated` = 注册表旧选择器 `name`（发出 `DeprecationWarning`）；`experimental` = `EXPORTERS` 的 `tensorrt`（注册但未实现）、DVX `seg_mode: query`（schema 接受、数据层未实现）、`MaskAveragePrecision`/`PanopticQuality` 的边界口径。预设 pipeline 类 `ClassificationTransforms` / `DetectionTransforms` / `SegmentationTransforms` 虽保留旧类名（docstring「兼容旧 API」），仍是内置任务的现用预设实现，属 `stable`。

## 3. 公开 API 覆盖范围

必须立约的对象（`_inventory.md` 是完整性兜底）：

- **包级导出**：根包 `__all__` 与 PEP 562 懒加载导出（`build_model` / `build_dataset` / …、若干注册表对象、`__version__`）；各子包 `__all__`。
- **注册表可构建对象**：全部全局注册表的每个注册键（键清单与数量以运行时 `Registry.keys()` 为准，见 [status.md](../todo/status.md)）；组件行为契约归 `04`–`08`。
- **CLI**：`tools/*.py` 的参数、必填项、退出码、产物（`09-tools-cli.md`）。
- **配置键**：schema 白名单 + 默认配置提供键 + 入口实际消费键（`01-config.md`）。
- **异常**：`dvisionix.errors.__all__` 的异常类与 raise 语义（[00-conventions.md](00-conventions.md)）。
- **数据规格**：`dvx_dataset.yaml` v1 字段与合法组合（[03-data.md](03-data.md)）。

不立约：`_` 前缀属性/函数、模块内部辅助、docstring 示例、未导出的实现细节——可随重构变化；但一旦被文档/示例引用，就必须在对应模块契约登记（先补契约再改文档）。

## 4. 修改契约的流程

1. 改代码前先查对应契约条目，确认是 `stable` 还是可变动；与契约冲突先停手（命中 `AGENTS.md` 的「高风险停手条件」）。
2. 改 API/行为：同步 ① 本目录对应条目（含「实现位置」行号）② `CHANGELOG.md` ③ 用户可见则 `docs/guides/` ④ `docs/todo/`（BUG/TD/LIM/status）——即 `DR-DOC-01`。
3. 新增注册组件：注册 + 可运行配置 + 测试 + 契约条目 + status（`DR-MODEL-02`）；`_inventory.md` 用 `python tools/gen_docs_inventory.py` 重新生成。
4. **破坏性变更**（删/改公开签名、配置格式、DVX schema、checkpoint/导出契约）：先写 ADR 并按主版本发布；`deprecated` 对象至少保留一个次版本并给出替代方案与告警。
5. 契约之间冲突：以代码+测试为最高裁决；修文档并在 [bugs.md](../todo/bugs.md) 登记；若代码才是错的，则开 BUG 修代码。

## 5. `_inventory.md` 如何兜底完整性

- **来源**：`tools/gen_docs_inventory.py` 从运行时代码 + AST 生成——注册表键（`Registry.keys()`）、包级 `__all__`、CLI 参数（AST）、异常族与 raise 统计、schema 白名单/默认 YAML 键、测试口径；`--check` 用于 CI 漂移检查（不一致即失败）。
- **作用**：回答「有没有漏写契约」；`check_docs.py` 校验 inventory 条目都能在对应契约文档中找到（`C-*` / 注册键 / 配置键出现）。
- **边界**：inventory 只证明「存在」，不证明「行为正确」；签名/默认值/异常仍以本目录文字为准。计数以运行时实测为唯一口径（**不能数装饰器行数**：循环注册与双键会让静态计数失真）。

## 6. 与 `00-conventions.md` 的关系

[00-conventions.md](00-conventions.md) 是**所有模块契约的前置约束**：命名、类型/形状、异常族、副作用、设备/dtype、可选依赖降级、日志文案。各模块契约只能细化、不得违反；模块契约与 `00` 冲突时以 `00` + 代码为准并登记 BUG。阅读顺序：本页 → [00-conventions.md](00-conventions.md) → 对应模块契约 → [domain/](../domain/README.md)（规则）→ [status.md](../todo/status.md)（现状）。
