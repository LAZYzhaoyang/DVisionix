# ADR-0003: 分层规则 R1-R7 与 AST 分层检查器

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改分层规则、`docs/architecture/layers.yaml` 清单结构、检查器判定逻辑或例外登记流程时（改 `tools/check_layering.py` / `layers.yaml` 必须同步本 ADR、`domain/model-dev-rules.md` 与 AGENTS.md 第 4 节第 1 条）
> 相关: [domain/model-dev-rules.md](../domain/model-dev-rules.md)、[docs/architecture/layers.yaml](../architecture/layers.yaml)、[docs/architecture/00-overview.md](../architecture/00-overview.md)、DR-MODEL-01

## 1. 上下文

v0.13.0 起，model 层用七条调用规则（R1-R7）约束组件依赖；v1.0.0 把它们写进
[CodePlan.md](../archive/legacy-codeplan.md) 第四章（含分层调用图、各层职责表、R2 例外清单）。
但这些规则**只有文字**，评审靠人肉记忆，结果出现了「规则声称 decode 契约统一、
实际 2/11 违约」这类事故（v1.0.0 的 D1，见 `docs/history/v1.1_plan.md:57`，P4 迁移为 `docs/archive/v1.1-plan.md`）。
v2 P0 的结论是：**可静态判定的规则必须变成机器门禁**，语义规则继续人工评审，两者显式区分。

P0 交付了机器可读清单 [docs/architecture/layers.yaml](../architecture/layers.yaml) 与
基于 `ast` 的检查器 [tools/check_layering.py](../../tools/check_layering.py)，并把
「仓库零违规」纳入 pytest 门禁；`docs/architecture.md` 记录了编号、清单结构、用法与限制。

## 2. 决策

**保留 CodePlan R1-R7 作为语义规则，只把其中可静态判定的部分收口成清单 + AST 检查器（R1-R3）；
两套编号显式声明不一一对应。**

1. **分层编号**：`level` 0 = 最上层（assembly：detectors/classifiers/segmenters），
   1 = component（heads/losses/backbones/necks），2 = foundation（layers/postprocess），
   3 = shared（models/base），4 = infrastructure（registry/errors/utils）。
   数字越大越底层，依赖只能自上而下。
2. **检查器规则**（判定逻辑见 [tools/check_layering.py:349](../../tools/check_layering.py#L349)）：
   - R1：目标 `level` < 源 `level` 即向上依赖（目标为 level 3/4 共享层时天然放行）；
   - R2：同层且属于**不同 unit**（如 heads 与 losses）禁止互相 import；
   - R3：`component` 层**包内部**非 `__init__.py` 的兄弟模块互相 import 必须命中
     `layers.yaml` 的 `exceptions`。
3. **编号显式不对应**：检查器 R1 ≈ CodePlan R1；检查器 R2 ≈ CodePlan R2 前半段；
   检查器 R3 是 CodePlan R2「子包内支撑模块先登记再复用」的门禁化；CodePlan R3（职责边界）
   与 R4-R7（decode 策略 / Registry 构建 / 新增组件流程 / 组合器目录）**不在检查器内**。
   这一点必须写在读代码评审意见的入口处（旧 `docs/architecture.md` 的对应章节；P4 拆分后见
   `architecture/01-module-map.md` 与 `architecture/04-quality-gates.md`），
   避免「检查器 R3 通过 = R3 职责边界成立」的误读。
4. **例外先登记后改代码**：新增例外必须与引入它的代码同一变更，写入 `layers.yaml` 的
   `exceptions`（`from`/`from_glob`、`to`/`to_glob`、`rule`、`reason`），优先选择下沉实现或
   Registry 注入，例外是兜底手段（docs/architecture.md §6）。
5. **当前例外**：清单中的例外均为 R3——backbones 共享 `feature.py`、`NMSFreeYOLOHead` 继承
   `YOLOHead`、losses 子包内共享支撑模块、losses 顶层模块间共享；清单中**没有 R2 例外**
   （R2 例外原则上不允许）。
6. **范围边界**：只扫描 `dvisionix/**/*.py`，只判定能映射到清单的模块；`data/`、`training/`、
   `config/`、`metrics/`、`export/`、`inference/` 等当前不在清单内，被完全跳过；
   `inference/` 允许 import `training.tasks` 是**有意设计**（复用训练期预设变换），
   若将来把 `inference/` 纳入清单必须同时登记例外或改为注册表注入。
7. **门禁**：`python tools/check_layering.py` 退出码 0/1/2；`tests/test_architecture/` 对真实
   仓库断言零违规，并用 `tmp_path` 迷你包自测 R1/R2/R3 能抓到违规、例外能放行、CLI 契约成立。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）清单 + AST 检查器（R1-R3）+ 人工评审 R4-R7 | 可静态判定的部分零成本长期守护；语义规则仍由人判断 | 两套编号易混、覆盖范围有限 | — |
| B 只保留文字规则、不建检查器 | 成本最低、不误伤 | 规则靠记忆，违约无声（v1.0.0 已证明会发生） | 无门禁的规则等于建议 |
| C 用 import 期断言或运行时 hook 检查 | 能覆盖动态导入 | 需要导入 torch、拖慢启动、无法在 CI 最前面跑 | 与「检查器不依赖运行环境」目标冲突 |
| D 用 import-linter 等第三方工具 | 现成生态、配置化 | 新增依赖、语义模型与本项目 unit/level 概念不匹配 | 自定义 unit 语义（双注册/子包例外）要求高 |

## 4. 后果

- **正面**：
  - 分层违约在提交前即可发现，且检查器不 import torch、秒级完成，可放在 CI 最前。
  - `layers.yaml` 成为分层成员与例外的单一事实来源，评审时 diff 可见。
  - R3 把「先登记再复用」从口头约定变成门禁，避免例外悄悄扩散。
  - 检查器自身有自测（迷你包构造违规/放行），规则语义不会因误改而静默失效。
- **负面**（必须承认的边界）：
  - **检查覆盖率有限**：`dvisionix/` 下约四成 Python 模块不在清单映射内（`data/`、`training/`、
    `config/`、`metrics/`、`export/`、`inference/` 等）。这些模块之间的跨层依赖、
    循环依赖**完全没有机器门禁**（规模与检查结论见 [docs/todo/status.md](../todo/status.md)）。
  - **「0 违规」不等于 R4-R7 成立**：decode 统一契约、组合器只经 Registry 构建、
    新增组件流程、组合器子包组织仍靠专项测试与人工评审；把检查器通过当成架构合格是误读。
  - **两套编号增加心智负担**：检查器 R2/R3 与 CodePlan R2/R3 语义不同，代码注释与评审意见
    若只写「R2」会产生歧义。
  - **例外机制可能被滥用**：宽通配（`**/*.py`）会让门禁形同虚设；检查器只校验 `reason` 非空，
    不判断理由是否成立，且**未命中的例外不会报错**（docs/architecture.md §7）——过期例外
    需要人工清理。
  - **AST 只做静态解析**：`importlib` / 条件导入不会被发现；读取失败或语法错误的文件只告警跳过。
- **风险**：
  - 清单与代码漂移：新增模块若一直不在清单内，检查器覆盖比例会继续下降而无人察觉。
  - 例外膨胀后，R3 门禁逐渐退化为「登记即可 import」。
  - 检查器未单独接入 CI 脚本，当前仅靠 `tests/test_architecture` 在 pytest 中兜底；
    pytest 若被裁剪/跳过，门禁会消失。

## 5. 验证与回滚

- 验证方式：
  - `python tools/check_layering.py`：要求 `violations == []`；`--json` 的
    `exceptions_used` 中每条例外 `hits > 0`（否则说明路径写错或已过期）。
  - `python -m pytest tests/test_architecture -q`：真实仓库零违规 + R1/R2/R3 自测 + CLI 退出码。
  - `layers.yaml` 变更与实现变更必须同一提交，评审同时看两边 diff。
- 回滚条件与方式：
  - 检查器可用 `--no-fail` 仅报告不失败；线上门禁禁用属流程回退，需在变更说明中记录。
  - 若某规则误伤大量合法代码，回滚方式是**收窄规则或登记例外**，而不是删除检查器；
    删除检查器必须另开 ADR 并说明替代门禁。

## 6. 关联

- 清单与检查器：[docs/architecture/layers.yaml](../architecture/layers.yaml)、
  [tools/check_layering.py](../../tools/check_layering.py)、
  [tests/test_architecture/](../../tests/test_architecture/)。
- 规则与说明：旧 CodePlan 第四章（P4 归档后见 [docs/archive/README.md](../archive/README.md)
  的 CodePlan 拆分表）；旧 `docs/architecture.md` 为过渡文档，P4 拆分后内容进
  `architecture/01-module-map.md` 与 `architecture/04-quality-gates.md`。
- 领域规则：DR-MODEL-01（R1-R3 分层与 layers.yaml 例外）。
- 缺陷背景：v1.0.0 D1（decode 契约 2/11 违约）说明文字规则必须配门禁。
- 后续：ADR-0011（测试基线/门禁策略）承接「分层门禁弱点」的记录；检查器覆盖面的扩展
  （把 `data/` 等纳入清单）是后续独立决策。
