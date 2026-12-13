# ADR-0002: 配置驱动 + 注册表 + 惰性导入

> 状态: 生效
> 受众: maintainer
> 更新触发: 修改组件注册/构建方式、配置加载与合并语义、顶层导入策略时（改 `dvisionix/registry.py` / `dvisionix/config/` / `dvisionix/__init__.py` 必须同步本 ADR 与 `contracts/01-config.md`、`contracts/02-registry.md`）
> 相关: [contracts/01-config.md](../contracts/01-config.md)、[contracts/02-registry.md](../contracts/02-registry.md)、[domain/config-semantics.md](../domain/config-semantics.md)、BUG-049、BUG-053

## 1. 上下文

旧 `CodePlan.md`（P4 归档快照，拆分去向见 [docs/archive/README.md](../archive/README.md)）第一章把项目定位为「个人使用的 PyTorch 视觉算法工具箱」，
并给出三条硬目标：**配置驱动**（所有可替换组件由 YAML 构建）、**组件注册**（统一 Registry，
注册即可用，不改 `__init__` 硬编码）、**模型组件化**（backbone → neck → head → detector 自由组合）。
v1.0.0 已按这三条落地，v1.1/v2.0 又做了两处结构性调整，决策必须放在一起看：

1. **为什么是 YAML**：实验的变更面主要在配置（组件选择、超参、数据源），而不是代码。
   配置需要继承（`_base_`）、深度合并、`_delete_` 整体替换、CLI 覆盖与可哈希（`config_hash`
   参与 workdir 命名与 resume 校验）。实现见 [dvisionix/config/config.py:49](../../dvisionix/config/config.py#L49)
   与 [dvisionix/config/config.py:88](../../dvisionix/config/config.py#L88)。
2. **为什么统一 Registry**：组件种类多（模型/骨干/颈部/头/层/数据集/变换/任务/损失/指标/
   导出器/优化器/调度器），若每类各写工厂，新增组件要改核心代码。统一 `Registry` 提供
   `register` / `build` / `build_from_cfg`（[dvisionix/registry.py:25](../../dvisionix/registry.py#L25)）。
3. **注册键约定**：`type` 是标准选择器，`_name_` 是显式别名，`name` 是兼容旧用法
   （仅在值确实是注册名时消费并告警），其余字段原样传给构造函数
   （[dvisionix/registry.py:90-142](../../dvisionix/registry.py#L90-L142)）。双注册
   （类名 + snake_case）覆盖各组件注册表；`TASKS` / `OPTIMIZERS` / `EXPORTERS` 为单键
   （类名或工厂名），`SCHEDULERS` 为函数键 + 别名（如 `one_cycle`）。
4. **为什么惰性导入**：v1.0.0 顶层无条件导入 `config/data/export/metrics/models/training/utils`，
   连 `from dvisionix.config import Config` 都会被迫加载 torch/torchvision/cv2。v1.1 改为
   PEP 562 模块级 `__getattr__`（[dvisionix/__init__.py:66](../../dvisionix/__init__.py#L66)），
   顶层只保留 `__version__` 与按需导出。
5. **代价已知**：注册发生在子模块导入时，因此「注册表是空的」不是 bug，而是惰性导入的
   语义结果；同时 schema 校验只覆盖一层键（见 §4）。

## 2. 决策

**组件一律从 YAML 配置经统一 Registry 构建；顶层导入保持惰性；注册表按需填充。**

1. **配置驱动**：入口（`tools/train.py` / `infer.py` / `export.py`）只读配置，
   不做 `if task_type == ...` 式的组件硬编码；组件替换通过配置键完成。
2. **统一 Registry**：新组件 = 一个类/函数 + 一次注册；构建统一走
   `Registry.build(cfg)` / `build_from_cfg`。未知注册名抛 `KeyError`（当前行为，异常族化见 BUG-053），
   配置缺 `type` 抛 `KeyError`，`type` 非 str/callable 抛 `TypeError`。
3. **选择器优先级**：`type` > `_name_` > `name`（兼容路径，发 `DeprecationWarning`）；
   除被选中的键外其余字段全部作为构造参数。这是既有官方配置迁移到 `type` 之后的既定契约，
   不允许再以 `name` 作为首选写法。
4. **双注册 + 单键例外**：需要同时支持编程式类名与 YAML snake_case 的注册表做双注册；
   `TASKS`（循环注册类名）、`OPTIMIZERS`（torch 优化器工厂）、`EXPORTERS`（格式名）
   保持单键；`SCHEDULERS` 允许同一函数多个别名。
5. **惰性导入**：`import dvisionix` 不加载重依赖；访问 `dvisionix.models` 等子模块或经
   `__getattr__` 取注册表/构建函数时才导入。**使用注册表前必须显式导入会填充它的子模块**。
6. **配置系统契约**：`_base_` 链 → 当前文件 → CLI 覆盖的顺序；默认配置不自动生效；
   `validate(required_keys)` 只查存在性，`validate_schema(task_type)` 做类型/取值校验并对
   未知键告警（[dvisionix/config/schema.py:97](../../dvisionix/config/schema.py#L97)）。
7. **边界**：惰性导入是 v1.1 的公开 API 语义变更（已登记 CHANGELOG）；改回 eager import
   需要新 ADR。注册表键名一经发布不得静默改名（属公开 API，见 AGENTS.md §5 停手条件）。

## 3. 备选方案与取舍

| 方案 | 优点 | 缺点 | 为什么没选 |
|---|---|---|---|
| A（采纳）YAML + 统一 Registry + 惰性导入 | 组件替换不改代码、配置可组合/可哈希、import 快 | 注册表按需填充、错误延迟到构建期、schema 覆盖有限 | — |
| B 硬编码工厂 / `if type ==` 分支 | 类型明确、报错早、调试简单 | 组件爆炸后工厂不可维护；新增组件必须改核心；配置无法覆盖 | 与「注册即可用」目标直接冲突 |
| C 引入 mmcv / mmengine 等外部注册表框架 | 生态成熟、功能全 | 引入重量级依赖（违反 AGENTS.md §5 与 P0 全局约束）、契约不可控 | 项目定位是轻量工具箱，依赖面必须可控 |
| D 保持 eager import、顶层总是加载全部子模块 | 注册表永远完整，直觉简单 | `from dvisionix.config import Config` 被迫加载 torch 视觉栈 | v1.1 已明确改为惰性并登记为 API 语义变更 |
| E 每个注册表独立实现构建逻辑 | 各模块可定制 | 行为不一致、文档与测试成本倍增、契约难统一 | 统一 Registry 正是「单一事实源」的体现 |

## 4. 后果

- **正面**：
  - 新增组件只需「注册 + 配置 + 测试 + 文档」，不改入口代码（DR-MODEL-02 的机制基础）。
  - 配置可继承/覆盖/哈希，workdir 与 resume 校验获得稳定输入。
  - 顶层导入不再拉起完整视觉栈，配置类工具与文档检查轻量可用。
  - 注册表是组件清单的唯一运行时事实来源，可被 inventory 工具枚举。
- **负面**：
  - **惰性导入的代价**：仅 `import dvisionix` 时注册表为空；忘记 `import dvisionix.models`
    等子模块会拿到空注册表，错误表现为「组件未注册」而非「没导入」，对新手不友好。
    根包按需导出也不覆盖全部注册表（如 `LAYERS` / `EXPORTERS` / `OPTIMIZERS` / `SCHEDULERS`
    不挂在根包上）。
  - **配置无全量 schema 校验**：`validate_schema` 只校验顶层与 `training` / `checkpoint` /
    `early_stopping` 等一层键，`model` / `data` / `loss` / `optimizer` / `scheduler` /
    `metrics` / `ema` 的子键完全不做键校验 → 拼写错误静默失效（BUG-049）。
  - **错误发现时机后移**：硬编码写法在 import 期就能发现的问题，配置驱动要到构建期才暴露，
    堆栈更长、定位更慢。
  - **双注册带来重复键与别名歧义**：同名类/函数注册冲突默认抛 `KeyError`，但 `force=True`
    与循环注册使「注册表条数」难以从装饰器行数推断。
- **风险**：
  - 注册名是公开 API，一旦改名会破坏配置与 checkpoint 兼容性；当前无机器门禁守护
    「已发布注册名不得消失」。
  - `Registry` 直接抛 `KeyError` / `ValueError` 而非领域异常族（BUG-053），调用方难以统一捕获。
  - 惰性导入路径若在测试/工具中被绕过（直接 import 内部模块），可能造成「本地绿、CI 红」的
    导入差异。

## 5. 验证与回滚

- 验证方式：
  - 注册：`tests/test_registry/`（选择器优先级、`_name_` 别名、legacy `name` 告警、重复注册）。
  - 配置：`tests/test_config/`（继承、深合并、`_delete_`、CLI 覆盖、schema 告警）。
  - 装配：`tests/test_e2e_configs.py` 对官方配置跑通 1 epoch；契约测试守护注册表可用性。
  - 惰性导入：实测 `import dvisionix` 后注册表为空、导入子模块后填充，结论以
    [docs/todo/status.md](../todo/status.md) 的「惰性导入事实」一行为准。
- 回滚条件与方式：
  - 惰性导入回滚 = 改回顶层 eager import，属公开 API 语义变更，需新 ADR 并同步 CHANGELOG/契约。
  - 注册键约定回滚会破坏既有配置与 checkpoint，原则上不允许；只能以新增别名兼容。

## 6. 关联

- 契约：[contracts/01-config.md](../contracts/01-config.md)（配置 API/继承/CLI/schema）、
  [contracts/02-registry.md](../contracts/02-registry.md)（注册名规则/别名/错误行为）。
- 领域规则：[domain/config-semantics.md](../domain/config-semantics.md)（加载优先级、
  合并、未知键策略、别名、配置哈希）。
- 变更记录：[CHANGELOG.md](../../CHANGELOG.md) v1.1「顶层 import 改为惰性」条目；
  v2.0.0「配置 → task → transforms → data → model → trainer 构造顺序」。
- 缺陷：BUG-049（schema 只覆盖一层）、BUG-053（异常族未使用 / Registry 抛裸异常）。
- 后续：ADR-0003（分层规则约束注册表的 import 方向）；ADR-0005（任务/模型/数据契约建立在
  Registry 构建之上）。
