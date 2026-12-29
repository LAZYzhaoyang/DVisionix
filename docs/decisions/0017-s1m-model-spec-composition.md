# ADR-0017: S1-M 试验性模型规格、受控组合与固定共享双塔

> 状态: 生效（2026-12-28 负责人批准仓外 S1-CONTRACT-REVIEW.md 的 S1-M 公共方案；S1-M 获批范围的实现与证据已通过 task-8 独立审查（2026-12-28 最终 PASS，仅 S1-M 获批范围；证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）；S1-M 获批实现已随 v2.0.3 本地发布（2026-12-29；本地 tag；未 push/PyPI）；本决定不表示 S1-D/T/R、完整 AC 或训练核心）
> 受众: maintainer / 实现团队 / agent
> 更新触发: S1-M 规格/组合/受控构建接口、旧路径隔离边界、分层登记或验收状态变化时同步
> 相关: [需求基线](../requirements.md)、[实施交接](../architecture/05-next-stage.md)、[模型契约](../contracts/04-models.md)、[注册契约](../contracts/02-registry.md)、[模型规则](../domain/model-dev-rules.md)、[ADR-0016](0016-next-stage-boundaries.md)、[决策索引](README.md)

## 1. 上下文

ADR-0016 确定了五逻辑层、原生张量加边界规格、“局部组合先于 DAG”的目标方向，并明确旧模型/旧装配器不提高门槛。S1-M 是其第一个模型侧公共差异：在不引入通用图、命名图、拓扑排序或多实例调用表的前提下，先让骨干/头/层组件可声明端口语义、组合、替换骨干并共享双塔。

现行 `BACKBONES`/`HEADS` 的旧属性（`out_channels`、`out_strides`、`num_features`、`out_indices`、`features_only`、`input_style`、`needs_batch`、`supported_tasks`）足以支持旧装配器，但不能表达通道/步幅/语义/Token 布局/Topology 的缺失；旧装配器依赖隐式注入和宽松构建，无法回答“这个连接是否被证明兼容”。另一方面，所有旧模型、官方配置、head stride 校验（含 `BUG-060` 历史语义）、checkpoint 与导出路径都必须保持不变。

## 2. 决策

1. **试验性规格入口**：新增 `dvisionix.models.spec`，提供 `TensorSpec`、`FeatureSpec`、`PortSpec`、`ModuleSpec`、`describe_module(module)`、`check_connection(source, target, *, source_path, target_path)`。连接结果四态为 `compatible` / `adapter_required` / `incompatible` / `unverified`；未声明值不猜测，显式通配符 `"*"` 与“未知”严格区分。旧属性按声明精确映射；组件可通过可选 `module_spec()` / `derive_output_specs(inputs)` 声明规格；显式声明与旧属性冲突抛 `ConfigError` 并指出字段。
2. **受控角色守卫**：复用现有 `Registry`，不新增注册表，仅增加可选参数 `Registry(name, *, role=None)` 与 `register(..., role=None)`。旧调用、选择器优先级、异常类型/消息与构造错误不包装语义保持。角色层级与构造递归只在显式 `controlled_build`（由 `chain_model` / `shared_tower_model` / 新组合构造器进入）启用：模型可构建组件/层，组件可构建层，禁止 layer 反向构建 head/backbone；同一 builder 或 registry/key 在当前构造栈重复出现时报 `RegistryError`。旧 `MODELS.build`、`build_model`、检测器装配、head stride、`BUG-060` 路径不进入该上下文。
3. **复用 `LAYERS` 的受控最小集合**：原生算子键 `conv2d/linear/batch_norm2d/relu/gelu/flatten`；组合 `identity/sequential/repeat/residual/parallel/select/add/concat`；适配器 `select_level/token_to_feature_map/global_avg_pool/linear_projection/l2_normalize`。按 `DR-MODEL-10` 同时注册类名与 snake_case 键；不新建注册表，不添加冲突短名。
   既有 `FPN`/`PANet` 增加可选 `module_spec()`/`derive_output_specs()`（只描述输入/输出通道与由输入推导的输出步幅；旧装配器与 forward 行为不变），用于覆盖骨干→颈→头顺序链。
4. **固定顺序链**：新增 `model.type: chain_model` + `model.stages`（每阶段必须含 `role/type`），只做顺序连接；阶段之间必须通过 `check_connection` 的 `compatible`，`adapter_required`/`incompatible`/`unverified` 在构造期失败，不自动插适配器。只有唯一上游明确通道时，才在顶层顺序阶段注入 `in_channels` / `in_channels_list` / `in_features` 并记录来源；组合内部不隐式注入。不提供 DAG、命名图、拓扑排序或多实例调用表。
5. **固定共享双塔**：新增 `model.type: shared_tower_model` + `encoder/stages/inputs`，`inputs` 默认 `("query", "reference")`；两输入使用同一编码器实例与同一共享层实例，返回按输入命名的结果。新链/双塔不声明任务、预测或导出能力，不进入任务模型/训练声明；不同输入尺寸由编码器自身支持。
6. **组合与适配器严格性**：`repeat` 默认每份参数独立；`add` 要求分支规格一致且前向拒绝任何可广播形状；`concat(dim)` 检查语义、来源元数据、顺序、步幅及非拼接轴；`select_level`/`token_to_feature_map` 必须显式层级/网格/前缀/顺序，禁止 `sqrt(N)` 猜测；`l2_normalize` 显式声明归一化；所有前向只做被声明操作，不静默 reshape/广播。
7. **分层与交付**：`docs/architecture/layers.yaml` 先把 `dvisionix.models.composer` 登记到 level 0（装配层）与 `dvisionix.models.spec` 登记到 level 3（共享层），无新增 layering exception。可运行小合成 YAML 放在 `tests/fixtures/s1_m/` 并由专属测试真实构建/前向；它们无任务能力，不加入 `configs/**` 可训练官方配置自动发现范围，不修改既有默认/官方配置。
8. **范围排除**：S1-D（DVX 新格式）、S1-T（extensions/tasks）、S1-R（原生检索/C++）、训练核心、数据、推理/导出、`BUG-060` 与其他暂缓缺陷、依赖/版本/发布计划与 git 写操作均不在本决定内。

## 3. 备选方案与取舍

| 选择 | 未选方向及优势 | 采纳原因与代价 |
|---|---|---|
| 固定顺序链 + 固定双塔 | 直接建通用 DAG/命名图/拓扑排序，表达力更强 | 先验证最小可审计连接与共享语义；本轮缺少任意分支汇合调度，需后续显式扩展。代价是配置表达力有限。 |
| 显式适配器与严格未知 | 自动推断/插入适配器、按 token 数开方猜 grid、缺失规格默认兼容 | 避免静默错误连接与不可解释行为；代价是旧组件缺少声明时连接会得到 `unverified`（如旧 neck 缺 stride 声明），用户必须显式适配或补充声明。 |
| 旧属性精确映射 + 可选 hook | 要求所有组件先改 `module_spec()` | 保留旧组件可描述性，同时让新组件精确声明；代价是显式/旧属性冲突必须报错，维护者需保持两者一致。 |
| 可选 role + 仅受控上下文守卫 | 全局所有 `Registry.build` 启用角色/递归检查 | 旧装配器与第三方扩展语义不受影响；代价是角色检查只覆盖新装配范围，不能证明旧装配器满足新守卫。 |
| 样本放测试夹具、全量门禁不变 | 把新配置放进 `configs/**` 自动发现 | 新模型无任务能力，放入可训练 E2E 会破坏或迫使降低门禁；样本由专属测试真实加载/前向，代价是它们不在官方配置发现范围内。 |
| 复用 `MODELS`/`LAYERS` 双键注册 | 为新组合/适配器另建注册表或只注册短键 | 保持注册命名规则与既有工具可发现性；代价是 inventory/状态需按实际运行时键数重算，不能沿用 S0 数字。 |

## 4. 后果

### 正面

- 旧模型/默认配置/checkpoint/导出不改变：新增路径只在 `chain_model`/`shared_tower_model`/新组合的显式构造与 `spec` 调用中生效；旧模型 forward 不创建规格对象。
- 连接/适配/共享有可定位的结构化结果：四态、source/target path、actual/expected、hint 可在构建期定位错配。
- 骨干替换与共享双塔有独立测试：同端口替换、Repeat 独立参数、共享编码器/共享层参数去重、保存恢复保持共享关系。
- 新模块受分层检查实际覆盖（197 文件、0 违规、无新增例外），不引入新依赖或新注册表。

### 负面与风险

- `spec` 是试验性 API，字段/语义仍可能在 S1 后续阶段调整；不得在其它文档中表述为稳定通用图协议。
- 严格未知策略会拒绝旧 neck 等声明不足的组件进入 `chain_model`；本轮不改造旧组件默认行为。
- 角色守卫只在新受控构建链启用；旧装配路径可能仍允许新守卫会拒绝的依赖组合。
- 双塔/链模型没有训练、预测或导出声明，未接入训练核心；成功构建与数值对照不等于完整任务/S1 交付。
- 新算子/组合增加 `LAYERS`/`MODELS` 注册键，文档与 inventory 必须按项目环境实际计数更新。

### 风险控制

- 不改变旧 `Registry` 选择器、异常、构造错误不包装语义；不改变旧 head stride/BUG-060 逻辑。
- 不修改已有默认/官方配置；新样本在 `tests/fixtures/s1_m/`，通过专属测试真实加载、校验与运行。
- 显式冲突/缺失/广播/非拼接轴/坏配置环/递归在测试与 schema 中留正反例；发现旧路径回归或性能不足即停止对应路径并回退本批差异。

## 5. 验证与回滚

- 规格/连接：`tests/test_models/test_spec.py`（旧属性精确映射、显式冲突、四态、未知/通配、Token grid、probability/raw_score、dtype/axes/形状）。
- 组合/适配器/链/双塔：`tests/test_models/test_s1_composer.py`、`tests/test_models/test_s1_chain_shared.py`（原生/组合前向梯度对照、Repeat 独立参数、Add/Concat 反例、SelectLevel/TokenToFeatureMap、双塔共享/优化器/保存恢复、反向依赖与构造递归）。
- 守卫/分层/配置：`tests/test_registry/test_s1_role_registry.py`、`tests/test_config/test_s1_schema.py`、`tests/test_architecture/test_s1_layering_coverage.py`；旧回归按 `tests/test_registry`、`tests/test_architecture`、`tests/test_models/test_head_input_style.py`、`tests/test_models/test_yolov9_aux_stride.py`、官方配置/全量测试复跑；实测记录与命令见 `delivery-evidence/S1/M/implementation/`（仓外证据包相对标识）。
- 回滚：本批仅新增 `spec.py`/`composer.py`、扩展 `registry.py`/`config/schema.py`/`models/__init__.py`、新增测试/样本与文档/清单；回滚时先移除注册导出与层登记，再恢复本批 touched 文件到 S0 已验收版本；不触碰 S0 夹具/默认配置/数据或原始规格。若独立审查发现旧路径回归、性能越界或范围越界，停止受影响部分并回退对应差异。

## 6. 关联

- [S1-M 契约条目](../contracts/04-models.md)（`C-MOD-23`）、[注册契约](../contracts/02-registry.md)（`C-REG-07`）、[模型规则](../domain/model-dev-rules.md)（`DR-MODEL-14`）。
- [下一阶段实施交接](../architecture/05-next-stage.md)、[模块地图](../architecture/01-module-map.md)、[`layers.yaml`](../architecture/layers.yaml)。
- 批准记录：仓外 `S1-CONTRACT-REVIEW.md` 的 S1-M 段（2026-12-28 负责人确认）；本 ADR 不扩大为 S1-D/T/R、完整 AC 或发布审批。
