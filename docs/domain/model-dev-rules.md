# 模型开发规则（model-dev-rules）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `models/` 分层、组合器装配、decode/input_style/needs_batch/out_channels 协议、注册表或组件文件组织时必须同步本页
> 相关: `DR-MODEL-01`–`DR-MODEL-14`、`ADR-0002`、`ADR-0003`、`ADR-0012`、`ADR-0013`、`ADR-0015`、`ADR-0017`、`BUG-011`、`BUG-016`~`BUG-027`（fixed）、`BUG-058`/`060`/`066`/`067`/`068`（open）、`TD-034`、[docs/architecture/01-module-map.md](../architecture/01-module-map.md)、[docs/architecture/layers.yaml](../architecture/layers.yaml)

`models/` 是分层规则最集中、历史缺陷最多的地方。本页把旧 CodePlan 第四章的 R1-R7（历史快照见 `docs/archive/legacy-codeplan.md`）与 P1 收割出的 13 条规则对齐，并明确「哪些由机器检查、哪些只能靠人工/测试」；`DR-MODEL-03/05` 已在 v2.0.2 正确性批次转为生效（`ADR-0012`），`DR-MODEL-04` 也在 v2.1 P1 批次转为生效（`BUG-023` fixed@acdf076，`ADR-0013`）；P1 结束时 13 条规则全部生效，**P2 后 12 条生效、1 条待修**（`DR-MODEL-06`→`BUG-060` open），剩余风险还有 `DR-MODEL-09` 等无机器门禁项与 §1.3 的未决缺口。S1-M 增补 `DR-MODEL-14`（当前 14 条；前 13 条状态不变）。

**P2 批次（`ADR-0015`，已随 v2.0.3 本地发布）对本页的影响**：① 分层唯一变化是登记 `registry.py → errors.py` 的 R2 例外（基础设施层内依赖，`BUG-053` 收口 `8c2bad9`），规则语义不变；② MaskFormer/Mask2Former `semantic_logits` 统一为**语义概率图**（`BUG-027` fixed@4b9822a），属 head 输出契约/数值语义变更（见 `contracts/04-models.md` `C-MOD-22`），不改变 `DR-MODEL-03/07`；③ 13 条规则中 12 条「生效」、1 条「待修」（`DR-MODEL-06`→`BUG-060` open）；另有 4 条未决缺口不违反规则文本（`BUG-058`/`066`/`067`/`068` open，见 §1.3）——不得把「规则生效」误读为「无缺口」。

**S1-M 批次（`ADR-0017`，已随 v2.0.3 本地发布）对本页的影响**：新增试验性 `dvisionix.models.spec`、受控角色守卫、固定顺序链/共享双塔；仅新增 `DR-MODEL-14`，不改变 `DR-MODEL-01`～`13` 的既有语义/状态（`DR-MODEL-06` 仍因 `BUG-060` 待修）。新行为只在 `chain_model`/`shared_tower_model` 与新增组合的构建路径、`spec` API 生效；旧装配器/旧配置/旧 checkpoint/导出及旧 forward 不提高门槛。

## 1. 规则总表

### 1.1 R1-R7 完整表（规则语义 + 门禁方式）

R1-R7 的定义来自旧 CodePlan 第四章（历史来源，原文见 `docs/archive/legacy-codeplan.md`），当前权威表述是 `ADR-0003`；`tools/check_layering.py` **只机器检查 R1-R3**，R4-R7 靠人工评审 + 专项测试（`docs/architecture/01-module-map.md`、`04-quality-gates.md`）。因此「分层检查通过」不等于「模型开发规则全部满足」。

| 规则 | 语义（可执行判断） | 门禁方式 | 对应 DR |
|---|---|---|---|
| R1 依赖单向 | 只允许上层 import 下层；禁止 foundation（layers/postprocess）反向 import 组件层 | **机器**：`tools/check_layering.py` | `DR-MODEL-01` |
| R2 同级隔离 | backbones/necks/heads/losses/detectors 同层不同组件包禁止互相 import；同包兄弟 import 需登记例外 | **机器**：R2 + R3 检查规则 | `DR-MODEL-01` |
| R3 职责边界 | heads 不依赖 backbones/detectors/losses；heads 可用 layers，可经 Registry 注入 necks 组件；anchors/bbox 编解码归 layers | 人工评审（R1/R2 覆盖其 import 部分） | `DR-MODEL-01` |
| R4 decode 策略 | 模型专属解码与其 head/detector 同文件；多模型共享、契约一致的纯函数放 `postprocess.py`；每个模型保留 `decode()` 实例方法做薄桥接 | 机器（签名门禁）+ 人工（放置位置） | `DR-MODEL-03` |
| R5 组合器经 Registry | classifiers/segmenters/detectors 只能通过 `BACKBONES/NECKS/HEADS` 构建下层，不得直接 import 具体类 | 人工评审 | `DR-MODEL-08` |
| R6 新增组件流程 | 新算子→`layers/` 或 `necks/`；新 head/backbone 只引用下层；每头一文件；注册即用 + 可运行配置 + 测试 + 契约 | 人工 + E2E 门禁自动发现配置 | `DR-MODEL-02` |
| R7 组合器子包 | classifiers/segmenters/detectors 均为子包、每类一文件；测试专用模型只在 `tests/fixtures/` 构建，与生产组件/正式注册隔离 | 人工评审（无独立机器门禁；测试含隔离/负向/打包断言） | `DR-MODEL-08/09` |

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-MODEL-01` | 必须满足 R1-R3；新增例外先登记 `layers.yaml` 再改代码 | 分层是「注册表即插即用」的前提；反向依赖会造成循环导入 | `tools/check_layering.py:15-18,38-41,349-377`；`docs/architecture/layers.yaml:30-59`（含 P2 登记 `registry.py → errors.py` R2 例外，`BUG-053` 收口 `8c2bad9`） | `tests/test_architecture/test_layering.py`、`python tools/check_layering.py` | 生效 |
| `DR-MODEL-02` | 新组件必须成套交付：注册 + 可运行配置 + 测试 + 契约 + todo 状态 | 只有注册没有配置/测试 = 死组件；CI 无法发现 | `AGENTS.md:72`；`tests/test_e2e_configs.py:62-110`；`tests/test_model_contracts.py` | E2E 门禁 + PR 清单 | 生效 |
| `DR-MODEL-03` | decode 统一契约：位置参数 (preds, image_hw)、接受 3 个阈值关键字、返回三元组；DDP/compile 下消费端先剥包装再调用 | 验证/推理/导出共用；包装层不转发自定义方法 | `models/detectors/base.py:147-185`；`models/postprocess.py:68-148`（`normalize_semantic_probs`/`maskformer_semantic_probs`/`maskformer_decode`）；`training/tasks/base.py:24-47`；`tests/test_model_contracts.py:35,77-94` | `test_model_contracts.py` 参数化 + `tests/test_training/test_ddp_validation_decode.py` | 生效（`BUG-001` fixed@6668fe4） |
| `DR-MODEL-04` | `input_style="multi_scale"` 的 head 由装配器注入 `in_channels_list`，否则注入 `in_channels`；多尺度 head 必须声明；头声明的 `strides` 层数必须与真实特征层数一致（构建期 `ConfigError`，禁止静默丢层） | 否则头拿到 int 而消费 list（或反之）；strides 多/少会索引越界或静默丢层 | `models/detectors/base.py:36-56,108,132-142`；`models/segmenters/base.py:62-73,104-110`；`models/heads/detection/{fcos,yolo,retinanet,dino,rtdetr,rtdetr_full,deformable_detr}.py` | `tests/test_models/test_head_input_style.py`、E2E 门禁 | 生效（`BUG-023` fixed@acdf076；`ADR-0013`） |
| `DR-MODEL-05` | `needs_batch=True` 的模型训练时必须收到 `batch=`（判断从**未包装**模型读）；DINO 训练态去噪目标=干净 GT、负样本=背景类、主/DN 隔离 mask；推理契约不变 | 去噪类模型需要 GT 生成 query，缺 batch 会静默走推理分支；错目标会污染主分支 | `models/detectors/dino.py:17,41-50`；`models/layers/detr_denoising.py:89-149`；`models/heads/detection/dino.py:88-120,188-235`；`training/tasks/detection.py:69`；`inference/predictors.py:333-340` | `tests/test_models/test_dino_denoising_targets.py`、`tests/test_training/test_ddp_validation_decode.py` | 生效（`BUG-001` fixed@6668fe4、`BUG-005` fixed@52a621b） |
| `DR-MODEL-06` | backbone 必须暴露 `out_channels`（多尺度）与 `num_features`（单向量），`features_only=True` 时还暴露 `out_strides`（各输出层真实 stride，供辅助头/损失对齐）；neck 暴露 `out_channels`/`num_outs` | 组合器靠这两个协议注入头通道数；辅助头按真实 stride 监督，猜 stride 会错位 | `models/backbones/feature.py:62-107`；`models/backbones/sequential.py:80-105`；`models/detectors/base.py:41-58,81-90`；`models/detectors/yolov9.py:93-140`；`tools/train.py:704-742,906-907` | `tests/test_models`、`tests/test_models/test_yolov9_aux_stride.py`、E2E 门禁 | **待修**（`BUG-060` open：`YOLOv9Loss` 默认 `aux_strides=(4,8)` 与单层辅助头冲突、timm 骨干无 `out_strides` 时跳过校验；`out_strides` 与装配期校验已随 `BUG-011` fixed@f1b3675 生效） |
| `DR-MODEL-07` | `forward` 只返回**原始预测**（logits/raw dict），不得内含 NMS/decode/后处理 | 后处理属于 decode/推理层，混入模型会破坏训练/导出一致性 | `models/base.py:22-25,53-56`；`models/detectors/base.py:92-94` | 人工评审 | 生效 |
| `DR-MODEL-08` | 组合器经 Registry 构建下层；每类一文件（R5+R7） | 直接 import 具体类会让「注册即用」失效、产生横向依赖 | `models/detectors/base.py:41-71`；`models/classifiers/linear.py:13-50`；`models/segmenters/base.py:40-110` | 人工评审 | 生效 |
| `DR-MODEL-09` | 文件组织固定；测试专用模型只在 `tests/fixtures/` 构造并隔离注册/清理，不进入生产注册、官方配置或发行物；正式库不保留 toy 注册；`GridAssigner`/`GridDetectionLoss` 与 FCOS 等正式共享能力保留 | 测试模型混入生产会污染注册/默认配置/发行物；同时测试仍需模型载体，不能借退出删除共享算法 | `tests/fixtures/isolated_models.py`、`tests/conftest.py`、`tests/test_models/test_isolated_fixtures.py`、`tests/test_models/test_isolated_fixture_ownership.py`、`tests/test_config/test_production_configs.py`、`tests/test_registry/test_registry.py`、`tests/test_packaging.py` | 测试/评审：隔离守卫、负向退出、发行物不含 toy、六配置与 CPU 离线用例（**无独立机器门禁**） | 生效（S0-B，2026-12-28） |
| `DR-MODEL-10` | 注册命名可预测（类名 + snake_case 双注册）；选择器优先级 `type` > `_name_` > 兼容 `name`；重复注册/未注册/非法选择器默认抛 `RegistryError`（`BUG-053` fixed@b3264c2） | 配置里同名歧义会让组件静默构建错；重复注册覆盖是事故源；裸异常无法统一捕获 | `registry.py:26-29,47-188` | `tests/test_registry/test_registry.py:22-111`、`tests/test_registry/test_exceptions.py` | 生效（`BUG-053` fixed@b3264c2） |
| `DR-MODEL-11` | 能力声明：`supported_tasks` 非空优先于 `task_type`；`task_type` 类属性不得被实例 `None` 覆盖 | 能力声明是三级契约的输入，被覆盖会误报/漏报 | `models/base.py:34-51,92-121`；`training/contract.py:94-110` | `tests/test_training/test_contracts.py:179-206` | 生效 |
| `DR-MODEL-12` | 顶层 `import dvisionix` 不得拉起 torch/视觉重依赖；注册表只在 import 对应子模块后填充 | 惰性导入是启动性能与可选依赖降级的保证 | `dvisionix/__init__.py:30-92` | `tests/test_registry/test_registry.py`、`docs/todo/status.md` | 生效 |
| `DR-MODEL-13` | decode 的展平索引必须 `labels = idx % C`、`loc = idx // C`（历史已修，仅作回归约束） | v1.1 曾把位置数当除数，导致标签与框同时错位 | `models/detectors/fcos.py:114-123`；`models/detectors/yolo.py:97-106` | `tests/test_models/test_decode_correctness.py` | 生效 |
| `DR-MODEL-14` | S1-M 新链/双塔/组合使用 `spec` 四态与显式适配；仅受控构建链核对 role 向下与构造递归；旧属性精确映射、显式冲突报错、未知不猜；`chain_model` 顺序连接、`shared_tower_model` 固定双输入共享；`repeat` 独立参数、`add`/`concat` 拒绝广播/来源冲突；不建通用 DAG/命名图 | 未验证/形状相同不能替代语义；旧装配器不能被新守卫抬高门槛 | `models/spec.py`、`models/composer.py`、`registry.py`（role/`controlled_build`）、`config/schema.py`（仅新模型递归）、`docs/architecture/layers.yaml` | `tests/test_models/test_spec.py`、`tests/test_models/test_s1_composer.py`、`tests/test_models/test_s1_chain_shared.py`、`tests/test_config/test_s1_schema.py`、`tests/test_registry/test_s1_role_registry.py`、`tests/test_architecture/test_s1_layering_coverage.py` | 生效（`ADR-0017`；S1-M 获批范围已通过 task-8 独立审查（2026-12-28 最终 PASS，证据包相对标识 `delivery-evidence/S1/M/review/S1-M-r5-final-review.md`）） |

### 1.3 P2 后未决缺口（open，映射到规则/契约）

> 除 `DR-MODEL-06` 因 `BUG-060` 标为**待修**外，其余 12 条规则仍「生效」；以下新登记缺陷（`docs/todo/bugs.md` §5，2026-12-15 排查，**open/暂缓**）落在本域或与规则直接相关；不违反规则文本的缺口不改变规则状态，但实现/测试不得宣称已覆盖。详见 [real-data-audit.md](../todo/real-data-audit.md) 与 `contracts/04-models.md` `C-MOD-22`。

| 缺口 | 现象 | 关联规则/契约 | 状态 |
|---|---|---|---|
| `BUG-058` | YOLOv10 `OneToOneYOLOLoss` 跳过空 GT 图（空图无背景梯度、整批空 GT backward 崩），与「空标注是合法负样本」冲突 | `DR-DATA-09`、`DR-MODEL-13` 邻域、`C-MOD-22` | open（P1） |
| `BUG-060` | `YOLOv9Loss` 默认 `aux_strides=(4,8)` 与单层 PGI 辅助头冲突（装配期误报/运行期索引越界） | `DR-MODEL-06`、`C-MOD-15/22` | open（P1） |
| `BUG-066` | `DINODetrHead` 未把 `topk` 限制到 `num_queries`（`num_queries<topk` 前向维度崩） | `DR-MODEL-04` 邻域、`C-MOD-12/22` | open（P2） |
| `BUG-067` | `ATSSAssigner` 单候选 `std()` 为 NaN → 阈值 NaN、GT 无正样本 | `C-MOD-13/22` | open（P2） |
| `BUG-068` | `FocalLoss.alpha` 仅接受 Tensor（YAML 标量 `alpha: 0.25` 过 schema 后 forward `TypeError`） | `DR-CFG-03`、`C-MOD-13/22` | open（P2） |

## 2. 规则详情

### DR-MODEL-01 R1-R3 分层与 layers.yaml 例外（已与 AGENTS 对齐）

| 字段 | 内容 |
|---|---|
| 规则 | 必须满足 R1（依赖单向）/R2（同级隔离）/R3（职责边界）；确需例外时先在 `docs/architecture/layers.yaml` 的 `exceptions` 登记（含 `rule` 与 `reason`）再改代码，否则 `check_layering.py` 报违规；不得为了让检查通过而编造例外。**P2 登记**：`from: dvisionix/registry.py → to: dvisionix/errors.py`（rule R2，基础设施层内依赖；`BUG-053` 收口 `8c2bad9`）——registry 抛 `RegistryError` 需依赖 errors，登记后恢复 `from .errors import RegistryError` 直接导入。 |
| 原因 | 分层保证「注册表 + 组合器 + 惰性导入」不被循环依赖破坏（`ADR-0003`）；例外集中登记才能审计。 |
| 代码位置 | 实现：`tools/check_layering.py:15-18`（规则说明）、`:38-41`（规则描述）、`:205-207`（例外 rule 校验）、`:349-377`（`_evaluate_rules`）；清单：`docs/architecture/layers.yaml:7-23`（层）、`:25-28`（R1-R3）、`:30-59`（已登记例外，含 P2 的 `registry.py → errors.py` R2 例外）。消费：`AGENTS.md` §4（硬约束 + `DR-MODEL-01`）。 |
| 检查方式 | `python tools/check_layering.py`；`tests/test_architecture/test_layering.py:74`（仓库 0 违规）、`:83-140`（R1/R2/R3 能被抓到）。 |
| 违反后果 | 循环导入/私拉横向依赖；分层门禁变红或例外清单失真。 |
| 关联 | `DR-MODEL-02/08`、`ADR-0003`、`BUG-053`（fixed）、`AGENTS.md` §4。 |

### DR-MODEL-02 新组件成套交付（已与 AGENTS 对齐）

| 字段 | 内容 |
|---|---|
| 规则 | 新增模型/head/backbone/neck/loss/task 等组件必须同时交付：①`@XXX.register()`（类名 + snake_case）；②至少一个可运行配置（走通用入口能跑）；③单元/契约测试；④对应契约文档更新；⑤`docs/todo` 状态（BUG/TD/LIM 视情况）。缺任何一项都视为未完成。 |
| 原因 | 只有注册没有配置/测试的组件永远不会被 CI 执行，也就永远无法证明可用；历史上有多个「已注册但配置无法训练」的组件（`ADR-0003`、`ADR-0011`）。 |
| 代码位置 | 实现：注册 `registry.py:60-88`；配置发现门禁 `tests/test_e2e_configs.py:62-81`（自动发现 `configs/**/*.yaml`）、`:157-191`（每个配置真实训练 1 epoch）、`:157`（`test_official_config_trains_one_epoch`）；契约门禁 `tests/test_model_contracts.py`；硬约束 `AGENTS.md:72`。消费：`tests/test_e2e_configs.py:98`（发现逻辑自检，防止门禁悄悄变空）。 |
| 检查方式 | E2E 门禁 + `tests/test_model_contracts.py` + PR 清单人工确认契约文档。 |
| 违反后果 | 「组件存在但没人能跑」；文档与实现漂移；门禁覆盖不到。 |
| 关联 | `DR-MODEL-01/08/09`、`ADR-0003`、`ADR-0011`。 |

### DR-MODEL-03 decode 统一契约（签名/关键字/输出；DDP/compile 下先剥包装再调用）

| 字段 | 内容 |
|---|---|
| 规则 | 每个可解码模型必须提供 `decode()` 实例方法：前两个位置参数为 `(preds, image_hw)`；必须接受 `score_threshold`/`iou_threshold`/`max_detections` 关键字（`**kwargs` 也可）；返回 `(boxes_list, scores_list, labels_list)` 且每图一份、框为像素 xyxy。模型专属解码与 head/detector 同文件；多模型共享的纯函数放 `postprocess.py`；`decode()` 只做薄桥接。**消费端在 DDP/`torch.compile` 包装下必须先剥包装**（`training/tasks/base.py::_unwrap_model`）再调用 `decode`，前向仍走包装模型。 |
| 原因 | 验证（`DetectionTask.validation_step`）、推理（`predictors`）、导出三条链路统一调用；v1.0.0 的 centernet/nmsfree_yolo 缺 `iou_threshold` 导致「验证必崩」而 CI 全绿（`ADR-0009`）。DDP 的 `__getattr__` 只查 `_parameters`/`_buffers`/`_modules`、不转发任意属性，直接调用会 `AttributeError`（`BUG-001`）。 |
| 代码位置 | 实现：`dvisionix/models/detectors/base.py:147-150`（基类签名）、`:152-185`（`detr_decode` 薄函数）、`models/postprocess.py:68-148`（共享 `maskformer_decode` 与 P2 的 `maskformer_semantic_probs`/`normalize_semantic_probs` 同源，`BUG-027`）；桥接示例 `detectors/fcos.py:45-63`、`detectors/yolo.py:35-53`、`detectors/dino.py:41-50`。剥包装工具：`dvisionix/training/tasks/base.py:24-47`；消费/守护：`training/tasks/detection.py:69,91`、`training/tasks/maskformer.py:105`、`inference/predictors.py:172-187,717-727`、`tests/test_model_contracts.py:35,77-94`。 |
| 检查方式 | `tests/test_model_contracts.py`（全部已注册检测器参数化：关键字可接受 + 参数顺序）；`tests/test_training/test_ddp_validation_decode.py`（检测/MaskFormer 验证步在包装模型下 decode 正常；含 CPU gloo 2 进程用例）。 |
| 违反后果 | 新增检测器在验证阶段 `TypeError`（已被门禁挡住）；DDP 训练在第一个验证 epoch 崩溃（`BUG-001` fixed@6668fe4，勿回退「直接用包装模型调 decode」）。 |
| 关联 | `DR-BOX-04`、`DR-TRAIN-02/13`、`DR-MODEL-13`；`BUG-001`（fixed）、`ADR-0012`。 |

### DR-MODEL-04 input_style 注入规则与 strides 层数校验

| 字段 | 内容 |
|---|---|
| 规则 | head 类属性 `input_style` 只能取 `"single_scale"`（默认）或 `"multi_scale"`；组合器必须按该值决定注入 `in_channels_list`（多尺度）还是 `in_channels`（单尺度）；消费多尺度特征列表的 head **必须**声明 `input_style="multi_scale"`。检测器构建期必须校验头声明的 `strides` 层数 = 真实特征层数（`validate_head_strides`，不一致抛 `ConfigError`）；RetinaNet 的 `AnchorGenerator` 另做一次校验。 |
| 原因 | 注入参数与 head 构造签名不匹配会直接 `TypeError`；strides 层数不校验会导致「多崩/少静默丢层」，这类错误在合成数据上很难暴露（`BUG-023`）；YOLOv9 PGI 辅助头按配置猜 stride 会让监督位置错位（`BUG-011` 同源）。 |
| 代码位置 | 实现：`dvisionix/models/detectors/base.py:36-56`（`validate_head_strides`）、`:108`（按 `input_style` 注入）、`:132-142`（`_validate_head_strides`）；`models/segmenters/base.py:62-73,104-110`（分割器注入与 forward 分支）；显式声明 `heads/detection/{fcos,retinanet,yolo,rtdetr,rtdetr_full,dino,deformable_detr}.py`；YOLOv9 辅助头 `detectors/yolov9.py:97-140`；装配期一致性 `tools/train.py:435-475,606-607`。 |
| 检查方式 | `tests/test_models/test_head_input_style.py`（多尺度头声明、单尺度头保持、装配器注入 `in_channels_list`、各检测器 strides 数量不匹配抛 `ConfigError`）；`tests/test_models/test_yolov9_aux_stride.py`；E2E 门禁覆盖官方配置。 |
| 违反后果 | 头拿不到正确通道数直接崩；strides 与层数不一致导致部分层被静默丢弃/监督错位；自定义多尺度头不声明 `input_style` 会按单尺度构建并报错。 |
| 关联 | `DR-MODEL-05/06`、`DR-MODEL-03`；`BUG-023`（fixed）、`BUG-011`（fixed）、`ADR-0013`。 |

### DR-MODEL-05 needs_batch 契约与 DINO 去噪监督语义（训练/推理分支）

| 字段 | 内容 |
|---|---|
| 规则 | `needs_batch=True` 的模型在**训练**前向时必须收到 `batch=` 关键字（DINO 去噪需要 GT 框/标签生成 query）；判断方式是 `getattr(_unwrap_model(model), "needs_batch", False)`（必须从**未包装**模型读，包装层不转发类属性）；推理/验证侧无 GT 时按约定传 `batch={"image": images}`（或等价最小字典）。DINO 训练态去噪契约：回归目标恒为**干净 GT** 归一化 cxcywh；负样本分类目标为**背景类**；decoder 自注意力加主 query ↔ DN query、DN 组间隔离 mask；train 态新增内部输出 `dn_ref_boxes`（加噪参考框，非回归目标），**推理态输出契约不变**。 |
| 原因 | 去噪训练是 DINO 的核心，缺 batch 会让训练退化成普通 DETR；若把噪声框当回归目标、负样本随机取真实类、主/DN 不隔离，去噪分支会破坏主分支（`BUG-005`）；DDP 包装后 `getattr(model, "needs_batch", False)` 会静默取 `False`（`BUG-001` 同源）。 |
| 代码位置 | 实现：`models/detectors/dino.py:17`（`needs_batch=True`）、`:41-50`（forward 透传 batch）；去噪：`models/layers/detr_denoising.py:89-149`（干净目标/背景负样本/`dn_ref_boxes`）、`models/heads/detection/dino.py:88-120`（隔离 mask）、`:188-235`（DN 预测以加噪参考框为基准、回归目标为干净 GT）。消费：`training/tasks/detection.py:69`（`_unwrap_model` 后判断）、`inference/predictors.py:277-278`（推理侧构造 batch）。 |
| 检查方式 | `tests/test_models/test_dino_denoising_targets.py`（clean target、负样本背景类、隔离 mask、主分支不受 DN 影响、梯度有限）；`tests/test_training/test_ddp_validation_decode.py::test_detection_training_step_reads_needs_batch_from_unwrapped_model`（包装模型下仍能读到 `needs_batch`）。 |
| 违反后果 | DINO 去噪训练无效或污染主分支（`BUG-005` fixed@52a621b）；DINO+DDP 静默不传 batch（`BUG-001` fixed@6668fe4）。 |
| 关联 | `DR-MODEL-03`、`DR-BOX-05`、`DR-TRAIN-13`；`BUG-005`（fixed）、`BUG-001`（fixed）、`ADR-0012`。 |

### DR-MODEL-06 backbone out_channels/num_features/out_strides

| 字段 | 内容 |
|---|---|
| 规则 | 骨干必须暴露 `out_channels`（`features_only=True` 时的多尺度通道列表，与 `out_indices` 对齐）与 `num_features`（全局池化向量维度）；`features_only=True` 时还必须暴露 `out_strides`（与 `out_channels` 同序的**真实下采样 stride**，由 dry-run 空间尺寸推导；无可信元数据时允许为 `None`）；neck 必须暴露 `out_channels`（int 或 list）与可选 `num_outs`；组合器只能通过这些协议推导头输入通道，不得硬编码。 |
| 原因 | 检测/分割/分类三条组合链都靠这些属性把「骨干输出」接到「头输入」；硬编码会让换骨干立即崩。辅助头（YOLOv9 PGI）与损失端必须按真实 stride 对齐，猜 stride 会让辅助监督位置错位（`BUG-011`）。 |
| 代码位置 | 实现：`models/backbones/feature.py:15-107`（自动推导 `out_channels`/`out_strides`/`num_features`，`FeatureBackboneBase.__init__`）、`models/backbones/sequential.py:80-105`（stage 下采样比例累乘）；消费：`models/detectors/base.py:41-58`（backbone/neck 通道推导）、`:81-90`（多尺度头通道列表）、`models/detectors/yolov9.py:93-140`（`out_strides` → `aux_strides` 注入/校验）、`tools/train.py:704-742,906-907`（装配期 `validate_aux_strides`）、`classifiers/linear.py:27-50`（`num_features` 注入）、`segmenters/base.py:40-60`。**缺口**：损失端 `YOLOv9Loss` 默认 `aux_strides=(4,8)` 与单层辅助头不一致（`BUG-060` open）；timm 骨干 `out_strides=None` 时两侧跳过校验。 |
| 检查方式 | `tests/test_models/test_components.py` 等骨干/neck 构建用例；`tests/test_models/test_yolov9_aux_stride.py`（`out_strides` 元数据与 aux 注入）；E2E 门禁覆盖多类骨干配置。 |
| 违反后果 | 换骨干/换 neck 直接 `TypeError` 或通道不匹配；多尺度头拿到错误层数；辅助损失按错误 stride 监督。**规则待修部分（`BUG-060` open，P1）**：损失端默认 `aux_strides=(4,8)` 与单层 PGI 辅助头冲突（编程式默认值 `IndexError` 或 CLI 装配期 `ConfigError`），timm 等无 `out_strides` 骨干跳过对齐校验后仍可能以错误默认值运行；修复前 PGI 辅助损失默认路径不可靠。 |
| 关联 | `DR-MODEL-04/08`；`BUG-011`（fixed）、`BUG-060`（open→待修映射）、`ADR-0013`。 |

### DR-MODEL-07 forward 只返回原始预测

| 字段 | 内容 |
|---|---|
| 规则 | 模型 `forward` 只能返回原始预测（logits/raw dict/list），不得在其中做 NMS、decode、阈值过滤、letterbox 反变换等后处理；后处理属于 `decode()` 或 `models/postprocess.py`，由任务/推理层调用。 |
| 原因 | 训练需要原始输出算 loss；导出（ONNX）需要原始输出才能与 PyTorch 对齐；把后处理塞进 forward 会让训练/推理/导出三份行为不可比。 |
| 代码位置 | 契约：`models/base.py:22-25,53-56`（BaseModel docstring 与 forward）；示例：`detectors/base.py:92-94`（原始 head 输出）、`detectors/fcos.py`/`yolo.py` 的 forward 只有 `extract_features` + `head`；后处理位置：`models/postprocess.py:38-121`、各 detector 的 `*_decode`。 |
| 检查方式 | 人工评审（无机器门禁）；ONNX 导出校验从侧面验证 forward 可 trace。 |
| 违反后果 | 训练 loss 拿到已过滤框/已缩放坐标；ONNX 与 PyTorch 输出不一致（`BUG-042` 同源风险）。 |
| 关联 | `DR-MODEL-03`、`DR-BOX-05`。 |

### DR-MODEL-08 组合器经 Registry 构建、每类一文件

| 字段 | 内容 |
|---|---|
| 规则 | 组合器（classifiers/segmenters/detectors）必须通过 `BACKBONES.build` / `NECKS.build` / `HEADS.build` 构建下层组件，不得 `from ..backbones.xxx import Xxx` 直接实例化；同一子包内**每类一个文件**，由子包 `__init__.py` 聚合导出；新增组合模型在对应子包新建文件并注册。 |
| 原因 | 直接 import 具体类绕过注册表 → 配置无法替换组件、横向依赖破坏 R2/R5；每类一文件保证注册与文档可一一对应（`ADR-0002`、R5/R7）。 |
| 代码位置 | 实现：`models/detectors/base.py:41-71`（`BACKBONES/NECKS/HEADS.build`）、`models/classifiers/linear.py:13-50`、`models/segmenters/base.py:40-110`；目录示例：`models/detectors/` 每检测器一文件、`models/heads/detection/__init__.py:1-28` 聚合导出、`models/heads/segmentation/`、`models/necks/`。消费：`models/__init__.py:351`（`build_model` 走 `MODELS.build`）。 |
| 检查方式 | 人工评审；`check_layering.py` 的 R2 会拦住跨组件包直接 import（部分机器覆盖）。 |
| 违反后果 | 换组件配置不生效；新增组合模型与子包组织漂移。 |
| 关联 | `DR-MODEL-01/02`、R5/R7、`ADR-0002`。 |

### DR-MODEL-09 文件组织与测试模型隔离（无独立机器门禁；隔离/负向/打包测试补充）

| 字段 | 内容 |
|---|---|
| 规则 | 目录组织固定：`layers/` 通用算子、`backbones/`、`necks/`、`heads/<task>/`、`losses/<task>/`、`detectors/`、`classifiers/`、`segmenters/` 各一类一文件；**测试专用模型只在 `tests/fixtures/` 定义**，使用独立测试注册键、在测试作用域临时注册并清理（含失败/子进程），不进入生产注册表、官方配置或 wheel/sdist；正式库不保留 `models/toy/`/toy 注册，旧 Toy 无兼容层；`GridAssigner`/`GridDetectionLoss`、FCOS 等正式共享实现不因退出测试模型删除。新增/移动文件必须同步契约与 `docs/architecture/01-module-map.md`。 |
| 原因 | 测试模型混入生产会让组件清单、默认配置、打包和门禁口径混乱；同时测试仍需模型载体，必须把载体限制在隔离测试范围并保留共享算法（`ADR-0003` 的 R7 说明、`ADR-0016`）。 |
| 代码位置 | 测试夹具/守卫：`tests/fixtures/isolated_models.py`（4 个夹具类 + `isolated_*` 键）、`tests/conftest.py`（ownership token 清理/既有键身份断言）、`tests/test_models/test_isolated_fixtures.py`、`tests/test_models/test_isolated_fixture_ownership.py`、`tests/test_config/test_production_configs.py`、`tests/test_registry/test_registry.py:test_removed_toy_exports_and_registrations`、`tests/test_packaging.py:test_distributions_contain_no_retired_toy_module`；正式库无 `dvisionix/models/toy/`。原门禁缺口仍存：`tools/check_layering.py:15-18` 只检查 R1-R3、`docs/architecture.md:320` 不检查 R4-R7 语义。 |
| 检查方式 | 测试与评审：隔离/清理/预注册 ownership、负向退出（6+2 键/模块/公开导出）、发行物不含 toy/tests、六默认/demo 配置与 CPU 离线（timm 阻塞）用例；仍**无独立 AST/机器门禁**，不要以 CI 绿替代评审。 |
| 违反后果 | 测试模型回流正式注册/配置/发行物或残留全局副作用；测试模型被误当生产模型发布/训练；共享损失/FCOS 被误删。 |
| 关联 | `DR-MODEL-02/08`、R7、`ADR-0003`、`ADR-0016`。 |

### DR-MODEL-10 注册命名/选择器优先级/重复注册报错

| 字段 | 内容 |
|---|---|
| 规则 | 组件注册名必须可预测：`@REG.register()` 用类名作键，`@REG.register(name="snake_case")` 额外挂 snake 别名（双注册）；`build(cfg)` 的选择器优先级为 `type` > `_name_` > 兼容 `name`（`name` 只有当值确实是注册名时才被消费并给 `DeprecationWarning`，否则原样传给构造函数）；重复注册同一键、未注册键、缺失/非法选择器默认抛 `RegistryError`（`BUG-053` fixed@b3264c2；构造参数错误不包装），覆盖必须显式 `force=True`。 |
| 原因 | 配置里 `type`/`name` 混用极易产生「以为是构造参数、其实是注册名」的歧义；静默覆盖注册会让排查变成噩梦。 |
| 代码位置 | 实现：`registry.py:26-29`（`RegistryError` 直接导入）、`:47-188`（`keys`/`get`/`register`/`build`：未注册/重名/非法 `cfg`/缺选择器/`type` 非法均 `RegistryError`；选择器优先级与 `name` 兼容路径不变）。示例：`models/detectors/fcos.py:25-26`（双注册）、`heads/detection/detr.py:14-15`。 |
| 检查方式 | `tests/test_registry/test_registry.py:22-111`（注册/别名/未注册/重复注册/`type` 优先且 `name` 透传）；`tests/test_registry/test_exceptions.py`（未注册/重复注册/缺选择器/非法 `cfg` 抛 `RegistryError` 与 hint、构造参数错误不包装、`from dvisionix.registry import RegistryError`）。 |
| 违反后果 | 配置选了错误组件或构造参数丢失；重复注册静默替换导致行为不可解释；抛裸 `KeyError`/`TypeError` 导致调用方无法统一捕获（`BUG-053` fixed 前）。 |
| 关联 | `DR-MODEL-02/12`、`DR-CFG-*`（配置里的 `type` 语义）。 |

### DR-MODEL-11 能力声明 supported_tasks 优先于 task_type、类属性不被实例覆盖

| 字段 | 内容 |
|---|---|
| 规则 | `model_task_types(model)` 的优先级：`supported_tasks`（非空）> `task_type` > 空元组；`task_type` 允许作为**类属性**声明，`BaseModel.__init__` 在未显式传参时**不得**写实例属性 `None` 覆盖类属性；任务侧对应 `accepted_model_tasks`（空=未声明，校验跳过）。能力声明是三级契约的输入。 |
| 原因 | 多任务/多能力模型需要声明多个任务；实例属性覆盖会让 `model_task_types` 读不到类属性声明，导致契约校验误报「能力为空」或漏报错配。 |
| 代码位置 | 实现：`models/base.py:34-39`（类属性）、`:41-51`（`__init__` 不写实例 None）、`:92-121`（`model_task_types` 优先级）；任务侧：`training/tasks/base.py:73-80`（`accepted_model_tasks`/`accepted_data_types`）、`tasks/detection.py:24-27`。消费：`training/contract.py:94-110`（能力交集校验）、`:185-203`（`data_type` 校验）。 |
| 检查方式 | `tests/test_training/test_contracts.py:179-206`（supported_tasks 优先/回退/未声明/类属性声明）、`:329-379`（错配报错/未声明跳过）。 |
| 违反后果 | 任务/模型错配未被拦截或误拦截；多任务模型无法声明多能力。 |
| 关联 | `DR-TRAIN-14`、`DR-MODEL-07`。 |

### DR-MODEL-12 惰性导入副作用

| 字段 | 内容 |
|---|---|
| 规则 | `import dvisionix` 不得拉起 torch/torchvision/cv2 等重依赖；注册表只有在 import 对应子模块（`dvisionix.models`/`data`/`training`/`metrics`/`export`）后才被填充；根包 `__all__` 只覆盖可通过 `__getattr__` 惰性解析的名字。新增顶层导出必须走惰性机制，禁止在 `__init__.py` 顶部无条件 `from . import xxx`。 |
| 原因 | v1.0.0 顶层无条件导入全部子模块，导致「只要 Config 也要加载完整视觉栈」，import 时间差一个数量级（`ADR-0002`）；同时它是可选依赖降级的前提。 |
| 代码位置 | 实现：`dvisionix/__init__.py:30-92`（PEP 562 `__getattr__` 惰性导入，`:66-92`；`:77-82` 导入子模块触发注册）；消费：`tools/train.py` 等入口按需 import；事实基线 `docs/todo/status.md`（惰性导入实测）。 |
| 检查方式 | `tests/test_registry/test_registry.py:6-18`（导入顺序/注册表填充说明）；无「import dvisionix 不加载 torch」的专项测试（待补）。 |
| 违反后果 | 启动变慢、CPU-only 环境因缺 torchvision/onnx 等直接 import 失败；「import 即注册」的假设被破坏。 |
| 关联 | `DR-MODEL-10`、`ADR-0002`。 |

### DR-MODEL-13 decode 展平索引 `% C` / `// C`（历史 BUG 已修，仅历史说明）。

| 字段 | 内容 |
|---|---|
| 规则 | 当 scores 由 `(N, C)` 行主序展平为 `(N*C,)` 时，索引含义固定为 `idx = loc * C + cls`：`labels = idx % C`、`loc = idx // C`；禁止用「位置数」当除数。该规则是**回归约束**，不是新设计。 |
| 原因 | v1.1.0 的 YOLO/FCOS/RetinaNet 三处 decode 把 `// n_loc`/`% n_loc` 写反，标签与框同时错位，而训练 loss 完全正常、CI 全绿（只有受控解码测试能发现），见 `ADR-0009`。 |
| 代码位置 | 实现：`dvisionix/models/detectors/fcos.py:114-123`（注释 + `%`/`//`）、`models/detectors/yolo.py:97-106`、`models/detectors/retinanet.py` 的对应段；历史缺陷位置见 `tests/test_models/test_decode_correctness.py:1-16` 的 docstring。 |
| 检查方式 | `tests/test_models/test_decode_correctness.py`（已知类别+已知位置的受控输入，锁定 (label,box) 对应）。 |
| 违反后果 | 标签与框同时错位 → 所有检测指标与推理结果不可信，且训练指标正常、难以发现。 |
| 关联 | `DR-BOX-05`、`DR-MODEL-03`、`ADR-0009`。 |

### DR-MODEL-14 S1-M 规格/受控组合与固定共享双塔（实验性，旧路径不变）

| 字段 | 内容 |
|---|---|
| 规则 | ① `dvisionix.models.spec` 的连接结果只能是 `compatible`/`adapter_required`/`incompatible`/`unverified` 四态；未声明值不得判 `compatible`，显式通配符 `"*"` 才表示任意；旧属性按声明精确映射，显式与旧属性冲突抛 `ConfigError`；Token 转图/连接必须显式 grid/prefix/order，禁止按 token 数开方猜测；`probability` 与 `raw_score` 不得直连。② 仅 `chain_model`/`shared_tower_model` 与新增组合构造器进入 `controlled_build`：核对 role 向下构建与同一 builder/registry-key 的构造递归；旧 `Registry`/`build_model`/检测器装配不进入守卫。③ `chain_model` 只做顺序连接，`adapter_required`/`incompatible`/`unverified` 在构造期失败且不自动插适配器；只在唯一上游明确通道时注入 `in_channels`/`in_channels_list`/`in_features` 并记录来源；不做 DAG/命名图/拓扑排序/多实例表。④ `shared_tower_model` 两个输入共享同一 encoder 与同一组共享层，返回按输入命名结果，不声明任务/预测/导出。⑤ `repeat` 默认独立参数；`add` 拒绝任何广播形状；`concat(dim)` 拒绝非拼接轴冲突、来源/顺序/步幅/语义不一致；`select_level`/`select` 越界/缺键明确失败。⑥ 新模型配置由 `Config.validate_schema` 递归校验（仅新类型），旧模型/官方配置零告警不变；样本配置在 `tests/fixtures/s1_m/`，不改变既有默认/官方配置。 |
| 原因 | 形状相同不能替代语义；缺失声明/隐式适配/广播会造成静默错误；共享双塔必须保证参数只属于一份并被正确恢复；新守卫不得波及旧模型与历史 BUG-060 语义（`ADR-0016`、`ADR-0017`）。 |
| 代码位置 | 规格/连接：`models/spec.py`；受控算子/组合/适配器/链/双塔：`models/composer.py`；角色/受控上下文：`registry.py`；仅新类型递归校验：`config/schema.py`；可选既有 neck 钩子：`models/necks/fpn.py`、`panet.py`（旧前向不变）；分层：`docs/architecture/layers.yaml`；公开导出：`models/__init__.py`；样本：`tests/fixtures/s1_m/`。 |
| 检查方式 | 新用例：`tests/test_models/test_spec.py`、`test_s1_composer.py`、`test_s1_chain_shared.py`、`test_config/test_s1_schema.py`、`test_registry/test_s1_role_registry.py`、`test_architecture/test_s1_layering_coverage.py`；旧回归：`test_registry`、`test_head_input_style.py` 等既有套件、官方配置/全量测试；实测命令与日志在仓外 `delivery-evidence/S1/M/implementation/`。仍有机器未覆盖：角色/递归/四态语义仅对新受控路径测试，不等于旧装配器全面合规。 |
| 违反后果 | 未知规格被误判兼容、适配/网格/值语义错接、Add/Concat 隐式广播或跨来源合并、共享参数重复/丢失、schema 半残配置绕过、旧路径被改变或性能回退。 |
| 关联 | `C-MOD-23`、`C-REG-07`、`ADR-0017`、`DR-MODEL-01/02/04/06/10/12`；不改变 `BUG-060` 的 open 状态。 |

## 3. 与其他规则的关系

- **与坐标/掩码**：`DR-BOX-04/05` 定义 decode 的输入输出坐标语义，本页 `DR-MODEL-03` 定义其调用契约；两者必须同时满足。
- **与训练**：`DR-TRAIN-02`（`on_validation_epoch_end` 前缀）依赖 `DR-MODEL-07`（forward 原始预测）；DDP/compile 包装层不转发自定义方法/类属性，`DR-MODEL-03/05` 的消费端必须先 `_unwrap_model`（`BUG-001` fixed@6668fe4），否则会污染 `DR-TRAIN-02` 的验证指标；`DR-TRAIN-13` 的 `train_*` 分片遗留见 `TD-034`。
- **与配置**：`DR-MODEL-10` 的 `type`/`_name_` 选择器是 `DR-CFG-01` 加载链的最后一环；新增配置键必须同时更新 schema（`DR-CFG-03`）。
- **与产物**：`DR-MODEL-07` 的原始预测契约是 ONNX 导出（`DR-ART-07`）能与 PyTorch 对齐的前提。
- **门禁边界**：机器门禁只有 `check_layering.py`（R1-R3）+ `tests/test_model_contracts.py`（R4 签名）+ E2E 配置门禁（R6 的「可运行」部分）；`DR-MODEL-09` 另有测试夹具隔离/负向退出/不打包等专项测试补充，但无独立 AST 机器门禁。R4 放置位置、R5、R6 的测试/契约部分、R7 仍靠人工评审——**不要用「CI 绿」证明这些规则成立**。
- **P2 语义变更（`BUG-027` fixed@4b9822a，`ADR-0015`）**：MaskFormer/Mask2Former 的 `semantic_logits` 统一为语义概率图（值域 `[0,1]`、每像素类和 1；`pred_logits`/`pred_masks` 仍 logits；`maskformer_semantic_probs`/`normalize_semantic_probs` 为唯一公式；`maskformer_decode`/`panoptic_decode`/推理回退共用）。该变更由 `C-MOD-18/22` 与 `07-inference.md` 约束，不属于 R1-R7 的违反；历史 MaskFormer 语义训练/结果不可比。
- **未决缺口**：`BUG-058`/`060`/`066`/`067`/`068`（见 §1.3）；修复前不得在文档/测试中声称这些边界已覆盖。
- **S1-M（`DR-MODEL-14`，`ADR-0017`）**：新增规格/受控组合/双塔规则为实验性，只在新构建路径生效；`layers.yaml` 已先登记 `spec`/`composer`（无新增例外）；旧模型与官方配置回归仍必须通过，不得把新路径测试绿当作旧路径或完整 AC 已交付。
