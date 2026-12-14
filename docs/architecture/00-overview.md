# 架构总览：定位、目标与边界

> 状态: 生效
> 受众: maintainer / agent
> 更新触发: 项目目标、非目标、系统边界、运行形态或关键依赖变化时（改 `pyproject.toml` 的依赖/extras、新增任务域、新增 CLI、部署运行时落地时**必须**同步）
> 相关: `docs/architecture/01-module-map.md`、`02-data-flow.md`、`03-training-runtime.md`、`04-quality-gates.md`、`ADR-0002`、`ADR-0005`、`ADR-0010`、`docs/todo/status.md`

## 1. 范围与读者

本页是架构文档的入口，回答：DVisionix 是什么、目标与非目标、系统边界在哪、以哪些形态运行、依赖哪些外部能力、术语怎么读、当前健康度、按什么顺序继续读。

不回答（各自有唯一权威位置）：

- 模块公开 API 与参数 → `docs/contracts/`
- 隐含语义规则（坐标、切分、rank0、产物格式）→ `docs/domain/`
- 为什么这样设计、历史取舍 → `docs/decisions/`
- 安装与使用步骤 → `docs/guides/`、根 `README.md`
- 版本、测试数、覆盖率、文件/组件计数 → `docs/todo/status.md`（全项目唯一「现状数字」来源）

## 2. 结构 / 流程

### 2.1 一句话定位

DVisionix 是**配置驱动 + 注册表插件化**的个人 PyTorch 视觉算法工具箱：用一份 YAML 把数据、模型、任务、损失、指标与训练运行时装配成可运行实验，覆盖图像分类、目标检测、语义/实例分割、路由式多任务分类、SimCLR 与线性评估。

### 2.2 目标

六条定位目标（完整决策背景见 `docs/decisions/`，本节是当前权威表述），每条都对应可核对的架构落点：

| 目标 | 架构落点 | 权威文档 |
|---|---|---|
| 配置驱动 | `Config` 的 `_base_` 继承、深合并、CLI 覆盖、schema 校验；所有构建入口 `build_*` 吃配置 dict | `docs/contracts/01-config.md`、`ADR-0002` |
| 组件注册 | 统一 `Registry`，组件在子模块导入时注册；`type`/`name` 选择器、重复注册报错 | `docs/contracts/02-registry.md`、`ADR-0002` |
| 模型组件化 | `backbones → necks → heads` 三段式，由 `detectors`/`classifiers`/`segmenters` 组合器装配；`decode` 与模型同文件，后处理原语在 `postprocess.py` | `docs/contracts/04-models.md`、[01-module-map.md](01-module-map.md) |
| 训练引擎现代化 | Task 承载任务逻辑、Trainer 只跑循环；AMP、梯度累积、DDP、resume、EMA、蒸馏、`torch.compile`、channels_last | [03-training-runtime.md](03-training-runtime.md)、`ADR-0005` |
| 正确性优先 | 内置 mAP/NMS/PQ 实现与测试门禁；任务/模型/数据三级契约；语义修复及其历史可比性登记 | [04-quality-gates.md](04-quality-gates.md)、`ADR-0009`、`DR-BOX-*`、`DR-DATA-*` |
| 代码卫生 | 统一编码/命名/注释；版本号单一来源；R1-R3 分层 AST 检查；打包契约与发布流程 | `ADR-0003`、`ADR-0010`、`pyproject.toml` |

### 2.3 非目标

明确**不做**的事，避免把「当前没有」误读成「架构预留了」：

- **不是生产级服务化框架**：不提供 HTTP/gRPC 推理服务、模型仓库、鉴权、限流、高可用与灰度；`tools/infer.py` 是本地批处理 CLI。
- **不承诺多机分布式训练**：只支持单机多卡 `torchrun`（`strategy: auto` 自动识别 DDP）；多机 NCCL 未验证。
- **部署运行时在 v2.2 前未实现**：有 ONNX 导出与 ORT 一致性校验，但没有 ORT Session / TensorRT 运行时推理（`TensorRTExporter` 仅占位，`export()` 抛 `NotImplementedError`）；多任务分类推理/导出同样缺失（见 `docs/todo/unimplemented.md`）。
- **训练数据不入库**：仓库只存 DVX 规格模板、公开数据集适配与合成数据入口；真实工业数据在仓库外只读（`project/data/`），不随代码分发。
- **不覆盖非静态图像视觉任务**：NLP / 语音 / 视频理解等不在范围内；也不追求与 mmcv、transformers 等通用框架的能力对齐。

### 2.4 系统边界

```mermaid
flowchart LR
  subgraph repo[代码库内]
    CFG[configs 与 config default YAML] --> LIB[dvisionix 库]
    CLI[tools CLI] --> LIB
    SPEC[DVX 数据规格 dvx_dataset.yaml] --> LIB
    TST[tests 门禁]
  end
  DATA[(仓库外真实数据 只读)] --> LIB
  TORCH[[PyTorch torchvision]] --> LIB
  OPT[[可选依赖 timm albumentations pycocotools onnx onnxruntime torchmetrics]] -.-> LIB
  LIB --> RUN[(训练产物 工作目录 仓库外)]
  LIB --> ONNX[(ONNX 模型 + json sidecar)]
  ONNX --> DOWN[下游推理运行时 本项目不提供]
```

图后解释：

- **代码库内**是全部可版本化资产：库本体、CLI、官方配置、DVX 规格模板与测试。配置与规格都是**输入**，库是唯一被 CLI 与测试消费的核心。
- **仓库外**有三类东西：真实数据（只读、只由 DVX 规格描述）、训练/推理产物（落在工作目录，默认 `~/dvisionix_runs/`，也可被 `--work-dir` 指向别处）、下游部署物（ONNX + `.json` sidecar）。它们都不入库。
- **外部依赖**分两层：PyTorch/torchvision 是硬依赖；timm/albumentations/pycocotools/onnx/onnxruntime/torchmetrics 是 extras，缺失时按本页「关键依赖与可选依赖」降级或直接 ImportError。
- **下游推理**不属于本项目：导出物只保证「与 PyTorch 数值一致 + 预处理规格可追溯」，运行时由使用者自建。

### 2.5 运行形态

| 形态 | 入口 | 关键事实 |
|---|---|---|
| 单卡/单进程训练 | `python tools/train.py --config <yaml>` | 默认工作目录在库外；`checkpoint`/`history.csv` 等产物按 [02-data-flow.md](02-data-flow.md) 的布局落盘 |
| 单机多卡训练 | `torchrun --nproc_per_node=N tools/train.py ... --devices 0,1` | `strategy: auto` 依据进程组或 `RANK/WORLD_SIZE` 自动判定 DDP；已知多卡缺陷见 [03-training-runtime.md](03-training-runtime.md) 的「多卡缺陷清单」 |
| 单图 / 目录推理 | `python tools/infer.py --config <yaml> --checkpoint <ckpt> --input <p> --output <d> --trusted` | 完整 Trainer checkpoint 必须 `--trusted`；结果 JSON 与可视化落盘 |
| ONNX 导出 + 校验 | `python tools/export.py ... --output m.onnx --verify --trusted` | 导出 `<output>.json` sidecar；`--verify` 不一致时退出码 1 |
| 编程式训练 | `Config` + `build_model`/`build_task` + `Trainer.fit` | 不经过 CLI，契约校验与回调行为不变 |
| 数据与实验工具 | `tools/init_dataset.py`、`tools/check_dataset.py`、`tools/hparam_search.py`、`tools/benchmark.py`、`tools/check_layering.py` | 只读或离线工具；退出码口径逐脚本不同（见 `docs/contracts/09-tools-cli.md`） |

### 2.6 关键依赖与可选依赖

依赖与版本的唯一来源是 `pyproject.toml`；`requirements.txt` 仅是指针。

| 类别 | 依赖 | 安装方式 | 缺失/不满足时的行为 |
|---|---|---|---|
| 核心运行时 | torch、torchvision、numpy、pillow、opencv-python、pyyaml、tensorboard | `pip install -e .` | 直接 ImportError；核心依赖含 tensorboard（`TrainingLogger` 默认构造即依赖它） |
| 第三方骨干 | timm | `pip install -e .[models]` | `TimmBackbone`/`TimmClassifier` 构建时抛 ImportError（附安装提示） |
| 数据增强 | albumentations | `pip install -e .[datasets]` | `AlbumentationsWrapper` 构造时抛 ImportError |
| COCO 评估 | pycocotools | `pip install -e .[coco]` | `CocoDetectionDataset` 构造时抛 ImportError |
| 导出 | onnx、onnxruntime | `pip install -e .[export]` | 缺 onnx 无法导出；缺 onnxruntime 时 `verify()` 告警并返回 `passed=False`（CLI 退出码 1） |
| dynamo 导出后端 | onnxscript | 未列入 extras（`TD-032`），需自行安装 | `backend="dynamo"` 时 ImportError |
| 可选指标后端 | torchmetrics | `pip install -e .[metrics]` | mAP 在 `use_torchmetrics=True` 时回退内置实现并告警 |
| 开发/CI | pytest、pytest-cov、coverage、black、ruff、mypy、pip-audit | `pip install -e .[dev]` | 仅开发与 CI 使用 |
| 一次装齐 | — | `pip install -e .[full,dev]` | `full` 显式列举 extras，不递归引用自身 |

### 2.7 术语表

| 术语 | 含义 | 权威位置 |
|---|---|---|
| DVX | DVisionix 标准数据集约定：一个根目录 + 一份 `dvx_dataset.yaml`，同一份规格覆盖分类/labelme 检测与分割/多任务分类 | `ADR-0004`、`docs/contracts/03-data.md` |
| `DVXDataset` | 按 DVX 规格 + `split` 产出 `Sample` 的 Dataset；**未注册**到 `DATASETS`（`DR-DATA-11`） | `docs/contracts/03-data.md` |
| `Sample` | 数据层字段契约（`image`/`label`/`boxes`/`labels`/`mask`/`meta`…），dataset/transform/collate 共用 | `DR-BOX-01`、`docs/contracts/03-data.md` |
| `task_type` | 训练任务类型（classification/detection/segmentation/multi_task_classification/simclr），决定 Task 类与 CLI 分派 | `dvisionix/config/schema.py` |
| 模型任务能力 | `task.supported_tasks`/`task_type`（仅 classification/detection/segmentation 及 multi_task 能力），与 `task_type` 是**不同概念** | `DR-MODEL-11` |
| `decode` | 模型实例方法：原始预测 + `image_hw` → `(boxes_list, scores_list, labels_list)`；阈值/NMS 在模型内完成 | `DR-MODEL-03` |
| `input_style` | head 类属性：`single_scale`（默认，注入 `in_channels`）或 `multi_scale`（注入 `in_channels_list`），组合器据此决定传参；多尺度头的 `strides` 层数在构建期校验 | `DR-MODEL-04`（`BUG-023` fixed） |
| `needs_batch` | 模型属性：为 `True` 时训练 forward 额外收 `batch`（DINO 去噪需要 GT；须从**未包装**模型读取） | `DR-MODEL-05`（`BUG-005` fixed@52a621b） |
| rank0 | 分布式下 `rank==0` 的进程：唯一写 `history.csv`/`best_metrics.csv`/日志、唯一做早停决策，epoch 末广播停止 | `DR-TRAIN-01` |
| worker | `DataLoader` 子进程；`num_workers`/`persistent_workers`/`prefetch_factor` 由配置透传 | `DR-TRAIN-07` |
| 三级契约 | 任务↔模型能力、任务↔数据 `data_type`、首个 batch 必需字段；训练开始前/首 batch 各校验一次 | `ADR-0005`、`DR-TRAIN-14` |
| 配置哈希 | 解析后配置的 sha1 前 8 位，进工作目录名、写进 checkpoint，resume 时校验 | `DR-CFG-05`、`DR-TRAIN-11` |
| sidecar | ONNX 旁的 `<output>.json`：输入输出名/形状、opset、预处理规格、一致性误差 | `docs/contracts/08-export.md`、`DR-ART-07` |

### 2.8 读者路径

| 角色 | 顺序 |
|---|---|
| 新维护者 | 本页 → [01-module-map.md](01-module-map.md) → [02-data-flow.md](02-data-flow.md) → [03-training-runtime.md](03-training-runtime.md) → [04-quality-gates.md](04-quality-gates.md) → `docs/README.md` |
| 改代码的 agent | 根 `AGENTS.md` → `docs/README.md` → `docs/contracts/00-conventions.md` → `docs/domain/README.md` → `docs/todo/status.md` → 本目录对应篇目 → 改动类型对应的 `docs/contracts/*` |
| 使用者 | `docs/guides/01-installation.md` → `02-quickstart.md` → 按任务读 `04`–`14` |
| 查历史原因 | `docs/decisions/README.md` 的 ADR 索引 |

## 3. 关键约束

| 约束 | 规则 ID | 说明 |
|---|---|---|
| 分层依赖只能自上而下 | `DR-MODEL-01`、`ADR-0003` | 五层模型与例外清单在 [01-module-map.md](01-module-map.md) 的「五层模型」；机器清单 `layers.yaml` 只由检查器消费 |
| 新组件必须成套交付 | `DR-MODEL-02` | 注册 + 可运行配置 + 测试 + 契约更新 + `docs/todo` 状态，缺一即返工 |
| 训练产物必须在代码库外 | `DR-CFG-06`、`DR-ART-01` | 默认 `~/dvisionix_runs/`；`--work-dir` 与 `DVISIONIX_WORK_DIR` 覆盖 |
| 版本号唯一来源 | `ADR-0010` | `dvisionix/__init__.py` 的 `__version__`；禁止手改 `pyproject.toml` 的版本 |
| 现状数字只在 `status.md` | `ADR-0011` | 本目录不复制任何版本/测试/覆盖率/文件数；结构性事实（五层、13 张注册表、4 个 CI job）不属「现状数字」 |
| 高风险改动需人决策 | `AGENTS.md` 的「高风险停手条件」 | 破坏公开 API / checkpoint schema / ONNX 契约 / 指标口径 / 训练核心路径时先停手 |

## 4. 扩展点与修改指南

- **新增任务域**（如检索/检索式分类）：改 `dvisionix/config/schema.py` 的 `TASK_TYPES`、`tools/train.py` 的 `_TASK_MAPPING`、新增 Task 类与 transforms、更新 [02-data-flow.md](02-data-flow.md) 与 [03-training-runtime.md](03-training-runtime.md)、补 E2E 配置与测试；`tests/test_e2e_configs.py` 会自动把 `configs/` 下新配置纳入门禁。
- **新增运行形态**或 **CLI**：同步改 `pyproject.toml`（若涉依赖）、`docs/contracts/09-tools-cli.md`、`docs/todo/status.md`、本页「运行形态」表与 [02-data-flow.md](02-data-flow.md) 产物落点。
- **依赖/可选能力变化**：改 `pyproject.toml` 后同步本页「关键依赖与可选依赖」、`docs/guides/01-installation.md` 与 `docs/todo/status.md`；新增重量级依赖属高风险。
- **部署运行时落地**（ORT/TensorRT Session）：先补 ADR 与 `docs/contracts/07-inference.md`/`08-export.md`，再改本页「非目标」与 `docs/todo/unimplemented.md`。
- **本目录自身**：模块/分层变化改 [01-module-map.md](01-module-map.md)；数据链路变化改 [02-data-flow.md](02-data-flow.md)；运行时变化改 [03-training-runtime.md](03-training-runtime.md)；门禁/CI/发布变化改 [04-quality-gates.md](04-quality-gates.md)。

## 5. 已知缺口

当前健康度一律以 [status.md](../todo/status.md) 为准（版本、环境、基线数字、门禁状态），缺陷以 [bugs.md](../todo/bugs.md) 为准。本页只给结构性判断：

- **单卡训练链路可用**；DDP 语义修复已落地（`BUG-001`…`BUG-004`、`BUG-028`/`BUG-029` fixed），仍有 P2 工程项（sampler、RNG、EMA 累积、`ema_last.pt` rank0 等），细节见 [03-training-runtime.md](03-training-runtime.md) 的「多卡缺陷清单」与 `docs/todo/bugs.md`。
- **正确性证据不足**：GPU/DDP/AMP 在 CPU-only CI 上零覆盖（`TD-023`）；真实数据只做过短周期冒烟；近重复切分泄漏与检测 GT 含自动标注的能力已提供（`group_by`/`pred_score_min`，`BUG-012`/`BUG-013` fixed）但**默认关闭**，仍属方法论风险；见 [04-quality-gates.md](04-quality-gates.md) 的「已知缺口」与 `docs/todo/bugs.md`。
- **能力缺口**：多任务推理/导出缺失、ORT/TensorRT 运行时未实现；letterbox/padding 反变换与公开数据集预设已修复（`BUG-043`/`BUG-048` fixed），剩余边界汇总见 `docs/todo/unimplemented.md`。
- **文档债**：旧根级架构文档与旧规划文档将在 P4 归档；本目录只描述当前事实，历史原因查 `docs/decisions/`。

## 6. 相关文档

- [01-module-map.md](01-module-map.md)：五层模型、子包职责、注册表全景、依赖方向与扩展点
- [02-data-flow.md](02-data-flow.md)：端到端链路、四条任务路径、数据层内部流、产物落点
- [03-training-runtime.md](03-training-runtime.md)：Trainer 生命周期、回调、DDP/AMP/resume/workdir
- [04-quality-gates.md](04-quality-gates.md)：测试分层、CI、分层检查器、打包与发布
- `docs/decisions/`：`ADR-0002`（配置/注册/惰性导入）、`ADR-0003`（分层）、`ADR-0005`（Task/Trainer 与契约）、`ADR-0010`（版本/打包/发布）
- `docs/contracts/`、`docs/domain/`、`docs/todo/status.md`、`docs/todo/bugs.md`
