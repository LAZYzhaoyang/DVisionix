# 全局 API 约定（conventions）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 全局约定（命名/类型/异常/副作用/设备/可选依赖/稳定性标签）变化时**必须**同步；新增公开 API 时核对是否需在此补规则
> 相关: [README.md](README.md)、[domain/README.md](../domain/README.md)、`DR-BOX-*`、`DR-DATA-*`、`DR-MODEL-12`、`BUG-053`（fixed）、[status.md](../todo/status.md)

本文件规定**所有模块、所有公开 API 都必须遵守**的通用规则。模块专属契约见同目录 `01-config.md` ~ `09-tools-cli.md`；`_inventory.md`（P6 自动生成）是 API 全集，用于检查「是否漏写契约」。条目编号 `C-CONV-xx` 在本文件内自增。

## 0. 条目索引

| 条目 | 主题 | 等级 |
|---|---|---|
| C-CONV-01 | 适用范围与稳定性等级 | stable |
| C-CONV-02 | 命名（含注册键规则） | stable |
| C-CONV-03 | 类型、形状与坐标 | stable |
| C-CONV-04 | 异常族（含领域异常使用现状） | stable |
| C-CONV-05 | 返回与副作用 | stable |
| C-CONV-06 | 设备与 dtype | stable |
| C-CONV-07 | 可选依赖、惰性导入与降级 | stable |
| C-CONV-08 | 日志与错误文案 | stable |
| C-CONV-09 | API 稳定性检查 | stable |
| C-CONV-10 | 与 inventory 的一致性 | stable |

## 1. 适用范围与稳定性等级（`C-CONV-01`）

- 覆盖：`dvisionix/` 的公开 API（`__init__` 导出、注册表可构建的类、CLI 参数、配置键、异常）。
- 不覆盖：私有实现（`_` 前缀、模块内部函数）——可随重构变化；但只要被文档/示例引用，就必须在对应模块契约中登记。
- 稳定性标签（每个公开 API 必须属于其一）：
  - `stable`：遵循语义化版本；破坏性变更须 ADR + CHANGELOG + 主版本号。
  - `experimental`：可随时变更，不保证兼容；必须在 docstring/契约中显式标注。
  - `deprecated`：保留但将在下个主版本移除；必须给出替代方案与告警。
- 已登记例外：注册表旧选择器 `name` 为 `deprecated`（有运行期 `DeprecationWarning`）；`EXPORTERS["tensorrt"]` 为 `experimental`（完整依据见 [README.md](README.md) 的稳定性等级说明与对应模块契约）。预设 pipeline 类保留旧类名但仍在使用，属 `stable`。

## 2. 命名（`C-CONV-02`）

- 类：`PascalCase`；函数/方法/变量：`snake_case`；常量：`UPPER_SNAKE`；注册名：`snake_case`。
- **注册键规则（按注册表区分）**：MODELS / BACKBONES / LAYERS / NECKS / HEADS / DATASETS / TRANSFORMS / LOSSES / METRICS 每个类同时以「类名 + snake_case 别名」双注册；**TASKS / OPTIMIZERS / EXPORTERS 只有单一键**（TASKS 用类名，OPTIMIZERS 用框架命名，EXPORTERS 用格式名）；SCHEDULERS 为「函数键 + 别名」（如 `cosine` / `cosine_annealing`、`warmup` / `linear_warmup`）。少数多别名（如 MODELS 的 `yolo_v10`）属于兼容别名，不改变规则。契约与 inventory 以**注册键**计数（运行时 `Registry.keys()` 是唯一口径），不按类名计数。
- 配置键：`snake_case`；顶层键必须与 `config/schema.py` 白名单一致（否则告警，见 `01-config.md`）。
- 任务类型常量：`task_type` 用 snake_case 字符串（如 `multi_task_classification`）；`dvisionix/config/schema.py::TASK_TYPES` 是**训练任务**类型的唯一权威来源；`dvisionix/models/base.py::TASK_TYPES` 是**模型任务**类型（无 `simclr`），两者是不同概念。
- 样本字段：`label`（分类单标签）/ `boxes` + `labels`（检测）/ `mask`（分割）；扩展字段名见 `03-data.md`。

## 3. 类型、形状与坐标（`C-CONV-03`）

- 图像张量：`(B, C, H, W)`、`float32`；数据集张量化前输出 `uint8 (H, W, C)` numpy（RGB 顺序），见 `DR-BOX-08`。
- 检测框：数据层 `(N, 4)` `float32` xyxy 绝对像素；头内部坐标格式各自声明（DETR 归一化 cxcywh / YOLO ltrb / FCOS），见 `DR-BOX-01`、`DR-BOX-04`、`DR-BOX-05`。跨模块传递一律显式声明格式，不得依赖隐含约定。
- 分割 mask：`(H, W)` numpy `int64` / torch `long`；背景 = 0，`ignore_index` 默认 255；分类忽略标签用 -100——**两套忽略语义不混用**（`DR-BOX-06`、`DR-BOX-07`）。
- 分类标签：`(B,)` `long`；多标签 `(B, K)` 的 0/1 张量。
- 返回容器：优先 `dict[str, Tensor]`，键名必须与消费端（loss / decode / metric）一致；不得返回裸 tuple 作为公开 API（内部协议除外，且须在模块契约登记）。

## 4. 异常族（`C-CONV-04`）

- 领域错误必须继承 `dvisionix.errors.DVisionixError`（`errors.py`）；消息格式「发生了什么 + 提示：应该怎么办」（`hint`），`__str__` 输出 `message` 换行后接 `提示：<hint>`。
- 异常族清单（`errors.__all__`，层级即继承关系）：`DVisionixError` → `ConfigError` / `RegistryError` / `DatasetError`（→ `DatasetSpecError` / `AnnotationError` / `SplitError`）/ `TaskModelMismatchError` / `TaskDataMismatchError` / `ModelOutputMismatchError` / `CheckpointError` / `InferenceError` / `ExportError` / `ExtensionError`（S1-T 显式扩展契约/插件授权/动作/来源/估值生命周期）。**`ExportError` 同时继承 `RuntimeError`**（`BUG-053` fixed@b3264c2）：`except RuntimeError` 的旧调用方仍兼容，也可用 `except ExportError` / `except DVisionixError` 精确/统一捕获。
- 实际使用（P2 后）：registry 的未命中/重名/非法 `cfg`/缺选择器/`type` 非法 → `RegistryError`（构造参数错误不包装；`BUG-053` fixed@b3264c2，收口 `8c2bad9`）；导出执行失败、verify 加载/推理/输出数量不一致、sidecar 读写/结构非法 → `ExportError`（`BUG-053` fixed@b3264c2）；推理 `from_checkpoint` 与 `tools/export.py` 的 checkpoint 加载失败 → `CheckpointError`；data/spec 与 parsers → `DatasetSpecError` / `AnnotationError` / `SplitError`；inference 输入/结构/schema 错误 → `InferenceError`；入口与配置错误 → `ConfigError`（含 schema 的 `model`/`data`/`loss`/`metrics` 子键校验，`BUG-049` fixed@34dd785；`data.return_meta` 与 scheduler plateau 缺 monitor 等构建期错误，`BUG-050`/`BUG-035`）；训练契约 → `TaskModelMismatchError` / `TaskDataMismatchError`；S1-T 扩展插件加载/重名/缺策略/缺动作/不支持组合/来源不匹配/评价报告违约 → `ExtensionError`；evaluate 的 checkpoint 缺失/隐藏完整状态/结构不匹配 → `CheckpointError`。
- **零使用**：`ModelOutputMismatchError` 定义后仍从未 raise；`DVisionixError` 只作基类、未被直接 raise。`RegistryError` / `ExportError` 已在 P2 接入（`BUG-053` fixed@b3264c2）。
- 允许 `ValueError` / `TypeError` 的场景：纯参数类型/取值错误、内部断言；**对外契约错误（配置/数据/契约/检查点/导出）必须用领域异常**。
- 仍为裸异常的已知热点：`config/config.py`（加载/哈希 `FileNotFoundError`/`ValueError`/`KeyError`）、`config/schema.py` 的白名单内类型/取值错误（契约明确为 `ValueError`）、`training/trainer.py`（checkpoint 结构/一致性 `ValueError`）、`data/transforms/geometric.py`、`models/layers/builder.py`、`inference/predictors.py` 的 `topk`/任务参数（`ConfigError` 与 `ValueError` 并存）、`export/onnx_exporter.py` 的纯参数校验（`ValueError`/`ImportError`）；`tools/check_layering.py` 的 `ManifestError` 继承 `ValueError` 而非 `DVisionixError`（`BUG-053` 的**部分收敛**：registry/导出已接入，其余热点沿用现状）。

## 5. 返回与副作用（`C-CONV-05`）

- 纯函数/指标/损失：不得修改入参，不得有隐藏全局状态；指标 `update` 只累积内部状态。
- 构建器（`build_*`）：不得在构造期做 IO/网络；可选依赖缺失时必须给出明确错误或按契约降级（`C-CONV-07`）。**已知例外**：公开数据集预设构造期会下载/写盘——`cifar10` / `cifar100` 默认 `download=True` 并在 `<root>/cifar*_cache/{train,val}/` 写 PNG；`voc_*` 支持 `download` 参数；`imagefolder` 缺 root 时抛裸 `FileNotFoundError`（见 `03-data.md`）。
- 文件写入：只允许写入显式传入的路径（`--output` / `work_dir` / `dump(path)`），不得写代码库；写入需创建父目录、失败给领域异常或明确告警。
- 随机性：公开 API 不得隐式 `set_seed`；随机行为必须由调用方 seed 控制（`DR-TEST-*`）。**已知例外**：`Trainer.fit` 在 `seed` 非 None 时执行 `set_seed(seed + rank)`（`training/trainer.py:863-864`）；入口 `tools/train.py` 无条件按 `training.seed` 设种子（CLI 层行为，不属于库隐式副作用）。`seed` 非空时每个 epoch 的 loader/RandomSampler generator 由 `(seed, 绝对 epoch, rank)` 派生（`DR-TRAIN-08`）。
- 全局副作用：import 子模块会向注册表注册组件（`DR-MODEL-12`）；顶层 `import dvisionix` 不导入重依赖，此时所有注册表为空。

## 6. 设备与 dtype（`C-CONV-06`）

- 公开 API 默认不假设 CUDA；`device` 缺省由调用方/入口解析（`utils.get_device("auto")`：CUDA > MPS > CPU；其它字符串原样 `torch.device`，非法值由 torch 抛错）。
- AMP：只在入口/trainer 层开启；库内函数不得自行 `autocast`；损失在 autocast 下必须数值稳定（fp32 提升见模块契约）。
- CPU/CUDA/MPS：不支持的后端必须显式报错或降级，不得静默。
- dtype 契约：boxes `float32`、`labels` int64/long、`mask` int64/long、图像 `float32`（归一化后）；`ToTensor` 对 `mask` 与输入类型无关地输出 `long`（见 `03-data.md`）。

## 7. 可选依赖、惰性导入与降级（`C-CONV-07`）

- 可选依赖（timm / albumentations / pycocotools / onnx / onnxruntime / tensorboard / torchmetrics）必须在**使用点**惰性导入；缺失时抛 `ImportError` 并给出安装提示，或降级为契约声明的行为（如 TensorBoard 缺失 → `TensorBoardWriter.enabled=False` no-op；`torch.compile` 构造期或运行期前向/首步失败 → 告警后回退 eager，DDP/累积窗口中途失败则切 eager 并中止本次训练，见 `05-training.md`）。
- 顶层导入必须轻量：`import dvisionix` 不加载 torch/cv2；子模块在首次访问时导入（`dvisionix/__init__.py` 的 PEP 562 `__getattr__`）。使用注册表前必须显式导入对应子模块（`DR-MODEL-12`）。
- 允许降级的场景必须在模块契约中列明（例：`export_best_onnx` 失败只告警、`torch.compile` 降级）并登记已知偏差。

## 8. 日志与错误文案（`C-CONV-08`）

- 库代码不得直接 `print`；使用 `utils.get_logger`（`logging`），入口传 logger。CLI 可用 print 输出结果。唯一权威日志实现：`dvisionix/utils/logging/`；JSONL 事件流由 `TrainingLogger` 负责。
- 错误消息必须包含「对象/键/期望值」三要素；禁止只有「invalid config」这类无定位信息。`hint` 必须给出可执行的修复动作。
- 训练日志字段命名见 `docs/domain/artifact-contract.md`（`DR-ART-*`）。

## 9. API 稳定性检查（`C-CONV-09`）

- 新增/修改公开 API 时：在 `contracts/` 对应模块登记 `C-xxx` 条目 + 标注稳定性等级 + 更新 `CHANGELOG`（`DR-DOC-01`）。
- `contracts/_inventory.md`（P6 自动生成）列出所有注册键/公开导出/CLI/异常/配置键；契约文档必须覆盖 inventory 中的每一项（`check_docs.py` 检查）。
- 与契约冲突时：以代码+测试为最高裁决（[docs/README.md](../README.md) 真相优先级）；修文档或开 BUG 修代码，不得两边各说一套。

## 10. 已知缺口（滚动）

- [ ] 逐模块核对 `__all__` 与真实导出，登记「声明不存在/实现未导出」——P6 随 `_inventory.md` 收敛。
- [x] `RegistryError` / `ExportError` 已接入（`BUG-053` fixed@b3264c2）；剩余裸异常热点与 `ModelOutputMismatchError` 零使用仍见 `C-CONV-04` 与 `[bugs.md](../todo/bugs.md)`。
- [ ] 稳定性标签逐项落到模块契约；目前只在 [README.md](README.md) 的稳定性等级说明中登记已知 `experimental` / `deprecated` 项。
- [ ] 参数默认值/单位/取值范围补全：config/registry/data 已在本批契约覆盖，`04`–`09` 由对应模块补齐。

## 11. 与 inventory 的一致性（`C-CONV-10`）

- `_inventory.md` 的异常清单取 `errors.__all__`；本文件 `C-CONV-04` 覆盖其语义、使用现状与「零使用」偏差（现仅 `ModelOutputMismatchError`）。
- 全局约定本身不新增 API 条目：inventory 列出的注册键/导出/CLI/配置键分别由 `02-registry.md` / `04`–`08` / `09-tools-cli.md` / `01-config.md` 覆盖，本文件只约束它们共同遵守的规则。
- 若新增能力跨出单个模块（如新稳定性等级、新异常基类、新的全局命名/形状约定），先改本文件并登记 `C-CONV-xx`，再由 inventory 重生成校验覆盖。
