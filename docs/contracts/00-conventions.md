# 全局 API 约定（conventions）

> 状态: 草稿（P0 骨架；P2 用 P1 事实抽取结果填充，本节标题即最终目录）
> 受众: agent / 维护者
> 更新触发: 全局约定（命名/类型/异常/设备/降级/稳定性标签）变化时
> 相关: `docs/contracts/README.md`（待写）、`docs/domain/README.md`、`docs/decisions/0002-config-driven-registry.md`（待写）

本文件规定**所有模块、所有公开 API 都必须遵守**的通用规则。模块专属契约见同目录 `01-config.md` ~ `09-tools-cli.md`；`_inventory.md` 是自动生成的 API 全集，用于检查「是否漏写契约」。

## 1. 适用范围与稳定性等级

- 覆盖：`dvisionix/` 的公开 API（`__init__` 导出、注册表可构建的类、CLI 参数、配置键、异常）。
- 不覆盖：私有实现（`_` 前缀、模块内部函数）——它们可随重构变化；但只要被文档/示例引用，就必须在对应模块契约中登记。
- 稳定性标签（每个公开 API 必须属于其一）：
  - `stable`：遵循语义化版本；破坏性变更须 ADR + CHANGELOG + 主版本号。
  - `experimental`：可随时变更，不保证兼容；必须在 docstring/契约中显式标注。
  - `deprecated`：保留但将在下个主版本移除；必须给出替代方案与告警。

## 2. 命名

- 类：`PascalCase`；函数/方法/变量：`snake_case`；常量：`UPPER_SNAKE`；注册名：`snake_case`。
- **注册键规则（按注册表区分）**：多数注册表（MODELS/BACKBONES/LAYERS/NECKS/HEADS/DATASETS/TRANSFORMS/LOSSES/METRICS）每个类同时以「类名 + snake_case 别名」双注册；但 **TASKS / OPTIMIZERS / EXPORTERS 只有单一键**，SCHEDULERS 为「函数键 + 部分别名」。契约与 inventory 以**注册键**计数（运行时共 372 条 / 187 个唯一实现），不按类名计数。
- 配置键：`snake_case`；YAML 顶层键与 `config/schema.py` 白名单一致。
- 任务类型常量：`task_type` 用 snake_case 字符串（如 `multi_task_classification`）。

## 3. 类型、形状与坐标

- 图像张量：`(B, C, H, W)`，`float32`；归一化前 `uint8`/`float`。
- 检测框：层内表示见 `docs/domain/coordinates-and-masks.md`（`DR-BOX-*`）；跨模块传递一律显式声明格式（`xyxy` 像素 / 归一化 `cxcywh`），不得依赖隐含约定。
- 分割 mask：`(B, H, W)`，`long`（`torch.int64`），背景 = 0，`ignore_index` 默认 255（见 `DR-DATA-*`）。
- 分类标签：`(B,)`，`long`；多标签为 `(B, K)` 的 0/1 张量。
- 返回容器：优先 `dict[str, Tensor]`，键名必须与消费端（loss/decode/metric）一致；不得返回裸 tuple 作为公开 API（内部协议除外，且须在契约中登记）。

## 4. 异常族

- 领域错误必须继承 `dvisionix.errors.DVisionixError`；消息格式为「发生了什么 + 提示：应该怎么办」（`hint`）。
- 已定义异常：`ConfigError` / `RegistryError` / `DatasetError` / `DatasetSpecError` / `AnnotationError` / `SplitError` / `TaskModelMismatchError` / `TaskDataMismatchError` / `ModelOutputMismatchError` / `CheckpointError` / `InferenceError` / `ExportError`（以 `errors.py` 实际为准；当前 `RegistryError` / `ModelOutputMismatchError` / `ExportError` 定义后零使用，登记为 `TD-xxx` 待 P2 建账）。
- 允许使用 `ValueError`/`TypeError` 的场景：纯参数类型/取值错误、内部断言；**对外契约错误（配置/数据/契约/检查点/导出）必须用领域异常**。
- 已知偏差（P2 登记为 `BUG-xxx`/`TD-xxx`）：registry 抛裸 `KeyError`；`config/schema.py`、`export/onnx_exporter.py`、`training/trainer.py` 有较多裸 `ValueError`；`tools/check_layering.py` 的 `ManifestError` 继承 `ValueError` 而非 `DVisionixError`。

## 5. 返回与副作用

- 纯函数/指标/损失：不得修改入参，不得有隐藏全局状态；指标 `update` 只累积内部状态。
- 构建器（`build_*`）：不得在构造期做 IO/网络；可选依赖缺失时必须给出明确错误或按契约降级（见 §7）。
- 文件写入：只允许写入显式传入的输出路径（`--output` / `work_dir`），不得写代码库；写入需保证父目录创建、失败给出领域异常或明确 warning。
- 随机性：公开 API 不得隐式 `set_seed`；随机行为必须由调用方 seed 控制（见 `DR-TEST-*`）。

## 6. 设备与 dtype

- 公开 API 默认不假设 CUDA；`device` 参数缺省时由调用方/入口解析（`utils.get_device`）。
- AMP：只在入口/trainer 层开启；库内函数不得自行 `autocast`；损失在 autocast 下必须数值稳定（fp32 提升见模块契约）。
- CPU/CUDA/MPS：不支持的后端必须显式报错或降级，不得静默。

## 7. 可选依赖与降级

- 可选依赖（timm / albumentations / pycocotools / onnx / onnxruntime / tensorboard / torchmetrics）必须在**使用点**惰性导入；缺失时抛 `ConfigError`/`ImportError` 并给出安装提示。
- 允许降级的场景必须在契约中列明（例：torch.compile 失败降级、TensorBoard 缺失 no-op）并记录已知偏差。

## 8. 日志与错误信息

- 库代码不得直接 `print`；使用 `logging`（入口传 logger）。CLI 可用 print 输出结果。
- 错误消息必须包含「对象/键/期望值」三要素；禁止只有「invalid config」这类无定位信息。
- 训练日志字段命名见 `docs/domain/artifact-contract.md`。

## 9. API 稳定性检查

- 新增/修改公开 API 时：在 `contracts/` 对应模块登记 `C-xxx` 条目 + 标注稳定性等级 + 更新 `CHANGELOG`。
- `contracts/_inventory.md`（P6 自动生成）列出所有注册键/公开导出/CLI/异常/配置键；契约文档必须覆盖 inventory 中的每一项（`check_docs.py` 检查）。

## 10. 待 P2 填充清单

- [ ] 逐模块核对 `__all__` 与真实导出，登记「声明不存在/实现未导出」
- [ ] 异常族与真实 raise 点对齐（哪些裸异常要改领域异常）
- [ ] 稳定性标签逐项标注（哪些公开 API 实际是 experimental）
- [ ] 参数默认值、单位、取值范围补全到各模块契约
