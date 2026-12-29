# 导出 API 契约（export）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/export/` 的公开类 / 注册名 / `ExportResult` / `VerifyReport` / sidecar 格式 / `tools/export.py` 行为时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`04-models.md`、`07-inference.md`、`BUG-010`、`BUG-042`、`BUG-045`、`BUG-046`、`BUG-053`（fixed）、`BUG-063`（open，发布流程）、`docs/todo/status.md`

本文件规定 ONNX 导出体系（接口、结果对象、校验报告、metadata、sidecar 与 CLI）。导出只导出
模型 `forward` 的**原始输出**，检测 decode/NMS 等后处理不在导出图内（`DR-MODEL-07`）。

## 1. 范围与稳定性

- 覆盖：`EXPORTERS` / `build_exporter`；`BaseExporter`；`ExportResult` / `VerifyReport`；
  `ONNXExporter`；`TensorRTExporter`（占位）；`tools/export.py` 的 CLI 契约与产物。
- 不覆盖：ONNX Runtime / TensorRT 推理运行时（未实现）；量化 / 剪枝 / 校准；模型可 trace 性
  保证（由各模型结构决定）。
- 稳定性：`stable`（`export`/`verify` 签名、`ExportResult` 字段与 sidecar、`build_exporter`
  错误语义、路径协议、`output_path_map` 键=最终 `output_names`）；`experimental`
  （`dynamo` 后端、`simplify`、`metadata` 扩展键）。

## 2. 公开 API

### 2.1 注册表与构建

#### C-EXP-01 `EXPORTERS` / `build_exporter`

| 项 | 内容 |
|---|---|
| 注册表 | `EXPORTERS = Registry("exporters")`；注册名 `onnx` / `tensorrt`；新增格式用 `@EXPORTERS.register(name=...)` |
| 签名 | `build_exporter(format: str, model, **kwargs) -> BaseExporter` |
| 返回 | `EXPORTERS.get(format)(model, **kwargs)` |
| 异常 | `format` 未注册 → `ConfigError`（消息列出全部已注册格式，**不是**裸 `KeyError`）；即 `EXPORTERS.get` 的 `RegistryError` 在 `build_exporter` 内被转成 `ConfigError`（`BUG-053` 后仍保留此契约） |
| 约束 | 导出器构造不得在构造期修改调用者模型（设备 / train-eval 状态），也不得做 IO/网络（`DR-MODEL-02` 的构建器约定） |

#### C-EXP-02 `BaseExporter`

| 项 | 内容 |
|---|---|
| 签名 | `BaseExporter(model, **kwargs)`；`model` 存 `self.model`，额外参数存 `self.options` |
| 类属性 | `format: ClassVar[str] = ""`；子类必须覆盖为非空格式名并注册 |
| `export(output_path, **kwargs) -> ExportResult` | 抽象方法；子类实现真实导出 |
| `verify(result_or_path, **kwargs) -> VerifyReport` | 默认实现抛 `NotImplementedError("该导出器未实现 verify")` |

### 2.2 结果对象

#### C-EXP-03 `ExportResult`

| 字段 | 类型 / 默认 | 语义 |
|---|---|---|
| `path` | `str` | 导出文件路径；`str(result)` / `os.fspath(result)` / `open(result)` 均使用它 |
| `format` | `str` | 导出格式名（`onnx` / `tensorrt` / 自定义） |
| `input_names` | `list[str]` | 实际输入名，顺序与 dummy 输入一致；单输入默认 `["input"]`，多输入从 `input_0` 起 |
| `input_shapes` | `list[list[int]]` | 每个 dummy 输入的**完整形状**（含 batch 维） |
| `output_names` | `list[str]` | 实际输出名，顺序与展平后输出一致 |
| `opset` | `int \| None` | ONNX opset；非 ONNX 为 `None` |
| `dynamic_axes` | `dict[str, dict[int, str]] \| None` | 实际生效的动态轴（JSON 往返时轴键为字符串，`from_dict` 转回 int） |
| `preprocess` | `PreprocessSpec \| None` | 推理预处理规格（见 `07-inference.md` §2.1 `PreprocessSpec`） |
| `parity_max_abs_diff` | `float \| None` | `verify` 后回填的全局最大绝对误差 |
| `extra` | `dict` | 格式附加信息；ONNX 为 `backend` / `simplify` / `output_path_map`；S1-R retrieval 导出另追加 `entry`/特征空间/维度/权重/完整预处理 provenance（不含阈值/索引/训练类分数） |

方法：`to_dict()`（JSON 友好，`preprocess` 转 dict）；`from_dict(data)`（非 dict →
`TypeError`，缺必填字段 → `KeyError`）；`save(path)`（`indent=2, ensure_ascii=False`，父目录
自动创建；目录创建/写盘失败 → `ExportError`，`BUG-053` fixed@b3264c2）；`load(path)`（文件
不存在/不可读/非法 JSON/结构非法 → `ExportError`；`from_dict` 本身仍保持 `TypeError`/`KeyError`
文档契约）；`__str__` / `__fspath__` 返回 `path`。sidecar **无** `schema_version` 字段（
`Results` JSON 的版本字段属推理侧，见 `07-inference.md`）。

#### C-EXP-04 `VerifyReport`

| 项 | 内容 |
|---|---|
| 字段 | `passed: bool`；`max_abs_diff: float \| None`（无可比对输出时 None）；`outputs: list[dict]`（每项 `name`/`shape`/`max_abs_diff`/`passed`，跨样本取最大并汇总） |
| 布尔语义 | `__bool__` 返回 `passed`，兼容 `assert exporter.verify(path)` / `if report` |
| 方法 | `to_dict()`；**无** `from_dict` / `save` / `load` |

### 2.3 ONNX 导出器

#### C-EXP-05 `ONNXExporter` 构造

| 项 | 内容 |
|---|---|
| 签名 | `ONNXExporter(model, input_shape=None, input_shapes=None, dummy_inputs=None, device="cpu", task_type=None, normalize=None, preprocess=None)` |
| 输入规格 | 三选一：`input_shape`（不含 batch，如 `(3,224,224)`）、`input_shapes`（多输入列表）、`dummy_inputs`（Tensor 或 Tensor 元组/列表）；都没有 → `ValueError` |
| 派生属性 | `dummy_inputs`（tuple）；`single_input = len(dummy_inputs)==1`；`input_shape`（单输入不含 batch）与 `input_shapes`（列表，均不含 batch）；`device` / `task_type` / `normalize` / `preprocess` |
| 副作用 | 构造期**不**移动模型、**不**切 eval（导出/校验时经 `_temporary_eval()` 临时切换并恢复） |

#### C-EXP-06 `ONNXExporter.export`

| 项 | 内容 |
|---|---|
| 签名 | `export(output_path, dynamic_batch=None, dynamic_size=None, opset_version=17, input_names=None, output_names=None, simplify=False, backend="trace", metadata=None, result_extra=None) -> ExportResult`（`result_extra` 为 S1-R 向后兼容追加，合并进 `result.extra`） |
| 后端 | `backend ∈ {"trace","dynamo"}`，其它 → `ValueError`；`dynamo` 需安装 `onnxscript`，缺失 → `ImportError`（其他 `torch.onnx.export` 执行失败统一包装为 `ExportError`，保留原始原因链；`BUG-053`） |
| 动态 batch 默认 | `None` 哨兵：`trace` 默认 `True`（历史行为），`dynamo` 默认 `False`；`dynamic_size` 默认 `False` |
| 动态尺寸 | `dynamic_batch=True` 给所有输入与输出的第 0 轴打 `batch_size`；`dynamic_size=True` 仅对秩 ≥3 的图像输入把 axis 2/3 打 `height/width`（仅 trace 后端） |
| 动态轴限制 | `dynamo` 不支持 `dynamic_axes`：任何动态轴请求 → `ValueError`（提示改用 trace 或显式关掉） |
| 命名 | `input_names` 缺省：单输入 `["input"]`、多输入 `input_0..`；`output_names` 缺省取展平默认名；显式 `output_names` 数量与展平输出数不一致 → `ValueError` |
| 失败语义 | 参数/结构错误保持 `ValueError`/`TypeError`/`ImportError`；`torch.onnx.export` 执行失败（trace/dynamo 两分支）→ `ExportError`（`BUG-053`；`ExportError` 兼 `RuntimeError`，`except RuntimeError` 仍兼容） |
| 返回 | `ExportResult`（`preprocess` 按 C-EXP-08 解析，`extra` 含 `backend`/`simplify`/`output_path_map` 与可选 `result_extra`） |
| 失败恢复 | **trace 与 dynamo 两个分支都包在 `_temporary_eval()` 内**（导出前临时 eval + 记录原设备/训练状态，`finally` 恢复，异常路径同样恢复）；dynamo 后端因此不再把训练态 BN running stats / Dropout 写进 ONNX（`BUG-042` fixed@6abb074） |
| 产物 | 导出文件 + `<output>` 的 ONNX metadata（见 C-EXP-07）；`simplify=True` 在 metadata 写入后执行，失败/缺 `onnxsim` 只告警保留原图 |

#### C-EXP-07 输出展平、`output_path_map` 与 metadata

| 项 | 契约 |
|---|---|
| 展平 | 递归展开 `Tensor` / `dict` / `list` / `tuple`；叶子只能是 Tensor，否则 `TypeError` 并指出路径；无 Tensor → `ValueError` |
| 命名 | 由访问路径生成：`{"logits": t}` → `logits`；`{"boxes":[t0,t1]}` → `boxes_0/boxes_1`；嵌套 dict → `aux_cls` 形式 |
| `output_path_map` | `extra["output_path_map"] = {最终输出名: 人类可读访问路径}`，如默认名 `{"boxes_0": "boxes[0]", "cls_0": "cls[0]"}`；`BUG-046` fixed@61e00df：显式自定义 `output_names` 时键改为**最终输出名**（按 `zip(output_names, default_output_names)` 映射到对应访问路径），默认名时与旧行为一致；同时写入 metadata 同名键 |
| metadata_props | `normalize_mean/std/scale`（各为 JSON 字符串，沿用旧键）；`metadata` 参数键（字符串原样，其余 `json.dumps`）；`output_path_map`；`dvisionix_export` = 完整 `result.to_dict()` 的 JSON |
| 可选依赖 | `onnx` 未安装 → 跳过 metadata 写入并告警（metadata 是增强信息，不影响导出文件） |
| 已知偏差 | ① `dvisionix_export` 里的 `parity_max_abs_diff` 保持 `null`（校验不回写 ONNX，设计如此）；② 自定义 `output_path_map` 键迁移后下游按旧默认键读取会取不到（`BUG-046` 行为变更，见 §5） |

#### C-EXP-08 `preprocess` 推断

| 优先级 | 条件 | 结果 |
|---|---|---|
| 1 | 显式传入 `preprocess=PreprocessSpec(...)` | 原样使用 |
| 2 | 未传但 `task_type` 非空 | `PreprocessSpec(task_type, image_size=input_shapes[0][-2], mean/std=normalize 对应值或 ImageNet, scale=normalize.get("scale", 1/255))` |
| 3 | 两者都没有 | `None` |

若设置了 `task_type` 但第一个输入不足 2 维（非图像输入）→ `ValueError`。
`normalize` 缺省/部分缺省时按 ImageNet 与 `1/255` 填充。

**归一化单一来源（`BUG-045` fixed@61fc886）**：`tools/export.py` 的 `resolve_export_spec(cfg)`
先从 `data.mean/std` 经 `resolve_normalization`（非法 `ConfigError`）与 `task_type` 构造
`resolve_preprocess_spec_from_config`（与训练 `Task.build_transforms(train=False)` 同一预设
流水线，`fallback_unknown_task=True`），得到 `preprocess`；`normalize` 元数据在
`preprocess` 非空时取自 `preprocess.mean/std/scale`（同源），仅在无 `task_type` 时回退
`resolve_normalization` + `1/255`。`build_exporter(..., preprocess=preprocess)` 把同一份规格
写入 `ExportResult.preprocess` / sidecar / metadata；`build_input_spec(cfg)` 保留为兼容旧调用
（返回 `(input_shape, normalize)`）。旧 checkpoint/配置未记录归一化时回退 ImageNet（未改
sidecar schema）。

#### C-EXP-09 `ONNXExporter.verify`

| 项 | 内容 |
|---|---|
| 签名 | `verify(result_or_path, rtol=1e-3, atol=1e-5, num_samples=3) -> VerifyReport` |
| 接受 | `ExportResult` 或导出文件路径；传 `ExportResult` 时把全局最大误差回填 `parity_max_abs_diff` |
| 参数校验 | `num_samples` 必须是整数且 `>= 1`（`numbers.Integral`；`bool`/浮点/字符串/`None`/0/负数 → `ValueError`，在 onnxruntime 惰性导入前拒绝；`BUG-046` fixed@61e00df：0 样本不再假通过） |
| 后端 | `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`；缺 onnxruntime → 告警并返回 `VerifyReport(passed=False)`（**未通过，不是跳过**）；ONNX 文件无法加载、onnxruntime 推理报错 → `ExportError`（`BUG-053`） |
| 输入 | 复用导出时的 `self.dummy_inputs`，每轮 `clone()`，共 `num_samples` 轮 |
| 比较 | 逐输出 `np.allclose(torch, onnx, rtol, atol)`；输出数量不一致 → `ExportError`（不静默 zip 截断，`BUG-053`）；形状不一致 → 该输出记失败并继续校验其它输出 |
| 汇总 | `passed` 要求全部输出/全部样本通过；`max_abs_diff` 为全局最大误差；`outputs` 为逐输出跨样本最大明细 |
| 约束 | 只回答「ONNX 与 PyTorch 在同一 dummy 输入上是否一致」，不是数据集级精度评估；`verify` 通过不代表模型效果 |
| 已知偏差 | 无（`BUG-046` fixed@61e00df；`BUG-053` fixed@b3264c2） |

### 2.4 TensorRT 占位

#### C-EXP-10 `TensorRTExporter`

| 项 | 内容 |
|---|---|
| 注册 | `EXPORTERS` 注册名 `tensorrt`；`format = "tensorrt"`；可被 `build_exporter("tensorrt", ...)` 构建 |
| `export(...)` | 恒抛 `NotImplementedError`（消息说明仅为扩展点占位） |
| `verify(...)` | 未覆盖，走 `BaseExporter.verify` → `NotImplementedError` |
| 约束 | 不得把「可构建」误当成「已支持」；引擎构建/校准/序列化/推理均未交付（`docs/todo/unimplemented.md`） |

### 2.5 CLI 契约（`tools/export.py`）

#### C-EXP-11 `tools/export.py` 行为

| 项 | 内容 |
|---|---|
| 参数 | `--config`（必填）/ `--checkpoint`（必填）/ `--output`（必填）/ `--format`（默认 `onnx`，无 choices）/ `--dynamic-batch`（store_true）/ `--opset`（默认 17）/ `--verify`（store_true）/ `--trusted`（store_true）/ `--device`（默认 `cpu`）/ `--cfg-options`（`nargs="*"`，`key=value`）/ `--plugin`（可重复，S1-T 显式扩展授权） |
| 流程 | 读配置（+`--cfg-options` 覆盖）→ 校验 `model` 段（缺失 → `ConfigError`）→ 显式 `--plugin` 加载与任务授权/识别 → `build_model` → 载入 checkpoint（`trusted` 控制 `weights_only`；失败 → `CheckpointError`）→ `resolve_export_spec(cfg)`：`model.in_channels` 默认 3、`data.image_size` 默认 32、`data.mean/std` 经 `resolve_normalization`（默认 ImageNet）与 `task_type` 构造 `preprocess`（与训练预设同源）→ `build_exporter(--format, model, input_shape, device, task_type, normalize, preprocess)` → `export(output, dynamic_batch, opset_version)` |
| 任务授权（S1-T/task-23） | 配置与显式 `--plugin` 加载后、**`build_model`/checkpoint 读取/导出产物写入之前**：未授权/未知 `task_type`（既非既有内置/别名任务，也未显式注册扩展任务）→ `ConfigError`（不依赖 checkpoint 是否存在；无模型输出、无 `.onnx.json`）；已显式授权的扩展 descriptor 按原动作能力拒绝（缺 `export` → `ExtensionError`；已声明 `export` 仍报 S1-T CLI 尚未提供通用扩展执行）。`task_type` 缺失合法且保持无预处理导出语义；既有内置/预处理别名（classification/detection/segmentation/multi_task_classification/simclr/multi_label/linear_eval/maskformer 等）保留原路径；共享识别基于预处理/任务别名矩阵，不以训练 `TASK_TYPES` 替代工具支持矩阵；`resolve_export_spec` 的库级 unknown fallback 契约不变，但 CLI 不再把未知名称静默走 fallback 导出 |
| 配置模型 | 默认/演示配置已改用内置 MobileNetV3 / MiT / YOLO（检测显式 `yolo_detection`）；导出仍按同一配置构建模型，导出 API/参数/产物/预处理语义不变；`model.in_channels` 缺省仍按 3 处理，旧测试模型注册无兼容层 |
| sidecar | 固定 `<output>.json`（如 `model.onnx.json`）；**先 verify 后落盘**，使 `parity_max_abs_diff` 已回填（不 verify 时为 `null`）；`sidecar.preprocess` 与训练实际归一化同源（`BUG-045` fixed@61fc886） |
| 产物 | 模型文件 + sidecar；stdout 打印导出摘要与（`--verify` 时）逐输出一致性明细 |
| 退出码 | 成功 `0`；`--verify` 不通过 → `sys.exit(1)`（ONNX 与 sidecar 仍已写出）；其它未捕获异常（`ConfigError`/`CheckpointError`/`ValueError`/`NotImplementedError`）→ traceback 且退出码 `1`；argparse 错误 `2` |
| 约束 | CLI 不暴露 `--backend` / `--simplify` / `--input-names` / `--output-names` / `--dynamic-size`；固定构造单个图像输入，多输入/自定义 dummy 需 Python API |
| 已知偏差 | `--format tensorrt` 可构建但导出阶段抛 `NotImplementedError`（退出码 1）；CLI 不暴露 `--backend`/`--simplify`/`--output-names`（自定义输出名/后端需 Python API）；`preprocess.mean/std` 已与训练同源（`BUG-045` fixed@61fc886），但旧 checkpoint/配置未记录归一化时仍回退 ImageNet |

### 2.6 返回类型兼容性

#### C-EXP-12 v2.0.0 返回类型变更（ADR-0008）

| 接口 | v2.0.0 之前 | 现在 | 兼容性 |
|---|---|---|---|
| `ONNXExporter.export(...)` | `str` 路径 | `ExportResult` | `str()` / `os.fspath()` / `open()` / `os.path.exists()` 可用；`== "path"` 不再成立 |
| `ONNXExporter.verify(...)` | `bool` | `VerifyReport` | `__bool__` 等价 `passed`；`is True` / `== True` 不再成立 |
| `ONNXExporter(...)` 构造 | 旧 7 参 | 同上 + 新增可选 `preprocess` | 旧关键字调用不变 |
| 导入路径 | `from dvisionix.export import ONNXExporter` | 不变 | 兼容 |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 只导出 forward | 导出图不含 decode/NMS/阈值，后处理由推理端实现 | `DR-MODEL-07` |
| 不改调用者模型 | 导出/校验期间临时切换设备与 eval，`finally` 恢复 | `DR-MODEL-02` |
| 构建器无 IO | `build_exporter` 只构造对象；真实 IO 在 `export`/`verify` | — |
| sidecar | 路径固定 `<output>.json`，内容为 `ExportResult`；preprocess 进 sidecar 供推理复现 | `DR-ART-07` |
| DDP 产物 | `tools/train.py` 的 `export_best_onnx` 在 DDP 下**只有 rank0 执行**并写 `best.onnx`/sidecar，非 rank0 记 info 后跳过（`BUG-010` fixed@5c3b316；`DR-ART-07`） | `DR-TRAIN-01`、`DR-ART-07` |
| 归因 | `verify` 通过只证明数值一致，不代表模型效果；不得据此写精度结论 | — |
| S1-R retrieval embed 导出 | 仅 `task_type: retrieval` + `export.entry: embed` 的受信内置计划可由 `tools/export.py` 执行（外部插件 export 拒绝路径不放宽；旧 infer 不变）；输入名 `image`、唯一输出 `embedding`，不含 head/类分数/阈值/索引；sidecar 保留原结构，`preprocess.extra` 与 `extra` 写入完整预处理 descriptor+指纹、entry/feature_space/embedding_dim/similarity/normalization/实际权重 provenance；`--verify` 对 retrieval 使用 `rtol=1e-4, atol=1e-5`；完整 checkpoint 的 `--trusted` 语义不变；旧内置任务导出不改路由 | `C-RET-06`、`C-EXP-03/06`、`ADR-0020` |
| 异常族（`BUG-053` fixed@b3264c2） | `build_exporter` 未注册格式仍 `ConfigError`；`torch.onnx.export` 失败、verify 加载/推理失败、verify 输出数量不一致、sidecar `save`/`load` 失败 → `ExportError`（兼 `RuntimeError`）；`TensorRTExporter` 仍 `NotImplementedError`；参数/结构校验保持 `ValueError`/`TypeError`、可选依赖缺失 `ImportError` | `C-EXP-01/03/06/09/10` |

## 4. 错误、降级与可选依赖

- 领域异常：未注册格式 → `ConfigError`；CLI 载 checkpoint 失败 → `CheckpointError`；
  导出执行失败 / verify 加载或推理失败 / verify 输出数量不一致 / sidecar `save`/`load` 失败 →
  `ExportError`（`BUG-053` fixed@b3264c2；同时继承 `RuntimeError`，兼容旧 `except RuntimeError`）；
  其余参数/结构错误为 `ValueError`/`TypeError`/`ImportError`；`TensorRTExporter` 占位抛
  `NotImplementedError`。
- 可选依赖（均惰性导入）：`onnx`（写 metadata，缺失告警跳过）、`onnxruntime`（verify，
  缺失返回 `passed=False`）、`onnxsim`（simplify，缺失告警跳过）、`onnxscript`（dynamo 后端，
  缺失 `ImportError`）、`torch.onnx`（PyTorch 自带）。
- 降级：`simplify` 失败保留原图；metadata 写入失败不影响导出文件；导出失败可能已产生
  半成品文件（无原子写/清理承诺）。
- 已修复（v2.1 P1 批次 `ADR-0013`）：`BUG-042`（dynamo 导出切 eval，训练态 BN/Dropout
  不再写入 ONNX）不再列为待修；`BUG-010`（`export_best_onnx` 多 rank 竞争写 ONNX 与
  sidecar）已修复（fixed@5c3b316）：训练结束自动导出改为 rank0-only，单进程行为不变，
  DDP 产物唯一且可加载。
- 已修复（v2.1 P2 批次，已随 v2.0.3 本地发布）：`BUG-045`（sidecar/metadata/推理 `preprocess` 与训练实际归一化同源；`resolve_export_spec`/`resolve_normalization`）、`BUG-046`（`verify(num_samples<1)` 由假通过变 `ValueError`；自定义 `output_names` 时 `output_path_map` 键改为最终输出名）、`BUG-053`（`ExportError` 接入导出/verify/sidecar）不再列为待修。
- 已知缺口（仍 open）：本域无 P2 遗留；发布流程条件误发风险属 CI/发布（`BUG-063` open，见 `docs/todo/bugs.md` §5），导出模块行为不受影响。

## 5. 兼容性

- 破坏性变更：`ExportResult` 字段删除/改名、sidecar 路径规则、`export`/`verify` 签名
  （新增参数必须有默认值）、已注册格式名变更。以上必须 ADR + CHANGELOG（`AGENTS.md` §4.3）。
- `ExportResult` 路径协议（`__str__`/`__fspath__`）与 `VerifyReport.__bool__` 是 v2.0.0
  兼容承诺，不得移除（ADR-0008）。
- 动态维默认值：Python API `dynamic_batch=None` 按后端取默认（trace=True/dynamo=False），
  CLI 默认静态 batch；改默认会改变已有调用方的产物语义。
- ONNX opset 默认 17；升级默认 opset 属行为变化，需评估部署端 ORT/TensorRT 兼容性。
- DDP 自动导出（`tools/train.py` 的 `export_best_onnx`，见 `09-tools-cli.md`）：v2.0.2 起
  仅 rank0 写 `best.onnx`/sidecar（`BUG-010` fixed@5c3b316）；修复前多 rank 并发写的产物
  可能已截断/损坏，升级后建议重新导出。单进程行为不变。
- v2.1 P2 批次（`BUG-045`/`046`/`053` fixed，已随 v2.0.3 本地发布）：自定义 `data.mean/std` 时 sidecar
  `preprocess`/metadata `normalize_*` 改为与训练实际归一化同源（此前 sidecar 记录配置里的
  mean/std 而训练实际用 ImageNet 等默认值 → 旧 sidecar 可能记录错误预处理，升级后应重新导出）；
  `verify(num_samples=0/负数/非整数)` 由假通过变 `ValueError`；显式自定义 `output_names` 时
  `output_path_map` 键由默认展平名改为最终输出名（下游按旧键读取需迁移；默认名输出不变）；
  导出/verify/sidecar 失败改为 `ExportError`（兼 `RuntimeError`，旧捕获仍兼容）。以上已随 v2.0.3 本地发布；
  `CHANGELOG`/ADR 已补写。
- v2.1 P1 批次（`ADR-0013`，已随 v2.0.2 发布）：`--backend dynamo` / `ONNXExporter.export(backend="dynamo")`
  在临时 eval 内执行（异常路径也恢复调用方模型状态），ONNX 中 BN/Dropout 为推理态
  （`BUG-042` fixed@6abb074）。修复前用 dynamo 导出的模型若含 BN/Dropout，其数值不可信，
  升级后应重新导出；trace 后端行为不变。
- S1-T/task-23（已随 v2.0.3 本地发布）：export CLI 在配置与显式 `--plugin` 加载后、`build_model`/checkpoint/导出前先做共享任务授权与内置/别名识别；未授权/未知 `task_type` 前置 `ConfigError` 且不写模型/sidecar（不再静默走库级 fallback）；已授权缺 `export` 仍 `ExtensionError`；`task_type` 缺失与既有内置/预处理别名行为不变，`resolve_export_spec` 库级 fallback 不变。
- S1-R R1（已随 v2.0.3 本地发布）：新增内置 retrieval 的受信 `export.entry: embed` 计划（输入 `image`/唯一输出 `embedding`，仅向量，不含 head/阈值/索引）；`ExportResult.extra` 保留旧键并追加 entry/特征空间/权重/完整预处理 provenance；`PreprocessSpec.extra` 与 sidecar 同源；`ONNXExporter.export(..., result_extra=None)` 向后兼容；旧任务导出与 `--trusted` 语义不变。

## 6. 与 inventory 的一致性

- `dvisionix.export.__init__` 公开导出：`ONNXExporter` / `BaseExporter` / `ExportResult` /
  `VerifyReport` / `EXPORTERS` / `build_exporter` / `TensorRTExporter`。
- `EXPORTERS` 注册键：`onnx` / `tensorrt`（数量以 inventory 为准）；`EXPORTERS` 不在
  `dvisionix` 根包导出。
- metadata 键 `normalize_mean/std/scale`、`output_path_map`、`dvisionix_export` 属产物契约，
  与 `docs/domain/artifact-contract.md`（`DR-ART-07`）交叉登记。
- 未覆盖：`tools/train.py` 的 `export_best_onnx`（best-effort 自动导出）行为属训练入口，
  见 `09-tools-cli.md`。
