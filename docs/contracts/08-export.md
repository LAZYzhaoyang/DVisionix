# 导出 API 契约（export）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/export/` 的公开类 / 注册名 / `ExportResult` / `VerifyReport` / sidecar 格式 / `tools/export.py` 行为时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`04-models.md`、`07-inference.md`、`BUG-010`、`BUG-042`、`BUG-045`、`BUG-046`、`docs/todo/status.md`

本文件规定 ONNX 导出体系（接口、结果对象、校验报告、metadata、sidecar 与 CLI）。导出只导出
模型 `forward` 的**原始输出**，检测 decode/NMS 等后处理不在导出图内（`DR-MODEL-07`）。

## 1. 范围与稳定性

- 覆盖：`EXPORTERS` / `build_exporter`；`BaseExporter`；`ExportResult` / `VerifyReport`；
  `ONNXExporter`；`TensorRTExporter`（占位）；`tools/export.py` 的 CLI 契约与产物。
- 不覆盖：ONNX Runtime / TensorRT 推理运行时（未实现）；量化 / 剪枝 / 校准；模型可 trace 性
  保证（由各模型结构决定）。
- 稳定性：`stable`（`export`/`verify` 签名、`ExportResult` 字段与 sidecar、`build_exporter`
  错误语义、路径协议）；`experimental`（`dynamo` 后端、`simplify`、`metadata` 扩展键、
  `output_path_map` 的路径命名规则）。

## 2. 公开 API

### 2.1 注册表与构建

#### C-EXP-01 `EXPORTERS` / `build_exporter`

| 项 | 内容 |
|---|---|
| 注册表 | `EXPORTERS = Registry("exporters")`；注册名 `onnx` / `tensorrt`；新增格式用 `@EXPORTERS.register(name=...)` |
| 签名 | `build_exporter(format: str, model, **kwargs) -> BaseExporter` |
| 返回 | `EXPORTERS.get(format)(model, **kwargs)` |
| 异常 | `format` 未注册 → `ConfigError`（消息列出全部已注册格式，**不是**裸 `KeyError`） |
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
| `extra` | `dict` | 格式附加信息；ONNX 为 `backend` / `simplify` / `output_path_map` |

方法：`to_dict()`（JSON 友好，`preprocess` 转 dict）；`from_dict(data)`（非 dict →
`TypeError`，缺必填字段 → `KeyError`）；`save(path)`（`indent=2, ensure_ascii=False`，父目录
自动创建）；`load(path)`；`__str__` / `__fspath__` 返回 `path`。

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
| 签名 | `export(output_path, dynamic_batch=None, dynamic_size=None, opset_version=17, input_names=None, output_names=None, simplify=False, backend="trace", metadata=None) -> ExportResult` |
| 后端 | `backend ∈ {"trace","dynamo"}`，其它 → `ValueError`；`dynamo` 需安装 `onnxscript`，缺失 → `ImportError` |
| 动态 batch 默认 | `None` 哨兵：`trace` 默认 `True`（历史行为），`dynamo` 默认 `False`；`dynamic_size` 默认 `False` |
| 动态尺寸 | `dynamic_batch=True` 给所有输入与输出的第 0 轴打 `batch_size`；`dynamic_size=True` 仅对秩 ≥3 的图像输入把 axis 2/3 打 `height/width`（仅 trace 后端） |
| 动态轴限制 | `dynamo` 不支持 `dynamic_axes`：任何动态轴请求 → `ValueError`（提示改用 trace 或显式关掉） |
| 命名 | `input_names` 缺省：单输入 `["input"]`、多输入 `input_0..`；`output_names` 缺省取展平默认名；显式 `output_names` 数量与展平输出数不一致 → `ValueError` |
| 返回 | `ExportResult`（`preprocess` 按 C-EXP-08 解析，`extra` 含 `backend`/`simplify`/`output_path_map`） |
| 失败恢复 | **trace 与 dynamo 两个分支都包在 `_temporary_eval()` 内**（导出前临时 eval + 记录原设备/训练状态，`finally` 恢复，异常路径同样恢复）；dynamo 后端因此不再把训练态 BN running stats / Dropout 写进 ONNX（`BUG-042` fixed@6abb074） |
| 产物 | 导出文件 + `<output>` 的 ONNX metadata（见 C-EXP-07）；`simplify=True` 在 metadata 写入后执行，失败/缺 `onnxsim` 只告警保留原图 |

#### C-EXP-07 输出展平、`output_path_map` 与 metadata

| 项 | 契约 |
|---|---|
| 展平 | 递归展开 `Tensor` / `dict` / `list` / `tuple`；叶子只能是 Tensor，否则 `TypeError` 并指出路径；无 Tensor → `ValueError` |
| 命名 | 由访问路径生成：`{"logits": t}` → `logits`；`{"boxes":[t0,t1]}` → `boxes_0/boxes_1`；嵌套 dict → `aux_cls` 形式 |
| `output_path_map` | `extra["output_path_map"] = {输出名: 人类可读访问路径}`，如 `{"boxes_0": "boxes[0]", "cls_0": "cls[0]"}`；同时写入 metadata 同名键 |
| metadata_props | `normalize_mean/std/scale`（各为 JSON 字符串，沿用旧键）；`metadata` 参数键（字符串原样，其余 `json.dumps`）；`output_path_map`；`dvisionix_export` = 完整 `result.to_dict()` 的 JSON |
| 可选依赖 | `onnx` 未安装 → 跳过 metadata 写入并告警（metadata 是增强信息，不影响导出文件） |
| 已知偏差 | 显式自定义 `output_names` 时 `output_path_map` 仍按**默认展平名**生成，二者键错位 → `BUG-046`；`dvisionix_export` 里的 `parity_max_abs_diff` 保持 `null`（校验不回写 ONNX） |

#### C-EXP-08 `preprocess` 推断

| 优先级 | 条件 | 结果 |
|---|---|---|
| 1 | 显式传入 `preprocess=PreprocessSpec(...)` | 原样使用 |
| 2 | 未传但 `task_type` 非空 | `PreprocessSpec(task_type, image_size=input_shapes[0][-2], mean/std=normalize 对应值或 ImageNet, scale=normalize.get("scale", 1/255))` |
| 3 | 两者都没有 | `None` |

若设置了 `task_type` 但第一个输入不足 2 维（非图像输入）→ `ValueError`。
`normalize` 缺省/部分缺省时按 ImageNet 与 `1/255` 填充。

#### C-EXP-09 `ONNXExporter.verify`

| 项 | 内容 |
|---|---|
| 签名 | `verify(result_or_path, rtol=1e-3, atol=1e-5, num_samples=3) -> VerifyReport` |
| 接受 | `ExportResult` 或导出文件路径；传 `ExportResult` 时把全局最大误差回填 `parity_max_abs_diff` |
| 后端 | `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`；缺 onnxruntime → 告警并返回 `VerifyReport(passed=False)`（**未通过，不是跳过**） |
| 输入 | 复用导出时的 `self.dummy_inputs`，每轮 `clone()`，共 `num_samples` 轮 |
| 比较 | 逐输出 `np.allclose(torch, onnx, rtol, atol)`；输出数量不一致 → `ValueError`（不静默 zip 截断）；形状不一致 → 该输出记失败并继续校验其它输出 |
| 汇总 | `passed` 要求全部输出/全部样本通过；`max_abs_diff` 为全局最大误差；`outputs` 为逐输出跨样本最大明细 |
| 约束 | 只回答「ONNX 与 PyTorch 在同一 dummy 输入上是否一致」，不是数据集级精度评估 |
| 已知偏差 | `num_samples=0` 时循环不执行 → `passed=True` 假通过；自定义 `output_names` 与 `output_path_map` 错位 → `BUG-046` |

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
| 参数 | `--config`（必填）/ `--checkpoint`（必填）/ `--output`（必填）/ `--format`（默认 `onnx`，无 choices）/ `--dynamic-batch`（store_true）/ `--opset`（默认 17）/ `--verify`（store_true）/ `--trusted`（store_true）/ `--device`（默认 `cpu`）/ `--cfg-options`（`nargs="*"`，`key=value`） |
| 流程 | 读配置（+`--cfg-options` 覆盖）→ 校验 `model` 段（缺失 → `ConfigError`）→ `build_model` → 载入 checkpoint（`trusted` 控制 `weights_only`；失败 → `CheckpointError`）→ 从配置推导输入形状与归一化（`model.in_channels` 默认 3、`data.image_size` 默认 32、`data.mean/std` 默认 ImageNet、`scale=1/255`）→ `build_exporter(--format, model, input_shape, device, task_type, normalize)` → `export(output, dynamic_batch, opset_version)` |
| sidecar | 固定 `<output>.json`（如 `model.onnx.json`）；**先 verify 后落盘**，使 `parity_max_abs_diff` 已回填（不 verify 时为 `null`） |
| 产物 | 模型文件 + sidecar；stdout 打印导出摘要与（`--verify` 时）逐输出一致性明细 |
| 退出码 | 成功 `0`；`--verify` 不通过 → `sys.exit(1)`（ONNX 与 sidecar 仍已写出）；其它未捕获异常（`ConfigError`/`CheckpointError`/`ValueError`/`NotImplementedError`）→ traceback 且退出码 `1`；argparse 错误 `2` |
| 约束 | CLI 不暴露 `--backend` / `--simplify` / `--input-names` / `--output-names` / `--dynamic-size`；固定构造单个图像输入，多输入/自定义 dummy 需 Python API |
| 已知偏差 | `preprocess.mean/std` 取自 `data.mean/std`，而训练实际消费的可能是另一套配置 → `BUG-045`；`--format tensorrt` 可构建但导出阶段抛 `NotImplementedError`（退出码 1） |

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

## 4. 错误、降级与可选依赖

- 领域异常：未注册格式 → `ConfigError`；CLI 载 checkpoint 失败 → `CheckpointError`；
  其余参数/结构错误多为 `ValueError`/`TypeError`/`ImportError`（`ExportError` 定义未使用
  → `BUG-053`）。
- 可选依赖（均惰性导入）：`onnx`（写 metadata，缺失告警跳过）、`onnxruntime`（verify，
  缺失返回 `passed=False`）、`onnxsim`（simplify，缺失告警跳过）、`onnxscript`（dynamo 后端，
  缺失 `ImportError`）、`torch.onnx`（PyTorch 自带）。
- 降级：`simplify` 失败保留原图；metadata 写入失败不影响导出文件；导出失败可能已产生
  半成品文件（无原子写/清理承诺）。
- 已修复（v2.1 P1 批次 `ADR-0013`）：`BUG-042`（dynamo 导出切 eval，训练态 BN/Dropout
  不再写入 ONNX）不再列为待修；`BUG-010`（`export_best_onnx` 多 rank 竞争写 ONNX 与
  sidecar）已修复（fixed@5c3b316）：训练结束自动导出改为 rank0-only，单进程行为不变，
  DDP 产物唯一且可加载。
- 已知偏差（仍 open）：`BUG-045`（sidecar `preprocess` 来源：`data.mean/std` 与训练实际
  消费的归一化可能不一致）、`BUG-046`（`verify(num_samples=0)` 假通过 / 自定义
  `output_names` 时 `output_path_map` 错位）。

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
- v2.1 P1 批次（`ADR-0013`，已随 v2.0.2 发布）：`--backend dynamo` / `ONNXExporter.export(backend="dynamo")`
  在临时 eval 内执行（异常路径也恢复调用方模型状态），ONNX 中 BN/Dropout 为推理态
  （`BUG-042` fixed@6abb074）。修复前用 dynamo 导出的模型若含 BN/Dropout，其数值不可信，
  升级后应重新导出；trace 后端行为不变。

## 6. 与 inventory 的一致性

- `dvisionix.export.__init__` 公开导出：`ONNXExporter` / `BaseExporter` / `ExportResult` /
  `VerifyReport` / `EXPORTERS` / `build_exporter` / `TensorRTExporter`。
- `EXPORTERS` 注册键：`onnx` / `tensorrt`（数量以 inventory 为准）；`EXPORTERS` 不在
  `dvisionix` 根包导出。
- metadata 键 `normalize_mean/std/scale`、`output_path_map`、`dvisionix_export` 属产物契约，
  与 `docs/domain/artifact-contract.md`（`DR-ART-07`）交叉登记。
- 未覆盖：`tools/train.py` 的 `export_best_onnx`（best-effort 自动导出）行为属训练入口，
  见 `09-tools-cli.md`。
