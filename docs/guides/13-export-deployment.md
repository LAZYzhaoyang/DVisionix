# 导出与部署（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改导出接口（`BaseExporter`/`EXPORTERS`/`ExportResult`/`VerifyReport`）、`tools/export.py` 参数/产物/退出码、sidecar 或 ONNX metadata 格式、后端与校验语义、部署能力边界时（改 `dvisionix/export/**`、`tools/export.py`、`tools/train.py::export_best_onnx` 必须同步本页）
> 相关: [contracts/08-export.md](../contracts/08-export.md)（C-EXP-01–C-EXP-12）、[contracts/07-inference.md](../contracts/07-inference.md)（`PreprocessSpec`）、[decisions/0008-export-system-and-return-types.md](../decisions/0008-export-system-and-return-types.md)、[domain/artifact-contract.md](../domain/artifact-contract.md)、BUG-042、BUG-045、BUG-046、BUG-053、LIM-003、LIM-004、LIM-012、LIM-017、LIM-018、LIM-020、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)

本页讲 ONNX 导出、一致性校验与**当前真实的部署边界**。请先读一句话结论：**导出的是 `forward` 的原始输出，不含 decode/NMS/阈值；本项目不提供 ONNX/TensorRT 运行时推理、量化与 FP16**（LIM-004、LIM-012、LIM-018）。部署端要自己实现后处理。

## 1. 你能做什么

| 能力 | 入口 | 说明 |
|---|---|---|
| ONNX 导出（trace 默认 / dynamo 可选） | `tools/export.py` / `ONNXExporter.export` | 嵌套输出递归展平、动态 batch、动态 H/W（trace） |
| ONNX Runtime 数值一致性校验 | `--verify` / `ONNXExporter.verify` | 同一 dummy 输入上 ONNX 与 PyTorch 逐输出比对 |
| 导出元数据 sidecar | 固定 `<output>.json`；metadata_props | 输入输出名/形状/opset/动态轴/`preprocess`/一致性误差 |
| 训练结束自动导出 | `training.export_best_onnx: true` | 产出 `best.onnx` + `best.onnx.json` |
| 注册新导出格式 | `@EXPORTERS.register(name=...)` + `BaseExporter` | 扩展点；当前只有 `onnx` 可用、`tensorrt` 为占位 |

**不适用**：TensorRT 引擎构建/校准/序列化（LIM-003）；ONNX/TensorRT 运行时推理（LIM-004）；INT8/FP16 量化（LIM-018）；端到端批处理与吞吐（LIM-017）；把 decode/NMS 导进图里（LIM-012，导出只导 `forward`）。

> **S1-R 检索向量导出（R1）**：`task_type: retrieval` + 配置 `export: {entry: embed}` 可由本入口导出唯一输出 `embedding`（输入 `image`），不含训练 head/类别分数/阈值/索引；sidecar 保留原结构并在 `preprocess.extra`/`extra` 追加完整预处理描述/指纹、特征空间和实际权重 provenance。仅内置受信 retrieval 计划可执行；外部插件拒绝路径与旧任务导出不变；完整 Trainer checkpoint 仍需 `--trusted`。详见 [16-retrieval.md](16-retrieval.md) 与 [10-retrieval.md](../contracts/10-retrieval.md)。

## 2. 前置条件

- 项目 conda 环境；ONNX 导出与校验需 `onnx` + `onnxruntime`（`pip install -e .[export]`，或 `.[full]`）。
- `dynamo` 后端额外需要 **手动** `pip install onnxscript`（未进 extras，LIM-020）；`simplify=True` 需要手动 `pip install onnxsim`。
- **checkpoint**：`tools/export.py` 用 `torch.load(weights_only=not trusted)`；完整 Trainer checkpoint（`best.pt`/`last.pt`）**必须 `--trusted`**，纯 state_dict 可不加（DR-ART-08）。配置/训练产物里的完整 checkpoint 自 v2.0.2 起是 **schema v2**（新增 `history`/`history_epochs`）：导出侧只读取 `model_state_dict`，不受影响；外部工具/旧加载器自行解析 checkpoint 时请按 `schema_version` 升级（v1 旧文件仍可被 Trainer 读取，历史视为空）。
- `--config` 必须与训练一致（模型结构 / `num_classes` / 输入通道）；导出只读 `model` / `data.image_size` / `data.mean` / `data.std` / `task_type`，**不构建数据集**，`data.spec` 占位路径不影响导出。默认/演示配置已改用内置 MobileNetV3 / MiT / YOLO（检测显式 `yolo_detection`），导出按同一配置构建模型；`model.in_channels` 缺省仍按 3 处理（非 3 通道模型请显式提供）。
- **sidecar 预处理与训练/推理同源（P2 起，`BUG-045` fixed）**：`data.mean/std` 现在是训练实际消费的归一化（此前训练预设固定 ImageNet、只有 sidecar 读配置）；导出 `resolve_export_spec`、训练 `build_transforms`、推理 `resolve_preprocess_spec_from_config` 都走同一 `resolve_normalization`。未配置回退 ImageNet；非法 `mean/std` 构建期 `ConfigError`。**旧 checkpoint 不记录归一化**：隔离加载时（没有原配置）只能回退 ImageNet——需显式提供 `data.mean/std`（`TD-046`）；历史自定义 mean/std 实验结论不可比。
- 预处理规格的语义见 [12-inference.md](12-inference.md)（`PreprocessSpec` 是 sidecar 的 `preprocess` 字段）。

## 3. 快速步骤

```bash
PY=/data/lzy/Env/condaEnvs/dvisionix/bin/python

# 先有一个 checkpoint（合成数据，秒级；真实数据换成自己的配置与 work_dir）
$PY tools/train.py --config configs/classification/demo_synthetic.yaml \
  --work-dir /tmp/dvx_export_demo --force
CKPT=$(find /tmp/dvx_export_demo -path '*/checkpoints/best.pt' | head -1)

# 导出 + 一致性校验
$PY tools/export.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint "$CKPT" --output /tmp/exports/cls.onnx --verify --trusted
# 产物：/tmp/exports/cls.onnx 与 sidecar /tmp/exports/cls.onnx.json
```

三任务真实数据模板（把路径换成训练产出的 checkpoint）：

```bash
$PY tools/export.py --config configs/examples/dvx_classification.yaml \
  --checkpoint /path/to/cls/best.pt --output exports/cls.onnx --verify --trusted
$PY tools/export.py --config configs/examples/dvx_detection.yaml \
  --checkpoint /path/to/det/best.pt --output exports/det.onnx --verify --trusted
$PY tools/export.py --config configs/examples/dvx_segmentation.yaml \
  --checkpoint /path/to/seg/best.pt --output exports/seg.onnx --verify --trusted
```

## 4. 完整参数 / 配置

### 4.1 CLI 参数（`tools/export.py`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | YAML；缺少 `model` 段 → `ConfigError` |
| `--checkpoint` | 必填 | `.pt`/`.pth`；加载失败/结构不匹配 → `CheckpointError` |
| `--output` | 必填 | 输出模型路径（如 `model.onnx`）；父目录自动创建 |
| `--format` | `onnx` | 注册名，无 choices；未注册 → `ConfigError`（列出已注册格式）；`tensorrt` 可构建但导出抛 `NotImplementedError` |
| `--dynamic-batch` | 关闭（静态 batch） | 标记输入/输出第 0 轴为 `batch_size` |
| `--opset` | `17` | ONNX opset 版本 |
| `--verify` | 关闭 | 导出后用 onnxruntime 与 PyTorch 逐输出比对；不一致退出码 1 |
| `--trusted` | 关闭 | `torch.load(weights_only=False)`，只对来源可信文件使用 |
| `--device` | `cpu` | 导出设备（`cpu`/`cuda`） |
| `--cfg-options` | 空 | 覆盖配置（如 `data.image_size=384`）；`nargs="*"`，建议放命令末尾 |

CLI **没有**暴露 `--backend` / `--simplify` / `--input-names` / `--output-names` / `--dynamic-size`；多输入/自定义输入、输出命名、metadata、dynamo 等请用 Python API。CLI 固定构造**单个图像输入**。

### 4.2 sidecar 命名与退出码

- sidecar 固定为 `f"{--output}.json"`：`--output exports/cls.onnx` → `exports/cls.onnx.json`（即字面意义上「输出路径 + `.json`」，不是换扩展名）。
- 流程：导出 → （`--verify` 时）校验 → **再落盘 sidecar**，因此带 `--verify` 时 `parity_max_abs_diff` 已回填，不带时为 `null`。
- 退出码：成功（含 `--verify` 通过）→ `0`；`--verify` 未通过 → **模型与 sidecar 仍已写出**，以 `sys.exit(1)` 结束；其它未捕获异常（`ConfigError`/`CheckpointError`/`ExportError`/`ValueError`/`NotImplementedError`…）→ traceback + `1`；argparse 参数错误 → `2`。**导出/校验的运行期失败统一为 `ExportError`**（P2 起，`BUG-053` fixed；例如 ONNX 写盘/加载失败、onnxruntime 推理异常、PyTorch 与 ONNX 输出数量不一致、sidecar 读写失败），`ExportError` 同时继承 `DVisionixError` 与 `RuntimeError`，旧的 `except RuntimeError` 仍兼容。

### 4.3 导出体系对象（`dvisionix.export`）

| 对象 | 契约 |
|---|---|
| `EXPORTERS` / `build_exporter(format, model, **kwargs)` | 注册表按名构建；未注册格式抛 `ConfigError` 并列出全部格式（C-EXP-01） |
| `BaseExporter` | `format` 类属性；`export(output_path, **kwargs) -> ExportResult` 抽象；`verify(result_or_path)` 默认抛 `NotImplementedError`（C-EXP-02） |
| `ExportResult` | `path`/`format`/`input_names`/`input_shapes`/`output_names`/`opset`/`dynamic_axes`/`preprocess`/`parity_max_abs_diff`/`extra`；实现 `__str__`/`__fspath__`（可当路径用）、`to_dict`/`from_dict`/`save`/`load`（C-EXP-03）；`save`/`load` 失败抛 `ExportError`（P2 起，`BUG-053` fixed） |
| `VerifyReport` | `passed`/`max_abs_diff`/`outputs`；`__bool__ == passed`；**无** `from_dict`/`save`/`load`（C-EXP-04） |

`export()` 返回 `ExportResult`（不再是 `str`）、`verify()` 返回 `VerifyReport`（不再是 `bool`）；旧用法用 `str(result)` / `bool(report)` 适配（ADR-0008、C-EXP-12）。

**异常族（P2 起，`BUG-053` fixed）**：未注册导出格式 / 注册表未命中抛 `ConfigError`/`RegistryError`；导出、ONNX 写盘、`verify` 运行期失败、sidecar 读写失败统一抛 `ExportError`（可 `except DVisionixError` 或 `except RuntimeError` 捕获）。`verify` 的**数值不一致**不是异常，而是返回 `VerifyReport(passed=False)`；`num_samples` 非法抛 `ValueError`。

### 4.4 Python API

单输入 / 多输入 / 自定义 dummy 输入：

```python
import torch
from dvisionix.export import ONNXExporter

# 单输入：input_shape 不含 batch 维；单输入默认名 "input"
exporter = ONNXExporter(model, input_shape=(3, 224, 224))
result = exporter.export("cls.onnx")

# 多输入：默认输入名 input_0 / input_1 ...
exporter = ONNXExporter(model, input_shapes=[(3, 224, 224), (8,)])
exporter.export("multi.onnx", input_names=["image", "feature"])

# 直接给 dummy 张量
exporter = ONNXExporter(model, dummy_inputs=(torch.randn(2, 8), torch.randn(2, 4)))
exporter.export("custom.onnx", dynamic_batch=False)
```

嵌套输出（递归展平，名字由访问路径生成）：

```python
# {"logits": t, "feat": t2}                      -> ["logits", "feat"]
# {"boxes": [t0, t1], "aux": {"cls": t2}}        -> ["boxes_0", "boxes_1", "aux_cls"]
#    output_path_map = {"boxes_0": "boxes[0]", ..., "aux_cls": "aux.cls"}
# 显式 output_names=["b0", "b1", "aux"] 时：
#    output_names = ["b0", "b1", "aux"]；output_path_map = {"b0": "boxes[0]", "b1": "boxes[1]", "aux": "aux.cls"}
```

- 叶子只能是 `Tensor`；`dict`/`list`/`tuple` 可任意嵌套，其它类型抛 `TypeError` 并指出路径；显式 `output_names` 数量与展平输出数不一致抛 `ValueError`（C-EXP-06）。
- **`output_path_map` 的键是最终输出名（P2 起，`BUG-046` fixed）**：自定义 `output_names` 时键改用最终名（值是原始输出路径）；默认输出名时行为不变。下游若按旧默认键读取自定义命名的 `output_path_map`/metadata 需迁移；`verify` 也按最终输出名/数量比对。
- 动态维度：`dynamic_batch=True`（所有输入/输出第 0 轴）、`dynamic_size=True`（仅 trace，把秩 ≥3 图像输入的 H/W 标为动态）；`None` 哨兵表示按后端取默认（trace：`True`/`False`，dynamo：`False`/`False`）。
- `simplify=True` 在写 metadata 之后执行，缺 `onnxsim` 或简化失败只告警并保留原图。
- `metadata={...}` 追加到 ONNX `metadata_props`（字符串原样，非字符串 `json.dumps`）。
- `preprocess` 推断优先级（C-EXP-08）：① 显式传 `PreprocessSpec`；② 未传但 `task_type` 非空 → 按 `input_shapes[0][-2]` 为 `image_size`、`normalize` 的 mean/std/scale（缺省 ImageNet + `1/255`）推断；③ 都没有 → `None`。

### 4.5 trace vs dynamo

```python
result = exporter.export("m.onnx", backend="trace", dynamic_batch=True)   # 默认后端
result = exporter.export("m.onnx", backend="dynamo")                      # 需 onnxscript
```

| 选项 | trace（默认） | dynamo |
|---|---|---|
| 额外依赖 | 无（PyTorch 自带 `torch.onnx`） | `pip install onnxscript`（未进 extras，缺失 `ImportError`，LIM-020） |
| 动态维度 | `dynamic_axes`（`dynamic_batch`/`dynamic_size`） | **不支持** `dynamic_axes`；显式要求动态维度 → `ValueError` |
| `dynamic_batch` 默认 | `True` | `False` |
| eval 状态 | `_temporary_eval()` 包裹（导出/校验后恢复） | 同样 `_temporary_eval()` 包裹（v2.0.2 起，`BUG-042` fixed）：训练态 BN/Dropout 不再写进 ONNX，异常路径也恢复调用方模型状态 |

结论：两种后端都在 `_temporary_eval()` 内导出（BN/Dropout 为推理态，`BUG-042` fixed）；常规 CNN/检测/分割用 `trace`；含控制流或动态 shape 的自定义模型才考虑 `dynamo`，需用 PyTorch `dynamic_shapes` 另行处理（本实现未暴露该参数）。v2.2 导出契约复验（RM-v2.2-03）仍待做。

### 4.6 ORT 一致性校验语义（`verify`）

| 项 | 语义 |
|---|---|
| 签名 | `verify(result_or_path, rtol=1e-3, atol=1e-5, num_samples=3)`（C-EXP-09） |
| 输入 | 复用**导出时的 `self.dummy_inputs`**，每轮 `clone()`，共 `num_samples` 轮 |
| `num_samples` 校验 | 必须是 `>=1` 的整数（`bool`/浮点/字符串/`<1` 均抛 `ValueError`）；**P2 起不再有 `num_samples=0` 假通过**（`BUG-046` fixed，提示需至少 1 个样本） |
| 比较 | 逐输出 `np.allclose(pytorch, onnx, rtol, atol)`；输出数量不一致 → `ExportError`（P2 起）；形状不一致 → 该输出记失败并继续 |
| 汇总 | `passed` 要求全部输出/全部样本通过；`max_abs_diff` 为全局最大误差；`outputs` 为逐输出跨样本明细 |
| 缺依赖 | 缺 `onnxruntime` → 告警并返回 `VerifyReport(passed=False)`——**是未通过，不是跳过**（CLI 退出码 1） |
| 回填 | 传 `ExportResult` 时把全局误差回填 `parity_max_abs_diff`（不回写 ONNX 文件） |
| 失败异常 | 校验阶段 ONNX 加载失败、onnxruntime 推理报错、PyTorch/ONNX 输出数量不一致等运行期失败统一抛 `ExportError`（P2 起，`BUG-053` fixed）；数值不一致仍是 `passed=False` |
| 边界 | 只回答「同一 dummy 输入上 ONNX 与 PyTorch 是否一致」，**不是**数据集级精度评估 |

```python
report = exporter.verify("exports/cls.onnx", rtol=1e-3, atol=1e-5, num_samples=3)
print(report.passed, report.max_abs_diff)
for item in report.outputs:
    print(item["name"], item["shape"], item["max_abs_diff"], item["passed"])
```

### 4.7 TensorRT 占位

`EXPORTERS` 注册名 `tensorrt` 可 `build_exporter("tensorrt", ...)` 构建，但 `export()` **恒抛 `NotImplementedError`**（消息说明仅为扩展点占位），`verify()` 走默认实现同样抛错（C-EXP-10、LIM-003）。`--format tensorrt` 能通过注册表检查，但在导出阶段失败、退出码 1。需要 TensorRT 请先导出 ONNX，再用 NVIDIA 工具链在仓库外转换（本项目不做保证）。

## 5. 输出与产物

- 模型文件（`--output`）+ sidecar `<output>.json`。sidecar 是 `ExportResult` 的 JSON（`indent=2, ensure_ascii=False`），示例字段：

```json
{
  "path": "exports/cls.onnx", "format": "onnx",
  "input_names": ["input"], "input_shapes": [[1, 3, 224, 224]],
  "output_names": ["output"], "opset": 17,
  "dynamic_axes": {"input": {"0": "batch_size"}, "output": {"0": "batch_size"}},
  "preprocess": {"task_type": "classification", "image_size": 224,
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                 "scale": 0.00392156862745098},
  "parity_max_abs_diff": null,
  "extra": {"backend": "trace", "simplify": false, "output_path_map": {"output": "output"}}
}
```

> 上例为 CLI `--dynamic-batch` 场景；静态导出时 `dynamic_axes` 为 `null`。`parity_max_abs_diff` 为 `null` 表示未做 `--verify`，做了校验会回填为实际全局最大误差。`preprocess.mean/std` 在上例为 ImageNet 默认值；配置了自定义 `data.mean/std` 时为解析后的值（与训练实际归一化一致，`BUG-045` fixed）。`extra.output_path_map` 在显式 `output_names` 时以最终输出名为键（`BUG-046` fixed）。**导出 sidecar 无 `schema_version` 字段**（其字段由 `ExportResult` 定义）；带 `schema_version: 1` 的是推理的 Results JSON（`BUG-047`）。

- ONNX `metadata_props`：`dvisionix_export`（完整 `ExportResult.to_dict()` JSON）、`normalize_mean`/`normalize_std`/`normalize_scale`（JSON 字符串）、`output_path_map`、以及 `metadata` 参数键。`dvisionix_export` 里的 `parity_max_abs_diff` 通常为 `null`（校验不回写文件）。
- **训练结束自动导出**（`training.export_best_onnx: true`，`tools/train.py::export_best_onnx`）：读取 `checkpoints/best.pt` → 固定用 `onnx` 导出为 `<work_dir>/best.onnx` + `<work_dir>/best.onnx.json`；`dynamic_batch=True`、**不做 verify**（sidecar 的 `parity_max_abs_diff` 为 `null`）、失败只告警不影响训练。**DDP 下仅 rank0 执行导出**（`BUG-010` 已修复），非 rank0 记录 info 后跳过，产物唯一、不会互相截断。
- 产物布局与「产物缺失原因」速查见 [domain/artifact-contract.md](../domain/artifact-contract.md)（DR-ART-07）。

## 6. 部署现状与已知限制（务必先读）

**当前只能导出「raw forward」**：检测模型的输出是多尺度原始预测张量（如 `cls_0..3`/`reg_0..3`），**decode/NMS/阈值筛选不在图内**，必须由部署端按模型家族自行实现（LIM-012）；分类/分割的 forward 输出也需部署端自行做 softmax/argmax。`--verify` 通过只证明数值一致，**不代表模型效果**。

| 限制 | 现状 / 影响 | 关联 |
|---|---|---|
| TensorRT 未实现 | 只有扩展点占位，`export()` 抛 `NotImplementedError`；无引擎构建/校准/序列化 | LIM-003、C-EXP-10 |
| ONNX/TensorRT 运行时推理缺失 | 仓库内只有 PyTorch 前向；要推理请自行用 onnxruntime/TensorRT 加载导出文件 | LIM-004 |
| 无量化 / FP16 | 只导出 float32 图；无 INT8/FP16、无校准流程 | LIM-018 |
| 无批处理/吞吐能力 | 单图导出/校验；批量吞吐基准与优化未实现 | LIM-017 |
| dynamo 依赖与动态轴 | 需手动装 `onnxscript`（未进 extras）；不支持 `dynamic_axes` | LIM-020、C-EXP-06 |
| ~~sidecar 预处理与训练不一致~~ | ✅ P2 已修（`BUG-045` fixed）：`data.mean/std` 贯通训练/导出 sidecar/推理；未配置回退 ImageNet。旧 checkpoint 不记录归一化，隔离加载需显式提供 `data.mean/std`（`TD-046`） | BUG-045、TD-046、DR-BOX-08 |
| ~~verify 假通过 / 映射错位~~ | ✅ P2 已修（`BUG-046` fixed）：`verify(num_samples<1)` 抛 `ValueError`；自定义 `output_names` 时 `output_path_map`/verify 用最终输出名（下游按旧键读取需迁移） | BUG-046 |
| 错误类型与退出码 | P2 起导出/verify 运行期失败为 `ExportError`（`BUG-053` fixed）；CLI 仍未统一捕获，异常以 traceback + 退出码 1 结束（`TD-049`） | BUG-053、TD-049 |
| sidecar 命名易误读 | 固定 `<output>.json`；`--output a.onnx` 得到 `a.onnx.json` | C-EXP-11 |
| 只有单图像输入 CLI | 多输入/自定义 dummy/输出命名需 Python API | C-EXP-11 |
| 多任务/SimCLR 导出未验证 | 路由模型只需整批图像即可 forward，但缺少端到端验收；多任务推理也缺失 | LIM-002 |
| 失败可能留半成品 | 无原子写/清理承诺；`--verify` 失败时文件仍写出 | C-EXP-11 |
| 工具覆盖缺口 | `benchmark` 零测试、`tools/` 不在覆盖率门禁（`BUG-073` open）；导出 CLI 的异常统一捕获未覆盖（`TD-049`） | BUG-073 |

## 7. 相关文档

- [contracts/08-export.md](../contracts/08-export.md)：导出体系完整 API、metadata/sidecar 与 CLI 契约（C-EXP-01–C-EXP-12）
- [contracts/07-inference.md](../contracts/07-inference.md)：`PreprocessSpec`/`PreprocessMeta`（sidecar `preprocess` 的语义）
- [decisions/0008-export-system-and-return-types.md](../decisions/0008-export-system-and-return-types.md)：导出体系与返回类型变更；[domain/artifact-contract.md](../domain/artifact-contract.md)（DR-ART-07）
- [12-inference.md](12-inference.md)（PyTorch 推理链路）、[15-troubleshooting.md](15-troubleshooting.md)
- [todo/unimplemented.md](../todo/unimplemented.md)、[todo/bugs.md](../todo/bugs.md)
