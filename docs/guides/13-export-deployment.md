# 导出与部署（用户指南）

> 状态: 生效（§7 S2 独立运行端/模型包已随 v2.1.0 本地发布（2027-01-01）：切片 1 分类/检索已实现并自测、补充审查 task-61 PASS（仅切片 1）；切片 2 检测/分割/多任务实现与执行者自测已交付（运行端 351 passed、构包器 192 passed + 主打包 7 passed），task-65 NEEDS_CHANGES → task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））
> 受众: user
> 更新触发: 修改导出接口（`BaseExporter`/`EXPORTERS`/`ExportResult`/`VerifyReport`）、`tools/export.py` 参数/产物/退出码、sidecar 或 ONNX metadata 格式、后端与校验语义、部署能力边界时（改 `dvisionix/export/**`、`tools/export.py`、`tools/train.py::export_best_onnx` 必须同步本页）
> 相关: [contracts/08-export.md](../contracts/08-export.md)（C-EXP-01–C-EXP-12）、[contracts/07-inference.md](../contracts/07-inference.md)（`PreprocessSpec`）、[decisions/0008-export-system-and-return-types.md](../decisions/0008-export-system-and-return-types.md)、[domain/artifact-contract.md](../domain/artifact-contract.md)、BUG-042、BUG-045、BUG-046、BUG-053、LIM-003、LIM-004、LIM-012、LIM-017、LIM-018、LIM-020、LIM-024、[contracts/11-model-package-runtime.md](../contracts/11-model-package-runtime.md)、[decisions/0021-model-package-runtime.md](../decisions/0021-model-package-runtime.md)、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)

本页讲 ONNX 导出、一致性校验与**当前真实的部署边界**。请先读一句话结论：**导出的是 `forward` 的原始输出，不含 decode/NMS/阈值；主包不提供 ONNX/TensorRT 运行时推理、量化与 FP16**（LIM-004、LIM-012、LIM-018）；**S2 另提供独立 `dvx-runtime` + 只读模型包 v1（本机 Linux x86-64 / Python 3.11 / ORT CPU FP32），五类（分类/检测/分割/多任务/检索）已实现并交付执行者自测（运行端 351 passed、构包器 192 passed + 主打包 7 passed（构包链测试用 stub verify）），真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵 78/78 + 14/14；未验证项见报告）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置），已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）、不进入主包依赖**（见 §7、LIM-024）。部署端要自己实现后处理；旧路径行为不变。

## 1. 你能做什么

| 能力 | 入口 | 说明 |
|---|---|---|
| ONNX 导出（trace 默认 / dynamo 可选） | `tools/export.py` / `ONNXExporter.export` | 嵌套输出递归展平、动态 batch、动态 H/W（trace） |
| ONNX Runtime 数值一致性校验 | `--verify` / `ONNXExporter.verify` | 同一 dummy 输入上 ONNX 与 PyTorch 逐输出比对 |
| 导出元数据 sidecar | 固定 `<output>.json`；metadata_props | 输入输出名/形状/opset/动态轴/`preprocess`/一致性误差 |
| 训练结束自动导出 | `training.export_best_onnx: true` | 产出 `best.onnx` + `best.onnx.json` |
| 注册新导出格式 | `@EXPORTERS.register(name=...)` + `BaseExporter` | 扩展点；当前只有 `onnx` 可用、`tensorrt` 为占位 |

**不适用（主包）**：TensorRT 引擎构建/校准/序列化（LIM-003）；主包 ONNX/TensorRT 运行时推理（LIM-004；独立 `dvx-runtime` 见 §7，五类已实现；获批范围最终独立验收 PASS（task-71））；INT8/FP16 量化（LIM-018）；端到端批处理与吞吐（LIM-017）；把 decode/NMS 导进图里（LIM-012，导出只导 `forward`）。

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
| 主包无 ONNX/TensorRT 运行时推理 | 主包只有 PyTorch 前向；要推理请自行用 onnxruntime/TensorRT 加载导出文件；S2 独立 `dvx-runtime` 五类已实现（执行者自测；真实五类干净环境 task-59 已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围）），已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）、不进入主包依赖 | LIM-004、LIM-024 |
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

## 7. S2 独立运行端与只读模型包 v1（五类实现与集成证据已交付；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））

> **状态（2027-01-01 更新）**：S2 契约 **v2 已批准**（模型包/结果 schema v1）；**切片 1（分类/检索）已实现并自测，切片 1 补充审查 task-61 PASS（仅切片 1，不替代最终验收）；切片 2（检测/分割/多任务）实现与执行者自测已交付（运行端 351 passed（task-68 后；历史 330/343）；构包器 192 passed（task-67 后；历史 142）+ 主打包 7 passed，构包链测试用 stub verify），切片 2 提前独立审查 task-65 NEEDS_CHANGES（1 P1 + 3 P3）→ task-66/67/68 修复 → task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 由 task-70 修复；独立 PT 参考 task-63 已完成校验（校验 passed、11 边界用例 passed；旧 PT 一处 FP32 同分顺序差异按契约记录）；真实五类干净环境 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14、性能仅观测；未验证项见报告）；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**。本节说明已批准契约与当前五类可用闭环；完整语义见 [11-model-package-runtime.md](../contracts/11-model-package-runtime.md)，决策/边界见 [ADR-0021](../decisions/0021-model-package-runtime.md)。

**是什么**：独立 `dvx-runtime` wheel（导入 `dvx_runtime`；Linux x86-64 / CPython 3.11 / ORT CPU FP32）消费只读模型包 v1（`manifest.json`、`checksums.json`、`graphs/model.onnx`、按需 `resources/classes.json`、`verification/`），提供 `load/describe/run/predict/close` 与 `python -m dvx_runtime describe|verify|predict`；结果 schema `dvx_prediction`/`dvx_verification` v1，**不是旧 `Results`**，不替换旧导出/sidecar/infer/检索。运行端只用标准库、NumPy、`opencv-python-headless==5.0.0.93`、`onnxruntime` CPU；不导入 torch/torchvision/dvisionix/onnx/Pillow，不安装两个 OpenCV 发行物（GUI 版被拒绝）。

**当前可用性（2027-01-01 更新；执行者自测 + task-65/66/67/68/69 修复闭环 + task-59 五类干净环境证据 + task-71 最终独立验收 PASS（获批范围））**：

| 任务 | 状态 | 说明 |
|---|---|---|
| `classification` | 已实现、执行者自测 + 补充审查 PASS + task-59 干净环境证据 | 构包 → 移位 → 干净无 torch venv `describe`/`verify`/`predict`（task-59 真实包 PT↔ORT 7/7 覆盖） |
| `retrieval` | 已实现、执行者自测 + 补充审查 PASS + task-59 干净环境证据 | 入口 `embed`；只输出向量与 `feature_space`，排序在验收端核对（task-59：范数/余弦/Top-3 通过） |
| `detection`、`segmentation`、`multi_task_classification` | 已实现、执行者自测 + task-59 干净环境证据 | 检测 `yolo_ltrb_nms`、分割 `semantic_argmax_nearest`、多任务 `routed_softmax_topk`；task-66 修复符号输出维（segmentation load/verify/predict 真实包通过）、task-67 阈值结构化 `BuildError`、task-68 YOLO 测试补强；运行端 351 passed、构包器 192 + 主打包 7 passed（构包链测试用 stub verify）；task-59 七包（含空检测/显式阈值）PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14；**未验证项见 task-59 报告与 task-71 报告；获批范围已最终独立验收 PASS（task-71）** |

**构包（源码侧；需要干净运行端绑定）**：

```bash
# 干净运行端 venv 已装同版本 dvx-runtime（锁见 runtime/python/locks/linux-x86_64-cp311.txt）
export DVX_RUNTIME_PYTHON=/path/to/clean-venv/bin/python   # 唯一绑定的干净解释器；缺失/不干净即拒绝，不跳过 verify

# 分类：--classes 必填（UTF-8 JSON，{"classes": [...]}，非空/不重名/长度=C）
python tools/build_model_package.py --config <cfg> --checkpoint <pt> --output <new-dir> --classes <classes.json>
# 检索：禁传 --classes；配置须 export.entry: embed
python tools/build_model_package.py --config <cfg> --checkpoint <pt> --output <new-dir>

# 完整 Trainer checkpoint 才加 --trusted（仅表示反序列化信任，不授予分发权）；默认只接受纯权重 state_dict
```

- 构包器只消费权重、不训练/不下载/不导入插件；前四类 `--classes` 必填、检索禁传；五类路线自切片 2 起全部放行（检测/分割/多任务 `--classes` 分别为单表/单表/`heads` 有序头表；仍拒绝非代表变体）；输出必须是不存在的新目录（拒绝覆盖、失败不遗留可误用包）；成功 stdout 恰一行 JSON（`verified=true`），失败 stdout 为空、诊断走 stderr；退出码成功 0、参数 2、构包/校验/发布失败 1；`_run_runtime_verify` 对 `None`/不完整结果 fail-closed。图均显式 `input_names=["image"]`、opset 17、trace、动态 batch、raw forward；检索 `export.entry: embed`。

**运行（干净 venv；无 torch/训练库）**：

```bash
python -m dvx_runtime describe <package-dir>     # 完整 manifest JSON（不加包装）
python -m dvx_runtime verify <package-dir>       # 逐条黄金样例；全部通过才 passed=true
python -m dvx_runtime predict <package-dir> <img...> --batch-size 4 [--tasks ...] [--output out.json]
```

- 退出码：成功 0；包/依赖/执行/校验/路由/文件操作失败 1；用法/参数错误 2。失败 stdout 为空、诊断仅 stderr。`--output` 原子且不覆盖（父目录须已存在）；`--tasks` 仅多任务、每图恰一个头名、按整个请求对位；`--batch-size` 限整数 1–4。
- 结果字段/阈值/并列/空结果/五类路线与稳定次键见契约 `C-DVXR-04`/`C-DVXR-05`；运行端只做已声明预处理与图外解码，不暗改阈值/不重排/不补空头。模型包是只读数据（不解压、不联网、不执行包内代码）；摘要只做完整性与可复现绑定，**不是签名、来源信任或沙箱**。

**边界（务必）**：本机 Linux x86-64 / CPython 3.11 / CPU FP32 实测；Windows/macOS、其他架构或 3.11 补丁版本、C++、GPU/TensorRT、低精度、动态 H/W、实例/全景/提示/视频/状态、检索库管理、工业效果、性能门槛与完整 AC-07 均不承诺（性能只报告）。第三方数据/权重许可与固定 seed（7）新生成权重边界见契约 `C-S2-05`（COIL-20 无专属许可记录；COCO8/COCO8-Seg 文档 CC BY 4.0、ZIP 内 GPLv3、YAML 含 AGPL-3.0，仅本地只读、不认定再分发权；第三方数据/派生权重不入仓库/包/发布物）。**已知未验证**：最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`；task-69 仅复审 task-66/67 修复范围、未含 task-68 且未独立复核 task-59 证据为历史记录，已由 task-71 复核）；真实第三方图 PT/ORT 重算（task-59 真实图仅运行端 B=1/B=4 smoke）、运行端预处理中间张量无公开导出入口、detection tie 完整候选重放沿用 task-63、性能仅一次观测且无门槛、`writer.build_preprocess_block` 直接传入巨大 mean/std 相邻未修点与 `max_detections`/`topk_per_level`/`strides` 巨大整数既有语义、task-68 等价不可观测变体、并发/断电发布压力、完整 `tests/` 全量/覆盖率/CI（执行者证据见 `delivery-evidence/S2/`、`delivery-evidence/S2/docs/closeout/REPORT.md` 与 `delivery-evidence/S2/docs/final-sync/REPORT.md`）。**已记录的 P3 处置（lead）**：P3-1 接受（task-59 `builder.s2_package_tools_dir` 摘要含 `__pycache__/*.pyc`；不修改旧证据；工作树 S2 缓存已清理）；P3-2 接受（task-59 wheel METADATA 长描述冻结在 2026-12-31 22:04；发布/对外分发前若获授权从最终 `runtime/python` 重建 wheel 并更新哈希/证据）；P3-3 已由 task-72 时效更新关闭。**不宣称 S2 完成、完整 AC-07 或可发布（已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））。**

## 8. 相关文档

- [contracts/08-export.md](../contracts/08-export.md)：导出体系完整 API、metadata/sidecar 与 CLI 契约（C-EXP-01–C-EXP-12）
- [contracts/07-inference.md](../contracts/07-inference.md)：`PreprocessSpec`/`PreprocessMeta`（sidecar `preprocess` 的语义）
- [decisions/0008-export-system-and-return-types.md](../decisions/0008-export-system-and-return-types.md)：导出体系与返回类型变更；[domain/artifact-contract.md](../domain/artifact-contract.md)（DR-ART-07）
- [12-inference.md](12-inference.md)（PyTorch 推理链路）、[15-troubleshooting.md](15-troubleshooting.md)
- [todo/unimplemented.md](../todo/unimplemented.md)、[todo/bugs.md](../todo/bugs.md)
- S2：[11-model-package-runtime.md](../contracts/11-model-package-runtime.md)（`C-S2-*`/`C-MPKG-*`/`C-DVXR-*`/`C-BLD-*`）、[ADR-0021](../decisions/0021-model-package-runtime.md)、[status.md §3.7](../todo/status.md)、`LIM-024`
