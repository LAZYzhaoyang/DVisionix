# 快速开始（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: `tools/train.py` / `tools/infer.py` / `tools/export.py` 的入口参数、官方示例配置或产物布局变化时
> 相关: [01-installation.md](01-installation.md)、[03-configuration.md](03-configuration.md)、[05-training.md](05-training.md)、[../todo/status.md](../todo/status.md)

## 1. 你能做什么

用最短路径跑通四件事：合成数据训练 → DVX 真实数据训练 → 单图推理 / ONNX 导出 → 编程式训练。适合第一次接触项目、验证环境与链路；调参、换模型、接自定义组件不属于本页范围（见 [05-training.md](05-training.md) 与 [../contracts/](../contracts/README.md)）。

## 2. 前置条件

- 已完成 [01-installation.md](01-installation.md)：`python -c "import dvisionix"` 与 `python tools/train.py --help` 正常。
- 在**仓库根目录**执行命令；GPU 非必需（合成数据可在 CPU 跑，`device: auto` 自动选设备）。
- 60 秒 DVX 路径需要一份数据集；真实数据在仓库外只读，不能写改；没有数据时先看 [04-datasets.md](04-datasets.md)。

## 3. 快速步骤

### 3.1 30 秒：合成数据训练（分类）

```bash
python tools/train.py --config configs/classification/demo_synthetic.yaml --work-dir /tmp/dvx_smoke --force
```

- `--work-dir` 只是**工作根**，实际 run 目录是 `/tmp/dvx_smoke/<experiment_name>/<时间戳>-<配置哈希>/`（本配置的 experiment_name 为 `demo_synthetic_cls`）。
- 期望日志（节选，数值随随机性变化）：

```text
[INFO] Task: classification, model: linear_classifier
[INFO] Work dir: /tmp/dvx_smoke/demo_synthetic_cls/20261213-170051-82be4156
[INFO] Train batches: 8, Val batches: 2
[INFO] Epoch [1] summary: train_loss: 2.5802 | train_acc: 0.2422 | val_loss: 1.4255 | val_accuracy: 0.2500 | ...
[INFO] Checkpoint saved to: .../checkpoints/best.pt
[INFO] History exported to: .../history.csv
[INFO] Training finished!
```

- 期望产物：`history.csv`、`best_metrics.csv`、`checkpoints/{best,last}.pt`、`config.resolved.yaml`、`logs/`、`tb/`（完整清单见第 5 节）。
- **合成数据由 rank0 生成（P2 起，`BUG-031` fixed）**：生成/缓存目录为 `<work_dir>/.cache/synthetic/`。单进程下每张 PNG/mask 经「临时文件 + `os.replace`」原子覆盖（不再跳过已有文件）；DDP 下**仅 rank0 写 PNG/mask**，其它 rank 轮询 `work_dir` 里的 hidden 就绪/失败标记（`.synthetic_ready_*` / `.synthetic_failed_*`，指纹含 `task_type`/`num_samples`/`num_classes`/`image_size`/`split`/`max_boxes`）并校验文件齐全：就绪后继续、失败标记立即报错、默认等待超时 600s。**多 rank 必须共享同一个 `work_dir`**（torchrun 确定性目录天然满足）。

### 3.2 60 秒：DVX 数据（init → check → train；v2）

```bash
# 1) 只读扫描，生成规格草稿（不改动任何原始文件）
python tools/init_dataset.py --root /path/to/my_cls --data-type classification \
  --out /path/to/my_cls/dvx_dataset.yaml

# 2) 人工确认 classes 顺序（顺序即 label id）后体检，并预览切分
python tools/check_dataset.py --spec /path/to/my_cls/dvx_dataset.yaml --split-preview

# 3) 接训练入口（示例配置是模板，data.spec 必须覆盖）
python tools/train.py --config configs/examples/dvx_classification.yaml \
  --cfg-options data.spec=/path/to/my_cls/dvx_dataset.yaml \
  --work-dir /tmp/dvx_cls --force
```

- **`configs/examples/*.yaml` 的 `data.spec` 是占位路径**（如 `./data/cls/dvx_dataset.yaml`），不改就报 spec 不存在；用 `--cfg-options data.spec=<绝对路径>` 最稳。
- 检测 / 分割 / 多任务换 `configs/examples/dvx_{detection,segmentation,multi_task}.yaml`；单任务的 `model.num_classes` 必须与 spec 类别数一致（多任务由 `model.heads` 自带）。
- 生成草稿默认是 **v2**；`project/data/` 四套 spec 仍是 v1，切换后不能直接用于 v2 训练/体检（只读保留，需按 v2 重写）。四类公开入口链路由 `tests/test_training/test_dvx_config_smoke.py` 的确定性样例验证；真实数据结论仍需先看 04-datasets 的方法学警示。
- 字段、切分与四套真实数据见 [04-datasets.md](04-datasets.md)。

### 3.3 单图推理

```bash
python tools/infer.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint /tmp/dvx_smoke/<run>/checkpoints/best.pt \
  --input /path/to/one.png --output /tmp/infer_out --trusted --save-vis
```

- 每图输出 `<stem>.json`（分类为 `probs`/`topk`；带 `schema_version: 1`），`--save-vis` 另写 `<stem>_vis.jpg`。
- **目录输入会镜像相对目录（P2 起，`BUG-047` fixed）**：`--input ./samples` 下 `a/x.png` → `--output <dir>/a/x.json`；同一相对目录+stem 冲突（如 `a/x.jpg` 与 `a/x.png`）写盘前报 `ConfigError`；单文件或单层目录仍写 `<stem>.json`（旧布局）。
- 阈值/后处理优先级：**CLI（`--score-threshold` / `--iou-threshold` / `--mask-threshold` / `--max-detections`）> 配置 `task.*` > 预测器默认**，详见 [12-inference.md](12-inference.md)。
- **完整 Trainer checkpoint 必须加 `--trusted`**：`best.pt` 含优化器/RNG 等非张量状态，默认 `weights_only=True` 会加载失败；纯权重（如 `ema_last.pt`）可直接安全加载。

### 3.4 ONNX 导出 + 一致性校验

```bash
python tools/export.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint /tmp/dvx_smoke/<run>/checkpoints/best.pt \
  --output /tmp/cls.onnx --verify --trusted
```

- 产出 `/tmp/cls.onnx` 与 `/tmp/cls.onnx.json` sidecar；`--verify` 通过时打印「一致性校验: 通过，全局 max_abs_diff=...」，不通过退出码 1。
- 默认静态 batch；`--dynamic-batch` 开启动态 batch，`--opset` 改 opset（默认 17）。

### 3.5 编程式三步（Config / builder / Trainer）

```python
import numpy as np
from torch.utils.data import DataLoader
from dvisionix.config import Config
from dvisionix.data import CustomDataset
from dvisionix.data.transforms import ClassificationTransforms
from dvisionix.models import build_model
from dvisionix.training import build_task, build_trainer

rng = np.random.default_rng(0)
samples = [
    {"image": rng.integers(0, 255, (32, 32, 3), dtype=np.uint8), "label": i % 4}
    for i in range(32)
]
train_ds = CustomDataset(
    samples,
    task_type="classification",
    transforms=ClassificationTransforms(train=True, image_size=32),
)
train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

cfg = Config.from_yaml("configs/classification/demo_synthetic.yaml")  # 提供 model/training/checkpoint
model = build_model(cfg.model.to_dict())
task = build_task({"type": "ClassificationTask", "num_classes": 4})
trainer = build_trainer(cfg, task, train_loader, train_loader, work_dir="/tmp/dvx_prog")
history = trainer.fit(model)          # history["history"] 每 epoch 一行
```

- `build_trainer` 从 `cfg.training` / `cfg.checkpoint` 读取 epoch、优化器、AMP、回调等；`num_classes` 必须与数据一致。
- 也可直接 `Trainer(task=..., train_loader=..., max_epochs=...)`，但优化器/指标/回调要自己备齐，见 [../contracts/05-training.md](../contracts/05-training.md)。

## 4. 完整参数 / 配置

最小命令速查（全参数以各 CLI 的 `--help` 为准，契约见 [../contracts/09-tools-cli.md](../contracts/09-tools-cli.md)）：

| 目的 | 命令 |
|---|---|
| 合成数据训练 | `python tools/train.py --config configs/classification/demo_synthetic.yaml --work-dir /tmp/dvx_smoke --force` |
| DVX 训练（检测示例） | `python tools/train.py --config configs/examples/dvx_detection.yaml --cfg-options data.spec=/abs/dvx_dataset.yaml --work-dir /tmp/dvx_det --force` |
| 数据体检 + 切分预览 | `python tools/check_dataset.py --spec <dvx_dataset.yaml> --split-preview` |
| 单图/目录推理 | `python tools/infer.py --config <yaml> --checkpoint <best.pt> --input <img|dir> --output <dir> --trusted` |
| ONNX 导出 + 校验 | `python tools/export.py --config <yaml> --checkpoint <best.pt> --output m.onnx --verify --trusted` |

## 5. 输出与产物

训练（`<work_dir>/<experiment>/<run_id>/`）：

- `config.resolved.yaml`：本次实际生效配置，复现的唯一依据
- `history.csv`：每 epoch 一行（无 epoch 列，行序即 epoch）；`best_metrics.csv`：单行 + `best_epoch`
- `checkpoints/best.pt`（monitor 改善时）、`last.pt`（默认每 epoch）
- `logs/`（文本日志 + `events.jsonl`）、`tb/`（TensorBoard，tag 形如 `epoch/val_loss`）
- 可选：`ema_last.pt`（`training.ema.save_final: true`）、`best.onnx` + `.json`（`training.export_best_onnx: true`）

推理输出：目录输入镜像相对目录（`<相对目录>/<stem>.json` / `_vis.jpg`），单文件为 `<stem>.json`；导出输出 `<output>.onnx` + `<output>.json` sidecar（`preprocess` 来自与训练/推理同源的 `data.mean/std`）。字段级权威定义见 [artifact-contract.md](../domain/artifact-contract.md)，完整参数见 [05-training.md](05-training.md)。

## 6. 常见问题与限制

- **spec 占位路径**：`configs/examples/*.yaml` 的 `data.spec` 是占位值，不覆盖就跑不起来。
- **`--trusted` 语义**：完整 Trainer checkpoint 必须显式加；推理/导出只读权重时也可先存纯 state_dict。
- **别把 `resume` 写进 YAML**：`resume` 会进入配置哈希，导致续训被判「配置不一致」；用 `--resume auto`（见 [03-configuration.md](03-configuration.md)）。
- **多卡先读缺陷清单**：P2 已修 DDP 采样尾样本（`BUG-032`）、resume RNG 按 rank/epoch 派生（`BUG-033`）、EMA 按优化步更新（`BUG-034`）、`one_cycle` step 级与 compile 回退（`BUG-035`）、`ema_last.pt` 仅 rank0 写（`BUG-055`）；验证标量全局加权、scheduler 仅 rank0 step、检测/MaskFormer 验证可用（`BUG-001`/`BUG-002`/`BUG-003`）。**新登记待修**（open，暂缓）见 [../todo/bugs.md](../todo/bugs.md)：如 `BUG-056`（LinearEval DDP）、`BUG-057`（EMA 跨模式/DDP `validate(raw_model)`）、`BUG-064`（DDP 验证整批 gather）、`BUG-070`（空 loader）。
- **真实数据不要「跑通即验收」**：伪标签过滤（v2 `source.labelme.pred_score_min`）、group 切分（`splits.group_by`）与分割排除背景（`exclude_background`）都是已有能力但**默认关闭**；不显式配置仍会在伪标签上训练、近重复/内容重复跨 split、mIoU 含背景（见 [04-datasets.md](04-datasets.md) §4.7 与 [../todo/real-data-audit.md](../todo/real-data-audit.md)）；当前**不能宣称真实数据 baseline 可信**，治理配置与 `RM-v2.1-09` 暂缓。
- **P2 升级注意（原 v2.1 批次，已随 v2.0.3 本地发布）**：infer 递归目录输出布局、`data.return_meta` 报错、`image_size_check` 默认 `error`、v2 `PartitionManifest` 指纹/v1 退出（ADR-0018）、MaskFormer `semantic_logits` 概率口径、`one_cycle` step 级、DDP `drop_last`、RNG 派生、`ema_last.pt` 仅 rank0 等均为行为变化，迁移清单见 [15-troubleshooting.md](15-troubleshooting.md) §4.8。
- 其他限制见 [../todo/unimplemented.md](../todo/unimplemented.md)。

## 7. 相关文档

- [01-installation.md](01-installation.md)、[03-configuration.md](03-configuration.md)、[04-datasets.md](04-datasets.md)、[05-training.md](05-training.md)
- [../contracts/09-tools-cli.md](../contracts/09-tools-cli.md)、[../architecture/02-data-flow.md](../architecture/02-data-flow.md)、[../domain/artifact-contract.md](../domain/artifact-contract.md)
- [../todo/status.md](../todo/status.md)、[../../README.md](../../README.md)
