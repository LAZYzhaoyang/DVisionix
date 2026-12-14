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
[INFO] Task: classification, model: simple_cnn
[INFO] Work dir: /tmp/dvx_smoke/demo_synthetic_cls/20261213-170051-82be4156
[INFO] Train batches: 8, Val batches: 2
[INFO] Epoch [1] summary: train_loss: 2.5802 | train_acc: 0.2422 | val_loss: 1.4255 | val_accuracy: 0.2500 | ...
[INFO] Checkpoint saved to: .../checkpoints/best.pt
[INFO] History exported to: .../history.csv
[INFO] Training finished!
```

- 期望产物：`history.csv`、`best_metrics.csv`、`checkpoints/{best,last}.pt`、`config.resolved.yaml`、`logs/`、`tb/`（完整清单见第 5 节）。

### 3.2 60 秒：DVX 真实数据（init → check → train）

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
- 本机已用 `configs/examples/dvx_classification.yaml` + `project/data/cls` 实跑 1 epoch（111 个 train batch / 28 个 val batch，单卡 RTX 5060 Ti）验证链路；真实数据结论仍需先看 04-datasets 的方法学警示。
- 字段、切分与四套真实数据见 [04-datasets.md](04-datasets.md)。

### 3.3 单图推理

```bash
python tools/infer.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint /tmp/dvx_smoke/<run>/checkpoints/best.pt \
  --input /path/to/one.png --output /tmp/infer_out --trusted --save-vis
```

- 每图输出 `<stem>.json`（分类为 `probs`/`topk`），`--save-vis` 另写 `<stem>_vis.jpg`。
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

推理输出 `<stem>.json` / `<stem>_vis.jpg`；导出输出 `<output>.onnx` + `<output>.json`。字段级权威定义见 [artifact-contract.md](../domain/artifact-contract.md)，完整参数见 [05-training.md](05-training.md)。

## 6. 常见问题与限制

- **spec 占位路径**：`configs/examples/*.yaml` 的 `data.spec` 是占位值，不覆盖就跑不起来。
- **`--trusted` 语义**：完整 Trainer checkpoint 必须显式加；推理/导出只读权重时也可先存纯 state_dict。
- **别把 `resume` 写进 YAML**：`resume` 会进入配置哈希，导致续训被判「配置不一致」；用 `--resume auto`（见 [03-configuration.md](03-configuration.md)）。
- **多卡先读缺陷清单**：v2.0.2 起 DDP 验证标量已全局加权、scheduler 仅 rank0 step、检测/MaskFormer 验证可用（`BUG-001`/`BUG-002`/`BUG-003` 已修复）；仍有 P2 工程项（如 `BUG-032`/`BUG-033`/`BUG-034`），做结论前先看 [../todo/bugs.md](../todo/bugs.md)。
- **真实数据不要「跑通即验收」**：伪标签过滤（`parse.labelme.pred_score_min`）、group 切分（`splits.group_by`）与分割排除背景（`exclude_background`）都是 v2.1 新增能力但**默认关闭**；不显式配置仍会在伪标签上训练、近重复跨 split、mIoU 含背景（见 [04-datasets.md](04-datasets.md) §4.7）。
- 其他限制见 [../todo/unimplemented.md](../todo/unimplemented.md)。

## 7. 相关文档

- [01-installation.md](01-installation.md)、[03-configuration.md](03-configuration.md)、[04-datasets.md](04-datasets.md)、[05-training.md](05-training.md)
- [../contracts/09-tools-cli.md](../contracts/09-tools-cli.md)、[../architecture/02-data-flow.md](../architecture/02-data-flow.md)、[../domain/artifact-contract.md](../domain/artifact-contract.md)
- [../todo/status.md](../todo/status.md)、[../../README.md](../../README.md)
