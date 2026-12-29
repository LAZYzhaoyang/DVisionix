# 推理（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 修改 `dvisionix/inference/` 的 `PreprocessSpec`/`Results`/Predictor 行为、`tools/infer.py` 参数/产物/退出码、反变换公式或颜色约定时（改 `dvisionix/inference/**`、`tools/infer.py` 必须同步本页）
> 相关: [contracts/07-inference.md](../contracts/07-inference.md)（C-INF-01–C-INF-11）、[contracts/04-models.md](../contracts/04-models.md)（decode 契约）、[decisions/0007-inference-protocol.md](../decisions/0007-inference-protocol.md)、[domain/artifact-contract.md](../domain/artifact-contract.md)、BUG-043、BUG-044、BUG-045、BUG-047、BUG-065、LIM-002、LIM-004、LIM-013、LIM-017、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)

本页讲「训练完的 checkpoint 怎么真正用起来」：PyTorch 单图推理的预处理、三种任务的后处理与反变换、`Results` 结果对象、CLI 与 Python API，以及当前**做不到**什么。ONNX/TensorRT 运行时推理**未实现**（LIM-004）；本页只覆盖 PyTorch 前向。

## 1. 你能做什么

| 能力 | 入口 | 说明 |
|---|---|---|
| 分类推理（softmax + top-k） | `tools/infer.py` / `build_predictor(model, "classification", ...)` | 输出 `probs` / `topk` |
| 检测推理（decode + 反变换 + clip） | 同上（`"detection"`） | 输出原图坐标 `boxes/scores/labels` |
| 分割推理（argmax + nearest 回原图） | 同上（`"segmentation"`） | 输出原尺寸 `mask` |
| 结果 JSON / 可视化 | `Results.to_json` / `Results.visualize` / `--save-json` / `--save-vis` | 每个任务统一字段 |
| 只复用预处理 | `PreprocessPipeline.from_task(task_type, image_size)` | 不构建模型、不加载权重 |

**不适用**：多任务分类与 SimCLR（`build_predictor` 抛 `ConfigError`，LIM-002）；ONNX/TensorRT 运行时推理与批量吞吐（LIM-004、LIM-017）。

**v2.1 起已支持**：MaskFormer/Mask2Former full/实例/全景分割经 CLI/`SegmentationPredictor` 推理（`BUG-044` fixed）；letterbox/padding 输入的反变换（`BUG-043` fixed，`PreprocessMeta` 记录 `pad_left`/`pad_top`）。

**P2 起（原 v2.1 批次，已随 v2.0.3 本地发布）**：归一化统一来自配置 `data.mean/std`（训练/导出/推理同源，`BUG-045` fixed）；`tools/infer.py` 递归目录输出**镜像相对目录**、同相对 stem 冲突写盘前 `ConfigError`、阈值优先级 CLI > `task.*` > 默认、Results JSON 带 `schema_version: 1`（`BUG-047` fixed）；`Results.load` 校验版本（旧 JSON 兼容读取并告警、未知版本 `InferenceError`）。**待修**：`DetectionPredictor` 未剥 DDP/compile 包装（`BUG-065` open）。

## 2. 前置条件

- 项目 conda 环境（`conda activate dvisionix`）；需要 `cv2`、`PIL`、`numpy`、`torch`（推理必需；未做缺失降级）。
- **checkpoint**：`tools/train.py` 的 `checkpoints/best.pt` / `last.pt` 是完整 Trainer checkpoint（含优化器/RNG 等非张量状态），推理**必须加 `--trusted`**；纯 state_dict（如 `ema_last.pt`）可不加（DR-ART-08，C-INF-05）。
- **配置一致**：`--config` 必须与训练时一致（模型结构 / `model.num_classes` / `data.image_size`），否则 `load_state_dict(strict=True)` 抛 `CheckpointError`。默认/演示配置已改用内置 MobileNetV3 / MiT / YOLO（检测显式 `yolo_detection`），推理仍需用同一配置构建对应模型。
- **checkpoint schema v2（v2.0.2 起）**：完整 Trainer checkpoint 带 `schema_version=2`（新增 `history`/`history_epochs`）；推理侧 `from_checkpoint` 取 `model_state_dict`，不消费 history 字段。若你的外部工具直接解析 checkpoint，请按 `schema_version` 升级——v1 旧文件仍可被 Trainer 读取（历史视为空），但 v2 字段在旧加载器中不可见。
- **训练入口与产物**见 [05-training.md](05-training.md)；产物布局见 [domain/artifact-contract.md](../domain/artifact-contract.md)。

## 3. 快速步骤

```bash
PY=/data/lzy/Env/condaEnvs/dvisionix/bin/python
WORK=/path/to/<work_dir>          # 训练日志里的 work_dir，按任务替换

# 分类
$PY tools/infer.py --config configs/classification/demo_synthetic.yaml \
  --checkpoint "$WORK/checkpoints/best.pt" --input ./samples/cls \
  --output ./outputs/cls --trusted --save-vis
# 检测
$PY tools/infer.py --config configs/detection/demo_synthetic.yaml \
  --checkpoint "$WORK/checkpoints/best.pt" --input ./samples/det \
  --output ./outputs/det --trusted --save-vis
# 分割
$PY tools/infer.py --config configs/segmentation/demo_synthetic.yaml \
  --checkpoint "$WORK/checkpoints/best.pt" --input ./samples/seg \
  --output ./outputs/seg --trusted --save-vis
```

## 4. 完整参数 / 配置

### 4.1 数据流概念

```text
原图 (H, W) ──PreprocessPipeline（复用 Task.build_transforms(train=False)）──► (1,3,H',W') 张量 + PreprocessMeta
      │                                                                              │
      │                                                                    model.forward
      │                                                                              ▼
      │                                                       任务后处理（分类 softmax/top-k、检测 decode、分割 argmax）
      ▼                                                                              │
Results（boxes/mask 已反变换回原图坐标/尺寸；meta.scale 记录几何比例）◄────────────────┘
```

- `PreprocessSpec`：**静态规格**（`task_type` / `image_size` / `mean` / `std` / `scale`），可 `to_dict`/`from_dict`，也是导出 sidecar 的契约（C-INF-01、C-EXP-08）。
- **归一化来源单一（P2 起，`BUG-045` fixed）**：`mean`/`std` 来自配置 `data.mean/std`（经 `resolve_normalization` 解析；未配置回退 ImageNet），训练预设、导出 sidecar、`tools/infer.py` 的预处理全部同源；`PreprocessPipeline.from_task(task_type, image_size, mean=..., std=...)` 可显式传入同一组值。非法 `mean/std` 构建期 `ConfigError`。**编程式直接 `build_predictor(model, task_type, ...)` 不会读配置**，默认用 ImageNet；要用自定义归一化请传 `preprocess=PreprocessPipeline.from_task(..., mean=..., std=...)`（或 `resolve_preprocess_spec_from_config`）。
- `PreprocessMeta`：**单次**元信息（`original_size` / `processed_size` / `scale=(sh,sw)` / `pad_left` / `pad_top` / `image_path`），反变换只依赖它（C-INF-02）；`pad_left`/`pad_top` 是 letterbox 在左/上补的像素数，默认 0。
- 后处理归属：阈值筛选/NMS 全部由**模型自己的 `decode`** 完成（DR-MODEL-03），预测器只做反变换与字段组装。

### 4.2 CLI 参数（`tools/infer.py`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 必填 | 训练时用的 YAML；`model` 段缺失 → `ConfigError` |
| `--checkpoint` | 必填 | `.pt`/`.pth`；不存在 → `FileNotFoundError`；完整 Trainer checkpoint 需配 `--trusted` |
| `--input` | 必填 | 单张图片或目录；目录**递归**收集 `.jpg/.jpeg/.png/.bmp`（大小写不敏感）并按路径排序 |
| `--output` | 必填 | 输出目录，自动创建 |
| `--task-type` | 取配置 `task_type` | 显式覆盖；两处都缺 → `ConfigError` |
| `--device` | `auto` | `auto`（CUDA→MPS→CPU）/ `cpu` / `cuda` / `cuda:1` |
| `--trusted` | 关闭 | 允许 `torch.load(weights_only=False)`；只对来源可信的 checkpoint 使用 |
| `--save-json` / `--no-save-json` | 开启 | 每图写 `<相对目录>/<stem>.json`（`--no-save-json` 关闭） |
| `--save-vis` | 关闭 | 额外写 `<相对目录>/<stem>_vis.jpg` 可视化 |
| `--score-threshold` | 未指定 | 覆盖置信度阈值（[0,1]）；优先级 CLI > `task.*` > 预测器默认（`BUG-047` fixed） |
| `--iou-threshold` | 未指定 | 检测 NMS IoU 阈值（[0,1]）；仅检测支持，其它任务显式传会 `ConfigError` |
| `--mask-threshold` | 未指定 | 分割 full 模式实例 mask 阈值（[0,1]）；仅分割支持 |
| `--max-detections` | 未指定 | 每图最多框/实例数（`>=1` 整数）；检测/分割支持 |
| `--cfg-options` | 空 | 覆盖配置（如 `data.image_size=224`）；改尺寸必须与训练一致 |

- 预处理参数从配置读：`data.image_size`（缺省 224）、`data.classes`（类别名，传给 predictor 与可视化）、`data.mean/std`（归一化，与训练/导出同源）。
- 预测器默认参数：分类 `topk=5`；检测 `score_threshold=0.3`、`iou_threshold=0.5`、`max_detections=100`；分割 `score_threshold=0.3`、`mask_threshold=0.5`、`max_detections=100`、`return_probs=False`。P2 起 CLI 可覆盖，并按 **CLI > 配置 `task.*` > 预测器默认** 解析：`task: {score_threshold: 0.5, max_detections: 50}`（`task` 段也可放 `iou_threshold`/`mask_threshold`）；取值非法（越界/非数值/`max_detections<1`）抛 `ConfigError`；给不支持该参数的任务显式传 CLI 值也会 `ConfigError`。
- 输出路径：目录输入**镜像相对目录**（`a/x.jpg` → `output/a/x.json`）；单文件或单层目录保持 `output/<stem>.json`；同一相对目录+stem 冲突（`a/x.jpg` 与 `a/x.png`）在写盘前抛 `ConfigError`。
- 退出码：成功 `0`；任何未捕获异常（`ConfigError`/`CheckpointError`/`InferenceError`/`FileNotFoundError`…）→ traceback + `1`；argparse 参数错误 `2`。

### 4.3 Python API

```python
import cv2
from dvisionix.config import Config
from dvisionix.inference import build_predictor, ClassificationPredictor
from dvisionix.models import build_model

cfg = Config.from_yaml("configs/classification/demo_synthetic.yaml")
model = build_model(cfg.model.to_dict())          # 结构必须与 checkpoint 一致

# 方式 A：build_predictor + 手动加载权重
predictor = build_predictor(
    model, "classification", device="auto",
    image_size=cfg.data.image_size,
    class_names=cfg.data.get("classes"), topk=5,
)

# 方式 B：一条链路构建并加载（推荐；完整 Trainer checkpoint 传 trusted=True）
predictor = ClassificationPredictor.from_checkpoint(
    model, "checkpoints/best.pt", "classification",
    trusted=True, device="auto",
    image_size=cfg.data.image_size,
    class_names=cfg.data.get("classes"), topk=5,
)

results = predictor.predict("cat.jpg")
print(results.task_type, results.orig_size, results.topk)
print(float(results.probs.sum()))                 # 分类概率和为 1
results.save("outputs/cat.json")
vis = results.visualize(image="cat.jpg", class_names=results.meta.get("class_names"))
cv2.imwrite("outputs/cat_vis.jpg", vis)           # OpenCV 直接写 BGR
```

要点（C-INF-05/08）：

- `build_predictor(model, task_type, **kwargs)` 只接受 `classification` / `detection` / `segmentation`（大小写与首尾空白不敏感）；其它（含 `simclr`、`multi_task_classification`）抛 `ConfigError` 并列出支持项（LIM-002）。
- `from_checkpoint` 兼容纯 state_dict 与完整 checkpoint（取 `model_state_dict`），剥离 `module.`/`_orig_mod.` 前缀，`strict=True` 加载；失败抛 `CheckpointError`。它**不会**从 checkpoint 推断模型结构、`image_size` 或归一化，这些必须先按训练配置建好。P2 起自定义 `data.mean/std` 需通过 `preprocess=PreprocessPipeline.from_task(task_type, image_size, mean=..., std=...)`（或 `resolve_preprocess_spec_from_config`）传入；`tools/infer.py` 已自动从配置解析。
- **伪包装模型边界（`BUG-065` open）**：`DetectionPredictor.predict` 直接调用 `self.model.decode`，不剥 DDP/compile 包装；训练中拿到的包装模型不能直接交给 `DetectionPredictor`（`SegmentationPredictor` 对 full 模式 dict 已用 `_resolve_decode_fn` 剥包装）。请传未包装模型或先 `unwrap`。
- `predict()` 内部临时 `model.eval()` + `torch.no_grad()`，`finally` 恢复原训练状态（异常路径同样恢复）；`predict_many()` 只是逐张循环，**不做跨图 batch**（LIM-017）。

单独使用预处理（检查/复现训练期变换）：

```python
from dvisionix.inference import PreprocessPipeline

prep = PreprocessPipeline.from_task("detection", image_size=640)
print(prep.spec.to_dict())
# {'task_type': 'detection', 'image_size': 640, 'mean': [0.485, ...], 'std': [0.229, ...],
#  'scale': 0.00392156862745098}
tensor, meta = prep("a.jpg")            # (1,3,640,640) float32 CPU；输入也可为 uint8 RGB ndarray 或 PIL
print(meta.original_size, meta.processed_size, meta.scale)
```

`from_task` 的任务别名（预处理支持 ≠ 推理支持）：`classification` / `multi_task_classification` / `multi_label` / `linear_eval` 走分类预设；`detection` 走检测；`segmentation` / `maskformer` / `mask_former` / `instance_segmentation` / `panoptic_segmentation` 走分割；`simclr` 走 SimCLR（取单视角）；未知抛 `InferenceError`（C-INF-03）。

### 4.4 `Results` 字段与序列化

| 字段 | 类型 | 语义 |
|---|---|---|
| `schema_version` | `int` | **结果 JSON 结构版本**（仅序列化时写入；当前 `1`，`RESULTS_SCHEMA_VERSION`）。`Results.to_dict` 总是写；`Results.load` 校验：显式版本非当前 → `InferenceError`；缺少版本（P2 之前的旧 JSON）兼容读取并发 `DeprecationWarning`（`BUG-047` fixed） |
| `task_type` | `str` | 任务类型（预测器写入） |
| `orig_size` | `(H, W)` | 原图尺寸（构造校验为正） |
| `image_path` | `str \| None` | 路径输入时非空 |
| `probs` | `(C,) float32 \| None` | 分类 softmax 概率，和为 1 |
| `topk` | `list[(class_id, prob)] \| None` | 分类 top-k，概率降序 |
| `boxes` | `(N,4) float32 \| None` | 检测框 **原图坐标** xyxy，已 clip |
| `scores` / `labels` | `(N,) float32` / `(N,) int64` | 检测置信度 / 类别 id |
| `mask` | `(H,W) int64 \| None` | 分割类别图，**原图尺寸**（full 模式为语义类别图；实例框/分数/标签写入 `boxes`/`scores`/`labels`） |
| `meta` | `dict` | `class_names`（预测器给了才有）、分割 `return_probs=True` 的 `probs` |

- 序列化：`to_dict()`（numpy→list，不含原图，**总是带 `schema_version`**）、`to_json(path=None)`、`save(path)`（等价 `to_json(path)`）、`Results.load(path)`；**没有** `from_dict` / `save_json`。JSON 不保留 dtype：`load` 后 `probs`/`boxes`/`scores` 为 `float64`，`labels`/`mask` 仍 `int64`（C-INF-04）。旧版无 `schema_version` 的 JSON 可读但会告警；未知 `schema_version` 抛 `InferenceError`。

分类结果 JSON 结构示例（示例模型/测试夹具随机权重，仅示意字段；数值无业务含义）：

```json
{
  "schema_version": 1,
  "task_type": "classification",
  "orig_size": [48, 64],
  "image_path": null,
  "probs": [0.2499, 0.2578, 0.2550, 0.2372],
  "topk": [[1, 0.2578], [2, 0.2550], [0, 0.2499], [3, 0.2372]],
  "boxes": null, "scores": null, "labels": null, "mask": null,
  "meta": {"class_names": ["cat", "dog", "bird", "fish"]}
}
```

检测/分割共用同一套字段：检测只填 `boxes`/`scores`/`labels`，分割只填 `mask`（及可选 `meta["probs"]`），未使用的字段为 `null` 且字段名始终存在。

- 检测无命中时 `boxes=(0,4)` / `scores=(0,)` / `labels=(0,)`，**不是** `None`。
- 分割 `mask` 以嵌套 list 写入 JSON，高分辨率结果文件很大（LIM-013）；需要紧凑存储请自行保存 `.npy`/PNG。
- `visualize(image=None, class_names=None)` 返回 `(H,W,3) uint8` **BGR** 图像；`image=None` 且有 `image_path` 时读原图，否则深色画布。`class_names` 越界/缺失时显示类别 id；**不会**自动读取 `results.meta["class_names"]`，需显式传。

### 4.5 反变换（回到原图坐标 / 尺寸）

`PreprocessMeta.scale = (sh, sw)`，含义是「处理后 / 原图」：

```text
sh = processed_height / original_height
sw = processed_width  / original_width

检测：x_orig = clip(x_processed / sw, 0, W-1)
      y_orig = clip(y_processed / sh, 0, H-1)      # xyxy 按 [sw, sh, sw, sh] 逐轴除
```

- 检测（C-INF-10）：`decode` 输出是**处理分辨率**的像素 xyxy，且允许取到 `img_w`/`img_h`；除完可能等于原图 `W`/`H`，必须 clip 到 `W-1`/`H-1`。
- 分割：先 `argmax(dim=1)` 得到处理分辨率类别图，再 `nearest` 插值到 `meta.original_size`（先 argmax 再上采样，不是先插值 logits）；`return_probs=True` 时另算 `softmax` 双线性上采样写 `meta["probs"]`，其 `argmax(0)` 边界处可能与 `mask` 不一致，类别图以 `mask` 为准。
- 分类：无几何反变换。
- `meta.scale` 缺失/非法时退回 `processed_size / original_size` 计算，避免除 0。
- **letterbox/padding 反变换（v2.1 起，`BUG-043` fixed）**：

```text
检测：x_orig = clip((x_processed - pad_left) / sw, 0, W-1)
      y_orig = clip((y_processed - pad_top)  / sh, 0, H-1)
```

  `BoxSyncPad` 会把实际 padding 偏移与 scale 写回 `sample["meta"]`，`PreprocessMeta` 据此还原；无 padding 时 `pad_left=pad_top=0`，与历史结果一致。**自定义 preprocessing 不经过 `BoxSyncPad`/`PreprocessMeta` 时，仍需自己把 offset 填进 meta**，否则无法反变换。
- 预设检测/分割变换默认是「直接拉伸到正方形」，所以 `sh != sw` 必须按轴分别除；引入补边时按上一行公式。

### 4.6 颜色约定（容易踩）

- `PreprocessPipeline` / `predict` 的 numpy 输入按 **RGB** 解释（与训练数据 `BaseDataset.load_image` 的 BGR→RGB 一致；路径输入由 OpenCV 读取后自动转 RGB）。
- `Results.visualize` 的 numpy 底图按 **BGR** 解释，返回值也是 BGR（与 `cv2.imwrite` 一致）。
- 两者相反是**有意约定**，不得混用（DR-BOX-08、C-INF-04）。

## 5. 输出与产物

CLI 产物（由 `--output` 决定，不写仓库内）：

- 目录输入镜像相对目录：`<output>/<相对目录>/<stem>.json`（每图一份 `Results.to_dict()`，带 `schema_version: 1`）；单文件或单层目录仍为 `<output>/<stem>.json`；同相对 stem 冲突写盘前 `ConfigError`；
- `<相对目录>/<stem>_vis.jpg`：`--save-vis` 时的可视化，类别名来自配置 `data.classes`；
- stdout：逐图 `[i/N] 路径`，结尾打印任务类型、图片数量、耗时与输出目录。

推理不写 `work_dir`；训练产物（checkpoint、history、sidecar 等）见 [domain/artifact-contract.md](../domain/artifact-contract.md)。导出 sidecar 中的 `preprocess` 是部署端复现预处理的载体（[13-export-deployment.md](13-export-deployment.md)）。

## 6. 常见问题与限制

| 现象 | 原因 | 处理 |
|---|---|---|
| `CheckpointError：... weights_only=True ...` | 完整 Trainer checkpoint 含非张量状态 | 加 `--trusted` / `trusted=True`；或改用纯 state_dict（DR-ART-08） |
| 检测框整体偏移/缩放错 | 自定义 pipeline 引入 letterbox/padding，但没把实际 offset 写进 `PreprocessMeta`/`data["meta"]` | 用 `BoxSyncPad` 自动写回；自定义 padding 时手动填 `pad_left`/`pad_top`（`BUG-043` fixed） |
| 递归目录结果路径变了/同名冲突 | P2 起目录输入镜像相对目录（`BUG-047` fixed）；同相对目录+stem 冲突写盘前 `ConfigError`；单文件/单层目录保持旧布局 | 下游按相对目录取结果；同名不同扩展名先重命名或分批输入 |
| 旧 Results JSON 读取告警 / 未知版本报错 | 旧 JSON 无 `schema_version` 兼容读取并发 `DeprecationWarning`；未知版本（如手改成 2）抛 `InferenceError`（`BUG-047` fixed） | 用当前版本重新保存；不要手工改版本号 |
| 自定义 `data.mean/std` 后预测结果对不上 | P2 起训练/导出/推理统一按 `data.mean/std` 归一化（`BUG-045` fixed）；编程式直接 `build_predictor` 默认仍是 ImageNet | 用 CLI（自动读配置），或给 `build_predictor`/`from_checkpoint` 传 `preprocess=PreprocessPipeline.from_task(..., mean=..., std=...)` |
| DDP/compile 包装模型交给 `DetectionPredictor` 报无 `decode` | `DetectionPredictor.predict` 未剥包装直接 `self.model.decode`（`BUG-065` open） | 传未包装模型；或先用训练/`infer.py` 路径；分割 full 模式已自动 unwrap |
| MaskFormer/Mask2Former full 模式推理报错 | v2.1 前 dict 输出被当 tensor `argmax`（`BUG-044`）；现在按输出类型分派，报错时先看模型是否暴露 `decode`/`pred_logits`+`pred_masks` | 直接走 CLI 或 `SegmentationPredictor`；自定义输出需含 `pred_logits`/`pred_masks`；`meta["probs"]` 语义为概率图（`BUG-027` fixed） |
| `ConfigError：不支持的推理任务类型` | 多任务/SimCLR 没有 predictor（LIM-002） | 编程式 `model(images)` 自处理；多任务输出是 `{任务: logits}` |
| 结果里的类别名不对/没有 | 类别名来源单一：只用 `data.classes` 显式传入，不读 checkpoint/DVX spec（ADR-0007） | 保证配置有 `data.classes`，或 `visualize(class_names=...)` 显式传 |
| 阈值改不动 | P2 起 CLI 已支持 `--score-threshold`/`--iou-threshold`/`--mask-threshold`/`--max-detections`，优先级 CLI > `task.*` > 预测器默认（`BUG-047` fixed）；给不支持的任务传 CLI 值会 `ConfigError` | 在 CLI 传参或配置 `task.*`；仍可用 Python API 构造 `DetectionPredictor(score_threshold=...)` |
| 想批量/高吞吐 | `predict_many` 逐图执行，无跨图 batch（LIM-017） | 多进程外挂；批处理/吞吐优化未实现 |
| 想要 ONNX/TensorRT 推理 | 项目只有 PyTorch 前向（LIM-004） | 导出 ONNX 后自行用 onnxruntime/TensorRT 加载（decode/NMS 需自写） |

## 7. 相关文档

- [contracts/07-inference.md](../contracts/07-inference.md)：`PreprocessSpec`/`Results`/Predictor/反变换/CLI 的完整 API 契约（C-INF-01–C-INF-11）
- [contracts/04-models.md](../contracts/04-models.md)：`decode` 契约与各检测器阈值默认值（C-MOD-06）
- [decisions/0007-inference-protocol.md](../decisions/0007-inference-protocol.md)：为什么复用训练变换、为什么不做批处理/padding
- [domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)（DR-BOX-04/08）、[domain/artifact-contract.md](../domain/artifact-contract.md)
- [13-export-deployment.md](13-export-deployment.md)、[05-training.md](05-training.md)、[15-troubleshooting.md](15-troubleshooting.md)
- [todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)
