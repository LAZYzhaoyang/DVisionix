# 推理 API 契约（inference）

> 状态: 草稿
> 受众: agent / 维护者
> 更新触发: 修改 `dvisionix/inference/` 的公开类 / `PreprocessSpec` / `Results` JSON 结构 / 预测器后处理 / `tools/infer.py` 行为时**必须**同步
> 相关: `docs/contracts/00-conventions.md`、`04-models.md`、`08-export.md`、`DR-BOX-04`、`BUG-027`、`BUG-043`、`BUG-044`、`BUG-045`、`BUG-047`（fixed）、`BUG-065`（open）、`docs/todo/status.md`

本文件规定推理链路的预处理规格、统一结果对象、预测器与反变换语义。CLI 参数与退出码
的完整矩阵见 `09-tools-cli.md`；检测 `decode` 契约见 `04-models.md`。

## 1. 范围与稳定性

- 覆盖：`PreprocessSpec` / `PreprocessMeta` / `PreprocessPipeline`；`Results`；
  `BasePredictor` 与 `ClassificationPredictor` / `DetectionPredictor` / `SegmentationPredictor`；
  `build_predictor`；`tools/infer.py` 的行为契约。
- 不覆盖：模型本体与 `decode`（见 `04-models.md`）；ONNX 运行时推理（未实现，见
  `08-export.md`）；批量吞吐优化。
- 稳定性：`stable`（`PreprocessSpec` 字段与序列化、`Results` 字段与 JSON、`BasePredictor`
  构造与 `from_checkpoint`、反变换公式）；`experimental`（`PreprocessMeta.image_path`、
  `Results.meta` 扩展键、分割 `return_probs`）。

## 2. 公开 API

### 2.1 预处理

#### C-INF-01 `PreprocessSpec`

| 项 | 内容 |
|---|---|
| 签名 | `@dataclass(frozen=True) PreprocessSpec(task_type: str, image_size: int, mean: tuple[float,float,3] = IMAGENET_MEAN, std: tuple[...] = IMAGENET_STD, scale: float = 1.0/255.0, extra: dict = {})`（S1-R 追加可选 `extra`，旧构造无需改变） |
| 校验 | `image_size` 必须可转正整数；`scale` 必须正有限数；`mean/std` 统一转 3 元组并保留 6 位小数；不合法抛 `InferenceError` |
| `from_pipeline(pipeline, task_type="") -> PreprocessSpec` | `image_size` 取第一个带 `.size` 的变换的 `size[0]`，否则取组合变换的 `.image_size`；`mean/std/scale` 取 `ImageNormalize`（缺失时退回任意带 `mean/std` 的变换，再缺省 ImageNet 与 `1/255`）；无法提取 `image_size` → `InferenceError` |
| `to_dict() -> dict` | 旧 5 字段（`task_type/image_size/mean/std/scale`）+ **仅非空时**追加 `extra`；tuple→list，可 JSON 序列化；旧任务空隙完全不变 |
| `from_dict(data) -> PreprocessSpec` | 需要 dict 且含 `image_size`，其余可选；读取可选 `extra`（必须是 dict）；类型/缺键错误抛 `InferenceError` |
| 语义 | `scale` 是 uint8→float 的像素缩放（默认 `1/255`），**不是**几何缩放比；几何比例在 `PreprocessMeta.scale` |

#### C-INF-02 `PreprocessMeta`

| 项 | 内容 |
|---|---|
| 签名 | `@dataclass PreprocessMeta(original_size: tuple[int,int], processed_size: tuple[int,int], scale: tuple[float,float], image_path: str \| None = None, pad_left: int = 0, pad_top: int = 0)` |
| 语义 | `original_size=(H,W)` 原图；`processed_size=(H,W)` 网络输入；`scale=(sh,sw) = 处理后 / 原图`（`sh=H'/H`、`sw=W'/W`）；`image_path` 仅路径输入时非空；`pad_left`/`pad_top` 为网络输入左/顶部 padding 像素数（letterbox offset，默认 0） |
| 反变换 | 先减 offset 再除 scale：`x_orig=(x_processed-pad_left)/sw`、`y_orig=(y_processed-pad_top)/sh`；无 padding 时 `pad_left=pad_top=0`，退化为纯缩放（历史结果不变，`BUG-043` fixed@b73e63f） |
| 序列化 | `to_dict()` 输出 6 个字段（`original_size`/`processed_size`/`scale`/`image_path`/`pad_left`/`pad_top`，JSON 友好）；无 `from_dict`；推理链路的持久化入口是 `Results` |
| 约束 | `pad_left`/`pad_top` 在构造时规范化为非负整数；来源优先级：流水线/几何变换写回 `sample["meta"]` 的 `original_size`/`scale`/`pad_left`/`pad_top` 优先，缺失或非法时按尺寸比 `processed/original`、padding=0 兜底 |

#### C-INF-03 `PreprocessPipeline`

| 项 | 内容 |
|---|---|
| 签名 | `__init__(spec: PreprocessSpec, pipeline=None)`；`spec` 非实例或 pipeline 不可调用 → `InferenceError` |
| `from_task(task_type, image_size) -> PreprocessPipeline` | 按任务取预设变换（`Task.build_transforms(train=False, image_size)`），`spec` 从实际流水线提取（单一事实来源） |
| `spec` property | 当前规格（只读） |
| `__call__(image) -> (Tensor, PreprocessMeta)` | 张量 `(1,3,H,W)` `float32` CPU contiguous；meta 见 C-INF-02（含 `pad_left`/`pad_top`，来自流水线写回的 padding 偏移） |
| 输入 | `str`/`Path`（OpenCV 读取 BGR→RGB，`image_path` 写入 meta）；`np.ndarray` `uint8` HWC **按 RGB 解释**（`(H,W)`/单通道复制为 3 通道，4 通道丢 alpha）；`PIL.Image`（`convert("RGB")`）；其它 → `InferenceError` |
| 确定性 | 每次调用新建 `Sample` 与 meta；对 ndarray 做防御性拷贝，不修改调用方输入 |
| 任务别名 | `classification`/`multi_task_classification`/`multi_label`/`linear_eval` → 分类预设；`detection` → 检测；`segmentation`/`maskformer`/`mask_former`/`instance_segmentation`/`panoptic_segmentation` → 分割；`simclr` → SimCLR；未知 → `InferenceError` |
| `resolve_preprocess_spec_from_config` | `(task_type, data_cfg=None, *, image_size, fallback_unknown_task=False) -> PreprocessSpec\|None`：`data.mean/std` → `resolve_normalization`（`None` 回退 ImageNet；非法 `ConfigError`）→ 与训练相同的 `Task.build_transforms(train=False, mean=, std=)` → `PreprocessSpec.from_pipeline`；训练/导出 sidecar/推理共用（`BUG-045`）；`task_type` 为空返回 `None`；未知任务且 `fallback_unknown_task=False` → `InferenceError`，导出入口置 True 时退回按解析后归一化直接构造 |
| 约束 | 不自行实现 resize/normalize：必须复用训练任务的验证期预设；改预设只改 Task 一处。**归一化来源（`BUG-045` fixed@61fc886）**：`PreprocessPipeline(spec)` 未显式提供 pipeline 时按 `spec.mean/std` 构建任务预设（`_build_task_pipeline(..., mean=, std=)`），不再固定使用 ImageNet 默认值；旧 checkpoint/配置未记录归一化时回退 ImageNet。`from_task(task_type, image_size, *, mean=None, std=None)` 透传自定义归一化并返回 `spec`（从实际流水线提取）。 |

### 2.2 统一结果对象

#### C-INF-04 `Results`

| 字段 | 类型 | 语义 |
|---|---|---|
| `task_type` | `str` | 任务类型；预测器写入的原样字符串 |
| `orig_size` | `tuple[int,int]` | 原图 `(H,W)`；构造校验必须为正 |
| `image_path` | `str \| None` | 路径输入时的原图路径 |
| `probs` | `np.ndarray (C,) float32 \| None` | 分类 softmax 概率，和为 1 |
| `topk` | `list[tuple[int,float]] \| None` | 分类 top-k，按概率降序 |
| `boxes` | `np.ndarray (N,4) float32 \| None` | 检测框 / full 模式实例框，**原图坐标** xyxy，已裁剪 |
| `scores` / `labels` | `(N,) float32` / `(N,) int64` | 检测置信度 / 类别 id（full 模式为实例置信度/类别 id） |
| `mask` | `np.ndarray (H,W) int64 \| None` | 分割**语义类别图**，**原图尺寸**（full 模式也由 `semantic_logits` argmax 得到） |
| `meta` | `dict` | 附加信息：`class_names`（预测器给了才有）、分割 `return_probs` 的 `probs` |
| JSON `schema_version` | `int` | `RESULTS_SCHEMA_VERSION = 1`（`BUG-047` fixed@bea8bc3）：`to_dict()`/`to_json()`/`save()` 始终写入；`Results.load` 经 `validate_results_schema(..., allow_missing=True)` 校验——显式版本必须为当前整数（`bool`/浮点/字符串/其它数值或未知版本 → `InferenceError`），缺失版本（旧 JSON）按当前结构兼容读取并发 `DeprecationWarning`。`validate_results_schema(payload, *, allow_missing=False) -> int` 可独立调用（缺失且不允许 → `InferenceError`；根节点非 dict → `InferenceError`） |

full 模式（MaskFormer / Mask2Former）结果语义（`BUG-044` fixed@b5427bf）：模型 forward 返回
`dict`（`pred_logits`/`pred_masks`/`semantic_logits`）时，`SegmentationPredictor` **不把 dict
当张量 argmax**，而是：① 优先调用模型自身 `decode()`（DDP/compile 包装先剥包装），无
`decode` 的自定义模型回退共享 `maskformer_decode` 得到实例框/分数/标签；② 由
`semantic_logits` 经 argmax 得到语义 `mask`。因此 `Results.mask` 是**语义类别图**，
`boxes`/`scores`/`labels` 是**实例**，两者并存；`return_probs=True` 时 `meta["probs"]` 来自
语义 softmax。

方法：

| 方法 | 契约 |
|---|---|
| `to_dict() -> dict` | numpy→list；不含原始图像数据；字段名始终存在（未用为 `None`） |
| `to_json(path=None) -> str` | `json.dumps(indent=2, ensure_ascii=False)`；给 `path` 时写文件并自动建父目录 |
| `save(path)` | 等价 `to_json(path)` |
| `load(path) -> Results` | 读 JSON 还原；numpy dtype 不保留（概率/框/分数回 `float64`，`labels`/`mask` 仍 `int64`）；不可读/损坏/结构非法/未知 `schema_version` → `InferenceError`；旧版无 `schema_version` JSON 兼容读取并 `DeprecationWarning`（`BUG-047`） |
| `visualize(image=None, class_names=None) -> np.ndarray` | 返回 `(H,W,3) uint8` **BGR** 图像；`image=None` 且 `image_path` 存在时读原图，否则深色底画布；`class_names` 为 None 或越界时显示类别 id；返回新图，不修改底图 |

没有 `from_dict` / `save_json`：JSON→对象用 `Results.load(path)`，对象→文件用 `to_json(path)` 或 `save(path)`。

`class_names` 语义：预测器只把它写入 `Results.meta["class_names"]`；`visualize` **不会**
自动读取，需要显式传 `results.visualize(class_names=results.meta.get("class_names"))`。
CLI 的 `--save-vis` 会把配置里的 `data.classes` 直接传给可视化。

颜色约定：`PreprocessPipeline` 的 ndarray 按 **RGB** 解释；`Results.visualize` 的 ndarray
按 **BGR** 解释（与 OpenCV 一致）。两者相反是有意约定，调用方不得混用。

### 2.3 预测器

#### C-INF-05 `BasePredictor`

| 项 | 内容 |
|---|---|
| 签名 | `BasePredictor(model, task_type, device="auto", image_size=224, class_names=None, preprocess=None, **kwargs)`；构造时 `model.to(device)` |
| `preprocess` | 缺省 `PreprocessPipeline.from_task(task_type, image_size)`；显式传入则以其为准 |
| `from_checkpoint` | `@classmethod from_checkpoint(model, checkpoint, task_type, *, trusted=False, **kwargs)`：加载纯 state_dict 或完整 checkpoint（取 `model_state_dict`），剥离 `module.`/`_orig_mod.` 前缀，`strict=True` 加载；失败抛 `CheckpointError`；`--trusted`/`trusted=True` 语义见 `09-tools-cli.md` |
| `predict(image) -> Results` | 预处理 → 前向 → 任务后处理；内部临时 `eval()` + `no_grad`，`finally` 恢复原 `training` 状态（异常路径同样恢复） |
| `predict_many(inputs) -> list[Results]` | 逐张调用 `predict`，**不做**跨图 batch 堆叠（不同原图尺寸无法拼张量） |
| `_forward` | `needs_batch` 模型按 `DetectionTask` 约定附 `batch={"image": images}`（`DR-MODEL-05`）；前向本身经包装模型（DDP/compile 只代理前向） |
| 约束 | 基类 `_postprocess` 未实现（`NotImplementedError`），必须通过具体子类使用。**包装模型**：`SegmentationPredictor` 通过 `_resolve_decode_fn` 剥 `module.`/`_orig_mod.` 再取 `decode`；`DetectionPredictor` 当前直接 `self.model.decode(...)`，传入 DDP/compile 包装模型会 `AttributeError`（`BUG-065` open，P2；CLI 路径传入未包装模型不受影响） |

#### C-INF-06 `ClassificationPredictor`

`(model, task_type="classification", device="auto", image_size=224, class_names=None,
preprocess=None, topk=5, **kwargs)`；`topk<1` → `ConfigError`。后处理：
`softmax(preds[0]) -> topk(k=min(topk,C))` 按概率降序写 `topk`；`probs` 与 `topk` 同源。

#### C-INF-07 `DetectionPredictor`

`(..., score_threshold=0.3, iou_threshold=0.5, max_detections=100)`。后处理：调用
`model.decode(preds, processed_hw, score_threshold=..., iou_threshold=..., max_detections=...)`
（阈值筛选/NMS 全部由模型的 decode 完成），取 batch 首图后按 `C-INF-10` 反变换与裁剪；
无命中时 `boxes=(0,4)` / `scores=(0,)` / `labels=(0,)`，不是 `None`。**已知缺口**：`DetectionPredictor` 直接调用 `self.model.decode(...)`，未像分割 full 路径那样经 `_resolve_decode_fn` 剥 `module.`/`_orig_mod.` 包装；传入 DDP/`torch.compile` 包装模型会 `AttributeError`（`BUG-065` open，P2；CLI 传入裸模型不受影响）。

#### C-INF-08 `SegmentationPredictor`

`(..., return_probs=False, score_threshold=0.3, mask_threshold=0.5, max_detections=100)`。
后处理按模型输出类型分派（`BUG-044` fixed@b5427bf）：

- **张量语义 logits**（常规分割模型）：裁 padding 后 `argmax(dim=1)`，再 `nearest` 插值回原图
  `(H,W)` 得**先 argmax 再上采样**的 `int64` 类别图（`mask` 为权威结果）；`return_probs=True`
  时另算 `softmax` 并 **双线性** 插值到原图，写 `Results.meta["probs"]`（`(C,H,W) float32`），
  其 `argmax(0)` 在边界附近可能与 `mask` 不一致，需要类别图时以 `mask` 为准。
- **dict（MaskFormer/Mask2Former `output_mode="full"`，含 `pred_logits`/`pred_masks`）**：
  调用模型 `decode()`（优先剥包装后的模型方法，缺失回退共享 `maskformer_decode`）得到实例
  框/分数/标签，`semantic_logits` 经 argmax 得到语义 `mask`；`Results` 同时携带实例字段与
  语义 `mask`（语义见 C-INF-04）。无法识别的 dict 键集合 → `InferenceError`。

#### C-INF-09 `build_predictor`

`build_predictor(model, task_type, **kwargs) -> BasePredictor`：`task_type` 去首尾空白转小写，
仅接受 `classification` / `detection` / `segmentation`；其它（含 `simclr`、
`multi_task_classification`）抛 `ConfigError` 并列出支持项。返回对应子类实例。CLI 的 S1-T
任务授权前置（`C-INF-11`）不改变本函数的支持矩阵与错误语义。

### 2.4 反变换契约

#### C-INF-10 几何反变换

| 任务 | 契约 |
|---|---|
| 通用顺序 | 反变换 = **先减 padding offset，再除 scale，最后 clip**：`x_orig=(x_processed-pad_left)/sw`、`y_orig=(y_processed-pad_top)/sh`；无 padding 时 offset=0，退化为纯缩放（`BUG-043` fixed@b73e63f） |
| 检测 | `meta.scale=(sh,sw)` 为「处理后/原图」；映射公式 `x_orig = clamp((x_processed-pad_left) / sw, 0, W-1)`、`y_orig = clamp((y_processed-pad_top) / sh, 0, H-1)`（xyxy 分别按 `[sw,sh,sw,sh]` 除、offset 为 `[pad_left,pad_top,pad_left,pad_top]`）；clip 是必要的：decode 允许取到处理后 `W/H`，反变换后可能等于原图 `W/H`，而像素最大值是 `W-1/H-1` |
| 分割 | 先按 padding offset 裁掉补边区域（`region = tensor[..., pad_top:pad_top+content_h, pad_left:pad_left+content_w]`），再 `argmax` 后 `nearest` 上采样到 `meta.original_size`，得到原图尺寸类别图；`return_probs` 的 `meta["probs"]` 同样先裁 pad 再双线性上采样 |
| 分类 | 无几何反变换 |
| 缺失兜底 | `meta.scale` 缺失/非法时按 `processed_size / original_size` 计算；`pad_left`/`pad_top` 缺失/非法时为 0，避免除 0 |
| 已知缺口 | 无（`BUG-043` fixed@b73e63f：`PreprocessMeta` 增加 `pad_left`/`pad_top`，`BoxSyncPad` 把实际 padding 偏移与 scale 写回 `sample["meta"]`；预设检测/分割变换仍是无 padding 的直接拉伸，offset=0） |

### 2.5 `tools/infer.py` 行为契约

#### C-INF-11 推理 CLI

| 项 | 契约 |
|---|---|
| 输入 | `--input` 为单文件或目录；目录**递归**收集 `.jpg/.jpeg/.png/.bmp`（大小写不敏感）并按路径排序；目录无图或路径不存在 → `FileNotFoundError` |
| 必填 | `--config` / `--checkpoint` / `--input` / `--output`；`task_type` 取 `--task-type` 或配置 `task_type`，都没有 → `ConfigError`；配置无 `model` → `ConfigError`；任务授权通过后 checkpoint 不存在 → `FileNotFoundError` |
| 任务授权/动作（S1-T/task-23） | `--plugin` 可重复且是唯一显式插件授权入口；配置与插件加载后、**checkpoint 存在性/读取与 `build_model` 之前**：未授权/未知 `task_type`（既非既有内置/别名任务，也未显式注册扩展任务）→ `ConfigError`，错误不依赖 checkpoint 是否存在且不创建输出；已显式授权的扩展 descriptor 先按原动作能力拒绝（缺 `predict` → `ExtensionError`；已声明 `predict` 仍报 S1-T CLI 尚未提供通用扩展执行）。内置/既有别名与无 `task_type` 默认保持原路径：`simclr`/`multi_task_classification` 等仍由 `build_predictor` 的窄矩阵拒绝，`task_type` 缺失仍先报原配置错误；共享识别复用预处理/任务别名矩阵，不以训练 `TASK_TYPES` 替代工具支持矩阵 |
| 配置模型 | 默认/演示配置已改用内置 MobileNetV3 / MiT / YOLO（检测显式 `yolo_detection`）；CLI 按同一配置构建模型，推理 API、阈值优先级与结果语义不变；旧测试模型注册无兼容层 |
| 预处理 | `image_size` / `class_names` 取 `data.image_size`（缺省 224）/ `data.classes`；`data.mean/std` 经 `resolve_preprocess_spec_from_config` 与训练/导出同源，构造 `PreprocessPipeline(spec)`；预测器与 `from_checkpoint` 复用推理库实现，CLI 不重复前后处理（`BUG-045` fixed@61fc886） |
| 阈值优先级 | 显式 CLI（新增 `--score-threshold` / `--iou-threshold` / `--mask-threshold` / `--max-detections`）> 配置 `task.{score_threshold,iou_threshold,mask_threshold,max_detections}` > 预测器默认值；只下发当前任务预测器接受的键；显式 CLI 指定了该任务不支持参数或取值非法 → `ConfigError`（`BUG-047` fixed@bea8bc3；实现 `resolve_predictor_thresholds`） |
| 输出路径 | 目录输入镜像输入相对目录：`output/<相对目录>/<stem>.json`（`--save-vis` 同样镜像 `_vis.jpg` 并建父目录）；单文件与单层目录输入保持 `output/<stem>.json`（兼容旧布局）；同一相对目录同 stem 不同扩展名（如 `a/x.jpg` 与 `a/x.png`）在写盘前 `ConfigError`，不静默覆盖（`plan_output_paths`）；`--save-json` 默认开、`--no-save-json` 关闭；stdout 打印 `[i/N] path` 与汇总 |
| 退出码 | 成功 `0`；任何未捕获异常 → traceback 且进程退出码 `1`；argparse 参数错误 `2`。完整矩阵见 `09-tools-cli.md` |
| 已知偏差 | 递归目录输出位置与 `schema_version` 已按 `BUG-047` fixed@bea8bc3 收紧（下游按旧平铺路径读取需迁移）；`DetectionPredictor` 对包装模型不剥包装（`BUG-065` open）；MaskFormer/Mask2Former full 模式（dict 输出）已按 dict 分派解码（`BUG-044` fixed@b5427bf），`semantic_logits` 概率图口径见 `04-models.md` `C-MOD-22`（`BUG-027` fixed） |

## 3. 模块级规则

| 规则 | 说明 | 关联 DR |
|---|---|---|
| 预处理单一事实来源 | 推理必须复用 `Task.build_transforms(train=False)`；不得另写 resize/normalize；`data.mean/std` → `resolve_normalization` → 任务预设 → `PreprocessSpec` → `PreprocessPipeline(spec)` 同源 | `DR-BOX-08`、`DR-MODEL-03` |
| S1-R retrieval 预处理（仅 retrieval） | `PreprocessPipeline.from_task("retrieval", ...)` 与 `resolve_preprocess_spec_from_config("retrieval", ...)` 使用与训练相同的固定 RGB/cv2 `INTER_LINEAR` 拉伸/无 crop-pad-augment/mean-std/float32 CHW 变换；`PreprocessSpec.extra` 携带完整 descriptor 与 SHA-256 指纹，与导出 sidecar/Pipeline 同源；其它任务不新增预处理别名或行为 | `C-RET-03/06`、`ADR-0020` |
| 后处理归属 | 阈值/NMS 由模型 `decode` 完成；预测器只做反变换与字段组装 | `DR-MODEL-03`、`DR-BOX-04` |
| 几何回原图 | `Results.boxes`/`mask` 恒为原图坐标/尺寸；调用方无需再缩放 | `DR-BOX-04` |
| 单图语义 | `predict` 一次一张；`predict_many` 只是便利循环，不做跨图 batch | — |
| eval/训练态 | 推理期间临时 eval 并恢复；不得永久改变模型状态 | — |
| RGB/BGR | 预处理 ndarray=RGB、可视化 ndarray=BGR，两边显式约定 | `DR-BOX-08` |
| RGB 单次归一化 | 同一管线只归一化一次；推理与训练预设必须一致 | `DR-BOX-08` |

## 4. 错误、降级与可选依赖

- 领域异常：推理层统一抛 `InferenceError`（输入类型/形状、spec 提取、Results 反序列化/未知 `schema_version`、`task_type` 为空等）；`checkpoint` 加载/结构不匹配抛 `CheckpointError`（`BUG-053` 部分收敛：`from_checkpoint` 已使用）；`topk` 非法、任务类型不支持、阈值参数非法/不被支持抛 `ConfigError`。未捕获异常由 CLI 直接冒泡（无统一退出码契约）。
- 可选依赖：`cv2`、`PIL`、`numpy`、`torch` 为推理必需；`onnxruntime` **不用于推理链路**
  （仅导出校验，见 `08-export.md`）。缺失 cv2/PIL 时导入即失败（未做降级）。
- 降级：`meta.scale` 非法时按尺寸比兜底；`Results.visualize` 对未知任务类型返回原图副本；
  `class_names` 越界时显示 id。
- 已修复（v2.1 P1 批次 `ADR-0013`）：`BUG-043`（letterbox/padding 反变换：`PreprocessMeta`
  新增 `pad_left`/`pad_top`，`BoxSyncPad` 写回 meta）、`BUG-044`（MaskFormer/Mask2Former
  full 模式 dict 输出走 decode，`Results` 语义明确）不再列为待修。
- 已修复（v2.1 P2 批次，已随 v2.0.3 本地发布）：`BUG-045`（`data.mean/std` 统一训练/导出/推理预处理，`PreprocessPipeline(spec)` 按 spec 归一化）、`BUG-047`（infer 输出镜像相对目录、同 stem 冲突写盘前 `ConfigError`、阈值优先级 CLI > `cfg.task` > 默认、Results JSON `schema_version=1` 与兼容读取）、`BUG-027`（full 模式 `semantic_logits` 概率图与 `return_probs` 口径）不再列为待修。
- 已知缺口（仍 open）：`BUG-065`（`DetectionPredictor` 未剥包装直接 `model.decode`，P2）。（`BUG-001` 的 DDP 包装模型 `decode` 已在 v2.0.2 修复，见 `ADR-0012`；推理侧 CLI 传入未包装模型不受 `BUG-065` 影响。）

## 5. 兼容性

- `Results` JSON 字段只允许**追加**；删除/改名/改 dtype 属破坏性变更（下游部署脚本依赖）。
- `PreprocessSpec.to_dict()` 已是 sidecar 契约（见 `08-export.md`）：字段名/含义变更必须同步
  `ExportResult`、`tools/export.py` 与 ADR。
- `PreprocessPipeline.from_task` 的任务别名变更影响 CLI 与导出 preprocess 推断；
  `build_predictor` 的支持任务集合是独立契约，不要把「预处理支持」当「推理支持」。
- `predict()` 的 eval/恢复语义、`from_checkpoint` 的 `strict=True` 属兼容承诺：
  放宽为 `strict=False` 会静默加载部分权重，属破坏性变更。
- v2.0.0（P4）引入本协议；历史推理脚本若无 `Results` 概念，迁移到 `Results.save`/`visualize`。
- v2.1 P1 批次（`ADR-0013`，已随 v2.0.2 发布）：`PreprocessMeta` **追加** `pad_left`/`pad_top` 字段并
  改变反变换顺序（先减 offset 再除 scale；无 padding 时数值不变）；`Results.mask` 在
  MaskFormer/Mask2Former full 模式下明确为**语义类别图**、`boxes`/`scores`/`labels` 为实例，
  可同时出现（`BUG-044` fixed@b5427bf）；full 模式推理不再崩溃。以上均为向后兼容的字段
  追加/语义澄清，但 full 模式产物语义需下游按新契约消费。
- v2.1 P2 批次（`BUG-045`/`047` fixed，已随 v2.0.3 本地发布）：`Results` JSON **追加** `schema_version=1`
  （`Results.to_dict()` 始终写入；旧版无版本 JSON 经 `Results.load` 兼容读取并 `DeprecationWarning`；
  未知/非法版本 `InferenceError`）；递归目录 infer 输出由平铺 `<stem>.json` 改为镜像相对目录
  `output/<相对目录>/<stem>.json`，单文件/单层保持旧布局，同相对 stem 冲突写盘前 `ConfigError`
  → **下游路径需迁移**；阈值优先级改为 CLI > `cfg.task.*` > 预测器默认（新增 4 个 CLI 参数）；
  自定义 `data.mean/std` 现在真正影响推理预处理（此前推理固定 ImageNet；旧 checkpoint/配置未
  记录归一化仍回退 ImageNet，历史自定义 mean/std 推理结论不可比）；full 模式 `return_probs`
  数值按语义概率图口径变化。以上已随 v2.0.3 本地发布；`CHANGELOG`/ADR 已补写。
- S1-T/task-23（已随 v2.0.3 本地发布）：infer CLI 在配置与显式 `--plugin` 加载后、checkpoint/模型前先做共享任务授权与内置/别名识别；未授权/未知扩展 `task_type` 由晚到的 `build_predictor`/checkpoint 错误改为前置 `ConfigError`；已授权缺 `predict` 仍 `ExtensionError`；内置/既有别名、无 `task_type` 默认与 `build_predictor` 支持矩阵不变。
- S1-R R1（已随 v2.0.3 本地发布）：`PreprocessSpec` 追加可选 `extra`（完整预处理描述/指纹，旧 5 字段与旧任务 sidecar 可读可验证）；仅 retrieval 新增公开预处理流水线/规格，旧 `infer.py` 支持矩阵与任务别名保持（retrieval 不接入旧通用 infer）。

## 6. 与 inventory 的一致性

- `dvisionix.inference.__init__` 公开导出：`PreprocessSpec` / `PreprocessMeta` /
  `PreprocessPipeline` / `Results` / `BasePredictor` / `ClassificationPredictor` /
  `DetectionPredictor` / `SegmentationPredictor` / `build_predictor`；`IMAGENET_MEAN` /
  `IMAGENET_STD` 只在 `dvisionix.inference.preprocess` 内公开（未顶层导出）；
  `resolve_preprocess_spec_from_config` 在 `dvisionix.inference.preprocess.__all__`（未进
  `inference.__all__`）；`RESULTS_SCHEMA_VERSION` / `validate_results_schema` 在
  `dvisionix.inference.results`（`results.__all__` 仍只有 `Results`）。
- `tools/infer.py` 是入口脚本、不属于库 API；其参数以 `09-tools-cli.md` 为准。
- 未覆盖：`inference.predictors` 的私有辅助（`_load_state_dict` / `_resolve_scale` /
  `_to_numpy`）不作为契约；`Task` 侧 `build_transforms` 由 `05-training.md` 覆盖。
