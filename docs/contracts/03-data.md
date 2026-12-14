# 数据模块 API 契约（data）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Sample` 字段 / `BaseDataset`、`CustomDataset`、`DVXDataset` 行为 / transforms / `dvx_dataset.yaml` schema / parsers / 切分不变量 / collate / presets 时**必须**同步
> 相关: [README.md](README.md)、[00-conventions.md](00-conventions.md)、`DR-BOX-*`、`DR-DATA-*`、`ADR-0004`、`ADR-0012`、`ADR-0013`、`BUG-012`/`013`/`014`/`043`/`048`/`050`/`051`/`052`（fixed）、`BUG-061`/`071`/`076`/`077`/`078`（open）、[status.md](../todo/status.md)

本契约覆盖数据层的**公开 API + 样本/规格/切分语义 + 错误与告警**。`tools/init_dataset.py`、`tools/check_dataset.py` 的 CLI 参数与退出码见 `09-tools-cli.md`；训练循环如何消费样本字段见 `05-training.md`；用户教程见 `guides/`。

## 1. 范围与稳定性

| 公开对象 | 实现位置 | 稳定性 |
|---|---|---|
| `Sample` / `ImageMode` / `ImageInfo` / `NormalizationSpec` | `dvisionix/data/sample.py:25-89` | `stable` |
| `BaseDataset` | `dvisionix/data/base.py:37-146` | `stable` |
| `CustomDataset` | `dvisionix/data/datasets/custom.py:17-53` | `stable` |
| `BaseTransform` / `TransformPipeline` / `build_transform` / `build_pipeline` | `dvisionix/data/transforms/{base,builder}.py` | `stable` |
| 原子 / 几何同步 / 标签 / 第三方 / SimCLR / 预设 pipeline 变换 | `dvisionix/data/transforms/*.py` | 原子与几何 `stable`；三个预设 pipeline 类保留旧类名（当前仍在使用，`stable`） |
| `resolve_normalization(mean=None, std=None)`（经 `dvisionix.data.transforms` 导出） | `dvisionix/data/transforms/normalization.py:63-89`；`IMAGENET_MEAN`/`IMAGENET_STD` 唯一定义于 `dvisionix/data/sample.py` | `stable`（训练/导出/推理归一化单一来源，`BUG-045` fixed@61fc886） |
| `DVXDatasetSpec` / `load_spec` / `TaskSpec` / `SplitConfig` / `ParseConfig` / `ClassTable` / `SEGMENTATION_BACKGROUND_CLASS` | `dvisionix/data/spec/{schema,classes}.py` | `stable` |
| `SampleRef` / `scan_samples` | `dvisionix/data/spec/scan.py:49-162` | `stable` |
| `SplitResult` / `build_splits` | `dvisionix/data/spec/split.py:89-135`（`SplitResult`）、`:276-480`（`build_splits`）、`:848-985`（分层键/指纹/校验） | `stable` |
| `scan_folder_per_class` / `scan_labelme` / `parse_labelme_file` / `polygons_to_mask` | `dvisionix/data/parsers/{folder,labelme,rasterize}.py` | `stable` |
| `DVXDataset` | `dvisionix/data/dvx_dataset.py:65-445` | `stable` |
| `detection_collate` / `segmentation_collate` / `build_dataset` | `dvisionix/data/{collate,__init__}.py` | `stable` |
| 公开数据集预设类（清单见 `C-DATA-13`） | `dvisionix/data/presets.py` | `stable`（数据加载行为；已知缺陷见 `C-DATA-13` 说明与文末已知边界） |

不覆盖：`_` 前缀内部函数、样本在模型/任务中的消费方式、CLI 行为。`dvisionix.data` 顶层只导出部分对象；其余需从 `dvisionix.data.spec` / `dvisionix.data.parsers` / `dvisionix.data.presets` 导入。

## 2. 公开 API

### 2.1 `Sample` 协议

#### C-DATA-01 `Sample` 协议与元信息结构

| 项 | 内容 |
|---|---|
| 签名 | `Sample(dict)`；类属性 `KNOWN_KEYS` / `EXTENDED_KEYS`；`sample.unknown_keys() -> list[str]`；点号读写 `sample.image` |
| 输入 | 任意样本字典；已知字段 `image`（numpy uint8 `(H,W,C)` RGB / 路径 str / Tensor）、`label`（分类 int）、`boxes`（检测 `(N,4)` float32 xyxy 绝对像素）、`labels`（检测 `(N,)` int64）、`mask`（分割 `(H,W)` int64）、`meta`（dict，可选）；扩展字段 `image1`/`image2`/`panoptic`/`instance_masks`/`instance_labels`/`depth`/`keypoints`/`task` 不告警 |
| 输出 | 数据集/变换 **返回普通 dict**（不是 `Sample` 实例）；`unknown_keys()` 返回契约外字段名（以下划线开头的内部字段忽略） |
| 异常 | 点号访问不存在的键 → `AttributeError`；`Sample` 本身不做类型校验 |
| 约束 | 字段名拼写错误不会被任何内置组件消费；`BaseDataset` 对每个未知字段名只告警一次（见 `C-DATA-02`）；自定义字段应加入 `EXTENDED_KEYS`。`image` 是唯一必填字段；检测 `boxes` 与 `labels` 必须一一对应（`DR-BOX-01`） |
| 实现位置 | `dvisionix/data/sample.py:32-70` |

同模块还导出三个元信息数据结构（不参与数据集主链路，供自定义 pipeline/推理元数据复用）：`ImageInfo(height, width, channels=3, mode=ImageMode.RGB)`、`NormalizationSpec(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225), scale=1/255)`、`ImageMode`（`rgb`/`bgr` 字符串枚举；数据集输出按 RGB 约定，见 `DR-BOX-08`）。

### 2.2 `BaseDataset`

#### C-DATA-02 `BaseDataset`

| 项 | 内容 |
|---|---|
| 签名 | `BaseDataset(samples: Sequence[dict], transforms=None, load_image: Optional[Callable[[dict], np.ndarray]] = None, collate_fn: Optional[Callable] = None, return_meta: bool = False)`；注册键 `BaseDataset` / `base_dataset`；类属性 `task_type = ""` |
| 输入 | `samples` 每项至少含 `image`（路径 / numpy / Tensor）；`transforms` 可为 `TransformPipeline`、任意 `sample -> sample` 可调用或 None；`load_image` 覆盖默认读图；`collate_fn` 显式优先、缺省回退子类类级属性（仅存储，`DataLoader` 不会自动注入）；`return_meta=True` 时保留 `meta` 字段（**仅编程 API**：配置 `data.return_meta` 已被拒绝，`BUG-050`） |
| 输出 | `len(ds) == len(samples)`；`ds[i]` 返回 dict：`image` 必为 numpy/Tensor（路径已读成 RGB uint8 `(H,W,C)`），按任务含 `label` / `boxes`+`labels` / `mask`，经 transforms 处理（`mask` 从路径读入时是 cv2 灰度数组，`long` 契约由 `MaskToTensor`/`ToTensor` 保证） |
| 异常 | `FileNotFoundError`（图片/掩码路径不可读，裸异常）；`TypeError`（`image` / `mask` 类型不支持，裸异常）；transforms 自身异常原样抛出 |
| 约束 | **collate 约定**：显式 `collate_fn` 参数优先；缺省时回退子类**类级**属性（`type(self)` 走描述符并解包 `staticmethod`），因此公开数据集预设的检测/分割 `collate_fn` 可用（`BUG-008` fixed@b0dd1ee）。`DataLoader` 不会自动读取该属性，使用方仍须显式 `DataLoader(..., collate_fn=ds.collate_fn)`。`mask` 只在值是路径 str 时才自动读取；`image` 为 ndarray/Tensor 时原样传入 transforms。未知字段告警只针对契约外字段名 |
| 实现位置 | `dvisionix/data/base.py:37-146` |

### 2.3 `CustomDataset`

#### C-DATA-03 `CustomDataset`

| 项 | 内容 |
|---|---|
| 签名 | `CustomDataset(samples: List[dict], transforms=None, task_type: str = "classification", collate_fn: Optional[Callable] = None, return_meta: bool = False)`；注册键 `CustomDataset` / `custom` |
| 输入 | 内存样本列表（非空）；`task_type` 决定自动 collate；`collate_fn` 显式传入时优先级最高 |
| 输出 | 继承 `BaseDataset` 的全部行为；`self.task_type = task_type`（可被上层按任务取预设 pipeline）；无 `data_type` 属性（训练任务↔数据契约校验会跳过，见 `05-training.md`） |
| 异常 | 空 `samples` → 裸 `ValueError`；collate 不可调用 → 裸 `TypeError` |
| 约束 | collate 注入顺序：显式 `collate_fn` > `task_type=="detection"` → `detection_collate` > `"segmentation"` → `segmentation_collate` > `None`（PyTorch 默认）；这是**唯一**自动注入 collate 的公开数据集类 |
| 实现位置 | `dvisionix/data/datasets/custom.py:27-53` |

### 2.4 变换基类与管线

#### C-DATA-04 变换基类与管线

| 项 | 内容 |
|---|---|
| 签名 | `BaseTransform`：`__call__(sample: Sample) -> Sample`（抽象）、类属性 `name: str = ""` / `provides_normalization: bool = False`；`TransformPipeline(transforms: Optional[Sequence[Any]] = None)`、`append(transform)`、`__call__` / `__len__` / `__iter__`；`build_transform(spec)`（实例/字符串/字典）；`build_pipeline(specs)` |
| 输入 | 原子变换 **就地修改并返回同一个 sample dict**；pipeline 元素可为实例、配置字典（`{"type": ...}`）或注册名字符串（字符串按无参构建） |
| 输出 | pipeline 的 `provides_normalization` 为其子变换聚合值；`build_transform` 返回 `BaseTransform` / `TransformPipeline` 实例 |
| 异常 | `NotImplementedError`（直接调用基类）；`ValueError`（pipeline 中 >1 个变换声明 `provides_normalization`，消息列出类名）；`TypeError`（`build_transform` 不支持的类型） |
| 约束 | 变换**按字段缺失则跳过**（如无 `boxes` 的样本经过几何变换不报错），但 `image` 缺失时通常直接 `KeyError`；`provides_normalization` 只用于「禁止重复归一化」，`BaseDataset` **不消费**该标记（旧 docstring 说 dataset 会检查，已过时）；pipeline 不会自动追加 `ToTensor`，需要显式配置 |
| 实现位置 | `dvisionix/data/transforms/base.py:22-98`；`dvisionix/data/transforms/builder.py:17-38` |

归一化参数单一来源（`BUG-045` fixed@61fc886）：`data.mean/std` 经 `resolve_normalization(mean, std)` 解析（`None` → ImageNet 默认值；显式值必须为长度 3 的有限数值序列、`std` 必须为正，否则 `ConfigError`），再由内置 Task 的 `build_transforms(train=..., image_size=..., mean=..., std=...)` 透传到三个预设 pipeline 的 `ImageNormalize`；`PreprocessSpec.from_pipeline` / 导出 sidecar / 推理 `PreprocessPipeline(spec)` 均从同一解析结果与预设流水线提取。`PreprocessPipeline(spec)` 未显式给 pipeline 时按 `spec.mean/std` 构建任务预设（不再固定用 ImageNet 默认值）。旧 checkpoint/配置未记录归一化时回退 ImageNet（schema 未新增字段）。

### 2.5 内置变换

#### C-DATA-05 内置变换表

| 类（注册键） | 签名 / 默认值 | 行为与异常 |
|---|---|---|
| `ImageResize`（`image_resize`） | `size=(224,224)` | 仅 image 缩放；无盒子/mask 同步（用 `BoxSyncResize`） |
| `RandomHorizontalFlip`（`random_hflip`） | `p=0.5` | 仅 image 水平翻转 |
| `RandomVerticalFlip`（`random_vflip`） | `p=0.5` | 仅 image 垂直翻转 |
| `RandomCrop`（`random_crop`） | `size=(224,224)`, `on_small="error"` | 仅 image 裁剪；尺寸不足按 `error`/`pad`/`resize` 处理，非法策略或过小 → `ValueError`；不处理盒子 |
| `CenterCrop`（`center_crop`） | `size=(224,224)`, `on_small="error"` | 同上，中心裁剪 |
| `ColorJitter`（`color_jitter`） | `brightness=0.0`, `contrast=0.0`, `saturation=0.0` | 仅 image；按幅度 >0 才启用对应扰动；输出 uint8 |
| `ImageNormalize`（`normalize`） | `mean=(0.485,0.456,0.406)`, `std=(0.229,0.224,0.225)`, `scale=1/255` | 仅 image，`float32 (H,W,C)` 输出；`provides_normalization=True`；预设 pipeline 的 `mean/std` 由 `resolve_normalization` 解析后传入（`BUG-045`） |
| `ToTensor`（`to_tensor`） | `keys=("image",)` | 只转换 `keys` 中存在的 ndarray：`mask` 一律转 `long`（与输入类型无关）；非 mask 的 3 维数组 → `(C,H,W)` float32；2 维键保持 dtype，2 维 `image` 转 float32 |
| `BoxSyncResize`（`box_sync_resize`） | `size=None`, `max_size=None`（**至少给一个**） | 同步缩放 image / boxes（clamp + 丢弃退化框）/ mask（最近邻）；写 `meta.scale` / `meta.original_size`；两者皆 None → `ValueError`；boxes/labels 长度不一致 → `ValueError` |
| `BoxSyncRandomHorizontalFlip`（`box_sync_random_hflip`） | `p=0.5` | 同步翻转 image / boxes（`x' = W - x`）/ mask，不写 meta |
| `BoxSyncRandomCrop`（`box_sync_random_crop`） | `size`, `on_small="error"` | 同步裁剪 image / boxes（平移 + clamp + 丢弃退化框）/ mask；`on_small` 只支持 `error`/`pad`，`"resize"` → `ValueError`；过小 → `ValueError` |
| `BoxSyncPad`（`box_sync_pad`） | `size`, `pad_value=0`, `mask_value=0`, `pad_left=0`, `pad_top=0` | 右下 pad（可把部分 padding 放到左/顶实现非对称 letterbox），boxes 坐标不变、mask 用 `mask_value` 填充；**把实际 padding 偏移写回 `sample["meta"]` 的 `pad_left`/`pad_top`**，前面没有 resize 时同时补 `scale=(1,1)` 与 `original_size`（`BUG-043` fixed@b73e63f）；`pad_left`/`pad_top` 为负或超过该轴实际所需 padding → `ValueError`；已足够大时原样返回 |
| `LabelToTensor`（`label_to_tensor`） | — | `label` → `torch.long`；缺失或已是 Tensor 时跳过 |
| `BoxesToTensor`（`boxes_to_tensor`） | — | `boxes` → float32 Tensor、`labels` → long Tensor；缺失跳过 |
| `MaskToTensor`（`mask_to_tensor`） | — | `mask` 强制 `long`；浮点非整值 / `ndim` 非 2/3 / 负值 → `ValueError` |
| `AlbumentationsWrapper`（`albumentations`） | `albu_transforms, is_detection=False, is_segmentation=False, bbox_format="pascal_voc"` | 惰性导入 `albumentations`（缺失 → `ImportError` + 安装提示）；仅在对应开关为 True 时处理 boxes/labels 或 mask |
| `SimCLRTransforms`（`simclr_transforms`） | `image_size=64`, `train=True`, `mean=ImageNet`, `std=ImageNet`, `jitter=0.4` | 输出 `image1` / `image2`（`(C,H,W)` float，已归一化）；`provides_normalization=True`；不影响 `image` |
| `ClassificationTransforms`（`classification_transforms`） | `train=True`, `image_size=224`, `mean`, `std` | 预设管线（兼容旧 API 类名）；train：1.1× resize → crop → hflip → jitter → normalize → ToTensor + LabelToTensor；内置 Task `build_transforms(mean=, std=)` 透传配置归一化 |
| `DetectionTransforms`（`detection_transforms`） | `train=True`, `image_size=640`, `mean`, `std` | 预设管线（兼容旧 API 类名）；train：1.1× BoxSyncResize → BoxSyncHFlip → BoxSyncRandomCrop → normalize → ToTensor(image) → BoxesToTensor；同样透传 `mean/std` |
| `SegmentationTransforms`（`segmentation_transforms`） | `train=True`, `image_size=512`, `mean`, `std` | 预设管线（兼容旧 API 类名）；BoxSyncResize →（train: 翻转/抖动）→ normalize → ToTensor(image) → MaskToTensor；同样透传 `mean/std` |
| `resolve_normalization`（函数，非 TRANSFORMS 键） | `(mean=None, std=None) -> (mean_tuple, std_tuple)` | 归一化唯一入口（`BUG-045` fixed@61fc886）：`None` 回退 ImageNet；长度≠3 / 非数值 / bool / 非有限 / `std<=0` → `ConfigError`（hint 指出 RGB 顺序 3 数值）；训练、sidecar、推理共用 |

实现位置：`dvisionix/data/transforms/image.py:22-248`（原子 image）、`dvisionix/data/transforms/geometric.py:90-238`（几何同步）、`dvisionix/data/transforms/labels.py:13-81`（标签）、`dvisionix/data/transforms/third_party.py:25-89`、`dvisionix/data/transforms/simclr.py:16-107`、`dvisionix/data/transforms/__init__.py:87-158`（预设 pipeline）。

### 2.6 `dvx_dataset.yaml` v1 字段总表

#### C-DATA-06 `dvx_dataset.yaml` v1 字段总表

顶层字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `version` | int | 必填 | 只支持 `1`，其它值 `DatasetSpecError` |
| `data_type` | str | 必填 | `classification` / `multi_task_classification` / `detection` / `segmentation` |
| `layout` | str | 必填 | `folder_per_class` / `labelme`；组合合法：分类两类 ↔ `folder_per_class`，检测/分割 ↔ `labelme` |
| `root` | str | `"."` | 相对 spec 文件所在目录解析（也支持绝对路径）；必须是**存在且为目录** |
| `classes` | list[str] | 非多任务必填 | 非空、不重名、顺序即 label id；多任务**不得**同时给出。**`data_type=segmentation` 时强制 `classes[0] == "__background__"`**（公开常量 `SEGMENTATION_BACKGROUND_CLASS`；栅格化背景固定填 0，0 号必须是背景类，违反抛 `DatasetSpecError` 并带 hint） |
| `tasks` | list[task] | 仅多任务必填 | 非空；每项 `{name, path, classes}`：`name` 唯一、`path` 非空、`classes` 非空且不重名 |
| `splits` | mapping | 不配置切分 | 见下表；不写时 `DVXDataset` 无法自动切分（除非传 `split_result`） |
| `parse` | mapping | 见下表 | 扫描/解析行为 |
| `seg_mode` | str | `semantic` | `semantic` / `query`；仅 segmentation 可设非默认值；**`query` 未实现** |
| `ignore_index` | int | `255` | 分割 **void 像素值**：`parse.labelme.void_labels` 命中的多边形状在 `DVXDataset` 取样本时以该值覆盖栅格化结果（`BUG-014` fixed@971fa13）；没有 void 标注时掩码不出现该值（背景仍为 0），非分割数据集仅校验/展示。默认 255 |

`splits` 字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `mode` | str | `ratio` | `ratio` / `list` / `dir` |
| `ratio` | mapping | `{train: 0.8, val: 0.2}` | 键 ⊆ `{train,val,test}`；必须含 `train`；非负；总和 = 1（容差 `1e-6`） |
| `seed` | int | `42` | ratio 模式的确定性来源 |
| `stratify` | str / null | `class`（分类/多任务）/ `none`（检测、分割） | 可选 `class` / `none`；只对 ratio 生效。`BUG-051` fixed@62a5ed9：检测 `class` 按 `("det", 主类, min(框数, 4))` 分层（主类=出现最多的类别，同票取较小 class id；空标注归 `("det", "__empty__", 0)`）；检测缺 `labels` / 分割无类别标签的样本归 `__unlabeled__` 并产生 warning（对这部分等价随机）；检测/分割默认仍为 `none` |
| `list_file` | str | 无 | mode=list 必填；JSON/YAML 清单，相对 spec 文件所在目录（或绝对路径） |
| `dir_map` | mapping | 无 | mode=dir 必填；`{split: 相对目录}`，必须含 `train`；相对 `root`（多任务相对每个 `task.path`），不能绝对路径 |
| `group_by` | str / null | `None` | `BUG-013` fixed@7498318：group/session 感知切分的分组依据，可选 `dir` / `filename` / `meta`；`None` 表示不分组（旧行为，近重复仍可能跨 split）。ratio 模式按 group 整组分配；dir/list 模式只做跨 split 审计并产生 warning（不改变归属） |
| `group_regex` | str / null | `None` | 仅与 `group_by` 同时出现：`filename`/`dir` 模式是正则（取首个捕获组，无捕获组取整段匹配），`meta` 模式是 `SampleRef.meta` 字段名；不带 `group_by` 单独写 → `DatasetSpecError` |

`parse` 字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `recursive` | bool | `true` | `false` 时 folder 只看 `<base>/<class>/*`，labelme 只看 `root` 本层 |
| `image_ext` | list[str] | `(.jpg,.jpeg,.png,.bmp)` | 非空；小写比较；缺前导点自动补全并告警 |
| `labelme.ignore_labels` | list[str] | `[__ignore__, __background__]` | 在未知标签检查**之前**丢弃（不计 skip）；这些标签**不**产生 void 像素（像素保持背景 0） |
| `labelme.void_labels` | list[str] | `[__ignore__]` | `BUG-014` fixed@971fa13：命中这些标签的多边形不再丢弃，而是记录到 `SampleRef.ignore_segments`，取样本时以 `spec.ignore_index` 覆盖类别掩码（void 优先、后写覆盖先写）；该标签不做类别映射、不参与未知类别检查。**优先于** `ignore_labels`：同时出现在两者中的标签按 void 处理 |
| `labelme.image_data` | str | `ignore` | `ignore`（容忍并计数/告警）/ `error`（直接报错） |
| `labelme.image_size_check` | str | `error` | `BUG-052` fixed@8317b81：JSON 声明尺寸（`imageWidth/imageHeight`）与图片实际尺寸（PIL 读头，失败回退 cv2）不一致时的处理——`error`（默认，扫描期抛 `AnnotationError`，含声明/实际尺寸与修标 hint）/ `warn`（汇总一次 `UserWarning`，每样本 `SampleRef.meta["image_size_mismatch"]={"declared":[H,W],"actual":[H,W]\|None}`）/ `ignore`（不读图片尺寸，保留旧行为）。一致或未声明（缺失尺寸走读图兜底并告警）时 `meta` 为 None。默认由「可训练」收紧为「扫描期报错」（存量错标数据需修标或显式 `warn`/`ignore`） |
| `labelme.shape_types` | mapping | `{rectangle: detection, polygon: segmentation}` | 值 ∈ `detection`/`segmentation`；至少一种形状匹配当前 `data_type`，否则扫描时 `DatasetSpecError` |
| `labelme.pred_score_field` | str | `pred_score` | `BUG-012` fixed@41fed1d：自动标注置信度字段名（非空字符串）；取形状的该字段做阈值过滤，值必须为 `[0,1]` 内有限数值否则 `AnnotationError` |
| `labelme.pred_score_min` | float / null | `None` | `BUG-012` fixed@41fed1d：伪标签置信度阈值；`None`（默认）=不过滤（历史行为不变）；低于阈值的形状**整条丢弃**（矩形/多边形一致），单独记入 `meta.pseudo_dropped`（不算 skip）。**已知缺口**：`pred_score_min=None` 时仍强制校验 `pred_score∈[0,1]`，历史 0–100 分数或非数值标注在默认路径直接 `AnnotationError`（`BUG-061` open）；阈值语义/审计不足（过滤后空 GT 与原本空不区分、缺 per-split/per-class 伪标签构成，`BUG-078` open） |

未知字段只发 `UserWarning`（不中断解析）。`version` 非 1、非法枚举、类型错、ratio 不合法等一律 `DatasetSpecError` 且必须带 `hint`。实现位置：`dvisionix/data/spec/schema.py:55-240`（枚举/白名单/数据类默认值）、`:241-309`（`from_yaml` 解析）、`:310-733`（校验，含 group/pred_score/void/image_size_check 规则）。

### 2.7 `DVXDatasetSpec` 与 `load_spec`

#### C-DATA-07 `DVXDatasetSpec` 与 `load_spec`

| 项 | 内容 |
|---|---|
| 签名 | `load_spec(path: str) -> DVXDatasetSpec`（= `DVXDatasetSpec.from_yaml`）；`spec.validate() -> None`；`spec.class_names(task: Optional[str] = None) -> list[str]`（副本）；`spec.num_classes(task=None) -> int`；`spec.resolve_root() -> str`；数据类字段 `version` / `data_type` / `layout` / `root`（from_yaml 后为绝对路径）/ `classes` / `tasks` / `splits` / `parse` / `seg_mode` / `ignore_index` / `spec_path` |
| 输入 | `path` 可为 str / os.PathLike（相对当前工作目录）；`class_names`/`num_classes` 对多任务必填 `task`，对单任务必须为 None |
| 输出 | 校验通过的 spec；`resolve_root()` 把相对 root 解析为绝对路径（基准 = spec 文件目录；手工构造无 `spec_path` 时用 cwd）；`ParseConfig` 增 `labelme_image_size_check` 字段（默认 `error`） |
| 异常 | 全部问题 `DatasetSpecError`（文件不存在/YAML 语法/顶层非 mapping/缺必填/非法枚举/类型错/ratio 错/root 不存在/tasks 与 classes 互斥等），消息含 `hint`；`class_names` 传入未知/缺失 task → `DatasetSpecError` |
| 约束 | `from_yaml` 只支持 version 1；`tasks` 仅多任务可用、多任务不得有顶层 `classes`；`ignore_index` 只校验 int；`SplitConfig` / `ParseConfig` / `TaskSpec` 也可手工构造后 `validate()` |
| 实现位置 | `dvisionix/data/spec/schema.py:110-618` |

### 2.8 `SampleRef`、`scan_samples` 与 `ClassTable`

#### C-DATA-08 `SampleRef`、`scan_samples` 与 `ClassTable`

| 项 | 内容 |
|---|---|
| 签名 | `SampleRef`（dataclass：`image_path`（绝对）/ `rel_path`（相对 root 的 posix）/ `task` / `label` / `boxes` / `labels` / `segments`（`list[(P,2) float32]`）/ `segment_labels` / `ignore_segments`（void 多边形，`BUG-014`）/ `ann_path` / `image_size=(H,W)` / `meta`）；`scan_samples(spec, subdir: Optional[str] = None) -> list[SampleRef]`；`ClassTable(names: Sequence[str])` 及 `index` / `name` / `to_list` / `has` / `__len__` / `__contains__` |
| 输入 | `spec` 必须是 `DVXDatasetSpec`；`subdir` 仅 `folder_per_class` 生效（labelme 传入 → `DatasetSpecError`）；`ClassTable(names)` 顺序即 label id |
| 输出 | `scan_samples` 返回按 `rel_path` **升序**、`rel_path` 全局唯一的样本引用列表（与 split 无关）；`ClassTable.index(name)` → label id，`name(index)` → 类别名 |
| 异常 | `DatasetSpecError`（spec 不合法 / layout 不支持 / ClassTable 构造非法：传了字符串、空名、重名等）；`AnnotationError`（目录缺失、同 stem 多格式冲突、扫描到 root 之外、重复 `rel_path`、未知类别查询、类别下标越界） |
| 约束 | `scan_samples` 开头会再调用一次 `spec.validate()`；扫描**只读**磁盘、不移动文件；folder 布局按「最近的类别祖先目录」归属；labelme 布局只按 `spec.data_type` 保留匹配形状；多任务按 `spec.tasks` 逐任务扫描 |
| 实现位置 | `dvisionix/data/spec/scan.py:49-162`；`dvisionix/data/spec/classes.py:34-133`；`dvisionix/data/parsers/folder.py:49-120` |

### 2.9 `SplitConfig` / `SplitResult` / `build_splits` 与切分不变量

#### C-DATA-09 `SplitConfig` / `SplitResult` / `build_splits` 与切分不变量

| 项 | 内容 |
|---|---|
| 签名 | `SplitConfig(mode="ratio", ratio={"train":0.8,"val":0.2}, seed=42, stratify=None, list_file=None, dir_map=None, group_by=None, group_regex=None)`；`SplitResult(splits: dict[str,list[int]], stats: dict, mode: str, seed: Optional[int], fingerprint: Optional[str] = None, sample_count: Optional[int] = None)` + `save(path)` / `load(path)` / `summary()`；`build_splits(refs, config: SplitConfig\|Mapping\|None, spec) -> SplitResult` |
| 输入 | `refs` 为 `scan_samples` 输出（下标指向该列表）；`config=None` 回退 `spec.splits`；Mapping 会被 `SplitConfig(**mapping)` 转换；`mode` ∈ ratio/dir/list |
| 输出 | `SplitResult.splits`：split 名 → **升序**下标列表；`stats = {total, splits: {name: {count, per_class}}, warnings, groups?}`（`per_class` 仅分类类数据集，键为类别名或 `task:class`；配置 `group_by` 或做 group 审计时额外有 `groups`：group 总数、各 split 的 group 数、`cross_split` 组数与样本数、示例）；`SplitResult.fingerprint` = `sha256:<64 hex>`（按 `refs` 顺序对 `rel_path` 序列求哈希，`BUG-051` fixed@62a5ed9）、`sample_count` = 切分时样本总数；`summary()` 人类可读摘要 |
| 异常 | `SplitError`（空 refs / 缺切分配置 / 非法 mode/ratio/seed/stratify / 样本数少于切分数 / dir_map 未覆盖 / 清单缺失或重复或多出 / 最终重叠或未覆盖 / ratio+group_by 同 group 跨 split / save/load IO 或结构错误） |
| 约束 | **三不变量**：各 split 下标互不重叠、完整覆盖 `[0, len(refs))`、`train` 非空（ratio 为空时从样本最多的其它 split 移动 1 个并记 warning，无可移动则报错）。ratio 确定性：先按 `rel_path` 排序、再用 `random.Random(seed)` 打乱，输入顺序不影响结果；配额用最大余数法。`stratify=class` 按 label / `(task,label)` 分层；**检测**按 `("det", 主类, min(框数, 4))` 分层、空标注 `("det", "__empty__", 0)`；检测缺 labels / 分割样本归 `__unlabeled__` 并告警（`BUG-051` fixed@62a5ed9）。**group 语义（`BUG-013` fixed@7498318）**：`group_by` 非空时 ratio 模式按 group 整组贪心分配（同 group 不跨 split），提取不到 group 键报 `SplitError`；dir/list 模式**不改变**用户归属，只把跨 split group 计入 `stats["groups"]["cross_split"]` 并产生 warning。**加载/使用校验（`BUG-051` fixed@62a5ed9）**：`build_splits` 写入 `fingerprint` 与 `sample_count`；`SplitResult.load` 校验结构/非负/整数/`fingerprint` 格式与 `sample_count`；`DVXDataset` 使用外部 `split_result` 时调用 `_check_split_result_against_refs`：新格式样本数或指纹不符 → `SplitError`；旧格式 `stats["total"]`（或 `sample_count`）不符 → `SplitError`，同数 → 放行并 warning，无 total → 保留越界/重复校验并 warning |
| 实现位置 | `dvisionix/data/spec/split.py:89-135`（`SplitResult`）、`:142-258`（`load`）、`:276-317`（`build_splits` 分派）、`:318-558`（ratio/dir/list 构建与 group 分配）、`:369-445`（ratio+group 分配）、`:848-910`（分层键/`__unlabeled__` 告警）、`:911-985`（指纹/`_check_split_result_against_refs`）、`:1010-1185`（`_finalize` 三不变量 + group 统计 + 指纹写入）；`dvisionix/data/spec/grouping.py:213-320`（group 键解析/审计） |

### 2.10 labelme 解析与栅格化

#### C-DATA-10 labelme 解析与栅格化

| 项 | 内容 |
|---|---|
| 签名 | `scan_labelme(root: str, spec: DVXDatasetSpec, class_table: ClassTable) -> list[SampleRef]`；`parse_labelme_file(json_path, class_table, ignore_labels, allowed_shape_types, pred_score_field="pred_score", pred_score_min=None) -> tuple[list[np.ndarray], list[int], list[int], int]`；`polygons_to_mask(polygons, labels, height, width, background=0) -> np.ndarray` |
| 输入 | 图片与 `<stem>.json` 同目录同名；`shape_types` 决定保留类型；`parse_labelme_file` 的 `allowed_shape_types` 由调用方给出；`pred_score_*` 与 `image_size_check` 来自 `spec.parse.labelme`；**`parse_labelme_file` 单文件 API 不校验图像尺寸**（尺寸一致性只在 `scan_labelme` 扫描路径） |
| 输出 | `scan_labelme`：按 rel_path 升序的 `SampleRef`（detection 填 `boxes`/`labels`，segmentation 填 `segments`/`segment_labels` + `ignore_segments`；meta 含 `skipped_shapes` / `shape_count` / `image_data_present` / `ignore_segment_count` / `pseudo_total` / `pseudo_dropped` / `image_size_mismatch`（不一致明细或 None））。`parse_labelme_file` 返回四元组 `(多边形列表, 多边形类别 id 列表, 矩形框类别 id 列表, 跳过形状数)`——**不返回框坐标**（框坐标只在 `scan_labelme` 中填入 `SampleRef.boxes`），void 多边形与低分伪标签都不出现在返回值中、只单独计数。`polygons_to_mask`：`(H,W)` **int64** 掩码，背景填 `background`（默认 0），后写多边形覆盖先写，坐标先 clip 再四舍五入 |
| 异常 | `AnnotationError`（JSON 缺失/损坏/顶层非 mapping/shapes 非法/points 非法/NaN/未知 label/内嵌 `imageData` 且 `image_data=error`/矩形顶点不足/多边形形状非法/轮廓与 labels 数量不一致/尺寸或类别 id 超出 int32/置信度字段值非 [0,1] 内有限数值等；**`image_size_check=error` 时声明尺寸与实际尺寸不一致或实际尺寸不可读**，消息含 JSON 路径、声明/实际尺寸与修标 hint）；`DatasetSpecError`（data_type 非检测/分割、shape_types 无匹配形状、labelme 布局传 `subdir`、非法 `image_size_check`） |
| 约束 | 缺失同名 JSON 的**图片跳过**，扫描结束只发一次聚合 `UserWarning`（数量 + 最多 10 个示例）；`"shapes": []` 是合法负样本（伪标签全部低于阈值后同样退化为负样本）；`ignore_labels` 在未知标签检查前丢弃；`void_labels`（默认 `__ignore__`）命中的形状保留为 `SampleRef.ignore_segments`（`BUG-014` fixed@971fa13），优先于 `ignore_labels`；其它形状计入跳过数；低于 `pred_score_min` 的形状整条丢弃、单独记 `pseudo_dropped`、不计入 skip（`BUG-012` fixed@41fed1d）；隐藏目录/文件跳过；`recursive=false` 只看 root 本层；`imageWidth`/`imageHeight` 缺失时读图兜底并告警。**尺寸一致性（`BUG-052` fixed@8317b81）**：`image_size_check` 默认 `error` → 声明尺寸与实际不一致（或实际尺寸不可读）立即 `AnnotationError`；`warn` → 每个样本记 `meta["image_size_mismatch"]`，扫描结束汇总一次 `UserWarning`（最多 5 个示例）；`ignore` → 不读取图片尺寸、保留旧行为。`tools/check_dataset.py` 即使 spec 为 `error`/`ignore` 也以 `warn` 扫描并把不一致计入 `errors`（exit 1）。`parse_labelme_file` 对文件缺失直接报错（与目录扫描不同），且不做尺寸校验。**已知缺口**：`pred_score_min=None` 仍校验 `pred_score∈[0,1]`（`BUG-061` open）；阈值过滤后的审计口径不足（`BUG-078` open） |
| 实现位置 | `dvisionix/data/parsers/labelme.py:127-176`（`parse_labelme_file`）、`:178-345`（`scan_labelme`/聚合告警）、`:346-713`（形状/尺寸/置信度/`_verify_image_size`/`_image_size_mismatch_message` 辅助）；`dvisionix/data/parsers/rasterize.py:43-139` |

### 2.11 `DVXDataset`

#### C-DATA-11 `DVXDataset`

| 项 | 内容 |
|---|---|
| 签名 | `DVXDataset(spec: str \| os.PathLike \| DVXDatasetSpec, split: str = "train", transforms=None, task: Optional[str] = None, split_result: Optional[SplitResult] = None)`；`__getitem__(index) -> dict` |
| 输入 | `spec` 路径或已加载对象；`split` 必须在切分结果中；`task` 仅多任务分类可用且必须是已声明任务名；`split_result` 给定时**不重算**切分（下标指向本次扫描的 refs） |
| 输出 | 只读属性：`spec` / `split` / `data_type` / `classes`（多任务为 None）/ `task_names`（非多任务为 None）/ `num_classes`（多任务为 None）/ `task_num_classes`（非多任务为 None）/ `ignore_index`（来自 `spec.ignore_index`，分割 void 像素值）/ `refs`（副本）/ `split_result`；样本字段见 `C-DATA-06` 的 data_type 表：`image` 必为已加载的 numpy/Tensor，分类 `label: int`，多任务 `label: int` + `task: str`，检测 `boxes: float32 (N,4)` xyxy + `labels: int64 (N,)`（空标注 `(0,4)`/`(0,)`），分割 `mask: int64 (H,W)` |
| 异常 | `DatasetSpecError`（spec 类型非法/spec 校验失败/task 参数用错或未知）；`AnnotationError`（扫描期数据问题）；`SplitError`（split 名非法/切分缺失或下标非法/`split_result` 类型错/**样本指纹或样本数与当前扫描不一致**）；`DatasetError`（样本缺 label、boxes 与 labels 数量不一致、不支持 data_type、掩码尺寸无法确定） |
| 约束 | 构造期执行 `validate → scan_samples → build_splits`（传入 `split_result` 时不重算，先按 `C-DATA-09` 校验指纹/样本数：不符抛 `SplitError`，旧格式同数放行并告警）；分割掩码**取样本时按需栅格化**（背景 0，`ignore_segments` 以 `spec.ignore_index` 覆盖，void 优先；`BUG-014` fixed@971fa13），不缓存；默认 `collate_fn`：detection→`detection_collate`、segmentation→`segmentation_collate`、其它 None（仍需显式传给 `DataLoader`）；**未注册进 `DATASETS`**（`DR-DATA-11`）；`task` 过滤后为空只告警不报错 |
| 实现位置 | `dvisionix/data/dvx_dataset.py:65-445`（构造校验与指纹检查 `:118-126`） |

### 2.12 collate 与 `build_dataset`

#### C-DATA-12 collate 与 `build_dataset`

| 项 | 内容 |
|---|---|
| 签名 | `detection_collate(batch: List[dict]) -> dict`；`segmentation_collate(batch: List[dict]) -> dict`；`build_dataset(cfg: Dict[str, Any])`（= `DATASETS.build(dict(cfg))`） |
| 输入 | batch 为样本 dict 列表，**要求 image/mask 已是张量**（collate 内部 `torch.stack`） |
| 输出 | detection：`{"image": (B,C,H,W), "boxes": list[(N,4)], "labels": list[(N,)]}`；segmentation：`{"image": (B,C,H,W), "mask": (B,H,W)}`；两者在首个样本含 `meta` 时附带 `meta: list` |
| 异常 | 无自定义校验：字段缺失 → 裸 `KeyError`；尺寸不一致 → torch `RuntimeError`/`ValueError` |
| 约束 | 检测/分割必须用专用 collate；分类/多任务用 PyTorch 默认 collate。`DataLoader` 不会自动使用 `dataset.collate_fn`：编程式使用必须显式传入；`tools/train.py` 会读取 `getattr(ds, "collate_fn", None)` 传入（`DR-BOX-09`） |
| 实现位置 | `dvisionix/data/collate.py:16-39`；`dvisionix/data/__init__.py:112-114` |

### 2.13 公开数据集预设

#### C-DATA-13 公开数据集预设

| 注册键 | 构造签名 | 任务 / 自动 collate | 说明 |
|---|---|---|---|
| `ImageFolderDataset` / `imagefolder` | `(root, train=None, split=None, transforms=None, **kwargs)` | 分类 / None | `root/<split>` 存在则用其下类别目录；`split` 缺省由 `train` 推导（`True→train`、`False→val`），显式 `split` 优先；扁平布局 `root/<class>/*` 仅训练侧可用，验证侧报 `FileNotFoundError` 而不是同源回退（`BUG-007` fixed@6b45ae8）；`self.classes` = 排序后的目录名，label = 目录下标 |
| `CIFAR10Dataset` / `cifar10` | `(root="./data", train=True, download=True, transforms=None, **kwargs)` | 分类 / None | torchvision 懒加载 + 自动下载；`train` 直接决定 train/val；把样本转存为 `<root>/cifar10_cache/{train,val}/*.png`（**构造期写盘**） |
| `CIFAR100Dataset` / `cifar100` | 同上（`cifar100_cache`） | 分类 / None | 同上，写 `cifar100_cache` |
| `ImageNetDataset` / `imagenet` | `(root, train=True, transforms=None, **kwargs)` | 分类 / None | `root/{train,val}/<wnid>/*`；`train` 决定 split（内部复用 ImageFolder 布局，安全） |
| `CocoDetectionDataset` / `coco_detection` / `coco` | `(root, year="2017", split=None, transforms=None, train=None, **kwargs)` | 检测 / 类属性 `staticmethod(detection_collate)` | 需 pycocotools；读 `annotations/instances_{split}{year}.json`；`split` 缺省由 `train` 推导；`BUG-048` fixed@76215ed：`labels` 由原生 category_id（1..90 稀疏）按标注文件 `categories` 升序**重映射为连续 0-based**，暴露 `classes`/`num_classes`/`id2label`/`label2id`/`raw_id_to_label`；未知原生 id 抛 `AnnotationError` |
| `VOCDetectionDataset` / `voc_detection` | `(root, year="2012", image_set=None, transforms=None, train=None, **kwargs)` | 检测 / 类属性 | torchvision VOCDetection；`image_set` 缺省由 `train` 推导；跳过 difficult；20 类名称顺序即 label id（0..19），暴露 `raw_id_to_label`（VOC 原始 1..20 → 0..19），坐标 -1 |
| `CityscapesDataset` / `cityscapes` | `(root, split=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | `leftImg8bit/{split}` + `gtFine/{split}`；`split` 缺省由 `train` 推导；`BUG-048` fixed@76215ed：19 个 trainId 连续 0-based，labelIds 19..33/255 → `ignore_index=255`（查表重映射，未登记 id 抛 `AnnotationError`）；暴露 `raw_id_to_label` |
| `ADE20KDataset` / `ade20k` | `(root, split=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | `images/{split}` + `annotations/{split}`；`split` 缺省由 `train` 推导；`BUG-048` fixed@76215ed：原生 0（未标注）与 255 → `ignore_index=255`，1..150 → 0..149 连续；暴露 `raw_id_to_label` |
| `VOCSegmentationDataset` / `voc_segmentation` | `(root, year="2012", image_set=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | torchvision VOCSegmentation 包装；`image_set` 缺省由 `train` 推导；21 类（0 号背景）已是连续 0-based，255 保持 `ignore_index`；暴露 `raw_id_to_label` |

`split`/`image_set` 推导规则（`presets._resolve_split`）：显式 `split`（VOC 为 `image_set`）
优先 → 否则由新增的 `train: Optional[bool]` 推导（`True→"train"`、`False→"val"`）→ 两者都
`None` 时默认 `"train"`（保留 v2.0.1 的编程式调用兼容）。训练入口 `tools/train.py` 总是分别
以 `train=True/False` 构造 train/val，并**拒绝**配置里的 `data.split`/`data.image_set`
（抛 `ConfigError`，见 `01-config.md` 与 `09-tools-cli.md`）。

类别表元数据契约（`BUG-048` fixed@76215ed）：所有预设统一暴露 `classes`（下标即 label id）、
`num_classes`、`id2label`、`label2id`；检测/分割预设额外暴露 `raw_id_to_label`（原生 id →
连续 label id，含 ignore 映射）与 `ignore_index`（分割预设）。分割预设以 `raw_id_to_label`
编译 256 项查表做掩码重映射，未登记原生 id 抛 `AnnotationError`（不静默保留/丢弃）；
`tools/check_dataset.py --preset*` 复用同一套 label 越界/映射校验。实现位置：`dvisionix/data/presets.py`（`_set_class_metadata` `:276-295`、`_MaskRemapMixin` `:296-330`、`_resolve_split` `:331-360`、各预设类 `:366-818`）。

`build_dataset({"type": "<注册键>", ...})` 按 `DATASETS` 构建（不校验 key 以外的内容）；预设类**不在 `dvisionix.data` 顶层导出**，需 `from dvisionix.data.presets import ...`。

## 3. 模块级规则

| 规则 | 说明 | 关联 |
|---|---|---|
| 类别表即标签空间 | `classes` / `tasks[*].classes` / `ClassTable` 的**顺序就是 label id**；重名、空名、未知 label 一律报错，不得重排已用于训练的类别表 | `DR-DATA-01` |
| `data_type` 语义 | `data_type` 只描述「有什么标注」（layout + 样本字段），不决定训练目标；`data_type` ↔ `layout` 组合受 schema 约束 | `DR-DATA-02` |
| 切分三不变量 | 不重叠 / 完整覆盖 / `train` 非空；任何模式的最终校验都执行，失败抛 `SplitError` | `DR-DATA-03` |
| ratio 确定性 | `rel_path` 排序 + `random.Random(seed)`；最大余数法守恒；`stratify` 只对 ratio 生效且不保证每类进 val | `DR-DATA-04`、`DR-DATA-05` |
| 切分指纹与陈旧下标 | `SplitResult` 记录 `fingerprint`（`sha256:<hex>`，按 `rel_path` 序列）与 `sample_count`；数据集增删/改名/换序后加载/使用旧切分：新格式不符抛 `SplitError`；旧格式数量不符抛 `SplitError`、同数放行并 warning；`DVXDataset` 使用外部 `split_result` 时同样校验（`BUG-051` fixed@62a5ed9） | `DR-DATA-03` |
| 检测分层 | 检测 `stratify: class` 按 `("det", 主类, min(框数,4))` 分层、空标注 `("det", "__empty__", 0)`；检测缺 labels / 分割 `class` 归 `__unlabeled__` 并告警（`BUG-051` fixed@62a5ed9）；默认仍 `none` | `DR-DATA-05` |
| 尺寸一致性 | `parse.labelme.image_size_check` 默认 `error`：JSON 声明尺寸 ≠ 图片实际尺寸 → 扫描期 `AnnotationError`；`warn` 汇总告警 + `meta.image_size_mismatch`；`ignore` 不校验；`check_dataset` 强制 warn 扫描并计入 errors（`BUG-052` fixed@8317b81） | `DR-DATA-07`、`C-TOOL-06` |
| 伪标签缺口 | `pred_score_min=None` 仍校验 `pred_score∈[0,1]`（历史 0–100/非数值标注会报错，`BUG-061` open）；阈值过滤后空 GT 与原本空 GT 不区分、缺 per-split/per-class 构成（`BUG-078` open） | `BUG-061`、`BUG-078` |
| dir / list 严格性 | dir：每样本必须命中至少一个目录、多命中按最长目录 + warning；list：每样本恰好出现一次、路径必须存在；两者都必须含 `train` | `DR-DATA-06` |
| labelme 语义 | `ignore_labels` 先丢；`void_labels` 命中保留为 void 多边形（取样本时写 `spec.ignore_index`，优先于 ignore）；低于 `pred_score_min` 的伪标签整条丢弃并单独记账；其它形状计入跳过；缺 JSON 跳过并聚合告警；空 `shapes` 是负样本；`imageData` 默认忽略并计数 | `DR-DATA-07`、`BUG-012`、`BUG-014` |
| 空标注是合法负样本 | 检测允许 `boxes=(0,4)` / `labels=(0,)`；不得因为「没有目标」丢弃样本；伪标签全被阈值过滤后该图自然退化为负样本，仍保留 | `DR-DATA-09` |
| 训练/验证不得共享样本 | 训练入口分别以 `train=True/False` 构造预设 train/val，`data.split`/`data.image_set` 会被拒绝（`BUG-007` fixed@6b45ae8）；切分只保证**下标层面**不重叠；语义近重复由 `splits.group_by` 整组分配解决（`BUG-013` fixed@7498318），未配置时仍可能跨 split。**已知缺口（真实数据审计）**：内容级精确重复（sha256）跨 split 仅靠 `group_by` 的 dir/filename 无法覆盖（`BUG-076` open）；`splits.group_by: dir` 在 `folder_per_class` 上会产生空 val 且 `check_dataset` 仍 `ok=true`（`BUG-077` open） | `DR-DATA-10`、`BUG-076`、`BUG-077` |
| group / session 切分 | `splits.group_by` + `group_regex`：ratio 模式同 group 整组分配、不跨 split（提取不到 group 键报 `SplitError`）；dir/list 模式不改变归属、只审计告警；`SplitResult.stats["groups"]` 记录 `cross_split`（`BUG-013` fixed@7498318） | `DR-DATA-03`、`DR-DATA-05` |
| 非破坏性 | 扫描、切分、加载都**不移动/改名/删除**原始文件；掩码只在取样本时内存生成 | `DR-DATA-03` |
| 归一化单一来源 | `data.mean/std` → `resolve_normalization` → 内置 Task `build_transforms(mean=, std=)` → 预设 `ImageNormalize` → `PreprocessSpec.from_pipeline` → 导出 sidecar / 推理 `PreprocessPipeline(spec)`；默认 ImageNet；非法值 `ConfigError`（`BUG-045` fixed@61fc886） | `DR-BOX-08`、`DR-ART-07` |
| 坐标与 dtype 分层 | 数据层 boxes=float32 xyxy 像素、labels/mask=int64；头内部坐标另立契约；掩码背景=0 与训练 `ignore_index` 是两套语义 | `DR-BOX-01`、`DR-BOX-07` |
| collate 约定 | 检测 boxes/labels 保持 list、分割 mask 可 stack；检测/分割的 DataLoader 必须显式传 `collate_fn`；缺省参数时 `BaseDataset` 回退子类类级属性（`BUG-008` fixed@b0dd1ee） | `DR-BOX-09` |
| 预设语义（P0/P1 批次已修） | 预设 `split`/`image_set` 由 `train` 推导、显式操作参数在训练入口被拒绝（`BUG-007` fixed@6b45ae8）；预设类别 id 全部重映射为连续 0-based 并暴露 `id2label`/`label2id`/`raw_id_to_label`（`BUG-048` fixed@76215ed）；分割 spec 0 号必须是 `__background__`（`BUG-009` fixed@751da65）。**默认值仍是安全边界**：`pred_score_min` 默认 `None`（不过滤伪标签）、`group_by` 默认 `None`（不分 group）、分割指标默认仍含背景类——真实数据训练/评估需显式配置对应开关。**已知缺口**：`image_size_check` 默认 `error`（`BUG-052` fixed）与切分指纹（`BUG-051` fixed）已启用；ADE20K 预设目录名与官方不符（`BUG-071` open）；`pred_score_min=None` 仍校验分数值域（`BUG-061` open）；真实数据**当前不能宣称 baseline 可信**（默认 spec 未启用治理配置，见 [status.md](../todo/status.md)） | `DR-DATA-10`、`BUG-012`、`BUG-013`、`BUG-014`、`BUG-048`、`BUG-061`、`BUG-071` |

## 4. 错误、降级与可选依赖

- 领域异常：`DatasetSpecError`（spec 加载/校验/参数用错，含非法 `image_size_check`）、`AnnotationError`（扫描/标注/类别查询/栅格化，含 `image_size_check=error` 的尺寸不一致）、`SplitError`（切分配置/结果/下标/指纹/样本数不符）——三者均继承 `DatasetError`；`DatasetError` 本身是数据集通用错误的基类，`DVXDataset` 组样本失败时也会直接抛它。消息必须带 `hint`（「发生了什么 + 应该怎么办」）。
- 裸异常（数据侧，`BUG-053` 未覆盖）：`CustomDataset` 空样本 `ValueError`；`BaseDataset` 读图/读掩码失败 `FileNotFoundError`、类型不支持 `TypeError`；几何/裁剪变换 `ValueError`；`AlbumentationsWrapper` 缺依赖 `ImportError`；预设 root 不存在 `FileNotFoundError`。`resolve_normalization` 与 `data.mean/std` 非法值例外：抛 `ConfigError`（`BUG-045`）。
- 告警语义（`UserWarning`，不中断）：缺同名 labelme JSON（聚合一次）、内嵌 `imageData` 计数、JSON 缺尺寸用图片兜底、`image_size_check=warn` 的尺寸不一致（聚合一次 + 每样本 meta）、`image_ext` 自动补点、spec 未知字段、`DVXDataset` 单任务过滤后为空、旧版切分结果无指纹但样本数一致；`Sample` 未知字段则经 `logging`（`BaseDataset._check_sample_keys`）每个字段名只告警一次。预设的未映射原生 id **不是**告警而是 `AnnotationError`（防止标签空间被污染）。
- 非 `warnings.warn` 的统计性提示：空 split、类别缺失、ratio 浮点余数、train 兜底移动、多目录命中、group 跨 split、`__unlabeled__` 分层回退——写入 `SplitResult.stats["warnings"]`，由 `summary()`/工具展示。伪标签过滤结果（`pseudo_total`/`pseudo_dropped`）、void 覆盖数量（`ignore_segment_count`）与尺寸不一致明细（`image_size_mismatch`）写在 `SampleRef.meta`，供 `tools/check_dataset.py` 审计（`check_dataset` 额外输出 `quality.image_size_mismatch_samples/examples`）。
- 可选依赖：albumentations（构造期惰性导入）、pycocotools（COCO 预设构造期）、torchvision（CIFAR/VOC 预设构造期）；缺失抛 `ImportError`，**无静默降级**。数据层核心（spec/split/parsers）只依赖 pyyaml/cv2/numpy。

## 5. 兼容性

- v1.1：裁剪尺寸不足从「静默返回/静默缩小」改为默认 `on_small="error"`；`ToTensor`/`MaskToTensor` 的 mask 恒为 `long`；几何变换入口校验 boxes/labels 数量；`Sample.unknown_keys()` 告警；pipeline 拒绝重复归一化。
- v1.1.1：合成数据 train/val 使用不同 split 前缀（数据泄漏修复，属入口行为）。
- v2：新增 DVX 数据层（`DVXDataset` + `dvx_dataset.yaml` v1）与 `data_type` 四类；预设 pipeline 类保留「兼容旧 API」类名，仍是内置任务现用实现（`stable`）。
- v2.0.2 正确性批次（`ADR-0012`）：公开数据集预设 `split`/`image_set` 默认改为 `None` 并由 `train` 推导；训练入口对 `data.split`/`data.image_set` 抛 `ConfigError`；扁平 ImageFolder 的验证侧报 `FileNotFoundError`；分割 spec 强制 `classes[0]=="__background__"`（新增公开常量 `SEGMENTATION_BACKGROUND_CLASS`）且 `init_dataset` 草稿自动补背景。**破坏性变更**：以上入口/规格行为对旧配置不再兼容，迁移方式见 `ADR-0012` 与 `CHANGELOG`。
- v2.0.2/v2.1 修复批次（已随 v2.0.2 发布，P1）：公开数据集预设类别 id 全部重映射为连续 0-based 并暴露 `id2label`/`label2id`/`raw_id_to_label`（`BUG-048` fixed@76215ed，历史预设标签映射/预训练结果不可比）；新增 `splits.group_by`/`group_regex`（ratio 整组分配、dir/list 只审计告警，`BUG-013` fixed@7498318）；分割 void 像素按 `parse.labelme.void_labels` + `spec.ignore_index` 栅格化（`BUG-014` fixed@971fa13，无 void 标注时行为不变）；labelme 新增 `pred_score_field`/`pred_score_min` 伪标签过滤（默认不过滤，历史行为不变，`BUG-012` fixed@41fed1d）；`BoxSyncPad` 新增 `pad_left`/`pad_top` 并把实际 padding 写回 `sample["meta"]`（`BUG-043` fixed@b73e63f）。以上新增字段均为可选，默认值保持旧行为；显式启用会改变数据/指标口径，见 `CHANGELOG`。
- v2.1 P2 批次（`BUG-051`/`052`/`045`/`050` fixed，未发版）：`SplitResult` **新增** `fingerprint`/`sample_count` 字段（旧切分文件可读；保存后带指纹；数据集增删/改名/换序后旧切分加载/使用报 `SplitError`，旧同数仅告警）；检测 `stratify: class` 由随机退化改为「主类 + 框数分箱」分层、空标注 `__empty__`，检测缺 labels/分割归 `__unlabeled__` 并告警；`parse.labelme.image_size_check` 新增且**默认 `error`**（存量尺寸错标数据在默认配置下由可训练变为扫描期 `AnnotationError`，需修标或显式 `warn`/`ignore`）；`data.mean/std` 真正进入训练/导出/推理预处理（历史自定义 mean/std 且未配置时行为不变=ImageNet；显式配置者训练与部署预处理口径改变）；`data.max_boxes` 新增（默认 1 保持旧行为；显式 >1 改变合成检测数据）；`data.return_meta` 从配置白名单移除并抛 `ConfigError`。以上行为变更未发版，`CHANGELOG` 与 ADR 由 P2 文档批次补写。
- **破坏性变更定义**：修改 `Sample` 字段名/语义、DVX schema 字段语义或 version、切分不变量、`DVXDataset` 只读属性、collate 输出结构 → 必须 ADR + 主版本；新增 `data_type`/字段是向后兼容的（旧 spec 不写即不受影响）。

## 6. 已知边界汇总与 inventory 一致性

| 边界 | 影响 | ID |
|---|---|---|
| `DVXDataset` 未注册 `DATASETS` | `build_dataset({"type": "dvx"})` 不可用，只能经入口 `data.dataset: dvx` + `data.spec` 构建 | `DR-DATA-11` / `LIM`（未实现清单） |
| 伪标签默认不过滤 | `pred_score_min` 默认 `None`；真实 det 数据未显式配置时仍会用自动标注训练/评估 | `BUG-012`（已修能力，默认未开启） |
| 近重复默认不分 group | `splits.group_by` 默认 `None`；未显式配置时 ratio 切分仍可能把同帧/连续帧分到 train 与 val | `BUG-013`（已修能力，默认未开启） |
| 分割指标默认含背景 | `exclude_background`/`exclude_classes` 默认关闭；Cityscapes 口径需显式开启 | `BUG-014`（已修能力，默认未开启） |
| `seg_mode: query` | schema 接受但数据层未实现（`experimental`） | `LIM`（未实现清单） |
| `pred_score` 默认路径校验过严 | `pred_score_min=None`（默认不过滤）时仍强制 `pred_score∈[0,1]`；历史 0–100 分数/非数值标注在默认路径直接 `AnnotationError`（BUG-012 引入过滤前是忽略） | `BUG-061`（open） |
| 伪标签阈值语义/审计不足 | 高阈值过滤后空 GT 与原本空 GT 不区分、缺 per-split/per-class 伪标签构成；阈值策略需入 ADR | `BUG-078`（open） |
| 内容级精确重复跨 split | sha256 精确重复（如 multicls 同 logo 样本）跨 split，filename/dir group 无法覆盖；审计无内容哈希维度 | `BUG-076`（open） |
| `group_by: dir` 空 val | `folder_per_class`（cls/multicls）按目录分组会产生空 val，`check_dataset` 仍 `ok=true` 仅 warning | `BUG-077`（open） |
| ADE20K 预设目录布局 | 预设目录名与官方 ADE20K 布局不一致（`images/` vs `images/training` 等），真实数据加载受影响 | `BUG-071`（open） |
| 真实数据 baseline 不可宣称可信 | 默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`；内容重复、伪标签阈值与分类级评估口径待治理（`RM-v2.1-09` 暂缓） | `BUG-061`/`076`/`077`/`078`、[status.md](../todo/status.md) |

> v2.0.2/v2.1 修复批次已关闭的边界（`BUG-007` 预设 val==train、`BUG-008` collate 遮蔽、
> `BUG-009` 分割草稿缺背景、`BUG-012` 伪标签过滤缺失、`BUG-013` 无 group 切分、`BUG-014`
> `ignore_index` 空转/背景可排除、`BUG-043` pad/meta、`BUG-048` 预设类别映射、`BUG-051`
> 切分指纹/检测分层、`BUG-052` 尺寸校验）不再列为「已知边界」；上述四条「已修能力、默认未开启」
> 是**默认值口径**而非缺陷，真实数据批次需显式配置。新语义与迁移见 `ADR-0012`、`ADR-0013`
> 与本文件对应条目。

inventory 一致性：本契约覆盖 `dvisionix/data/*` 的公开导出（`dvisionix.data.__all__`）、`dvisionix.data.spec.__all__`、`dvisionix.data.parsers.__all__`、`dvisionix.data.transforms.__all__`（含 `resolve_normalization`）、`DATASETS` 的全部注册键（含预设别名，运行时 `Registry.keys()` 为准，数量见 [status.md](../todo/status.md)）与 `TRANSFORMS` 中属于 data 层的注册键。`_inventory.md`（自动生成）应逐项能在本文件找到；**该覆盖检查目前靠人工/`_inventory.md` 评审，`check_docs.py` 尚未实现机器校验（`BUG-075` open）**；`DVXDataset` 不在 `DATASETS` 键中，属预期缺口而非漏写。
