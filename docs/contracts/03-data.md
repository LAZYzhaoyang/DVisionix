# 数据模块 API 契约（data）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 `Sample` 字段 / `BaseDataset`、`CustomDataset`、`DVXDataset` 行为 / transforms / `dvx_dataset.yaml` schema / parsers / 切分不变量 / collate / presets 时**必须**同步
> 相关: [README.md](README.md)、[00-conventions.md](00-conventions.md)、`DR-BOX-*`、`DR-DATA-*`、`ADR-0004`、`ADR-0012`、`BUG-013`/`014`/`048`/`051`/`052`、[status.md](../todo/status.md)

本契约覆盖数据层的**公开 API + 样本/规格/切分语义 + 错误与告警**。`tools/init_dataset.py`、`tools/check_dataset.py` 的 CLI 参数与退出码见 `09-tools-cli.md`；训练循环如何消费样本字段见 `05-training.md`；用户教程见 `guides/`。

## 1. 范围与稳定性

| 公开对象 | 实现位置 | 稳定性 |
|---|---|---|
| `Sample` / `ImageMode` / `ImageInfo` / `NormalizationSpec` | `dvisionix/data/sample.py:25-89` | `stable` |
| `BaseDataset` | `dvisionix/data/base.py:37-146` | `stable` |
| `CustomDataset` | `dvisionix/data/datasets/custom.py:17-53` | `stable` |
| `BaseTransform` / `TransformPipeline` / `build_transform` / `build_pipeline` | `dvisionix/data/transforms/{base,builder}.py` | `stable` |
| 原子 / 几何同步 / 标签 / 第三方 / SimCLR / 预设 pipeline 变换 | `dvisionix/data/transforms/*.py` | 原子与几何 `stable`；三个预设 pipeline 类保留旧类名（当前仍在使用，`stable`） |
| `DVXDatasetSpec` / `load_spec` / `TaskSpec` / `SplitConfig` / `ParseConfig` / `ClassTable` / `SEGMENTATION_BACKGROUND_CLASS` | `dvisionix/data/spec/{schema,classes}.py` | `stable` |
| `SampleRef` / `scan_samples` | `dvisionix/data/spec/scan.py:49-162` | `stable` |
| `SplitResult` / `build_splits` | `dvisionix/data/spec/split.py:65-257` | `stable` |
| `scan_folder_per_class` / `scan_labelme` / `parse_labelme_file` / `polygons_to_mask` | `dvisionix/data/parsers/{folder,labelme,rasterize}.py` | `stable` |
| `DVXDataset` | `dvisionix/data/dvx_dataset.py:65-396` | `stable` |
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
| 输入 | `samples` 每项至少含 `image`（路径 / numpy / Tensor）；`transforms` 可为 `TransformPipeline`、任意 `sample -> sample` 可调用或 None；`load_image` 覆盖默认读图；`collate_fn` 显式优先、缺省回退子类类级属性（仅存储，`DataLoader` 不会自动注入）；`return_meta=True` 时保留 `meta` 字段 |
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
| `ImageNormalize`（`normalize`） | `mean=(0.485,0.456,0.406)`, `std=(0.229,0.224,0.225)`, `scale=1/255` | 仅 image，`float32 (H,W,C)` 输出；`provides_normalization=True` |
| `ToTensor`（`to_tensor`） | `keys=("image",)` | 只转换 `keys` 中存在的 ndarray：`mask` 一律转 `long`（与输入类型无关）；非 mask 的 3 维数组 → `(C,H,W)` float32；2 维键保持 dtype，2 维 `image` 转 float32 |
| `BoxSyncResize`（`box_sync_resize`） | `size=None`, `max_size=None`（**至少给一个**） | 同步缩放 image / boxes（clamp + 丢弃退化框）/ mask（最近邻）；写 `meta.scale` / `meta.original_size`；两者皆 None → `ValueError`；boxes/labels 长度不一致 → `ValueError` |
| `BoxSyncRandomHorizontalFlip`（`box_sync_random_hflip`） | `p=0.5` | 同步翻转 image / boxes（`x' = W - x`）/ mask，不写 meta |
| `BoxSyncRandomCrop`（`box_sync_random_crop`） | `size`, `on_small="error"` | 同步裁剪 image / boxes（平移 + clamp + 丢弃退化框）/ mask；`on_small` 只支持 `error`/`pad`，`"resize"` → `ValueError`；过小 → `ValueError` |
| `BoxSyncPad`（`box_sync_pad`） | `size`, `pad_value=0`, `mask_value=0` | 右下 pad，boxes 坐标不变；已足够大时原样返回 |
| `LabelToTensor`（`label_to_tensor`） | — | `label` → `torch.long`；缺失或已是 Tensor 时跳过 |
| `BoxesToTensor`（`boxes_to_tensor`） | — | `boxes` → float32 Tensor、`labels` → long Tensor；缺失跳过 |
| `MaskToTensor`（`mask_to_tensor`） | — | `mask` 强制 `long`；浮点非整值 / `ndim` 非 2/3 / 负值 → `ValueError` |
| `AlbumentationsWrapper`（`albumentations`） | `albu_transforms, is_detection=False, is_segmentation=False, bbox_format="pascal_voc"` | 惰性导入 `albumentations`（缺失 → `ImportError` + 安装提示）；仅在对应开关为 True 时处理 boxes/labels 或 mask |
| `SimCLRTransforms`（`simclr_transforms`） | `image_size=64`, `train=True`, `mean=ImageNet`, `std=ImageNet`, `jitter=0.4` | 输出 `image1` / `image2`（`(C,H,W)` float，已归一化）；`provides_normalization=True`；不影响 `image` |
| `ClassificationTransforms`（`classification_transforms`） | `train=True`, `image_size=224`, `mean`, `std` | 预设管线（兼容旧 API 类名）；train：1.1× resize → crop → hflip → jitter → normalize → ToTensor + LabelToTensor |
| `DetectionTransforms`（`detection_transforms`） | `train=True`, `image_size=640`, `mean`, `std` | 预设管线（兼容旧 API 类名）；train：1.1× BoxSyncResize → BoxSyncHFlip → BoxSyncRandomCrop → normalize → ToTensor(image) → BoxesToTensor |
| `SegmentationTransforms`（`segmentation_transforms`） | `train=True`, `image_size=512`, `mean`, `std` | 预设管线（兼容旧 API 类名）；BoxSyncResize →（train: 翻转/抖动）→ normalize → ToTensor(image) → MaskToTensor |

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
| `ignore_index` | int | `255` | 分割忽略像素值；当前**只校验与展示，`DVXDataset` 未消费**（`BUG-014`） |

`splits` 字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `mode` | str | `ratio` | `ratio` / `list` / `dir` |
| `ratio` | mapping | `{train: 0.8, val: 0.2}` | 键 ⊆ `{train,val,test}`；必须含 `train`；非负；总和 = 1（容差 `1e-6`） |
| `seed` | int | `42` | ratio 模式的确定性来源 |
| `stratify` | str / null | `class`（分类/多任务）/ `none`（检测、分割） | 可选 `class` / `none`；只对 ratio 生效 |
| `list_file` | str | 无 | mode=list 必填；JSON/YAML 清单，相对 spec 文件所在目录（或绝对路径） |
| `dir_map` | mapping | 无 | mode=dir 必填；`{split: 相对目录}`，必须含 `train`；相对 `root`（多任务相对每个 `task.path`），不能绝对路径 |

`parse` 字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `recursive` | bool | `true` | `false` 时 folder 只看 `<base>/<class>/*`，labelme 只看 `root` 本层 |
| `image_ext` | list[str] | `(.jpg,.jpeg,.png,.bmp)` | 非空；小写比较；缺前导点自动补全并告警 |
| `labelme.ignore_labels` | list[str] | `[__ignore__, __background__]` | 在未知标签检查**之前**丢弃 |
| `labelme.image_data` | str | `ignore` | `ignore`（容忍并计数/告警）/ `error`（直接报错） |
| `labelme.shape_types` | mapping | `{rectangle: detection, polygon: segmentation}` | 值 ∈ `detection`/`segmentation`；至少一种形状匹配当前 `data_type`，否则扫描时 `DatasetSpecError` |

未知字段只发 `UserWarning`（不中断解析）。`version` 非 1、非法枚举、类型错、ratio 不合法等一律 `DatasetSpecError` 且必须带 `hint`。实现位置：`dvisionix/data/spec/schema.py:55-98`（枚举/白名单/默认值）、`:199-265`（`from_yaml` 解析）、`:269-598`（校验）。

### 2.7 `DVXDatasetSpec` 与 `load_spec`

#### C-DATA-07 `DVXDatasetSpec` 与 `load_spec`

| 项 | 内容 |
|---|---|
| 签名 | `load_spec(path: str) -> DVXDatasetSpec`（= `DVXDatasetSpec.from_yaml`）；`spec.validate() -> None`；`spec.class_names(task: Optional[str] = None) -> list[str]`（副本）；`spec.num_classes(task=None) -> int`；`spec.resolve_root() -> str`；数据类字段 `version` / `data_type` / `layout` / `root`（from_yaml 后为绝对路径）/ `classes` / `tasks` / `splits` / `parse` / `seg_mode` / `ignore_index` / `spec_path` |
| 输入 | `path` 可为 str / os.PathLike（相对当前工作目录）；`class_names`/`num_classes` 对多任务必填 `task`，对单任务必须为 None |
| 输出 | 校验通过的 spec；`resolve_root()` 把相对 root 解析为绝对路径（基准 = spec 文件目录；手工构造无 `spec_path` 时用 cwd） |
| 异常 | 全部问题 `DatasetSpecError`（文件不存在/YAML 语法/顶层非 mapping/缺必填/非法枚举/类型错/ratio 错/root 不存在/tasks 与 classes 互斥等），消息含 `hint`；`class_names` 传入未知/缺失 task → `DatasetSpecError` |
| 约束 | `from_yaml` 只支持 version 1；`tasks` 仅多任务可用、多任务不得有顶层 `classes`；`ignore_index` 只校验 int；`SplitConfig` / `ParseConfig` / `TaskSpec` 也可手工构造后 `validate()` |
| 实现位置 | `dvisionix/data/spec/schema.py:110-618` |

### 2.8 `SampleRef`、`scan_samples` 与 `ClassTable`

#### C-DATA-08 `SampleRef`、`scan_samples` 与 `ClassTable`

| 项 | 内容 |
|---|---|
| 签名 | `SampleRef`（dataclass：`image_path`（绝对）/ `rel_path`（相对 root 的 posix）/ `task` / `label` / `boxes` / `labels` / `segments`（`list[(P,2) float32]`）/ `segment_labels` / `ann_path` / `image_size=(H,W)` / `meta`）；`scan_samples(spec, subdir: Optional[str] = None) -> list[SampleRef]`；`ClassTable(names: Sequence[str])` 及 `index` / `name` / `to_list` / `has` / `__len__` / `__contains__` |
| 输入 | `spec` 必须是 `DVXDatasetSpec`；`subdir` 仅 `folder_per_class` 生效（labelme 传入 → `DatasetSpecError`）；`ClassTable(names)` 顺序即 label id |
| 输出 | `scan_samples` 返回按 `rel_path` **升序**、`rel_path` 全局唯一的样本引用列表（与 split 无关）；`ClassTable.index(name)` → label id，`name(index)` → 类别名 |
| 异常 | `DatasetSpecError`（spec 不合法 / layout 不支持 / ClassTable 构造非法：传了字符串、空名、重名等）；`AnnotationError`（目录缺失、同 stem 多格式冲突、扫描到 root 之外、重复 `rel_path`、未知类别查询、类别下标越界） |
| 约束 | `scan_samples` 开头会再调用一次 `spec.validate()`；扫描**只读**磁盘、不移动文件；folder 布局按「最近的类别祖先目录」归属；labelme 布局只按 `spec.data_type` 保留匹配形状；多任务按 `spec.tasks` 逐任务扫描 |
| 实现位置 | `dvisionix/data/spec/scan.py:49-162`；`dvisionix/data/spec/classes.py:34-133`；`dvisionix/data/parsers/folder.py:49-120` |

### 2.9 `SplitConfig` / `SplitResult` / `build_splits` 与切分不变量

#### C-DATA-09 `SplitConfig` / `SplitResult` / `build_splits` 与切分不变量

| 项 | 内容 |
|---|---|
| 签名 | `SplitConfig(mode="ratio", ratio={"train":0.8,"val":0.2}, seed=42, stratify=None, list_file=None, dir_map=None)`；`SplitResult(splits: dict[str,list[int]], stats: dict, mode: str, seed: Optional[int])` + `save(path)` / `load(path)` / `summary()`；`build_splits(refs, config: SplitConfig|Mapping|None, spec) -> SplitResult` |
| 输入 | `refs` 为 `scan_samples` 输出（下标指向该列表）；`config=None` 回退 `spec.splits`；Mapping 会被 `SplitConfig(**mapping)` 转换；`mode` ∈ ratio/dir/list |
| 输出 | `SplitResult.splits`：split 名 → **升序**下标列表；`stats = {total, splits: {name: {count, per_class}}, warnings}`（`per_class` 仅分类类数据集，键为类别名或 `task:class`）；`summary()` 人类可读摘要 |
| 异常 | `SplitError`（空 refs / 缺切分配置 / 非法 mode/ratio/seed/stratify / 样本数少于切分数 / dir_map 未覆盖 / 清单缺失或重复或多出 / 最终重叠或未覆盖 / save/load IO 或结构错误） |
| 约束 | **三不变量**：各 split 下标互不重叠、完整覆盖 `[0, len(refs))`、`train` 非空（ratio 为空时从样本最多的其它 split 移动 1 个并记 warning，无可移动则报错）。ratio 确定性：先按 `rel_path` 排序、再用 `random.Random(seed)` 打乱，输入顺序不影响结果；配额用最大余数法。`stratify=class` 按 label / `(task,label)` 分层，无 label 的样本归 `__unlabeled__` 组（检测/分割设 `stratify: class` 会退化为随机，`BUG-051`）。`SplitResult.load` 只校验结构与非负/整数，**不校验下标与当前数据是否对应**（陈旧下标风险，`BUG-051`） |
| 实现位置 | `dvisionix/data/spec/split.py:65-257,265-518,608-620,741-888` |

### 2.10 labelme 解析与栅格化

#### C-DATA-10 labelme 解析与栅格化

| 项 | 内容 |
|---|---|
| 签名 | `scan_labelme(root: str, spec: DVXDatasetSpec, class_table: ClassTable) -> list[SampleRef]`；`parse_labelme_file(json_path, class_table, ignore_labels, allowed_shape_types) -> tuple[list[np.ndarray], list[int], list[int], int]`；`polygons_to_mask(polygons, labels, height, width, background=0) -> np.ndarray` |
| 输入 | 图片与 `<stem>.json` 同目录同名；`shape_types` 决定保留类型；`parse_labelme_file` 的 `allowed_shape_types` 由调用方给出 |
| 输出 | `scan_labelme`：按 rel_path 升序的 `SampleRef`（detection 填 `boxes`/`labels`，segmentation 填 `segments`/`segment_labels`；meta 含 `skipped_shapes` / `shape_count` / `image_data_present`）。`parse_labelme_file` 返回四元组 `(多边形列表, 多边形类别 id 列表, 矩形框类别 id 列表, 跳过形状数)`——**不返回框坐标**（框坐标只在 `scan_labelme` 中填入 `SampleRef.boxes`）。`polygons_to_mask`：`(H,W)` **int64** 掩码，背景填 `background`（默认 0），后写多边形覆盖先写，坐标先 clip 再四舍五入 |
| 异常 | `AnnotationError`（JSON 缺失/损坏/顶层非 mapping/shapes 非法/points 非法/NaN/未知 label/内嵌 `imageData` 且 `image_data=error`/矩形顶点不足/多边形形状非法/轮廓与 labels 数量不一致/尺寸或类别 id 超出 int32 等）；`DatasetSpecError`（data_type 非检测/分割、shape_types 无匹配形状、labelme 布局传 `subdir`） |
| 约束 | 缺失同名 JSON 的**图片跳过**，扫描结束只发一次聚合 `UserWarning`（数量 + 最多 10 个示例）；`"shapes": []` 是合法负样本；`ignore_labels` 在未知标签检查前丢弃；其它形状计入跳过数；隐藏目录/文件跳过；`recursive=false` 只看 root 本层；`imageWidth`/`imageHeight` 缺失时读图兜底并告警；**标注尺寸与图片实际尺寸不做一致性校验**（`BUG-052`）；`parse_labelme_file` 对文件缺失直接报错（与目录扫描不同） |
| 实现位置 | `dvisionix/data/parsers/labelme.py:107-246,261-462`；`dvisionix/data/parsers/rasterize.py:43-139` |

### 2.11 `DVXDataset`

#### C-DATA-11 `DVXDataset`

| 项 | 内容 |
|---|---|
| 签名 | `DVXDataset(spec: str|os.PathLike|DVXDatasetSpec, split: str = "train", transforms=None, task: Optional[str] = None, split_result: Optional[SplitResult] = None)`；`__getitem__(index) -> dict` |
| 输入 | `spec` 路径或已加载对象；`split` 必须在切分结果中；`task` 仅多任务分类可用且必须是已声明任务名；`split_result` 给定时**不重算**切分（下标指向本次扫描的 refs） |
| 输出 | 只读属性：`spec` / `split` / `data_type` / `classes`（多任务为 None）/ `task_names`（非多任务为 None）/ `num_classes`（多任务为 None）/ `task_num_classes`（非多任务为 None）/ `refs`（副本）/ `split_result`；样本字段见 `C-DATA-06` 的 data_type 表：`image` 必为已加载的 numpy/Tensor，分类 `label: int`，多任务 `label: int` + `task: str`，检测 `boxes: float32 (N,4)` xyxy + `labels: int64 (N,)`（空标注 `(0,4)`/`(0,)`），分割 `mask: int64 (H,W)` |
| 异常 | `DatasetSpecError`（spec 类型非法/spec 校验失败/task 参数用错或未知）；`AnnotationError`（扫描期数据问题）；`SplitError`（split 名非法/切分缺失或下标非法/`split_result` 类型错）；`DatasetError`（样本缺 label、boxes 与 labels 数量不一致、不支持 data_type、掩码尺寸无法确定） |
| 约束 | 构造期执行 `validate → scan_samples → build_splits`；分割掩码**取样本时按需栅格化**（背景固定 0，不缓存）；默认 `collate_fn`：detection→`detection_collate`、segmentation→`segmentation_collate`、其它 None（仍需显式传给 `DataLoader`）；**未注册进 `DATASETS`**（`DR-DATA-11`）；`task` 过滤后为空只告警不报错 |
| 实现位置 | `dvisionix/data/dvx_dataset.py:65-396` |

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
| `CocoDetectionDataset` / `coco_detection` / `coco` | `(root, year="2017", split=None, transforms=None, train=None, **kwargs)` | 检测 / 类属性 `staticmethod(detection_collate)` | 需 pycocotools；读 `annotations/instances_{split}{year}.json`；`split` 缺省由 `train` 推导；`labels` 为 **COCO 原始 category_id（1..90）**，未重映射（`BUG-048`） |
| `VOCDetectionDataset` / `voc_detection` | `(root, year="2012", image_set=None, transforms=None, train=None, **kwargs)` | 检测 / 类属性 | torchvision VOCDetection；`image_set` 缺省由 `train` 推导；跳过 difficult；20 类映射到 0..19，坐标 -1 |
| `CityscapesDataset` / `cityscapes` | `(root, split=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | `leftImg8bit/{split}` + `gtFine/{split}`；`split` 缺省由 `train` 推导；mask 直接用 labelIds（0..33/255），未重映射（`BUG-048`） |
| `ADE20KDataset` / `ade20k` | `(root, split=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | `images/{split}` + `annotations/{split}`；`split` 缺省由 `train` 推导；原生 id 未重映射（`BUG-048`） |
| `VOCSegmentationDataset` / `voc_segmentation` | `(root, year="2012", image_set=None, transforms=None, train=None, **kwargs)` | 分割 / 类属性 | torchvision VOCSegmentation 包装；`image_set` 缺省由 `train` 推导 |

`split`/`image_set` 推导规则（`presets._resolve_split`）：显式 `split`（VOC 为 `image_set`）
优先 → 否则由新增的 `train: Optional[bool]` 推导（`True→"train"`、`False→"val"`）→ 两者都
`None` 时默认 `"train"`（保留 v2.0.1 的编程式调用兼容）。训练入口 `tools/train.py` 总是分别
以 `train=True/False` 构造 train/val，并**拒绝**配置里的 `data.split`/`data.image_set`
（抛 `ConfigError`，见 `01-config.md` 与 `09-tools-cli.md`）。

`build_dataset({"type": "<注册键>", ...})` 按 `DATASETS` 构建（不校验 key 以外的内容）；预设类**不在 `dvisionix.data` 顶层导出**，需 `from dvisionix.data.presets import ...`。实现位置：`dvisionix/data/presets.py`。

## 3. 模块级规则

| 规则 | 说明 | 关联 |
|---|---|---|
| 类别表即标签空间 | `classes` / `tasks[*].classes` / `ClassTable` 的**顺序就是 label id**；重名、空名、未知 label 一律报错，不得重排已用于训练的类别表 | `DR-DATA-01` |
| `data_type` 语义 | `data_type` 只描述「有什么标注」（layout + 样本字段），不决定训练目标；`data_type` ↔ `layout` 组合受 schema 约束 | `DR-DATA-02` |
| 切分三不变量 | 不重叠 / 完整覆盖 / `train` 非空；任何模式的最终校验都执行，失败抛 `SplitError` | `DR-DATA-03` |
| ratio 确定性 | `rel_path` 排序 + `random.Random(seed)`；最大余数法守恒；`stratify` 只对 ratio 生效且不保证每类进 val | `DR-DATA-04`、`DR-DATA-05` |
| dir / list 严格性 | dir：每样本必须命中至少一个目录、多命中按最长目录 + warning；list：每样本恰好出现一次、路径必须存在；两者都必须含 `train` | `DR-DATA-06` |
| labelme 语义 | `ignore_labels` 先丢；其它形状计入跳过；缺 JSON 跳过并聚合告警；空 `shapes` 是负样本；`imageData` 默认忽略并计数 | `DR-DATA-07` |
| 空标注是合法负样本 | 检测允许 `boxes=(0,4)` / `labels=(0,)`；不得因为「没有目标」丢弃样本 | `DR-DATA-09` |
| 训练/验证不得共享样本 | 训练入口分别以 `train=True/False` 构造预设 train/val，`data.split`/`data.image_set` 会被拒绝（`BUG-007` fixed@6b45ae8）；切分只保证**下标层面**不重叠，近重复/同帧多相机等语义泄漏不在切分能力内（`BUG-013`） | `DR-DATA-10` |
| 非破坏性 | 扫描、切分、加载都**不移动/改名/删除**原始文件；掩码只在取样本时内存生成 | `DR-DATA-03` |
| 坐标与 dtype 分层 | 数据层 boxes=float32 xyxy 像素、labels/mask=int64；头内部坐标另立契约；掩码背景=0 与训练 `ignore_index` 是两套语义 | `DR-BOX-01`、`DR-BOX-07` |
| collate 约定 | 检测 boxes/labels 保持 list、分割 mask 可 stack；检测/分割的 DataLoader 必须显式传 `collate_fn`；缺省参数时 `BaseDataset` 回退子类类级属性（`BUG-008` fixed@b0dd1ee） | `DR-BOX-09` |
| 预设语义（P0 批次已修） | 预设 `split`/`image_set` 由 `train` 推导、显式操作参数在训练入口被拒绝；剩余问题：预设类别 id 未重映射（`BUG-048`）；分割 spec 0 号必须是 `__background__`（`BUG-009` fixed@751da65） | `DR-DATA-10`、`BUG-048` |

## 4. 错误、降级与可选依赖

- 领域异常：`DatasetSpecError`（spec 加载/校验/参数用错）、`AnnotationError`（扫描/标注/类别查询/栅格化）、`SplitError`（切分配置/结果/下标）——三者均继承 `DatasetError`；`DatasetError` 本身是数据集通用错误的基类，`DVXDataset` 组样本失败时也会直接抛它。消息必须带 `hint`（「发生了什么 + 应该怎么办」）。
- 裸异常（`BUG-053` 类问题的数据侧）：`CustomDataset` 空样本 `ValueError`；`BaseDataset` 读图/读掩码失败 `FileNotFoundError`、类型不支持 `TypeError`；几何/裁剪变换 `ValueError`；`AlbumentationsWrapper` 缺依赖 `ImportError`；预设 root 不存在 `FileNotFoundError`。
- 告警语义（`UserWarning`，不中断）：缺同名 labelme JSON（聚合一次）、内嵌 `imageData` 计数、JSON 缺尺寸用图片兜底、`image_ext` 自动补点、spec 未知字段、`DVXDataset` 单任务过滤后为空；`Sample` 未知字段则经 `logging`（`BaseDataset._check_sample_keys`）每个字段名只告警一次。
- 非 `warnings.warn` 的统计性提示：空 split、类别缺失、ratio 浮点余数、train 兜底移动、多目录命中——写入 `SplitResult.stats["warnings"]`，由 `summary()`/工具展示。
- 可选依赖：albumentations（构造期惰性导入）、pycocotools（COCO 预设构造期）、torchvision（CIFAR/VOC 预设构造期）；缺失抛 `ImportError`，**无静默降级**。数据层核心（spec/split/parsers）只依赖 pyyaml/cv2/numpy。

## 5. 兼容性

- v1.1：裁剪尺寸不足从「静默返回/静默缩小」改为默认 `on_small="error"`；`ToTensor`/`MaskToTensor` 的 mask 恒为 `long`；几何变换入口校验 boxes/labels 数量；`Sample.unknown_keys()` 告警；pipeline 拒绝重复归一化。
- v1.1.1：合成数据 train/val 使用不同 split 前缀（数据泄漏修复，属入口行为）。
- v2：新增 DVX 数据层（`DVXDataset` + `dvx_dataset.yaml` v1）与 `data_type` 四类；预设 pipeline 类保留「兼容旧 API」类名，仍是内置任务现用实现（`stable`）。
- v2.0.2 正确性批次（`ADR-0012`）：公开数据集预设 `split`/`image_set` 默认改为 `None` 并由 `train` 推导；训练入口对 `data.split`/`data.image_set` 抛 `ConfigError`；扁平 ImageFolder 的验证侧报 `FileNotFoundError`；分割 spec 强制 `classes[0]=="__background__"`（新增公开常量 `SEGMENTATION_BACKGROUND_CLASS`）且 `init_dataset` 草稿自动补背景。**破坏性变更**：以上入口/规格行为对旧配置不再兼容，迁移方式见 `ADR-0012` 与 `CHANGELOG`。
- **破坏性变更定义**：修改 `Sample` 字段名/语义、DVX schema 字段语义或 version、切分不变量、`DVXDataset` 只读属性、collate 输出结构 → 必须 ADR + 主版本；新增 `data_type`/字段是向后兼容的（旧 spec 不写即不受影响）。

## 6. 已知边界汇总与 inventory 一致性

| 边界 | 影响 | ID |
|---|---|---|
| `DVXDataset` 未注册 `DATASETS` | `build_dataset({"type": "dvx"})` 不可用，只能经入口 `data.dataset: dvx` + `data.spec` 构建 | `DR-DATA-11` / `LIM`（未实现清单） |
| `ignore_index` 未消费 | spec 的 255 只校验/展示；栅格化背景固定 0，训练侧需自行让 `loss.ignore_index` 与 spec 一致 | `BUG-014` |
| `split_result` 陈旧下标 | `SplitResult.load` 与 `DVXDataset` 只校验越界/重复，数据增删后可能指向别的样本 | `BUG-051` |
| 尺寸不一致无校验 | labelme 的 `imageWidth/Height` 与图片实际尺寸不比对；`check_dataset` 只统计不判定 | `BUG-052` |
| 近重复/语义泄漏 | 切分无 group/session 能力，同帧多相机、连续帧可能跨 split | `BUG-013` |
| 预设类别 id 未映射 | COCO/Cityscapes/ADE20K 使用原生 id，与 spec `classes` 顺序不一致 | `BUG-048` |
| `seg_mode: query` | schema 接受但数据层未实现（`experimental`） | `LIM`（未实现清单） |

> v2.0.2 P0 批次已修复的入口/预设缺陷（`BUG-007` 预设 val==train、`BUG-008` collate 遮蔽、
> `BUG-009` 分割草稿缺背景）不再列为「已知边界」；新语义与迁移见 `ADR-0012` 与本文件
> `C-DATA-13`。分割 `ignore_index` 空转与 `__background__` 计入 mIoU（`BUG-014`）仍是边界。

inventory 一致性：本契约覆盖 `dvisionix/data/*` 的公开导出（`dvisionix.data.__all__`）、`dvisionix.data.spec.__all__`、`dvisionix.data.parsers.__all__`、`DATASETS` 的全部注册键（含预设别名，运行时 `Registry.keys()` 为准，数量见 [status.md](../todo/status.md)）与 `TRANSFORMS` 中属于 data 层的注册键。`_inventory.md`（P6 生成）必须逐项能在本文件找到；`DVXDataset` 不在 `DATASETS` 键中，属预期缺口而非漏写。
