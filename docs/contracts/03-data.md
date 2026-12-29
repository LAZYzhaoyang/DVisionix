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
| `V2DatasetSpec`（`DVXDatasetSpec` 别名）/ `load_spec` / `PartitionManifest` / `IsolationPolicy` / `ConversionResult` / `generate_partition_manifest` / `build_v2_dataset` / `audit_v2_dataset` / `convert_v2_dataset` | `dvisionix/data/spec/{schema,classes}.py` 与 `dvisionix/data/spec/v2/*` | `stable`（v2 唯一读取；v1 拒读） |
| `SampleRef` | `dvisionix/data/spec/refs.py` | `stable`（公开只读引用投影；v1 扫描投影已退出） |
| `ClassTable` | `dvisionix/data/spec/classes.py` | `stable`（公开原语） |
| `parse_labelme_file` / `polygons_to_mask` | `dvisionix/data/parsers/{labelme,rasterize}.py` | `stable`（公开原语；旧 `scan_labelme`/`scan_folder_per_class` 已退出） |
| `DVXDataset` | `dvisionix/data/dvx_dataset.py`（继承 `spec/v2/view.py`） | `stable` |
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

### 2.6 `dvx_dataset.yaml` v2 字段总表

#### C-DATA-06 `dvx_dataset.yaml` v2 字段总表

**唯一支持 `version: 2`**；旧版、缺版本、混合 v1 键（`data_type`/`layout`/`parse`/`seg_mode`/`ignore_index`）与未知键一律 `DatasetSpecError`（带 hint、文件与字段），不双读、不迁移、不静默忽略。YAML/JSON 映射的**重复键**（含嵌套）拒绝并指出文件/行/字段（非 DVX YAML 解析不变）。顶层字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `version` | int | 必填 | 只支持 `2`；`1`/缺版本/其它值拒绝 |
| `name` | str | 必填 | 非空 |
| `root` | str | 必填 | **相对 spec 所在目录**；解析后必须存在且为目录；媒体 URI 相对它解析且不得逃逸 |
| `source` | mapping | 必填 | 见下表；支持 folder / csv / jsonl / yolo / labelme |
| `media` | mapping | 必填 | `{type: image}`；当前仅 image |
| `semantics` | mapping | 必填 | `annotations`（必填）⊆ `{class, box, identity, polygon}`；`relations` ⊆ `{positive_pair, negative_pair, ignore_pair}`；`ignore_index`（仅 polygon 可用，默认 255，int32 范围）。`box` 与 `polygon` 不能同时声明 |
| `classes` | list[str] | 单任务标注必填 | 非空、不重名；**顺序即 label id**；与 `tasks` 互斥；`semantics.annotations` 含 `polygon` 时 `classes[0]` 必须是 `__background__`（v2 不设顶层 `ignore_index`，分割 void 值在 `semantics.ignore_index`） |
| `tasks` | list[task] | 多任务必填 | 与顶层 `classes` 互斥；每项 `{name, path, classes}`：`name` 唯一、`path` 相对 root 且不逃逸、`classes` 非空不重名；需 `annotations` 含 `class`，不得含 `box`/`polygon`；仅 folder `per_class` / csv / jsonl 来源 |
| `identities` | mapping | 无 | `{namespace: <非空>}`；仅当 `annotations` 含 `identity`；来源须为 csv/jsonl（folder/yolo/labelme 不推断身份） |
| `fields` | mapping | 无 | 声明式记录 `attributes` 字段：`{type: str\|int\|float\|bool, required?: bool, min?, max?, enum?}`；不执行用户代码；`splits.group_by: meta` 的 attributes 字段须在此声明 |
| `splits` | mapping | 无 | 见下表；不写时 `DVXDataset` 无法自动切分（除非传 `split_result` manifest） |
| `protocols` | mapping | 无 | 仅 `retrieval`：`query`/`gallery`（spec 相对清单）、`positive_rule: same_identity`、`exclude_self`（必须 `true`）、`eval_split`（必须在声明的切分中）、`no_positive: report`、`pair_relations`（可选，需 `source.relations` + `semantics.relations`）；不静默改变有效查询分母 |
| `provenance` | mapping | `{}` | 来源/生成信息；不参与逻辑记录与指纹比较 |

`source` 公共字段：`format` / `layout`，可选 `relations`（spec 相对关系清单，仅声明关系时可用）。各来源：

| `format` / `layout` | 额外字段 | 约束 |
|---|---|---|
| `folder` / `per_class` | `recursive`（默认 true）、`image_ext`（默认 `[.jpg,.jpeg,.png,.bmp]`） | 按 `<root>/<class>/**` 归属；未归类的非类别目录图片与 root 顶层散图**继续忽略**，但在 `counts`/`quality`/告警中可见；需 `annotations` 含 `class` |
| `folder` / `flat` | 同上 | 不推断类别；`annotations` 不得含 `class`（类别由 CSV/JSONL 提供） |
| `csv` / `table` | `table`（spec 相对 CSV） | 最小平面：`sample_id`/`media_uri`/`class_name`（以及可选 `task`/身份/attributes）；见 C-DATA-15 转换输出 |
| `jsonl` / `manifest` | `manifest`（spec 相对 JSONL） | 规范记录清单；转换输出格式；box/polygon/identity 均可用 |
| `yolo` / `split_dirs` | `images`（默认 `images`）、`labels`（默认 `labels`）、`class_map`（必填，显式源 class id→类别名）、`image_ext` | `images`/`labels` 相对 root 且不逃逸；`annotations` 含 `box`；源 class id 必须在 `classes` 中 |
| `labelme` / `labelme` | `recursive`、`image_ext`、`labelme`（必填） | 图片与同名 `.json` 同目录；不支持记录级 `class`；`labelme.shape_types` 必须与 `semantics.annotations` 相容（检测→`[rectangle]`，语义分割→`[polygon]`） |

`source.labelme` 字段：

| 字段 | 类型 | 默认值 | 约束 |
|---|---|---|---|
| `shape_types` | list[str] | 必填 | 非空；⊆ `{rectangle, polygon}`；与 `semantics.annotations` 双向相容，不从训练任务名推断 |
| `ignore_labels` | list[str] | `[__ignore__, __background__]` | 未知标签检查前丢弃，不产生 void |
| `void_labels` | list[str] | `[__ignore__]` | 命中 polygon 保留为 void（取样本时写 `semantics.ignore_index`），优先于 `ignore_labels`；仅语义分割可用自定义值 |
| `image_data` | str | `ignore` | `ignore`（容忍、计数、告警）/`error`（立即报错） |
| `image_size_check` | str | `error` | `error`（声明≠实际即 `AnnotationError`）/`warn`（汇总诊断并写入 `SampleRef.meta["image_size_mismatch"]`）/`ignore`（不校验） |
| `pred_score_field` | str | `pred_score` | 自动标注置信度字段名；值必须为 `[0,1]` 有限数值 |
| `pred_score_min` | float / null | `null` | `[0,1]` 或 null；低于阈值整条丢弃（矩形/多边形一致），单独记 `pseudo_dropped`、不计 skip |

`splits` 字段（`type` 必填，仅 `group_ratio` / `source` / `manifest`）：

| 字段 | 适用 | 默认值 | 约束 |
|---|---|---|---|
| `ratios` | group_ratio | 必填 | 键 ⊆ `{train,val,test}`；每项 `(0,1]`；总和必须为 1（容差 `1e-6`）；声明的分区必须能同时满足非空与隔离，否则 `SplitError`（不造假验证集/不拆组/不隐式挪样本） |
| `seed` | group_ratio | `42` | 确定性来源；输入顺序不影响结果 |
| `stratify` | group_ratio | 分类/多任务 `class`；其它 `none` | `class` / `none`；`class` 只对 group_ratio 有效；无法分层的样本告警（`stratify_unlabeled`） |
| `group_by` | 三种 | 无 | `dir` / `filename` / `meta`；`meta` 优先源原生元数据（folder `class_name`；LabelMe 7 个诊断键），缺失回退到 `fields` 声明的 attributes，原生与 attributes 冲突时原生优先并告警（不写回）；`group_ratio` 按组整组分配，`source`/`manifest` 只审计与告警 |
| `group_regex` | 三种 | 无 | 仅与 `group_by` 同用：filename/dir 为正则（取首个捕获组；无捕获组取整段匹配）；meta 为字段名（须为原生键或 `fields` 声明字段） |
| `media_hash` | group_ratio/source | `false` | 严格内容隔离开关；开启后同媒体内容不得跨 split；默认按身份与组隔离并报告内容重复 |
| `dir_map` | source | 无 | `{split: 相对目录}`；必须含 `train`；相对 root（多任务相对 task.path），不能绝对/`..`；yolo `split_dirs` 自带分区时不得再写 |
| `path` | manifest | 必填 | spec 相对；唯一结构见 C-DATA-14，旧 `mode`/`list_file`/下标清单拒读 |

未知 v1 键（`data_type`/`layout`/`parse`/`seg_mode`/`ignore_index`）、`mode`/`ratio`/`list_file`、未知来源/枚举、非法路径、类型错误与非法比率等一律 `DatasetSpecError`（带 hint）。`data_type` 不再是 spec 字段，由 `semantics`/`tasks` 派生：`tasks`→`multi_task_classification`；`box`→`detection`；`polygon`→`segmentation`；`class`→`classification`；否则无内置训练视图类型。

实现位置：`dvisionix/data/spec/v2/schema.py`（顶层/来源/semantics/splits/协议校验与跨字段约束）、`strict.py`（严格重复键）、`dvisionix/data/spec/schema.py`（公开 `load_spec` 门面）。

### 2.7 `V2DatasetSpec` 与 `load_spec`

#### C-DATA-07 `V2DatasetSpec` 与 `load_spec`

| 项 | 内容 |
|---|---|
| 签名 | `load_spec(path) -> V2DatasetSpec`（唯一公开 loader，接受 str/PathLike；内部调用 `load_v2_spec`）；`DVXDatasetSpec` 为 `V2DatasetSpec` 的保留别名；`V2DatasetSpec` 为只读冻结值对象：`spec_path` / `base_dir` / `name` / `root`（原字符串）/ `root_path`（解析后绝对 Path）/ `source` / `media_type` / `annotations`（排序元组）/ `relation_types` / `classes` / `tasks` / `identities` / `fields` / `splits` / `retrieval` / `provenance` / `ignore_index`；方法 `resolve_file(value, field_name)` / `resolve_media(uri)` |
| 输入 | `path` 为文件；spec 路径、root、清单/关系/划分文件相对 spec 目录；媒体相对 root。不在 spec 内再读取 v1 结构 |
| 输出 | 校验通过的 spec；`resolve_media` 拒绝绝对路径与逃逸；`resolve_file` 用于清单/关系/划分/协议文件 |
| 异常 | 全部 `DatasetSpecError`（缺文件/YAML 语法/重复键/非 mapping/缺 `version`/非 2/v1 或混合旧键/未知键/类型/枚举/路径逃逸/root 不存在/跨字段冲突/protocol 与切分不符等），消息含 hint；不迁移、不自动补字段 |
| 约束 | 只支持 version 2；`load_spec` 不读取 `data_type`（已派生）；没有 `spec.class_names()`/`spec.num_classes()`/`from_yaml()` 旧方法——v1 方法随 v1 schema 退出，由 `load_spec`/`V2DatasetSpec` 取代；等价入口：`spec.classes`/`spec.tasks[*].classes`（多任务）、`spec.ignore_index` 与 `DVXDataset.classes`/`task_names`/`task_num_classes`/`num_classes`/`ignore_index` 等派生属性；`DVXDataset` 可直接接收路径或已加载 spec |
| 实现位置 | `dvisionix/data/spec/v2/schema.py:1415-1585`（`load_v2_spec`）、`dvisionix/data/spec/schema.py`（公开门面） |

### 2.8 `SampleRef` / `ClassTable` / 规范视图 / 切分清单

#### C-DATA-08 `SampleRef`、`ClassTable`、`build_v2_dataset`、`PartitionManifest`

| 项 | 内容 |
|---|---|
| 签名 | 公开类型 `SampleRef`（`dvisionix.data.spec.refs`，`dvisionix.data`/`dvisionix.data.spec` 导出）：`image_path`（绝对）/ `rel_path`（相对 root 的 posix，含扩展名）/ `task` / `label` / `boxes` `(N,4) float32` xyxy / `labels` `(N,) int64` / `segments`（`list[(P,2) float32]`）/ `segment_labels` / `ann_path`（仅直接 LabelMe）/ `image_size`（总为 `(H,W)`）/ `meta`（仅源原生）/ `ignore_segments`（void 多边形）。`ClassTable(names)` 及 `index` / `name` / `to_list` / `has` / `__len__` / `__contains__`。`build_v2_dataset(spec) -> V2Dataset`、`audit_v2_dataset(spec) -> AuditReport`（`ok`/`errors`/`warnings`/`report` + `to_dict()`；只读审计，领域错误收进报告而不抛出）；`generate_partition_manifest(spec, splits, *, seed=None, isolate=None) -> PartitionManifest`（`splits` 为 `{split: [sample_id...]}`；接受路径或已加载 spec）；`IsolationPolicy`、`ConversionResult` |
| 输入 | `build_v2_dataset` 接受路径或已加载 spec；会适配来源、校验标注/身份/组/关系并解析切分（group_ratio 等）但不写盘。`generate_partition_manifest` 接受人工选定或来源产生的分区成员，须完整覆盖/不重叠并满足隔离；不接受 v1 清单或裸下标 |
| 输出 | `V2Dataset`：`spec` / `records`（规范 `CanonicalRecord` 元组）/ `relations` / `splits`（split→样本 ID 元组，升序）/ `protocols` / `report`（来源计数、诊断、分组审计、指纹）/ `native_meta` / `classes` / `task_names` / `task_num_classes` / `ignore_index` / `data_type`（派生）。`PartitionManifest`（`dvisionix.data.spec.v2.splits`，公开导出）：`version=2`、`source_fingerprint`、`partition_fingerprint`、`seed`、`isolate`、`splits`（仅声明分区，ID 升序、唯一、完整覆盖）；`generate_partition_manifest` 经同一规范化路径计算校验值，不靠手写猜测 |
| 异常 | `DatasetSpecError`（spec 非法、ClassTable 构造非法）、`AnnotationError`（来源/标注/路径/重复/未知类/越界/非法几何等）、`SplitError`（切分/隔离/清单/指纹/旧对象）；`audit_v2_dataset` 把领域错误收进结构化报告（`ok=false` + errors） |
| 约束 | `refs` 是只读投影，每次访问返回新副本；`meta` 不包含用户 `attributes`；`image_size` 总来自可验证媒体记录（folder 也在 v2 中填充）；`ann_path` 对转换 JSONL/CSV/YOLO 为 `None`；样本 ID 为相对媒体路径去扩展名（多任务含 task.path）；源级诊断（缺 JSON、尺寸、伪标签、`imageData`、跳过）不写入规范记录的内容指纹；`build_v2_dataset` 只读、不移动/改名/删除源文件 |
| 实现位置 | `dvisionix/data/spec/refs.py`、`classes.py`、`v2/{dataset,records,sources,splits,diagnostics}.py` |

### 2.9 切分类型、分组与不变量

#### C-DATA-09 `splits.type` 与切分不变量

| 项 | 内容 |
|---|---|
| 类型 | `group_ratio`：按 `ratios`/`seed`/`stratify`/`group_by`/`group_regex`/`media_hash` 生成；`source`：`dir_map` 或 yolo `split_dirs` 的来源归属；`manifest`：唯一指纹 manifest 的显式分区（加载校验见 C-DATA-14） |
| 输入 | 规范记录与分组/身份/媒体哈希；`group_ratio` 的 `ratios` 只含声明分区；source 的 `dir_map` 相对 root（多任务相对 task.path），最长目录优先并告警多命中；`manifest` 的 `path` spec 相对 |
| 输出 | `V2Dataset.splits`：split→升序样本 ID；声明分区均**非空**、互不重叠、并集等于全部规范样本 ID；`report["splits"]` 含 `type`/`parameters`（种子、比率、分层、分组、dir_map、隔离策略等）与组审计（groups/per_split/cross_split/examples）；`group_ratio` 的 `group_by` 保证同组不跨 split；`source`/`manifest` 的 `group_by` 只审计并告警，不改变归属 |
| 异常 | `SplitError`：非法类型/比率/种子/分层/分组、分组无法满足隔离、`group_ratio` 无法为声明分区给出非空且不跨组/身份的结果、source 未覆盖或目录非法、最终重叠/漏样本、manifest 指纹/结构/隔离/陈旧失败、传入旧对象/裸映射/下标列表 |
| 约束 | **不变量**：不重叠、完整覆盖、声明分区非空；不造假验证集、不拆身份/组、不隐式挪样本到 train（v1 的 train 兜底/空分区允许已按批准退出）；`group_ratio` 先按稳定 ID/组排序再以 seed 确定性分配，输入顺序不影响结果；`stratify=class` 保持分类/多任务 `(task,label)` 意图，检测按主类+框数分层、空标注归 `__empty__`，无法分层样本归 `__unlabeled__` 并告警；`media_hash=true` 时内容重复不得跨 split，默认亦报告内容重复；`source` 的 dir_map 未覆盖样本拒绝；`manifest` 取代 v1 `list` |
| 实现位置 | `dvisionix/data/spec/v2/splits.py`（`PartitionManifest`、`generate_partition_manifest`、`build_splits_v2`、分组/分层/隔离） |

### 2.10 labelme 解析与栅格化

#### C-DATA-10 labelme 解析与栅格化

| 项 | 内容 |
|---|---|
| 签名 | 公开原语 `parse_labelme_file(json_path, class_table, ignore_labels, allowed_shape_types, pred_score_field="pred_score", pred_score_min=None) -> tuple[list[np.ndarray], list[int], list[int], int]`；`polygons_to_mask(polygons, labels, height, width, background=0) -> np.ndarray`；公开类型 `ClassTable`。目录级读取统一走 `load_spec` / `build_v2_dataset` / `DVXDataset`（不再有 `scan_labelme`） |
| 输入 | 图片与 `<stem>.json` 同目录同名；v2 的 `source.labelme.shape_types` 决定保留类型；`parse_labelme_file` 的 `allowed_shape_types` 由调用方显式给出；尺寸/伪标签等选项来自 `source.labelme`；**单文件原语不做目录遍历、媒体哈希、切分或图像尺寸校验** |
| 输出 | v2 目录读取：规范记录（检测 `annotations=[BoxAnnotation...]`，语义分割 `PolygonAnnotation` 含 class 或 `ignore: true`）+ `SampleRef` 投影（`boxes`/`labels` 或 `segments`/`segment_labels`/`ignore_segments`）；来源计数与诊断（`skipped_missing_json`、`skipped_shapes`、`image_data_samples`、`pseudo_total/dropped`、`image_size_mismatch_samples` 等）。`parse_labelme_file` 返回四元组 `(多边形列表, 多边形类别 id 列表, 矩形框类别 id 列表, 跳过形状数)`，不返回框坐标、void 或伪标签计数；`polygons_to_mask` 返回 `(H,W)` int64，背景 0、后写覆盖、先 clip 再四舍五入 |
| 异常 | `AnnotationError`（JSON 缺失/损坏/顶层或形状非法/点非法/NaN/未知 label/内嵌 `imageData` 且 `image_data=error`/矩形越界、负向、退化或顶点不足/多边形结构或点非法（顶点不足的 polygon 计入 `skipped_shapes`，不报错）/`image_size_check=error` 尺寸不一致或实际尺寸不可读/置信度越界等；消息带 hint）；`DatasetSpecError`（非法 shape_types/options、跨字段不相容、labelme 来源声明 class 等） |
| 约束 | 缺同名 JSON 的图片跳过并聚合告警；`"shapes": []` 是合法负样本；`ignore_labels` 先丢弃；`void_labels` 保留为 void，优先于 `ignore_labels`，仅语义分割；低于 `pred_score_min` 的伪标签整条丢弃、另记 `pseudo_dropped`、不计 skip；其它形状计 skip；隐藏项跳过；`recursive=false` 只看 root 本层；`imageWidth`/`imageHeight` 缺失时读图兜底并告警；v2 规范矩形严格拒绝越界/负向/退化（对 `project/data` 只读探测为 0），不保留 v1 宽松路径。**诊断不进入规范记录内容/来源指纹**；`check_dataset` 以 warn 扫描并把尺寸不一致计入 errors（exit 1） |
| 实现位置 | `dvisionix/data/parsers/labelme.py`（`parse_labelme_file`、`_read_labelme`/`_verify_image_size`/`_read_image_size` 由 v2 适配复用）、`parsers/folder.py`（目录 helper）、`parsers/rasterize.py`、`dvisionix/data/spec/v2/sources.py`（LabelMe 适配） |

### 2.11 `DVXDataset`

#### C-DATA-11 `DVXDataset`

| 项 | 内容 |
|---|---|
| 签名 | `DVXDataset(spec: str \| os.PathLike \| V2DatasetSpec, split: str = "train", transforms=None, task: Optional[str] = None, split_result: Optional[PartitionManifest] = None)`；公共类 `dvisionix.data.DVXDataset` 继承 v2 视图（实现 `V2DatasetView`）；`__getitem__(index) -> dict` |
| 输入 | `spec` 路径或已加载 v2 对象；v1 路径在 `load_spec` 处即拒绝；`split` 必须在切分结果中；`task` 仅多任务分类可用且必须是已声明任务名；`split_result` 给定时只接受 `PartitionManifest`（不允许 v1 `SplitResult`/裸映射/下标列表），不重算、不读 spec 清单文件 |
| 输出 | 只读属性：`spec` / `split` / `data_type`（派生）/ `classes`（多任务为 None）/ `task_names` / `num_classes`（多任务为 None）/ `task_num_classes` / `ignore_index`（来自 `semantics.ignore_index`）/ `task_type` / `refs`（当前 split/task 的 `SampleRef` 新副本）/ `split_result`（`PartitionManifest`）。样本字段：`image` 已加载 numpy/Tensor（RGB uint8 `(H,W,C)`），分类 `label: int`，多任务 `label: int` + `task: str`，检测 `boxes: float32 (N,4)` xyxy + `labels: int64 (N,)`（空标注 `(0,4)`/`(0,)`），分割 `mask: int64 (H,W)`（取样本时栅格化，背景 0、void 以 `semantics.ignore_index` 覆盖且优先）；见 C-DATA-06 |
| 异常 | `DatasetSpecError`（spec 类型/校验/任务参数用错）；`AnnotationError`（来源/标注读取）；`SplitError`（split 名非法/切分缺失/`split_result` 类型、来源或分区指纹/ID 完整性/隔离/陈旧失败）；`DatasetError`（样本字段或 collate 前提不满足）；v1 spec 的旧格式加载错误为 `DatasetSpecError` |
| 约束 | 构造期适配来源、校验契约并解析/校验切分；传入 `split_result` 时按 manifest 的来源/分区指纹、完整唯一 ID 与隔离校验，失败 `SplitError`，**不重算**；掩码不缓存、每次取样本重新栅格化；默认 `collate_fn`：detection→`detection_collate`、segmentation→`segmentation_collate`、其它 None（DataLoader 仍需显式传）；未注册 `DATASETS`（`DR-DATA-11`）；`task` 过滤后为空只告警不报错；不写源文件；不保留 v1 reader/索引切分/兼容层（ADR-0018） |
| 实现位置 | `dvisionix/data/dvx_dataset.py`（公开子类）、`dvisionix/data/spec/v2/view.py`（视图与栅格化）、`spec/v2/dataset.py`、`spec/v2/splits.py` |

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


### 2.14 切分清单结构

#### C-DATA-14 `PartitionManifest` 文件结构

| 项 | 内容 |
|---|---|
| 清单结构 | `splits.type: manifest` 的 JSON/YAML 文件为单一映射：`version: 2`、`source_fingerprint`（规范记录、类序、关系及媒体内容的组合摘要）、`partition_fingerprint`（样本 ID 与分区归属）、`seed`（随机划分记录；外部固定分区为 `null`）、`isolate: {identity, group, media_hash}`、`splits: {train: [...], val: [...], test: [...]}`（只列声明分区，ID 升序唯一完整覆盖）。重复键拒绝并定位；源根位置、源格式、输入顺序与转换模式不参与逻辑摘要；不接受裸 `{split: [sample_id]}` 或旧 `SplitResult` 字段 |
| 清单校验 | `DVXDataset(split_result=PartitionManifest)` 与 `build_v2_dataset` 读取 manifest 时校验：版本、结构与类型、来源指纹（规范记录/类序/关系/媒体）、分区指纹（ID 与归属）、ID 唯一且完整覆盖、隔离规则及 `media_hash` 要求的实际隔离；样本/标注/媒体变化导致陈旧时 `SplitError`。只在 spec 已声明该 manifest 或显式传入对象时使用；不读 v1 `SplitResult`/下标清单；人工选定分区必须经 `generate_partition_manifest` 生成校验值，不靠手写猜测 |
| 实现位置 | `dvisionix/data/spec/v2/splits.py`（`PartitionManifest` 结构、生成与校验）、`v2/dataset.py`（加载） |

### 2.15 转换与 `convert_dataset`

#### C-DATA-15 `convert_v2_dataset` 与 `convert_dataset`

| 项 | 内容 |
|---|---|
| 转换 API | `convert_v2_dataset(spec, out, *, mode="reference"|"copy", report_path=None) -> ConversionResult`（`dvisionix.data.spec` 导出）；`ConversionResult` 至少含 `out_dir`、`spec_path`、`report_path`、`mode`、`fingerprints`（source/splits 等，字段以代码为准）；CLI `tools/convert_dataset.py --spec --out --mode reference|copy [--report]`（见 `09-tools-cli.md` C-TOOL-10） |
| 输入 | v2 spec 与源数据；`mode=reference` 仅索引/引用源媒体（转换输出内使用相对/引用路径），`copy` 复制媒体到输出 `data/`；`out_dir` 必须是新的独立目录，不能等于/位于源 root 内，不得覆盖非空输出；`--report` 目标必须不存在（排他新建），symlink 逃逸拒绝；源树只读 |
| 输出 | 独立输出目录：`dvx_dataset.yaml`（v2、JSONL 规范记录 source、固定 manifest 分区；reference 的 `root` 指向源媒体，copy 的 `root` 指向输出 `data/`）、媒体引用/副本与可选报告；直接读取、引用转换与复制转换的 source/partition 逻辑指纹一致；报告记录来源/分区指纹与校验信息 |
| 异常 | `DatasetSpecError`（spec 非法/v1）、`AnnotationError`（来源/标注/媒体错误）、`DatasetError`（输出冲突/位于源 root/非空输出/report 已存在/写入失败等，具体以 `writer.py` 为准）、`SplitError`（切分或隔离无法满足）；CLI 捕获 `DVisionixError`/`OSError` → 退出码 1 |
| 约束 | 不迁移 v1 spec/清单；不重命名/移动源媒体（copy 只写独立输出）；转换后分组由生成 manifest 承载，源级诊断不入 source 指纹；转换 JSONL 无原生 meta；参考与复制不因绝对路径/输入顺序改变逻辑指纹；重复运行同一输出/报告路径明确拒绝 |
| 实现位置 | `dvisionix/data/spec/v2/writer.py`、`v2/splits.py`（manifest 生成/校验）、`tools/convert_dataset.py` |

## 3. 模块级规则

| 规则 | 说明 | 关联 |
|---|---|---|
| 类别表即标签空间 | `classes` / `tasks[*].classes` / `ClassTable` 的**顺序就是 label id**；重名、空名、未知 label 一律报错，不得重排已用于训练的类别表 | `DR-DATA-01` |
| `data_type` 语义 | 不再写入 v2 spec；从 `semantics`/`tasks` 派生 `classification`/`multi_task_classification`/`detection`/`segmentation`，训练视图只读暴露；无对应内置视图时为 `None`（不强行归入四类） | `DR-DATA-02` |
| 切分不变量 | 声明分区互不重叠 / 完整覆盖 / 声明分区非空；任何模式最终校验都执行，失败 `SplitError`；不造假验证集、不拆身份/组、不隐式挪样本 | `DR-DATA-03` |
| group_ratio 确定性 | 按稳定 ID/组排序 + `seed`；比例守恒；`stratify` 只对 group_ratio 生效；无法满足声明分区/隔离时拒绝；输入顺序不影响结果 | `DR-DATA-04`、`DR-DATA-05` |
| 切分指纹与陈旧清单 | 唯一 `PartitionManifest`（`version: 2`、`source_fingerprint`、`partition_fingerprint`、`seed`、`isolate`、`splits`）；来源/分区指纹、ID 完整唯一、隔离不符即 `SplitError`；样本/标注/媒体变化导致陈旧即拒绝；`DVXDataset(split_result=...)` 不重算、不读回 spec 清单；v1 下标 `SplitResult`/裸清单拒读 | `DR-DATA-03` |
| 检测分层 | 检测 `stratify: class` 按主类+框数分箱分层、空标注归 `__empty__`；缺标签/分割无类别样本归 `__unlabeled__` 并告警（`stratify_unlabeled`）；检测/分割默认仍 `none` | `DR-DATA-05` |
| 尺寸一致性 | `source.labelme.image_size_check` 默认 `error`：JSON 声明尺寸 ≠ 实际 → 读取期 `AnnotationError`；`warn` 汇总告警 + `SampleRef.meta["image_size_mismatch"]`；`ignore` 不校验；`check_dataset` 以 warn 扫描并计入 errors（`BUG-052` fixed@8317b81） | `DR-DATA-07`、`C-TOOL-06` |
| 伪标签缺口 | `source.labelme.pred_score_min=None` 仍校验 `pred_score∈[0,1]`（历史 0–100/非数值标注会报错，`BUG-061` open）；阈值过滤后空 GT 与原本空 GT 不区分、缺 per-split/per-class 构成（`BUG-078` open） | `BUG-061`、`BUG-078` |
| source / manifest 严格性 | source `dir_map`：每样本必须命中至少一个目录、多命中按最长目录 + warning；必须含 `train`；yolo `split_dirs` 自带分区；manifest：唯一结构/指纹校验，旧 list 格式拒读 | `DR-DATA-06` |
| labelme 语义 | `shape_types` 必填且与语义相容；`ignore_labels` 先丢；`void_labels` 命中保留为 void（取样本时写 `semantics.ignore_index`，优先于 ignore）；低于 `pred_score_min` 的伪标签整条丢弃并单独记账；其它形状计跳过；缺 JSON 跳过并聚合告警；空 `shapes` 是负样本；`imageData` 默认忽略并计数；越界/负向/退化矩形严格拒绝；诊断不入内容指纹 | `DR-DATA-07`、`BUG-012`、`BUG-014` |
| 空标注是合法负样本 | 检测允许 `boxes=(0,4)` / `labels=(0,)`；不得因为「没有目标」丢弃样本；伪标签全被阈值过滤后该图自然退化为负样本，仍保留 | `DR-DATA-09` |
| 训练/验证不得共享样本 | 训练入口分别以 `train=True/False` 构造预设 train/val，`data.split`/`data.image_set` 会被拒绝（`BUG-007` fixed@6b45ae8）；切分只保证**下标层面**不重叠；语义近重复由 `splits.group_by` 整组分配解决（`BUG-013` fixed@7498318），未配置时仍可能跨 split。**已知缺口（真实数据审计）**：内容级精确重复（sha256）跨 split 仅靠 `group_by` 的 dir/filename 无法覆盖（`BUG-076` open）；`splits.group_by: dir` 在 `folder_per_class` 上会产生空 val 且 `check_dataset` 仍 `ok=true`（`BUG-077` open） | `DR-DATA-10`、`BUG-076`、`BUG-077` |
| group / session 切分 | `splits.group_by` + `group_regex`：group_ratio 同组整组分配、不跨 split；source/manifest 不改变归属、只审计告警；`report["splits"]["groups"]` 记录 `cross_split`；`meta` 原生优先、attributes 回退、冲突告警且不写回 | `DR-DATA-03`、`DR-DATA-05` |
| 非破坏性 | 扫描、切分、加载都**不移动/改名/删除**原始文件；掩码只在取样本时内存生成 | `DR-DATA-03` |
| 归一化单一来源 | `data.mean/std` → `resolve_normalization` → 内置 Task `build_transforms(mean=, std=)` → 预设 `ImageNormalize` → `PreprocessSpec.from_pipeline` → 导出 sidecar / 推理 `PreprocessPipeline(spec)`；默认 ImageNet；非法值 `ConfigError`（`BUG-045` fixed@61fc886） | `DR-BOX-08`、`DR-ART-07` |
| 坐标与 dtype 分层 | 数据层 boxes=float32 xyxy 像素、labels/mask=int64；头内部坐标另立契约；掩码背景=0 与训练 `ignore_index` 是两套语义 | `DR-BOX-01`、`DR-BOX-07` |
| collate 约定 | 检测 boxes/labels 保持 list、分割 mask 可 stack；检测/分割的 DataLoader 必须显式传 `collate_fn`；缺省参数时 `BaseDataset` 回退子类类级属性（`BUG-008` fixed@b0dd1ee） | `DR-BOX-09` |
| 预设语义（P0/P1 批次已修） | 预设 `split`/`image_set` 由 `train` 推导、显式操作参数在训练入口被拒绝（`BUG-007` fixed@6b45ae8）；预设类别 id 全部重映射为连续 0-based 并暴露 `id2label`/`label2id`/`raw_id_to_label`（`BUG-048` fixed@76215ed）；分割 spec 0 号必须是 `__background__`（`BUG-009` fixed@751da65）。**默认值仍是安全边界**：`pred_score_min` 默认 `None`（不过滤伪标签）、`group_by` 默认 `None`（不分 group）、分割指标默认仍含背景类——真实数据训练/评估需显式配置对应开关。**已知缺口**：`image_size_check` 默认 `error`（`BUG-052` fixed）与切分指纹（`BUG-051` fixed）已启用；ADE20K 预设目录名与官方不符（`BUG-071` open）；`pred_score_min=None` 仍校验分数值域（`BUG-061` open）；真实数据**当前不能宣称 baseline 可信**（默认 spec 未启用治理配置，见 [status.md](../todo/status.md)） | `DR-DATA-10`、`BUG-012`、`BUG-013`、`BUG-014`、`BUG-048`、`BUG-061`、`BUG-071` |
| S1-T 只读接缝 | 扩展任务只读数据语义：`dataset.canonical.data_semantics`（或 dataset 自身只读 `data_semantics`）的 `data_type`/`annotations`，以及 `fingerprints.data`/`splits` 与 `sample_ids`；DVX 数据要求扩展声明 `accepted_data_types` 或 `required_annotations`（至少一个非空）且逐项匹配。非 DVX 数据继续旧的 `data_type` 渐进契约。D 侧不因 T 改动任何 reader/spec/view/切分/转换语义；数据指纹缺失时扩展可自报，否则标 `unreported` | `C-TRAIN-17`、`ADR-0019`、`DR-DATA-02/03` |

## 4. 错误、降级与可选依赖

- 领域异常：`DatasetSpecError`（v1/缺版本/混合旧键/未知字段/非法枚举/路径或 root 错误/跨字段冲突/非法 `source.labelme` 选项等）、`AnnotationError`（来源/标注读取、严格几何、尺寸不一致、未知类别、媒体不可读等）、`SplitError`（切分/隔离/分组/清单/指纹/旧对象/陈旧）、`DatasetError`（转换输出保护等）——三者（含 `DatasetError`）均带 `hint`；`DVXDataset` 组样本失败时直接抛相应领域异常。
- 裸异常（数据侧，`BUG-053` 未覆盖）：`CustomDataset` 空样本 `ValueError`；`BaseDataset` 读图/读掩码失败 `FileNotFoundError`、类型不支持 `TypeError`；几何/裁剪变换 `ValueError`；`AlbumentationsWrapper` 缺依赖 `ImportError`；预设 root 不存在 `FileNotFoundError`。`resolve_normalization` 与 `data.mean/std` 非法值例外：抛 `ConfigError`（`BUG-045`）。
- 告警语义（`UserWarning`，不中断）：缺同名 labelme JSON（聚合一次）、内嵌 `imageData` 计数、JSON 缺尺寸用图片兜底、`image_size_check=warn` 的尺寸不一致（聚合一次 + 每样本 `SampleRef.meta`）、folder 未归类/root-loose 图片计数、`group_by=meta` 原生/attributes 冲突、`image_ext` 自动补点、`DVXDataset` 单任务过滤后为空、`stratify_unlabeled`；`Sample` 未知字段经 `logging` 每个字段名只告警一次。预设的未映射原生 id **不是**告警而是 `AnnotationError`。
- 非 `warnings.warn` 的统计性提示：无 `SplitResult.stats`；v2 切分报告写入 `build_v2_dataset(...).report`（`splits.parameters`、`splits.groups`、来源 counts/诊断、指纹），由 `audit_v2_dataset` / `tools/check_dataset.py` 展示；`SampleRef.meta` 仅保留源原生元数据（folder `class_name`、LabelMe 解析诊断），不写回用户 attributes。
- 可选依赖：albumentations（构造期惰性导入）、pycocotools（COCO 预设构造期）、torchvision（CIFAR/VOC 预设构造期）；缺失抛 `ImportError`，**无静默降级**。数据层核心（spec/v2/parsers）只依赖 pyyaml/cv2/numpy。

## 5. 兼容性

- **S1-D（ADR-0018，已随 v2.0.3 本地发布；破坏性）**：DVX 只支持 `version: 2`；v1 spec（`data_type`/`layout`/`parse`/`seg_mode`/`ignore_index`）、`scan_samples`/`build_splits`/`SplitResult`/`scan_labelme`/`scan_folder_per_class` 退出；旧文件与旧对象在原唯一入口拒读，不双读、不迁移。公开 `DVXDataset`/`load_spec`/`ClassTable`/`parse_labelme_file`/`polygons_to_mask` 保留；`DVXDatasetSpec` 为 `V2DatasetSpec` 别名；`SampleRef` 迁至 `data.spec.refs`；切分结果改为 `PartitionManifest`（`generate_partition_manifest`）。`data_type` 从语义派生；`root` 改为必须相对 spec 目录；v2 显式 `shape_types`、严格矩形/退化/越界、声明分区非空/隔离不足拒绝、`image_size` 总为 `(H,W)`、`meta` 仅源原生、诊断不入内容指纹。`project/data` 四套 v1 spec 未改写，需按 v2 重写后才能用于训练/体检；S1-D 获批 A 范围（AC-03 身份/划分/三路子集与 AC-08 例外）已独立通过（r7，证据包 `delivery-evidence/S1/D/review/S1-D-r7-task19-final-review.md`）；不宣称完整 AC-03/AC-08、真实数据 baseline 或发布。
- v1.1：裁剪尺寸不足从「静默返回/静默缩小」改为默认 `on_small="error"`；`ToTensor`/`MaskToTensor` 的 mask 恒为 `long`；几何变换入口校验 boxes/labels 数量；`Sample.unknown_keys()` 告警；pipeline 拒绝重复归一化。
- v1.1.1：合成数据 train/val 使用不同 split 前缀（数据泄漏修复，属入口行为）。
- v2：新增 DVX 数据层（`DVXDataset` + `dvx_dataset.yaml` v1）与 `data_type` 四类；预设 pipeline 类保留「兼容旧 API」类名，仍是内置任务现用实现（`stable`）。
- v2.0.2 正确性批次（`ADR-0012`）：公开数据集预设 `split`/`image_set` 默认改为 `None` 并由 `train` 推导；训练入口对 `data.split`/`data.image_set` 抛 `ConfigError`；扁平 ImageFolder 的验证侧报 `FileNotFoundError`；分割 spec 强制 `classes[0]=="__background__"`（新增公开常量 `SEGMENTATION_BACKGROUND_CLASS`）且 `init_dataset` 草稿自动补背景。**破坏性变更**：以上入口/规格行为对旧配置不再兼容，迁移方式见 `ADR-0012` 与 `CHANGELOG`。
- v2.0.2/v2.1 修复批次（已随 v2.0.2 发布，P1）：公开数据集预设类别 id 全部重映射为连续 0-based 并暴露 `id2label`/`label2id`/`raw_id_to_label`（`BUG-048` fixed@76215ed，历史预设标签映射/预训练结果不可比）；新增 `splits.group_by`/`group_regex`（ratio 整组分配、dir/list 只审计告警，`BUG-013` fixed@7498318）；分割 void 像素按 `parse.labelme.void_labels` + `spec.ignore_index` 栅格化（`BUG-014` fixed@971fa13，无 void 标注时行为不变）；labelme 新增 `pred_score_field`/`pred_score_min` 伪标签过滤（默认不过滤，历史行为不变，`BUG-012` fixed@41fed1d）；`BoxSyncPad` 新增 `pad_left`/`pad_top` 并把实际 padding 写回 `sample["meta"]`（`BUG-043` fixed@b73e63f）。以上新增字段均为可选，默认值保持旧行为；显式启用会改变数据/指标口径，见 `CHANGELOG`。
- v2.1 P2 批次（`BUG-051`/`052`/`045`/`050` fixed，已随 v2.0.3 本地发布）：`SplitResult` **新增** `fingerprint`/`sample_count` 字段（旧切分文件可读；保存后带指纹；数据集增删/改名/换序后旧切分加载/使用报 `SplitError`，旧同数仅告警）；检测 `stratify: class` 由随机退化改为「主类 + 框数分箱」分层、空标注 `__empty__`，检测缺 labels/分割归 `__unlabeled__` 并告警；`parse.labelme.image_size_check` 新增且**默认 `error`**（存量尺寸错标数据在默认配置下由可训练变为扫描期 `AnnotationError`，需修标或显式 `warn`/`ignore`）；`data.mean/std` 真正进入训练/导出/推理预处理（历史自定义 mean/std 且未配置时行为不变=ImageNet；显式配置者训练与部署预处理口径改变）；`data.max_boxes` 新增（默认 1 保持旧行为；显式 >1 改变合成检测数据）；`data.return_meta` 从配置白名单移除并抛 `ConfigError`。以上行为变更已随 v2.0.3 本地发布；`CHANGELOG` `[2.0.3]` 与 ADR-0015 已补写。
- **破坏性变更定义**：修改 `Sample` 字段名/语义、DVX schema 字段语义或 version、切分不变量、`DVXDataset` 只读属性、collate 输出结构 → 必须 ADR + 主版本；新增 `data_type`/字段是向后兼容的（旧 spec 不写即不受影响）。

## 6. 已知边界汇总与 inventory 一致性

| 边界 | 影响 | ID |
|---|---|---|
| `DVXDataset` 未注册 `DATASETS` | `build_dataset({"type": "dvx"})` 不可用，只能经入口 `data.dataset: dvx` + `data.spec` 构建（v2 规格） | `DR-DATA-11` / `LIM`（未实现清单） |
| 伪标签默认不过滤 | `source.labelme.pred_score_min` 默认 `None`；真实 det 数据未显式配置时仍会用自动标注训练/评估 | `BUG-012`（已修能力，默认未开启） |
| 近重复默认不分 group | `splits.group_by` 默认 `None`；未显式配置时 ratio 切分仍可能把同帧/连续帧分到 train 与 val | `BUG-013`（已修能力，默认未开启） |
| 分割指标默认含背景 | `exclude_background`/`exclude_classes` 默认关闭；Cityscapes 口径需显式开启 | `BUG-014`（已修能力，默认未开启） |
| `seg_mode: query` / protocols.retrieval | v2 不再有 `seg_mode`（旧键拒读）；`protocols.retrieval` 供 S1-R 内置检索任务/评价使用（val 派生/test 固定协议，D 报告保留）；R2 已按获批范围独立通过（训练 `identity_batch`/`metric`/`joint` 与 `pair_relations=true` 下的训练 `ignore_pair`；task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`）；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围，完整 AC-07 与超出范围能力未实现 | `LIM-006`/`LIM-009`（未实现清单）、[10-retrieval.md](10-retrieval.md) |
| `pred_score` 默认路径校验过严 | `pred_score_min=None`（默认不过滤）时仍强制 `pred_score∈[0,1]`；历史 0–100 分数/非数值标注在默认路径直接 `AnnotationError`（BUG-012 引入过滤前是忽略） | `BUG-061`（open） |
| 伪标签阈值语义/审计不足 | 高阈值过滤后空 GT 与原本空 GT 不区分、缺 per-split/per-class 伪标签构成；阈值策略需入 ADR | `BUG-078`（open） |
| 内容级精确重复跨 split | sha256 精确重复（如 multicls 同 logo 样本）跨 split，filename/dir group 无法覆盖；审计无内容哈希维度 | `BUG-076`（open） |
| `group_by: dir` 空 val | `folder_per_class`（cls/multicls）按目录分组会产生空 val，`check_dataset` 仍 `ok=true` 仅 warning | `BUG-077`（open） |
| ADE20K 预设目录布局 | 预设目录名与官方 ADE20K 布局不一致（`images/` vs `images/training` 等），真实数据加载受影响 | `BUG-071`（open） |
| 真实数据 baseline 不可宣称可信 | 默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`；内容重复、伪标签阈值与分类级评估口径待治理（`RM-v2.1-09` 暂缓）；且 `project/data` 仍为 v1 规格，本切换不改写 | `BUG-061`/`076`/`077`/`078`、[status.md](../todo/status.md) |

> v2.0.2/v2.1 修复批次已关闭的边界（`BUG-007` 预设 val==train、`BUG-008` collate 遮蔽、
> `BUG-009` 分割草稿缺背景、`BUG-012` 伪标签过滤缺失、`BUG-013` 无 group 切分、`BUG-014`
> `ignore_index` 空转/背景可排除、`BUG-043` pad/meta、`BUG-048` 预设类别映射、`BUG-051`
> 切分指纹/检测分层、`BUG-052` 尺寸校验）不再列为「已知边界」；上述四条「已修能力、默认未开启」
> 是**默认值口径**而非缺陷，真实数据批次需显式配置。新语义与迁移见 `ADR-0012`、`ADR-0013`
> 与本文件对应条目。

inventory 一致性：本契约覆盖 `dvisionix/data/*` 的公开导出（`dvisionix.data.__all__`）、`dvisionix.data.spec.__all__`、`dvisionix.data.parsers.__all__`、`dvisionix.data.transforms.__all__`（含 `resolve_normalization`）、`DATASETS` 的全部注册键（含预设别名，运行时 `Registry.keys()` 为准，数量见 [status.md](../todo/status.md)）与 `TRANSFORMS` 中属于 data 层的注册键。`_inventory.md`（自动生成）应逐项能在本文件找到；**该覆盖检查目前靠人工/`_inventory.md` 评审，`check_docs.py` 尚未实现机器校验（`BUG-075` open）**；`DVXDataset` 不在 `DATASETS` 键中，属预期缺口而非漏写。
