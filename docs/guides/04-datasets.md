# DVX 数据集（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: DVX schema/字段、`tools/init_dataset.py`、`tools/check_dataset.py`、`DVXDataset` 行为、真实数据实例或数据工具默认值变化时
> 相关: [../contracts/03-data.md](../contracts/03-data.md)、[../domain/data-semantics.md](../domain/data-semantics.md)、[15-troubleshooting.md](15-troubleshooting.md)、[../todo/bugs.md](../todo/bugs.md)

## 1. 你能做什么

用「一个数据目录 + 一份 `dvx_dataset.yaml`」描述分类 / labelme 检测 / 语义分割 / 多任务分类数据，不写 Dataset 类就能读图、切分、体检并接入训练。适用于自己的新数据与仓库外真实工业数据；不适用于样本在内存中动态生成的场景（用 `CustomDataset`）或非静态图像任务（见 [../todo/unimplemented.md](../todo/unimplemented.md)）。

## 2. 前置条件

- 已安装环境（[01-installation.md](01-installation.md)），在仓库根目录执行命令。
- 数据目录可读；**扫描与切分不移动/改名/删除任何文件**。`project/data/` 下的真实数据在仓库外且**只读**，不要写改。
- 类别名是字符串：纯数字（如 `7`）必须加引号写成 `'7'`，否则 YAML 会推断成 int。

## 3. 快速步骤

```bash
# 1) 只读扫描，生成规格草稿（不写数据目录；不写 --out 时只打印到 stdout）
python tools/init_dataset.py --root /path/to/my_cls --data-type classification \
  --out /path/to/my_cls/dvx_dataset.yaml

# 2) 人工确认 classes 顺序（顺序即 label id）后体检 + 切分预览
python tools/check_dataset.py --spec /path/to/my_cls/dvx_dataset.yaml --split-preview

# 3) 直接加载（编程式）
python -c "from dvisionix.data import DVXDataset; ds = DVXDataset('/path/to/my_cls/dvx_dataset.yaml', split='train'); print(len(ds), ds.num_classes, ds[0]['label'])"

# 4) 接训练入口（示例配置的 data.spec 是占位路径，必须覆盖）
python tools/train.py --config configs/examples/dvx_classification.yaml \
  --cfg-options data.spec=/path/to/my_cls/dvx_dataset.yaml --work-dir /tmp/dvx_cls --force
```

`check_dataset` 退出码：通过 `0`；有错误（未知标签、空 train、切分非法等）`1`；只有 warning 仍为 `0`。加 `--json` 时 stdout 只有 JSON。

## 4. 完整参数 / 配置

### 4.1 核心概念

- **一个数据集 = 一个根目录 + 一份 `dvx_dataset.yaml`**；规格声明「数据在哪、有什么标注、怎么切分」。
- **`data_type` 描述标注形态，不决定训练目标**：`classification` / `multi_task_classification` / `detection` / `segmentation`，与任务类型的匹配由训练前三级契约校验。
- **类别表顺序 = label id**（多任务每任务一张表）。调整 `classes` 顺序等于改变标签语义，历史模型/指标不可比；重名、空名、标注里出现未登记类名都会报错。
- **切分非破坏**：三种模式都只生成「样本下标 → split」的索引；`DVXDataset` 未注册进 `DATASETS`（`LIM-001`），编程式直接实例化、配置驱动走 `data.dataset: dvx` + `data.spec`。

### 4.2 目录布局

**`folder_per_class`（分类 / 多任务分类）**——每个类别一个目录，可再嵌套，最近的在 `classes` 中的祖先目录决定类别：

```text
my_cls/
├── dvx_dataset.yaml
├── cat/001.jpg
└── dog/2024/002.png
```

多任务分类标准结构是 `<任务>/<类别>/*.jpg`（**不要**再包一层 split 目录），每个任务自己的类别表从 0 编号：

```text
my_multi/
├── dvx_dataset.yaml
├── licence/{无,短牌照,长牌照}/*.jpg
└── logo/{一体奇瑞标,嵌入奇瑞标}/*.jpg
```

**`labelme`（检测 / 分割）**——每张图旁放同目录同 stem 的 `.json`：

```text
my_det/
├── dvx_dataset.yaml
└── batch_01/{a.jpg, a.json, b.jpg, b.json}
```

- 缺同名 JSON 的图片会跳过，扫描结束汇总一次 `UserWarning`；空标注写 `"shapes": []` 是**合法负样本**，不要删。
- 检测默认只读 `rectangle`（min/max 转 `[x1,y1,x2,y2]`），分割只读 `polygon`；其它形状计入跳过数。
- `parse.labelme.ignore_labels` 命中的 label 在未知标签检查**之前**丢弃；`__background__` 是分割 0 号类，通常同时放进 `ignore_labels`。
- `parse.labelme.image_data` 默认 `ignore`（内嵌 base64 图像按计数+告警忽略）；`error` 则直接报错。

### 4.3 spec 字段速查

| 字段 | 必填 / 默认 | 速记 |
|---|---|---|
| `version` | 必填 | 只能是 `1` |
| `data_type` | 必填 | `classification` / `multi_task_classification` / `detection` / `segmentation` |
| `layout` | 必填 | `folder_per_class` / `labelme`；与 `data_type` 组合必须合法 |
| `root` | 默认 `.` | 相对**规格文件所在目录**解析（也支持绝对路径），必须存在 |
| `classes` | 非多任务必填 | 非空、不重名、顺序即 label id；**分割** `classes[0]` 必须为 `__background__`（`load_spec` 强制）；多任务**不得**出现 |
| `tasks` | 仅多任务必填 | 每项 `{name, path, classes}`；任务名唯一、目录不重叠 |
| `splits` | 不配置则不能自动切分 | `mode`/`ratio`/`seed`/`stratify`/`list_file`/`dir_map`，见 4.4 |
| `parse` | 见上 | `recursive`/`image_ext`/`labelme.*`（`ignore_labels`/`image_data`/`shape_types`） |
| `seg_mode` | 默认 `semantic` | `query` 仅 schema 保留，数据层未实现（`LIM-006`） |
| `ignore_index` | 默认 `255` | 只校验/展示，`DVXDataset` **尚未消费**（`LIM-007`，见 4.7） |

字段类型、约束与错误语义的权威定义见 [../contracts/03-data.md](../contracts/03-data.md) 的 `dvx_dataset.yaml` 字段总表。

> **分割 spec 强制背景类（v2.0.2 起）**：`data_type: segmentation` 的 `classes[0]` 必须是 `__background__`，否则 `load_spec` 抛 `DatasetSpecError`（栅格化背景固定填 0，0 号不是背景就会把背景像素当前景类）。`tools/init_dataset.py --data-type segmentation` 生成草稿时会自动把 `__background__` 补到 0 号并去重。**存量外部 seg spec 需迁移**：手工把 `__background__` 移到 `classes` 首位（其余类别相对顺序保持不变），否则加载即报错。

### 4.4 三种切分模式与保存复用

| 模式 | 写法要点 | 特点 |
|---|---|---|
| `ratio` | `ratio: {train: 0.8, val: 0.2}` + `seed`（默认 42）+ `stratify`（分类默认 `class`、检测/分割默认 `none`） | 按 `rel_path` 排序后用 seed 打乱；输入顺序不影响结果；分层只按组内配额，**不保证每类都进 val** |
| `dir` | `dir_map: {train: split_dirs/train, val: split_dirs/val}`（相对 `root`，多任务相对 `task.path`） | 按已有目录归属；每个样本必须被覆盖，多命中按最长目录 + warning |
| `list` | `list_file: split.json`（相对规格文件） | 清单里每个 `rel_path` 必须恰好出现一次；漏项/多余/跨 split 重复都报错 |

共同保证：不重叠、完整覆盖、`train` 非空；违反抛 `SplitError`。保存与复用切分结果：

```python
from dvisionix.data import DVXDataset, SplitResult, load_spec
from dvisionix.data.spec import build_splits, scan_samples

spec = load_spec("project/data/cls/dvx_dataset.yaml")
result = build_splits(scan_samples(spec), spec.splits, spec)
result.save("work/cls_split.json")          # 之后 SplitResult.load 复用

saved = SplitResult.load("work/cls_split.json")
ds = DVXDataset(spec, split="val", split_result=saved)
```

**数据增删后必须重新生成**：旧 `SplitResult` 只查越界/重复，可能静默指向别的样本（`BUG-051`）。

### 4.5 四套真实数据实例（仓库外只读）

数据位于 `/data/lzy/DVisionix/project/data/`（在代码仓库之外、**不入库、只读**），四份 spec 均由 `init_dataset` 生成草稿后人工确认：

| 数据集 | 类型 / 布局 | 类别数 | 样本数 | 默认切分（train / val） |
|---|---|---|---|---|
| `cls` | classification / folder_per_class | 5 | 2210 | 1768 / 442，ratio 0.8/0.2，stratify class |
| `det` | detection / labelme | 20 | 1646 | 1317 / 329，ratio 0.8/0.2，stratify none |
| `multicls` | multi_task_classification / folder_per_class | 5（licence 3 + logo 2） | 2458 | 1967 / 491，ratio 0.8/0.2，stratify class |
| `seg` | segmentation / labelme | 18（`__background__` + 17） | 766 | 613 / 153，ratio 0.8/0.2，stratify none |

```bash
for name in cls det multicls seg; do
  python tools/check_dataset.py \
    --spec "/data/lzy/DVisionix/project/data/$name/dvx_dataset.yaml" --split-preview
done
```

四套当前体积下 `check_dataset` 均通过（`det` 共 10014 个框；`seg` 的 `__background__` 目标数为 0）。这些数据只用于链路验收，**不要写改**；换到自己的数据时把路径换成实际位置。

### 4.6 自定义数据注意事项（最容易踩的坑）

1. **`classes` 顺序 = label id**：训练前定好顺序，之后不要重排/插入到中间；重排会让旧 checkpoint 与标注语义错位。
2. **`DataLoader` 不会自动读 `dataset.collate_fn`**：`BaseDataset.__init__` 不注入 collate、`DataLoader` 也不读该属性。检测/分割必须显式 `DataLoader(ds, ..., collate_fn=ds.collate_fn)`；`tools/train.py` 已用 `getattr(ds, "collate_fn", None)` 接线。**自定义 dataset 的类级 `collate_fn` 从 v2.0.2 起是有效缺省**：`BaseDataset.__init__` 在显式参数为 `None` 时回退到子类类级属性（`staticmethod` 会解包），显式传参优先；公开预设的 `collate_fn` 不再被实例属性遮蔽，检测/分割预设 DataLoader 可用（`BUG-008` 已修复）。
3. **`label` 的类型有两种**：`DVXDataset` 不传 `transforms` 时 `label` 是 Python `int`；用任务预设 transforms（如 `ClassificationTransforms`）后 `label` 是 `torch.long` 的 0 维 Tensor，默认 collate 后变 `(B,)` long。
4. **空标注是合法负样本**：检测给 `boxes (0,4) float32` + `labels (0,) int64`，分割给全背景 mask；不要因「没有目标」丢样本。
5. **`image_data` 与 `ignore_labels`**：内嵌 `imageData` 默认忽略并告警；`ignore_labels` 在未知标签检查前丢弃。分割的 `__background__` 只是 0 号类占位，不是「忽略全部背景」的开关（见 4.7）。
6. **公开数据集预设（可选）**：v2.0.2 起预设统一接受可选 `train: Optional[bool]`，有效 `split` 由 `train` 推导（`True → train`、`False → val`，VOC 系列对应 `image_set`）；显式 `split` 在编程式调用时优先。**训练入口禁止在 `data` 里写 `split` / `image_set`**：`tools/train.py::build_data` 会为 train/val 分别传 `train=True/False`，再显式指定这两个键会让两侧落到同一子集，因此直接抛 `ConfigError`。ImageFolder 风格预设要求 `root/<split>/<class>/*` 布局；扁平布局 `root/<class>/*` 只在训练侧兼容，**验证侧报 `FileNotFoundError`**（不再静默回退到训练数据）。仍存在的限制：COCO/Cityscapes/ADE20K 的类别 id 未重映射（`BUG-048`，`LIM-008`）→ 真实训练仍建议统一转 DVX；COCO/VOC/Cityscapes/ADE20K 真实下载链路尚未联网 E2E，单测只覆盖构造参数与目录布局（`TD-036`）。别名只有 `imagefolder`（**不存在 `image_folder`**）；COCO 构造是 `root + split + year`（**没有 `ann_file` 参数**）。
7. **分割草稿自动补 `__background__`**：`init_dataset --data-type segmentation` 生成草稿时会把 `__background__` 放到 `classes[0]`（labelme 里同名标签会去重）；`load_spec` 对分割 spec 强制 `classes[0] == "__background__"`，缺失/位置不对直接 `DatasetSpecError`（`BUG-009` 已修复）。**存量外部 seg spec 需要迁移**：加载前手工把 `__background__` 移到首位，否则背景像素会被当成 0 号前景类、训练直接报错。
8. **尺寸不一致无校验**：labelme 的 `imageWidth/Height` 与图片实际尺寸不比对，`check_dataset` 只统计不判定（`BUG-052`）；导入数据前先自查。

### 4.7 方法学警示（评估结论前必读）

- **随机 ratio 切分 ≠ 语义去重**：切分只保证「同一样本下标不跨 split」；同帧多相机、连续帧、近重复图片仍可能跨 train/val 泄漏，切分器没有 group/session 能力（`BUG-013`）。工业数据上先做去重/分组，再谈指标。
- **伪标签未过滤**：真实 `det` 数据约四成 GT 是自动标注（`pred_score`），解析器不读该字段、训练不过滤（`BUG-012`）；直接训练/评估等于在伪标签上学与评。
- **分割背景与 ignore 口径**：DVX 栅格化背景固定为 0、`spec.ignore_index: 255` 未被 `DVXDataset` 消费；当前 `__background__` 会计入 mIoU，指标偏乐观（`BUG-014`）。训练配置的 `loss.ignore_index` / 指标 `ignore_index` 必须与 spec 约定对齐；有 void 像素时需自行保证不被当类别。
- 以上是**方法论风险**而非崩溃，做真实数据结论前请先读 [../todo/bugs.md](../todo/bugs.md) 的 P0/P1 数据条目。

## 5. 输出与产物

`DVXDataset` 取样本返回（无 `transforms` 时）：

| `data_type` | 字段 | 类型 / 形状 |
|---|---|---|
| 所有 | `image` | numpy `uint8 (H,W,3)`，RGB（有 transforms 时可能是 Tensor） |
| classification | `label` | `int`（预设 transforms 后为 `torch.long` Tensor） |
| multi_task_classification | `label` + `task` | `int` + `str` |
| detection | `boxes` / `labels` | `float32 (N,4)` xyxy 像素 / `int64 (N,)`；空标注 `(0,4)` / `(0,)` |
| segmentation | `mask` | `int64 (H,W)`，背景 0，取样本时按需栅格化（不缓存） |

- 只读属性：`data_type` / `classes` / `task_names` / `num_classes` / `task_num_classes` / `refs` / `split_result` / `spec`；多任务的 `classes`、`num_classes` 为 `None`。
- 切分结果用 `SplitResult.save/load` 落盘复用；扫描/切分/加载都不改写原始数据。

## 6. 常见问题与限制

常见错误（未知标签、缺 JSON、目录名与 classes 不一致、`dir_map` 未覆盖、`train` 为空、背景类、imageData 等）统一维护在 [15-troubleshooting.md](15-troubleshooting.md)；本页只保留最关键的坑：

- **`data.spec` 缺失/写错**：`data.dataset: dvx` 但没给 `data.spec` 直接抛 `ConfigError`；存在性/格式问题抛 `DatasetSpecError`。
- **切分结果陈旧**：数据增删后复用旧 `SplitResult` 会静默错位（`BUG-051`）。
- **`seg_mode: query` 未实现**（`LIM-006`）；**`spec.ignore_index` 未消费**（`LIM-007`）。
- **`DVXDataset` 不在 `DATASETS` 注册表**（`LIM-001`）：`build_dataset({"type": "dvx"})` 不可用，只能显式构造或走 `data.dataset: dvx`。
- **真实数据只读**：不要修改 `project/data/` 下的文件；需要转换时复制到自己的目录再建 spec。

## 7. 相关文档

- [../contracts/03-data.md](../contracts/03-data.md)：`Sample`/`DVXDataset`/字段/切分/collate 的权威 API 契约
- [../domain/data-semantics.md](../domain/data-semantics.md)、[../domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)：类别 id、切分不变量、坐标/掩码语义
- [02-quickstart.md](02-quickstart.md)、[05-training.md](05-training.md)、[15-troubleshooting.md](15-troubleshooting.md)
- [../todo/bugs.md](../todo/bugs.md)、[../todo/unimplemented.md](../todo/unimplemented.md)
