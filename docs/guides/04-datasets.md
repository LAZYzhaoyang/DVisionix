# DVX 数据集（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: DVX schema/字段、`tools/init_dataset.py`、`tools/check_dataset.py`、`DVXDataset` 行为、真实数据实例或数据工具默认值变化时
> 相关: [../contracts/03-data.md](../contracts/03-data.md)、[../domain/data-semantics.md](../domain/data-semantics.md)、`BUG-007`、`BUG-008`、`BUG-009`、`BUG-012`、`BUG-013`、`BUG-014`、`BUG-048`、`BUG-051`、`BUG-052`、`BUG-059`、`BUG-061`、`BUG-071`、`BUG-076`、`BUG-077`、`BUG-078`、[15-troubleshooting.md](15-troubleshooting.md)、[../todo/bugs.md](../todo/bugs.md)、[../todo/real-data-audit.md](../todo/real-data-audit.md)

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

`check_dataset` 退出码：通过 `0`；有错误（未知标签、空 train、切分非法、**labelme 声明尺寸与图片实际尺寸不一致**等）`1`；只有 warning 仍为 `0`。加 `--json` 时 stdout 只有 JSON。P2 起尺寸不一致即使 spec 写 `image_size_check: ignore` 也强制审计并计入 errors（`BUG-052` fixed）。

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
- `parse.labelme.image_size_check`（**P2 新增，默认 `error`**，`BUG-052` fixed）：扫描时比对 JSON 的 `imageWidth/Height` 与图片实际尺寸。`error` 直接抛 `AnnotationError`（含声明/实际尺寸与修标 hint）；`warn` 汇总告警并在样本 `meta.image_size_mismatch` 记录；`ignore` 保持旧行为。**存量尺寸错标数据在默认配置下会从「可训练」变为构建期报错**，需修标或显式 `warn`/`ignore`；`check_dataset` 始终强制审计并计入错误。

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
| `parse` | 见上 | `recursive`/`image_ext`/`labelme.*`（`ignore_labels`/`image_data`/`image_size_check`/`shape_types`/`pred_score_field`/`pred_score_min`/`void_labels`） |
| `seg_mode` | 默认 `semantic` | `query` 仅 schema 保留，数据层未实现（`LIM-006`） |
| `ignore_index` | 默认 `255` | 分割 void 像素值：`parse.labelme.void_labels` 命中的多边形以该值栅格化（见 4.7）；**仅数据侧生效**，loss/指标仍按各自 `ignore_index`（默认 255）过滤（`BUG-059` open，见 4.7） |

字段类型、约束与错误语义的权威定义见 [../contracts/03-data.md](../contracts/03-data.md) 的 `dvx_dataset.yaml` 字段总表。

> **分割 spec 强制背景类（v2.0.2 起）**：`data_type: segmentation` 的 `classes[0]` 必须是 `__background__`，否则 `load_spec` 抛 `DatasetSpecError`（栅格化背景固定填 0，0 号不是背景就会把背景像素当前景类）。`tools/init_dataset.py --data-type segmentation` 生成草稿时会自动把 `__background__` 补到 0 号并去重。**存量外部 seg spec 需迁移**：手工把 `__background__` 移到 `classes` 首位（其余类别相对顺序保持不变），否则加载即报错。

> **void 像素（v2.1 起）**：`parse.labelme.void_labels`（默认 `[__ignore__]`）命中的多边形不再被丢弃，而是记为 void，由 `DVXDataset` 以 `spec.ignore_index`（默认 255）覆盖类别掩码；训练损失/指标里的 `ignore_index` 仍要人工配成同一值。

> **伪标签与 group 切分（v2.1 起）**：`parse.labelme.pred_score_min`（默认 `null` = 不过滤）可丢弃预标注置信度低于阈值的形状；`splits.group_by` / `splits.group_regex` 让 ratio 切分按 group/session 整组分配。两者**默认关闭**，不配置时行为与旧版一致（见 4.4 / 4.7）。

### 4.4 三种切分模式与保存复用

| 模式 | 写法要点 | 特点 |
|---|---|---|
| `ratio` | `ratio: {train: 0.8, val: 0.2}` + `seed`（默认 42）+ `stratify`（分类默认 `class`、检测/分割默认 `none`） | 按 `rel_path` 排序后用 seed 打乱；输入顺序不影响结果；分层只按组内配额，**不保证每类都进 val**。检测 `stratify: class`（P2 起，`BUG-051` fixed）按「**主类 + 框数分箱**（0/1/2/3/4+；空标注单独成组）」分层，不再静默退化为随机；无标注样本归 `__unlabeled__` 并告警 |
| `dir` | `dir_map: {train: split_dirs/train, val: split_dirs/val}`（相对 `root`，多任务相对 `task.path`） | 按已有目录归属；每个样本必须被覆盖，多命中按最长目录 + warning |
| `list` | `list_file: split.json`（相对规格文件） | 清单里每个 `rel_path` 必须恰好出现一次；漏项/多余/跨 split 重复都报错 |

共同保证：不重叠、完整覆盖、`train` 非空；违反抛 `SplitError`。

**group/session 感知切分（v2.1 起，`BUG-013` fixed）**：真实工业数据的「同帧多相机」「连续帧」属于近重复样本，只保证样本下标不重叠仍会跨 split 泄漏。给 `splits.group_by` 后，ratio 模式改为**按 group 整组贪心分配**（同一 group 不跨 split），dir/list 模式只做只读审计并告警：

```yaml
splits:
  mode: ratio
  ratio: {train: 0.8, val: 0.2}
  seed: 42
  stratify: none
  group_by: filename        # dir / filename / meta；None（默认）= 不分组（旧行为）
  group_regex: "(\d{8}_\d{6}_CCD\d)"   # filename/dir 模式是正则（取首个捕获组）；
                                # meta 模式是 SampleRef.meta 的字段名
```

- `dir`：按相对路径父目录分组；`filename`：从文件名取 group 键（不配 `group_regex` 时用启发式：去帧号 → 时间戳截断到分钟 → 采集会话前缀）；`meta`：分组键来自扫描器写入的 `SampleRef.meta` 字段。
- 只配 `group_regex` 不配 `group_by` 会直接报错（避免「配了没生效」）。
- **`group_by: dir` 与 `folder_per_class` 不匹配（`BUG-077` open）**：`dir` 按相对路径父目录分组，而 `folder_per_class` 的父目录是类别目录——整组分配会产生**空 val**，当前 `check_dataset` 仍可能报 `ok=true`。`folder_per_class` 请用 `filename`/`meta` 分组（或先在 `check_dataset --split-preview` 确认 val 非空）。
- 审计：`python tools/check_dataset.py --spec <spec> --group-audit`（spec 已配 `group_by` 时自动启用）报告 group 总数与「跨 split 的 group」；ratio + `group_by` 下跨 split 计 error，dir/list 模式只告警。**审计只按 group 键判断，不做内容级去重**——精确内容重复（同图不同文件名）跨 split 仍可能漏检（`BUG-076` open，见 4.7）。

保存与复用切分结果：

```python
from dvisionix.data import DVXDataset, SplitResult, load_spec
from dvisionix.data.spec import build_splits, scan_samples

spec = load_spec("project/data/cls/dvx_dataset.yaml")
result = build_splits(scan_samples(spec), spec.splits, spec)
result.save("work/cls_split.json")          # 之后 SplitResult.load 复用

saved = SplitResult.load("work/cls_split.json")
ds = DVXDataset(spec, split="val", split_result=saved)
```

**指纹校验（P2 起，`BUG-051` fixed）**：`SplitResult` 新增 `fingerprint`（按扫描顺序对 `rel_path` 列表求 `sha256:<hex>`）与 `sample_count` 两个字段，`build_splits` 自动填充、`save/load` 持久化。加载旧切分结果时（`DVXDataset(..., split_result=...)` 或 `SplitResult.load` 后传入）：

- 样本数不符或 `rel_path` 指纹不符（增删、改名、换序）→ 加载期抛 `SplitError`，提示重新 `build_splits(...).save(path)`；
- 旧格式（无指纹）但样本数一致 → 放行并 `UserWarning`（无法确认下标仍指向原样本）；样本数不符 → `SplitError`；
- 结论：**数据变更后必须重新生成切分**，不要手工编辑 split JSON；旧同数切分虽只告警，也建议重建以取得指纹。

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

四套当前体积下 `check_dataset` 均通过（`det` 共 10014 个框；`seg` 的 `__background__` 目标数为 0），P2 只读回归的尺寸不一致数为 0、split 指纹可构建、det `group` 分层生效。这些数据只用于链路验收，**不要写改**；换到自己的数据时把路径换成实际位置。

体检工具还会做三类只读审计（默认不影响退出码，除非配置了 `group_by` 后 ratio 切分违反约束，或发现尺寸不一致）：

- 伪标签：报告含 `pred_score` 的样本/形状比例，`--pred-score-min FLOAT` 可临时覆盖 spec 阈值看过滤后保留比例（不改 spec）。阈值语义/审计仍不充分，见 `BUG-078`（open）。
- group/近重复：`--group-audit` 报告跨 split group；详见 4.4。
- 尺寸：`check_dataset` 强制审计 labelme 声明尺寸 vs 实际尺寸，存在不一致即计入 errors 并 exit 1（`BUG-052` fixed，见 4.2）。

> **真实数据审计结论（2026-12-15，只读）**：完整报告见 [../todo/real-data-audit.md](../todo/real-data-audit.md)。结论是**当前不能宣称真实数据 baseline 可信**——默认 spec 未启用治理配置（`splits.group_by`、`parse.labelme.pred_score_min`、分割 `exclude_background` 均未开启）；内容级精确重复跨 split、`group_by: dir` 空 val、`pred_score` 阈值边界与审计口径等问题已登记 `BUG-076`/`BUG-077`/`BUG-078`（open，暂缓修复）；治理 spec/阈值/背景排除与 `RM-v2.1-09` 经用户决定暂缓。治理配置、基线数字与统计口径以审计报告和 [../todo/status.md](../todo/status.md) 为准，本页不复制数字。

### 4.6 自定义数据注意事项（最容易踩的坑）

1. **`classes` 顺序 = label id**：训练前定好顺序，之后不要重排/插入到中间；重排会让旧 checkpoint 与标注语义错位。
2. **`DataLoader` 不会自动读 `dataset.collate_fn`**：`BaseDataset.__init__` 不注入 collate、`DataLoader` 也不读该属性。检测/分割必须显式 `DataLoader(ds, ..., collate_fn=ds.collate_fn)`；`tools/train.py` 已用 `getattr(ds, "collate_fn", None)` 接线。**自定义 dataset 的类级 `collate_fn` 从 v2.0.2 起是有效缺省**：`BaseDataset.__init__` 在显式参数为 `None` 时回退到子类类级属性（`staticmethod` 会解包），显式传参优先；公开预设的 `collate_fn` 不再被实例属性遮蔽，检测/分割预设 DataLoader 可用（`BUG-008` 已修复）。
3. **`label` 的类型有两种**：`DVXDataset` 不传 `transforms` 时 `label` 是 Python `int`；用任务预设 transforms（如 `ClassificationTransforms`）后 `label` 是 `torch.long` 的 0 维 Tensor，默认 collate 后变 `(B,)` long。
4. **空标注是合法负样本**：检测给 `boxes (0,4) float32` + `labels (0,) int64`，分割给全背景 mask；不要因「没有目标」丢样本。
5. **`image_data` 与 `ignore_labels`**：内嵌 `imageData` 默认忽略并告警；`ignore_labels` 在未知标签检查前丢弃。分割的 `__background__` 只是 0 号类占位，不是「忽略全部背景」的开关（见 4.7）。
6. **公开数据集预设（可选）**：v2.0.2 起预设统一接受可选 `train: Optional[bool]`，有效 `split` 由 `train` 推导（`True → train`、`False → val`，VOC 系列对应 `image_set`）；显式 `split` 在编程式调用时优先。**训练入口禁止在 `data` 里写 `split` / `image_set`**：`tools/train.py::build_data` 会为 train/val 分别传 `train=True/False`，再显式指定这两个键会让两侧落到同一子集，因此直接抛 `ConfigError`。ImageFolder 风格预设要求 `root/<split>/<class>/*` 布局；扁平布局 `root/<class>/*` 只在训练侧兼容，**验证侧报 `FileNotFoundError`**（不再静默回退到训练数据）。**类空间（v2.1 起，`BUG-048` fixed）**：预设把原生类别 id 重映射为**连续 0-based** label id，并暴露 `classes` / `id2label` / `label2id` / `num_classes`：COCO 检测 80 类、Cityscapes 19 类、ADE20K 150 类、VOC 检测 20 类、VOC 分割 21 类（含 0 号 `__background__`）；分割预设额外暴露 `raw_id_to_label` 与 `ignore_index`（Cityscapes 的 labelIds 19..33/255 映射为 ignore，ADE20K 的 0 映射为 ignore）。**旧版预设标签映射/基于它的预训练结果不可比**——旧版直接用原生稀疏/偏移 id（COCO 1..90、Cityscapes labelIds、ADE20K 偏移），新映射是连续 id；请重训或按新 label id 重新评估。

   ```bash
   # 预设体检：校验所有 label 在 [0, num_classes)（分割额外允许 ignore_index），
   # 打印 id2label 与原生 id → 连续 label 映射；非法/未映射 id 退出码 1
   python tools/check_dataset.py --preset coco --preset-root /data/coco --preset-split train
   python tools/check_dataset.py --preset cityscapes --preset-root /data/cityscapes --preset-split val --json
   ```

   仍存在的限制：COCO/VOC/Cityscapes/ADE20K 真实下载链路尚未联网 E2E，单测只覆盖构造参数、目录布局与类别映射（`TD-036`）；**ADE20K 预设的目录名与官方布局不一致**（预设按 `images/{split}/…` + `annotations/{split}/…` 约定，官方解压目录为 `images/training` 等，`BUG-071` open）——用 ADE20K 前先核对/整理目录或改用 DVX；别名只有 `imagefolder`（**不存在 `image_folder`**）；COCO 构造是 `root + split + year`（**没有 `ann_file` 参数**）。
7. **分割草稿自动补 `__background__`**：`init_dataset --data-type segmentation` 生成草稿时会把 `__background__` 放到 `classes[0]`（labelme 里同名标签会去重）；`load_spec` 对分割 spec 强制 `classes[0] == "__background__"`，缺失/位置不对直接 `DatasetSpecError`（`BUG-009` 已修复）。**存量外部 seg spec 需要迁移**：加载前手工把 `__background__` 移到首位，否则背景像素会被当成 0 号前景类、训练直接报错。
8. **尺寸不一致已被默认拦截（P2 起，`BUG-052` fixed）**：`parse.labelme.image_size_check` 默认 `error`，扫描期即比对 JSON 声明尺寸与图片实际尺寸，不一致抛 `AnnotationError`（含声明/实际尺寸与修标 hint）；`warn` 汇总告警并写 `meta.image_size_mismatch`；`ignore` 保留旧行为。`check_dataset` 始终计入 errors 并 exit 1。**存量尺寸错标数据**需修标或显式改 `warn`/`ignore`（见 4.2）。
9. **`pred_score` 字段校验（`BUG-061` open）**：即使 `pred_score_min: null`（不过滤），带 `pred_score` 的形状仍会被强制校验为 `[0,1]` 数值；若数据用 `0~100` 量纲或字符串会直接报 `AnnotationError`。当前 workaround：数据准备阶段先归一化/清理该字段；该「不过滤也校验」行为为回归项，待修。

### 4.7 方法学警示（评估结论前必读）

- **随机 ratio 切分 ≠ 语义去重（默认行为仍不分组）**：切分只保证「同一样本下标不跨 split」；不配 `splits.group_by` 时，同帧多相机、连续帧、近重复图片仍可能跨 train/val 泄漏（`BUG-013` 已修：group 能力已提供，但默认 `group_by: null` 保持旧行为）。工业数据请显式配 `group_by` 并用 `--group-audit` 复核（见 4.4）。
- **内容级精确重复未被 group 审计覆盖（`BUG-076` open）**：`group_by` 按文件名/目录/元数据分组，**不做内容哈希去重**；同一张图以不同文件名出现在 train/val 时审计发现不了（真实数据审计发现 multicls/cls/seg 存在跨 split 精确重复组，数字见 [../todo/real-data-audit.md](../todo/real-data-audit.md)）。在修复前对关键结论应另做内容哈希去重自查。
- **`group_by: dir` 与 `folder_per_class` 组合会得到空 val（`BUG-077` open）**：见 4.4；`check_dataset` 当前不因此必然失败，切分预览里确认 val 样本数。
- **伪标签默认不过滤**：真实 `det` 数据相当比例的 GT 是自动标注（`pred_score`），`parse.labelme.pred_score_min` 默认 `null` = 不过滤（`BUG-012` 已修：解析器支持阈值过滤并计入 `meta.pseudo_dropped`，但**不配置就仍用伪标签**）。训练/评估前按数据质量设阈值并用 `--pred-score-min` 审计；阈值语义与审计口径仍不充分（`BUG-078` open），`0.9`/`0.95` 等阈值下保留的自动框比例与空 GT 行为须实测确认。另：即使不过滤，带 `pred_score` 的形状也会被强制校验为 `[0,1]`（`BUG-061` open）。
- **分割背景与 ignore 口径（默认仍含背景）**：DVX 栅格化背景固定为 0，void 多边形按 `spec.ignore_index`（默认 255）写入并由损失/指标过滤（`BUG-014` 已修）；但**默认指标仍把 0 号 `__background__` 计入 mIoU**，需要 Cityscapes 口径时显式开 `task.exclude_background: true` 或给指标配 `exclude_background: true`。训练配置的 `loss.ignore_index` / 指标 `ignore_index` 必须与 spec 约定对齐（两处配置不会自动联动，`LIM-007` 剩余边界）；`spec.ignore_index` 目前**只作用于数据侧**，改成非 255 值时 loss/指标仍按 255 过滤、`-1` 会被拒（`BUG-059` open）——固定用默认 255 并保持三处一致。
- **治理暂缓（2026-12-15 用户决定）**：真实数据治理配置（`group_by`/`pred_score_min`/`exclude_background` 的默认固化）、阈值与背景排除、以及 `RM-v2.1-09` 评估方法学/baseline 暂缓；当前只做问题登记（`BUG-076`/`BUG-077`/`BUG-078`）与审计报告，**不能宣称 baseline 可信**。以上是方法论风险而非崩溃，做真实数据结论前请读 [../todo/real-data-audit.md](../todo/real-data-audit.md)、[../todo/bugs.md](../todo/bugs.md) 与 [../todo/status.md](../todo/status.md)。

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
- **切分结果陈旧（P2 起会报错，`BUG-051` fixed）**：数据增删/改名/换序后加载旧 `SplitResult` 抛 `SplitError`（提示重新 `build_splits`）；旧格式无指纹且样本数一致只告警；不要手工编辑 split JSON。
- **尺寸不一致（P2 起默认拦截，`BUG-052` fixed）**：`parse.labelme.image_size_check` 默认 `error`；存量错标数据会报 `AnnotationError`，修标或按需改 `warn`/`ignore`；`check_dataset` 始终计入 errors 并 exit 1。
- **`pred_score` 校验回归（`BUG-061` open）**：`pred_score_min: null` 仍强制校验 `pred_score ∈ [0,1]`；先把字段归一化/清理，或等修复。
- **伪标签/group 切分默认关闭**：`pred_score_min: null` 与 `group_by: null` 都不改变旧行为，真实数据结论前先显式配置（见 4.7）；当前默认治理未固化，**不能宣称 baseline 可信**（见 [../todo/real-data-audit.md](../todo/real-data-audit.md)）。
- **`group_by: dir` 在 `folder_per_class` 上会空 val**（`BUG-077` open）；内容级精确重复不被告警（`BUG-076` open）；`spec.ignore_index` 只作用数据侧（`BUG-059` open）。
- **`seg_mode: query` 未实现**（`LIM-006`）；分割 void 以 `parse.labelme.void_labels` 声明、`spec.ignore_index` 落盘，训练侧 loss/metric 的 `ignore_index` 需人工对齐（`LIM-007` 剩余边界）。
- **公开预设 ADE20K 目录布局待修**（`BUG-071` open）：先核对目录名或转 DVX；真实下载链路仍无联网 E2E（`TD-036`）。
- **`DVXDataset` 不在 `DATASETS` 注册表**（`LIM-001`）：`build_dataset({"type": "dvx"})` 不可用，只能显式构造或走 `data.dataset: dvx`。
- **真实数据只读**：不要修改 `project/data/` 下的文件；需要转换时复制到自己的目录再建 spec。

## 7. 相关文档

- [../contracts/03-data.md](../contracts/03-data.md)：`Sample`/`DVXDataset`/字段/切分/collate 的权威 API 契约
- [../domain/data-semantics.md](../domain/data-semantics.md)、[../domain/coordinates-and-masks.md](../domain/coordinates-and-masks.md)：类别 id、切分不变量、坐标/掩码语义
- [02-quickstart.md](02-quickstart.md)、[05-training.md](05-training.md)、[15-troubleshooting.md](15-troubleshooting.md)
- [../todo/bugs.md](../todo/bugs.md)、[../todo/unimplemented.md](../todo/unimplemented.md)、[../todo/real-data-audit.md](../todo/real-data-audit.md)
