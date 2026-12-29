# DVX 数据集（用户指南，v2）

> 状态: 生效（S1-D 单一 v2 切换后；v1 规格/读取已退出）
> 受众: user
> 更新触发: DVX v2 schema/字段、`tools/init_dataset.py`、`tools/check_dataset.py`、`tools/convert_dataset.py`、`DVXDataset` 行为或真实数据说明变化时
> 相关: [数据契约](../contracts/03-data.md)、[数据语义](../domain/data-semantics.md)、[ADR-0018](../decisions/0018-single-dvx-v2-switch.md)、`C-DATA-06`–`C-DATA-15`、[15-troubleshooting.md](15-troubleshooting.md)、[real-data-audit.md](../todo/real-data-audit.md)、`BUG-061`/`076`/`077`/`078`（open）

## 1. 你能做什么

用「一个数据目录 + 一份 `version: 2` 的 `dvx_dataset.yaml`」描述分类 / LabelMe 检测 / 语义分割 / 路由多任务分类数据，不写 Dataset 类就能读图、切分、体检、转换并接入训练。适用于静态图片数据（含转换后的标准化数据）；不适用于内存中动态生成样本（用 `CustomDataset`）或非图像任务。

**唯一支持 v2**：旧 `version: 1` 规格（`data_type`/`layout`/`parse`/`seg_mode`/`ignore_index` 顶层键）在 `load_spec`、`DVXDataset`、`check_dataset`、训练入口与 `convert_dataset` 均直接拒绝（`DatasetSpecError`，不双读、不迁移、不降级）。旧 `SplitResult`/`scan_samples`/`build_splits` 已退出；切分结果统一为 `PartitionManifest`（见 §4.4）。

## 2. 前置条件

- 已安装环境（[01-installation.md](01-installation.md)），在仓库根目录执行命令（或设置对应 `PYTHONPATH`）。
- 数据目录可读；**读取、体检、切分与转换不移动/改名/删除源文件**。
- 类别名是字符串：纯数字（如 `7`）必须加引号写成 `'7'`，否则 YAML 会推断成 int。
- 对 `project/data/` 只读、不写入；该目录下四套 spec 仍是 v1，切换后不能直接用于 v2 训练/体检，需按其内容另写 v2 规格（见 §4.5）。

## 3. 快速步骤

```bash
# 1) 只读扫描，生成 v2 规格草稿（不写数据目录；不写 --out 时打印到 stdout）
python tools/init_dataset.py --root /path/to/my_cls --data-type classification \
  --out /path/to/my_cls/dvx_dataset.yaml

# 2) 人工确认 classes 顺序（顺序即 label id）后体检 + 切分预览
python tools/check_dataset.py --spec /path/to/my_cls/dvx_dataset.yaml --split-preview

# 3) 编程式加载
python -c "from dvisionix.data import DVXDataset; ds = DVXDataset('/path/to/my_cls/dvx_dataset.yaml', split='train'); print(len(ds), ds.num_classes, ds[0]['label'])"

# 4) 接训练入口（示例配置的 data.spec 是占位路径，必须覆盖）
python tools/train.py --config configs/examples/dvx_detection.yaml \
  --cfg-options data.spec=/path/to/my_det/dvx_dataset.yaml --work-dir /tmp/dvx_det --force

# 5) 可选：转成独立的标准 v2 数据集（reference 引用源媒体 / copy 复制媒体）
python tools/convert_dataset.py --spec /path/to/my_cls/dvx_dataset.yaml \
  --out /tmp/my_cls_v2_copy --mode copy --report /tmp/my_cls_v2_report.json
```

`check_dataset` 退出码：通过 `0`；有错误（v1 拒读、未知标签、切分无法满足、**LabelMe 声明尺寸与图片实际尺寸不一致**等）`1`；只有 warning 仍为 `0`。加 `--json` 时 stdout 只有 JSON。目录型规格（`--out`）或 stdout 草稿的 `root` 都是**相对 spec 所在目录**（stdout 时相对当前目录）。

## 4. 完整参数 / 配置

### 4.1 核心概念

- **一个数据集 = 一个根目录 + 一份 v2 规格**。顶层字段：`version`/`name`/`root`/`source`/`media`/`semantics`；可选 `classes` 或 `tasks`（互斥）、`identities`、`fields`、`splits`、`protocols`、`provenance`。详见 [数据契约](../contracts/03-data.md) `C-DATA-06`。
- **`data_type` 是派生属性**：`tasks`→`multi_task_classification`；`box`→`detection`；`polygon`→`segmentation`；`class`→`classification`；不写进 spec。训练任务与数据类型的匹配由训练前三级契约校验。
- **`semantics.annotations`** ∈ `{class, box, identity, polygon}`（`box` 与 `polygon` 互斥）；`relations` ⊆ `{positive_pair, negative_pair, ignore_pair}`。`polygon` 时 `semantics.ignore_index` 是 void 像素值（默认 255）；`classes[0]` 必须是 `__background__`。
- **类别表顺序 = label id**（多任务每任务一张表）。重名、空名、未知标签报错；重排会改变标签语义。
- **`source`**：`folder`（`per_class`/`flat`）、`csv`（`table`）、`jsonl`（`manifest`）、`yolo`（`split_dirs` + 必填显式 `class_map`）、`labelme`（`labelme` + 必填 `shape_types`）。`source.labelme` 选项见 §4.2。
- **`refs` 是只读投影**：`image_size` 总为 `(H, W)`；`meta` 只含源原生元数据（folder `class_name`；LabelMe 诊断键），用户 `attributes` 不写回；`ann_path` 只在直接 LabelMe 来源存在。
- **诊断不进指纹**：缺 JSON、尺寸不一致、伪标签丢弃、`imageData`、跳过形状、folder 未归类/root-loose 图片会进入报告/告警，但不写入规范记录内容或 source 指纹。

### 4.2 目录布局与 LabelMe 选项

**`folder` / `per_class`（分类 / 多任务分类）**——`<root>/<class>/...`（多任务为 `<root>/<task.path>/<class>/...`）；递归时可嵌套，最近的在 `classes` 中的祖先目录决定类别。未归入任何类别目录的图片与 root 顶层散图**继续忽略**，但会在 `counts`/`quality` 与告警中计数，便于发现目录名写错。

**`labelme`（检测 / 语义分割）**——图片与同名 `<stem>.json` 同目录：

```text
my_det/
├── dvx_dataset.yaml
└── batch_01/{a.jpg, a.json, b.jpg, b.json}
```

`source` 示例：

```yaml
source:
  format: labelme
  layout: labelme
  recursive: true
  image_ext: [.jpg, .jpeg, .png, .bmp]
  labelme:
    shape_types: [rectangle]        # 必填；语义分割写 [polygon]
    ignore_labels: [__ignore__, __background__]
    void_labels: [__ignore__]       # 仅语义分割可自定义
    image_data: ignore              # ignore（计数+告警）/ error
    image_size_check: error         # error（默认）/ warn（汇总+meta）/ ignore
    pred_score_field: pred_score
    pred_score_min: null            # null=不过滤；低于阈值的形状整条丢弃
```

- **`shape_types` 必填且必须与 `semantics.annotations` 相容**（检测↔rectangle，分割↔polygon），不靠训练任务名推断；其它形状计入 `skipped_shapes`。
- 缺同名 JSON 的图片跳过并汇总一次告警；`"shapes": []` 是合法**负样本**，不要删。
- 检测矩形严格校验：越界、负向、零宽高/退化框直接 `AnnotationError`（v1 宽松路径不保留；对 `project/data` 只读探测为 0）。
- 语义分割只读多边形；`ignore_labels` 先丢弃，`void_labels` 保留为 void（优先于 ignore，取样本时用 `semantics.ignore_index` 覆盖）；顶点不足的多边形计入 `skipped_shapes`（不生成无效多边形）。
- `image_size_check` 默认 `error`：JSON 声明尺寸 ≠ 图片实际尺寸立即报错；`warn` 汇总告警并记录 `SampleRef.meta["image_size_mismatch"]`；`ignore` 不校验。`check_dataset` 始终强制 warn 审计并计入 errors（exit 1，`BUG-052` 语义保留）。
- `pred_score_min` 默认 `null` 不过滤；启用后低于阈值的形状整条丢弃、另记 `pseudo_dropped`、不计 skip。**已知缺口**：不过滤时仍校验 `pred_score∈[0,1]`（`BUG-061` open）；审计口径不足（`BUG-078` open，见 §4.5）。
- **`imageData`** 默认 `ignore`（计数+告警），`error` 立即报错。

### 4.3 spec 字段速查

| 字段 | 必填 / 默认 | 速记 |
|---|---|---|
| `version` | 必填 | 只能是 `2`；`1`/缺版本/混合旧键拒读 |
| `name` | 必填 | 非空；草稿取 root basename |
| `root` | 必填 | **相对 spec 所在目录**，解析后必须存在且为目录 |
| `media` | 必填 | `{type: image}` |
| `source` | 必填 | 本文 §4.1/§4.2；`format`/`layout` 决定适配器 |
| `semantics` | 必填 | `annotations`（必填）、`relations`、`ignore_index`（仅 polygon） |
| `classes` | 单任务标注必填 | 非空、不重名、顺序即 label id；与 `tasks` 互斥；分割 0 号必须 `__background__` |
| `tasks` | 多任务必填 | 每项 `{name, path, classes}`；仅 folder per_class/csv/jsonl；不得含 box/polygon |
| `identities` | 可选 | `{namespace}`；需 `annotations` 含 identity；仅 csv/jsonl 来源 |
| `fields` | 可选 | 记录 `attributes` 的声明式标量字段（`str/int/float/bool` + required/min/max/enum） |
| `splits` | 可选 | 不配置则 `DVXDataset` 无法自动切分（除非传 manifest）；类型见 §4.4 |
| `protocols.retrieval` | 可选 | 声明/校验/报告（`positive_rule: same_identity`、`exclude_self: true`、`no_positive: report`）；S1-R 检索任务/评价使用（test 固定 Query/Gallery、保留 D 报告）；R2 训练 `pair_relations=true` 时使用 train 内 `ignore_pair`（正负仍由身份定义）；R2 已按获批范围独立通过（task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`） |
| `provenance` | 可选 | 来源/生成信息；不参与逻辑记录/指纹 |

权威字段表、枚举与拒绝语义见 [数据契约](../contracts/03-data.md) `C-DATA-06`；v1 专用 `data_type`/`layout`/`parse`/`seg_mode`/`ignore_index` 顶层键一律拒绝。

### 4.4 切分类型与切分清单

v2 只有三种 `splits.type`：

| 类型 | 写法要点 | 特点 |
|---|---|---|
| `group_ratio` | `ratios: {train: 0.8, val: 0.2}` + `seed`（默认 42）+ `stratify`（分类/多任务默认 `class`，其它 `none`）+ 可选 `group_by`/`group_regex`/`media_hash` | 按稳定 ID/组排序 + seed 确定性分配；声明分区必须**非空且互不重叠、完整覆盖**；分层只做组内配额，**不保证每类都进 val**；无法同时满足非空与隔离时 `SplitError`（不造假 val、不拆组、不隐式挪样本）。检测 `class` 按「主类 + 框数分箱」分层、空标注 `__empty__`；无标签样本归 `__unlabeled__` 并告警 |
| `source` | `dir_map: {train: split_dirs/train, val: split_dirs/val}`（相对 root；多任务相对 `task.path`）；yolo `split_dirs` 自带分区 | 按已有目录归属；每样本必须命中、多命中按最长目录 + warning、必须含 `train`；绝对/`..` 拒绝 |
| `manifest` | `path: splits.json`（spec 相对） | 唯一指纹清单（`version: 2` + `source_fingerprint` + `partition_fingerprint` + `seed` + `isolate` + `splits`）；旧 `list_file`/下标清单拒读 |

**group/session 感知**（`BUG-013` 语义保留）：`group_by` ∈ `dir`/`filename`/`meta`；`group_regex` 对 dir/filename 是正则（取首个捕获组），对 meta 是字段名。`group_ratio` 同 group 不跨 split；`source`/`manifest` 只审计并告警、不改变归属。`meta` 优先源原生元数据（folder `class_name`；LabelMe 诊断键），缺失回退 `fields` 声明的 `attributes`，冲突时原生优先并告警、不写回。`folder` + `group_by: dir` 会让旧 v1 产生空 val（`BUG-077`），v2 `group_ratio` 直接按不可满足拒绝；请优先用 `filename`/`meta`。

**内容隔离**：默认按身份与组隔离并报告内容重复；严格内容隔离需显式 `media_hash: true`。`group_by` 只按组键，不做内容哈希去重（`BUG-076` open）；内容级重复需 `media_hash`。

**人工固定切分（唯一清单结构）**：先由 `generate_partition_manifest` 生成带校验值的 `PartitionManifest`，再写入 `splits.type: manifest` 文件或在 `DVXDataset(split_result=...)` 显式传入；不接受手写猜测或 v1 `SplitResult`。示例：

```python
from dvisionix.data import DVXDataset, load_spec
from dvisionix.data.spec import build_v2_dataset, generate_partition_manifest

spec = load_spec("path/to/dvx_dataset.yaml")
dataset = build_v2_dataset(spec)
manifest = generate_partition_manifest(spec, {"train": [...], "val": [...]})  # 人工选定的样本 ID
saved = DVXDataset(spec, split="val", split_result=manifest)                 # 不重算；校验来源/分区/隔离
```

`DVXDataset(split_result=...)` 只接受 `PartitionManifest`，校验来源/分区指纹、ID 唯一且完整、隔离；样本/标注/媒体变化导致陈旧即 `SplitError`；不重算、不读回 spec 清单文件。清单文件作为 `splits.type: manifest` 的 `path` 指向时由 `build_v2_dataset` 校验加载；参数签名与校验细节见 [数据契约](../contracts/03-data.md) `C-DATA-09`/`C-DATA-14`。

体检分组审计：`python tools/check_dataset.py --spec <spec> --group-audit`（spec 已配 `group_by` 时自动启用）报告 group 总数与跨 split group；`group_ratio` 跨 split 计 error，`source`/`manifest` 仅告警。

### 4.5 真实数据与公开子集说明

- 仓库外 `/data/lzy/DVisionix/project/data/` 四套数据（cls 2210 / det 1646 / multicls 2458 / seg 766 样本，历史只读数字）**仍是 v1 规格**；本切换没有改写或迁移它们，v2 入口会拒读。它们不能作为本次 v2 切换的验收输入；需要时请在独立目录按其内容写出 v2 规格（`shape_types` 等显式声明），不要写回 `project/data`。
- 2026-12-15 只读审计结论仍成立：**当前不能宣称真实数据 baseline 可信**（默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`；内容级重复、伪标签/背景口径待治理；`RM-v2.1-09` 暂缓）。v2 提供更严格的显式选项与 `media_hash`，但不等于工业 baseline 完成；本页不复制审计数字，详见 [real-data-audit.md](../todo/real-data-audit.md)。
- 最小公开子集（COIL-20 8 身份×8 视角、COCO8 框）只在仓外证据中做本地只读复验（direct/reference/copy 指纹一致；COCO8-seg 25 列按预期拒绝）；不重新分发数据、不宣称训练效果。

### 4.6 转换（`convert_dataset`）

```bash
# reference：独立输出 + JSONL 规范来源 + 引用源媒体；copy：复制媒体到输出 data/
python tools/convert_dataset.py --spec <v2 spec> --out <new dir> --mode reference \
  --report <new report.json>
```

- 只接受 v2；输出为独立目录（`dvx_dataset.yaml` + 固定 manifest 分区；reference 的 `root` 指向源媒体，copy 的 `root` 指向输出 `data/`），直接/引用/复制三路逻辑指纹一致。
- 源只读；拒绝 `--out` 等于/位于源 root、覆盖非空输出、symlink 逃逸；`--report` 排他新建；不迁移 v1 spec/清单。
- 转换后分区由生成 manifest 承载，源级诊断不入 source 指纹；转换 JSONL 无原生 meta；工具退出码与输出见 [CLI 契约](../contracts/09-tools-cli.md) `C-TOOL-10`。

### 4.7 自定义数据注意事项（最容易踩的坑）

1. **`classes` 顺序 = label id**：训练前定好顺序，之后不要重排/插入到中间；重排会让旧 checkpoint 与标注语义错位。
2. **`DataLoader` 不会自动读 `dataset.collate_fn`**：检测/分割必须显式 `DataLoader(ds, ..., collate_fn=ds.collate_fn)`；`tools/train.py` 已接线。分类/多任务用默认 collate。
3. **`label` 的类型**：无 transforms 时是 Python `int`；用任务预设 transforms 后为 `torch.long` 0 维 Tensor，默认 collate 后 `(B,)` long。
4. **空标注是合法负样本**：检测给 `boxes (0,4) float32` + `labels (0,) int64`；分割全背景/仅 void；不要丢弃。
5. **labelme 选项全部在 `source.labelme`**：v1 的 `parse.labelme.*` 已失效；`shape_types` 必填；其余默认值见 §4.2。
6. **`ignore_index` 一致性**：`semantics.ignore_index` 只决定数据侧 void 值；训练任务/损失/指标仍用各自 `ignore_index`（默认 255），不会自动联动；自定义值时请人工对齐（`BUG-059` open，避免 `-1`）。
7. **公开数据集预设（可选）**：v2.0.2 起预设接受可选 `train`，有效 split 由 `train` 推导；训练入口禁止 `data.split`/`data.image_set`（`ConfigError`）。预设类别已重映射为连续 0-based 并暴露 `classes`/`id2label`/`label2id`/`raw_id_to_label`；旧版标签映射/预训练结果不可比。ADE20K 目录布局问题仍未修（`BUG-071` open）；COCO/VOC/Cityscapes/ADE20K 真实下载仍无联网 E2E（`TD-036`）。预设体检仍用 `check_dataset --preset*`（非 DVX 行为保留）。
8. **`pred_score` 校验回归（`BUG-061` open）**：`pred_score_min: null` 仍强制校验 `pred_score∈[0,1]`；先把字段归一化/清理，或等修复。
9. **`source` 选项严格**：`folder flat` 不推断类别；`yolo` 需显式 `class_map`；LabelMe `shape_types` 与语义不相容直接 `DatasetSpecError`；转换后的 JSONL/CSV/YOLO 没有 `ann_path`/原生 meta。

### 4.8 方法学警示（评估结论前必读）

- **随机切分 ≠ 语义去重**：不配 `splits.group_by` 时，同帧多相机、连续帧、近重复图片仍可能跨 train/val；工业数据请显式配 `group_by` 并用 `--group-audit` 复核。
- **内容级精确重复**：默认仅报告；需 `media_hash: true` 才按实际隔离阻断（`BUG-076` 关联）。
- **伪标签默认不过滤**：真实 `det` 数据相当比例 GT 是自动标注；设 `source.labelme.pred_score_min` 并用 `--pred-score-min` 审计，注意 `BUG-061`/`BUG-078` 未关闭。
- **分割背景与 ignore 默认仍含背景**：需要 Cityscapes 口径时显式 `task.exclude_background: true` 或指标 `exclude_background: true`；loss/metric 的 `ignore_index` 与 `semantics.ignore_index` 必须人工对齐（`LIM-007` 剩余边界、`BUG-059` open）。
- **v1 → v2 是破坏性切换**：旧规格/旧切分/旧 reader 调用方必须迁移到 v2 语法或重写 specs；没有双读/自动迁移；回退只能整体回退（见 [ADR-0018](../decisions/0018-single-dvx-v2-switch.md)）。

## 5. 输出与产物

`DVXDataset` 取样本返回（无 `transforms` 时）：

| `data_type` | 字段 | 类型 / 形状 |
|---|---|---|
| 所有 | `image` | numpy `uint8 (H,W,3)`，RGB（有 transforms 时可能是 Tensor） |
| classification | `label` | `int`（预设 transforms 后为 `torch.long` Tensor） |
| multi_task_classification | `label` + `task` | `int` + `str` |
| detection | `boxes` / `labels` | `float32 (N,4)` xyxy 像素 / `int64 (N,)`；空标注 `(0,4)` / `(0,)` |
| segmentation | `mask` | `int64 (H,W)`，背景 0，取样本时按需栅格化（不缓存）；void 用 `semantics.ignore_index` |

- 只读属性：`data_type` / `classes` / `task_names` / `num_classes` / `task_num_classes` / `ignore_index` / `task_type` / `refs` / `split_result` / `spec`；多任务 `classes`/`num_classes` 为 `None`。
- `spec` 无 `version` 属性（v2 唯一，值对象字段见 C-DATA-07）；切分结果 `split_result` 是 `PartitionManifest`；扫描/切分/加载/转换都不改写原始数据。
- `convert_v2_dataset` 输出目录、报告与指纹见 §4.6 与 C-DATA-15。

## 6. 常见问题与限制

- **旧规格加载失败**：`仅支持 version: 2，拒绝旧版 version: 1` 或 `混入 v1/旧键` → 按本页重写 v2 规格，不读取旧文件做自动迁移。
- **`data.spec` 缺失/写错**：`data.dataset: dvx` 没给 `data.spec` 直接 `ConfigError`；存在性/格式问题 `DatasetSpecError`。
- **切分失败**：`group_ratio` 声明分区无法满足非空/隔离、`source` 未覆盖/非法目录、`manifest` 指纹/陈旧/结构不符、传入旧对象 → `SplitError`；按提示修正数据/配置，不要手改校验值。
- **尺寸不一致**：`source.labelme.image_size_check` 默认 `error`；`check_dataset` 始终计入 errors 并 exit 1（`BUG-052` 语义保留）。
- **`pred_score` 值域（`BUG-061` open）**：先归一化/清理该字段。
- **伪标签/group 切分默认关闭**：真实数据结论前显式配置并审计（§4.8）；`project/data` 为 v1，不能直接作为 v2 基线。
- **`DVXDataset` 不在 `DATASETS` 注册表**（`LIM-001`）：`build_dataset({"type": "dvx"})` 不可用，只能显式构造或走 `data.dataset: dvx` + `data.spec`。
- **`seg_mode: query` 已随 v1 退出**；v2 `protocols.retrieval` 由 S1-R R1/R2 检索任务/评价使用（见 [16-retrieval.md](16-retrieval.md)）；R1/R2 已按获批范围独立通过（task-29 R2 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`），部署/C++/向量数据库仍未实现。

## 7. 相关文档

- [数据契约](../contracts/03-data.md)：`C-DATA-06`–`C-DATA-15` 的权威 API/字段/切分/清单/转换
- [数据语义](../domain/data-semantics.md)、[坐标与掩码](../domain/coordinates-and-masks.md)：类别 id、切分不变量、坐标/掩码语义
- [02-quickstart.md](02-quickstart.md)、[05-training.md](05-training.md)、[15-troubleshooting.md](15-troubleshooting.md)
- [ADR-0018](../decisions/0018-single-dvx-v2-switch.md)、[real-data-audit.md](../todo/real-data-audit.md)、[unimplemented.md](../todo/unimplemented.md)
