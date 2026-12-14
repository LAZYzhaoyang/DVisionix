# 数据语义规则（data-semantics）

> 状态: 生效
> 受众: agent
> 更新触发: 修改 DVX spec/schema、类别表、切分算法、labelme 解析、预设数据集或 `data.data_type` 语义时必须同步本页
> 相关: `DR-DATA-01`–`DR-DATA-11`、`ADR-0004`、`ADR-0012`、`ADR-0013`、`ADR-0015`、`BUG-012`/`013`/`014`/`048`/`051`/`052`（fixed）、`BUG-061`/`071`/`076`/`077`/`078`（open）、`docs/todo/unimplemented.md`、[real-data-audit.md](../todo/real-data-audit.md)

本页规定「数据长什么样、类别 id 怎么来、切分保证了什么、不保证什么」。数据语义错误通常不会让训练崩溃，而是让指标偏乐观或不可复现，因此每条规则都给出可执行判断与代码证据。

## 1. 规则总表

### 1.1 两个基础语义（读规则前必看）

**类别表 = label id 的唯一来源。** `dvx_dataset.yaml` 的 `classes`（多任务为 `tasks[*].classes`）顺序即 label id：第 i 个名字对应 id=i。构造 `ClassTable` 时重名/空名报错（`data/spec/classes.py:44-69`），标注中出现未登记名字报 `AnnotationError`（`data/spec/classes.py:94-101`、`data/parsers/labelme.py:336-343`）。**分割 spec 额外要求 `classes[0] == "__background__"`**（公开常量 `SEGMENTATION_BACKGROUND_CLASS`，`data/spec/schema.py:411-418`；栅格化背景固定填 0，`BUG-009` fixed@751da65）。因此**调整 classes 顺序 = 改变标签语义**，历史实验不可比，属于高风险变更。

**`data_type` 描述标注形态，并唯一决定 `layout`。** 合法组合见 `data/spec/schema.py:56-65`：

| `data_type` | 合法 `layout` | 样本字段（`DVXDataset` 输出） | 切分默认 stratify |
|---|---|---|---|
| `classification` | `folder_per_class` | `image`、`label` | `class` |
| `multi_task_classification` | `folder_per_class` | `image`、`label`、`task`；无统一 `num_classes` | `class` |
| `detection` | `labelme` | `image`、`boxes`、`labels` | `none` |
| `segmentation` | `labelme` | `image`、`mask` | `none` |

`data_type` 不是「任务名占位符」：它决定扫描器、字段形态、`DVXDataset` 属性和 collate（`data/dvx_dataset.py:14-23`、`data/spec/scan.py:100-112`）。任务与数据类型的匹配由三级契约在训练前校验（`DR-TRAIN-14`）。

**公开预设 = 另一套类别 id 来源，必须重映射。** COCO 的 category_id（1..90 稀疏）、Cityscapes 的 labelIds（含 19..33 void）、ADE20K 的 0..149 偏移都与 `classes` 下标不一致；预设实现按 `raw_id_to_label` / 查表把它们重映射为连续 0-based，并暴露 `id2label` / `label2id` / `raw_id_to_label`（`BUG-048` fixed@76215ed）。**不得**把预设的原生 id 直接当 label id 使用，也不得假设预设类别数恒定（COCO 以标注文件 `categories` 为准）。

**切分不变量 ≠ 语义去重（除非显式配置 group；且 group 不覆盖内容级重复）。** `build_splits` 默认只保证「同一**样本下标**不同时落在两个 split」；它不知道两张图是否同一帧、同一工件、连续视频的相邻帧。真实工业数据中存在同帧多相机/连续帧/跨任务同源样本，未配置 `splits.group_by` 时跨 split 的近重复泄漏仍是方法学问题（`BUG-013` 的能力已修复、**默认未开启**）：配置 `splits.group_by`（`dir`/`filename`/`meta` + `group_regex`）后 ratio 模式按 group 整组分配，dir/list 模式只审计告警。

**P2 后新增的治理缺口（open，见 `docs/todo/bugs.md` §5 与 [real-data-audit.md](../todo/real-data-audit.md)）**：⓪ **规则状态**：`DR-DATA-07` 因 `BUG-061`（`pred_score_min=None` 仍校验分数值域）标为**待修**；其余 10 条规则生效。① `SplitResult` 已带样本指纹（`BUG-051` fixed@62a5ed9），数据集增删/改名/换序后旧切分由「仅查越界」变为加载期 `SplitError`；检测 `stratify: class` 由随机退化改为「主类 + 框数分箱」分层，但检测缺 labels / 分割 `class` 仍归 `__unlabeled__` 并告警；② **内容级精确重复（sha256）**跨 split 无法被 filename/dir group 覆盖（`BUG-076` open：multicls 同 logo 样本、cls/seg 重复图），审计无内容哈希维度；③ `splits.group_by: dir` 在 `folder_per_class`（cls/multicls）上产生空 val，而 `check_dataset` 仍 `ok=true` 仅 warning（`BUG-077` open）；④ `pred_score_min=None` 默认路径仍校验 `pred_score∈[0,1]`（`BUG-061` open）；⑤ 伪标签阈值语义/审计不足（过滤后空 GT 与原本空不区分、缺 per-split/per-class 构成，`BUG-078` open）；⑥ ADE20K 预设目录名与官方布局不符（`BUG-071` open）。**当前不能宣称真实数据 baseline 可信**：默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`，治理规格与 `RM-v2.1-09` 已暂缓（用户 2026-12-15）。

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-DATA-01` | classes 顺序=label id；重名/空名/未知 label 必须报错；分割 spec 的 `classes[0]` 必须是 `__background__` | id 一旦漂移历史指标不可比；背景类错位会被当 0 号前景类 | `data/spec/classes.py:44-101`；`data/spec/schema.py:59,396-418` | `tests/test_data/test_dvx_classes.py`、`tests/test_data/test_seg_background.py` | 生效（`BUG-009` fixed@751da65） |
| `DR-DATA-02` | data_type↔layout 只能取合法组合；data_type 描述标注形态 | 扫描器/字段形态由它唯一决定 | `data/spec/schema.py:56-65,326-352` | `tests/test_data/test_dvx_spec.py` | 生效 |
| `DR-DATA-03` | 切分非破坏 + 不重叠/全覆盖/train 非空；配置 `splits.group_by` 时 ratio 模式按 group 整组分配（同 group 不跨 split，提取不到 group 键报 `SplitError`），dir/list 不改归属、只审计；**切分结果写入 `fingerprint`/`sample_count`，加载/使用时校验**（新格式不符 `SplitError`；旧格式数量不符 `SplitError`、同数放行并告警） | 索引即切分结果，重叠=泄漏、漏样本=静默丢数据；近重复跨 split 会让指标虚高；陈旧下标会静默指向错误样本 | `data/spec/split.py:89-135,276-558,848-985,1081-1185`；`data/spec/grouping.py:213-320`；`data/dvx_dataset.py:118-126` | `tests/test_data/test_dvx_split.py`、`tests/test_data/test_group_split.py`、`tests/test_data/test_split_fingerprint.py` | 生效（`BUG-013` fixed@7498318、`BUG-051` fixed@62a5ed9） |
| `DR-DATA-04` | ratio 确定性（rel_path 排序+seed）与配额/空 train 规则 | 同 seed 必须复现；空 train 无法训练 | `data/spec/split.py:265-349,608-620` | `test_deterministic_same_seed` 等 | 生效 |
| `DR-DATA-05` | stratify 仅在 ratio 模式生效，且不保证每类都进 val；**检测 `class` 按 `("det", 主类, min(框数,4))` 分层、空标注 `("det","__empty__",0)`；检测缺 labels / 分割无类别标签归 `__unlabeled__` 并告警**；配置 `group_by` 时按 group 整组分配（与 stratify 正交）；`group_by: dir` 在 `folder_per_class` 会产生空 val（`BUG-077` open） | 分层只做组内配额，余额/小类仍可能缺席；误以为「已分层=val 覆盖全部类别」会误读结论；旧实现检测 `class` 静默退化随机 | `data/spec/split.py:276-558,848-910`；`data/spec/schema.py`（stratify 默认） | `test_unbalanced_class_missing_in_val_warns`、`tests/test_data/test_split_fingerprint.py`（`test_detection_stratify_class_balances_primary_class_and_box_count` 等）、`tests/test_data/test_group_split.py` | 生效（`BUG-051` fixed@62a5ed9；`BUG-077` open） |
| `DR-DATA-06` | dir/list 模式必须全覆盖、不重复、非法切分名报错 | 显式清单/目录是用户意图，漏项必须暴露 | `data/spec/split.py:352-524` | `test_uncovered_sample_raises` 等 | 生效 |
| `DR-DATA-07` | labelme：ignore_labels 丢弃；void_labels 命中保留为 void 像素（`spec.ignore_index`，优先于 ignore）；低于 `pred_score_min` 的伪标签整条丢弃并单独记账；其余形状计 skip；空 shapes 保留；缺 JSON 汇总告警一次；未知 label 报错；**JSON 声明尺寸与图片实际尺寸一致性按 `parse.labelme.image_size_check`（默认 `error`：不一致/不可读→`AnnotationError`；`warn` 汇总告警+`meta.image_size_mismatch`；`ignore` 不校验）** | 标注噪声必须可解释且不静默；伪标签不过滤会污染训练/评估；尺寸错标会让全部几何错位 | `data/parsers/labelme.py:183-345,602-713`；`data/spec/schema.py:84,197-213,536-541,560-580` | `tests/test_data/test_dvx_parsers.py`、`tests/test_data/test_pred_score_filter.py`、`tests/test_data/test_seg_ignore_index.py`、`tests/test_data/test_image_size_check.py` | **待修**（`BUG-061` open：`pred_score_min=None` 仍强制校验分数，违背「不启用过滤即保持旧行为」；`BUG-012` fixed@41fed1d、`BUG-014` fixed@971fa13、`BUG-052` fixed@8317b81 部分生效；另有 `BUG-078` 审计缺口 open） |
| `DR-DATA-08` | `parse.labelme.image_data` 默认 `ignore`（记账+汇总告警），`error` 才报错 | imageData 会让数据集体积翻倍且通常无用 | `data/spec/schema.py:74-75,158-161,462-466`；`data/parsers/labelme.py:191-198` | `tests/test_data/test_dvx_parsers.py` | 生效 |
| `DR-DATA-09` | `"shapes": []` 是合法**负样本**，不得丢弃 | 丢弃负样本会让模型把「无目标」当成异常/虚警上升 | `data/parsers/labelme.py:144-146,26-27`；`data/dvx_dataset.py:371-387` | `tests/test_data/test_dvx_dataset.py` | 生效 |
| `DR-DATA-10` | 训练/验证不得共享样本：DVX 由 split 保证；公开数据集预设由训练入口分别以 `train=True/False` 构造并推导不同 split，显式 `data.split`/`data.image_set` 被拒绝；**内容级重复与 `group_by: dir` 空 val 属治理缺口**（`BUG-076`/`077` open） | val==train 时指标含泄漏 | `tools/train.py:196-226`；`data/presets.py:36-58,71-120` | `tests/test_data/test_preset_splits.py`、`test_e2e_configs.py` 合成数据用例、`test_split_fingerprint.py` | 生效（`BUG-007` fixed@6b45ae8、`BUG-008` fixed@b0dd1ee；`BUG-076`/`077` open） |
| `DR-DATA-11` | `DVXDataset` 不注册 `DATASETS`（直接实例化）；公开属性只读 | 注册后 `build_dataset` 无法携带 spec/split 语义，硬塞会误用 | `data/dvx_dataset.py:65,136-194`；`data/__init__.py:21,63` | `tests/test_data/test_dvx_dataset.py` | 生效 |

## 2. 规则详情

### DR-DATA-01 classes 顺序=label id、重名/未知 label 报错

| 字段 | 内容 |
|---|---|
| 规则 | 数据集类别表以 `dvx_dataset.yaml` 的 `classes` 为唯一来源，顺序即 id；重名、空名、非字符串必须抛 `DatasetSpecError`；标注出现未登记名字必须抛 `AnnotationError` 并列出最多 5 个样例，不得静默跳过或新建类别。**分割 (`data_type: segmentation`) 额外要求 `classes[0] == "__background__"`**（公开常量 `SEGMENTATION_BACKGROUND_CLASS`），违反抛 `DatasetSpecError` 并提示「栅格化背景固定填 0，请把 `__background__` 放在 classes 首位」；`tools/init_dataset.py --data-type segmentation` 生成的草稿会固定补 0 号背景并去重。**公开数据集预设**必须把原生 id 重映射为连续 0-based label id（`raw_id_to_label`），暴露 `classes`/`num_classes`/`id2label`/`label2id`，非法原生 id 抛 `AnnotationError`（`BUG-048` fixed@76215ed）。 |
| 原因 | label id 是 checkpoint/指标/真实数据的共同索引；一旦顺序变化，历史模型与数据集不再可比（`ADR-0004` 的 DVX 标准）。分割栅格化背景固定 0，若 0 号是前景类，背景像素会被当作该前景类 → 标签语义错、mIoU 偏乐观（`BUG-009`）。 |
| 代码位置 | 实现：`dvisionix/data/spec/classes.py:44-69`（构造校验）、`:82-101`（未知类别）、`:103-125`（反向查名越界）；`data/spec/schema.py:59`（`SEGMENTATION_BACKGROUND_CLASS`）、`:396-407`（classes 非空且唯一）、`:411-418`（分割 0 号背景强制）；`tools/init_dataset.py:62-70,215-216`（草稿补背景/去重）。消费：`data/parsers/folder.py:49-78,224-229`（按 spec.classes 构表）、`data/parsers/labelme.py:311-313,336-343`。 |
| 检查方式 | `tests/test_data/test_dvx_classes.py`；`tests/test_data/test_seg_background.py`（草稿 `classes[0]`、缺背景/位置非 0 报错、检测 spec 不受影响、init→check 端到端类别数 N+1）；`tests/test_data/test_acceptance_real_data.py` 固定真实数据 cls 的 5 类顺序。 |
| 违反后果 | 标签语义漂移；训练/评估/导出三方类别错位且无报错；分割背景被当 0 号前景类（`BUG-009` fixed@751da65）。 |
| 关联 | `DR-DATA-02`、`DR-BOX-01`、`DR-BOX-06/07`；`BUG-009`（fixed）、`BUG-048`（fixed）、`ADR-0012`、`ADR-0013`。 |

### DR-DATA-02 data_type↔layout 合法组合、data_type 描述标注形态

| 字段 | 内容 |
|---|---|
| 规则 | `data_type` 只能取 classification / multi_task_classification / detection / segmentation，且 layout 组合受限（§1.1 表）；`data_type` 决定扫描器、`Sample` 字段、collate 与 `DVXDataset` 属性，不得用「任务类型」以外的含义解释它。 |
| 原因 | 扫描、样本组装、collate、契约校验都按 `data_type` 分支；错配会在很晚的 batch 才暴露（`ADR-0004`、`ADR-0005` 三级契约）。 |
| 代码位置 | 实现：`dvisionix/data/spec/schema.py:55-65`（枚举与组合表）、`:326-352`（`_validate_type_and_layout`）。消费：`data/spec/scan.py:100-112`（按 layout 分派）、`data/dvx_dataset.py:14-23,221-245`（四种 data_type 的字段）、`data/dvx_dataset.py:390-396`（collate 选择）。 |
| 检查方式 | `tests/test_data/test_dvx_spec.py`；E2E 门禁覆盖四种任务的配置。 |
| 违反后果 | 例如 `data_type: detection` + `layout: folder_per_class` 会被 schema 拒绝；若绕过校验，扫描器拿不到 boxes，训练在 batch 校验处失败。 |
| 关联 | `DR-TRAIN-14`、`DR-BOX-09`。 |

### DR-DATA-03 切分非破坏 + 不重叠/全覆盖/train 非空

| 字段 | 内容 |
|---|---|
| 规则 | 切分只产出「样本下标 → split 名」的映射，不移动/复制/改写数据文件；三个不变量必须同时成立：①任一 split 内部无重复下标、跨 split 无重叠；②全部样本被某个 split 覆盖；③`train` 非空（ratio 模式必要时从其它 split 挪 1 个样本并告警）。违反任一条件必须抛 `SplitError`。配置 `splits.group_by`（`dir`/`filename`/`meta` + `group_regex`）时，ratio 模式以 group 为单位整组分配（同 group 不跨 split，提取不到 group 键报 `SplitError`）；dir/list 模式不改变用户归属、只把跨 split group 记入 `stats["groups"]` 并告警（`BUG-013` fixed@7498318）。**样本指纹（`BUG-051` fixed@62a5ed9）**：`build_splits` 写入 `fingerprint=sha256:<hex>`（按 `refs` 顺序对 `rel_path` 序列求哈希）与 `sample_count`；`DVXDataset` 使用外部 `split_result` 时调用 `_check_split_result_against_refs`——新格式样本数或指纹不符 → `SplitError`；旧格式 `stats.total`/`sample_count` 不符 → `SplitError`、同数 → 放行并 warning、无 total → 保留越界/重复校验并 warning。 |
| 原因 | 重叠 = 数据泄漏；漏样本 = 静默少数据；空 train = 无法训练。三者都必须尽早失败（`ADR-0004` 的非破坏切分）。 |
| 代码位置 | 实现：`dvisionix/data/spec/split.py:1-20`（非破坏声明）、`:89-135`（`SplitResult` 字段）、`:142-258`（`load` 校验含指纹格式/`sample_count`）、`:326-339`（ratio 空 train 兜底）、`:367,449,565-569`（dir/list/ratio 必须含 train）、`:919-975`（指纹/`_check_split_result_against_refs`）、`:1081-1185`（`_finalize` 做重叠/覆盖/越界校验 + group 统计/强制 + 指纹写入）、`:369-445`（ratio+group 整组分配）；`data/spec/grouping.py:213-320`（group 键解析/审计）。消费：`data/dvx_dataset.py:118-126`（加载/使用切分结果前校验指纹）、`:326-358`（下标边界/重复校验）。 |
| 检查方式 | `tests/test_data/test_dvx_split.py` 的 `test_train_is_never_empty`、`test_too_few_samples`、`test_empty_refs`；`tests/test_data/test_split_fingerprint.py`（指纹记录、增删/改名/换序失效、旧版同数仅告警、det 分层、真实数据指纹切分）；`SplitResult.save/load` 往返测试。 |
| 违反后果 | 泄漏导致指标偏乐观；漏样本静默训练不完整；空 train 抛错但切分结果本身不可用。 |
| 关联 | `DR-DATA-04/05/06`；`BUG-013`（fixed：group 能力已生效，默认 `group_by=None` 时语义近重复仍可跨 split）、`BUG-051`（fixed@62a5ed9）、`BUG-076`/`077`（open：内容重复/空 val 治理缺口）。 |

### DR-DATA-04 ratio 确定性（rel_path 排序+seed）与配额/空 train 规则

| 字段 | 内容 |
|---|---|
| 规则 | ratio 模式必须「先按 `rel_path` 稳定排序，再用 `random.Random(seed)` 在排序后的顺序上打乱」；输入列表顺序不得影响结果；配额用最大余数法且总和恒等于样本数；`seed` 必须为整数并写入 `SplitResult.seed`；train 为空时必须移动 1 个样本并产生 warning，不得静默返回空 train。 |
| 原因 | 切分可复现是实验可复现的前提；输入顺序（文件系统遍历顺序）不确定性会让同 seed 产出不同 split（`ADR-0004`）。 |
| 代码位置 | 实现：`dvisionix/data/spec/split.py:289-291`（排序+seed）、`:608-620`（`_allocate_quotas` 最大余数）、`:326-339`（空 train 兜底）、`:66-79`（`SplitResult.seed`）。消费：`data/dvx_dataset.py:97-102`（`build_splits`）。 |
| 检查方式 | `tests/test_data/test_dvx_split.py` 的 `test_deterministic_same_seed`、`test_deterministic_independent_of_input_order`、`test_different_seed_changes_assignment`。 |
| 违反后果 | 同一配置两次运行 split 不同 → 实验不可复现、resume 后指标跳变。 |
| 关联 | `DR-DATA-03`、`DR-CFG-05`。 |

### DR-DATA-05 stratify 仅在 ratio 生效且不保证每类进 val

| 字段 | 内容 |
|---|---|
| 规则 | `splits.stratify: class` 只在 `mode: ratio` 分支生效（dir/list 模式忽略）；分类类数据集缺省为 `class`、检测/分割缺省为 `none`；分层只保证「每个类别组内按 ratio 分配」，**不保证**每个类别都出现在 val/test——样本过少时仍可能缺席，只产生 warning。**检测**分层键为 `("det", 主类, min(框数, 4))`（主类=出现次数最多的类别，同票取较小 class id；空标注 `("det", "__empty__", 0)`）；检测缺 `labels` / 分割样本无类别标签时归 `__unlabeled__` 并产生明确 warning（对这部分等价随机切分）；检测/分割默认仍 `none`（`BUG-051` fixed@62a5ed9）。 |
| 原因 | 小类/罕见类别无法同时满足 ratio 与全类覆盖；把 warning 当保证会让评估结论错误；旧实现检测 `class` 静默退化为随机且无提示。 |
| 代码位置 | 实现：`dvisionix/data/spec/split.py:277-320`（分层+配额）、`:369-445`（ratio+group 整组分配，与 stratify 正交）、`:848-910`（`_stratify_key` / `_detection_stratify_key` / `_unlabeled_stratify_warnings`，`_DETECTION_BOX_BIN_CAP=4`）、`:851-874`（类别缺席 warning）；缺省值：`data/spec/schema.py` 的 split 默认。消费：`SplitResult.stats.warnings`（`data/spec/split.py:1081-1185`）。 |
| 检查方式 | `tests/test_data/test_dvx_split.py` 的 `test_unbalanced_class_missing_in_val_warns`、`test_stratified_per_class_counts`、`test_unstratified_detection_has_no_per_class`；`tests/test_data/test_split_fingerprint.py` 的 `test_detection_stratify_class_balances_primary_class_and_box_count`、`test_detection_grouped_stratify_uses_box_keys`。 |
| 违反后果 | 以为「已分层 = val 覆盖全部类别」；检测配置写 `stratify: class` 不再随机退化（`BUG-051` fixed）。**仍 open**：`group_by: dir` 在 `folder_per_class` 上整组大于 val 配额 → 空 val 且 `check_dataset` 仅 warning（`BUG-077`）；内容级重复不受 stratify/group 覆盖（`BUG-076`）。 |
| 关联 | `DR-DATA-04`；`BUG-051`（fixed@62a5ed9）、`BUG-013`（group 切分另立）、`BUG-076`/`077`（open）。 |

### DR-DATA-06 dir/list 模式映射与全覆盖/重复校验

| 字段 | 内容 |
|---|---|
| 规则 | `mode: dir` 时 `dir_map` 必须非空、键 ⊆ {train,val,test}、值为相对目录且含 train；样本按最长目录归属（多命中只告警），未覆盖任何样本必须报错。`mode: list` 时清单必须含 train、路径相对 spec 文件、split 内部重复/跨 split 重复/数据集不存在/未列出的样本全部报错。 |
| 原因 | 显式目录/清单代表用户意图，任何「静默丢样本」都会让指标与预期不一致；按最长目录匹配避免 `train/` 误伤 `train_a/`。 |
| 代码位置 | 实现：`dvisionix/data/spec/split.py:352-432`（dir：相对路径校验、最长目录、未覆盖报错）、`:435-524`（list：重复/缺失/覆盖校验）、`:688-733`（list 文件解析）。消费：`build_splits` 分派 `:247-257`。 |
| 检查方式 | `tests/test_data/test_dvx_split.py` 的 `test_uncovered_sample_raises`、`test_longest_directory_wins`、`test_absolute_directory_rejected`、`test_missing_train` 及 list 模式用例。 |
| 违反后果 | 训练/验证数据量悄悄变少，或同一图同时进 train 与 val。 |
| 关联 | `DR-DATA-03`、`DR-DATA-05`。 |

### DR-DATA-07 labelme ignore/void/伪标签阈值/skip/空 shapes/缺 JSON 汇总告警

| 字段 | 内容 |
|---|---|
| 规则 | labelme 解析读取 `label` / `shape_type` / `points` 与自动标注置信度字段：① `ignore_labels` 命中直接丢弃（不计 skip，且不产生 void 像素）；② `void_labels`（默认 `__ignore__`）命中的多边形保留到 `SampleRef.ignore_segments`，取样本时以 `spec.ignore_index` 覆盖类别掩码、void 优先（`BUG-014` fixed@971fa13）；③ 形状带置信度字段且低于 `pred_score_min` 时**整条丢弃**（矩形/多边形一致），单独记 `meta.pseudo_dropped`、不计 skip（`BUG-012` fixed@41fed1d）；④ 形状类型不在 `parse.labelme.shape_types`、或多边形顶点不足（<3）计入 `skipped_shapes`，矩形顶点不足（<2）抛 `AnnotationError`；⑤ `"shapes": []` 保留为负样本；⑥ 缺同名 JSON 的图片跳过，扫描结束**汇总一次** `UserWarning`（数量+最多 10 个示例）；⑦ 未知 label 立即报错；⑧ **尺寸一致性（`BUG-052` fixed@8317b81）**：`parse.labelme.image_size_check` 默认 `error`——JSON 声明尺寸与图片实际尺寸（PIL 读头、失败回退 cv2）不一致或实际尺寸不可读 → `AnnotationError`（含声明/实际尺寸与修标 hint）；`warn` → 每样本 `meta["image_size_mismatch"]={"declared":[H,W],"actual":[H,W] 或 null}` + 扫描结束汇总一次 `UserWarning`（最多 5 示例）；`ignore` → 不读图片尺寸；`parse_labelme_file` 单文件 API 不校验尺寸。 |
| 原因 | 标注噪声必须可解释、可统计；逐图 warning 会刷屏，汇总一次才能被注意到。真实 det 数据中存在大量自动标注 GT（数量见 [docs/todo/status.md](../todo/status.md)），不按置信度过滤会让伪标签进入训练/评估（`BUG-012`）；ignore_labels 里的 `__ignore__` 若只丢弃而不转 void，则 255 永不出现、`ignore_index` 空转（`BUG-014`）。 |
| 代码位置 | 实现：`dvisionix/data/parsers/labelme.py:127-343`（逐形状规则/void/伪标签/缺 JSON 汇总）、`:449-500`（形状解析与置信度读取）、`data/spec/schema.py:191-205,545-565`（`void_labels`/`pred_score_*` 默认与校验）；`data/dvx_dataset.py:267-300`（void 栅格化覆盖）。消费：`data/spec/scan.py:138-143`（meta 透传）。 |
| 检查方式 | `tests/test_data/test_dvx_parsers.py`（ignore/skip/缺 JSON/负样本/未知 label）；`tests/test_data/test_pred_score_filter.py`（阈值过滤、下界包含、字段可配置、`pseudo_dropped` 计数）；`tests/test_data/test_seg_ignore_index.py`（`void_labels` 默认/覆盖、scan `ignore_segments`）；`tests/test_data/test_image_size_check.py`（默认 error、error 抛错、warn 记 meta+聚合告警、ignore 跳过、check_dataset 强制审计与退出码）。 |
| 违反后果 | 标注噪声被当成真值（指标虚高/训练信号错误）或漏 JSON 的图片静默消失；伪标签不过滤污染评估（`BUG-012` fixed）；void 空转导致 ignore 像素被当背景/类别（`BUG-014` fixed）；尺寸错标让框/掩码整体错位（`BUG-052` fixed，**默认由可训练改为扫描期报错**）。**规则待修部分（`BUG-061` open）**：`pred_score_min=None` 默认路径仍强制校验 `pred_score∈[0,1]`，历史 0–100/非数值标注直接 `AnnotationError`，违反「`pred_score_min=None` 即不过滤并保持旧行为」的兼容承诺；修复前默认 spec 对含非标准 `pred_score` 的历史数据不可用。**另 open**：阈值过滤后空 GT 与原本空不区分、缺 per-split/per-class 审计（`BUG-078`）。 |
| 关联 | `DR-DATA-08/09`、`DR-BOX-06/07`；`BUG-012`（fixed）、`BUG-014`（fixed）、`BUG-052`（fixed@8317b81）、`BUG-061`（open→待修映射）、`BUG-078`（open）、`ADR-0015`。 |

### DR-DATA-08 image_data 默认 ignore

| 字段 | 内容 |
|---|---|
| 规则 | `parse.labelme.image_data` 只能是 `ignore` 或 `error`，默认 `ignore`：遇到非空 `imageData` 时容忍、在每个样本 `meta["image_data_present"]` 记账，并在扫描结束汇总告警；`error` 时立即报 `AnnotationError` 并提示关闭 labelme 的「保存图像数据」。 |
| 原因 | 内嵌 base64 图像会让标注文件体积膨胀、读取变慢，通常不是数据必需；默认失败过严会阻断既有数据，默认忽略则必须有可观测的计数。 |
| 代码位置 | 实现：`dvisionix/data/spec/schema.py:74-75,158-161`（枚举+默认值）、`:462-466`（取值校验）；`data/parsers/labelme.py:172,191-198`（读取配置、计数/报错）、`:227`（写入 meta）。消费：样本 `meta` 透传（`data/base.py:141-142` 默认丢弃，映射见 `DR-DATA-11`）。 |
| 检查方式 | `tests/test_data/test_dvx_parsers.py` 的 image_data 用例；`tests/test_data/test_dvx_spec.py` 的取值校验。 |
| 违反后果 | 数据集体积翻倍且无提示；或对老数据直接不可扫描。 |
| 关联 | `DR-DATA-07`。 |

### DR-DATA-09 空标注是合法负样本

| 字段 | 内容 |
|---|---|
| 规则 | 图片存在但标注为空（`"shapes": []`，或全是 ignore/被跳过的形状）时，样本必须保留：检测样本给出 `boxes (0,4) float32`/`labels (0,) int64`，分割样本给出全背景 mask；不得因「没有标注」而丢弃图片或把该 split 判空。 |
| 原因 | 空标注是「该图没有目标」的监督信号；丢弃会让模型只见过正样本，虚警率不可控。 |
| 代码位置 | 实现：`dvisionix/data/parsers/labelme.py:26-27,144-146`（保留空 shapes）、`:201-212`（空数组照常写入 SampleRef）；`data/dvx_dataset.py:371-387`（`None`/空 → 空数组）、`:247-255`（全背景 mask 天然成立）。消费：`data/transforms/geometric.py:115-125`（空框跳过缩放但仍保持字段）。 |
| 检查方式 | `tests/test_data/test_dvx_dataset.py` 的检测/分割样本用例、`tests/test_data/test_dvx_parsers.py` 的空 shapes 用例。 |
| 违反后果 | 负样本丢失 → 虚警/误检偏高且不可解释。 |
| 关联 | `DR-DATA-07`、`DR-BOX-01`。 |

### DR-DATA-10 训练/验证不得共享样本（公开数据集预设已由 train 推导 split）

| 字段 | 内容 |
|---|---|
| 规则 | 同一次训练中 train 与 val 的样本集合必须不相交：DVX 数据源由 `build_splits` 保证；合成数据源必须用不同 split 前缀与不同缓存文件；公开数据集预设必须**真正**按 `train` 参数取不同子集——训练入口分别以 `train=True`/`train=False` 构造 train/val，预设内部由 `train` 推导有效 split（显式 `split`/`image_set` 仍优先），且入口**拒绝**配置里的 `data.split`/`data.image_set`（抛 `ConfigError`）。扁平 ImageFolder 布局无法区分 train/val，验证侧必须明确报 `FileNotFoundError`，不得同源回退。 |
| 原因 | val==train 时验证指标含泄漏、早停/best checkpoint 全部基于训练集，模型选择失效（历史 P0 根因，`BUG-007`）。 |
| 代码位置 | 实现：`tools/train.py:174-179`（DVX 分别取 train/val split）、`:82-136,187-193`（合成数据不同 `split` 前缀）、`:196-226`（预设数据源传 `train=True/False`、拒绝 `data.split`/`data.image_set`）；`dvisionix/data/presets.py:36-58`（`_resolve_split`：显式 split 优先 → `train` 推导 → 默认 train）、`:71-120`（ImageFolder：缺 split 目录/扁平布局验证侧报 `FileNotFoundError`）；`dvisionix/data/base.py:77-87`（collate 类级回退，`BUG-008` fixed@b0dd1ee）。 |
| 检查方式 | `tests/test_data/test_preset_splits.py`（train=False→val、split 优先、缺 val/扁平布局报错、train/val 样本不重叠、`data.split`/`image_set` 抛 `ConfigError`）；`tests/test_data/test_preset_collate.py`（预设检测/分割 DataLoader 首 batch）；`tests/test_e2e_configs.py` 合成数据 val∩train=∅。 |
| 违反后果 | 验证指标偏乐观、早停失效；检测/分割预设还会因 collate 失效在首个 batch 崩溃（`BUG-008` fixed@b0dd1ee）；预设类别 id 未重映射会让 loss/指标越界或错乱（`BUG-048` fixed@76215ed）；未配置 `group_by` 时近重复仍可跨 split（`BUG-013` 的能力默认未开启）；**内容级精确重复**（sha256）不被 filename group 覆盖、`group_by: dir` 可产生空 val（`BUG-076`/`077` open）；ADE20K 官方布局不兼容（`BUG-071` open）。 |
| 关联 | `DR-DATA-03`、`DR-BOX-09`；`BUG-007`（fixed）、`BUG-008`（fixed）、`BUG-048`（fixed）、`BUG-013`（group 能力默认未开启）、`BUG-071`/`076`/`077`（open）、`ADR-0012`、`ADR-0013`、`ADR-0015`。 |

### DR-DATA-11 DVXDataset 未注册 DATASETS、只读属性语义固定。

| 字段 | 内容 |
|---|---|
| 规则 | `DVXDataset` **有意**不注册到 `DATASETS`（没有 `@DATASETS.register`），使用者必须直接 `DVXDataset(spec_or_path, split=..., task=...)`；其 `spec/split/data_type/classes/task_names/num_classes/task_num_classes/refs/split_result` 是只读属性，不得通过 setattr 改写（多任务分类的 `classes/num_classes` 返回 `None`，类别数用 `task_num_classes`/`spec.num_classes(task)`）。 |
| 原因 | `build_dataset({type: dvx, ...})` 无法表达 spec 路径/split/task 语义，强行注册会把构造参数误当样本源；属性只读是为了保证「同一个 dataset 实例的切分结果不可变」。 |
| 代码位置 | 实现：`dvisionix/data/dvx_dataset.py:65`（无注册装饰器）、`:136-194`（`@property` 只读属性）、`:221-245`（四类 data_type 的字段组装）、`:282-306`（入参校验）。消费：`tools/train.py:166-179`（直接实例化）、`data/__init__.py:21,63-64`（顶层导出）。 |
| 检查方式 | `tests/test_data/test_dvx_dataset.py` 的 `test_properties_are_read_only`、`test_refs_and_classes_return_copies`、多任务属性用例。 |
| 违反后果 | 误用 `build_dataset` 得到「没有 split 概念」的数据集；改写属性会让切分与样本列表不一致。 |
| 关联 | `DR-DATA-02`；未来是否注册/改成 buildable 记入 `docs/todo/unimplemented.md`（LIM）。 |

## 3. 与其他规则的关系

- **上游（配置/规格）**：`DR-CFG-*` 管配置加载；`DR-DATA-01/02` 依赖 `dvx_dataset.yaml` 的 schema（`data/spec/schema.py`）。改 schema 键必须同步契约 `docs/contracts/03-data.md`。
- **下游（训练/产物）**：`DR-TRAIN-14` 的契约校验消费 `data_type`/`num_classes`；`DR-DATA-10` 的泄漏直接污染 `DR-ART-03` 的 best checkpoint 选择；`DR-ART-02` 的指标历史只有在切分可复现（`DR-DATA-03/04`）时才有可比性。
- **与 `BUG-013` 的边界**：本页规则保证的是「切分索引层面」的正确性；配置 `splits.group_by` 后切分器具备 group/session 整组分配与审计能力（`BUG-013` fixed@7498318，`ADR-0013`），但**默认 `group_by=None` 不启用**，近重复/同源样本的语义去重仍是数据治理问题，需在数据准备阶段显式配置分组规则。
- **P1 批次能力边界（默认未开启）**：`pred_score_min` 默认 `None`（不过滤伪标签）、`group_by` 默认 `None`（不分 group）、分割指标默认仍含背景类；能力已修复，真实数据批次需显式配置。以上为默认值口径，不是缺陷（详见 `docs/todo/status.md` 的成果口径）。
- **P2 批次能力/治理边界**：`BUG-051`（指纹 + det 分层）与 `BUG-052`（尺寸校验）已 fixed@62a5ed9/8317b81——切分结果自带 `fingerprint`/`sample_count`，加载/使用旧切分按数量/指纹校验；检测 `stratify: class` 生效；`image_size_check` 默认 `error` 在扫描期拦截尺寸错标并让 `check_dataset` 计入 errors。**仍 open（暂缓）**：`BUG-061`（`pred_score` 默认路径校验回归）、`BUG-071`（ADE20K 布局）、`BUG-076`（内容重复跨 split）、`BUG-077`（`group_by: dir` 空 val）、`BUG-078`（伪标签阈值语义/审计）；真实数据默认 spec 未启用 `group_by`/`pred_score_min`/`exclude_background`，**当前不能宣称 baseline 可信**（`RM-v2.1-09` 暂缓，见 [real-data-audit.md](../todo/real-data-audit.md)）。
- **冲突处理**：代码与规则冲突时以代码为事实开 `BUG-xxx`；`DR-DATA-10` 的历史冲突（公开预设 val==train）已随 `BUG-007` fixed@6b45ae8 关闭；预设类别映射（`BUG-048` fixed@76215ed）、分割背景类（`BUG-009` fixed@751da65）、伪标签过滤与 void/ignore（`BUG-012`/`BUG-014` fixed）、切分指纹/检测分层（`BUG-051` fixed）、尺寸校验（`BUG-052` fixed）均已生效，当前以本页新语义为准。仍 open 的数据侧治理缺口见上（`BUG-061`/`071`/`076`/`077`/`078`）。
