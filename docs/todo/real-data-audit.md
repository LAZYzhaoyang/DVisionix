# 2026-12-15 真实数据可信度审计报告（只读）

> 状态: 生效（2026-12-15 审计）
> 受众: maintainer / agent
> 更新触发: 真实数据或治理配置变化、重新审计、相关 BUG 修复后
> 相关: [bugs.md](bugs.md)、[roadmap.md](roadmap.md)、[status.md](status.md)、[data-semantics](../domain/data-semantics.md)、[03-data](../contracts/03-data.md)、`BUG-012`、`BUG-013`、`BUG-014`、`BUG-051`、`BUG-052`、`BUG-076`、`BUG-077`、`BUG-078`

> **数字口径**：本报告中的数字全部为 2026-12-15 一次性只读审计**实测**（来源命令与产物见各节，非项目状态基线）；项目状态数字（版本/测试数/覆盖率等）唯一来源是 [status.md](status.md)。审计基于 **v2.0.2 代码快照**（`/tmp/dv_audit_v202`）+ 主树 P2 修复后的对照；真实数据只读，未修改任何数据/仓库文件。审计产物在 `/tmp/v21_audit/`（未入库、可能随环境清理丢失），本报告是持久化记录。

> **S1-D 切换说明（2026-12-29，ADR-0018）**：本报告基于 2026-12-15 只读审计，保留原始数字与结论；切换后 DVX 唯一接受 `version: 2`，`project/data/` 下四套 `version: 1` spec 在 `load_spec`/`DVXDataset`/`check_dataset`/`train`/`convert_dataset` 直接拒读（未改写、未迁移、未重跑审计）。因此 `[CD]` 等 v1 命令不能直接复现，需先按 v2 重写 spec；本报告的历史 v1 spec 描述仍是审计时点事实。**真实数据 baseline 仍不可宣称可信**；S1-D 四类验收使用确定性 `tmp_path` 样例与最小公开子集，不等于工业数据 v2 适配/验收，也不关闭 `BUG-059`/`061`/`076`/`077`/`078`。
>
> **发布后状态注记（2026-12-29；2027-01-01 更新）**：本报告为 2026-12-15 审计快照。P2 18 条已修复并提前随 v2.0.3 本地发布（2026-12-29；annotated tag `v2.0.3`；未 push/PyPI），`CHANGELOG.md` 已归档 `[2.0.3]`；**v2.1.0 已本地发布（2027-01-01；仅 S2 获批范围；未 push、未上传 PyPI/GitHub；对外发布另行授权）；原 v2.1 规划的真实数据治理与 `RM-v2.1-09` 评估方法学/baseline 仍按用户 2026-12-15 决定暂缓、未完成，不满足完整 v2.1 发布门禁**。以下关于 v2.0.2 当时状态与发布前变更记录的表述均为审计时点口径。

## 0. 结论摘要

- **当前不能宣称真实数据 baseline 可信**：默认 spec 未启用治理（`splits.group_by`、`parse.labelme.pred_score_min`、`exclude_background` 均关闭），近重复与内容级重复跨 split、伪标签全量参与、分割 mIoU 含背景三项同时存在。
- **已可信**：4 套数据完整性/类别/尺寸 sanity 通过；`v2.0.2` 修复在真实数据上可触发且行为符合契约；4 套训练链路 1 epoch 冒烟通过、无 NaN；cls 同命令重跑 bit-identical。
- **仍不可信**：泄漏（近重复 + 内容精确重复）、伪标签未过滤、seg 背景口径未定、无 test split、无 `tools/eval.py`/per-class/baseline/容差、评测口径未定标；2026-12-15 新登记的 `BUG-056`…`BUG-082` 中相关项未修。
- **用户决定（2026-12-15）**：v2.1 数据治理（治理 spec/阈值/背景排除）与 `RM-v2.1-09`（`eval.py` + 4 套 baseline）**暂缓**；新发现问题暂缓修复、仅登记（`BUG-056`…`BUG-082`）；版本暂不决定（审计时点 v2.0.2 已发布，P2 修复在 `[Unreleased]`；后续 P2 已随 v2.0.3 本地发布，见文首 2026-12-29 注记）。

## 1. 范围与方法

### 1.1 审计对象与边界

- **真实数据**：`/data/lzy/DVisionix/project/data/{cls,det,multicls,seg}/dvx_dataset.yaml` 及同目录图片/JSON；**仓库外、只读**，全程未写入。
- **代码**：v2.0.2 快照 `/tmp/dv_audit_v202`（`dvisionix/__init__.py` 版本 `2.0.2`）；主树 P2 修复后对照（审计时点的 P2 open 项如 `BUG-051`/`BUG-052` 已在主树修复，见 [bugs.md](bugs.md) §4）。本次新发现问题登记见 [bugs.md](bugs.md) §5。
- **环境**：项目 conda 环境 `/data/lzy/Env/condaEnvs/dvisionix/bin/python`（Python 3.11.17 / torch 2.14.1+cu130 / 7×RTX 5060 Ti）。
- **只读保证**：所有脚本、改配 spec 副本、训练产物均在 `/tmp/v21_audit/`；未修改仓库与 `project/data/`；未做数据清洗/去重/写回。
- **来源**：本报告整合自 v2.1 核查报告 `/tmp/v21_audit/REPORT.md` 与同目录审计产物（`audit1..6`、`check_*.json`、`specs/`、`runs/`）；审计结论以本报告为准，`/tmp` 产物可能随环境清理丢失。

### 1.2 命令模板与产物索引

| 简称 | 命令 / 产物 | 用途 |
|---|---|---|
| `[CD]` | `cd /tmp/dv_audit_v202 && PYTHONPATH=... python tools/check_dataset.py --spec <real>/<ds>/dvx_dataset.yaml --json --split-preview --group-audit` → `check_{cls,det,multicls,seg}.json` | 4 套数据体检、切分预览、group 审计 |
| `[A1]` | `audit1.py` → `audit1.json` | 原始扫描：类别/框/多边形/尺寸/JSON 尺寸一致性 |
| `[A2]` | `audit2_pred.py` → `pred_audit.json` | `pred_score` 分布、阈值 sweep、子目录/类别构成 |
| `[A3]` | `audit3_split.py` → `split_audit.json` | 默认 vs `group_by=filename`/`dir` 切分、类别覆盖、det val 伪标签占比 |
| `[A4]` | `audit4_dups.py`（md5 + dhash 近重复）→ `dup_audit.json` | 近重复审计 |
| `[A5]` | `audit5_det_policy.py` | det 阈值/整样本剔除/类别覆盖/各组 val 构成 |
| `[A6]` | `audit6_exactdup.py` → `exact_dup_audit.json` | 内容级精确重复（sha256）与跨 split 对 |
| `[SPEC]` | 4 份 `dvx_dataset.yaml` + `/tmp/v21_audit/specs/` 改配副本 | 治理配置试验（不改真实数据） |
| `[TR]` | `/tmp/v21_audit/runs/*_v202/` 与 `runs_*.log` | 1 epoch 冒烟训练产物 |
| 验收 | `pytest tests/test_data/test_acceptance_real_data.py -q`（S1-D 后为确定性 tmp v2 样例） | 不再读取 `project/data`；真实数据 v2 适配/验收未做（`TD-029` 相关） |

### 1.3 方法限制

- 审计快照是 **v2.0.2**（P2 修复前）；因此“默认 spec/新能力”结论在审计时点成立，P2 修复（如 `BUG-051`/`BUG-052`、`BUG-040` 等）后的现状需以 [bugs.md](bugs.md) §4 与重新审计为准。
- 1 epoch 训练仅验证链路（非 baseline、非收敛结果）；det/seg 示例配置固定 resize，未做分辨率/小目标/类不均衡/增广调参。
- `check_dataset` 的 `split_preview.per_class` 对 det/seg 为空；det/seg 的每类覆盖与 min object 由 `[A3]` 另算。
- 审计脚本是临时只读脚本，未入库；复现需按 §1.2 命令重跑。

## 2. 四套数据盘点

### 2.1 共性配置

四套 spec 均为 `version: 1`、`root: .`、`splits.mode: ratio`（`0.8 / 0.2`，`seed: 42`；cls/multicls `stratify: class`，det/seg `stratify: none`）；**均无 `parse` 段**（默认 `ignore_labels=[__ignore__, __background__]`、`void_labels=[__ignore__]`、`image_data=ignore`、`pred_score_field=pred_score`、`pred_score_min=None`）、**均无 `group_by`**、**无预生成 split 文件**（数据目录只有 yaml + 图 + JSON；无 split/csv/txt）。四套数据全部为**正方形图**，无缺 JSON、无未知标签、无跳过、无空标注。

### 2.2 盘点表

| 数据集 | 类型 / 布局 / 规格 | 样本 / 类别 | 默认 split | 标注 / 尺寸检查 | group / 近重复 | 内容级精确重复（sha256） |
|---|---|---|---|---|---|---|
| **cls** | classification / `folder_per_class`；5 类（幻影灰/新卡其白/新碳晶黑/科技灰/纳斯达克银） | 2210；类分布 530/601/609/193/277（3.2× 不均衡）；id 0–4 连续 | 1768 / 442；val 类分布 106/120/122/39/55 | 无标注文件；图 712–1036 方图（174 种尺寸）；无 `pred_score` | 启发式 filename 200 组（2–19，中位 11，均值 11.05）；**跨默认 split 176/200 组（1996 样本）**；`group_by=filename` → 1768/442、跨 0 | **13 组 / 26 样本**（全「纳斯达克银」；2026-10-26 ↔ 2026-11-07）；跨默认 6 对 / 跨 group 7 对 |
| **det** | detection / labelme；20 类（`'7'`…`V_RED`）；10014 框 | 1646；类实例 210–2182（G 2182 vs 210，10×）；id 0–19 连续、全类出现 | 1317 / 329；20 类均出现（train 最少 162、val 最少 39 框） | 0 空/0 越界/0 退化/0 跳过/0 缺 JSON；2 个 JSON 带 `imageData`（默认 ignore 告警）；**JSON 尺寸 vs 实际 0 不一致**；图 294–1059 方图（279 种） | 启发式 172 组（1–19，中位 10）；**跨默认 134/172 组（1409 样本）**；`group_by=filename` → 1317/329、跨 0 | 0 |
| **multicls** | multi_task_classification / `folder_per_class`；licence 3 类（无 442/短牌照 30/长牌照 604，1076）+ logo 2 类（一体奇瑞标 856/嵌入奇瑞标 526，1382）；各任务 id 连续 | 2458（licence 1076 / logo 1382）；短牌照仅 30 样本 | 1967 / 491；val licence 88/6/121、logo 171/105；5 个 (task,label) 均出现 | 无标注文件；图 464–1188 方图（187 种）；无 `pred_score` | 启发式 66 组（2–60，中位 37）；**跨默认 66/66 组（2458 样本全受影响）**；`group_by=filename` → 1961/497、跨 0 | **263 组 / 526 样本**（全 `logo:嵌入奇瑞标`，占 logo 任务 38.1%；全 2026-10-08）；跨默认 87 对（174 样本）/ 跨 group 97 对（194 样本） |
| **seg** | segmentation / labelme；18 类（`__background__` + 17 前景）；`seg_mode: semantic`、`ignore_index: 255`；4348 polygon | 766；polygon 3–9/图（均值 5.68）；目标 id 1–17 全出现；0 号为栅格化背景（0 polygon） | 613 / 153；17 前景类均出现（train 最少 105、val 最少 26 polygon） | 0 空/0 越界顶点/0 跳过/0 缺 JSON；**0 void 多边形**（`ignore_segment_count=0`）、`__ignore__`/`__background__` shape 0 个；图全 1024×1024；**JSON 尺寸 vs 实际 0 不一致** | 启发式 19 组（1–155，中位 34，均值 40.3）；**跨默认 10/19 组（757 样本）**；`group_by=filename` → 614/152、跨 0 | **8 组 / 16 样本**（同 stem 同 session，如帧 1↔737）；跨默认 4 对 / 跨 group 0 对 |

> 与 P1/status 审计数字核对一致：det 624/1646 = 37.9%（3223/10014 框 = 32.2%）；跨 split group cls 176/200、det 134/172、multicls 66/66、seg 10/19；det 10014 框、seg 4348 polygon。
> 数据卫生：det 2 个 JSON 内嵌 `imageData`（`TIGGO7PROMAX/2026-11-06_09-08-44_201_CCD5.1(205)` 53.5KB、`TIGGOV/2026-10-31_11-07-15_1501_CCD1.1(261)` 28.7KB），默认 ignore 告警、不阻断；建议采集端关闭「保存图像数据」（不单列 BUG）。

### 2.3 内容级精确重复（`BUG-076`）

| 数据集 | sha256 重复组 | 样本数 | 构成 | 跨默认 split 对 | 跨 `group_by=filename` 对 |
|---|---|---|---|---|---|
| cls | 13 | 26 | 全「纳斯达克银」（2026-10-26 ↔ 2026-11-07 跨日期重复导出） | 6 对（12 样本） | 7 对（14 样本） |
| det | 0 | 0 | — | 0 | 0 |
| multicls | 263 | 526 | 全 `logo:嵌入奇瑞标`（占 logo 任务 38.1%，全 2026-10-08） | 87 对（174 样本） | 97 对（194 样本） |
| seg | 8 | 16 | 同 stem 同 session（如帧 1↔737） | 4 对（8 样本） | 0 对 |

- **含义**：内容级重复发生在不同文件名/不同采集时间之间，filename 启发式分组无法覆盖；`group_by=filename` 后 cls 仍有 7 对、multicls 仍有 97 对跨 split。
- **审计缺口**：`check_dataset` 与 `--group-audit` 只做 dir/filename/meta 分组，无文件内容哈希；`BUG-076` 登记了该缺口与审计/分组策略需求。

## 3. 新能力启用现状与量化差异

### 3.1 默认全部未启用（「已修」≠「已生效」）

- **`pred_score_min` 默认 `None`**：det 3223 个自动标注框（32.2%）、624/1646 样本（37.9%）**全部参与**训练与评估；其中 598 样本全自动、26 样本人工+自动混合、1022 样本纯人工。
- **`group_by` 默认 `None`**：4 套数据近重复均跨 split（见 §2.2）；未改 spec 的结论仍不可信。
- **seg 指标默认含背景**：示例配置 `configs/examples/dvx_segmentation.yaml` 未设 `exclude_background`；默认 `val_mIoU` 把 0 号 `__background__` 计入；真实 seg 无 void，`ignore_index` 路径未被数据触发。
- 结论：不改 spec 时，**近重复泄漏、伪标签参与、背景 mIoU 三项都仍存在**；已修能力是「可用」而非「已生效」。

### 3.2 `group_by=filename` 的效果

| 数据集 | 默认 train/val | group 后 train/val | 跨 split group | group 后 val 备注 |
|---|---|---|---|---|
| cls | 1768/442 | 1768/442 | 176 → 0 | 5 类均出现（106/121/121/40/54） |
| det | 1317/329 | 1317/329 | 134 → 0 | 20 类均出现但 min 框 39→12；**val 伪标签样本 117/329(35.6%)→244/329(74.2%)、伪标签框 598/1961(30.5%)→1273/1999(63.7%)** |
| multicls | 1967/491 | 1961/497 | 66 → 0 | 5 类均出现（licence:短牌照 6→11） |
| seg | 613/153 | 614/152 | 10 → 0 | 17 类均出现但 min polygon 26→1 |

- group 整组分配后 val 构成会变（det val 伪标签占比反而升至 74.2%；seg 小类 val 只剩 1 个 polygon）→ 需 per-class 报告与多 seed 稳定性评估，不能只看总指标。
- 正则与启发式**完全同分**（`same_as_heur=True`）：cls/det/multicls 用 `^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})`，seg 用 `^(.+)$`。

### 3.3 `group_by=dir` 的破坏性（`BUG-077`）

- `/tmp/v21_audit/specs/{cls,multicls}_group_dir.yaml` → `build_splits` 得 train 2210/2458、**val 0**；`check_dataset --json --split-preview --group-audit` 仍 `ok=true`、exit 0（仅 warning：切分 val 为空 + 各类别 val 无样本）。
- det/seg 用 `group_by=dir`：det val 仅 9/20 类（1420/226）、seg val 仅 10/17 前景类（缺 7 类；601/165）。
- 根因：folder_per_class 的目录是**类目录**，按 dir 分组后每类 1 个 group，整组大于 val 配额 → 全进 train；det/seg 按车型/机位目录整组则 val 类别覆盖骤降。文档未禁止、`check_dataset` 也未把「空 split/类别缺失」计 error。

### 3.4 det 伪标签构成与阈值 sweep（`BUG-078`）

- **分数分布**（`[A2]`）：min 0.103 / p10 0.901 / p25 0.930 / 中位 0.939 / p75 0.952 / p90 0.968 / max 0.977；**≥0.9 占 2903/3223（90.1%）**；集中 0.90–0.95（2032）与 0.95–1.0（871）。
- **类别集中**：自动标注只出现在 `CHERYCar`（840/840 全自动）与 `TIGGO7`（2383/2484）；`CSH`/`TIGGOV`/`TIGGO7PROMAX` 为 0。**Qi1/Qi3/Che/Rui 100% 自动**、`7` 94%、G/I/O/T 36–38%，其余 0。
- **阈值 sweep**（全量 10014 框；`--pred-score-min` 与 spec 副本结果一致）：

| 阈值 | 丢框 | 占全部框 | 保留伪标签框 | 全丢样本（变空 GT） | det group-val 剩余伪标签框 |
|---|---|---|---|---|---|
| 0.5 | 74 | 0.74% | 3149/3223 | 0 | 1239/1999（62.0%） |
| 0.7 | 143 | 1.43% | 3080/3223 | 0 | — |
| 0.8 | 202 | 2.02% | 3021/3223 | 0 | — |
| 0.9 | 320 | 3.20% | 2903/3223 | 2 | **1176/1999（58.8%）** |
| 0.95 | 2352 | 23.5% | 871/3223 | 37 | 346/1999（17.3%） |

- **整样本剔除**（凡含 `pred_score` 的样本全部剔除）：1646→1022 样本（-37.9%）、10014→6690 框（-33.2%），**Qi1/Qi3/Che/Rui 4 类完全消失、`7` 也消失**（5 类消失，只剩 15 类）；group 重切后 818/204（val 204 样本、15 类）；原 group val 中仅剩 85 样本/657 框。
- **含义**：0.5/0.7 阈值几乎无效果；0.9 仍让 group-val 约 59% 框来自伪标签；0.95 才显著降低但把 37 个样本变成空 GT 负样本。阈值/样本剔除是**评测口径决策**，必须显式 ADR 并按类别检查覆盖，不能只「打开开关」；`check_dataset` 当前只给全局伪标签数，不区分过滤后空 GT 与原本空、无 per-split/per-class 构成。

### 3.5 内容级重复

见 §2.3；`group_by=filename` 无法覆盖跨采集时间重复导出，需内容哈希审计（`BUG-076`）。

### 3.6 建议治理配置（待用户决策；本次未实施）

不改只读数据目录；在可写治理目录（或 `/tmp` 验证）复制 spec、把 `root:` 改为绝对路径，并加：

- **四套统一**：`splits: {group_by: filename}`（可选 `group_regex` 同上；实测与启发式同分）。**不要用 `group_by: dir`**（`BUG-077`）。
- **seg**：训练配置加 `task.exclude_background=true`（实测有效；或 metrics 显式配 `exclude_background: true`）；并注意 `spec.ignore_index` 与 task/loss/metrics 的 `ignore_index` 目前需人工一致（`BUG-059`）。
- **det**：`parse: {labelme: {pred_score_min: <策略阈值>}}`；阈值/整样本剔除策略需用户按 §3.4 分布与类别覆盖决策（0.9 仍 58.8% group-val 自动；0.95 产生 37 空 GT）。
- **内容重复**：先以报告方式审计（`BUG-076`），是否纳入分组/去重需策略决定。
- 训练入口只能通过 `data.spec` 指向改配副本（`--cfg-options` 不能改 spec 内部键）；`check_dataset --pred-score-min` 仅审计临时覆盖，不改 spec、不影响训练。

## 4. 最小真实运行（1 epoch 冒烟，单卡 RTX 5060 Ti；非 baseline）

命令模板：`cd /tmp/dv_audit_v202 && PYTHONPATH=/tmp/dv_audit_v202 CUDA_VISIBLE_DEVICES=<i> python tools/train.py --config configs/examples/dvx_<task>.yaml --cfg-options data.spec=<real spec 或 /tmp spec> training.num_epochs=1 [额外覆盖] --work-dir /tmp/v21_audit/runs/<name> --force`。1 epoch 为最小（训练入口无 `max_steps`/`limit`；1 epoch 即全量一遍）。

| run | 数据 / 配置 | train/val | 耗时（epoch / wall） | 指标（history.csv） | 结论 |
|---|---|---|---|---|---|
| cls | `dvx_classification.yaml`，real cls | 1768/442（111/28 batch） | 23.9s / 29.9s | val_loss 0.2031；val_accuracy 0.9231；val_f1 0.9219；train_loss 0.6500 | 通过；**同命令重跑 history bit-identical**（16.0s；0.6499964880053274 等完全一致） |
| multicls | `dvx_multi_task.yaml`，real multicls | 1967/491（123/31） | 17.9s / 22.1s | val_loss 0.3710；licence acc 0.9581/f1 0.6489；logo acc 0.7899/f1 0.7897 | 通过；`loss: null`/`metrics: null` 走任务默认，两任务均产出 |
| seg | `dvx_segmentation.yaml`，real seg | 613/153（154/39） | 41.7s / 45.7s | val_loss 0.4193；**val_mIoU 0.1702（含背景）**；pixel_acc 0.8842 | 通过；无 NaN/全零 |
| seg + exclude_background | 同上 + `task.exclude_background=true` | 613/153 | 20.4s / 25.5s | val_loss 0.4195；**val_mIoU 0.1278**；pixel_acc 0.3895 | 口径差异显著（mIoU -0.042，像素 acc -0.495）；同种子下 train_loss 差 3e-5、val_loss 差 2e-4 → 需容差说明 |
| det | `dvx_detection.yaml`，real det | 1317/329（330/83） | 71.7s / 76.2s | val_loss 0.4540；**val_mAP 0.0176 / mAP_50 0.0448 / mAP_75 0.0035** | 通过；20 类 mAP 全量计算；小模型 1 epoch，**不是 baseline** |
| det + group + pred0.9 | 同上，`data.spec=/tmp/v21_audit/specs/det_group_pred0.9.yaml` | 1317/329 | 60.4s / 65.0s | val_loss 0.4362；val_mAP 0.0040 / mAP_50 0.0135 / mAP_75 0 | 通过；验证 `group_by` + `pred_score_min` 新能力端到端可用；split/过滤不同，不可与默认直接比 |

- 四套均 `exit=0`，产出 `best.pt/last.pt/history.csv/best_metrics.csv/config.resolved.yaml`；无 NaN、无全零指标、无未使用参数/崩溃。
- `pytest tests/test_data/test_acceptance_real_data.py -q`：**8 passed**（1.77s，数据存在时）；CI 无数据时仍 skip（`TD-029`）。
- 重跑确定性：cls 同命令重跑 **bit-identical**；seg 两次同种子在 `exclude_background` 切换下 `train_loss` 差 3e-5、`val_loss` 差 2e-4（同种子仍非逐位一致）→ 后续 baseline 必须写明容差/随机性来源（数据顺序、CUDA 非确定性算子等）。
- **这些全部是 1 epoch 冒烟，不是可复现 baseline**；det mAP / seg mIoU 数值没有方法学意义。

## 5. 可信度结论

### 5.1 总体判断

**当前不能宣称真实数据 baseline 可信。** 只能宣称：v2.0.2 代码在 4 套真实数据上链路冒烟通过、数据完整性/类别/尺寸 sanity 通过、已修能力启用后有效。任何真实数据效果数字都同时受**泄漏、伪标签、口径未定**三重影响。

### 5.2 已可信（可验证）

1. **数据盘点/完整性**：4 套 spec 可加载；样本/类别/框/多边形计数与 P1 审计一致；类别 id 连续、无越界、全类出现（seg 背景 0 由栅格化）；0 未知标签、0 跳过、0 缺 JSON、0 越界/退化/空标注；det+seg 的 JSON 尺寸与实际尺寸 **0 不一致**；无预生成陈旧 split 文件。
2. **v2.0.2 修复在真实数据上可触发且符合契约**：`BUG-012`（`check_dataset` 报告 37.9% 伪标签，`--pred-score-min` 过滤计数与 spec 副本一致，下界包含/整条丢弃逻辑生效）；`BUG-013`（`--group-audit`、`group_by=filename` 整组分配、0 跨 split、`stats["groups"]`）；`BUG-014`（void 栅格化/`ignore_index` 代码路径、`exclude_background` 生效并改变 mIoU/pixel_acc）；四套 1 epoch 链路正常、产出有限指标与完整产物；cls 同命令重跑 bit-identical。
3. **口径与变更登记（P1 范围）**：已修指标/loss 语义变更在 `docs/decisions/0013-v2.1-p1-correctness-fixes.md` + `CHANGELOG.md` `[2.0.2]` 登记；默认口径（含背景、不过滤伪标签、不分 group）有文档警示。

### 5.3 仍不可信 / 缺失

- **默认 spec 下泄漏与伪标签未治理**（§3.1）；未改 spec 的结论不能当可信结论。
- **内容级重复不在 group/check_dataset 视野**（§2.3，`BUG-076`）：multicls 38.1% logo 样本字节级重复；`group_by=filename` 后仍有 cls 7 对、multicls 97 对跨 split。
- **无真实数据评估方法学/baseline**：`tools/eval.py` 不存在；无 per-class AP/IoU、混淆矩阵、错例导出；det 内建 mAP 无 per-class 输出；seg 默认无 per-class；无 recipes、无 baseline 数字、无 eval 报告入库（`RM-v2.1-09` 未做；`roadmap.md` §6 明确「只有冒烟级验证」）；无 test split；`configs/examples/dvx_*.yaml` 注释明确「不参与 CI E2E」。
- **评测口径未定/未核**：seg 背景口径默认含背景（实测 0.1702 vs 0.1278）；det mAP 为内建实现（IoU 0.5:0.05:0.95、101 点插值、无 area/maxDets 口径、仅对有标注类平均、无参考对拍 `TD-027`）；det decode 的 `score_threshold=0.3`、`iou_threshold=0.5`、`max_detections=100` 会直接改变 mAP，却不在示例配置/历史/基线元数据中；v2.1 评估口径/基线选择尚无 ADR；`CHANGELOG.md` 的 `[Unreleased]` 在审计时点为空（后续 P2 文档批次已补写，并已随 v2.0.3 发布归档于 `[2.0.3]`）。
- **训练工程/复现风险**：DDP 验证 all-gather 全分辨率（`BUG-064`）、EMA 跨模式（`BUG-057`）、LinearEval DDP（`BUG-056`）、空 loader（`BUG-070`）、分割 `ignore_index` 注入（`BUG-059`）等新登记 P1/P2 未修；真实数据验收在 CI 仅 skip（`TD-029`）；GPU/AMP 无 CI（`TD-023`）；det group split 的 val 伪标签占比高、seg group val 小类仅 1 个 polygon（稳定性需多 seed/分层评估）。
- **真实数据 vs 合成/示例配置差距**：真实图分辨率差异大（det 294–1059、multicls 464–1188、cls 712–1036、seg 1024）而示例配置固定 resize（512/224/256）；增广写死在任务预设（`data` 白名单无增广键）、无类不均衡加权/采样、无小目标/切片策略（`LIM-011`）；类别不均衡（短牌照 30、G 2182 vs 210、科技灰 193）未治理。
- **历史/默认 spec 数字不可比**：v2.0.2 的 P1 修复（loss 归一化、seg 口径、预设映射、letterbox 等）与 P2 修复（MaskFormer 语义、PQ/SQ、DDP drop_last/RNG、EMA 累积、自定义归一化、infer 输出等，`TD-052`）使历史曲线/指标与 v2.1 不可直接比较；默认 spec 与治理 spec 的切分/过滤不同，数字也不可互比。

## 6. v2.1 发布门禁差距

> 下表为审计时点（v2.0.2 快照）评估；其中 `BUG-051`/`BUG-052` 等 P2 已在主树修复（见 [bugs.md](bugs.md) §4），`BUG-056`…`BUG-082` 为 2026-12-15 新登记。工作量为人日粗估，仅供排期参考。

| 优先级 | 缺口 / 依赖 | 估计 |
|---|---|---|
| **P0** | ① 4 套治理 spec 固化：`group_by: filename`、`seg exclude_background`、det 伪标签策略；输出 4 套近重复 + 内容重复报告（`BUG-076`） | 2–3 人日 + 用户策略决策 |
| **P0** | ② `RM-v2.1-09`：`tools/eval.py`（per-class AP/IoU、混淆矩阵、错例导出）+ 真实数据 recipes + 4 套 baseline + 重复运行容差 + eval 报告入库 | 10–14 人日 + 4 套 baseline 算力 |
| **P0** | ③ 评估口径 ADR/CHANGELOG：group/伪标签参与方式、seg 背景、det mAP/decode 协议、基线选取、阈值/整样本剔除（`BUG-078`） | 1–2 人日 |
| **P0** | ④ 治理期数据/审计门禁：空 split/类别缺失判失败（`BUG-077`）、伪标签 per-split/per-class 与空 GT 来源（`BUG-078`）、内容哈希审计（`BUG-076`） | 2–3 人日 |
| **P1** | ⑤ 指标参考对拍：内置 box mAP 与 pycocotools/torchmetrics 对拍（`TD-027`）；MT 多标签/全景/背景口径回归 | 5–7 人日 |
| **P1** | ⑥ 训练/评估口径正确性：新登记 P1 批次（`BUG-056`…`BUG-063`：LinearEval DDP、EMA 跨模式、YOLOv10 空 GT、seg ignore_index、YOLOv9 aux_strides、pred_score 默认校验、EMA 未知键、release 条件） | 按各 BUG 验收；待排期 |
| **P1** | ⑦ 门禁：真实数据验收在 CI 可执行（`TD-029`）、GPU/AMP 覆盖（`TD-023`）、`tools/eval.py` 纳入测试/覆盖率 | 2–4 人日 |
| **P2** | ⑧ 数据/审计工具与文档：内容哈希审计、`group_by: dir` 拒绝/报错、伪标签报告增强、指南版本口径、CI 基线数字 | 按 `BUG-076`…`BUG-082` 排期 |

**明确结论**：当前不能宣称真实数据 baseline 可信。要宣称可信，至少须完成 P0 ①–④（含以治理 spec 重跑并入库 per-class/伪标签/容差报告）并按门禁处理 ⑤–⑦；否则任何真实数据效果数字都受泄漏、伪标签和口径未定三重影响。`RM-v2.1-09` 当前未做；治理 spec 需用户决策（本次已暂缓，见 §8）。

## 7. 新发现问题（已登记 `bugs.md` §5）

| 审计发现 | 登记 BUG | 严重度 | 摘要 | 相关证据 |
|---|---|---|---|---|
| N1 内容级精确重复跨 split，filename group 无法覆盖；审计无内容哈希 | `BUG-076` | P2 | cls 13 组/26、multicls 263 组/526（logo 38.1%）、seg 8 组/16、det 0；跨默认/跨 group 对见 §2.3 | §2.3、`[A6]`、`check_dataset` group 审计 |
| N2 `group_by: dir` 在 folder_per_class 产生空 val，`check_dataset` 仍 ok=true | `BUG-077` | P2 | cls/multicls val=0；det val 仅 9/20 类、seg 仅 10/17 前景类 | §3.3、`/tmp/v21_audit/check_cls_group_dir.json` |
| N3 `pred_score` 阈值语义/审计不足 | `BUG-078` | P2 | 0.9 后 group-val 仍 58.8% 自动框；0.95 丢 37 样本变空 GT；缺 per-split/per-class 构成与空 GT 来源 | §3.4、`[A2]`/`[A5]`/`check_det_pred*.json` |

关联的新登记问题（同一轮只读审计，详见 [bugs.md](bugs.md) §5）：

- **P1 批次（`BUG-056`…`BUG-063`）**：LinearEval DDP/compile 包装崩（`BUG-056`）、EMA 跨模式 resume/validate（`BUG-057`）、YOLOv10 空 GT（`BUG-058`）、seg `ignore_index` 仅数据侧生效（`BUG-059`）、YOLOv9 aux_strides 默认冲突（`BUG-060`）、`pred_score_min=None` 仍校验（`BUG-061`）、`training.ema` 未知键静默（`BUG-062`）、release 发布条件误发风险（`BUG-063`）。
- **P2 批次（`BUG-064`…`BUG-082`）**：DDP 验证全分辨率 all-gather（`BUG-064`）、DetectionPredictor 包装未剥（`BUG-065`）、DINO topk（`BUG-066`）、ATSS 单候选 NaN（`BUG-067`）、FocalLoss alpha（`BUG-068`）、`task` 段校验（`BUG-069`）、空 loader（`BUG-070`）、ADE20K 预设目录（`BUG-071`）、hparam work_root（`BUG-072`）、benchmark/tools 覆盖率（`BUG-073`）、`.gitignore project/data`（`BUG-074`）、`check_docs` inventory 声明（`BUG-075`）、指南版本口径（`BUG-079`）、示例/旧路径与 check_docs 校验（`BUG-080`）、status/CI 基线数字（`BUG-081`）、ADR-0010 未标修订（`BUG-082`）。
- **数据卫生（不单列 BUG）**：det 2 个 JSON 内嵌 `imageData`；建议采集端关闭「保存图像数据」。

## 8. 决策记录与后续重启条件

**2026-12-15 用户决定**：

1. **v2.1 数据治理（治理 spec / 阈值 / 背景排除）暂缓**；
2. **`RM-v2.1-09`（`tools/eval.py` + 4 套 baseline）暂缓**；
3. **新发现问题暂缓修复、仅登记**（`BUG-056`…`BUG-082`，状态 `open`）；
4. **版本暂不决定**（审计时点 v2.0.2 已发布；P2 修复当时在 `CHANGELOG.md` `[Unreleased]`、未发版；后续已随 v2.0.3 本地发布，见文首注记）。

**当前状态含义（里程碑口径）**：`v2.1` 里程碑的代码修复范围基本完成，但真实数据治理与评估方法学仍**不满足发布门禁**（治理配置未固化、评估方法学/baseline 未完成；见 [roadmap.md](roadmap.md) §3 与 [status.md](status.md) §4）；2027-01-01 的 v2.1.0 本地发布仅含 S2 获批范围，对外发布另行授权（见文首注记）。在治理与 baseline 完成前，任何真实数据效果数字只能作为冒烟/链路证据，不得作为 baseline 或对外效果声明。

**后续重启条件**（满足任一）：

- 新问题批次（`BUG-056`…`BUG-082`）进入排期；或
- v2.1 正式立项/启动发布门禁收口。

**重启后建议顺序**：

1. 在当前主树（含 P2 修复）重新审计 4 套数据（`[CD]` + 内容哈希审计），复核 `BUG-051`/`BUG-052` 等已修项与 `BUG-076`…`BUG-078`；
2. 用户决策治理策略：`group_by: filename`（四套）、seg `exclude_background`、det `pred_score_min`/整样本剔除、内容重复去重/分组；固化 4 套治理 spec（库外可写治理目录，绝对 `root`）；
3. 按 `RM-v2.1-09` 实现 `tools/eval.py` 与 recipes，重跑 4 套 baseline，记录容差（同种子重跑差异，如 seg 的 3e-5/2e-4 量级）与 eval 报告；
4. 评估口径 ADR + `CHANGELOG.md` 登记；再评估 v2.1 发布门禁。

**本报告更新触发**：真实数据或治理配置变化、重新审计、相关 BUG（`BUG-012`、`BUG-013`、`BUG-014`、`BUG-051`、`BUG-052`、`BUG-076`、`BUG-077`、`BUG-078` 及关联批次）修复后。项目状态数字以 [status.md](status.md) 为准；BUG 状态以 [bugs.md](bugs.md) 为准。
