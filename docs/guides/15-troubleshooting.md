# 排障指南（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 新增/修复缺陷、CLI 行为或产物变化、常见问题沉淀时
> 相关: [todo/status.md](../todo/status.md)、[todo/bugs.md](../todo/bugs.md)、[todo/real-data-audit.md](../todo/real-data-audit.md)、[todo/unimplemented.md](../todo/unimplemented.md)、[contracts/09-tools-cli.md](../contracts/09-tools-cli.md)、[guides/14-metrics-and-logging.md](14-metrics-and-logging.md)、[ADR-0015](../decisions/0015-v2.1-p2-correctness-fixes.md)

## 1. 你能做什么

本页按「**现象 → 原因 → 处理 → 参考**」组织常见错误，覆盖安装/环境、数据、配置、训练、推理、导出、测试/CI 七类。先定位「哪一步失败」，再查对应表；不要先改代码。

**一句话原则：动手之前先查 [status.md](../todo/status.md)（当前环境与基线）与 [bugs.md](../todo/bugs.md)（已知缺陷与规避）**——很多"怪现象"是已登记的缺陷，不是你的配置写错了。

不适用：指标/日志的语义细节见 [14-metrics-and-logging.md](14-metrics-and-logging.md)；配置键清单见 [01-config.md](../contracts/01-config.md)；CLI 参数见 [09-tools-cli.md](../contracts/09-tools-cli.md)。

## 2. 前置条件

排障前先固定三件事，否则无法复现：

1. **项目环境**：`conda activate dvisionix`；本机项目环境的绝对路径与环境事实统一见 [status.md](../todo/status.md)。默认 shell 的 `python` 可能没有 torch。
2. **实际生效配置**：`<work_dir>/config.resolved.yaml`（含 `_base_` 合并与 `--cfg-options` 覆盖后的最终值）。
3. **首个报错原文**：完整 traceback 的最后 5–10 行 + 使用的命令 + 退出码；不要只截一句 "出错了"。

## 3. 快速步骤

```bash
# 1) 环境自检（有版本输出即环境正确）
python -c "import torch, dvisionix; print(torch.__version__, torch.cuda.is_available(), dvisionix.__version__)"

# 2) 最小复现：先用手册里的合成数据配置跑通链路
python tools/train.py --config configs/classification/demo_synthetic.yaml \
  --work-dir /tmp/dvx_smoke --force

# 3) 再看真实配置：用 config.resolved.yaml 确认键是否生效
# 4) 对照本页分类表处理；命中已知缺陷就按条目里的「规避」做
```

## 4. 常见现象与处理

### 4.1 安装 / 环境

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | 用了默认 shell 的 `python`，非项目 conda 环境 | `conda activate dvisionix` 后重跑；或命令前加项目环境 python 绝对路径 | [01-installation.md](01-installation.md) |
| `torch.cuda.is_available()` 为 `False` | 装了 CPU 版 torch / 驱动与 CUDA 不匹配 / 容器未透传 GPU | 按 CUDA 版本重装 torch；`device: auto` 会回退 CPU，训练不会崩但极慢 | [01-installation.md](01-installation.md) |
| Windows 下子进程 `import torch` 报 `DLL load failed` | 直接用解释器绝对路径时 `Library\bin` 不在 `PATH` | 先 `conda activate dvisionix` 再运行；不要只给解释器路径 | [01-installation.md](01-installation.md) |
| `AMP` 配了 `amp: true` 却看不到混合精度效果 | AMP 只在 CUDA 上启用，CPU/MPS 静默不启用 | 确认 `torch.cuda.is_available()` 与 `device`；这是设计行为 | [05-training.md](05-training.md) |

### 4.2 数据（DVX / 真实数据）

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `UserWarning: N 张图片缺少同名 labelme JSON，已跳过` | 图片旁没有同名 `<stem>.json` | 需要该样本就补标注；空标注写 `"shapes": []`（合法负样本，不会被丢） | [data-semantics.md](../domain/data-semantics.md) §DR-DATA-07 |
| `AnnotationError: labelme 标注含未登记类别` | 标注 label 不在 `classes` 中或大小写/拼写不一致 | 修正标注或把 label 加入 `classes`；注意**插入位置会改变后续 label id** | [data-semantics.md](../domain/data-semantics.md) §DR-DATA-01 |
| `AnnotationError: 重复 sample_id` | 多任务 `task.path` 互相重叠或同 stem 多扩展名，同一图片/ID 被扫到两次 | 让各任务目录/媒体文件名唯一；不要同 stem 放两种扩展名 | [04-datasets.md](04-datasets.md) |
| `SplitError: ...未被 dir_map 覆盖` | 扁平目录与拆分目录同时存在，或 `dir_map` 漏目录 | 让 `dir_map` 覆盖全部扫描结果，或只保留目标目录 | [04-datasets.md](04-datasets.md) |
| `SplitError: ...重复...` | `manifest` 中同一 ID 出现两次或跨 split 重复；或分组/隔离无法满足 | 删除重复条目；每个样本只能出现一次；group_ratio 无法满足时调整 ratios/group_by | [data-semantics.md](../domain/data-semantics.md) §DR-DATA-06 |
| `SplitError`（manifest 来源/分区指纹不符或陈旧） | v2 唯一 `PartitionManifest` 绑定 source/partition 指纹；数据/标注/媒体增删/改名/换序后旧清单失效；v1 `SplitResult`/下标清单拒读 | 重新 `generate_partition_manifest(spec, splits)` 生成清单；不要手工编辑校验值 | [04-datasets.md](04-datasets.md) §4.4 |
| `AnnotationError: labelme 声明尺寸与图片实际尺寸不一致` | v2 `source.labelme.image_size_check` 默认 `error`（`BUG-052` 语义保留） | 修正 JSON 的 `imageWidth/Height` 或重新导出标注；确认后也可设 `warn`/`ignore`（`check_dataset` 仍强制审计并 exit 1） | [04-datasets.md](04-datasets.md) §4.2 |
| `check_dataset` 报切分/来源错误，或 `SplitError` | `group_ratio` 声明分区无法满足非空/隔离、样本太少、dir_map 未覆盖、yolo 无分区等 | 补样本/调整 ratios 与 group_by；用 `--split-preview` 查看；核对 `source.image_ext`、目录名与 `source.dir_map` | [04-datasets.md](04-datasets.md) §4.4 |
| `group_by: dir` 配 `folder_class` 无法形成 val / 报 `SplitError` | v2 `group_ratio` 要求声明分区非空且隔离；v1 的空 val 放行已退出（`BUG-077` 关联） | `folder_class` 改用 `group_by: filename/meta`，并用 `--split-preview` 检查；不要依赖旧 v1 空 val | [04-datasets.md](04-datasets.md) §4.4 |
| `AnnotationError: pred_score 必须在 [0, 1]`（即使没开过滤） | `source.labelme.pred_score_min: null` 仍强制校验 `pred_score` 为 `[0,1]` 数值（`BUG-061` open） | 数据准备阶段把 `pred_score` 归一化/清理；不要用 `0~100` 量纲或字符串 | [04-datasets.md](04-datasets.md) §4.2 |
| 验证指标异常偏高、val 表现好得不可信 | 真实数据默认**不分组切分**（`splits.group_by: null`）、**不过滤伪标签**（`source.labelme.pred_score_min: null`）、默认 **mIoU 含背景**——能力已提供但默认关闭；内容级重复跨 split 不被告警（`BUG-076` open）、`pred_score` 审计口径不足（`BUG-078` open）；公开预设的 train/val 同源与 collate 失效、类别 id 未重映射均已在 v2.0.2/v2.1 修复（`BUG-007`/`BUG-008`/`BUG-048` fixed） | 真实数据显式配 `group_by` + `--group-audit`、设 `pred_score_min` + `--pred-score-min`、分割开 `exclude_background`；另做内容哈希去重；报告里注明是否启用；**当前不能宣称 baseline 可信**（审计结论见 [../todo/real-data-audit.md](../todo/real-data-audit.md)） | [04-datasets.md](04-datasets.md) §4.7 |
| `ConfigError: data.split 不能与公开数据集预设同时使用`（`image_set` 同理） | v2.0.2 起训练入口为 train/val 自动选择不同 split，再显式指定会把两侧强制成同一子集（防泄漏），因此直接报错（`BUG-007`） | 删除 `data.split` / `data.image_set`；需要自定义划分时改用 DVX（`data.dataset: dvx` + `data.spec`） | [04-datasets.md](04-datasets.md) §4.6 |
| `FileNotFoundError: ImageFolder split 目录不存在` | ImageFolder 风格预设现在要求 `root/<split>/<class>/*`；扁平布局 `root/<class>/*` 只在训练侧兼容，验证侧不再静默回退到训练数据（`BUG-007`） | 把数据整理成 `root/{train,val}/<class>/*`；或改用 DVX / `CustomDataset` | [04-datasets.md](04-datasets.md) §4.6 |
| `DatasetSpecError: polygon 语义分割的 classes[0] 必须是 '__background__'` | v2 分割 spec 强制 0 号背景类（栅格化背景填 0；`BUG-009` 语义保留） | 把 `__background__` 移到 `classes` 首位（其余类别相对顺序不变），或用 `tools/init_dataset.py --data-type segmentation` 重新生成草稿 | [09-task-segmentation.md](09-task-segmentation.md) §2.1 |
| `DatasetSpecError: 仅支持 version: 2，拒绝旧版 version: 1` / `混入 v1/旧键` | S1-D 切换：v1 spec 原地拒读，无 v1 reader/双读/迁移（ADR-0018） | 按 [04-datasets.md](04-datasets.md) 重写 v2 规格；`project/data` 保持只读不改写 | [04-datasets.md](04-datasets.md) §1/§4.3 |
| `DatasetSpecError` / `SplitError`（v1 `SplitResult`、旧清单、v1 参数） | S1-D 退出旧 `SplitResult`/`scan_samples`/`build_splits` 与 `list` 清单 | 改用 `PartitionManifest` 与 `generate_partition_manifest`；不手工造旧结构 | [04-datasets.md](04-datasets.md) §4.4 |

### 4.3 配置

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `ConfigError: model.xxx 不是合法配置键` / `data.xxx 不是合法配置键` | v2.1 起 `model` / `data` / `loss` / `metrics` 子键会按白名单/构造签名校验（`data` 为封闭白名单；`BUG-049` fixed），拼错不再静默失效 | 按错误 hint 改成合法键；`optimizer` / `scheduler` 子键仍透传不校验。若确认要用未登记键，`data` 段请改走 `spec` 或自定义组件 kwargs（`TD-042`） | [03-configuration.md](03-configuration.md) §4.4 |
| 日志出现「未知键 … 将被忽略」但训练继续 | 顶层/`training`/`checkpoint` 的未知键只告警不阻断；`training.pretrained_backbone` 自 P2 起是**迁移提示**（`BUG-050` fixed）；`task` 段与 `training.ema` 的未知子键仍**不校验**（`BUG-069`/`BUG-062` open） | 迁移到 `model.pretrained_backbone`；`task`/`ema` 写完以 `config.resolved.yaml` 核对 | [config-semantics.md](../domain/config-semantics.md) §DR-CFG-03 |
| `ConfigError: data.return_meta 不是合法配置键` | P2 起 `data.return_meta` 已移出训练配置白名单并明确报错（`BUG-050` fixed；旧版静默忽略） | 删除该键；需要 `meta` 字段时用编程式 `BaseDataset(..., return_meta=True)` / `CustomDataset(..., return_meta=True)` | [03-configuration.md](03-configuration.md) §4.4 |
| `checkpoint.filename` / `save_every_n_epochs` 写了没生效 | P2 之前未接线；P2 起全部接线（`BUG-050` fixed） | 确认 `config.resolved.yaml` 的 `checkpoint` 段；模板占位符用 `{epoch}` / 日志数值键（如 `{val_loss:.4f}`） | [03-configuration.md](03-configuration.md) §4.5 |
| `task` 段拼错键/`training.ema` 拼错键没有报错 | 两段未知子键当前不校验（`BUG-069`/`BUG-062` open）；`LinearEvalTask` 等接受 `**kwargs` 的任务会吞掉拼写错误 | 对照 [contracts/01-config.md](../contracts/01-config.md) 有效键表与 `config.resolved.yaml`；`model`/`data`/`loss`/`metrics` 拼错会报 `ConfigError` | [03-configuration.md](03-configuration.md) §4.4 |
| `--resume` 报配置哈希不一致 | 把 `resume: auto/true` 写进了 YAML：`resume` 参与配置哈希，续训时被判为「配置不一致」（`DR-CFG-05`） | 删掉 YAML 里的 `resume`，改用命令行 `--resume auto`（CLI 参数不进哈希） | [01-config.md](../contracts/01-config.md) §C-CFG-07 |
| `--work-dir` 下找不到 `history.csv` / 以为产物写丢了 | `--work-dir` 是**工作根**，实际目录还会拼 `<experiment>/<run-id>`（torchrun 下 run-id 是确定性哈希） | 用 `find <work-dir> -name history.csv`，或看入口日志打印的 `Work dir:` | [artifact-contract.md](../domain/artifact-contract.md) §DR-ART-01 |
| 配置 `metrics:` / `loss:` 报 `ConfigError` | `BUG-030` fixed 后配置形态可用，但非法形态（未知指标/损失名、参数与构造签名不符、空 `loss` list、嵌套 list）会在装配期报错 | 对照 `contracts/_inventory.md` 的注册名与 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5 四种写法；不写 = 任务默认 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5 |
| `config.resolved.yaml` 里没有我写的某个键 | 该键不在 schema 白名单被忽略，或写在 `task`/`training.ema` 段拼错（`BUG-069`/`BUG-062` open）；`data` 段扩展键与 `data.return_meta` 会直接 `ConfigError`；`training.pretrained_backbone` 自 P2 起是兼容旧位置（`BUG-050` fixed） | 以 resolved 配置为准；确认键名在 [contracts/01-config.md](../contracts/01-config.md) 有效键表；确需新能力时改代码接线 | [config-semantics.md](../domain/config-semantics.md) §DR-CFG-03 |

### 4.4 训练

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| 训练「成功」但没有 `best.pt` / `best_metrics.csv` | `monitor` 键不存在（拼错大小写、任务没产出该指标），实现静默跳过、不报错（`DR-TRAIN-03`）；`LinearEvalTask` 自 v2.0.2 起默认产出 `val_accuracy`（`BUG-036` fixed） | 先训 1 epoch 看 `history.csv` 表头，把 monitor 改成真实键（如 `val_loss`/`val_accuracy`/`val_mIoU`/`val_mAP`） | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.6 |
| 早停/ReduceLROnPlateau 从不触发 | 早停与 checkpoint 的 monitor 键不存在时仍静默跳过（`DR-TRAIN-03`）；`plateau` 缺 `monitor` 自 P2 起**构建期直接 `ConfigError`**，monitor 键存在但日志无该键时每 epoch 告警并跳过 `scheduler.step()`（`BUG-035` fixed） | `checkpoint.monitor`/`early_stopping.monitor` 改成 `history.csv` 真实键；`plateau` 显式写 `monitor: val_loss`（或对应 val_* 键） | [training-semantics.md](../domain/training-semantics.md) §DR-TRAIN-03 |
| DDP 曲线/最佳 epoch 与历史多卡实验对不上 | v2.0.2 起验证标量（`val_loss` 等）改为**全局按样本加权**（`BUG-002`）；P2 又改 `drop_last=True` 尾样本丢弃/val 子集（`BUG-032`）、RNG 派生（`BUG-033`）、EMA 按优化步（`BUG-034`）、`one_cycle` step 级（`BUG-035`）→ **历史多卡曲线与当前不可比** | 历史多卡结果标注「旧口径、不可比」；新实验用当前版本重跑；单卡不受影响 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.7 |
| DDP 各 rank 日志里任务指标不同/rank≠0 的 `val_accuracy` 为 0 | 任务指标只在 rank0 聚合后写 `history.csv`，非 rank0 本地值本就不完整（`BUG-054`、`DR-TRAIN-13`）；验证标量已全局（`BUG-002` 已修复） | 一律以 rank0 的 `history.csv`/`best_metrics.csv` 为准，不要按单 rank 日志下结论 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.7 |
| 多卡结论仍难以完全复现/显存涨 | P2 已修 `drop_last`（`BUG-032`）、RNG（`BUG-033`）、EMA 累积（`BUG-034`）、`one_cycle`/compile（`BUG-035`）、`ema_last` 仅 rank0（`BUG-055`）；仍存：`train_*` 本地分片（`TD-034`）、每 epoch 丢尾样本与 val 子集口径（`TD-051`）、DDP 验证整批 gather（`BUG-064` open）、LinearEval DDP（`BUG-056` open）、EMA 跨模式（`BUG-057` open）、空 loader（`BUG-070` open） | 实验记录 DDP 环境与 batch 配置；复现实验优先单卡；新登记 open 项见 [bugs.md](../todo/bugs.md) §5 | [05-training.md](05-training.md) §4.4、[bugs.md](../todo/bugs.md) |
| 旧检测/分类实验的 loss 曲线、best 判据与当前代码对不上 | P0/P1 修复改变训练语义：DINO 去噪（`BUG-005`）、FCOS `scales` 面积→边长（`BUG-006`）、DETR 系/CenterNet loss 按 batch 归一（`BUG-015`/`BUG-019`）、可变形注意力联合 softmax（`BUG-016`）、YOLOv9 辅助头真实 stride（`BUG-011`）、Swin mask/RPB（`BUG-018`）、GRN 公式（`BUG-017`）；P2 又改 MaskFormer `semantic_logits` 概率口径（`BUG-027`）、全景 PQ/SQ（`BUG-038`）、torchmetrics 哨兵（`BUG-040`）、多标签 `val_ml_*`（`BUG-041`）、自定义 `data.mean/std` 真正生效（`BUG-045`）、合成检测 `max_boxes` 1→1..3（`BUG-050`）、DDP 采样/RNG/EMA/`one_cycle`、`ema_last` 仅 rank0、infer 输出/阈值、`data.return_meta` 报错、`image_size_check` 默认 error、`PartitionManifest` 指纹/v1 退出（ADR-0018） | 旧实验标注「旧语义、不可比」并在新版重训；不要跨版本混比；完整迁移项见 §4.8 | [08-task-detection.md](08-task-detection.md) §9、[11-model-zoo.md](11-model-zoo.md)、[ADR-0012](../decisions/0012-v2.0.2-correctness-fixes.md)、[ADR-0015](../decisions/0015-v2.1-p2-correctness-fixes.md) |
| 续训后 `history.csv` 行数/`best_epoch` 与旧版语义不同 | v2.0.2 起 checkpoint schema v2 持久化 history（`BUG-028` fixed）：续训写「前 + 后」合并行，`best_epoch` 是绝对 epoch；v1 旧 checkpoint 历史视为空；P2 起 `rng_state` 增 `per_rank`（schema 仍 v2） | 历史 run 的 `best_epoch` 是相对下标，跨版本对比前先确认 schema；外部工具读 checkpoint 要按 `schema_version` 升级 | [05-training.md](05-training.md) §4.5、[artifact-contract.md](../domain/artifact-contract.md) §DR-ART-02 |
| 续训后数据顺序/增广与连续训练不一致 | P2 前 rank0 RNG 状态广播所有 rank、worker RNG 未保存（`BUG-033`）；P2 起 `seed` 非空时按 `(seed, epoch, rank)` 派生并逐位复现，`persistent_workers` 被禁用并告警；`seed: null` 仍不承诺 | `seed` 非空可复现；旧 seeded 轨迹不可逐位对比；`one_cycle` resume 需同 `num_epochs` 或显式 `total_steps`（`TD-044`） | [05-training.md](05-training.md) §4.5、[03-configuration.md](03-configuration.md) §4.9 |
| 续训/独立验证时 EMA 没生效或停更 | 跨模式（DDP/compile ↔ 单进程）resume 后影子键前缀不匹配；DDP `validate(raw_model)` 不换入 EMA（`BUG-057` open） | 保持同一运行模式续训；DDP 独立验证暂不依赖 EMA 权重；等待修复 | [bugs.md](../todo/bugs.md) §5 |
| 线性评估（LinearEval）多卡/compile 崩溃 | `LinearEvalTask` 直接访问 `model.backbone`，包装模型下崩溃（`BUG-056` open） | 先用单进程（`strategy: none`） | [10-task-classification-multitask.md](10-task-classification-multitask.md) §4.6 |
| 训练「成功」但指标为空/0 step 完成 | 非 DDP 空 train/val loader 当前可能不报错（`BUG-070` open） | 看启动日志 `Train batches` / `Val batches` 与 `history.csv`；DDP 下 val 每 rank 0 batch 会 `RuntimeError` | [05-training.md](05-training.md) §4.4 |
| `focal` 损失配 `alpha` 报错 | `FocalLoss.alpha` 只接受 Tensor（`BUG-068` open） | 编程式传 `torch.tensor([...])`，或暂用 `cross_entropy`/检测的 `SigmoidFocalLoss` | [10-task-classification-multitask.md](10-task-classification-multitask.md) §6 |
| YOLOv9 装配期报 `aux_strides` 不一致 | `YOLOv9Loss` 默认 `aux_strides=(4,8)`，与单层 PGI 辅助头冲突（`BUG-060` open） | 显式写 `loss.aux_strides` 与检测器真实 stride 一致（官方配置为 `[8]`） | [08-task-detection.md](08-task-detection.md) §5 |
| YOLOv10 空图训练 loss 异常/反向崩 | empty GT 图被 `continue` 跳过，整批空 GT 无有效 loss（`BUG-058` open） | 避免整批空 GT；空图多时检查数据/采样 | [08-task-detection.md](08-task-detection.md) §9 |
| DINO/ATSS 报 shape 或 NaN | DINO `topk` 未限制到 `num_queries`（`BUG-066`）；ATSS 单候选 `std()=NaN`（`BUG-067`） | 配 `topk ≤ num_queries`；ATSS 避免单候选/极小 batch 或改用 `max_iou` | [08-task-detection.md](08-task-detection.md) §9 |
| 数据体检对尺寸/切分/伪标签的判定与旧版不同 | v2 `source.labelme.image_size_check` 默认 `error`、`PartitionManifest` 指纹失效报 `SplitError`、v1 spec 直接拒读（ADR-0018）、`pred_score` 即使不过滤也校验（`BUG-061` open） | 数据变更后重建切分；修标或显式改 `warn`/`ignore`；`pred_score` 保持 `[0,1]` | [04-datasets.md](04-datasets.md) §4.2/§4.4 |
| 早停恢复 best 权重后模型没变好/各 rank 权重不一致 | v2.0.2 起恢复作用在未包装模型，rank0 恢复后广播给其它 rank，覆盖率过低会明确报错（`BUG-029` fixed） | 无需旧规避；若仍告警「权重键不匹配」，检查 checkpoint 与模型结构/schema 是否一致 | [05-training.md](05-training.md) §4.3 |

### 4.5 推理

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `CheckpointError`/提示需要 `trusted=True` | 完整 Trainer checkpoint 含非张量状态，安全模式（`weights_only=True`）无法加载 | 来源可信时加 `--trusted`；仅做前向可直接用纯权重（如 `ema_last.pt`） | [12-inference.md](12-inference.md) |
| JSON/可视化里类别只有数字 id | 配置缺 `data.classes`：CLI 不传类别名；Predictor 也不会自动用 `Results.meta["class_names"]` 画图 | 在配置里补 `data.classes`（CLI 会透传）；或编程式 `results.visualize(class_names=...)` | [12-inference.md](12-inference.md) |
| 检测框/阈值与验证期不一致 | P2 起阈值优先级 CLI（`--score-threshold`/`--iou-threshold`/`--mask-threshold`/`--max-detections`）> `cfg.task.*` > 预测器默认（`BUG-047` fixed）；letterbox/padding 反变换已修（`BUG-043`），但自定义管线没写 meta offset 仍会偏 | CLI 传阈值或在 `task` 段写阈值；padding 管线用 `BoxSyncPad` 或手填 `PreprocessMeta.pad_left/pad_top` | [12-inference.md](12-inference.md) §4.2 |
| MaskFormer/Mask2Former full 模式推理结果字段看不懂 | v2.1 起 dict 输出按类型分派（`BUG-044` fixed）：`Results.mask`=语义类别图、`boxes/scores/labels`=实例；无 `decode` 的自定义模型回退 `maskformer_decode`；P2 起 `semantic_logits`/`meta["probs"]` 是**概率图**（值域 `[0,1]`、像素类和为 1，`BUG-027` fixed，键名仍叫 logits `TD-053`） | 直接走 CLI/`SegmentationPredictor`；消费前确认 `meta`/字段语义，不要再次 sigmoid/softmax | [12-inference.md](12-inference.md) §4.4、[09-task-segmentation.md](09-task-segmentation.md) §6 |
| 递归目录推理输出路径变了/同名冲突 | P2 起目录输入**镜像相对目录**（`a/x.jpg` → `out/a/x.json`）；同相对目录+stem 冲突写盘前 `ConfigError`；单文件/单层目录保持旧布局（`BUG-047` fixed） | 下游按相对目录取结果；同名不同扩展名先重命名或分批输入 | [12-inference.md](12-inference.md) §5 |
| 旧 Results JSON 读取告警 / 未知版本报错 | 旧 JSON 缺 `schema_version` 兼容读取并发 `DeprecationWarning`；未知版本抛 `InferenceError`（`BUG-047` fixed） | 用当前版本重新保存；不要手改 `schema_version` | [12-inference.md](12-inference.md) §4.4 |
| 自定义 `data.mean/std` 后推理结果对不上 | P2 起训练/导出/推理统一按 `data.mean/std` 归一化（`BUG-045` fixed）；编程式直接 `build_predictor` 默认仍用 ImageNet | 用 CLI（自动读配置），或给 `build_predictor`/`from_checkpoint` 传 `preprocess=PreprocessPipeline.from_task(..., mean=..., std=...)` | [12-inference.md](12-inference.md) §4.1/§4.3 |
| DDP/compile 包装模型交给 `DetectionPredictor` 报无 `decode` | `DetectionPredictor.predict` 未剥包装直接 `self.model.decode`（`BUG-065` open）；分割 full 模式已自动 unwrap | 传未包装模型；或用 `tools/infer.py` / 训练验证路径 | [12-inference.md](12-inference.md) §4.3 |

### 4.6 导出

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `--backend dynamo` 报缺 `onnxscript` | dynamo 依赖未进 `export`/`full` extras（`TD-032`/`LIM-020`） | `pip install onnxscript`，或改用默认 trace 后端 | [13-export-deployment.md](13-export-deployment.md) |
| dynamo 导出的 ONNX 推理数值不对 | v2.0.2 起 dynamo 也在 `_temporary_eval()` 内导出（`BUG-042` fixed），BN/Dropout 为推理态；仍不一致时优先查输入预处理/opset | 导出后必须 `--verify`；仍失败改用 trace 后端定位 | [13-export-deployment.md](13-export-deployment.md) §4.5 |
| `--verify` 退出码 1 / `passed=False` | 与 PyTorch 输出不一致；缺 `onnxruntime` 时 verify 直接判失败（不是跳过）；P2 起 `verify(num_samples<1)` 由假通过改为 `ValueError`（`BUG-046` fixed）；运行期失败抛 `ExportError`（`BUG-053` fixed） | 看 sidecar/报告的 `max_abs_diff`；装全 onnx/onnxruntime；API 校验样本数 ≥1 | [13-export-deployment.md](13-export-deployment.md) |
| 部署端精度掉点、预处理对不上 | P2 起 `data.mean/std` 已贯通训练/导出 sidecar/推理（`BUG-045` fixed）；仍不一致时查：导出配置是否与训练同源、旧 checkpoint 未记录归一化（隔离加载回退 ImageNet，`TD-046`）、自定义 transform 是否绕过了配置 mean/std | 用同一份配置导出；外部加载旧模型时显式提供 `data.mean/std`；核对 sidecar `preprocess` | [13-export-deployment.md](13-export-deployment.md) §2/§5 |
| 自定义 `output_names` 后下游按旧键读 `output_path_map` 失败 | P2 起 `output_path_map` 键改为**最终输出名**（`BUG-046` fixed） | 按 `output_names` 的最终名取 `output_path_map`；默认名行为不变 | [13-export-deployment.md](13-export-deployment.md) §4.4 |
| 导出报 `ExportError`（而非裸 RuntimeError/OSError） | P2 起导出/verify 运行期失败统一 `ExportError`（`BUG-053` fixed；同时继承 `RuntimeError` 与 `DVisionixError`） | `except ExportError` 或 `except DVisionixError` 捕获；按错误 hint 查输出目录/ONNX/输出数量 | [13-export-deployment.md](13-export-deployment.md) §4.3 |
| `--format tensorrt` 抛 `NotImplementedError` | TensorRT 只有扩展点、无实现（`LIM-003`） | 先导出 ONNX，部署侧自行转换 | [unimplemented.md](../todo/unimplemented.md) |

### 4.7 测试 / CI

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `cuda`/`ddp` 用例大量 skip，CI 全绿但多卡路径没验过 | CI 是 CPU-only；GPU/DDP/AMP 在 CI 零覆盖（`TD-023`） | 涉及多卡/AMP 的改动必须在真机验证并注明环境 | [04-quality-gates.md](../architecture/04-quality-gates.md) §5 |
| `test_ddp_cpu.py` 在本机受限沙箱失败 | 两进程用例需要创建命名管道，受限沙箱禁止 | 换常规环境运行；不是代码回归 | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.3 |
| E2E 只跑合成数据，真实数据链路没被门禁覆盖 | `configs/examples/` 真实数据模板被 E2E 排除；真实数据验收用例在 CI 恒 skip（`TD-029`） | 真实数据改动手工跑 `check_dataset` + 1 epoch 冒烟并留记录 | [04-quality-gates.md](../architecture/04-quality-gates.md) §5 |
| 发布/打包可能未过测试 | v2.0.2 起 release `verify` job 已含发布前快测与 tag-版本一致性校验（`ADR-0014`）；GPU 路径仍无发布门禁（`TD-023`）；`publish-pypi` 触发条件存在误发风险（`BUG-063` open，暂缓） | 发布前仍建议人工跑全量测试与打包契约；发布操作前人工核对 tag/target | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.7 |
| 分层检查说没违规，但依赖明显越层 | `check_layering` 只扫 `models/` 等子树，`data/training/metrics/...` 不在约束内（`TD-024`） | 不把「检查通过」当分层正确的充分条件 | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.6 |
| 文档检查/清单漂移报错 | `python tools/check_docs.py` 校验链接/索引/ID/文档-实现口径（P2 起 `ema_last.pt` 规则反转为「声称无 rank0 守卫」才报错）；`gen_docs_inventory.py --check` 校验 `_inventory.md` 漂移 | 按报错修文档；改注册表/CLI/配置键后重生成 `_inventory.md`；`check_docs` 仍未实现 inventory→契约覆盖检查（`BUG-075` open） | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.5/§5 |
| 工具覆盖与仓库卫生缺口 | `benchmark` 零测试、`tools/` 不在覆盖率门禁（`BUG-073` open）；`.gitignore` 未覆盖 `<repo>/project/data`（`BUG-074` open）；`hparam_search` 默认 `work_root="runs"` 会写进仓库（`BUG-072` open） | 用 `--work-root` 显式指到库外；新增 tools 用例放 `tests/test_tools/`；不要依赖 `.gitignore` 保护 `project/data` | [04-quality-gates.md](../architecture/04-quality-gates.md) §5 |

### 4.8 升级提示：v2.0.2 / v2.1（P1）与 P2 修复后的行为变化

以下条目自对应批次起**已修复，不需要再按旧规避方式操作**（历史记录见 [bugs.md](../todo/bugs.md) 的 `fixed` 条目与 [CHANGELOG.md](../../CHANGELOG.md)）；**P2 18 条已随 v2.0.3 本地发布（原 v2.1 批次；2026-12-29）**，升级前按此表逐项迁移。

**v2.0.2 / v2.1 P1 批次**：

| 变化 | 原因（已修复） | 现在怎么用 |
|---|---|---|
| 检测/MaskFormer 多卡验证不再 `AttributeError: decode` | 任务在 `decode` / `needs_batch` 前自动 unwrap DDP/compile 包装（`BUG-001`） | 直接用 DDP 训练；无需单卡规避或手写 unwrap |
| DDP scheduler 不再各 rank LR 静默分叉 | 仅 rank0 `step()` + 广播 LR/scheduler 状态（`BUG-003`） | 无需手工对齐各 rank LR |
| `training.ema.enabled` + GPU + `--resume` 不再崩 | 影子随模型设备、`ema_last.pt` 恒为 CPU float（`BUG-004`） | 可直接续训；`ema_last.pt` 可跨设备加载 |
| 自定义/预设 dataset 的类级 `collate_fn` 生效 | `BaseDataset` 显式参数为 `None` 时回退到类级属性（`BUG-008`） | 构造可不传 `collate_fn`；`DataLoader` 侧仍要显式 `collate_fn=ds.collate_fn` |
| DDP 训练结束只有 rank0 写 `best.onnx` | 非 rank0 跳过导出，避免并发写坏文件（`BUG-010`） | 产物唯一；非 rank0 日志会记录跳过，属正常 |
| 配置子键拼错直接 `ConfigError` | `model`/`data`/`loss`/`metrics` 子键接入 schema 校验（`BUG-049`） | 按错误 hint 修键；`data` 段是封闭白名单 |
| `metrics:` / `loss:` 的 YAML list 与 dict 写法可用 | `tools/train.py` 不再 `dict(list)`，统一走 `normalize_metric_specs`/`LossComposer`（`BUG-030`） | 直接按 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5 写 |
| 续训 history 合并、`best_epoch` 为绝对 epoch；早停恢复在 DDP/compile 下生效 | checkpoint schema **v2** + 早停 unwrap/广播（`BUG-028`/`BUG-029`） | 旧 v1 checkpoint 可读（历史为空）；外部加载器按 `schema_version` 升级 |
| Mask2Former 多卡不再因未使用参数中断 | 全部 PixelDecoder 层参与前向（`BUG-024`），代价是 CPU 开销增加（`TD-037` 已接受） | 可默认 `find_unused_parameters=false`；历史 Mask2Former 结果不可比 |
| full 模式分割可走 CLI；letterbox 反变换正确 | `SegmentationPredictor` 按输出类型分派（`BUG-044`）；`PreprocessMeta` 带 `pad_left`/`pad_top`（`BUG-043`） | 见 [12-inference.md](12-inference.md) §4.5/§4.6 |
| 预设类别 id 连续；Swin/ViT/GRN/CircleLoss 语义变化 | `BUG-048`/`BUG-021`/`BUG-018`/`BUG-017`/`BUG-020` fixed | **历史权重/指标/标签映射不可比**：按新语义重训；Swin 旧本项目 checkpoint key 不兼容，CircleLoss 需显式 `scale` |

**P2 批次（原 v2.1 批次，已随 v2.0.3 本地发布；ADR-0015）——影响迁移/兼容的 breaking 与行为变化**：

| 变化 | 原因（已修复） | 现在怎么用 / 迁移 |
|---|---|---|
| **infer 输出路径**：递归目录改为镜像相对目录 | `BUG-047` | 下游按 `output/<相对目录>/<stem>.json` 取结果；同相对 stem 冲突提前 `ConfigError`；单文件/单层目录仍兼容旧布局（`TD-054`） |
| infer 阈值与 schema：读取 `task.*`、新增 CLI 阈值、`schema_version=1` | `BUG-047` | 阈值优先级 CLI > `task.*` > 默认；旧 Results JSON 兼容读取并告警；未知版本 `InferenceError` |
| `data.return_meta` 由静默忽略改为构建期 `ConfigError` | `BUG-050` | 删掉训练配置里的 `data.return_meta`；需要 `meta` 用编程式 Dataset API |
| `checkpoint.filename` / `save_every_n_epochs` / `max_epoch_checkpoints` 真正生效 | `BUG-050` | 若配置里已写这些键，现在会产出额外 checkpoint；`training.pretrained_backbone` 仍兼容但提示迁移到 `model.pretrained_backbone` |
| 合成检测 `data.max_boxes` 接线：默认 1，官方 det 合成配置 1→1..3 框 | `BUG-050` | 合成检测历史对比基线变化；需要单框写 `data.max_boxes: 1` |
| 合成数据写盘：rank0 生成 + 原子写 + 隐藏 ready/failed 标记 | `BUG-031` | DDP + 合成数据必须共享 `work_dir`；缓存目录多出 `.synthetic_ready_*`/`.synthetic_failed_*` 隐藏文件；单进程改为原子覆盖（不再跳过已有文件） |
| `image_size_check` 默认 `error`；`check_dataset` 尺寸不一致 exit 1 | `BUG-052`（v2 路径：`source.labelme.image_size_check`） | 存量尺寸错标数据先修标或显式 `warn`/`ignore`；`check_dataset` 始终审计并计错误 |
| `SplitResult` 增 `fingerprint`/`sample_count`（v1 历史；v2 已改为 `PartitionManifest`） | `BUG-051` / `ADR-0018` | 数据增删/改名/换序后重建切分；旧同数切分仅告警但无法确认下标，建议重建；det `stratify: class` 改按主类+框数分箱（历史 det 切分不同） |
| MaskFormer/Mask2Former `semantic_logits` 统一为概率图 | `BUG-027` | 值域 `[0,1]`、像素类和为 1；`pred_masks` 仍 logits；**历史 MaskFormer 语义训练/结果不可比**；下游不要再次 sigmoid/softmax（键名仍叫 logits，`TD-053`） |
| Panoptic 严格 `IoU > 0.5` + COCO 宏平均 SQ | `BUG-038` | 边界 IoU=0.5 计 FP/FN；TP=0 类计入 SQ 分母；**历史 PQ/SQ/RQ 不可比** |
| MaskAP 内存/耗时优化 | `BUG-039` | 数值不变；内部不再保存全分辨率 `"mask"`（消费私有属性需迁移）；性能基准未入 CI（`TD-045`） |
| torchmetrics 后端 `-1` 哨兵 → `0.0` + 告警 | `BUG-040` | 空预测/无 GT 不再返回负值；历史 torchmetrics 指标/日志不可比 |
| 多标签专用指标 + 默认 `val_ml_*`；拒绝单标签指标 | `BUG-041` | 不再报无默认指标；内置单标签指标构建期 `ConfigError`；monitor 改 `val_ml_*`；历史多标签指标不可比 |
| 自定义 `data.mean/std` 真正影响训练/导出/推理 | `BUG-045` | 旧自定义 mean/std 实验结论不可比；未配置仍 ImageNet；旧 checkpoint 不记录归一化，隔离加载需显式提供（`TD-046`） |
| `verify(num_samples<1)` 抛 `ValueError`；`output_path_map` 用最终输出名 | `BUG-046` | 按最终输出名读 `output_path_map`/metadata（默认名不变）；API 校验样本数 ≥1 |
| `one_cycle` 改 optimizer step 级；plateau 缺 monitor 构建期 `ConfigError`；非 plateau 忽略 monitor；compile 运行期回退 | `BUG-035` | `one_cycle` 总步数用 `total_steps` 或 `epochs × steps_per_epoch`，resume 保持同 `num_epochs`（`TD-044`）；`linear_warmup` 不能嵌套 plateau/one_cycle；历史 `one_cycle`/compile 曲线不可比 |
| DDP `drop_last=True`：每 epoch 丢尾样本、val 基于保留子集 | `BUG-032` | 非整除数据集每 epoch 丢 `N % world_size` 个样本；val 覆盖变小、指标按实际样本加权；历史多卡曲线不可比（`TD-051`） |
| RNG 按 `(seed, epoch, rank)` 派生；`persistent_workers` 禁用 | `BUG-033` | `seed` 非空时续训可逐位复现；`persistent_workers` 会被禁用并告警；旧 seeded 轨迹不再逐位复现（`TD-043`）；`seed: null` 仍不承诺 |
| EMA 按 optimizer step 更新（累积窗口不更新） | `BUG-034` | 累积>1 的 EMA 窗口改变（不再 `decay^accum`）；accum=1 数值不变；历史梯度累积 EMA 轨迹不可比 |
| `ema_last.pt` 仅 rank0 原子写盘 + 末尾 barrier | `BUG-055` | 非 rank0 多一条 info 跳过日志；失败保留旧产物；DDP 产物键仍带 `module.` 前缀；单进程不变 |
| 训练入口/评估异常：`RegistryError`/`ExportError` 统一领域异常 | `BUG-053` | registry 未命中/重复/非法构建 → `RegistryError`（含可用名与拼写建议）；导出/verify 运行期失败 → `ExportError`（兼容 `except RuntimeError`）；都可 `except DVisionixError`；CLI 统一捕获仍不完整（`TD-049`） |
| `semantic_logits` 键名与 `data.return_meta` 等历史写法 | `BUG-027`/`BUG-050` | 旧文档写法一律以当前契约/指南为准；`data.return_meta` 报错、`semantic_logits` 是概率图 |

## 5. 输出与产物（求助时提供什么）

提 issue / 找人排查时附上以下材料，能显著加快定位：

- 命令原文与退出码；`config.resolved.yaml`（**不要**只给原始 YAML）；
- 完整 traceback 的最后 5–10 行；
- `<work_dir>/logs/` 下最近一次训练的日志与 `events.jsonl`；
- `history.csv` 表头（判断 monitor 键是否存在）；
- 环境事实：`python -V`、`torch.__version__`、`torch.cuda.is_available()`、`nvidia-smi`（多卡问题必附）；
- 数据问题的样例：`tools/check_dataset.py --spec <spec> --split-preview` 的输出。

## 6. 已知限制与待修清单入口

- **明确的能力边界**（未实现/只做一半，非算错）：[unimplemented.md](../todo/unimplemented.md)（`LIM-*`）。
- **当前代码里仍然存在的缺陷**（会算错/会崩）：[bugs.md](../todo/bugs.md)（`BUG-*`）。
  - **状态（2026-12-15）**：`BUG-001`…`BUG-055` 共 55 条全部 `fixed`（P0 10 + P1 27 随 v2.0.2 发布；P2 18 条当时为 v2.1 批次已入库未发版（后续已随 v2.0.3 本地发布），行为变更见 §4.8）。
  - **新登记 open（27 条，暂缓修复）**：`BUG-056`…`BUG-063`（P1 8 条）+ `BUG-064`…`BUG-082`（P2 19 条），全部 `open`、待排期。与日常使用最相关的：`BUG-056`（LinearEval DDP）、`BUG-057`（EMA 跨模式/DDP validate）、`BUG-058`（YOLOv10 空 GT）、`BUG-059`（分割 `spec.ignore_index` 仅数据侧）、`BUG-060`（YOLOv9 默认 `aux_strides`）、`BUG-061`（`pred_score` 校验）、`BUG-062`/`BUG-069`（`ema`/`task` 未知键不校验）、`BUG-064`（DDP 验证整批 gather）、`BUG-065`（DetectionPredictor 包装）、`BUG-066`/`BUG-067`（DINO topk/ATSS）、`BUG-068`（FocalLoss alpha）、`BUG-070`（空 loader）、`BUG-071`（ADE20K 布局）、`BUG-072`（hparam 写仓库）、`BUG-075`（inventory 覆盖）、`BUG-076`…`BUG-078`（真实数据治理/审计）、`BUG-079`…`BUG-082`（文档/CI）。完整触发条件、证据与规避见 [bugs.md](../todo/bugs.md) §5。
  - **真实数据结论**：v2.1 baseline 与治理配置（`group_by`/`pred_score_min`/`exclude_background` 默认固化）已暂缓；当前**不能宣称 baseline 可信**，审计结论与数字见 [real-data-audit.md](../todo/real-data-audit.md)。
- **结构性债务/门禁缺口**：[tech-debt.md](../todo/tech-debt.md)（`TD-*`）。
- **当前状态数字**（版本、测试基线、覆盖率、环境事实）：[status.md](../todo/status.md) —— 本页与其它文档不复制数字。

再次强调一句话原则：**先查 [status.md](../todo/status.md) 与 [bugs.md](../todo/bugs.md)，再改配置/代码**。

## 7. 相关文档

- [14-metrics-and-logging.md](14-metrics-and-logging.md)：指标口径、epoch 键名、日志与产物语义
- [01-installation.md](01-installation.md)、[02-quickstart.md](02-quickstart.md)：环境安装与最小可运行链路
- [03-configuration.md](03-configuration.md)、[04-datasets.md](04-datasets.md)：配置系统与 DVX 数据
- [05-training.md](05-training.md)、[12-inference.md](12-inference.md)、[13-export-deployment.md](13-export-deployment.md)：训练/推理/导出全流程
- [09-tools-cli.md](../contracts/09-tools-cli.md)：各 CLI 参数、退出码与错误契约
- [04-quality-gates.md](../architecture/04-quality-gates.md)：测试分层、CI 与门禁事实
- [AGENTS.md](../../AGENTS.md)：agent 入口与常用命令（人类可跳过）
