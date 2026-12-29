# 产物契约（artifact-contract）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 修改 workdir 布局、`history.csv`/`best_metrics.csv`/`events.jsonl` 字段、TB tag、`ema_last.pt`/`best.onnx`/sidecar、checkpoint 文件名或 `--trusted` 语义时必须同步本页
> 相关: `DR-ART-01`–`DR-ART-08`、`ADR-0008`、`ADR-0012`、`ADR-0013`、`ADR-0015`、`BUG-028`/`045`/`050`/`055`（fixed）、`BUG-076`/`077`/`078`（open，数据治理）、`TD-051`、[docs/todo/status.md](../todo/status.md)

训练产物是实验可复现与部署的唯一证据：格式变化会让下游脚本（`hparam_search`、看板、ORT 校验）静默读错。本页规定每个产物的路径、字段、写者与读取语义；`DR-ART-02/03` 在 P1 批次补齐 resume 历史合并与绝对 `best_epoch`（`BUG-028` fixed@b4a046f，`ADR-0013`）。**P2 批次（`ADR-0015`，已随 v2.0.3 本地发布）后**：`DR-ART-06` 的 `ema_last.pt` 仅 rank0 原子写盘已生效（`BUG-055` fixed@bd419ec）；`DR-ART-07` 的 sidecar `preprocess` 与训练实际归一化同源（`BUG-045` fixed@61fc886）；`DR-ART-08` 的 `checkpoint.*` 三键已接线（`BUG-050` fixed@880426a）、`rng_state` 增 `per_rank` 嵌套（schema 仍 v2，`BUG-033` fixed@d70d008）；推理产物（`Results` JSON）追加 `schema_version=1` 且目录输入镜像相对目录（`BUG-047` fixed@bea8bc3，见 §1.3）。

## 1. 规则总表

### 1.1 `work_dir` 标准布局（`DR-ART-01` 的实体）

```
<work_dir>/                                  # 默认 ~/dvisionix_runs/<exp>/<ts>-<hash8>，见 DR-TRAIN-09
├── config.resolved.yaml                     # 最终生效配置（DR-CFG-07）
├── logs/
│   └── dvisionix.trainer_<ts>.log           # console+file 结构化日志（logger.py:68-80）
│   └── events.jsonl                         # JSONL 事件流（TrainingLogger:40）
├── tb/                                      # TensorBoard（可选依赖，缺失时 no-op）
├── checkpoints/
│   ├── best.pt                              # monitor 改善时保存；完整 Trainer checkpoint
│   └── last.pt                              # 每 epoch 保存；resume auto 的默认目标
├── history.csv                              # 每 epoch 一行（无 epoch 列，行序即 epoch；resume 后为前+后全部行）
├── best_metrics.csv                         # 单行：绝对 best_epoch + 该 epoch 全部指标
├── ema_last.pt                              # 仅 training.ema.save_final=true；纯 CPU float state_dict；仅 rank0 原子写
├── best.onnx / best.onnx.json               # 仅 training.export_best_onnx=true；sidecar 元数据；仅 rank0 写
├── checkpoints/<filename>                   # 若配置 checkpoint.filename（模板）/save_every_n_epochs/max_epoch_checkpoints
└── .cache/synthetic/                        # 合成数据缓存（仅合成数据源；PNG + hidden ready/failed 标记，仅 rank0 生成）
```

除 `config.resolved.yaml` 与 `logs/`、`tb/` 外，其余产物都由具体开关/回调决定是否出现；**读取方必须容忍缺失**（例如 `best_metrics.csv` 在 monitor 键不存在时不产出）。

**产物开关速查**（「为什么我的 work_dir 没有 X」先查这张表）：

| 产物 | 出现条件 | 缺失时的正常原因 |
|---|---|---|
| `checkpoints/best.pt` | monitor 键存在且至少改善一次 | val_loader 为 None / monitor 拼错 / 未配置 checkpoint 目录 |
| `checkpoints/last.pt` | `save_last=true`（默认） | 关闭了 save_last |
| `best_metrics.csv` | history 非空且能按 monitor 选出 best | 无 history（未训练/无 val） |
| `ema_last.pt` | `training.ema.enabled=true` 且 `save_final=true`（仅 rank0 写；DDP 非 rank0 记 info 跳过） | 默认关闭；DDP 下仅 rank0 产出 |
| `best.onnx`(+`.json`) | `training.export_best_onnx=true` 且存在 best.pt（仅 rank0 导出） | 默认关闭；模型不可 trace 时只告警 |
| `checkpoints/<filename>` / `epoch=N.pt` | 配置 `checkpoint.filename` / `save_every_n_epochs`（`max_epoch_checkpoints` 控制保留） | 默认 `None` 时只有 `best.pt`/`last.pt` |
| `.cache/synthetic/` | 合成数据源（`data.dataset` 为 synthetic/未指定为 dvx 时的合成） | 非合成数据源无此目录；DDP 仅 rank0 生成，非 rank0 等待 ready 标记 |
| `tb/` 有内容 | 安装 `tensorboard` 且有 epoch 日志 | 未安装时目录存在但无事件 |

### 1.3 非训练产物：推理 / 导出（与 `07-inference.md`、`08-export.md` 交叉）

| 产物 | 路径/字段契约 | 现状 |
|---|---|---|
| 推理 `Results` JSON | `tools/infer.py` 每图写 `<输出路径>.json`，字段见 `07-inference.md` `C-INF-04`；**追加 `schema_version=1`**（`RESULTS_SCHEMA_VERSION`；旧无版本 JSON 经 `Results.load` 兼容读取并 `DeprecationWarning`，未知/非法版本 `InferenceError`） | `BUG-047` fixed@bea8bc3；下游按 `schema_version` 判断字段版本 |
| 推理输出目录 | 目录输入镜像输入相对目录：`<output>/<相对目录>/<stem>.json`（`--save-vis` 同镜像 `_stem_vis.jpg`）；单文件/单层目录保持 `<output>/<stem>.json`；同相对目录同 stem 不同扩展名写盘前 `ConfigError` | `BUG-047` fixed@bea8bc3；**下游按旧平铺路径读取需迁移** |
| 导出 sidecar | `<output>.json`，`ExportResult` 字段；`preprocess`/metadata `normalize_*` 与训练归一化同源；`output_path_map` 键=最终 `output_names`；**无 `schema_version` 字段** | `BUG-045`/`046` fixed；`BUG-053` 后 `save`/`load` 失败抛 `ExportError` |
| 训练产物 manifest | **当前不存在统一 manifest/索引文件**：产物清单由 §1.1 布局与开关表维护；`hparam_search` 的 `search_results.csv` 只汇总搜索 trial；`docs/contracts/_inventory.md` 是文档侧 API 清单，不是产物清单 | 未实现（新增需同步 `DR-ART-01`、`09-tools-cli.md` 与本页） |

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-ART-01` | `work_dir` 布局固定（上表）；所有产物路径可预测 | 下游脚本/看板按固定路径读取 | `trainer.py:392-394,1177,1155`；`training/builder.py:19-31`；`tools/train.py:309-311,358` | `tests/test_training/test_reliability_fixes.py`、E2E 门禁 | 生效 |
| `DR-ART-02` | `history.csv`：无 `epoch` 列、行序即 epoch（0-based；resume 后为「前 + 后」全部行、按绝对 epoch 递增）、列=全部 epoch 键的并集、仅 rank0 写；DDP 下 `val_loss` 等**验证标量**为全局按样本加权值（`DR-TRAIN-13`；`BUG-032` 后按 drop_last 覆盖样本数加权，`train_*` 仍为各 rank 本地分片 `TD-034`）；resume 历史来自 checkpoint v2 的 `history`/`history_epochs` | 列是稀疏的，故必须 union；加 epoch 列会让下游按列位置解析错；多卡验证口径必须全局；resume 覆盖历史会让产物不可追溯（`BUG-028`） | `trainer.py:361-391,1744-1810`（`_write_history_csv` 列 union/rank0 守卫）、`:1378-1462` 邻域（v2 history 恢复） | `tests/test_training/test_reliability_fixes.py`、`tests/test_training/test_ddp_correctness.py`、`tests/test_training/test_resume_history.py`、`tests/test_training/test_ddp_cpu.py`、`tests/test_training/test_ddp_sampler.py` | 生效（`BUG-028` fixed@b4a046f；`BUG-032` fixed@924e940） |
| `DR-ART-03` | `best_metrics.csv`：单行（表头+1 行），`best_epoch` 为**绝对 epoch**（history 行对应的真实 epoch，resume 后不再退化为相对下标），best 由 `ModelCheckpoint.monitor/mode` 决定；无可用 monitor 不产出 | 与 best.pt 的选择口径必须一致；相对下标在 resume 后不可追溯 | `trainer.py:1719-1771`；`callbacks/checkpoint.py:42-50` | `tests/test_training/test_v017_p3.py`、`tests/test_training/test_resume_history.py` | 生效（`BUG-028` fixed@b4a046f） |
| `DR-ART-04` | `events.jsonl`：每行一个 JSON；`metrics` 事件含 `event/step/mode/metrics`（float 保留 8 位）；`train_end` 事件含 `epochs/global_step` | 机器可读事件流是唯一不依赖 CSV 的消费入口 | `utils/logging/training.py:40,66-97,113-123`；`trainer.py:665-668` | 人工 + JSONL 解析脚本 | 生效 |
| `DR-ART-05` | TensorBoard tag 固定为 `<mode>/<metric>`，即 `epoch/<metric>`；step=当前 epoch；TB 是可选依赖（缺失时 no-op） | tag 名变化会让看板/对比脚本断链 | `utils/logging/training.py:94-96`；`trainer.py:653-654`；`utils/logging/tensorboard.py:25-31` | `tests/test_utils`（如覆盖） | 生效 |
| `DR-ART-06` | `ema_last.pt`：纯 float `state_dict`（无元信息，**恒为 CPU**、与训练设备无关），`training.ema.save_final=true` 时写 `work_dir/ema_last.pt`；**仅 rank0 写盘**（非 rank0 记 info 跳过；无 `Trainer._is_rank0` 的替身回退 `torch.distributed`/单进程 True）、**原子写**（临时文件 + `os.replace`，失败保留旧产物）、DDP 写后 barrier；DDP 产物键仍带 `module.` 前缀（既有行为） | 纯权重才能被安全模式/`load_backbone` 直接加载；设备无关产物可跨机器复用；多 rank 并发写会损坏文件 | `callbacks/ema.py:162-252`（`_is_rank0`/`_sync_ranks`/`_write_state_dict_atomic`/`on_train_end`）；`training/builder.py:46-60` | `tests/test_training/test_ema_last_rank0.py`（非 rank0 跳过、rank0 完整 CPU float、原子写保留旧产物、单进程可加载、CPU gloo 2 rank 仅 rank0 写）、`tests/test_training/test_ema_contract.py` | **生效**（设备语义 `BUG-004` fixed@3ffe6cc；rank0 守卫/原子写 `BUG-055` fixed@bd419ec） |
| `DR-ART-07` | `best.onnx` + `best.onnx.json` sidecar：sidecar 含 `path/format/input_names/input_shapes/output_names/opset/dynamic_axes/preprocess/parity_max_abs_diff/extra`；**DDP 下只能 rank0 导出**（`BUG-010` fixed@5c3b316）；`preprocess`/metadata `normalize_*` 必须等于训练实际归一化（`data.mean/std` → `resolve_normalization` → 任务预设 → `resolve_preprocess_spec_from_config`，`BUG-045` fixed@61fc886）；`output_path_map` 键=最终 `output_names`（`BUG-046` fixed@61e00df）；sidecar 读写/结构失败抛 `ExportError`（`BUG-053`） | sidecar 是部署端预处理的唯一来源；多 rank 并发写会损坏文件 | `tools/train.py:778-830`（`export_best_onnx` + rank0 守卫）、`:752-775`（`_is_rank0_process`）；`export/base.py:44-205`；`tools/export.py:143-190,268-280`；`inference/preprocess.py:125-173`；`data/transforms/normalization.py:63-89` | `tests/test_export/test_export_base.py`、`tests/test_export/test_export_best_onnx_ddp.py`、`tests/test_export/test_sidecar_preprocess_consistency.py`、`tests/test_export/test_export_errors.py` | **生效**（`BUG-010` fixed@5c3b316、`BUG-045` fixed@61fc886、`BUG-046` fixed@61e00df、`BUG-053` fixed@b3264c2） |
| `DR-ART-08` | `checkpoints/best.pt` 与 `last.pt` 为完整 Trainer checkpoint（**schema v2**：含 `history`/`history_epochs`、`rng_state.per_rank`，见 `C-TRAIN-07`）；文件名模板/按 epoch 存档/保留上限由 `ModelCheckpoint` 构造参数控制且 `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 已由配置接线（`BUG-050` fixed@880426a）；`--trusted` 决定 `torch.load(weights_only=...)` | 完整 checkpoint 含非张量状态，安全模式加载必然失败；命名约定影响续训定位；v1/v2 结构差异需按 `schema_version` 识别；RNG 需按 rank 持久化 | `callbacks/checkpoint.py:16-74`；`training/builder.py:19-38`；`trainer.py:1521-1615,1616-1730`；`tools/infer.py:56-63`；`tools/export.py:80-84` | `tests/test_training/test_checkpoint_contract.py`、`tests/test_training/test_resume_history.py`、`tests/test_training/test_resume_rng.py`、`tests/test_config/test_config_key_wiring.py` | 生效（`BUG-028`/`033`/`050` fixed） |

## 2. 规则详情

### DR-ART-01 work_dir 标准布局

| 字段 | 内容 |
|---|---|
| 规则 | 一次训练的全部产物必须落在同一个 `work_dir` 下，子路径固定为 §1.1；`work_dir` 由 `--work-dir`/`work_dir`/`DVISIONIX_WORK_DIR` 解析（`DR-CFG-06`），不得写到仓库内。读取方（`hparam_search`、看板、运维脚本）只依赖相对路径约定。 |
| 原因 | 路径漂移会让下游脚本「找不到产物」；历史脚本曾在 `work/` 与 `work/<exp>/<run>` 两层之间混用（`tests/test_training/test_reliability_fixes.py:20,313-332` 就是为该修复写的回归）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:392-394`（logs/tb 初始化）、`:1177`（history.csv）、`:1155`（best_metrics.csv）；`training/builder.py:19-31`（`checkpoints/` 目录）；`tools/train.py:358`（config.resolved）、`:309-311`（best.onnx + sidecar）；`callbacks/ema.py:121`（ema_last.pt）。消费：`tools/hparam_search.py`（从嵌套 run 目录读 history）、`tests/test_e2e_configs.py`（断言产物存在）。 |
| 检查方式 | `tests/test_training/test_reliability_fixes.py:313-335`（嵌套 run 目录读取）；E2E 门禁断言 `history.csv`/`config.resolved.yaml`。 |
| 违反后果 | 下游读不到产物或读错实验；产物散落无法清理。 |
| 关联 | `DR-CFG-06`、`DR-TRAIN-09`、`DR-ART-02/03/08`。 |

### DR-ART-02 history.csv（无 epoch 列、行序即 epoch、列 union、rank0）

| 字段 | 内容 |
|---|---|
| 规则 | `history.csv` 每 epoch 一行，**行序就是 epoch 顺序**（0-based 起；resume 后为「前 + 后」全部行、按绝对 epoch 递增，不得覆盖旧行，`BUG-028` fixed@b4a046f）；列 = 所有 epoch 日志键的并集（缺失写空串，因此不同 epoch 列集不一致时仍能写出）；**不得**写入 `epoch` 列；只有 rank0 写。DDP 下 `val_loss` 等**验证标量**是 `_gather_scalar_stats` 按样本数加权聚合后的**全局值**（`DR-TRAIN-13`），因此历史里的 `val_loss` 是全局口径；`train_*` 仍为各 rank 本地分片（`TD-034`）。 |
| 原因 | 不同 epoch 的指标键可能不同（如 `per_class` 展开、scheduler monitor 变化），固定列会丢信息；`epoch` 列与行序冗余且会与 resume 后的起点冲突；非 rank0 的历史是全 0 假指标；checkpoint 不持久化历史会让 resume 后只写续训段、`best_epoch` 变成相对下标（`BUG-028`）。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:1313-1335`（`_write_history_csv`：列 union、rank0 守卫）、`:1009-1063`（v2 checkpoint 的 history/history_epochs 恢复）、`:1065-1110`（保存 `history`/`history_epochs`）；数据来源 `fit()` 的每 epoch `self.history.append(epoch_logs)`。消费：`tools/hparam_search.py`（按列名读指标）、`docs/guides/02-quickstart.md` 的示例。 |
| 检查方式 | `tests/test_training/test_reliability_fixes.py`（per-class/list 指标能写入且不破坏 CSV）、`tests/test_training/test_ddp_correctness.py`（rank≠0 不写）、`tests/test_training/test_resume_history.py`（`history.csv` 行数=前+后）；E2E 门禁断言文件存在。 |
| 违反后果 | 下游按 `epoch` 列/列位置解析错；resume 后历史被覆盖或 best_epoch 变成相对下标（`BUG-028` fixed@b4a046f）。 |
| 关联 | `DR-TRAIN-01/02/10`、`DR-ART-03`；`BUG-028`（fixed）、`ADR-0013`。 |

### DR-ART-03 best_metrics.csv（单行、best_epoch 依赖 monitor）

| 字段 | 内容 |
|---|---|
| 规则 | `best_metrics.csv` 固定「表头 + 1 行」：`best_epoch` 列是 history 中 best 行对应的**绝对 epoch**（`BUG-028` fixed@b4a046f；resume 后不再退化为相对下标），其余列是该 epoch 的指标（缺失写空串）；best 由 `ModelCheckpoint` 的 `monitor`/`mode` 在 `history` 上选出；`monitor` 不存在或无 history 时**不产出文件**（不得写全空行）。 |
| 原因 | 该文件回答「best.pt 对应哪次评估结果」；若与 checkpoint 的选择逻辑不同源，会出现「best.pt 与 best_metrics 行不匹配」。 |
| 代码位置 | 实现：`dvisionix/training/trainer.py:1284-1311`（`_write_best_metrics_csv`：写 `_history_epoch(idx)` 绝对 epoch）、`:1259-1283`（`_best_metrics`：从 `ModelCheckpoint.monitor/mode` 选最优）、`:1021-1026`（`_history_epoch`）；选择源 `callbacks/checkpoint.py:42-50`。消费：人工查看/看板。 |
| 检查方式 | `tests/test_training/test_v017_p3.py`（best_metrics 产物）、`tests/test_training/test_resume_history.py`（resume 后 `best_epoch` 为绝对 epoch）；monitor 缺失专项用例仍缺。 |
| 违反后果 | 报告用错 epoch；resume 后 `best_epoch` 语义变成相对下标（`BUG-028` fixed@b4a046f）。 |
| 关联 | `DR-TRAIN-03/04/10`、`DR-ART-02`、`DR-ART-08`；`BUG-028`（fixed）、`ADR-0013`。 |

### DR-ART-04 events.jsonl 事件与字段

| 字段 | 内容 |
|---|---|
| 规则 | `events.jsonl` 每行一个合法 JSON 对象，追加写；`metrics` 事件字段固定为 `event="metrics"` + `step` + `mode` + `metrics`（每个值为 round 到 8 位小数的 float）；训练结束写 `train_end` 事件（`event` + `epochs` + `global_step`）；其它事件用 `log_event(event, **fields)`，字段原样透传。 |
| 原因 | 机器可读事件流是 hparam/看板不依赖 CSV 的稳定入口；字段名/精度变化会破坏消费脚本。 |
| 代码位置 | 实现：`dvisionix/utils/logging/training.py:40`（路径）、`:66-97`（`log_metrics` 的 JSONL 写入 `:84-92`）、`:113-123`（`log_event`/`_write_jsonl`）；调用点 `trainer.py:653-654`（epoch 末 metrics，仅 rank0）、`:665-668`（train_end，仅 rank0）。 |
| 检查方式 | 人工解析 JSONL；`tests/test_utils` 覆盖日志器基础行为（无 JSONL 字段级门禁）。 |
| 违反后果 | 消费脚本解析失败；指标记录与 CSV 不一致；非 JSON 行污染文件。 |
| 关联 | `DR-ART-02/05`、`DR-TRAIN-01`。 |

### DR-ART-05 TB tag=`epoch/<metric>`

| 字段 | 内容 |
|---|---|
| 规则 | TensorBoard 标量 tag 必须是 `<mode>/<metric>`，epoch 级调用为 `epoch/<metric>`（如 `epoch/val_loss`、`epoch/train_accuracy`）；`step` 传当前 epoch；TensorBoard 目录为 `work_dir/tb`；`tensorboard` 未安装时写入自动降级为 no-op，不得让训练崩溃。 |
| 原因 | tag 名是看板与对比脚本的契约；step 用 epoch 才能与 `history.csv` 行序对齐。 |
| 代码位置 | 实现：`dvisionix/utils/logging/training.py:94-96`（`add_scalar(f"{mode}/{k}", float(v), step)`）、`:66-80`（`log_metrics`）；调用 `trainer.py:653-654`（`log_metrics(self.current_epoch, "epoch", epoch_logs, console=False)`）；TB 目录 `trainer.py:393`；可选依赖降级 `utils/logging/tensorboard.py:9-16,25-31,68-76`。 |
| 检查方式 | 人工「训练后用 tensorboard 查看」；无 tag 名门禁。 |
| 违反后果 | 看板曲线缺失/分叉；缺少 tensorboard 时训练崩。 |
| 关联 | `DR-ART-02/04`、`DR-TRAIN-01`。 |

### DR-ART-06 ema_last.pt（CPU float；仅 rank0 原子写盘 + barrier）

| 字段 | 内容 |
|---|---|
| 规则 | `ema_last.pt` 必须写 `work_dir/ema_last.pt`，内容为 EMA 影子的**纯 float state_dict**（键=模型权重键，值=float 张量，无 `decay` 等元信息），且**导出前统一 `.float().cpu()`、恒为 CPU 张量**（与训练设备无关），便于安全模式 `load_backbone`/推理直接加载；`training.ema.save_final=true` 时才写。**仅 rank0 写盘**：非 rank0 记录 info 后跳过（不碰文件）；`_is_rank0` 优先复用 `Trainer._is_rank0`，无该属性的测试替身/自定义 trainer 回退 `torch.distributed`（未初始化=单进程=True）；**原子写**（`.ema_last.pt.tmp<pid>` + `os.replace`，失败保留旧产物）；DDP 下写盘/跳过后做一次 `dist.barrier()`（写盘异常也进入 barrier）；DDP 产物键仍带 `module.` 前缀（既有行为）。 |
| 原因 | 纯权重 + 设备无关才能被 `weights_only=True` 安全加载并跨机器复用；DDP 多 rank 并发写同一文件会截断/交错损坏（`BUG-055`）；原子写避免失败时留下半成品覆盖旧产物。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/ema.py:162-179`（`_is_rank0`：优先 `Trainer._is_rank0`，回退 `torch.distributed`，默认 True）、`:182-199`（`_sync_ranks` barrier，仅 `is_distributed` 且进程组已初始化）、`:201-218`（`_write_state_dict_atomic`：临时文件 + `os.replace`）、`:220-252`（`on_train_end`：仅 rank0 写盘、非 rank0 info 跳过、末尾 barrier，`finally` 保证异常也 barrier）；开关装配 `training/builder.py:46-60`（`save_final` 默认 False）。消费：`docs/guides/12-inference.md`（作为纯权重示例）、`load_backbone`（`training/checkpoint.py:35-84`）。 |
| 检查方式 | `tests/test_training/test_ema_last_rank0.py`（`test_non_rank0_skips_write_and_logs`、`test_rank0_writes_complete_cpu_float_state_dict`、`test_atomic_write_preserves_previous_artifact_on_failure`、`test_single_process_trainer_writes_loadable_ema_last`、`test_ddp_only_rank0_writes_ema_last_and_file_is_loadable`）；`tests/test_training/test_ema_contract.py`（影子/更新/resume/设备、`test_save_final_exports_cpu_tensors`）；2 卡 NCCL 真机验证记录见 [status.md](../todo/status.md)。 |
| 违反后果 | DDP 多 rank 竞争写损坏文件（`BUG-055` fixed@bd419ec 前）；设备相关崩溃已修（`BUG-004` fixed@3ffe6cc）。**仍 open**：跨模式 resume 后影子键前缀不匹配 → 影子停更；DDP `validate(raw_model)` 不换入 EMA（`BUG-057`，不改变 `ema_last.pt` 的 rank0/CPU/原子写约束）。 |
| 关联 | `DR-TRAIN-01/05`、`DR-ART-08`；`BUG-055`（fixed@bd419ec）、`BUG-004`（fixed）、`BUG-057`（open）、`ADR-0012`、`ADR-0015`。 |

### DR-ART-07 best.onnx + sidecar（rank0 导出；sidecar preprocess 与训练同源）

| 字段 | 内容 |
|---|---|
| 规则 | 开启 `training.export_best_onnx` 时，训练结束后把 `checkpoints/best.pt` 导出为 `work_dir/best.onnx` 并落盘 `best.onnx.json` sidecar；sidecar 必须含 `path/format/input_names/input_shapes/output_names/opset/dynamic_axes/preprocess/parity_max_abs_diff/extra`，其中 `preprocess.mean/std/scale` 必须与**训练实际使用的归一化**一致——`data.mean/std` 经 `resolve_normalization`（`None` 回退 ImageNet；非法 `ConfigError`）→ 内置 Task `build_transforms(train=False, mean=, std=)` → `resolve_preprocess_spec_from_config` → `PreprocessSpec.from_pipeline`，导出 sidecar/metadata `normalize_*` 与推理 `PreprocessPipeline(spec)` 共用同一结果（`BUG-045` fixed@61fc886）；`output_path_map` 键=最终 `output_names`（`BUG-046` fixed@61e00df）；sidecar 读写/结构失败抛 `ExportError`（`BUG-053` fixed@b3264c2）；**DDP 下只能 rank0 执行导出**（`BUG-010` fixed@5c3b316）。 |
| 原因 | sidecar 是部署端“如何预处理”的唯一依据，错了会导致线上精度与验证不符；多 rank 同写同一 ONNX/sidecar 会损坏文件；旧实现 sidecar 读 `data.mean/std` 而训练实际用 ImageNet 默认值，导致自定义归一化时训练/部署不一致（`BUG-045`）。 |
| 代码位置 | 实现：`tools/train.py:752-775`（`_is_rank0_process`：进程组 + torchrun `RANK`/`WORLD_SIZE` 回退，非 DDP/单进程恒 True）、`:778-830`（`export_best_onnx`：rank0 守卫 + best-effort 降级）、`:906-912` 邻域（训练结束仅在 rank0 触发导出）；`data/transforms/normalization.py:63-89`（`resolve_normalization`）；`training/tasks/*.py` 的 `build_transforms(..., mean=, std=)`；`inference/preprocess.py:125-173`（`resolve_preprocess_spec_from_config`）；`tools/export.py:143-190,268-280`（`resolve_export_spec` 把同一 `preprocess`/`normalize` 交给 exporter）；sidecar schema `export/base.py:44-205`；metadata 写入 `export/onnx_exporter.py:338-346`。 |
| 检查方式 | `tests/test_export/test_export_base.py`、`test_onnx_contract.py`（sidecar 字段/加载/verify）；`tests/test_export/test_export_best_onnx_ddp.py`（单测 + CPU gloo 2 进程：非 rank0 不写、单进程不变、仅 rank0 产出 ONNX/sidecar）；`tests/test_export/test_sidecar_preprocess_consistency.py`（自定义 `data.mean/std` 下 task transforms / sidecar / 推理 pipeline 一致）；`tests/test_export/test_verify_and_output_names.py`（`output_path_map` 最终名）；`tests/test_export/test_export_errors.py`。 |
| 违反后果 | DDP 多 rank 并发写损坏 `best.onnx`/sidecar（`BUG-010` fixed@5c3b316 前）；部署预处理与训练不一致导致精度掉点（`BUG-045` fixed@61fc886 前）；自定义 `output_names` 时 `output_path_map` 与图输出名错位（`BUG-046` fixed@61e00df 前）；旧 checkpoint/配置未记录归一化时回退 ImageNet（`TD-046`）。 |
| 关联 | `DR-BOX-08`、`DR-TRAIN-01`、`DR-ART-01`；`BUG-010`/`045`/`046`/`053`（fixed）、`TD-046`、`ADR-0012`、`ADR-0015`。 |

### DR-ART-08 checkpoints best/last/filename/RNG/`--trusted` 语义。

| 字段 | 内容 |
|---|---|
| 规则 | `checkpoints/best.pt` 在 monitor 改善时保存、`last.pt` 每 epoch 保存，两者都是完整 Trainer checkpoint（schema **v2** 含 `history`/`history_epochs`，见 `DR-TRAIN-10`；旧 v1 可读但历史置空）；`rng_state` 为 `per_rank` 嵌套（schema 仍 v2，旧扁平格式兼容）；文件名模板、按 epoch 存档、保留上限是 `ModelCheckpoint` 的**构造参数**（`filename`/`save_every_n_epochs`/`max_epoch_checkpoints`），且配置键 `checkpoint.filename`/`save_every_n_epochs`/`max_epoch_checkpoints` 已由 `build_callbacks` 全部接线（`BUG-050` fixed@880426a；默认 `None` 行为不变）；读取完整 checkpoint 默认必须显式 `--trusted`（`weights_only=False`），纯权重（如 `ema_last.pt`）可直接安全加载；`tools/export.py` 加载失败抛 `CheckpointError`（`BUG-053` 邻域）。 |
| 原因 | `best.pt`/`last.pt` 是 resume 与推理的入口；安全开关是为了防止「来源不明 checkpoint = 执行任意 pickle 代码」；文件名模板未接线但用户以为可用会造成静默无效（`BUG-050`）；跨模式/多卡 resume 需要逐 rank RNG 与未包装权重键（`BUG-033`/`BUG-028`）。 |
| 代码位置 | 实现：`dvisionix/training/callbacks/checkpoint.py:16-74`（构造参数/保存时机/文件名/epoch 存档/保留上限）；回调装配 `training/builder.py:19-38`（全部 checkpoint 键接线）；checkpoint 内容 `trainer.py:1378-1462`（`rng_state.per_rank`）、`:1521-1615`（保存 v2 含 history）、`:1616-1730`（加载/版本/结构/元信息校验）；安全加载：`trainer.load_checkpoint(trusted=True)` 默认、`tools/infer.py:56-63`、`tools/export.py:80-84`、`load_backbone(trusted=False)`（`training/checkpoint.py:35-67`）。 |
| 检查方式 | `tests/test_training/test_checkpoint_contract.py`（schema/hash/trusted 行为）、`tests/test_training/test_resume_history.py`、`tests/test_training/test_resume_rng.py`、`tests/test_config/test_config_key_wiring.py`（`checkpoint.*` 逐键转发、配置 filename 实际写出）、`tests/test_inference`/`test_export` 的 trusted 用例。 |
| 违反后果 | resume 找不到 checkpoint；安全模式下加载完整 checkpoint 失败（提示加 `--trusted`）；配置 `checkpoint.filename` 静默无效（`BUG-050` fixed@880426a 前）；跨模式续训 RNG/EMA 失配（`BUG-033` fixed、`BUG-057` open）。 |
| 关联 | `DR-TRAIN-10/11/12`、`DR-ART-06`；`BUG-028`/`033`/`050`（fixed）、`BUG-057`（open）、`ADR-0015`。 |

## 3. 与其他规则的关系

- **写者身份**：`DR-TRAIN-01` 规定谁有资格写（rank0），本页规定写什么、什么格式。两者任一缺失都会产出错误产物（`DR-ART-06` 的 rank0 守卫已随 `BUG-055` fixed@bd419ec 生效，`DR-ART-07` 的 rank0 导出随 `BUG-010` fixed@5c3b316 生效）。
- **与训练语义**：`DR-ART-02/03` 的指标列/最优 epoch 依赖 `DR-TRAIN-02/03/10`；`best.pt` 的选择依赖 `DR-TRAIN-03/04` 的 monitor 语义；resume 历史合并与绝对 `best_epoch` 属 `DR-TRAIN-10` 的 schema v2 契约（`BUG-028` fixed@b4a046f）；`rng_state.per_rank` 与 DDP drop_last 下的 val 加权属 `DR-TRAIN-07/08`（`BUG-032`/`033` fixed）；`checkpoint.*` 三键接线属 `C-TRAIN-16`/`C-CFG-06`（`BUG-050` fixed）。
- **与推理/导出**：`DR-ART-07/08` 的 sidecar/`--trusted` 语义是 `tools/infer.py`/`tools/export.py` 的输入契约；`DR-ART-06` 的纯权重约束决定了它可被 `load_backbone` 安全加载；推理产物（`Results` JSON `schema_version=1`、镜像相对目录输出）见 §1.3 与 `07-inference.md`（`BUG-047` fixed@bea8bc3）。
- **数字口径**：本页不写测试数/覆盖率/性能数字，基线统一见 [docs/todo/status.md](../todo/status.md)。
- **已知文档冲突（旧文档路径仅历史）**：`docs/logging.md:44-47`（旧版）只列出 `events.jsonl`/`tb/`/`history.csv`/`best_metrics.csv` 四个 rank0 产物，未提这两个可选产物——`best.onnx` 已在 v2.0.2 加 rank0 守卫（`BUG-010` fixed），`ema_last.pt` 自 P2 起也已仅 rank0 原子写盘（`BUG-055` fixed@bd419ec）；旧文档中「`ema_last.pt` 无 rank0 守卫/多 rank 竞争写」的说法已过时（`tools/check_docs.py` 的 `stale_claim.artifact_rank_guard` 现会拦截该旧说法）。该旧文档已迁移到 `docs/guides/` 体系，当前表述见 `docs/guides/12-inference.md` 与 `docs/guides/05-training.md`。
- **维护要求**：新增/修改任一产物必须同时更新 ①本页 §1.1 布局与 §1.2 开关表、②`docs/contracts/09-tools-cli.md`（若 CLI 产物）、③`docs/guides/05-training.md`（P3）、④`CHANGELOG.md`；只改代码不改本页会让「产物不存在」类问题永久重复出现。
- **测试现状**：CSV/JSONL/TB 的字段级门禁薄弱（`history.csv` 有写入测试，字段语义靠人工）；`best.onnx` 的 DDP 归属由 `tests/test_export/test_export_best_onnx_ddp.py`（CPU gloo 2 进程）覆盖（`BUG-010` 回归）；`ema_last.pt` 的 DDP/rank0 归属由 `tests/test_training/test_ema_last_rank0.py`（CPU gloo 2 进程 + 原子写/CPU float）覆盖（`BUG-055` 回归）；`ema_last.pt` 的跨模式 resume/validate 仍 open（`BUG-057`）。
