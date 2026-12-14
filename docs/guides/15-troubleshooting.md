# 排障指南（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: 新增/修复缺陷、CLI 行为或产物变化、常见问题沉淀时
> 相关: [todo/status.md](../todo/status.md)、[todo/bugs.md](../todo/bugs.md)、[todo/unimplemented.md](../todo/unimplemented.md)、[contracts/09-tools-cli.md](../contracts/09-tools-cli.md)、[guides/14-metrics-and-logging.md](14-metrics-and-logging.md)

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
| `AnnotationError: 扫描得到重复的 rel_path` | 多任务 `task.path` 互相重叠，同一图片被两个任务扫到 | 让各任务目录互不重叠 | [04-datasets.md](04-datasets.md) |
| `SplitError: N 个样本未被 dir_map 覆盖` | 扁平目录与切片目录同时存在，同一图片被扫成两个 `rel_path` | 让 `dir_map` 覆盖全部扫描结果，或只保留切片目录 | [04-datasets.md](04-datasets.md) |
| `SplitError: 样本同时出现在 ...` | `list` 清单里同一路径写了两次或跨 split 重复 | 删除重复条目；每个样本只能出现一次 | [data-semantics.md](../domain/data-semantics.md) §DR-DATA-06 |
| `check_dataset` 报「切分产生的 train 为空」/ `SplitError` | train 比例为 0、样本太少或数据没扫到 | 提高 train 比例/补样本；用 `--split-preview` 先看切分；核对 `parse.image_ext` 与目录名 | [09-tools-cli.md](../contracts/09-tools-cli.md) |
| 验证指标异常偏高、val 表现好得不可信 | 真实数据默认**不分组切分**（`splits.group_by: null`）且**不过滤伪标签**（`parse.labelme.pred_score_min: null`）——能力已在 v2.1 提供但默认关闭（`BUG-012`/`BUG-013` fixed）；公开预设的 train/val 同源与 collate 失效、类别 id 未重映射均已在 v2.0.2/v2.1 修复（`BUG-007`/`BUG-008`/`BUG-048` fixed） | 真实数据显式配 `group_by` + `--group-audit`、设 `pred_score_min` + `--pred-score-min` 审计；报告里注明是否启用；公开预设可用于最小训练/评估，完整训练仍建议转 DVX | [04-datasets.md](04-datasets.md) §4.7 |
| `ConfigError: data.split 不能与公开数据集预设同时使用`（`image_set` 同理） | v2.0.2 起训练入口为 train/val 自动选择不同 split，再显式指定会把两侧强制成同一子集（防泄漏），因此直接报错（`BUG-007`） | 删除 `data.split` / `data.image_set`；需要自定义划分时改用 DVX（`data.dataset: dvx` + `data.spec`） | [04-datasets.md](04-datasets.md) §4.6 |
| `FileNotFoundError: ImageFolder split 目录不存在` | ImageFolder 风格预设现在要求 `root/<split>/<class>/*`；扁平布局 `root/<class>/*` 只在训练侧兼容，验证侧不再静默回退到训练数据（`BUG-007`） | 把数据整理成 `root/{train,val}/<class>/*`；或改用 DVX / `CustomDataset` | [04-datasets.md](04-datasets.md) §4.6 |
| `DatasetSpecError: segmentation 数据集的 classes[0] 必须是 '__background__'` | v2.0.2 起分割 spec 强制 0 号背景类（栅格化背景填 0），存量外部 spec 未迁移（`BUG-009` 已修复） | 把 `__background__` 移到 `classes` 首位（其余类别相对顺序不变），或用 `tools/init_dataset.py --data-type segmentation` 重新生成草稿 | [09-task-segmentation.md](09-task-segmentation.md) §2.1 |

### 4.3 配置

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `ConfigError: model.xxx 不是合法配置键` / `data.xxx 不是合法配置键` | v2.1 起 `model` / `data` / `loss` / `metrics` 子键会按白名单/构造签名校验（`data` 为封闭白名单；`BUG-049` fixed），拼错不再静默失效 | 按错误 hint 改成合法键；`optimizer` / `scheduler` 子键仍透传不校验。若确认要用未登记键，`data` 段请改走 `spec` 或自定义组件 kwargs（`TD-042`） | [03-configuration.md](03-configuration.md) §4.4 |
| 日志出现「未知键 … 将被忽略」但训练继续 | 顶层/`training`/`checkpoint` 的未知键只告警不阻断；`training.pretrained_backbone` 会被入口读取却不在白名单 → 每次误报（`BUG-050`，P2 未修） | 写 `model.pretrained_backbone`；以 `config.resolved.yaml` 为准 | [config-semantics.md](../domain/config-semantics.md) §DR-CFG-03 |
| `--resume` 报配置哈希不一致 | 把 `resume: auto/true` 写进了 YAML：`resume` 参与配置哈希，续训时被判为「配置不一致」（`DR-CFG-05`） | 删掉 YAML 里的 `resume`，改用命令行 `--resume auto`（CLI 参数不进哈希） | [01-config.md](../contracts/01-config.md) §C-CFG-07 |
| `--work-dir` 下找不到 `history.csv` / 以为产物写丢了 | `--work-dir` 是**工作根**，实际目录还会拼 `<experiment>/<run-id>`（torchrun 下 run-id 是确定性哈希） | 用 `find <work-dir> -name history.csv`，或看入口日志打印的 `Work dir:` | [artifact-contract.md](../domain/artifact-contract.md) §DR-ART-01 |
| 配置 `metrics:` / `loss:` 报 `ConfigError` | `BUG-030` fixed 后配置形态可用，但非法形态（未知指标/损失名、参数与构造签名不符、空 `loss` list、嵌套 list）会在装配期报错 | 对照 `contracts/_inventory.md` 的注册名与 [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5 四种写法；不写 = 任务默认 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.5 |
| `config.resolved.yaml` 里没有我写的某个键 | 该键不在 schema 白名单被忽略（如 `training.pretrained_backbone` 会误报未知键，`BUG-050`）；`data` 段扩展键会直接 `ConfigError` | 以 resolved 配置为准；确需该能力时改代码接线 | [config-semantics.md](../domain/config-semantics.md) §DR-CFG-03 |

### 4.4 训练

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| 训练「成功」但没有 `best.pt` / `best_metrics.csv` | `monitor` 键不存在（拼错大小写、任务没产出该指标），实现静默跳过、不报错（`DR-TRAIN-03`）；`LinearEvalTask` 自 v2.0.2 起默认产出 `val_accuracy`（`BUG-036` fixed） | 先训 1 epoch 看 `history.csv` 表头，把 monitor 改成真实键（如 `val_loss`/`val_accuracy`/`val_mIoU`/`val_mAP`） | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.6 |
| 早停/ReduceLROnPlateau 从不触发 | 与上一行同根因：monitor 键不存在时 .get 返回 None 直接跳过；scheduler 侧另有 `BUG-035` | 同上；scheduler 的 `monitor` 必须与 checkpoint 对齐 | [training-semantics.md](../domain/training-semantics.md) §DR-TRAIN-03 |
| DDP 曲线/最佳 epoch 与历史多卡实验对不上 | v2.0.2 起验证标量（`val_loss` 等）改为**全局按样本加权**，best/早停/plateau 不再基于 rank0 分片（`BUG-002` 已修复）；旧版本历史曲线是分片口径 | 历史多卡结果标注「旧口径、不可比」；新实验用当前版本重跑；单卡不受影响 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.7 |
| DDP 各 rank 日志里任务指标不同/rank≠0 的 `val_accuracy` 为 0 | 任务指标只在 rank0 聚合后写 `history.csv`，非 rank0 本地值本就不完整（`BUG-054`、`DR-TRAIN-13`）；验证标量已全局（`BUG-002` 已修复） | 一律以 rank0 的 `history.csv`/`best_metrics.csv` 为准，不要按单 rank 日志下结论 | [14-metrics-and-logging.md](14-metrics-and-logging.md) §4.7 |
| 多卡结论仍难以完全复现 | 剩余 DDP 工程项：sampler 未 `drop_last`（`BUG-032`）、resume RNG（`BUG-033`）、EMA 按 micro-batch 更新（`BUG-034`）、`train_*` 仍为本地分片（`TD-034`） | 实验记录 DDP 环境与 batch 配置；复现实验优先单卡 | [bugs.md](../todo/bugs.md) |
| 旧检测/分类实验的 loss 曲线、best 判据与当前代码对不上 | P0/P1 修复改变训练语义：DINO 去噪（`BUG-005`）、FCOS `scales` 面积→边长（`BUG-006`）、DETR 系/CenterNet loss 按 batch 归一化（`BUG-015`/`BUG-019`）、可变形注意力联合 softmax（`BUG-016`）、YOLOv9 辅助头真实 stride（`BUG-011`）、Swin mask/RPB（`BUG-018`）、GRN 公式（`BUG-017`）；推理契约基本不变 | 旧实验标注「旧语义、不可比」并在新版重训；不要跨版本混比 | [08-task-detection.md](08-task-detection.md) §9、[11-model-zoo.md](11-model-zoo.md)、[ADR-0012](../decisions/0012-v2.0.2-correctness-fixes.md) |
| 续训后 `history.csv` 行数/`best_epoch` 与旧版语义不同 | v2.0.2 起 checkpoint schema v2 持久化 history（`BUG-028` fixed）：续训写「前 + 后」合并行，`best_epoch` 是绝对 epoch；v1 旧 checkpoint 历史视为空 | 历史 run 的 `best_epoch` 是相对下标，跨版本对比前先确认 schema；外部工具读 checkpoint 要按 `schema_version` 升级 | [05-training.md](05-training.md) §4.5、[artifact-contract.md](../domain/artifact-contract.md) §DR-ART-02 |
| 早停恢复 best 权重后模型没变好/各 rank 权重不一致 | v2.0.2 起恢复作用在未包装模型，rank0 恢复后广播给其它 rank，覆盖率过低会明确报错（`BUG-029` fixed） | 无需旧规避；若仍告警「权重键不匹配」，检查 checkpoint 与模型结构/schema 是否一致 | [05-training.md](05-training.md) §4.3 |

### 4.5 推理

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `CheckpointError`/提示需要 `trusted=True` | 完整 Trainer checkpoint 含非张量状态，安全模式（`weights_only=True`）无法加载 | 来源可信时加 `--trusted`；仅做前向可直接用纯权重（如 `ema_last.pt`） | [12-inference.md](12-inference.md) |
| JSON/可视化里类别只有数字 id | 配置缺 `data.classes`：CLI 不传类别名；Predictor 也不会自动用 `Results.meta["class_names"]` 画图 | 在配置里补 `data.classes`（CLI 会透传）；或编程式 `results.visualize(class_names=...)` | [12-inference.md](12-inference.md) |
| 检测框/阈值与验证期不一致 | `infer.py` 使用固定默认阈值、不读 `cfg.task` 阈值（`BUG-047`，P2 未修）；letterbox/padding 反变换已在 v2.1 修复（`BUG-043` fixed），但自定义管线没写 meta offset 仍会偏 | 编程式构建 `Predictor` 显式传阈值；padding 管线用 `BoxSyncPad` 或手填 `PreprocessMeta.pad_left/pad_top` | [07-inference.md](../contracts/07-inference.md) |
| MaskFormer/Mask2Former full 模式推理结果字段看不懂 | v2.1 起 dict 输出按类型分派（`BUG-044` fixed）：`Results.mask`=语义类别图、`boxes/scores/labels`=实例；无 `decode` 的自定义模型回退 `maskformer_decode` | 直接走 CLI/`SegmentationPredictor`；消费前确认 `meta`/字段语义 | [12-inference.md](12-inference.md) |
| 递归目录推理后文件互相覆盖 | 输出按文件名 stem 平铺，不同子目录同名图会写到同一个 `<stem>.json`（`BUG-047`） | 保证输入文件名唯一或分批处理 | [09-tools-cli.md](../contracts/09-tools-cli.md) |

### 4.6 导出

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `--backend dynamo` 报缺 `onnxscript` | dynamo 依赖未进 `export`/`full` extras（`TD-032`/`LIM-020`） | `pip install onnxscript`，或改用默认 trace 后端 | [13-export-deployment.md](13-export-deployment.md) |
| dynamo 导出的 ONNX 推理数值不对 | v2.0.2 起 dynamo 也在 `_temporary_eval()` 内导出（`BUG-042` fixed），BN/Dropout 为推理态；仍不一致时优先查输入预处理/opset | 导出后必须 `--verify`；仍失败改用 trace 后端定位 | [13-export-deployment.md](13-export-deployment.md) §4.5 |
| `--verify` 退出码 1 / `passed=False` | 与 PyTorch 输出不一致；缺 `onnxruntime` 时 verify 直接判失败（不是跳过）；`num_samples=0` 的 API 用法会假通过（`BUG-046`） | 看 sidecar/报告的 `max_abs_diff`；装全 onnx/onnxruntime；API 校验样本数 ≥1 | [13-export-deployment.md](13-export-deployment.md) |
| 部署端精度掉点、预处理对不上 | sidecar 的 `preprocess.mean/std` 可能来自训练未消费的 `data.mean/std`（`BUG-045`） | 以训练实际 transform 的自定义 pipeline 为准，核对 sidecar | [08-export.md](../contracts/08-export.md) |
| `--format tensorrt` 抛 `NotImplementedError` | TensorRT 只有扩展点、无实现（`LIM-003`） | 先导出 ONNX，部署侧自行转换 | [unimplemented.md](../todo/unimplemented.md) |

### 4.7 测试 / CI

| 现象 | 原因 | 处理 | 参考 |
|---|---|---|---|
| `cuda`/`ddp` 用例大量 skip，CI 全绿但多卡路径没验过 | CI 是 CPU-only；GPU/DDP/AMP 在 CI 零覆盖（`TD-023`） | 涉及多卡/AMP 的改动必须在真机验证并注明环境 | [04-quality-gates.md](../architecture/04-quality-gates.md) §5 |
| `test_ddp_cpu.py` 在本机受限沙箱失败 | 两进程用例需要创建命名管道，受限沙箱禁止 | 换常规环境运行；不是代码回归 | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.3 |
| E2E 只跑合成数据，真实数据链路没被门禁覆盖 | `configs/examples/` 真实数据模板被 E2E 排除；真实数据验收用例在 CI 恒 skip（`TD-029`） | 真实数据改动手工跑 `check_dataset` + 1 epoch 冒烟并留记录 | [04-quality-gates.md](../architecture/04-quality-gates.md) §5 |
| 发布/打包可能未过测试 | v2.0.2 起 release `verify` job 已含发布前快测与 tag-版本一致性校验（`ADR-0014`）；GPU 路径仍无发布门禁（`TD-023`） | 发布前仍建议人工跑全量测试与打包契约 | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.7 |
| 分层检查说没违规，但依赖明显越层 | `check_layering` 只扫 `models/` 等子树，`data/training/metrics/...` 不在约束内（`TD-024`） | 不把「检查通过」当分层正确的充分条件 | [04-quality-gates.md](../architecture/04-quality-gates.md) §2.6 |

### 4.8 升级提示：v2.0.2 / v2.1 修复后的行为变化

以下条目自对应批次起**已修复，不需要再按旧规避方式操作**（历史记录见 [bugs.md](../todo/bugs.md) 的 `fixed` 条目与 [CHANGELOG.md](../../CHANGELOG.md)）：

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
- **当前代码里仍然存在的缺陷**（会算错/会崩）：[bugs.md](../todo/bugs.md)（`BUG-*`），按 P0/P1/P2 分级并附规避方式；当前 open 全部为 P2（P0/P1 均已 fixed，见 `fixed` 记录）。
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
