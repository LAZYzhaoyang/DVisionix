# 图像检索与比对（用户指南）

> 状态: 生效（R1、R2 已按获批范围独立通过；仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围）
> 受众: user
> 更新触发: 修改 retrieval 训练/评价/提取/索引/向量导出入口、配置键或产物格式时
> 相关: [contracts/10-retrieval.md](../contracts/10-retrieval.md)、[ADR-0020](../decisions/0020-s1r-retrieval.md)、[04-datasets.md](04-datasets.md)、[05-training.md](05-training.md)、[13-export-deployment.md](13-export-deployment.md)、[status](../todo/status.md)

本页说明可用的**精确检索**链路：内置受信 `retrieval` 任务 + `embedding_model` + v2 只读身份/Query-Gallery 协议 + 三套评价指标 + 提取/比对/精确索引/查询 + 向量 ONNX 导出；R2 增加训练侧 `identity_batch` 身份批采样、`metric`/`joint` 目标与显式 `ignore_pair`。不包含向量数据库、C++ 或 S2 部署；R1、R2 均已按获批范围独立通过（task-29 最终报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`），不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。

## 1. 准备 v2 数据

- 数据格式仍是唯一 `version: 2`（见 [04-datasets.md](04-datasets.md)）：`semantics.annotations: [identity]` + `identities.namespace`、显式 `splits`；验证 `val` 可独立派生 `all-val-leave-self-out/v1`，测试 split 需声明 `protocols.retrieval` 的 Query/Gallery 与 `eval_split`。训练标签只来自 train 的 `(namespace,id)`，与数据 `classes` 无关。
- 显式关系 `source.relations`/`semantics.relations` 只有在 v2 `protocols.retrieval.pair_relations: true` 时才用于检索：R1 评价中 `positive_pair`/`negative_pair` 生成验证对并修正正例，`ignore_pair` 从候选与验证对剔除，`negative_pair` 仍可作可排名负例；R2 训练中仅两端都在 **train** 的 `ignore_pair` 从 batch-hard 正负候选排除，训练正负标签仍只由身份定义（`positive_pair`/`negative_pair` 不改训练标签）。
- `pair_relations` 为 false 或缺省时完全不使用这些关系：不排 ignore、不修正正负例、验证指标因无显式标签对省略，并在 `metadata`/`coverage` 写不可计算原因；D 协议报告原样保留。
- TAR@FAR 需独立校准材料：`task.calibration_spec` 指向另一份 v2 spec，`task.calibration_split` 选择其非空分区；校准身份与媒体内容必须与主数据 train/val/test **全部**不重叠。校准 spec 自身也必须声明合法 `protocols.retrieval` 且 `pair_relations: true` 才读取其关系生成验证对；缺失协议或 false 时校准对不可用、TAR 省略并记录原因（不隐式启用、不从测试反推、不伪造阈值）。
- `embedding_model` 无 `head` 是合法向量模型：可用于默认 headless 的 `evaluate`/`tools/retrieval.py extract`/`tools/export.py`，也可用于 `objective: metric` 的训练；`supervised`/`joint` 训练（或显式配置这两个 objective）需要显式 `head` 与 `num_classes`。headless 配置写 `model.num_classes`、顶层 `loss`/`metrics` 仍拒绝。

## 2. 配置示例

### 2.1 R1 默认（supervised）

```yaml
task_type: retrieval
experiment_name: my_retrieval
model:
  type: embedding_model
  backbone: {type: mobilenetv3_backbone, in_channels: 3, features_only: true, width_mult: 0.25}
  pooling: [{type: select_level, index: 5}, {type: global_avg_pool}]
  projection: {type: linear_projection, out_features: 32}
  normalize: {type: l2_normalize}
  head: {type: cls_head}        # supervised/joint 必需；无 head 仅用于默认/复评/提取/导出或 metric
  num_classes: 4                # supervised/joint 必须等于 train 唯一身份数
task:
  feature_space: my_objects_v1  # 非空语义名；索引/导出兼容绑定
  similarity: cosine            # 固定 cosine + L2
  recall_at: [1, 5]
  # 可选：校验/校准
  # far: 0.5
  # calibration_spec: /path/to/calibration/dvx_dataset.yaml
  # calibration_split: val
  # 可选：task.objective 缺省为 supervised；可选 metric / joint（见 2.2）
  # 可选：task.sampler 仅训练身份批采样（见 2.2）
data:
  dataset: dvx
  spec: /path/to/dvx_dataset.yaml
  image_size: 32                # 显式；参与完整预处理指纹
training:
  num_epochs: 2
  batch_size: 4                 # 有 identity_batch 时仅控制 eval loader；训练批为 P×K
  device: cpu
  seed: 7
  scheduler: {type: cosine}
  early_stopping: {enabled: false}
checkpoint: {monitor: "val_retrieval.mAP", mode: max, save_best_only: true, save_last: true}
export: {entry: embed}          # 只有 tools/export.py 使用；不会启用训练自动导出
```

`training.export_best_onnx: true` 对任何解析为 `embedding_model` 的模型（retrieval、其它内置任务、外部任务或缺 `task_type`）都会在训练准备前明确拒绝；`assembly.export_best_onnx` 自身也按配置解析与实际模型类型防御拒绝，不产出 `best.onnx`/sidecar。请用 `tools/export.py` 的显式 `embed` 计划；旧模型自动导出保持。`task.threshold` 只是调用方给定阈值（`score>=threshold`，未校准），与 TAR 校准无关。参数/键的完整限制见 [10-retrieval.md](../contracts/10-retrieval.md)。

### 2.2 R2：`objective` 与 `sampler`

```yaml
task:
  feature_space: my_metric_v1
  similarity: cosine
  recall_at: [1, 5]
  objective:
    type: metric               # supervised（默认）| metric | joint
    margin: 0.2                # 仅 metric/joint，有限且 [0, 2]；默认 0.2
  sampler:
    type: identity_batch      # 仅训练
    identities_per_batch: 4   # P >= 2
    samples_per_identity: 2   # K >= 2
```

- `metric`：batch-hard 度量学习，`d=1-cosine`（向量先 L2 归一化）；每个锚点取最远合法正例（同身份、非自身）与最近合法负例（不同身份），损失 `relu(d_pos - d_neg + margin)`；无合法正例/负例的锚点计入 `missing_positive`/`missing_negative`，同时有合法正负例的计入 `valid_anchors`，其中违反 margin 的计入 `active_anchors`。整批无有效锚点在反向前拒绝；合法但 margin 已满足的 0 损失不拒绝。`metric` 不需要 head（无 head 模型可直接训练），配置了 head 也不会调用它。
- `joint`：`CE + metric_weight * batch-hard metric loss`；`metric_weight` 仅 joint 可用，有限且 >0，默认 1.0。需要 `head`/`num_classes`；一次 `embed` 编码取得向量，再一次 head 得到 logits（不二次编码）；无有效锚点时拒绝整个批次，不会静默退化成只用 CE。
- `supervised`（缺省）：保持 R1 交叉熵与 `forward_with_head` 单次编码/单次 head；`margin`/`metric_weight` 不能写。
- `ignore_pair` 只在 `protocols.retrieval.pair_relations: true` 且两端都属于 train 时排除训练候选；正负标签仍由身份定义。
- `identity_batch` 专用于 train：每批 P 个不同身份各 K 个不同样本；身份样本不足/非法 P/K 在构造前 `ConfigError`。样本按稳定 `sample_id` 排序并以 `(seed, 绝对 epoch, 身份)` 的局部 RNG 分 K 组；每批选剩余完整组最多的 P 个身份（同余量按 seed+epoch 稳定轮换）。批数在构造期固定（供调度器推导步数），不复制样本、不回退普通采样；不要求身份数整除 P。val/test 不受影响，仍按顺序遍历全部样本并保留末批；`training.batch_size` 不覆盖 P×K。
- 尾项诊断：`trainer.train_loader.batch_sampler.epoch_report(epoch)`（构造后、训练前后均可调用）显式记录 `batch_count`、`batch_sample_ids`、`batch_identities`、`used/unused_sample_ids`、`insufficient_identities`（<K 的身份及全部样本）、`partial_remainders`、`leftover_complete_groups` 与 `conservation`；未使用尾样本不会静默丢失。训练数据集还提供 `training_relation_report`（`pair_relations` 开关/来源、训练内 ignore 对、训练外忽略计数）。

## 3. 训练、恢复与全量复评

```bash
PY=/data/lzy/Env/condaEnvs/dvisionix/bin/python
$PY tools/train.py --config /path/to/config.yaml --work-dir /tmp/retrieval_run
$PY tools/evaluate.py --config /path/to/config.yaml \
  --checkpoint /tmp/retrieval_run/<run>/checkpoints/last.pt \
  --split test --trusted --output /tmp/report-test.json
```

- 训练验证只使用 `val` 派生协议；最终测试只按 v2 固定 Query/Gallery 和显式 `--split`（通常 `test`）读取，不把 test 当 val 回退；模型选择用 val 指标。
- 训练 step 日志包含 `metric_loss`（joint 还含 `ce_loss`/`acc`）与 `valid_anchors`/`active_anchors`/`missing_positive`/`missing_negative`；Trainer 按 batch 加权输出 `train_*`。`metric`/`joint` 的训练验证与独立复评仍只走 vector `embed`，head 不进向量/导出。
- R1 评价/校准/索引/导出字段与口径不变：同一 checkpoint 无论 task 是否配置 R2 `objective`/`sampler`，`evaluate` 的指标集合、样本全集、分母与候选/校准口径一致；R2 配置只新增上下文记录。
- 带 head 的监督权重与 headless 向量权重都可用共享 `evaluate` 全量复评；`metric` 可用 headless 训练并在相同口径下复评/提取/导出。
- 复评报告含检索 `recall@K/mAP`、验证 `roc_auc`（有校准时 `tar@far`）、跨视角 ReID `cmc@K/mAP`；缺分母/无正负对/无校准时给出不可计算原因，不写假 0/NaN。`pair_relations` 为 false 或缺失时不用显式关系，验证指标省略并记录原因；校准 spec 自身 `pair_relations` 未开启时 TAR 省略并记录原因。`metadata` 记录候选排除计数、三个分母、校准/协议/权重/完整预处理指纹；D 协议报告原样保留。
- 同配置 checkpoint 恢复走既有 Trainer/checkpoint/config_hash 语义；`identity_batch` 按绝对 epoch 重建，因此连续 epoch 与受控中断后同配置恢复得到相同采样序列、优化步与权重；retrieval 内置任务不写/不读 `extensions.json`。

## 4. 提取、比对、索引与查询

```bash
# 从 v2 测试 split 提取向量（完整 Trainer checkpoint 需 --trusted）
$PY tools/retrieval.py extract --config /path/to/config.yaml \
  --checkpoint /tmp/retrieval_run/<run>/checkpoints/last.pt --split test --trusted \
  --output /tmp/emb.json
$PY tools/retrieval.py index --embeddings /tmp/emb.json --output /tmp/index.json
$PY tools/retrieval.py query --index /tmp/index.json --embeddings /tmp/emb.json --id sample_0 --top-k 5
$PY tools/retrieval.py compare --embeddings /tmp/emb.json --left sample_0 --right sample_1 --threshold 0.8
# 也可直接比较/查询图片（共享同一预处理与 provenance）：
$PY tools/retrieval.py compare --config /path/to/config.yaml --checkpoint /tmp/retrieval_run/<run>/checkpoints/last.pt \
  --trusted --left /path/a.png --right /path/b.png --threshold 0.8
$PY tools/retrieval.py query --index /tmp/index.json --config /path/to/config.yaml \
  --checkpoint /tmp/retrieval_run/<run>/checkpoints/last.pt --trusted --image /path/query.png --top-k 5
```

Python 侧公开函数为 `dvisionix.retrieval.extract_embeddings/compare_embeddings/build_index/query_index`（签名与产物格式见 [10-retrieval.md](../contracts/10-retrieval.md)）。索引/查询文件是纯 JSON；加载它们不会导入插件或加载模型权重。特征空间、权重内容（完整 state_dict 含训练头，保守）、完整预处理指纹或距离规则不一致会拒绝（同维不等价）；阈值过滤仅是调用方规则，不产生 TAR 证据。R2 `metric`/`joint` checkpoint 可直接走同一提取/索引/导出入口（仍只消费 `embed`）。

## 5. 向量 ONNX 导出与 ORT 对照

```bash
$PY tools/export.py --config /path/to/config.yaml \
  --checkpoint /tmp/retrieval_run/<run>/checkpoints/last.pt --trusted \
  --output /tmp/embed.onnx --dynamic-batch
```

- 仅内置受信 retrieval 的精确 `task_type: retrieval` + `export.entry: embed` 可执行；`embedding_model` 的缺失/大小写变体/其它任务或缺失/错误 `export.entry` 在模型/checkpoint 前 `ConfigError`，不落回旧通用导出。输入名 `image`，唯一输出 `embedding`，不含 head/类别分数/阈值/索引；其它模型旧通用导出、外部插件导出拒绝路径与旧 `tools/infer.py` 不变。
- `training.export_best_onnx` 自动导出对任何 `embedding_model` 任务禁用（含内置、外部、缺 `task_type`，按注册别名/类名/实际模型类型识别）；精确 retrieval 向量只能通过上面的显式 `tools/export.py` 计划导出，旧模型自动导出不受影响。
- 完整 Trainer checkpoint 仍须 `--trusted`；纯 model state_dict 默认可安全加载。sidecar 保留原结构，`preprocess.extra` 与 `extra` 记录完整预处理描述/指纹、特征空间、实际权重指纹等；`extra.entry=embed`。
- `--verify` 对 retrieval 使用 `rtol=1e-4, atol=1e-5`；真实预处理图像的 B=1/动态 B≥2 PT/ORT 与 sidecar 驱动 ORT 对照见 R1 证据 `delivery-evidence/S1/R/integration/`。本页不等于 S2 独立部署或 C++ 承诺。

## 6. 已知限制

- R2 已实现的训练能力仅限 `identity_batch`、batch-hard `metric`/`joint` 与训练侧 `ignore_pair`，不含任意挖矿算法目录/其它损失/类别空间；训练内自动 ONNX 导出、C++/DAG/向量数据库、GPU/DDP 检索与 S2 部署不在范围。
- 最终独立验收：S1-R（R1+R2 已批准范围）task-29 最终 PASS（报告 `delivery-evidence/S1/R/review/S1-R-r2-final-review.md`；R1 报告 `S1-R-r1-final-review.md`）；独立全量 **2376 passed / 1 skipped / 0 failed**（收集 **2377**，覆盖率 **90.78%**）、R2 聚焦 **136 passed**；1 skipped 为 torchrun-only `tests/test_training/test_ddp_smoke.py:31`；执行者 task-33 记录同为 2376/1、2377、90.78%（540.86s，独立 540.67s）。仅 AC-04、AC-07 向量子集、AC-08 与 REQ-R01–03/T04/X01/X04 获批范围；不表示完整 AC-07、C++/DAG/向量数据库/S2、GPU/DDP、训练内自动导出、真实数据效果或发布通过。
- 索引/校准/权重标识不提供签名或真实性承诺，只是标准库哈希的可复现/兼容校验。
- 训练效果/精度数字不作承诺；COIL-20 小样本只用于功能与口径证据（仓外只读、不重新分发）。仓库未新增官方 retrieval 配置模板以保持旧 `TASK_TYPES` 官方配置对照不变；R1 可运行配置见 `delivery-evidence/S1/R/integration/config.yaml`，R2 的 metric/joint P4/K2 配置与证据见 `delivery-evidence/S1/R/r2/`。
