# P2 执行事实与 ID 宪法（临时，P7 删除）

> 状态: 草稿（P2 工作底稿）
> 受众: P2 子智能体（decisions / domain / contracts×2 / architecture / todo）
> 更新触发: P2 期间 ID 冻结后不再改；新增 ID 只追加不复用
> 相关: `docs/_plan/p1-digest.md`、`docs/README.md`、`docs/_templates/`

本文件是 P2 所有文档的**事实与编号唯一依据**。写文档前必须读：`AGENTS.md`、`docs/README.md`、`docs/_templates/*.md`、本文件、`docs/_plan/p1-digest.md`，并**回到代码核实**（行号以 v2.0.1 HEAD `7c10e8f` 为准）。

## 0. 写作与互操作硬规则

1. 每篇文档使用 `_templates/` 对应模板，H1 后必须跟 4 行元信息：`状态` / `受众` / `更新触发` / `相关`。
2. **数字规则**：项目状态数字（版本、测试数、覆盖率、文件数、组件数、性能值）只能出现在 `docs/todo/status.md`；其它文档只链接不复制。`todo/README.md` 的工作项计数（BUG/TD/LIM 条数）允许保留。
3. **ID 规则**：只使用本文件冻结的 `DR-*` / `ADR-*` / `BUG-*`；契约条目 ID 按 §4 前缀在各自文件内自增，跨文件引用请用「文档路径 + 章节锚点」而非他文件的 C-ID。
4. **现状 vs 计划**：代码未做到的一律标 `状态: 待修（BUG-xxx）`，不得把理想写成现状。需要「为什么」时引用 ADR。
5. **不写未核实的数字/行为**；不确定就写「待验证」。
6. 只写分配给你的文件，**不得修改** `AGENTS.md`、`docs/README.md`、代码、其它 agent 的文件。

## 1. 文档真相优先级（与 docs/README 一致）

代码+测试 > `contracts/`+`domain/` > `architecture/` > `decisions/` > `guides/` > `todo/` > `archive/`（只读）。

## 2. 已冻结的 ADR 编号（11 条，P2 全部写成 accepted，标题不可改）

| ID | 标题 | 主要素材 |
|---|---|---|
| ADR-0001 | 文档体系重构：分层、真相优先级与稳定 ID | 本次 P0/P1 过程；`docs/README.md` |
| ADR-0002 | 配置驱动 + 注册表 + 惰性导入 | `CodePlan.md` ch1/ch3、`config/`、`registry.py`、CHANGELOG 惰性导入条目 |
| ADR-0003 | 分层规则 R1-R7 与 AST 分层检查器 | `docs/architecture.md`、`docs/architecture/layers.yaml`、`tools/check_layering.py`、`CodePlan.md` ch4 |
| ADR-0004 | DVX 标准数据集与非破坏切分 | `docs/dataset_spec.md`、`docs/history/design/v2_p0_p1_contract.md`、`data/spec/` |
| ADR-0005 | Task/Trainer 解耦与三级契约 | `docs/training_contracts.md`、`v2_p2_contract.md`、`training/` |
| ADR-0006 | 路由式多任务分类 | `docs/multi_task.md`、`v2_p3_contract.md`、`models/classifiers/multi_task.py` |
| ADR-0007 | 推理 PreprocessSpec / Results 协议 | `docs/inference.md`、`v2_p4_contract.md`、`inference/` |
| ADR-0008 | 导出体系与 v2.0.0 返回类型变更 | `docs/model_export.md`、`v2_p5_contract.md`、`export/`、CHANGELOG 2.0.0 |
| ADR-0009 | v1.1/v1.1.1 语义修复与历史可比性 | CHANGELOG 1.1.1「会改变结果的变更」、`docs/history/v1.1_plan.md` 7.10（N-1..N-14）、`CodePlan.md` 第八章 |
| ADR-0010 | 版本单一来源、打包与发布门禁 | `pyproject.toml`、`tests/test_packaging.py`、`.github/workflows/release.yml`、CodePlan D14/D15 |
| ADR-0011 | 测试基线、文档真相与归档策略 | README 测试声称、`ci.yml`、本次审计（GPU/DDP/AMP 零 CI 覆盖）、`docs/archive/README.md` |

## 3. 已冻结的 DR 规则 ID（70 条，来自 P1 收割；标题不可改，状态按代码实况）

> 规则详情需回代码核实；**待修项必须引用对应 BUG ID**。

### coordinates-and-masks（BOX，9）
DR-BOX-01 数据层 boxes=float32 xyxy/labels=int64 一一对应；DR-BOX-02 几何变换同步 image/boxes/mask 且退化框同步过滤；DR-BOX-03 裁剪 on_small=error、检测管线先 1.1× resize；DR-BOX-04 decode 输出像素 xyxy + image_hw 入参；DR-BOX-05 头坐标格式分层（DETR 归一化 cxcywh / YOLO ltrb / FCOS）；DR-BOX-06 mask=int64 与 ignore 语义（分类 -100 vs 分割 255 不混用）；DR-BOX-07 DVX 栅格化背景=0、int64、按需生成；DR-BOX-08 内存图像 RGB、单管线单归一化；DR-BOX-09 collate 约定（检测 boxes/labels 变长 list、分割 mask stack）。

### data-semantics（DATA，11）
DR-DATA-01 classes 顺序=label id、重名/未知 label 报错；DR-DATA-02 data_type↔layout 合法组合、data_type 描述标注形态；DR-DATA-03 切分非破坏 + 不重叠/全覆盖/train 非空；DR-DATA-04 ratio 确定性（rel_path 排序+seed）与配额/空 train 规则；DR-DATA-05 stratify 仅在 ratio 生效且不保证每类进 val；DR-DATA-06 dir/list 模式映射与全覆盖/重复校验；DR-DATA-07 labelme ignore_labels/skip/空 shapes/缺 JSON 汇总告警；DR-DATA-08 image_data 默认 ignore；DR-DATA-09 空标注是合法负样本；DR-DATA-10 训练/验证不得共享样本（当前公开数据集预设违反 → 见 BUG-007/008）；DR-DATA-11 DVXDataset 未注册 DATASETS、只读属性语义固定。

### training-semantics（TRAIN，14）
DR-TRAIN-01 rank0 专属写盘/早停决策/epoch 末广播；DR-TRAIN-02 `train_`/`val_` 前缀、on_validation_epoch_end 只调一次、非标量展开；DR-TRAIN-03 monitor 键必须真实存在（否则 best/早停/plateau 静默失效）；DR-TRAIN-04 早停 patience/min_delta/restore_best_weights 语义；DR-TRAIN-05 EMA 只浮点张量、验证期换入/恢复、resume 保留影子、save_final 导出；DR-TRAIN-06 梯度累积分母=窗口实际长度；DR-TRAIN-07 DDP sampler/drop_last/val 空 raise/set_epoch；DR-TRAIN-08 seed 策略（入口 seed、各 rank 模型初始化一致、数据顺序不同）；DR-TRAIN-09 workdir 优先级与命名（时间戳-哈希 / torchrun 确定性哈希）；DR-TRAIN-10 checkpoint schema 与版本拒绝；DR-TRAIN-11 resume 一致性校验（config_hash/task_type/model_type）；DR-TRAIN-12 包装前缀剥离/补回；DR-TRAIN-13 **DDP 标量 loss 是本地分片、无 all-reduce；scheduler 各 rank 独立 step → 待修 BUG-002/003**；DR-TRAIN-14 契约校验时机与构造顺序。

### config-semantics（CFG，7）
DR-CFG-01 加载优先级（_base_ 链→CLI；defaults 不自动生效）；DR-CFG-02 深合并与 `_delete_`；DR-CFG-03 未知键告警/类型错误抛错白名单范围；DR-CFG-04 learning_rate/weight_decay 别名；DR-CFG-05 配置哈希（sha1 前 8 位，resume 键入哈希坑）；DR-CFG-06 `DVISIONIX_WORK_DIR` 只改默认工作根、产物在库外；DR-CFG-07 入口必填键与 config.resolved.yaml。

### model-dev-rules（MODEL，13）
DR-MODEL-01 R1-R3 分层与 layers.yaml 例外（已与 AGENTS 对齐）；DR-MODEL-02 新组件成套交付（已与 AGENTS 对齐）；DR-MODEL-03 decode 统一契约（签名/关键字/输出；DDP 包装下调用待修 BUG-001）；DR-MODEL-04 input_style 注入规则；DR-MODEL-05 needs_batch 契约（DINO 相关待修 BUG-005）；DR-MODEL-06 backbone out_channels/num_features；DR-MODEL-07 forward 只返回原始预测；DR-MODEL-08 组合器经 Registry 构建、每类一文件；DR-MODEL-09 文件组织与 toy 隔离（无机器门禁，规则待补测试）；DR-MODEL-10 注册命名/选择器优先级/重复注册报错；DR-MODEL-11 能力声明 supported_tasks 优先于 task_type、类属性不被实例覆盖；DR-MODEL-12 惰性导入副作用；DR-MODEL-13 decode 展平索引 `% C` / `// C`（历史 BUG 已修，仅历史说明）。

### artifact-contract（ART，8）
DR-ART-01 work_dir 标准布局；DR-ART-02 history.csv（无 epoch 列、行序即 epoch、列 union、rank0）；DR-ART-03 best_metrics.csv（单行、best_epoch 依赖 monitor）；DR-ART-04 events.jsonl 事件与字段；DR-ART-05 TB tag=`epoch/<metric>`；DR-ART-06 ema_last.pt（**无 rank0 守卫 → BUG-055**）；DR-ART-07 best.onnx + sidecar（**DDP 竞争写 → BUG-010**；sidecar preprocess 不一致 → BUG-045）；DR-ART-08 checkpoints best/last/filename/`--trusted` 语义。

### testing-rules（TEST，8）
DR-TEST-01 markers 唯一 + `--strict-markers`；DR-TEST-02 CUDA 双标记与 importorskip；DR-TEST-03 ddp marker 含 CPU gloo（非必须 GPU/torchrun）；DR-TEST-04 禁网络/外部数据 skip/不得改 project/data；DR-TEST-05 E2E 自动发现 + KNOWN_BROKEN xfail(strict)；DR-TEST-06 确定性/断言质量；DR-TEST-07 PR 门禁清单/CI 矩阵/覆盖率/信息性 mypy；DR-TEST-08 测试纪律（不删测试/skip 写原因/tmp_path/产物在库外）。

## 4. 契约条目 ID 前缀（各文件内自增；不复用）

`C-CONV-xx`（00-conventions）、`C-CFG-xx`（01-config）、`C-REG-xx`（02-registry）、`C-DATA-xx`（03-data）、`C-MOD-xx`（04-models）、`C-TRAIN-xx`（05-training）、`C-MET-xx`（06-metrics）、`C-INF-xx`（07-inference）、`C-EXP-xx`（08-export）、`C-TOOL-xx`（09-tools-cli）。

## 5. 已冻结的 BUG 编号（55 条，P2 写入 `docs/todo/bugs.md`）

| ID | 严重度 | 标题 | 区域 | 关键证据 |
|---|---|---|---|---|
| BUG-001 | P0 | DDP 下检测/MaskFormer 验证步对包装模型调 `decode` 崩溃 | training/models | `training/tasks/detection.py:84`、`tasks/maskformer.py:100`；对照 `tasks/multi_task_classification.py:46-63` 的 unwrap |
| BUG-002 | P0 | DDP 验证标量 loss 非全局（无 all-reduce），best/早停基于 rank0 分片 | training | `trainer.py:755-786,780`；`:788-804` 只 gather preds/targets |
| BUG-003 | P0 | DDP 下 scheduler 各 rank 独立 step，LR/权重可静默分叉 | training | `trainer.py:638-645`（无 rank 判断） |
| BUG-004 | P0 | EMA+GPU+resume 设备不匹配崩溃 | training | `callbacks/ema.py:65-71,83-99`；`trainer.py:1049` |
| BUG-005 | P0 | DINO 去噪：回归目标=噪声框、负样本类别随机真实类、主/DN 无隔离 mask | models | `layers/detr_denoising.py:64-97`；`heads/detection/dino.py:149-191` |
| BUG-006 | P0 | FCOS assigner 把 scales 当面积（官方配置为边长语义），大框无正样本 | models | `losses/detection/assigner.py:143-152`；`configs/detection/fcos_synthetic.yaml:22-28` |
| BUG-007 | P0 | 公开数据集预设忽略 train 参数 → val==train 泄漏 | data | `data/presets.py:31-36,197-204` 等；`tools/train.py:196-204` |
| BUG-008 | P0 | 预设 `collate_fn` 被 `BaseDataset` 实例属性遮蔽 → 检测/分割首 batch 崩溃 | data | `data/base.py:63-74`；`presets.py:149,213,277,316,340` |
| BUG-009 | P0 | `init_dataset` 分割草稿缺 `__background__` → 背景被当 0 号前景类 | data/tools | `tools/init_dataset.py:197-204,327-366`；`parsers/rasterize.py:81` |
| BUG-010 | P0 | DDP 下 `export_best_onnx` 所有 rank 并发写同一 ONNX/sidecar | tools | `tools/train.py:280-318,400-401` |
| BUG-011 | P1 | YOLOv9 PGI 辅助头作用在 stride 8 特征却按 stride 4 监督 | models | `detectors/yolov9.py:70,80`；`configs/detection/yolov9_synthetic.yaml:36-42` |
| BUG-012 | P1 | det 真实数据 37.9% GT 为自动标注（pred_score）且训练不过滤 | data | `project/data/det` 624/1646 JSON；`data/parsers/labelme.py:285-334` |
| BUG-013 | P1 | 真实数据近重复跨 split，切分器无 group/session 能力 | data | `data/spec/split.py:290-320,623-631`；真实数据目录结构（同帧多相机/连续帧） |
| BUG-014 | P1 | seg `ignore_index=255` 空转 + `__background__` 计入 mIoU（指标偏乐观） | data/metrics | `data/dvx_dataset.py:255`；`metrics/segmentation.py:78-88`；CHANGELOG 已知边界 |
| BUG-015 | P1 | DETR/DINO/YOLOv10/CenterNet/MaskFormer 损失未按 batch 归一化 | models | `losses/detection/losses.py:585-627,717-729,793-819,919-952`；`losses/segmentation.py:146-148` |
| BUG-016 | P1 | 多尺度可变形注意力对 (level,point) 双 softmax，权重不归一化 | models | `layers/deformable_attention.py:64-65,126-127` |
| BUG-017 | P1 | GRN 公式错误（缺 identity、beta 乘性），零初始化时支路输出 0 | models | `layers/grn.py:24-37`；`layers/convnextv2.py:39` |
| BUG-018 | P1 | Swin/SwinV2 shifted-window 无 attention mask、WindowAttention 无相对位置偏置 | models | `layers/window_attention.py:24-34`；`backbones/swin.py:93-106` |
| BUG-019 | P1 | CenterNet focal 负样本权重 (1-hm)^5 且按全图 mean | models | `losses/detection/losses.py:804-811` |
| BUG-020 | P1 | CircleLoss softplus 拆分/alpha 未 detach/cos 归一化启发式 | models | `losses/classification.py:126-138` |
| BUG-021 | P1 | ViT 非方形输入崩溃或静默打乱 token 空间 | models | `backbones/vit.py:88-92` |
| BUG-022 | P1 | PANet 自底向上不支持相邻层同 stride → 与 Swin 等组合崩溃 | models | `necks/panet.py:65-67` |
| BUG-023 | P1 | 多尺度检测头未声明 input_style；strides 与层数无校验（多崩/少静默丢层） | models | `detectors/base.py:61-71`；`detectors/fcos.py:88`、`yolo.py:75` |
| BUG-024 | P1 | Mask2Former 只用 PixelDecoder 最细层 → 其余 fpn 为死参数，DDP 下中断 | models | `necks/pixel_decoder.py:27-39`；`heads/segmentation/mask2former.py:70-73` |
| BUG-025 | P1 | AdaFace 在 batch=1 时 std()=0 → NaN | models | `heads/classification/adaface.py:42` |
| BUG-026 | P1 | Mask2Former 全背景 mask 的 -inf attn_mask 产生 NaN | models | `heads/segmentation/mask2former.py:136-143,172-174` |
| BUG-027 | P2 | MaskFormer/Mask2Former `semantic_logits` 语义不一致（一个未 sigmoid） | models | `maskformer.py:77-83` vs `mask2former.py:88-98` |
| BUG-028 | P1 | resume 后 history.csv/best_metrics.csv 覆盖、best_epoch 变相对下标 | training | `trainer.py:1139-1185`；checkpoint 不含 history |
| BUG-029 | P1 | EarlyStopping 从磁盘恢复 best 在 DDP/compile 下静默不加载；非 rank0 不恢复 | training | `callbacks/early_stopping.py:45-47,100-115` |
| BUG-030 | P1 | `tools/train.py` 对 metrics/loss 的 YAML list 配置 `dict(list)` 崩溃（文档承诺可用） | tools | `tools/train.py:258-268`；`docs/metrics.md` |
| BUG-031 | P2 | 合成数据 PNG 在共享 work_dir 下多 rank 并发写 | tools | `tools/train.py:96-105` |
| BUG-032 | P2 | DistributedSampler 未 drop_last：padding 复制样本、val 指标口径偏移 | training | `trainer.py:497-524` |
| BUG-033 | P2 | resume RNG：rank0 状态广播所有 rank、worker RNG 未保存 | training | `trainer.py:903-943,1106-1107` |
| BUG-034 | P2 | EMA 在累积窗口内按 micro-batch 更新（等效 decay^accum） | training | `callbacks/ema.py:83-99`；`trainer.py:726-730` |
| BUG-035 | P2 | one_cycle 语义不匹配/compile 降级承诺只覆盖构造期/scheduler monitor 静默不 step | training | `optim/schedulers.py:77-87`；`trainer.py:541-545,638-645` |
| BUG-036 | P1 | LinearEvalTask 无默认指标 + monitor=val_accuracy → 永不产出 best | training | `tasks/linear_eval.py:45-48`；`configs/classification/linear_eval.yaml:49` |
| BUG-037 | P1 | 分类指标 num_classes=None 时跨 batch 类空间不增长 → 静默错算或 reshape 崩 | metrics | `metrics/classification.py:56-67` |
| BUG-038 | P2 | Panoptic 匹配用 >=0.5（定义要求 >0.5）；SQ 口径待核 | metrics | `metrics/panoptic.py:130-138,165-167` |
| BUG-039 | P2 | MaskAP 逐检测存全分辨率 bool 掩码 + 12 次全量重算 → 内存/耗时爆炸 | metrics | `metrics/segmentation.py:179-241` |
| BUG-040 | P2 | torchmetrics 后端把 -1 哨兵当指标返回 | metrics | `metrics/detection.py:137-143` |
| BUG-041 | P2 | 多标签任务套分类指标：广播无意义或 IndexError | metrics | `metrics/classification.py:50-54`；`tasks/multi_label.py:73-76` |
| BUG-042 | P1 | dynamo 导出未切 eval → 训练态 BN/Dropout 写进 ONNX | export | `export/onnx_exporter.py:238-261`（trace 分支 :262-275 才包 eval） |
| BUG-043 | P1 | letterbox/padding 无法反变换（PreprocessMeta 无 offset；BoxSyncPad 不写 meta） | inference | `inference/preprocess.py:453-476`；`data/transforms/geometric.py:224-238` |
| BUG-044 | P1 | MaskFormer full/实例-全景分割走 `tools/infer.py` 崩溃（dict 输出） | inference | `inference/predictors.py:476-487`；`models/segmenters/base.py:109-110` |
| BUG-045 | P2 | 导出 sidecar 的 preprocess mean/std 来自未消费的 `data.mean/std`，与训练实际不一致 | export | `tools/export.py:162-166` vs `data/transforms/__init__.py:98-149` |
| BUG-046 | P2 | verify(num_samples=0) 假通过；自定义 output_names 时 output_path_map 错位 | export | `export/onnx_exporter.py:210,216,287-303,443-449` |
| BUG-047 | P2 | infer.py 输出按 stem 平铺覆盖/不读 cfg.task 阈值/无 schema 校验 | inference/tools | `tools/infer.py:131-143,156-160,199-208` |
| BUG-048 | P1 | 公开数据集预设类别 id 未重映射（COCO 1..90/Cityscapes labelIds/ADE20K 偏移） | data | `data/presets.py:167-175,292,325-326` |
| BUG-049 | P1 | config schema 不校验 model/data/loss/metrics 子键 → 拼写错误静默失效 | config | `config/schema.py:181-190` |
| BUG-050 | P2 | 配置键未接线/误告警：checkpoint.filename 等、training.pretrained_backbone | training/config | `config/schema.py:62`；`training/builder.py:23-31`；`tools/train.py:381` |
| BUG-051 | P2 | split_result 陈旧下标只查越界；det stratify=class 静默退化随机 | data | `data/dvx_dataset.py:326-358`；`data/spec/split.py:639-648` |
| BUG-052 | P2 | 图像与 JSON 尺寸不一致无校验；check_dataset 只统计不判定 | data/tools | `data/parsers/labelme.py:408-445`；`tools/check_dataset.py:141-142,594-602` |
| BUG-053 | P2 | 异常族声明未用（RegistryError/ExportError）且 registry 抛裸异常 | core | `errors.py:51-99`；`registry.py:54,80-82,109,138` |
| BUG-054 | P1 | 文档与实现口径冲突：rank≠0 的 `val_*` 恒为 0（仅 task 指标成立）、`training.callbacks`/`gradient_clip_value` 配置无效 | docs/config | 见 `docs/_plan/p1-digest.md` §F |
| BUG-055 | P2 | `ema_last.pt` 无 rank0 守卫（DDP 多 rank 竞争写） | training | `callbacks/ema.py:117-123` |

## 6. 审计背景速览（写文档时引用）

- **总体判断**：工程基础设施成熟（197 py/25,337 行、88 测试文件、契约/门禁/DVX 数据层完备），但「正确性证据」不足：GPU/DDP/AMP 在 CPU CI 零覆盖；真实数据只有 1-epoch 冒烟；4 套工业数据（cls 2210 / det 1646 / multicls 2458 / seg 766，仓库外只读）。
- **方法论风险**：真实数据近重复跨 split、det 37.9% 伪标签、seg 背景类计入 mIoU（对应 BUG-012/013/014）。
- **已知缺口**：多任务推理/导出缺失、ORT/TensorRT 运行时未实现、letterbox 反变换、DVX 未注册 DATASETS、`seg_mode: query` 未实现（P2 由 todo/unimplemented 汇总，编号 `LIM-xxx` 自增）。
- **依赖关系**：`docs/domain/README.md`、`docs/contracts/00-conventions.md`、`docs/decisions/README.md` 已存在，可就地更新（属于各自 owner 范围）。
