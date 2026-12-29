# 测试规则（testing-rules）

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 修改 `pyproject.toml` 的 pytest 配置、markers、CI 门禁、E2E/KNOWN_BROKEN 机制或测试组织方式时必须同步本页
> 相关: `DR-TEST-01`–`DR-TEST-08`、`ADR-0011`、`ADR-0015`、`BUG-001`/`002`（fixed）、`BUG-073`/`081`（open）、[docs/todo/status.md](../todo/status.md)、[AGENTS.md](../../AGENTS.md#6-pr-前检查清单)

测试在本项目里不是「跑绿就行」：v1.0.0 曾出现「286 条测试全绿、三个官方配置无法训练」的情况。本页规定标记、环境守卫、门禁机制与断言质量要求，避免再出现「测试全绿但功能不可用」。

## 1. 规则总表

### 1.1 测试分层与 markers（`DR-TEST-01` 的实体）

`pyproject.toml:162-173` 注册 5 个 marker 并启用 `--strict-markers`：

| marker | 含义 | 是否进 CPU CI |
|---|---|---|
| `unit` | 纯单元测试，无外部依赖 | 是 |
| `integration` | 组件装配级（构建 task/loss/trainer 等） | 是 |
| `slow` | 耗时（官方配置端到端门禁）；`-m "not slow"` 跳过 | 全量 job 跑，快跑 job 跳过 |
| `cuda` | 需要 CUDA 设备 | 跳过（`skipif` 双保险） |
| `ddp` | 需要多进程/多卡分布式环境 | 部分跑（CPU gloo 用例），GPU 用例跳过 |

「测试文件会说话」比「测试注释会说话」可靠：新文件先选 marker，再写用例。

**测试文件组织**（新增用例放对目录，否则门禁选择器会漏掉它）：

| 目录/文件 | 覆盖范围 | 典型 marker |
|---|---|---|
| `tests/test_architecture/` | 分层检查器自测 + 仓库 0 违规 | `unit` |
| `tests/test_models/` | 骨干/头/层/loss/解码正确性/AMP 数值 | `unit` / `cuda` |
| `tests/test_data/` | DVX spec/scan/split/dataset/transforms/真实数据验收 | `unit` / `integration` |
| `tests/test_training/` | Task/Trainer/回调/checkpoint/resume/DDP/契约（P2 增 `test_ddp_sampler.py`、`test_ddp_synthetic_data.py`、`test_resume_rng.py`、`test_ema_accumulate.py`、`test_ema_last_rank0.py`、`test_scheduler_semantics.py`） | `unit` / `integration` / `ddp` / `slow` |
| `tests/test_metrics/`、`test_inference/`、`test_export/` | 指标、推理、导出的行为与契约（P2 增多标签/全景/MaskAP/torchmetrics 哨兵、infer/sidecar/export 异常族契约用例） | `unit` / `integration` |
| `tests/test_registry/` | 注册表注册/选择器/异常族（P2 增 `test_exceptions.py`） | `unit` |
| `tests/test_config/`、`tests/test_data/` | 配置键接线/子键校验、切分指纹/尺寸校验（P2 增 `test_config_key_wiring.py`、`test_split_fingerprint.py`、`test_image_size_check.py`） | `unit` / `integration` |
| `tests/test_e2e_configs.py` | 官方配置 1-epoch 端到端 | `integration` + `slow` |
| `tests/test_model_contracts.py` | decode 统一签名门禁 | `unit` |
| `tests/test_packaging.py` | wheel 载荷/干净安装 | `integration` |

### 1.2 规则总表

| ID | 规则（可执行判断） | 原因 | 代码位置 | 检查方式 | 状态 |
|---|---|---|---|---|---|
| `DR-TEST-01` | 每个测试文件/用例必须带已注册 marker；未注册 marker 直接 collect 失败 | 拼错 marker 会被静默忽略，分层筛选失效 | `pyproject.toml:165-173`；`tests/conftest.py:12-13` | `--strict-markers`（CI 默认） | 生效 |
| `DR-TEST-02` | CUDA 用例必须「`pytest.mark.cuda` + `skipif(not cuda)` 双标记」；可选依赖用 `pytest.importorskip` | 单靠 marker 不会跳过；单靠 skipif 无法按 marker 筛 | `tests/test_training/test_gpu_availability.py:38,77-78,108-109,157-158` | 人工评审 + CI skip 数 | 生效 |
| `DR-TEST-03` | `ddp` marker 不得默认「必须 2+ GPU/torchrun」；CPU gloo 双进程用例必须保留（P2 新增的 DDP 语义——合成数据仅 rank0 生成、sampler drop_last、per-rank RNG、EMA 仅 rank0 写、one_cycle/compile 同步——均有 CPU gloo 2 rank 用例） | 否则 DDP 核心逻辑在 CI 零覆盖；GPU 专属路径（NCCL/N 卡）只是补充形态 | `tests/test_training/test_ddp_cpu.py:1-14,28,120`、`test_ddp_sampler.py`、`test_ddp_synthetic_data.py`、`test_resume_rng.py`、`test_ema_last_rank0.py`、`test_scheduler_semantics.py`；对照 `tests/test_training/test_ddp_smoke.py:18-29` | CPU CI 运行 `test_ddp_cpu.py` 等 gloo 用例 | 生效 |
| `DR-TEST-04` | 测试禁止访问网络、禁止依赖/修改 `project/data`；真实数据用例必须能 skip | CI 无网络/无数据；数据只读 | `tests/test_data/test_acceptance_real_data.py:1-20,105`；`tools/train.py:197`（download 默认 False） | CI 稳定运行 | 生效 |
| `DR-TEST-05` | E2E 自动发现 `configs/**` 可训练配置；已知不可训练配置进 `KNOWN_BROKEN` 并带 `xfail(strict=True)` | 新增配置自动进网；修复后 strict xfail 变成 XPASS 强制清理 | `tests/test_e2e_configs.py:40-110,157-191` | E2E 门禁本身 | 生效 |
| `DR-TEST-06` | 确定性：固定 seed/确定性数据；断言必须锁定**行为**（值/对应关系/产物），不得只断言「构建成功」 | `is not None` 式断言曾让三个不可训练配置长期存活 | `tests/test_models/test_decode_correctness.py:1-40`；`tests/test_e2e_configs.py:1-18` | 人工评审 | 生效 |
| `DR-TEST-07` | PR 门禁：ruff/black 阻断、pytest 全量 + 覆盖率门槛阻断（阈值见 `.github/workflows/ci.yml`）、mypy 信息性；CI 矩阵 3.10/3.11/3.12；**缺口**：覆盖率只统计 `dvisionix`（`tools/` 不在门禁）、`benchmark.py` 零测试、`hparam_search.main` 无测试、CI 基线数字与 status 口径待统一（`BUG-073`/`081` open） | 门禁口径与基线必须唯一；工具入口不在覆盖率内会让 CLI 回归不可见 | `.github/workflows/ci.yml:44-86`；`pyproject.toml:151-152`；`AGENTS.md` 第 6 节；`docs/todo/status.md` | CI | 生效（缺口 `BUG-073`/`081` open） |
| `DR-TEST-08` | 测试纪律：不删除测试；新增 skip/xfail 必须在用例内写原因并登记；临时文件用 `tmp_path`；训练产物不得落仓库；**P2 新增测试沿用**：单测 + CPU gloo 2 rank +（GPU 专属）双标记 + `tmp_path` + 真实数据只读 skip；不新增网络依赖 | 删除/静默 skip 会让覆盖悄悄退化；P2 新 DDP/EMA/合成数据路径必须可复现且不写仓库 | `AGENTS.md` 第 4/6 节；`pyproject.toml`（无 filterwarnings 抑制）；`tests` 全量使用 `tmp_path` | PR 评审 | 生效 |

## 2. 规则详情

### DR-TEST-01 markers 唯一 + `--strict-markers`

| 字段 | 内容 |
|---|---|
| 规则 | 只允许使用 `unit`/`integration`/`slow`/`cuda`/`ddp` 五个 marker；新增 marker 必须先注册到 `[tool.pytest.ini_options].markers` 再使用；`--strict-markers` 必须保持开启（不得为了跑通而删掉）。 |
| 原因 | 未注册 marker 在默认模式下只是 warning，`-m` 过滤会静默筛不到；strict 模式让拼写错误立即失败。 |
| 代码位置 | 实现：`pyproject.toml:166`（`addopts = "--strict-markers"`）、`:168-172`（5 个 marker）；说明 `tests/conftest.py:12-13`。消费：CI `pytest tests -q` 与 `-m "not slow"`。 |
| 检查方式 | CI 每次运行即校验；新增 marker 时人工确认注册。 |
| 违反后果 | 分层筛选失真（`-m "not slow"` 实际没跳过）、CI 时间失控。 |
| 关联 | `DR-TEST-07`、`ADR-0011`。 |

### DR-TEST-02 CUDA 双标记与 importorskip

| 字段 | 内容 |
|---|---|
| 规则 | 任何需要 CUDA 的用例必须同时：①标 `@pytest.mark.cuda`（便于按环境筛选）②`@pytest.mark.skipif(not torch.cuda.is_available(), ...)` 或在 fixture 里跳过（保证无 GPU 时不失败）；可选依赖（torch/timm/onnx/onnxruntime/albumentations/onnxscript）一律用 `pytest.importorskip(...)`，并写清缺什么。 |
| 原因 | marker 只是标签、不会自动跳过；CI 装的是 CPU-only torch，双标记才能在无 GPU 环境绿、在有 GPU 环境真跑。 |
| 代码位置 | 实现：`tests/test_training/test_gpu_availability.py:38`（`needs_cuda = pytest.mark.skipif(...)`）、`:77-78,108-109,157-158`（双标记）；`tests/test_models/test_amp_numerics.py:49,104-105` 同模式；`importorskip` 示例 `tests/test_models/test_detectors.py:8`、`tests/test_export/test_onnx_export.py:106`、`tests/test_data/test_transforms.py:127`。消费：CI 的 skip 统计（基线见 `docs/todo/status.md`）。 |
| 检查方式 | 人工评审新用例；CI 跳过数异常时排查。 |
| 违反后果 | 无 GPU 时 CI 红（或本地误导）；有 GPU 时用例又被跳过 → GPU 路径零覆盖。 |
| 关联 | `DR-TEST-03/07`、`ADR-0011`。 |

### DR-TEST-03 ddp marker 含 CPU gloo（非必须 GPU/torchrun）

| 字段 | 内容 |
|---|---|
| 规则 | `ddp` marker 的语义是「需要多进程分布式环境」，**不是**「需要 2+ GPU」；必须保留至少一个 CPU gloo 双进程用例（可无 GPU、无 torchrun）覆盖 DDP 聚合/指标逻辑；GPU 多卡冒烟用例可以另外用 `skipif(device_count<2)` + `skipif(RANK/WORLD_SIZE missing)` 跳过，但不得成为 DDP 唯一覆盖。 |
| 原因 | DDP 的 all_gather/指标聚合错误（`BUG-002` 类）在单进程测不出来；若 DDP 只有 GPU+torchrun 用例，CPU CI 对分布式逻辑就是零覆盖。 |
| 代码位置 | 实现：`tests/test_training/test_ddp_cpu.py:1-14`（docstring 说明 CPU gloo 价值）、`:28`（`pytestmark = pytest.mark.ddp`）、`:113-131`（`mp.spawn` + gloo init + `strategy="ddp"`）、`:185-235`（单进程 vs 双进程指标一致/全局指标用例）；对照 `tests/test_training/test_ddp_smoke.py:18-29`（GPU+torchrun 双 skipif）。 |
| 检查方式 | CPU CI 实际运行 `test_ddp_cpu.py` 及 P2 新增 gloo 用例（`test_ddp_sampler.py`、`test_ddp_synthetic_data.py`、`test_resume_rng.py`、`test_ema_last_rank0.py`、`test_scheduler_semantics.py`）；`docs/todo/status.md` 的 CI 基线把 ddp smoke 计入 skip。 |
| 违反后果 | DDP 回归只能在有 GPU 的机器上发现；「CI 全绿」不代表多卡正确。P2 的 DDP 语义（drop_last、per-rank RNG、合成数据 rank0、EMA rank0 写、one_cycle/compile 同步）都必须保留 CPU gloo 覆盖（2 卡 NCCL 真机只作补充，记录见 status.md）。 |
| 关联 | `DR-TEST-02/07`、`DR-TRAIN-07/08/13`、`ADR-0011`、`ADR-0015`。 |

### DR-TEST-04 禁网络/外部数据 skip/不得改 project/data

| 字段 | 内容 |
|---|---|
| 规则 | 测试不得发起网络请求（不下载数据集/权重/ONNX 依赖）；不得写入或修改 `project/data/`；依赖 `project/data` 的真实数据用例必须用 `skipif`/fixture 在数据缺失时跳过并说明原因与查找顺序；测试数据一律现场造（`tmp_path` + numpy/cv2）或使用仓库内小样本。 |
| 原因 | CI 无网络、无 4 套工业数据；`project/data/` 是仓库外只读资源，写入会污染真实数据。 |
| 代码位置 | 实现：`tests/test_data/test_acceptance_real_data.py:1-20`（不依赖 DVXDataset、不修改数据）、`:104-130`（`DVX_DATA_ROOT` → 仓库内 → 仓库同级，找不到 skip）；官方预设 `download` 默认 False（`tools/train.py:197`、`data/presets.py`）；`tests/test_data/test_dvx_*.py` 全部用 `tmp_path` 现造夹具。消费：CI CPU 环境的 skip 基线（`docs/todo/status.md`）。 |
| 检查方式 | CI 在无网络、无 `project/data` 环境跑通；数据用例 skip 数与基线一致。 |
| 违反后果 | CI 挂起/失败；真实数据被测试改写；本地与 CI 结果不可复现。 |
| 关联 | `DR-TEST-08`、`ADR-0011`。 |

### DR-TEST-05 E2E 自动发现 + KNOWN_BROKEN xfail(strict)

| 字段 | 内容 |
|---|---|
| 规则 | `tests/test_e2e_configs.py` 必须**自动发现** `configs/` 下所有可训练配置（排除 `TEMPLATE_CONFIGS` 与 `configs/datasets/`、`configs/examples/` 目录），对每个配置真实执行 `tools/train.py` 的 `main()` 跑 1 epoch 并断言产物；已知不可训练配置只能放进 `KNOWN_BROKEN`，且对应参数必须带 `pytest.mark.xfail(strict=True)`（修复后 XPASS → 失败，强制移除条目）；不得用 try/except 吞异常。 |
| 原因 | 手动维护「配置清单」会漂移；strict xfail 让豁免自动过期；吞异常会让「配置不可训练」重新隐形。 |
| 代码位置 | 实现：`tests/test_e2e_configs.py:40-45`（模板配置排除）、`:52`（非训练目录）、`:54-59`（`KNOWN_BROKEN` + strict 说明）、`:62-81`（自动发现）、`:84-94`（xfail strict）、`:98-110`（发现逻辑自检：非空 + 三任务域覆盖）、`:157-191`（真实训练 1 epoch + 产物断言）。 |
| 检查方式 | E2E 门禁本身；新增配置无需改测试即自动纳入（这是设计目标）。 |
| 违反后果 | 新配置「注册了但跑不起来」无人发现；豁免条目永久残留。 |
| 关联 | `DR-MODEL-02`、`DR-CFG-07`、`ADR-0011`。 |

### DR-TEST-06 确定性/断言质量

| 字段 | 内容 |
|---|---|
| 规则 | 涉及随机性的用例必须固定 seed 或使用确定性数据（常量 logits/固定标签序列）；断言必须锁定可观察行为：具体数值范围/相等关系、输入输出对应关系、产物内容或结构；**禁止**只断言「对象非 None / 能构建 / 不抛异常」作为门禁测试的全部内容。测试因环境差异需要容差时用 `pytest.approx(abs=...)` 并说明理由。 |
| 原因 | `is not None` 式断言曾让 centernet/yolov10/simclr 三个不可训练配置长期「测试全绿」；解码索引错的用例也只断言 shape，导致标签/框错位长期存在（`ADR-0009`、`ADR-0011`）。 |
| 代码位置 | 示例（正确）：`tests/test_training/test_ddp_cpu.py:60-95`（确定性数据集+常量模型+可解析期望值）、`tests/test_e2e_configs.py:119-149`（合成数据可复现/不重叠）、`tests/test_models/test_decode_correctness.py:17-40`（受控输入锁定 label/box 对应）。反例（历史）：`tests/test_e2e_configs.py:1-18` 的 docstring 记录了「只断言 build_model 非空」的旧测试。 |
| 检查方式 | 人工评审（无机器门禁）；PR 评审清单要求「这个断言能抓住什么回归」。 |
| 违反后果 | 门禁形同虚设；回归只能靠用户发现。 |
| 关联 | `DR-TRAIN-05`、`DR-MODEL-13`、`ADR-0011`。 |

### DR-TEST-07 PR 门禁清单/CI 矩阵/覆盖率/信息性 mypy

| 字段 | 内容 |
|---|---|
| 规则 | 阻断性门禁：`ruff check dvisionix tools tests`、`black --check`、pytest 全量 + `--cov-fail-under=90`、wheel 构建与干净安装冒烟；信息性门禁：`mypy`（`continue-on-error`，基线见 `docs/todo/status.md`）、`pip-audit`。CI 测试矩阵必须覆盖 Python 3.10/3.11/3.12（项目 `requires-python>=3.10`）。PR 前必须跑 `AGENTS.md` 第 6 节清单（含分层检查、`check_docs.py`、`gen_docs_inventory.py --check`）。**已知缺口**：覆盖率统计 `source=["dvisionix"]`，`tools/` 不在覆盖率门禁；`benchmark.py` 无专项测试、`hparam_search.main` 无测试（`BUG-073` open）；status/CI 的覆盖率、mypy、CPU CI 基线与 dynamo 整文件跳过登记不一致（`BUG-081` open）。 |
| 原因 | 静态检查工具版本不锁定会改变判定；覆盖率高但断言弱仍然不可信（所以本页另有 `DR-TEST-06`）；mypy 在基线未清前不能阻断，否则门禁永远红；`tools/` 不在覆盖率内会让用户入口回归（如 `hparam_search` 默认写库内、`benchmark` 场景）不可见（`BUG-073`）。 |
| 代码位置 | 实现：`.github/workflows/ci.yml:1-142`（门禁顺序、版本锁定 `:28-31`、矩阵 `:65-68`、覆盖率 `:81-83`、mypy `continue-on-error` `:53-57`）；`pyproject.toml:133-149`（mypy 配置与基线说明）；`AGENTS.md:94-103`（PR 清单）、`:32-39`（命令）。消费：发布门禁 `release.yml` 的 `verify` job（测试 + tag-版本一致性，见 `ADR-0014` 与 `docs/todo/status.md`）。 |
| 检查方式 | CI 结果 + PR 清单人工勾选；基线数字不写在本页（见 `docs/todo/status.md`）。 |
| 违反后果 | 低质量 PR 合并；覆盖率虚高而关键路径无断言；发布门禁缺口；工具入口回归不可见（`BUG-073`）。 |
| 关联 | `DR-TEST-01/02/03`、`ADR-0010`、`ADR-0011`、`BUG-073`/`081`（open）、`docs/todo/status.md`。 |

### DR-TEST-08 测试纪律（不删测试/skip 写原因/tmp_path/产物在库外）。

| 字段 | 内容 |
|---|---|
| 规则 | 不得删除既有测试（要删必须说明覆盖已被何处替代并登记）；新增 `skip`/`xfail` 必须在用例内写明原因（`reason=` 具体到环境/缺陷 ID）并登记到 `docs/todo`；临时文件/目录用 `pytest` 的 `tmp_path`/`tmp_path_factory`，不得写到仓库内；训练/导出产物必须落在 `tmp_path` 或库外 workdir；测试结束不得留下全局状态（logger handler/环境变量/进程组要清理）。 |
| 原因 | 静默 skip 与删除测试会让覆盖无声退化；仓库内临时产物会进入 `git status`/打包；全局状态泄漏会让用例顺序相关。 |
| 代码位置 | 实现：`AGENTS.md:76`（硬约束）、`:101`（`git status` 无未跟踪产物）；示例：`tests/test_training/test_ddp_cpu.py:147-155`（`finally` 销毁进程组）、`tests/test_training/test_workdir_resume.py:41-53`（`monkeypatch` 环境变量/`tmp_path`）、`tests/conftest.py:21-37`（路径 fixture）。 |
| 检查方式 | PR 评审；`git status` 检查；CI 通过。 |
| 违反后果 | 覆盖悄悄减少；测试互相污染；仓库出现临时产物。 |
| 关联 | `DR-TEST-04/05`、`AGENTS.md` 第 6 节。 |

## 3. 与其他规则的关系

- **与训练语义**：`DR-TEST-03` 是 `DR-TRAIN-07/13` 唯一能进 CPU CI 的验证手段；`DR-TEST-06` 的断言质量直接决定这些规则是否真被守住。
- **与模型规则**：`DR-TEST-05` 的 E2E 自动发现是 `DR-MODEL-02`（新组件成套交付）的「可运行」门禁；`test_model_contracts.py` 是 `DR-MODEL-03` 的签名门禁。
- **与产物**：`DR-TEST-08` 的「产物在库外」是 `DR-ART-01` 在测试侧的要求；E2E 断言产物存在（`history.csv`/`config.resolved.yaml`）是产物契约的弱门禁。
- **数字口径**：本页不复制测试数/覆盖率/跳过数，统一引用 [docs/todo/status.md](../todo/status.md)（全项目唯一现状数字来源）。
- **已知文档冲突（旧文档路径仅历史，均已修正）**：`docs/training_contracts.md:476`（旧版）声称 DDP「须由 torchrun 启动，且需要 2+ 张 CUDA 卡」，与本页 `DR-TEST-03`（CPU gloo 用例无需 GPU/torchrun）冲突——`BUG-054` fixed@5580b72 已修正该表述；`docs/data.md:397`（旧版）声称合成数据用「独立随机种子」，实际是 `split` 名派生的确定性种子（`tools/train.py:97-98`，P2 后合成数据由 rank0 生成 + 标记文件，种子仍按 split 派生），测试可复现性依赖后者而非 seed 配置，新文档已按此表述（`BUG-054`）。
- **P2 批次（`ADR-0015`，已随 v2.0.3 本地发布）新增测试面**：注册表/导出异常族（`tests/test_registry/test_exceptions.py`、`tests/test_export/test_export_errors.py`）、Panoptic 边界/SQ 与 COCO 对拍、MaskAP 内存/速度/数值一致、torchmetrics 哨兵、多标签指标与任务拒绝、调度器语义、EMA 累积/rank0、DDP sampler/合成数据/RNG、配置键接线、切分指纹/尺寸校验、infer CLI 契约、sidecar 归一化一致性；DDP 语义均含 CPU gloo 2 rank 回归，2 卡 NCCL 真机只作人工补充（`TD-023`、`TD-040`）。**缺口**：`tools/` 覆盖率/benchmark 测试（`BUG-073`）、CI 基线数字（`BUG-081`）、`dynamo` 整文件跳过登记（`BUG-081`）仍 open。
- **维护要求**：新增/调整 marker、门禁命令、跳过策略时必须同步本页与 `docs/architecture/04-quality-gates.md`；改动 CI 后以 `docs/todo/status.md` 的基线为准更新数字，不在其它文档复制。
- **判断标准**：当你需要「先让 CI 变绿」时，先确认不是规则本身在报警；把 fail 改成 skip/xfail 前必须在本页或 `docs/todo` 留下可审计的理由（`DR-TEST-08`）。
