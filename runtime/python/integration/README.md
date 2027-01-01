# dvx-runtime 干净运行端联测（integration）

> 状态: 生效（S2 五类实现/自测与 task-59 五类干净环境证据已完成；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权））
> 受众: 维护者 / 交付验收
> 更新触发: 锁文件、wheel 安装方式、`clean_check.py` 检查项或构包器运行绑定变化时
> 相关: [运行端 README](../README.md)、[S2 切片 1 报告](../../../../delivery-evidence/S2/implementation/slice1/REPORT.md)、[task-59 五类集成证据报告](../../../../delivery-evidence/S2/implementation/integration/task-59/REPORT.md)、[S2 契约](../../../docs/contracts/11-model-package-runtime.md)

本目录是**仓外闭环的可复现入口**：验证 `dvx-runtime` wheel 在一个只安装锁定依赖、
不含 torch/torchvision/dvisionix/onnx/Pillow 的 CPython 3.11 venv 中，能读取构包器
生成的只读模型包，并在与 PT 参考、不同 batch 大小和损坏输入下保持契约行为。

> **当前证据状态**：本 README 与 `clean_check.py` 最初为 S2 切片 1（分类/检索）编写，
> 脚本行为未改；**五类（分类/检测/分割/多任务/检索）的真实干净环境证据已由 task-59
> 完成**并留证在 `delivery-evidence/S2/implementation/integration/task-59/`：最终 wheel
> `dvx_runtime-0.1.0-py3-none-any.whl` SHA-256
> `05f120353e0ca08d9d678c765735d34208402643711c755cf3cb0edc21243692`（81534 B），干净
> venv `venv-clean-final`（无 torch/torchvision/dvisionix/onnx/PIL；仅锁版依赖 +
> headless OpenCV 5.0.0.93 + ORT 1.31.0 CPU），7 个真实包（五类代表 + detection-explicit/
> detection-empty）`verified: true`、移动前后 tree 不变；PT↔ORT 7/7（raw 最大差 0 /
> 2.98e-8 / 2.46e-7，结果最大差 3.81e-6）；golden `input.f32le` 与 PT 预处理逐字节相等
> 7/7；CLI 7/7；拒绝矩阵运行端 78/78、构包器 14/14；性能仅观测（冷启动 P50
> 263.6–320.3 ms、run B4 P50 2.28–7.77 ms、predict5 B4 P50 4.99–44.64 ms、吞吐
> 112.0–1001.4 图/s、冷峰值 RSS P50 101.9–134.8 MB）。**未验证项见 task-59 报告
> §What I did not verify**（如真实图仅运行端 B=1 vs B=4 smoke、运行端预处理中间张量无
> 公开导出、detection tie 完整候选重放沿用 task-63 reference、性能仅一次本机观测）。
> **该证据不构成最终验收**；切片 2 提前审查 task-65 NEEDS_CHANGES 的 P1/P3-1/P3-2 已由
> task-66/67/68 修复，task-69 差异复审 PASS（仅 task-66/67 范围），P3-3 文档命令由
> task-70 修复；最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；3 项 P3 由 lead 记录处置；未验证项见报告）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。

`clean_check.py` 不是发行物：它只被本目录 README/仓外证据脚本调用，不进入
`dvx-runtime` wheel 或主包 wheel/sdist。

## 1. 准备干净运行 venv（Python 3.11）

需要的输入：

- 与 `runtime/python/locks/linux-x86_64-cp311.txt` 摘要一致的 wheelhouse（含
  numpy、opencv-python-headless、onnxruntime、flatbuffers、protobuf、packaging、
  sympy、mpmath；**不含** GUI 版 `opencv-python`）；
- 由 `runtime/python` 构建出的本地 `dvx_runtime-<version>-py3-none-any.whl`。

```bash
# 1) 干净 venv（显式 CPython 3.11；不要 --system-site-packages）
/path/to/python3.11 -m venv /path/to/clean-venv
/path/to/clean-venv/bin/python -m pip install --disable-pip-version-check --upgrade pip

# 2) 完全离线、带哈希安装运行依赖（wheelhouse 自行准备；不联网）
/path/to/clean-venv/bin/python -m pip install \
  --no-index --find-links /path/to/wheelhouse --only-binary=:all: --require-hashes \
  -r runtime/python/locks/linux-x86_64-cp311.txt

# 3) 安装本地运行端 wheel（摘要单独记录）
/path/to/clean-venv/bin/python -m pip install --no-deps \
  /path/to/dist/dvx_runtime-0.1.0-py3-none-any.whl
```

自检（必须全部满足）：

```bash
/path/to/clean-venv/bin/python -I -B -c "
import importlib.util as u, sys
import dvx_runtime, onnxruntime
print(sys.version_info[:2], dvx_runtime.__file__, onnxruntime.__version__)
assert importlib.util.find_spec('torch') is None
assert importlib.util.find_spec('dvisionix') is None
"
/path/to/clean-venv/bin/python -I -B -m pip list --format=freeze
```

## 2. 构包（项目 conda 环境，构包器绑定干净解释器）

构包器只认环境变量 `DVX_RUNTIME_PYTHON`，必须是**绝对路径**；构包结束前会用该
解释器执行 `python -I -B -m dvx_runtime verify <staging>`，失败不发布。下例为分类
与检索（切片 1 两路线）；检测/分割/多任务分别需要 `--classes` 单表/单表/`heads` 有序
头表（五类路线与参数见 [S2 契约](../../../docs/contracts/11-model-package-runtime.md) §6）：

```bash
export DVX_RUNTIME_PYTHON=/path/to/clean-venv/bin/python
python tools/build_model_package.py \
  --config configs/classification/demo_synthetic.yaml \
  --checkpoint /path/to/classification.pt \
  --classes /path/to/classes.json \
  --output /path/to/new-packages/classification
python tools/build_model_package.py \
  --config /path/to/retrieval-slice1.yaml \
  --checkpoint /path/to/retrieval.pt \
  --output /path/to/new-packages/retrieval
```

成功时 stdout 只有一行 JSON 摘要（库日志改道 stderr）；`--output` 必须是新目录。

## 3. 运行端 CLI 冒烟（干净 venv，任意 cwd）

```bash
CLEAN=/path/to/clean-venv/bin/python
PKG=/path/to/new-packages/classification

$CLEAN -I -B -m dvx_runtime describe "$PKG"          # 输出与 manifest.json 相同的单行 JSON
$CLEAN -I -B -m dvx_runtime verify "$PKG"            # {"kind":"dvx_verification","schema_version":1,"passed":true,"case_count":4}
$CLEAN -I -B -m dvx_runtime predict "$PKG" /path/to/image.png --output /tmp/pred.json
```

成功时 stdout 单 JSON + `\n`、stderr 为空、退出码 0；失败时 stdout 为空、诊断只在
stderr、退出码 1（参数错误 2）。`--output` 已存在或被拒绝时不覆盖、不留临时文件。

## 4. 闭环与交叉对照（`clean_check.py`）

```bash
$CLEAN -I -B runtime/python/integration/clean_check.py \
  --package /path/to/new-packages/classification \
  --package /path/to/new-packages/retrieval \
  --report /path/to/clean-check-report.json
```

脚本只依赖标准库、NumPy、OpenCV、onnxruntime 与已安装的 `dvx-runtime` wheel；它
**独立实现**预处理、softmax/topk 与 embedding_identity 解码，再与 PT 黄金数据、ORT
raw 输出和运行端结果交叉比较：

- 环境：CPython 3.11；`dvx_runtime` 来自 site-packages；禁用模块
  `torch/torchvision/dvisionix/onnx/PIL` 不可发现；无 GUI OpenCV；ORT 仅 CPU；
  实装发行物与包 `manifest.dependencies.distributions` 一致；
- CLI：`describe` 与 `verify` 的 JSON 文档、stderr 为空、退出码 0；
- 每个黄金用例：独立预处理结果与 PT 输入张量**逐值相同**；ORT raw vs PT 黄金 raw
  在固定容差内；PT 期望结果 vs 独立解码、vs `session.predict` 在容差内；
- `B=1..4`：逐张图单跑 raw 作为参照，与其他 batch 的 raw/结果/索引/`original_hw` 比较；
  5 图默认 `batch_size=4` 覆盖 4+1；`predict([]) == []`；`close()` 幂等且关闭后拒绝；
- 拒绝用例（在临时副本上构造，必须抛 `DVXRuntimeError`，不得抛原生异常）：
  图文件校验和、额外文件、缺文件、符号链接、清单路径越界（`../`）、清单非法 JSON、
  缺清单、类表为空、依赖版本不符、图字节非法、样例 schema 不符。

成功时 `status="passed"`、退出码 0，报告给出 `max_abs_diff`（raw/结果/批处理）、
`batches`、`default_batch`、`image_count` 与拒绝用例阶段清单。任何不一致都以
非零退出并在 stderr 给出诊断。

构包侧拒绝（缺失/相对/不存在的 `DVX_RUNTIME_PYTHON`、未实现路线、缺 `--classes`、
检索传 `--classes`、输出已存在/父目录不存在、坏 checkpoint 等）需要项目环境里的
`--config/--checkpoint` 与构包器导入，不能在本 venv 执行；由
`tests/test_tools/test_s2_package_cli.py` 与仓外 `scripts/run_chain.py` 覆盖。

## 5. 复现说明

- 包可整体移动/复制到其他目录后运行；`verify` 使用 load 时已按 checksums 校验并保存
  在内存中的图像字节，不依赖 cwd 或原路径。
- `clean_check.py` 只读输入包；所有损坏副本与 CLI cwd 都在系统临时目录内创建。
- `clean_check.py` 仍要求分类/检索各提供一个包（脚本只检查这两种任务，未随切片 2 改动）；
  `--report` 可选。五类完整干净环境证据由 task-59 的仓外脚本（`scripts/`）留证。
- 需要从仓库根之外的任意 cwd 运行时，请传脚本的绝对路径与包目录绝对路径。
