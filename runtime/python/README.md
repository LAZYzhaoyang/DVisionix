# dvx-runtime — DVisionix 独立本地推理运行端（模型包 v1）

`dvx-runtime` 是一个**独立发行物**（导入名 `dvx_runtime`）：读取只读目录模型包 v1，
在图外用 cv2 + NumPy 做固定预处理/解码，用 onnxruntime CPU 执行自包含 ONNX 图。
它**不**属于 `dvisionix*` 命名空间，不改变主包依赖、默认安装、wheel/sdist 与发布流程；
运行路径不 import torch、torchvision、dvisionix、onnx Python、Pillow 或训练配置。
`import dvx_runtime` 本身**不导入** NumPy/cv2/onnxruntime：重依赖在 `load()`、CLI 与
图会话边界按需加载，任何 `ImportError`（含被屏蔽模块、缺失共享库）都包装为依赖阶段
的 `DVXRuntimeError`，不泄漏原生 `ModuleNotFoundError`；探测/加载失败不会触发自动
安装或解释器回落。

- 版本唯一来源：本目录 `pyproject.toml` 的 `[project].version`（当前 `0.1.0`），
  运行端通过 `importlib.metadata.version("dvx-runtime")` 读取，不 import 主库取版本。
- 直接依赖：`numpy==2.4.6`、`opencv-python-headless==5.0.0.93`、`onnxruntime==1.31.0`。
- 支持矩阵（切片 2 后，五类均已实现）：`classification`（入口 `predict`，
  `softmax_topk`）、`detection`（`predict`，`yolo_ltrb_nms`）、
  `segmentation`（`predict`，`semantic_argmax_nearest`）、
  `multi_task_classification`（`predict`，`routed_softmax_topk`）与
  `retrieval`（`embed`，`embedding_identity`）。解码扩展点见
  `src/dvx_runtime/_results.py::POSTPROCESSORS` 与
  `_schema.SUPPORTED_TASK_TYPES`；未知任务/参数仍明确拒绝（不伪实现解码）。
- 实现/验证状态（2027-01-01）：运行端测试 **351 passed**（task-68 后；历史：
  task-55 **330**、task-66 **343**）、ruff/black 通过（`src` + `tests`）；构包器
  **192 passed**（task-67 后；历史 task-64 **142**）+ 主打包 **7 passed**；
  独立 PT 参考（task-63）校验 passed、11 边界用例 passed；**真实五类干净运行端
  证据 task-59 已完成**（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、
  CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14；未验证项见 `task-59/REPORT.md`）。
  切片 2 提前审查 task-65 NEEDS_CHANGES 的 P1/P3-1/P3-2 已由 task-66/67/68 修复，
  task-69 差异复审 **PASS（仅 task-66/67 修复范围）**，P3-3 文档门禁命令由
  task-70 修复；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告 `delivery-evidence/S2/review/final/task-71-s2-final-review.md`）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）。**
- 本机实测范围：Linux x86-64、CPython 3.11、CPU FP32。

## 1. 安装与构建（离线锁定）

```bash
# 1) 建 Python 3.11 venv（本机：/data/lzy/Env/condaEnvs/dvisionix/bin/python3.11）
python3.11 -m venv <venv>
# 2) 仅装锁定依赖（无 hash 的锁不用于验收；必须带 --require-hashes）
<venv>/bin/python -m pip install --no-index --find-links <wheelhouse> \
    --only-binary=:all: --require-hashes -r locks/linux-x86_64-cp311.txt
# 3) 构建独立 wheel（与主包分开 outdir；不得放进主 release 的 dist glob）
python -m build --wheel --no-isolation --outdir <outdir> runtime/python
# 4) 安装本地 wheel（仍是同一个干净 venv）
<venv>/bin/python -m pip install --no-deps <outdir>/dvx_runtime-0.1.0-py3-none-any.whl
```

`locks/linux-x86_64-cp311.txt` 把发行物与精确版本钉死，并带 `--hash=sha256:...`
（每个 hash 是 clean-env 证据里实际 wheel 的 SHA-256；来源为华为云 PyPI 镜像
下载的本地 wheelhouse，摘要见 `delivery-evidence/S2/clean-env/logs/wheelhouse.sha256`）。
运行端只声明 `numpy` / `opencv-python-headless` / `onnxruntime` / `flatbuffers` /
`protobuf` / `packaging`；`sympy` / `mpmath` 只是 ORT symbolic extra 的锁闭包。
**只选一种 OpenCV 发行物**：本机裁决采用 `opencv-python-headless==5.0.0.93`（与 GUI
版同版本、向量算子逐位一致；无显示环境不会因 GUI 调用 abort）；runtime 只用
`cv2.imread`/`cvtColor`/`resize` 等无 GUI 接口。不要在同一环境同时装两个 OpenCV
wheel；若发现另一个 OpenCV 发行物版本冲突，运行端明确拒绝。
清单声明的 `dependencies.distributions` 必须**恰好**是 `opencv-python-headless`
（不同时接受 `opencv-python`）；任何已安装的 `opencv-python` 发行物即使版本不同也会
在依赖阶段被拒绝。`importlib.metadata` 读取失败包装为依赖阶段诊断。

## 2. 公共 API

```python
import dvx_runtime

s = dvx_runtime.load(package_dir)       # 校验包 v1 并创建 CPU ORT 会话（失败抛 DVXRuntimeError）
manifest = s.describe()                 # 清单深拷贝（完整 manifest 对象）
raw = s.run("predict", {"image": x})    # x: float32 [B,3,S,S] C 连续；返回 {输出名: float32 ndarray}
results = s.predict([path_or_rgb, ...], tasks=None, batch_size=4)
s.close()                               # 幂等；关闭后 run/predict 拒绝
```

- `run(entry, named_tensors)`：**只做约定检查**（名称集合、dtype=float32、C 连续、
  形状 `[B,3,S,S]`、B∈[1,4]、有限值），不偷偷转换/归一化/解码，输出同样检查
  名称、形状、dtype、有限值。`B=0` 非法；空请求用 `predict([])`。
- `predict(images, *, tasks=None, batch_size=4)`：接受有序的本地路径或 RGB uint8
  HWC 数组序列（不猜 BGR）；分批并保留末批，返回同序 `dvx_prediction` 列表。
  空序列返回 `[]` 且不执行图。`batch_size` 为整数 1–4，`bool` 被拒绝。`tasks` 仅
  `multi_task_classification` 可给（与图像等长的头名列表；每图恰一个头名，按整个
  请求对位、不广播、不按批重置，可重复；省略或 `None` 返回全部头）；非多任务
  （分类/检测/分割/检索）指定 `tasks`（含空列表）、未知头、单个字符串、长度错误
  均在推理前拒绝。
- 结果 schema v1（`dvx_prediction`，每图七键）：
  `kind, schema_version, task_type, entry, index, original_hw, result`。
  - `classification.result = {"probs": [...], "topk": [{"id","name","score"}, ...]}`，
    `probs` 为 C 个 [0,1] 概率（和按容差与 1 比较），`topk` 长度 `K=min(5,C)`，
    降分再升 ID；分数即对应概率。
  - `retrieval.result = {"embedding": [...], "feature_space": "..."}`，向量不二次
    归一化；L2 范数按容差与 1 比较。
- `DVXRuntimeError`：统一异常，带 `stage`、`entry`、`field`、`sample_index`、
  `expected`、`actual`、`hint`；`str()` 含全部上下文。

## 3. CLI

共同前缀：`python -m dvx_runtime`。成功退出 0，stdout 仅一个 UTF-8 JSON 文档 +
换行（`--output` 时 stdout 为空）；语法错误/缺参数/非法 `--batch-size` 退出 2；
包/依赖/执行/校验/路由/文件操作失败退出 1，失败时 stdout 为空、诊断走 stderr。

- `describe PACKAGE`：打印 `s.describe()` 的完整 manifest JSON 对象（不包装）。
- `verify PACKAGE`：加载并逐个执行非空包内黄金用例；全部通过才输出
  `{"kind":"dvx_verification","schema_version":1,"passed":true,"case_count":N}`
  （`case_count` 为正整数）；失败诊断带用例 ID。
- `predict PACKAGE IMAGE... [--batch-size B] [--tasks NAME...] [--output PATH]`：
  至少一个图像路径；默认 stdout 为结果列表；`--output` 为新文件路径（非格式开关），
  在已存在父目录内**原子、不覆盖**地写同一 JSON 文档到新文件，目标已存在/并发出现/
  在包内/父目录不存在/失败均不改原件、不遗留半份文件；输出目标不支持 no-replace
  原子发布时明确失败（不退回覆盖式写入）。`--tasks` 对非多任务是推理前路由错误
  （退出 1）；`--tasks` 无值属缺参数（退出 2）。

## 4. 模型包 v1 与校验顺序

一个包每目录一个任务、一张自包含标准 ONNX 图、一个入口；不解压、不联网、不执行
包内代码。文件闭集：

```text
manifest.json                      checksums.json
graphs/model.onnx
resources/classes.json             # 前四类必须有；检索为空且无该文件
verification/cases.json
verification/images/<id>.png       # 仅新生成合成非方图
verification/<case-id>/input.f32le
verification/<case-id>/raw/<output-name>.f32le
verification/<case-id>/expected.json
```

读取文件使用 `O_NOFOLLOW` 打开并核对普通文件；`Package.root` 规范为绝对路径。

`load` 顺序（蓝图 §2.2）：

1. 根目录与清单存在性；安全扫描拒绝符号链接/非普通文件；严格读取 manifest
   （UTF-8、无重复键、无 NaN/Infinity/溢出非有限数）；**结构与路径闭集**校验：
   未知/缺字段拒绝、未知版本/任务拒绝、路径拒绝绝对路径/盘符/反斜线/空段/`.`/`..`。
   固定结构中的 bool/int/float 必须 JSON 类型精确匹配（如 `true` 不接受 `1`、
   `5` 不接受 `5.0`）；图载荷路径固定为 `graphs/model.onnx`。
2. `checksums.json`（`{schema_version:1,algorithm:"sha256",files:[{path,size,sha256}]}`，
   路径字典序、无重复、不自引用）；实际文件 = checksums 登记 + `checksums.json`；
   逐文件长度与 SHA-256（含 manifest）。
3. `verification/cases.json` 结构/路径；可达文件集合（manifest 引用 + cases 的图片/
   input/raw/expected）= checksums 登记文件（不含 `checksums.json`）；任何额外、缺项、
   未登记、重复或越界路径拒绝。
4. 资源/类表：`resources/classes.json` 严格闭集 `{"classes":[...]}`，非空、无首尾
   空白、精确唯一、数量等于输出类数；检索必须为空资源且无该文件。
5. 算法/参数：`rgb_stretch/v1` 与任务对应解码（`softmax_topk` / `yolo_ltrb_nms` /
   `semantic_argmax_nearest` / `routed_softmax_topk` / `embedding_identity`）的完整
   固定字面量（顺序、尺度、归一化、裁剪、坐标/边界/插值、阈值/并列/空结果、容差
   等）；包不得改写或放宽。未知任务/参数在此阶段前被明确拒绝。
6. provenance：`model_id = sha256:<结构摘要>`、`weights_id = sha256:<内容摘要>`；
   `model_weights_scope` 为 S1-R 保守范围；`preprocess_sha256` 等于 manifest
   `preprocess` 的稳定 SHA-256；`producer_version` 与 runtime 版本一致。检索还必须
   有 `legacy.s1r`（旧导出 `extra.provenance` 原样）并交叉核对：三个 ID 等式
   （`legacy.model_id = model_type:weights_sha`、根 `model_id`/`weights_id`）、
   `model_type`/结构/权重摘要/范围、`feature_space`、`embedding_dim`、余弦+L2、
   旧 descriptor 与 fingerprint、均值/标准差/尺寸/插值/缩放。
7. 依赖：runtime 名称+版本、Python 3.11、Linux、x86_64、`CPUExecutionProvider`、
   float32、声明发行物逐一等于实装版本（缺失/不匹配即拒绝，不自动安装）；只允许
   一个 OpenCV 发行物声明，cv2 模块版本须与发行物版本一致。
8. 样例语义：cases 的 tolerance 必须等于固定 `{atol: 1e-5, rtol: 1e-4}`；每例
   1–4 张图、batch_size 等于图数；input/raw 形状/轴/字节序/长度/有限性；expected
   为 `dvx_prediction` 列表且 index 从 0 连续；类表/维度/feature_space 交叉核对。
9. 图签名（`_session`）：用已校验图字节建 CPU 会话；核对 provider、输入名
   `image` 与 `["B",3,S,S]`、输出名/形状/dtype、metadata `dvisionix_export`
   （format/opset/输入输出名与顺序/dynamic_axes 仅 B/遗留 preprocess 与 manifest
   一致/`output_path_map`）、`dvisionix_export.path` 已相对化为
   `graphs/model.onnx`、检索 extra 与 `legacy.s1r` 一致、顶层 `output_path_map`。
   ORT 的 Python I/O 签名不证明图内算子域/opset；这些由构包端 `onnx` 硬检查，
   运行端不装 `onnx`，只对声明与可见元数据不一致直接拒绝，不声称任意图安全审计。

`verify` 逐例：**使用 load 时按 checksums 校验并保存在内存中的图像字节**重新解码
预处理（不按路径重读磁盘，因此加载后移包/改 cwd/替换包内文件不会改变 verify 结果），
与 PT 黄金张量**精确逐值**比较；raw 按
`atol=1e-5, rtol=1e-4` 逐元素比较；再按运行时解码链生成结果并与 `expected.json`
按离散严格/浮点容差逐项比较。期望值来自构包侧 PT 独立参考链，绝不由被测运行端
输出反生成。完整性（摘要/文件集）只发现不一致，不是签名、来源信任或沙箱；信任
来源与分发权由构包侧显式授权与使用限制记录处理。

## 5. 维护与测试

- 运行端测试（`tests/`）不 import torch/dvisionix/onnx/PIL/主测试夹具；合成极小
   ONNX 图与包由 `tests/_onnx_fixture.py` / `_package_fixture.py` 用纯标准库 +
  numpy + cv2 生成（不依赖 onnx 或 PT）。`_test_utils.py` 的子进程辅助会把当前
  `src/` 注入 `python -I -B` 子进程，避免测到 venv 里的旧 wheel。测试模块
  （7 个 `test_*.py`，共 **351** 例）：`test_runtime_valid.py`（五类合法包
  load/describe/run/predict/verify、路径/黄金数据/结果 schema 边界）、
  `test_runtime_validation.py`（五类清单/摘要/路径/链接/类表/算法/依赖/provenance/
  图签名/样例负向矩阵、严格类型与 15 个「合法格式但值不符」ID 负例、符号输出维
  正反例（仅允许路线位置、具体维须等于 manifest、未知/None/fp16/rank/名称拒绝））、
  `test_runtime_cli.py`（CLI 五类文档/退出码/空 stdout/原子输出/不覆盖/`--tasks`）、
  `test_runtime_yolo.py`（18 例；检测解码/NMS/并列/裁剪/面积不加 1/max_coord 范围；
  task-68 补强）、`test_runtime_semantic.py`
  （分割 argmax/nearest）、`test_runtime_multi_task.py`（多任务路由/头表）、
  `test_runtime_isolation.py`（懒加载与缺依赖包装）。
- 干净运行端闭环见 `integration/README.md` 与 `integration/clean_check.py`：独立
  预处理/解码与 PT 黄金数据交叉比较（逐值预处理、raw 容差、结果容差、B=1..4、5 图
   4+1、空序列、关闭后行为、禁用模块/来源检查、代表性拒绝用例）。该脚本只读输入包，
  在系统临时目录构造损坏副本。
- 构包器（仓内 `tools/build_model_package.py`）的**真实** runtime 校验必须绑定到
  已安装同版 `dvx-runtime` wheel 的干净 Python 3.11 解释器：
  `DVX_RUNTIME_PYTHON=/path/to/clean-venv/bin/python`。该变量只从进程环境读取
  （不从包/配置读取，不退回源码路径、不退回构包解释器）；未提供/不可用或版本
  不匹配时构包必须失败而不是跳过校验。单元测试可注入校验替身，但真实闭环证据
  必须使用干净 venv。构包器所在环境只需项目与导出 extras（torch/onnx），不要求
  在其中安装 `dvx-runtime`；不要在主训练环境同时装 GUI+headless 两个 OpenCV。
- 扩展点（切片 2 已按此接入）：`_yolo.py`/`_semantic.py`/`_multi_task.py` 在
   `POSTPROCESSORS` 注册解码；`_schema` 增加任务/参数固定表并放开
   `SUPPORTED_TASK_TYPES`；构包器 route 表与测试同步更新。新增任务必须成套交付
   （解码 + 固定参数表 + 构包器路线 + 测试 + 契约/文档），不得写占位解码。
- 不承诺（v1）：动态 H/W、Windows/C++、GPU/TensorRT、低精度、通用 DAG/插件/任意
   模型、实例/全景/提示/视频/状态、检索库管理、第三方数据或权重再分发、发布/上传。
- 仓内文档同步（ADR/契约/指南/status/CHANGELOG/索引）由 task-62/task-60 完成；
   本 README 只作为运行端项目说明，不替代主库契约。

### 5.1 显式人工门禁命令（不自动运行；不改 CI/发布流程）

以下命令均为**人工显式执行**；当前**未接入 CI**，不隐式改变发布流程，也不替代
task-59 的真实干净环境验收：

```bash
# A) 运行端套件（需带已安装 dvx-runtime 分发元数据的解释器；PYTHONPATH 指向当前源码；
#    子进程自动注入 src/。项目 conda Python 无该元数据，收集时会抛
#    DVXRuntimeError [environment]；下面 venv-test 路径是本机示例，换用任一已装
#    同版 dvx-runtime 的干净 venv 均可）
cd runtime/python
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src \
  /data/lzy/DVisionix/.agent-tmp/s2-slice1/venv-test/bin/python -B \
  -m pytest tests -q -p no:cacheprovider --tb=short
# 2027-01-01 task-70 实测：351 passed（exit 0；历史：task-55 330、task-66 343）

# B) 运行端静态检查（本目录 pyproject 的 ruff/black 配置）
/data/lzy/Env/condaEnvs/dvisionix/bin/ruff check src tests
/data/lzy/Env/condaEnvs/dvisionix/bin/black --check src tests   # 27 files unchanged

# C) 构包器测试（项目环境；不要求安装 dvx-runtime，正链路用受控解释器/verify 替身）
cd /data/lzy/DVisionix/DVisionix
env -u DVX_RUNTIME_PYTHON /data/lzy/Env/condaEnvs/dvisionix/bin/python -B \
  -m pytest tests/test_tools/test_s2_package_*.py tests/test_packaging.py -q -p no:cacheprovider
# 2027-01-01 task-70 口径：builder 192（task-67 后；历史 task-64 142）+ packaging 7 = 199 passed
# （本任务未重跑构包器套件；192/7 来自 task-67/task-69 实测，见其 REPORT）

# D) 真实干净运行端闭环（仓外；需自备 wheelhouse 与干净 venv；见 integration/README.md）
#    建 venv → --require-hashes 装锁 → 构建/安装本地 dvx-runtime wheel →
#    DVX_RUNTIME_PYTHON=<clean-venv>/bin/python python tools/build_model_package.py ...
#    python -m dvx_runtime describe|verify|predict ... 与 integration/clean_check.py
#    task-59 已完成五类证据（REPORT.md、logs/、artifacts/）；clean_check.py 仍只覆盖
#    分类/检索两包（脚本未改），五类完整证据由 task-59 仓外脚本留证；未验证项见报告。
```

**不自动运行 / 不自动承诺**：CI 的 `pytest tests` 不收集 `runtime/python/tests`；
构包器需要 `DVX_RUNTIME_PYTHON` 指向已装同版 `dvx-runtime` 的干净解释器，缺失即
拒绝；真实干净 venv 五类闭环、第三方真实图 PT/ORT 对照、性能/RSS、Windows/C++
与 GPU/TensorRT 均不自动执行、不在本包承诺范围内。
