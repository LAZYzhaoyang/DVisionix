# runtime/python/tests/ — dvx-runtime 独立运行端套件

> 状态: 生效
> 受众: agent
> 更新触发: 运行端测试夹具、支持矩阵或门禁方式变化时
> 相关: [运行端 README](../README.md)、[S2 契约](../../../docs/contracts/11-model-package-runtime.md)、[根 tests/AGENTS.md](../../../tests/AGENTS.md)

- **职责**：只测 `dvx_runtime` 与模型包 v1；自带 `_onnx_fixture.py`/`_package_fixture.py`（纯标准库+numpy+cv2 生成极小 ONNX 图与五类包，不依赖 onnx/PT），不引用主 `tests/conftest.py`；当前 **351 passed**（task-68 后；历史 task-55 330、task-66 343）。
- **关键文件**：`conftest.py`（五类 `any_package` 与 detection/empty/multi_task 夹具）、`_test_utils.py`（`python -I -B` 子进程注入当前 `src/`，避免测到 venv 旧 wheel）、`test_runtime_valid.py`、`test_runtime_validation.py`（15 个「合法格式但值不符」ID 负例 + 符号输出维正反例）、`test_runtime_cli.py`、`test_runtime_yolo.py`（18 例；task-68 补强）、`test_runtime_semantic.py`、`test_runtime_multi_task.py`、`test_runtime_isolation.py`。
- **不可做**：不得 import torch/dvisionix/onnx/Pillow 或修改共享 venv；不得由被测运行端输出反生成 expected；不得新增无声 skip/xfail、不得访问网络或第三方数据；不得把未验证平台/精度当支持；本目录不自动运行（CI 不收集）。
- **显式人工门禁**：运行端 pytest 必须用带已安装 `dvx-runtime` 元数据的解释器（本机示例 `/data/lzy/DVisionix/.agent-tmp/s2-slice1/venv-test/bin/python`；项目 conda Python 无该元数据，收集时会抛 `DVXRuntimeError [environment]`）并设 `PYTHONPATH=$PWD/src`：`cd runtime/python && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src /data/lzy/DVisionix/.agent-tmp/s2-slice1/venv-test/bin/python -B -m pytest tests -q -p no:cacheprovider --tb=short`（2027-01-01 task-70 实测 **351 passed**，日志 `delivery-evidence/S2/docs/final-sync/logs/runtime-pytest.log`）；`ruff check src tests`；`black --check src tests`（27 files unchanged）；真实干净 venv 证据由 task-59 留证（最终 wheel `05f12035…3692`、7 包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵 78/78 + 14/14；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**）。
