# runtime/python/ — 独立 dvx-runtime 发行物

> 状态: 生效
> 受众: agent
> 更新触发: 运行端公共 API/CLI/结果 schema、支持矩阵或锁/依赖边界变化时
> 相关: [运行端 README](README.md)、[S2 契约](../../docs/contracts/11-model-package-runtime.md)、[ADR-0021](../../docs/decisions/0021-model-package-runtime.md)、[status §3.7](../../docs/todo/status.md)

- **职责**：独立 `dvx-runtime` wheel（导入名 `dvx_runtime`；版本唯一来源 `pyproject.toml` 的 `[project].version`）；读取只读模型包 v1，图外用 cv2+NumPy 预处理/解码、ORT CPU 执行；五类路线（分类/检测/分割/多任务/检索）已实现并自测；不属于 `dvisionix*`，不改主包依赖/安装/发布。
- **关键文件**：`src/dvx_runtime/`（`_schema`/`_package`/`_session`/`_verify`/`_images`/`_results`/`_yolo`/`_semantic`/`_multi_task`/`_classification`/`_embedding`/`_deps`/`_errors`/`_version`/`__main__`）、`tests/`（7 个 `test_*.py`，**351 passed**；task-68 后）、`locks/linux-x86_64-cp311.txt`（带 hash）、`integration/clean_check.py`。
- **不可做**：不 import torch/torchvision/dvisionix/onnx/Pillow；不同时装两个 OpenCV 发行物（只接受 `opencv-python-headless`）；不改清单/结果 schema 语义、不暗改阈值或补空头；不把未验证平台/精度当支持；不把摘要校验当签名/来源信任/沙箱；未授权不接 CI/发布。
- **显式人工门禁**：见 [README](README.md) §5.1（运行端 pytest 需带已安装 `dvx-runtime` 元数据的解释器 + `PYTHONPATH=$PWD/src`、ruff/black、构包器测试、真实干净 venv 闭环）；真实五类干净环境证据 task-59 已完成（最终 wheel `05f12035…3692`、7 个真实包、PT↔ORT 7/7、CLI 7/7、拒绝矩阵运行端 78/78 + 构包器 14/14；未验证项见报告），切片 2 提前审查 task-65 NEEDS_CHANGES 的 P1/P3-1/P3-2 由 task-66/67/68 修复、task-69 差异复审 PASS（仅 task-66/67 范围）、P3-3 文档命令由 task-70 修复；**最终独立验收 task-71 已完成（reviewer-6，2027-01-01，PASS；获批范围；0 P0/P1/P2；3 项 P3 由 lead 记录处置；未验证项见报告）；已随 v2.1.0 本地发布（2027-01-01；annotated tag `v2.1.0`；未 push、未上传 PyPI/GitHub；对外发布另行授权）**。
- **详见**：[README](README.md)、[S2 契约](../../docs/contracts/11-model-package-runtime.md)、[ADR-0021](../../docs/decisions/0021-model-package-runtime.md)、[status §3.7](../../docs/todo/status.md)
