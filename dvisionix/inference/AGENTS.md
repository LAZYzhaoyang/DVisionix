# dvisionix/inference/ — 预处理协议、预测器与统一结果对象

> 状态: 生效
> 受众: agent
> 更新触发: PreprocessSpec/Results/Predictor 契约或 CLI 行为变化时
> 相关: [推理契约](../../docs/contracts/07-inference.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：`PreprocessSpec`/`PreprocessPipeline`、统一 `Results`（boxes/mask 恒为原图坐标与尺寸）、分类/检测/分割 Predictor 与 `build_predictor`；不做模型结构与训练逻辑。
- **关键文件**：`preprocess.py`、`results.py`、`predictors.py`（`BasePredictor` 及分类/检测/分割子类）。
- **谁调用它 / 它调用谁**：被 `tools/infer.py` 调用；依赖 `training`（Task 的 transforms、checkpoint 加载）与 `data`（Sample/归一化），模型阈值/NMS 在 `models.decode` 内完成。
- **不可做**：不得另写 resize/normalize（必须复用 `Task.build_transforms(train=False)`）；推理期间不得永久改变模型 eval/设备状态（结束须恢复）。
- **详见**：[推理契约](../../docs/contracts/07-inference.md)、[坐标与掩码](../../docs/domain/coordinates-and-masks.md)
