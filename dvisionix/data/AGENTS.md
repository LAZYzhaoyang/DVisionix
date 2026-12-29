# dvisionix/data/ — 样本契约、数据集、解析与变换

> 状态: 生效
> 受众: agent
> 更新触发: Sample 契约、DVX schema、transforms、解析器或预设变化时
> 相关: [数据契约](../../docs/contracts/03-data.md)、[dvisionix/AGENTS.md](../AGENTS.md)

- **职责**：`Sample` 契约、`BaseDataset`、DVX 规格/扫描/切分、labelme/folder 解析与栅格化、原子与几何同步 transforms、数据集预设、collate；不负责模型侧 decode。
- **关键文件**：`sample.py`（字段约定）、`base.py`（sample→transforms→dict）、`dvx_dataset.py`、`spec/`（公开门面 `schema.py`/`refs.py`/`grouping.py` + 唯一 v2 实现 `spec/v2/`）、`parsers/`（labelme 单文件原语与栅格化、folder 目录 helper）、`transforms/`、`presets.py`、`collate.py`。
- **谁调用它 / 它调用谁**：`training` 的 Task 经 `build_dataset` 构造 DataLoader；`inference` 复用 `Task.build_transforms(train=False)`；依赖 `registry`（DATASETS/TRANSFORMS）与 `utils`。
- **不可做**：不得移动/改名/删除原始文件（读取与切分非破坏性，掩码只在取样本时内存生成）；不保留 v1 spec/reader/下标 SplitResult 或双读；检测/分割 DataLoader 必须显式传 `collate_fn`；`classes` 顺序就是 label id，不得重排已用于训练的类别表。
- **详见**：[数据契约](../../docs/contracts/03-data.md)、[数据语义](../../docs/domain/data-semantics.md)、[坐标与掩码](../../docs/domain/coordinates-and-masks.md)
