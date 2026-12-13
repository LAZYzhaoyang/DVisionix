# 安装与环境（用户指南）

> 状态: 生效
> 受众: user
> 更新触发: `pyproject.toml` 的依赖/extras、支持解释器、conda 环境、PyTorch 安装方式或 CLI 入口变化时
> 相关: [AGENTS.md §2](../../AGENTS.md)、[02-quickstart.md](02-quickstart.md)、[status.md](../todo/status.md)、[architecture/00-overview.md](../architecture/00-overview.md)

## 1. 你能做什么

把 DVisionix 装进一个可复现的 Python 环境，并确认「解释器 + PyTorch + 库本体 + CLI」四件事都可用。适用于本机训练 / 推理 / 导出；不适用于生产服务部署（项目不提供 HTTP 服务与 ONNX/TensorRT 运行时，见 [unimplemented.md](../todo/unimplemented.md)）。

## 2. 前置条件

- **解释器**：以 `pyproject.toml` 的 `requires-python = ">=3.10"` 为唯一来源；classifier 列到 3.14，但 CI 只覆盖 3.10 / 3.11 / 3.12，推荐 3.11。
- **依赖唯一来源**：`pyproject.toml`（`[project].dependencies` + `[project.optional-dependencies]`）；`requirements.txt` 只是指向它的指针，不再单独声明版本。
- **硬件**：CPU 可跑合成数据与测试；真实数据训练建议 NVIDIA GPU 与匹配驱动（AMP 仅 CUDA 生效）。
- **conda（推荐）或 venv**；磁盘预留数 GB（PyTorch + 可选依赖）。在仓库根目录执行下列命令。

## 3. 快速步骤

### 3.1 创建并激活环境

```bash
conda create -n dvisionix python=3.11 -y
conda activate dvisionix
python -V          # 期望 3.10+
```

### 3.2 安装 PyTorch（CUDA / CPU 二选一）

```bash
# CUDA 版：按本机驱动/CUDA 版本选择官方 wheel（示例为 cu130，请以 pytorch.org 为准）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# CPU 版
pip install torch torchvision
```

> 也可用 conda：`conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y`。
> **先装 PyTorch、再装 DVisionix**，避免 pip 重新解析出与 CUDA 不匹配的 torch。

### 3.3 安装库本体

```bash
cd /path/to/DVisionix
pip install -e .[dev,full]     # 首次安装：全部能力 + 开发工具
```

### 3.4 Windows 提示

先 `conda activate dvisionix` 再执行任何命令与测试。直接用解释器绝对路径时 `Library\bin` 不在 `PATH`，子进程 `import torch` 会报 `DLL load failed`。

### 3.5 验证

```bash
python -V                                          # 3.10+
python -c "import dvisionix; print(dvisionix.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python tools/train.py --help                       # CLI 可用
```

- 本机项目环境实测：Python 3.11.17、torch 2.14.1+cu130、CUDA 可用、7 张 RTX 5060 Ti。环境事实与门禁状态以 [status.md](../todo/status.md) 为准。
- 本机默认 shell 的 `python` 可能没有 torch / pytest，**所有命令都要在项目 conda 环境内执行**。

## 4. 完整参数 / 配置

### 4.1 extras 一览（唯一来源 `pyproject.toml`）

| extra | 安装命令 | 提供的能力 | 缺失时的行为 |
|---|---|---|---|
| （核心） | `pip install -e .` | torch / torchvision / numpy / pillow / opencv-python / pyyaml / tensorboard | 直接 ImportError |
| `export` | `pip install -e .[export]` | onnx、onnxruntime（导出与一致性校验） | 无法导出；`verify` 告警并判失败 |
| `models` | `pip install -e .[models]` | timm（第三方骨干） | 构建 Timm 相关组件时 ImportError |
| `datasets` | `pip install -e .[datasets]` | albumentations（`AlbumentationsWrapper`） | 构造该变换时 ImportError |
| `coco` | `pip install -e .[coco]` | pycocotools（COCO 预设/评估） | COCO 预设构造时 ImportError |
| `metrics` | `pip install -e .[metrics]` | torchmetrics（可选指标后端） | 回退内置实现并告警 |
| `dev` | `pip install -e .[dev]` | pytest / pytest-cov / coverage / black / ruff / mypy / pip-audit | 仅开发与 CI 需要 |
| `full` | `pip install -e .[full]` | export + models + datasets + coco + metrics | 等价于逐个安装 |

### 4.2 本机环境事实

| 项 | 值 | 验证方式 |
|---|---|---|
| 项目 conda 环境 | `/data/lzy/Env/condaEnvs/dvisionix`（或 `conda activate dvisionix`） | `python -V` |
| Python / torch | 3.11.17 / 2.14.1+cu130（CUDA 可用、7 卡） | 3.5 节验证命令 |
| 默认 shell python | 3.14.7，无 torch / pytest / ruff | `python -c "import torch"` 报 ModuleNotFoundError |

## 5. 输出与产物

- editable 安装只写入 Python 环境，**不产生仓库内文件**；`dvisionix/config/defaults/*.yaml` 随包安装（`Config.from_default` 依赖它们）。
- 装完先跑 [02-quickstart.md](02-quickstart.md) 的合成数据训练，确认「数据 → 模型 → 训练 → 产物」整条链路。
- 训练产物默认落在代码库外 `~/dvisionix_runs/`，可用 `--work-dir` 或 `DVISIONIX_WORK_DIR` 覆盖；布局见 [artifact-contract.md](../domain/artifact-contract.md)。

## 6. 常见问题与限制

| 现象 | 原因 / 处理 |
|---|---|
| pip 下载超时 / 403 | 换镜像：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ...`，或 `pip config set global.index-url ...` |
| `torch.cuda.is_available()` 为 False | 装成了 CPU wheel，或 CUDA 版本与驱动不匹配：重装匹配的 wheel；驱动过旧先升级驱动 |
| `conda activate` 报未初始化 | `conda init bash` 后重开 shell；或临时 `export PATH=/data/lzy/Env/condaEnvs/dvisionix/bin:$PATH` |
| Windows `DLL load failed` | 先 `conda activate`，不要用裸解释器绝对路径 |
| `pip show dvisionix` 版本与 `import dvisionix` 不一致 | editable 安装的旧元数据；重新 `pip install -e .` 刷新 |
| 导出失败提示缺 onnx/onnxruntime | 装 `.[export]`；dynamo 后端还需自行 `pip install onnxscript`（未列入 extras，`LIM-020`） |
| 想锁版本 | 不要改 `requirements.txt`；依赖与版本只改 `pyproject.toml` |

- 能力缺口汇总见 [unimplemented.md](../todo/unimplemented.md)；环境相关的工程约束见 [AGENTS.md §2](../../AGENTS.md)。

## 7. 相关文档

- [02-quickstart.md](02-quickstart.md)：装好后跑通第一条训练 / 推理 / 导出
- [03-configuration.md](03-configuration.md)：配置系统、工作目录与 resume
- [architecture/00-overview.md](../architecture/00-overview.md)：依赖分层、运行形态与系统边界
- [status.md](../todo/status.md)：环境事实、测试基线、门禁状态的唯一来源
- [../../README.md](../../README.md)、[../../AGENTS.md](../../AGENTS.md)
