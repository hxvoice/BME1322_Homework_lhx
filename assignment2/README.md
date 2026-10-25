# Assignment 2 Data — MNIST

本目录为 Assignment 2 提供标准 MNIST 手写数字数据集，共 **70,000** 张 28×28 灰度图：训练集 60,000 张，测试集 10,000 张。

## 文件

| 文件 | 内容 | 样本数 | 形状 |
|------|------|-------:|------|
| `train-images-idx3-ubyte.gz` | 训练集图像 | 60,000 | 60000 × 28 × 28 |
| `train-labels-idx1-ubyte.gz` | 训练集标签 | 60,000 | 60000 |
| `t10k-images-idx3-ubyte.gz` | 测试集图像 | 10,000 | 10000 × 28 × 28 |
| `t10k-labels-idx1-ubyte.gz` | 测试集标签 | 10,000 | 10000 |

- 图像像素值范围为 `0–255`。
- 标签为数字 `0–9`。
- 所有文件均为标准 MNIST IDX 格式的 gzip 压缩包。

## 来源

数据镜像：

```text
https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
```

数据用于课程教学。若在报告或代码中引用数据集，请注明 MNIST 数据来源。

## 校验值

| 文件 | SHA-256 |
|------|---------|
| `train-images-idx3-ubyte.gz` | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
| `train-labels-idx1-ubyte.gz` | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
| `t10k-images-idx3-ubyte.gz` | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
| `t10k-labels-idx1-ubyte.gz` | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

## 运行说明

### 依赖

```powershell
pip install -r requirements.txt
```

`requirements.txt` 仅包含 `numpy>=1.24` 与 `matplotlib>=3.7`。

### 数据准备

把上面四个 `.gz` 文件放在本目录的 `mnist/` 下，并保留 `mnist/mnist_loader.py` 与 `mnist/manifest.json`：

```text
assignment2/mnist/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
├── t10k-labels-idx1-ubyte.gz
├── mnist_loader.py
└── manifest.json
```

原始数据**不随仓库提交**（本目录 `.gitignore` 已忽略 `mnist/*.gz` 与本目录讲义）。新环境请按上面的来源自行准备四个文件，并用表中 SHA-256 校验；本仓库不提供自动下载脚本。

### 常用命令

```powershell
# 在 assignment2/ 下：单元测试
python -B -m pytest tests -q -p no:cacheprovider

# 在 assignment2/ 下：快速冒烟（前 2000 张训练 / 前 200 张测试）
python -B main.py --smoke

# 在仓库根 BME1322_Homework_lhx/ 下：完整实验并导出结果与图表
python -B assignment2/main.py --save-results
```

- 默认数据目录是脚本所在目录的 `mnist/`，可用 `--data-dir` 指定其他位置；处理相对路径时相对于调用者的当前目录。
- `--alpha` 为平滑系数，默认 `1.0`。
- `--smoke` 与 `--save-results` 不能同时使用；不加 `--save-results` 时只在 stdout 打印一个 JSON，不写任何文件。

### 输出位置

| 路径 | 内容 |
| --- | --- |
| `results/metrics.json` | 完整实验指标（Accuracy、Macro P/R/F1、10×10 混淆矩阵）、配置、环境版本、混淆数字对与误分类样例索引 |
| `results/predictions.npz` | `sample_index`、`y_true`、`naive_bayes`、`bayes_net`，长度均为 10000 |
| `figures/bayes_net_structure.png` | 贝叶斯网络结构图 |
| `figures/confusion_naive_bayes.png`、`figures/confusion_bayes_net.png` | 两个模型在完整测试集上的混淆矩阵 |
| `figures/errors_naive_bayes.png`、`figures/errors_bayes_net.png` | 每个模型的前三个误分类样例 |
| `report.md` | 中文实验报告（嵌入上述图表） |

### 目录职责

| 文件 | 说明 |
| --- | --- |
| `naive_bayes.py` | Bernoulli 朴素贝叶斯（课程协议 v1） |
| `bayes_net.py` | 八特征手工贝叶斯网络（课程协议 v1）与 `extract_features` |
| `main.py` | 统一训练/评估入口、指标计算、CLI 与结果导出 |
| `plotting.py` | 仅负责绘图（Matplotlib Agg 后端） |
| `tests/` | 99 个单元测试，不加载完整 MNIST |

