# HW1: NumPy 三层神经网络分类 EuroSAT

本仓库按照 `hw1.pdf` 的要求，实现了一个从零开始的三层神经网络分类器（输入层-隐藏层-输出层），用于 `EuroSAT_RGB` 遥感图像分类。实现中没有使用 `PyTorch`、`TensorFlow`、`JAX` 等深度学习框架，前向传播、反向传播、交叉熵损失、`SGD`、`L2` 正则和学习率衰减都由 `NumPy` 手写完成。

## 功能对应实验要求

- `hw1/data.py`：数据读取、分层切分、归一化预处理。
- `hw1/model.py`：三层 `MLP`、`ReLU`/`Sigmoid`/`Tanh`、交叉熵损失与手写反向传播。
- `hw1/trainer.py`：`SGD` 训练、学习率衰减、梯度裁剪、验证集选最优模型、网格/随机超参数搜索。
- `hw1/visualization.py`：训练曲线、混淆矩阵、类别特定权重可视化、首层权重可视化、错分样本可视化与错误分析摘要。
- `run_hw1.py`：一键运行完整实验流程。

## 环境依赖

- Python >= 3.9
- numpy
- matplotlib
- Pillow

安装方式：

```bash
pip install -r requirements.txt
```

## 数据集

将 `EuroSAT_RGB` 文件夹放在项目根目录下，目录结构应为：

```
项目根目录/
├── EuroSAT_RGB/
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── HerbaceousVegetation/
│   ├── Highway/
│   ├── Industrial/
│   ├── Pasture/
│   ├── PermanentCrop/
│   ├── Residential/
│   ├── River/
│   └── SeaLake/
├── hw1/
├── run_hw1.py
└── requirements.txt
```

## 如何运行

### 训练（含超参数搜索）

完整实验（网格搜索 216 组超参数 + 正式训练）：

```bash
python run_hw1.py --data-root EuroSAT_RGB --batch-size 256
```

自定义搜索参数：

```bash
python run_hw1.py --data-root EuroSAT_RGB \
  --search-mode grid \
  --search-epochs 10 \
  --final-epochs 50 \
  --batch-size 256
```

### 训练（跳过搜索，指定超参数）

```bash
python run_hw1.py --data-root EuroSAT_RGB \
  --skip-search \
  --hidden-dim 512 \
  --activation relu \
  --learning-rate 0.05 \
  --lr-decay 0.1 \
  --weight-decay 5e-4 \
  --final-epochs 60 \
  --batch-size 256
```

### 仅测试（加载已训练模型）

```bash
python run_hw1.py --eval-only \
  --load-weights outputs/<timestamp>/final_train/best_model.npz \
  --hidden-dim 512 \
  --activation relu
```

### 快速验证流程（小子集）

```bash
python run_hw1.py --data-root EuroSAT_RGB \
  --subset-per-class 50 \
  --max-trials 2 \
  --search-epochs 2 \
  --final-epochs 3 \
  --batch-size 32
```

## 主要参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-root` | `EuroSAT_RGB` | 数据集根目录 |
| `--output-root` | `outputs` | 输出目录 |
| `--search-mode` | `grid` | 搜索模式：`grid` 或 `random` |
| `--search-epochs` | `10` | 搜索阶段每组训练轮数 |
| `--final-epochs` | `50` | 正式训练轮数 |
| `--batch-size` | `256` | 批量大小 |
| `--grad-clip` | `5.0` | 梯度裁剪阈值（0=禁用） |
| `--hidden-dims` | `128 256 512` | 搜索空间：隐藏层维度 |
| `--learning-rates` | `0.001 0.005 0.01 0.05` | 搜索空间：学习率 |
| `--lr-decays` | `0.0 0.01 0.1` | 搜索空间：学习率衰减 |
| `--weight-decays` | `1e-4 5e-4 1e-3` | 搜索空间：权重衰减 |

## 输出结果

每次运行会在 `outputs/<timestamp>/` 下生成：

- `summary.json`：数据划分、最佳超参数、训练结果、测试结果。
- `search/search_results.json`：超参数搜索记录。
- `final_train/best_model.npz`：验证集上最优模型权重。
- `artifacts/training_curves.png`：训练/验证集 Loss 曲线和准确率曲线。
- `artifacts/confusion_matrix.png`：测试集混淆矩阵。
- `artifacts/first_layer_weights.png`：第一层隐藏层权重恢复后的可视化图。
- `artifacts/class_specific_weights.png`：按类别分组的首层权重可视化（用于分析各类别的色彩/空间模式）。
- `artifacts/misclassified_examples.png`：测试集错分样本可视化。
- `artifacts/misclassified_by_pair.png`：按混淆类别对分组的错分样本可视化。
- `artifacts/error_analysis.json`：高频混淆类别与错分样本路径。

## 说明

- 数据集默认按类别分层切分为 70% 训练、15% 验证、15% 测试。
- `ThreeLayerMLP` 按课程作业常见定义实现为：输入层 + 1 个隐藏层 + 输出层。
- 梯度裁剪（global L2 norm clipping）用于防止 ReLU 训练时梯度爆炸。
- 第一层权重图像和类别特定权重图可直接用于讨论模型是否学习到纹理、边缘、颜色块等空间模式。
