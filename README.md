# DeepShip-CNN-ResNet_transfer

基于 PyTorch 深度学习的水声船只目标识别，使用 DeepShip 数据集 + 梅尔频谱图 + CNN/ResNet。

## 数据集

DeepShip 水声船只噪声数据集，63 个 wav 录音，4 类船只，按 3 秒片段切段。

| 类别 | 说明 | 录音数 |
|------|------|:---:|
| Cargo | 货船 | 12 |
| Passengership | 客船 | 20 |
| Tanker | 油轮 | 28 |
| Tug | 拖船 | 3 |

## 实验总结

| 排名 | 实验 | 模型 | 准确率 | Macro F1 | 说明 |
|:---:|:---:|---|:---:|:---:|---|
| **1** | **02c** | SimpleCNN + 增广 + Dropout | **70.6%** | **0.658** | 最终最佳模型 |
| 2 | 03 | ResNet18 迁移学习 + delta | 62.4% | 0.624 | 过拟合限制 |
| 3 | 02b | SimpleCNN 基线 | 56.9% | 0.553 | 正确 split |
| 4 | 04 | 1D CNN | 41.7% | 0.373 | 不及预期 |
| - | 02 | 按段 split | 98.6% | 0.986 | 数据泄露，不可信 |

### 主要发现

1. **数据泄露陷阱**：按段 split → 98.6% 虚假准确率，按录音 split → 57%
2. **增广质变**：Tug 仅 3 条录音，增广后 f1 从 0.00 → 0.94
3. **小样本简单模型 > 大模型**：SimpleCNN outperformed ResNet18

详细分析见 [results/实验02对比报告.md](results/实验02对比报告.md) 和 [results/实验总结.md](results/实验总结.md)。

## 项目结构

```
hydroacoustic-DL-lab/
├── src/                         # 代码框架
│   ├── audio_utils.py           # 音频切段 + 频谱图
│   ├── dataset.py               # 自定义 Dataset
│   └── utils.py                 # 训练/评估/可视化
├── experiments/                  # 6 个实验
│   ├── 01_data_exploration.py   # 数据探索
│   ├── 02_simple_cnn.py         # 原始 CNN（有数据泄露）
│   ├── 02b_cnn_fixed.py         # 修复 split
│   ├── 02c_cnn_aug.py           # 增广 + Dropout（最佳）
│   ├── 03_resnet_transfer.py    # ResNet 迁移学习
│   └── 04_1dcnn.py              # 1D 时间卷积
├── results/                     # 实验报告 + 图表
└── PLAN.md                      # 项目方案
```

## 快速开始

```bash
pip install -r requirements.txt

# 下载 DeepShip: https://www.kaggle.com/datasets/vasundharauppuluri/deepship-dataset-audio
# 解压到 data/DeepShip/，删除 happy/ 目录

# 数据探索 + 切段
python experiments/01_data_exploration.py

# 运行最佳模型
python experiments/02c_cnn_aug.py
```

## 技术栈

- PyTorch + torchaudio（模型训练 + 音频处理）
- librosa（音频加载）
- matplotlib + seaborn（可视化）
- scikit-learn（评估指标）
