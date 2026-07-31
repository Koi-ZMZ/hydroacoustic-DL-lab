"""实验 02：自搭简单 CNN 分类水声船只
输入梅尔频谱图 (1, 128, 94)，输出 4 类。
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from src.dataset import DeepShipDataset
from src.audio_utils import compute_global_stats
from src.utils import (
    train_model, evaluate,
    print_classification_report, plot_confusion_matrix,
    plot_training_curves, plot_roc_curves, set_chinese_font,
)

# --- 配置 ---
SEG_DIR = "data/segments"
RESULTS_DIR = "results/02_cnn"
CHECKPOINT = "checkpoints/cnn_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_EPOCHS = 30
LR = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)
set_chinese_font()
print(f"设备: {DEVICE}")


# ============================================================
# 模型定义
# ============================================================

class SimpleCNN(nn.Module):
    """三层卷积 + 两层全连接"""
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), 
            nn.ReLU(), 
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1, 1), 
            nn.ReLU(), 
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1), 
            nn.ReLU(),
        ) 
        # 自动推算 FC 输入维度
        h, w = self._conv_out_size(1, 128, 94)
        self.fc1 = nn.Linear(64 * h * w, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def _conv_out_size(self, c, h, w):
        x = torch.zeros(1, c, h, w)
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        return x.shape[2], x.shape[3]

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # CrossEntropyLoss 自带 softmax


# ============================================================
# 主流程
# ============================================================

def main():
    # --- Step 1: 加载数据 + 划分 ---
    full_ds = DeepShipDataset(SEG_DIR)
    class_names = full_ds.get_class_names()

    n_train = int(len(full_ds) * 0.7)
    n_val = int(len(full_ds) * 0.15)
    n_test = len(full_ds) - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- Step 2: 算全局 mean/std ---
    global_mean, global_std = compute_global_stats(train_loader, str(DEVICE))

    # 把归一化挂到 full_ds 的 transform 上（所有子集共用同一个 dataset 对象）
    full_ds.transform = lambda x: (x - global_mean) / (global_std + 1e-7)

    print(f"训练 {n_train} | 验证 {n_val} | 测试 {n_test}")
    print(f"全局统计: mean={global_mean:.4f}, std={global_std:.4f}")

    # --- Step 3: 创建模型 ---
    model = SimpleCNN(num_classes=len(class_names)).to(DEVICE)
    print(model)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # --- Step 4: 训练 ---
    history = train_model(
        model, train_loader, val_loader,
        criterion, optimizer, DEVICE,
        num_epochs=NUM_EPOCHS, save_path=CHECKPOINT,
    )

    # --- Step 5: 测试最佳模型 + 评估 ---
    model.load_state_dict(torch.load(CHECKPOINT))
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n测试集准确率: {test_acc:.4f}")

    # 收集 softmax 概率用于画 ROC
    model.eval()
    all_probs = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            all_probs.append(F.softmax(model(inputs.to(DEVICE)), dim=1).cpu())
    test_probs = torch.cat(all_probs).numpy()

    # 画图
    plot_training_curves(history, save_path=f"{RESULTS_DIR}/training_curves.png")
    plot_confusion_matrix(test_labels, test_preds, class_names,
                          save_path=f"{RESULTS_DIR}/confusion_matrix.png")
    plot_roc_curves(test_labels.numpy(), test_probs, class_names,
                    save_path=f"{RESULTS_DIR}/roc_curves.png")
    print_classification_report(test_labels, test_preds, class_names,
                                save_path=f"{RESULTS_DIR}/report.txt")

    print("\n实验 02 完成！")


if __name__ == "__main__":
    main()
