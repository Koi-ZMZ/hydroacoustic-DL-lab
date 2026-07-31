"""实验 02b：按录音分组的 CNN 分类（修复数据泄露版）
与 02_simple_cnn.py 的唯一区别：按原始录音文件分组 split，而非按段随机 split。
同一段原始音频的所有 3 秒片段必须在同一个集合里，防止数据泄露。
"""

import sys, os, re
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from src.dataset import DeepShipDataset
from src.audio_utils import compute_global_stats
from src.utils import (
    train_model, evaluate,
    print_classification_report, plot_confusion_matrix,
    plot_training_curves, plot_roc_curves, set_chinese_font,
)

# --- 配置 ---
SEG_DIR = "data/segments"
RESULTS_DIR = "results/02b_cnn"
CHECKPOINT = "checkpoints/cnn_best_v2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_EPOCHS = 30
LR = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)
set_chinese_font()
print(f"设备: {DEVICE}")


# ============================================================
# 模型 —— 和 02 一模一样
# ============================================================

class SimpleCNN(nn.Module):
    """三层卷积 + 两层全连接"""
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
        )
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
        return self.fc2(x)


# ============================================================
# 关键修改：按原始录音分组拆分（不是按段随机）
# ============================================================

def split_by_recording(file_paths, labels, train_ratio=0.7, val_ratio=0.15):
    """按原始录音文件名分组，保证同一录音的段不分到不同集合。"""
    # 第 1 步：提取源录音名（去掉 _segNNN.wav 后缀）
    groups = defaultdict(list)
    for idx, path in enumerate(file_paths):
        fname = os.path.basename(path)
        source = re.sub(r'_seg\d+\.wav$', '', fname)  # 103_seg015.wav → 103
        groups[source].append(idx)

    recordings = list(groups.keys())
    n = len(recordings)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    # 固定种子打乱
    rng = np.random.RandomState(42)
    rng.shuffle(recordings)

    train_recs = recordings[:n_train]
    val_recs = recordings[n_train:n_train + n_val]
    test_recs = recordings[n_train + n_val:]

    # 展开回段索引
    def expand(rec_list):
        indices = []
        for rec in rec_list:
            indices.extend(groups[rec])
        return indices

    return expand(train_recs), expand(val_recs), expand(test_recs)


# ============================================================
# 主流程
# ============================================================

def main():
    # --- Step 1: 加载数据 + 按录音分组 split ---
    full_ds = DeepShipDataset(SEG_DIR)
    class_names = full_ds.get_class_names()

    train_idx, val_idx, test_idx = split_by_recording(full_ds.file_paths, full_ds.labels)

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)

    # 统计原始录音数：去掉 _seg001.wav 后缀，按前缀去重
    def _count_recordings(indices):
        return len({re.sub(r'_seg\d+\.wav$', '', os.path.basename(full_ds.file_paths[i])) for i in indices})

    print(f"原始录音数: 被分成 {_count_recordings(train_idx)} 训练 "
          f"/ {_count_recordings(val_idx)} 验证 "
          f"/ {_count_recordings(test_idx)} 测试")
    print(f"片段数: 训练 {len(train_idx)} | 验证 {len(val_idx)} | 测试 {len(test_idx)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- Step 2: 归一化 ---
    global_mean, global_std = compute_global_stats(train_loader, str(DEVICE))
    full_ds.transform = lambda x: (x - global_mean) / (global_std + 1e-7)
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

    # --- Step 5: 测试最佳模型 ---
    model.load_state_dict(torch.load(CHECKPOINT))
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n测试集准确率: {test_acc:.4f}")

    model.eval()
    all_probs = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            all_probs.append(F.softmax(model(inputs.to(DEVICE)), dim=1).cpu())
    test_probs = torch.cat(all_probs).numpy()

    # --- 画图 ---
    plot_training_curves(history, save_path=f"{RESULTS_DIR}/training_curves.png")
    plot_confusion_matrix(test_labels, test_preds, class_names,
                          save_path=f"{RESULTS_DIR}/confusion_matrix.png")
    plot_roc_curves(test_labels.numpy(), test_probs, class_names,
                    save_path=f"{RESULTS_DIR}/roc_curves.png")
    print_classification_report(test_labels, test_preds, class_names,
                                save_path=f"{RESULTS_DIR}/report.txt")

    print("\n实验 02b 完成！")


if __name__ == "__main__":
    main()
