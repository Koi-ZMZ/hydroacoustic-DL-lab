"""实验 04：1D CNN 沿时间卷积
mel 频谱 (128, 94) → 当成 128 通道的时序信号 → Conv1d 只沿时间滑
相比 2D CNN: 参数量更小、对时序调制特征更自然、不易过拟合
"""

import sys, os, re
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio.transforms as T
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
RESULTS_DIR = "results/04_1dcnn"
CHECKPOINT = "checkpoints/cnn1d_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_EPOCHS = 40
LR = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)
set_chinese_font()
print(f"设备: {DEVICE}")


# ============================================================
# 数据增广（同 02c）
# ============================================================

class SpecAugment:
    def __init__(self, time_mask=10, freq_mask=10, noise_std=0.02):
        self.tm = T.TimeMasking(time_mask)
        self.fm = T.FrequencyMasking(freq_mask)
        self.noise = noise_std

    def __call__(self, x):
        x = self.tm(x)
        x = self.fm(x)
        return x + torch.randn_like(x) * self.noise


# ============================================================
# 模型：1D CNN —— 频带当通道，只沿时间卷积
# ============================================================

class CNN1D(nn.Module):
    """输入 (B, 1, 128, 94) → squeeze → (B, 128, 94)，当成 128 通道 × 94 时间帧"""
    def __init__(self, in_channels=128, num_classes=4, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, 1, 2), nn.ReLU(), nn.MaxPool1d(2),
        )  # → (64, 47)
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, 5, 1, 2), nn.ReLU(), nn.MaxPool1d(2),
        )  # → (128, 23)
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, 5, 1, 2), nn.ReLU(), nn.AdaptiveMaxPool1d(1),
        )  # → (256, 1)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.squeeze(1)           # (B, 1, 128, 94) → (B, 128, 94)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)          # (B, 256, 1)
        x = x.view(x.size(0), -1)  # (B, 256)
        x = self.dropout(x)
        return self.fc(x)


# ============================================================
# 按录音分组 split（同 02b/02c）
# ============================================================

def split_by_recording(file_paths, labels, train_ratio=0.7, val_ratio=0.15):
    groups = defaultdict(list)
    for idx, path in enumerate(file_paths):
        source = re.sub(r'_seg\d+\.wav$', '', os.path.basename(path))
        groups[source].append(idx)

    recs = list(groups.keys())
    n_train = int(len(recs) * train_ratio)
    n_val = int(len(recs) * val_ratio)

    rng = np.random.RandomState(42)
    rng.shuffle(recs)

    def expand(rlist):
        return [i for r in rlist for i in groups[r]]

    return expand(recs[:n_train]), expand(recs[n_train:n_train+n_val]), expand(recs[n_train+n_val:])


class TransformWrapper:
    def __init__(self, subset, dataset, transform):
        self.subset = subset
        self._ds = dataset
        self._t = transform
    def __getitem__(self, idx):
        self._ds.transform = self._t
        return self._ds[self.subset.indices[idx]]
    def __len__(self):
        return len(self.subset)


# ============================================================
# 主流程
# ============================================================

def main():
    # --- Step 1: 数据 + split ---
    full_ds = DeepShipDataset(SEG_DIR)
    class_names = full_ds.get_class_names()

    train_idx, val_idx, test_idx = split_by_recording(full_ds.file_paths, full_ds.labels)
    train_ds, val_ds, test_ds = Subset(full_ds, train_idx), Subset(full_ds, val_idx), Subset(full_ds, test_idx)
    print(f"训练 {len(train_idx)} 段 | 验证 {len(val_idx)} 段 | 测试 {len(test_idx)} 段")

    # --- Step 2: 归一化 ---
    temp_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    global_mean, global_std = compute_global_stats(temp_loader, str(DEVICE))
    print(f"全局统计: mean={global_mean:.4f}, std={global_std:.4f}")

    train_transform = lambda x: (SpecAugment()(x) - global_mean) / (global_std + 1e-7)
    eval_transform = lambda x: (x - global_mean) / (global_std + 1e-7)

    train_loader = DataLoader(
        TransformWrapper(train_ds, full_ds, train_transform),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        TransformWrapper(val_ds, full_ds, eval_transform),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        TransformWrapper(test_ds, full_ds, eval_transform),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    # --- Step 3: 模型 ---
    model = CNN1D(in_channels=128, num_classes=len(class_names), dropout=0.3).to(DEVICE)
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

    # --- Step 5: 测试 ---
    model.load_state_dict(torch.load(CHECKPOINT))
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n测试集准确率: {test_acc:.4f}")

    model.eval()
    all_probs = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            all_probs.append(F.softmax(model(inputs.to(DEVICE)), dim=1).cpu())
    test_probs = torch.cat(all_probs).numpy()

    # --- 评估图 ---
    plot_training_curves(history, save_path=f"{RESULTS_DIR}/training_curves.png")
    plot_confusion_matrix(test_labels, test_preds, class_names,
                          save_path=f"{RESULTS_DIR}/confusion_matrix.png")
    plot_roc_curves(test_labels.numpy(), test_probs, class_names,
                    save_path=f"{RESULTS_DIR}/roc_curves.png")
    print_classification_report(test_labels, test_preds, class_names,
                                save_path=f"{RESULTS_DIR}/report.txt")

    print("\n实验 04 完成！")


if __name__ == "__main__":
    main()
