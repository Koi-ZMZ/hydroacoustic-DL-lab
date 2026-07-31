"""实验 02c：数据增广 + Dropout 正则化（在 02b 按录音分组 split 基础上）
新增: TimeMasking, FrequencyMasking, 噪声叠加, Dropout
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
RESULTS_DIR = "results/02c_cnn_aug"
CHECKPOINT = "checkpoints/cnn_best_v3.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_EPOCHS = 30
LR = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)
set_chinese_font()
print(f"设备: {DEVICE}")


# ============================================================
# 数据增广 —— 频谱图专用，不是图像增广
# ============================================================

class SpecAugment:
    """梅尔频谱图增广：时间掩码 + 频率掩码 + 高斯噪声。"""
    def __init__(self, time_mask=10, freq_mask=10, noise_std=0.02):
        self.time_mask = T.TimeMasking(time_mask)
        self.freq_mask = T.FrequencyMasking(freq_mask)
        self.noise_std = noise_std

    def __call__(self, x):
        # x: (1, n_mels, time_frames)
        x = self.time_mask(x)
        x = self.freq_mask(x)
        noise = torch.randn_like(x) * self.noise_std
        return x + noise


# ============================================================
# 模型 —— 加了 Dropout 的 SimpleCNN
# ============================================================

class SimpleCNN_Dropout(nn.Module):
    """三层卷积 + Dropout + 两层全连接"""
    def __init__(self, num_classes=4, dropout=0.3):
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
        self.dropout = nn.Dropout(dropout)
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
        x = self.dropout(x)               # ← 新增：随机置零神经元
        x = F.relu(self.fc1(x))
        x = self.dropout(x)               # ← 新增
        return self.fc2(x)


# ============================================================
# 按原始录音分组 split（同 02b）
# ============================================================

def split_by_recording(file_paths, labels, train_ratio=0.7, val_ratio=0.15):
    groups = defaultdict(list)
    for idx, path in enumerate(file_paths):
        fname = os.path.basename(path)
        source = re.sub(r'_seg\d+\.wav$', '', fname)
        groups[source].append(idx)

    recordings = list(groups.keys())
    n = len(recordings)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    rng = np.random.RandomState(42)
    rng.shuffle(recordings)

    train_recs = recordings[:n_train]
    val_recs = recordings[n_train:n_train + n_val]
    test_recs = recordings[n_train + n_val:]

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
    # --- Step 1: 数据 + 按录音 split ---
    full_ds = DeepShipDataset(SEG_DIR)
    class_names = full_ds.get_class_names()

    train_idx, val_idx, test_idx = split_by_recording(full_ds.file_paths, full_ds.labels)
    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)

    print(f"训练 {len(train_idx)} 段 | 验证 {len(val_idx)} 段 | 测试 {len(test_idx)} 段")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- Step 2: 归一化 ---
    global_mean, global_std = compute_global_stats(train_loader, str(DEVICE))
    print(f"全局统计: mean={global_mean:.4f}, std={global_std:.4f}")

    # --- 关键修改：训练集挂增广 transform，验证/测试集只归一化 ---
    spec_aug = SpecAugment()
    # 训练集：增广 + 归一化
    train_aug = lambda x: (spec_aug(x) - global_mean) / (global_std + 1e-7)
    # 验证/测试集：只归一化
    eval_norm = lambda x: (x - global_mean) / (global_std + 1e-7)

    # 直接修改原 full_ds.transform（因为三个 Subset 共享一个 dataset）
    # Subset 会复用同一个 dataset 对象，所以需要另一种方式：
    # 手动包装一个 wrapper
    class TransformWrapper:
        def __init__(self, subset, dataset, transform):
            self.subset = subset
            self.dataset = dataset
            self.dataset.transform = transform
        def __getitem__(self, idx):
            return self.dataset[self.subset.indices[idx]]
        def __len__(self):
            return len(self.subset)

    train_loader = DataLoader(
        TransformWrapper(train_ds, full_ds, train_aug),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        TransformWrapper(val_ds, full_ds, eval_norm),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        TransformWrapper(test_ds, full_ds, eval_norm),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    # --- Step 3: 模型 ---
    model = SimpleCNN_Dropout(num_classes=len(class_names), dropout=0.3).to(DEVICE)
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

    # --- 画图 ---
    plot_training_curves(history, save_path=f"{RESULTS_DIR}/training_curves.png")
    plot_confusion_matrix(test_labels, test_preds, class_names,
                          save_path=f"{RESULTS_DIR}/confusion_matrix.png")
    plot_roc_curves(test_labels.numpy(), test_probs, class_names,
                    save_path=f"{RESULTS_DIR}/roc_curves.png")
    print_classification_report(test_labels, test_preds, class_names,
                                save_path=f"{RESULTS_DIR}/report.txt")

    print("\n实验 02c 完成！")


if __name__ == "__main__":
    main()
