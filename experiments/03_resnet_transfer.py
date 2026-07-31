"""实验 03：ResNet18 迁移学习 + 多通道 delta 输入
两个关键改进（相对 02 系列）:
1. 梅尔频谱 + delta + delta-delta → 3 通道输入（天然匹配 ResNet conv1）
2. 两阶段训练：冻结 backbone 训 FC → 全解冻精调
"""  

import sys, os, re
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision import models

from src.dataset import DeepShipDataset
from src.audio_utils import compute_global_stats
from src.utils import (
    train_model, evaluate,
    print_classification_report, plot_confusion_matrix,
    plot_training_curves, plot_roc_curves, set_chinese_font,
)

# --- 配置 ---
SEG_DIR = "data/segments"
RESULTS_DIR = "results/03_resnet"
CHECKPOINT_PHASE1 = "checkpoints/resnet_phase1.pth"
CHECKPOINT_PHASE2 = "checkpoints/resnet_phase2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 30
LR1 = 0.001
LR2 = 0.0001

os.makedirs(RESULTS_DIR, exist_ok=True)
set_chinese_font()
print(f"设备: {DEVICE}")


# ============================================================
# 数据增广（同 02c）
# ============================================================

class SpecAugment:
    """频谱图增广: TimeMask + FreqMask + 高斯噪声"""
    def __init__(self, time_mask=10, freq_mask=10, noise_std=0.02):
        self.tm = T.TimeMasking(time_mask)
        self.fm = T.FrequencyMasking(freq_mask)
        self.noise = noise_std

    def __call__(self, x):
        x = self.tm(x)
        x = self.fm(x)
        return x + torch.randn_like(x) * self.noise


# ============================================================
# 多通道 delta 变换
# ============================================================

def to_multichannel(x):
    """单通道 mel → 3 通道 (mel, delta, delta-delta)"""
    d1 = torchaudio.functional.compute_deltas(x)       # 一阶差分
    d2 = torchaudio.functional.compute_deltas(d1)       # 二阶差分
    return torch.cat([x, d1, d2], dim=0)                # (1,128,T) → (3,128,T)


# ============================================================
# 按原始录音分组 split（同 02b/02c）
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
    """给 Subset 挂不同 transform。"""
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
# 模型
# ============================================================

def build_resnet18(num_classes):
    """预训练 ResNet18，3 通道 conv1 无需修改，只换 FC 头。"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_backbone(model):
    """只保留 fc 层可训练。"""
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc")


# ============================================================
# 主流程
# ============================================================

def main():
    # --- Step 1: 数据 + 按录音 split ---
    full_ds = DeepShipDataset(SEG_DIR)
    class_names = full_ds.get_class_names()

    train_idx, val_idx, test_idx = split_by_recording(full_ds.file_paths, full_ds.labels)
    train_ds, val_ds, test_ds = Subset(full_ds, train_idx), Subset(full_ds, val_idx), Subset(full_ds, test_idx)
    print(f"训练 {len(train_idx)} 段 | 验证 {len(val_idx)} 段 | 测试 {len(test_idx)} 段")

    # --- Step 2: 算全局 mean/std（单通道，用于后续可能的归一化）---
    temp_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    global_mean, global_std = compute_global_stats(temp_loader, str(DEVICE))
    print(f"单通道统计: mean={global_mean:.4f}, std={global_std:.4f}")

    # 训练集: 增广 + 多通道
    train_aug = lambda x: to_multichannel(SpecAugment()(x))
    # 验证/测试集: 只多通道，不增广
    eval_tr = lambda x: to_multichannel(x)

    train_loader = DataLoader(
        TransformWrapper(train_ds, full_ds, train_aug),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        TransformWrapper(val_ds, full_ds, eval_tr),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        TransformWrapper(test_ds, full_ds, eval_tr),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    # --- Step 3: 模型 ---
    model = build_resnet18(len(class_names)).to(DEVICE)

    # ============================================================
    # Phase 1: 冻结 backbone（只训 FC 头）
    # ============================================================
    print("\n" + "=" * 50)
    print(f"Phase 1: 冻结 backbone，训练 FC 头 ({PHASE1_EPOCHS} epochs)")
    print("=" * 50)

    freeze_backbone(model)
    history1 = train_model(
        model, train_loader, val_loader,
        nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=LR1),
        DEVICE, num_epochs=PHASE1_EPOCHS, save_path=CHECKPOINT_PHASE1,
    )

    # ============================================================
    # Phase 2: 全解冻 → 低 lr 精调
    # ============================================================
    print("\n" + "=" * 50)
    print(f"Phase 2: 全解冻，精调 ({PHASE2_EPOCHS} epochs)")
    print("=" * 50)

    model.load_state_dict(torch.load(CHECKPOINT_PHASE1))  # 恢复 phase 1 最佳
    for p in model.parameters():
        p.requires_grad = True

    history = train_model(
        model, train_loader, val_loader,
        nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=LR2),
        DEVICE, num_epochs=PHASE2_EPOCHS, save_path=CHECKPOINT_PHASE2,
    )

    # --- Step 4: 测试 ---
    model.load_state_dict(torch.load(CHECKPOINT_PHASE2))
    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, nn.CrossEntropyLoss(), DEVICE)
    print(f"\n测试集准确率: {test_acc:.4f}")

    model.eval()
    all_probs = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            all_probs.append(F.softmax(model(inputs.to(DEVICE)), dim=1).cpu())
    test_probs = torch.cat(all_probs).numpy()

    # --- 评估图 ---
    plot_training_curves(history, save_path=f"{RESULTS_DIR}/training_curves_phase2.png")
    plot_confusion_matrix(test_labels, test_preds, class_names,
                          save_path=f"{RESULTS_DIR}/confusion_matrix.png")
    plot_roc_curves(test_labels.numpy(), test_probs, class_names,
                    save_path=f"{RESULTS_DIR}/roc_curves.png")
    print_classification_report(test_labels, test_preds, class_names,
                                save_path=f"{RESULTS_DIR}/report.txt")

    print("\n实验 03 完成！")


if __name__ == "__main__":
    main()
