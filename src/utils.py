"""训练工具、评估指标、可视化"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)


def set_chinese_font():
    """配置 matplotlib 字体：中文宋体，英文和数字 Times New Roman
    依赖：Windows 系统自带 STSong/SimSun
    Linux/macOS 需安装 Noto Serif SC 或更换字体名"""
    plt.rcParams['font.family'] = ['serif', 'sans-serif']          # 先后搜索两个字体族
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']  # 英文 → TNR
    plt.rcParams['font.sans-serif'] = ['STSong', 'SimSun', 'Microsoft YaHei']  # 中文 → 宋体
    plt.rcParams['mathtext.fontset'] = 'stix'  # 数学公式匹配 Times 风格
    plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 训练 / 评估函数
# ============================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch，返回平均 loss 和准确率。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """在验证/测试集上评估，返回 loss、准确率和预测/标签。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    avg_loss = total_loss / total
    acc = correct / total
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    return avg_loss, acc, all_preds, all_labels


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    num_epochs: int = 30,
    save_path: str = None,
):
    """完整训练流程，每个 epoch 打印训练/验证指标，保存最佳模型。

    Returns
    -------
    history : dict
        包含 train_loss, train_acc, val_loss, val_acc 的列表。
    """
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:2d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # 保存最佳模型
        if val_acc > best_val_acc and save_path:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  -> 保存最佳模型 (val_acc={best_val_acc:.4f})")

    return history


# ============================================================
# 评估指标（基于预测/标签张量，延续上一章 sklearn 风格）
# ============================================================

def print_classification_report(y_true, y_pred, class_names, save_path: str = None):
    """打印并保存 sklearn classification report。"""
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    print(report)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(report)


def plot_confusion_matrix(
    y_true, y_pred, class_names, normalize: bool = True, save_path: str = None
):
    """画混淆矩阵热力图。

    Parameters
    ----------
    normalize : bool
        True: 按行归一化为百分比；False: 绝对数量。
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2f" if normalize else "d",
        xticklabels=class_names, yticklabels=class_names,
        cmap="Blues", square=True,
    )
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.title("混淆矩阵" + ("（归一化）" if normalize else ""))

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")
    plt.show()


def plot_roc_curves(y_true, y_pred_probs, class_names, save_path: str = None):
    """画多分类 ROC 曲线（宏平均 + 每类单独）。

    Parameters
    ----------
    y_pred_probs : np.ndarray
        形状 (n_samples, n_classes)，softmax 概率输出。
    """
    plt.figure(figsize=(7, 6))

    # 每类 ROC
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true == i, y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    # 宏平均
    all_fpr = np.unique(np.concatenate([
        roc_curve(y_true == i, y_pred_probs[:, i])[0] for i in range(len(class_names))
    ]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(class_names)):
        fpr, tpr, _ = roc_curve(y_true == i, y_pred_probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(class_names)
    macro_auc = auc(all_fpr, mean_tpr)
    plt.plot(all_fpr, mean_tpr, "k--", linewidth=2, label=f"宏平均 (AUC={macro_auc:.3f})")

    plt.plot([0, 1], [0, 1], "gray", linestyle=":", alpha=0.5, label="随机 (AUC=0.500)")
    plt.xlabel("假正率 (FPR)")
    plt.ylabel("真正率 (TPR)")
    plt.title("ROC 曲线")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")
    plt.show()


def plot_training_curves(history: dict, save_path: str = None):
    """画训练过程中的 loss 和 accuracy 曲线。"""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="训练 Loss")
    ax1.plot(epochs, history["val_loss"], label="验证 Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss 曲线")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="训练准确率")
    ax2.plot(epochs, history["val_acc"], label="验证准确率")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("准确率")
    ax2.set_title("准确率曲线")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")
    plt.show()
