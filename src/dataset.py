"""DeepshipDataset —— 自定义 PyTorch Dataset，把 wav 转成梅尔频谱图 tensor"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import librosa

from .audio_utils import (
    waveform_to_mel_spectrogram,
    MEL_SAMPLE_RATE,
    MEL_N_MELS,
)


class DeepShipDataset(Dataset):
    """从磁盘加载 wav 片段，实时转为梅尔频谱图。

    目录结构要求（segment_audio 的输出结构）::

        segments_dir/
        ├── Cargo/
        │   ├── 103_seg001.wav
        │   ├── 103_seg002.wav
        │   └── ...
        ├── Passengership/
        ├── Tanker/
        └── Tug/

    类别名从子目录名自动推断，按字母序映射到 0~3。
    """

    def __init__(self, segments_dir: str, transform=None):
        """
        Parameters
        ----------
        segments_dir : str
            切段后的 wav 根目录。
        transform : callable, optional
            对梅尔频谱 tensor 的额外变换（如 Normalize、TimeMasking）。
        """
        self.segments_dir = segments_dir
        self.transform = transform

        # 收集所有 wav 路径和标签
        self.file_paths = []
        self.labels = []

        # 扫描目录，自动识别类别
        class_names = sorted([
            d for d in os.listdir(segments_dir)
            if os.path.isdir(os.path.join(segments_dir, d))
        ])
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        for class_name in class_names:
            class_dir = os.path.join(segments_dir, class_name)
            for root, _, files in os.walk(class_dir):
                for f in files:
                    if f.lower().endswith(".wav"):
                        self.file_paths.append(os.path.join(root, f))
                        self.labels.append(self.class_to_idx[class_name])

        print(f"加载数据集: {len(self.file_paths)} 个片段, {len(self.class_to_idx)} 个类别")
        for name, idx in self.class_to_idx.items():
            count = self.labels.count(idx)
            print(f"  {name}: {count} 段")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        wav_path = self.file_paths[idx]
        label = self.labels[idx]

        # 加载音频（用 librosa 避免 torchaudio 对 FFmpeg DLL 的依赖）
        waveform, sr = librosa.load(wav_path, sr=MEL_SAMPLE_RATE, mono=False)
        if waveform.ndim == 1:
            waveform = torch.from_numpy(waveform).unsqueeze(0)  # → (1, samples)
        else:
            waveform = torch.from_numpy(waveform)  # → (channels, samples)
        sr = int(sr)

        # 转梅尔频谱图
        mel_spec = waveform_to_mel_spectrogram(waveform, MEL_SAMPLE_RATE)

        # 额外变换（如 Normalize、增广）
        if self.transform:
            mel_spec = self.transform(mel_spec)

        return mel_spec, label

    def get_class_names(self):
        """返回类别名列表，按标签索引顺序。"""
        return [self.idx_to_class[i] for i in range(len(self.class_to_idx))]


def create_dataloaders(
    segments_dir: str,
    batch_size: int = 64,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 0,
    train_transform=None,
    eval_transform=None,
):
    """一键创建 train / val / test 三个 DataLoader。

    Parameters
    ----------
    segments_dir : str
        切段后的 wav 根目录。
    batch_size : int
    train_ratio, val_ratio, test_ratio : float
        划分比例，三者之和应为 1.0。
    num_workers : int
        DataLoader 工作进程数，Windows 下建议 0。
    train_transform : callable, optional
        训练集增广变换。
    eval_transform : callable, optional
        验证/测试集的变换（通常只有 Normalize，不做增广）。

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    class_names : list of str
    """
    # 训练集用 train_transform + 增广，验证/测试集只用 eval_transform
    full_dataset = DeepShipDataset(segments_dir, transform=None)
    class_names = full_dataset.get_class_names()

    total = len(full_dataset)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val

    # 固定随机种子，保证每次划分一致
    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # 给三个子集分别设置 transform
    train_ds.dataset.transform = train_transform  # 注意：random_split 返回 Subset，.dataset 是原始 Dataset
    # 这样写有副作用：train/val/test 共用同一个 dataset 对象，transform 会被覆盖
    # 改法：构造三个独立 Dataset 或包装一个 TransformWrapper

    # --- 更好的做法：用 wrapper 避免 transform 互相覆盖 ---
    # 重新构造为三份拷贝
    from copy import deepcopy

    # 训练集（带增广）
    train_dataset = deepcopy(full_dataset)
    train_dataset.transform = train_transform
    train_indices = train_ds.indices
    train_dataset.file_paths = [train_dataset.file_paths[i] for i in train_indices]
    train_dataset.labels = [train_dataset.labels[i] for i in train_indices]

    # 验证集
    val_dataset = deepcopy(full_dataset)
    val_dataset.transform = eval_transform
    val_indices = val_ds.indices
    val_dataset.file_paths = [val_dataset.file_paths[i] for i in val_indices]
    val_dataset.labels = [val_dataset.labels[i] for i in val_indices]

    # 测试集
    test_dataset = deepcopy(full_dataset)
    test_dataset.transform = eval_transform
    test_indices = test_ds.indices
    test_dataset.file_paths = [test_dataset.file_paths[i] for i in test_indices]
    test_dataset.labels = [test_dataset.labels[i] for i in test_indices]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )

    print(f"\n数据集划分: 训练 {n_train}, 验证 {n_val}, 测试 {n_test}")
    return train_loader, val_loader, test_loader, class_names
