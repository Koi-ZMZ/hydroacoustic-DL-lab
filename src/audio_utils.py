"""音频处理工具：切段、梅尔频谱图生成、可视化"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchaudio
import torchaudio.transforms as T
import librosa
from .utils import set_chinese_font

set_chinese_font()


# ============================================================
# 1. 音频切段
# ============================================================

def segment_audio(
    raw_dir: str,
    seg_dir: str,
    target_sr: int = 16000,
    segment_length: float = 3.0,
    skip_dirs: tuple = (),
):
    """将原始音频按固定时长切段，统一重采样到 target_sr。

    Parameters
    ----------
    raw_dir : str
        原始 DeepShip 数据目录，如 ``data/DeepShip/``。
        实际结构: Cargo/*.wav, Passengership/*.wav, ...（单层，每类的 wav 直接放在类目录下）。
    seg_dir : str
        切段输出目录，自动创建子文件夹，结构同 raw_dir。
    target_sr : int
        目标采样率 (Hz)，默认 16000。
    segment_length : float
        每段秒数，默认 3.0。
    skip_dirs : tuple
        跳过的目录名。
    """
    # --- 收集所有 wav 文件（只扫描一级子目录，跳过非目录和非 wav）---
    wav_files = []
    for class_name in os.listdir(raw_dir):
        class_dir = os.path.join(raw_dir, class_name)
        if not os.path.isdir(class_dir) or class_name in skip_dirs:
            continue
        for f in os.listdir(class_dir):
            if f.lower().endswith(".wav"):
                wav_files.append(os.path.join(class_dir, f))

    print(f"找到 {len(wav_files)} 个 wav 文件")

    total_segments = 0
    segment_samples = int(target_sr * segment_length)

    for wav_path in wav_files:
        # 相对于 raw_dir 的路径结构，保持类别子目录
        rel_path = os.path.relpath(wav_path, raw_dir)
        out_subdir = os.path.join(seg_dir, os.path.dirname(rel_path))
        os.makedirs(out_subdir, exist_ok=True)

        # 加载音频（保留原始采样率）
        audio, sr = librosa.load(wav_path, sr=None)

        # 重采样到目标采样率
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

        # 切段
        duration = len(audio)
        num_segments = int(duration // segment_samples)  # 只保留完整段

        base_name = os.path.splitext(os.path.basename(wav_path))[0]

        for i in range(num_segments):
            start = i * segment_samples
            end = start + segment_samples
            segment = audio[start:end]

            out_name = f"{base_name}_seg{i+1:03d}.wav"
            out_path = os.path.join(out_subdir, out_name)

            # 保存为 int16 wav
            segment_int16 = (segment * 32767).astype(np.int16)
            import soundfile as sf
            sf.write(out_path, segment_int16, target_sr)

        total_segments += num_segments
        if num_segments == 0:
            print(f"  [跳过] {rel_path} —— 时长不足 {segment_length}s")

    print(f"切段完成！共生成 {total_segments} 个片段 → {seg_dir}")
    return total_segments


# ============================================================
# 2. 梅尔频谱图
# ============================================================

# 全局参数（方便各实验统一引用）
MEL_SAMPLE_RATE = 16000
MEL_N_FFT = 1024
MEL_HOP_LENGTH = 512
MEL_N_MELS = 128

# 预创建一个 transform 对象，避免每次重复构造
_mel_transform = T.MelSpectrogram(
    sample_rate=MEL_SAMPLE_RATE,
    n_fft=MEL_N_FFT,
    hop_length=MEL_HOP_LENGTH,
    n_mels=MEL_N_MELS,
)


def _load_wav(wav_path: str):
    """用 librosa 加载 wav，返回 (waveform_tensor, sample_rate)。

    torchaudio 2.10+ 默认后端 torchcodec 依赖 FFmpeg DLL，
    在未安装 FFmpeg 的 Windows 上会加载失败，统一走 librosa。
    """
    waveform, sr = librosa.load(wav_path, sr=None, mono=False)
    # librosa 返回 shape=(samples,) 单声道 / (channels, samples) 多声道
    if waveform.ndim == 1:
        waveform = torch.from_numpy(waveform).unsqueeze(0)  # → (1, samples)
    else:
        waveform = torch.from_numpy(waveform)  # → (channels, samples)
    return waveform, int(sr)


def waveform_to_mel_spectrogram(waveform: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
    """将音频波形转为对数域梅尔频谱图。

    Parameters
    ----------
    waveform : torch.Tensor
        音频张量，形状 ``(1, samples)`` 或 ``(samples,)``。
    sample_rate : int
        采样率，默认 16000。

    Returns
    -------
    mel_spec : torch.Tensor
        形状 ``(1, n_mels, time_frames)``，已取 log10。
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)  # → (1, samples)

    mel_spec = _mel_transform(waveform)  # (1, n_mels, time_frames)

    # 对数域（dB 刻度），加小值防止 log(0)
    mel_spec = torch.log10(mel_spec + 1e-6)

    return mel_spec


def compute_global_stats(dataloader, device: str = "cpu"):
    """在训练集上遍历一遍，计算梅尔频谱图的全局 mean 和 std。

    Parameters
    ----------
    dataloader : DataLoader
        每次 yield ``(mel_spec, label)``，mel_spec 形状 ``(1, n_mels, T)``。
    device : str
        "cpu" 或 "cuda"。

    Returns
    -------
    mean : float
    std : float
    """
    mel_sum = 0.0
    mel_sq_sum = 0.0
    total_pixels = 0

    for mel_specs, _ in dataloader:
        batch = mel_specs.to(device)
        mel_sum += batch.sum().item()
        mel_sq_sum += (batch ** 2).sum().item()
        total_pixels += batch.numel()

    mean = mel_sum / total_pixels
    std = (mel_sq_sum / total_pixels - mean ** 2) ** 0.5

    print(f"数据集全局统计: mean = {mean:.4f}, std = {std:.4f}")
    return mean, std


# ============================================================
# 3. 可视化
# ============================================================

def plot_waveform_and_mel(wav_path: str, title: str = None, save_path: str = None):
    """画单个音频的波形图 + 梅尔频谱图（2 行 1 列）。

    Parameters
    ----------
    wav_path : str
        音频文件路径。
    title : str, optional
        图标题。
    save_path : str, optional
        保存路径，不传则只显示不保存。
    """
    waveform, sr = _load_wav(wav_path)
    mel_spec = waveform_to_mel_spectrogram(waveform, sr)

    # 转为 numpy 方便画图
    waveform_np = waveform.squeeze().numpy()
    mel_np = mel_spec.squeeze().numpy()

    time_axis = np.arange(len(waveform_np)) / sr
    mel_time_axis = np.arange(mel_np.shape[1]) * MEL_HOP_LENGTH / sr

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5))

    # 波形
    ax1.plot(time_axis, waveform_np, linewidth=0.5)
    ax1.set_ylabel("幅度")
    ax1.set_xlabel("时间 (s)")
    ax1.set_title(f"波形 — {title}" if title else "波形")

    # 梅尔频谱
    im = ax2.imshow(
        mel_np, origin="lower", aspect="auto",
        extent=[mel_time_axis[0], mel_time_axis[-1], 0, MEL_N_MELS],
        cmap="magma",
    )
    ax2.set_ylabel("梅尔频带")
    ax2.set_xlabel("时间 (s)")
    ax2.set_title(f"梅尔频谱图 — {title}" if title else "梅尔频谱图")
    plt.colorbar(im, ax=ax2, label="log10 能量")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")

    plt.show()


def plot_class_spectrograms(class_dirs: dict, save_path: str = None):
    """每类选一条典型音频，画波形 + 梅尔频谱对比图。

    Parameters
    ----------
    class_dirs : dict
        ``{"类名": "wav文件路径"}``，每个类一个代表样本。
    save_path : str, optional
        保存路径。
    """
    n_classes = len(class_dirs)
    fig, axes = plt.subplots(n_classes, 2, figsize=(12, 2.5 * n_classes))

    if n_classes == 1:
        axes = axes.reshape(1, 2)

    for row, (class_name, wav_path) in enumerate(class_dirs.items()):
        waveform, sr = _load_wav(wav_path)
        mel_spec = waveform_to_mel_spectrogram(waveform, sr)

        wav_np = waveform.squeeze().numpy()
        mel_np = mel_spec.squeeze().numpy()
        t_axis = np.arange(len(wav_np)) / sr
        mt_axis = np.arange(mel_np.shape[1]) * MEL_HOP_LENGTH / sr

        # 波形
        axes[row, 0].plot(t_axis, wav_np, linewidth=0.4, color="steelblue")
        axes[row, 0].set_ylabel("幅度")
        axes[row, 0].set_title(f"{class_name} — 波形")

        # 梅尔频谱
        im = axes[row, 1].imshow(
            mel_np, origin="lower", aspect="auto",
            extent=[mt_axis[0], mt_axis[-1], 0, MEL_N_MELS],
            cmap="magma",
        )
        axes[row, 1].set_ylabel("梅尔频带")
        axes[row, 1].set_title(f"{class_name} — 梅尔频谱图")
        plt.colorbar(im, ax=axes[row, 1])

    for ax in axes.flat:
        ax.set_xlabel("时间 (s)")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")

    plt.show()