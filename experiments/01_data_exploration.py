"""实验 01：DeepShip 数据探索 —— 统计分布 + 波形/梅尔频谱图对比"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import librosa
from src.audio_utils import segment_audio, waveform_to_mel_spectrogram, plot_class_spectrograms
from src.utils import set_chinese_font

set_chinese_font()

# --- 配置 ---
RAW_DIR = "data/DeepShip"
SEG_DIR = "data/segments"
RESULTS_DIR = "results/01_eda"

os.makedirs(RESULTS_DIR, exist_ok=True)


def step1_statistics():
    """统计每类 wav 数量、总时长、采样率分布。"""
    print("=" * 50)
    print("Step 1: 数据集统计")
    print("=" * 50)

    total_duration = 0
    for class_name in sorted(os.listdir(RAW_DIR)):
        class_dir = os.path.join(RAW_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        wavs = [f for f in os.listdir(class_dir) if f.endswith(".wav")]
        durations = [librosa.get_duration(path=os.path.join(class_dir, w)) for w in wavs]
        total_duration += sum(durations)
        print(f"{class_name}: {len(wavs)} 个文件, "
              f"总时长 {sum(durations)/60:.1f} 分钟, "
              f"平均 {np.mean(durations):.1f} 秒/条")

    print(f"\n四类总计: 总时长约 {total_duration/60:.1f} 分钟")
    print(f"预估切段数量（3秒一段）: 约 {int(total_duration/3)} 段")


def step2_pick_samples():
    """每类选一条中间时长的 wav，用于可视化对比。"""
    print("\n" + "=" * 50)
    print("Step 2: 选取代表性样本")
    print("=" * 50)

    samples = {}
    for class_name in sorted(os.listdir(RAW_DIR)):
        class_dir = os.path.join(RAW_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        wavs = [f for f in os.listdir(class_dir) if f.endswith(".wav")]
        # 选中位数时长的文件
        wavs_with_dur = [(w, librosa.get_duration(path=os.path.join(class_dir, w))) for w in wavs]
        wavs_with_dur.sort(key=lambda x: x[1])
        mid_wav = wavs_with_dur[len(wavs_with_dur) // 2][0]
        samples[class_name] = os.path.join(class_dir, mid_wav)
        print(f"{class_name}: {mid_wav} ({wavs_with_dur[len(wavs_with_dur)//2][1]:.1f}s)")

    return samples


def step3_spectrogram_comparison(samples):
    """画四类波形+梅尔频谱对比大图。"""
    print("\n" + "=" * 50)
    print("Step 3: 波形 + 梅尔频谱图对比")
    print("=" * 50)

    save_path = os.path.join(RESULTS_DIR, "class_spectrograms.png")
    plot_class_spectrograms(samples, save_path=save_path)


def step4_segment_and_report():
    """执行切段并报告结果。"""
    print("\n" + "=" * 50)
    print("Step 4: 音频切段")
    print("=" * 50)

    total = segment_audio(RAW_DIR, SEG_DIR, target_sr=16000, segment_length=3.0)

    # 打一个 markdown 文本存结果
    report_path = os.path.join(RESULTS_DIR, "dataset_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# DeepShip 数据集摘要\n\n")
        f.write(f"- 类别: Cargo / Passengership / Tanker / Tug\n")
        f.write(f"- 切段后总片段数: {total}\n")
        f.write(f"- 每段: 3 秒 @ 16kHz → 梅尔频谱图 (128 mel × 94 帧)\n")
    print(f"摘要已保存: {report_path}")


def main():
    step1_statistics()
    samples = step2_pick_samples()
    step3_spectrogram_comparison(samples)
    step4_segment_and_report()
    print("\n实验 01 完成！")


if __name__ == "__main__":
    main()
