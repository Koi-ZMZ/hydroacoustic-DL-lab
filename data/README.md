# DeepShip 数据集说明

## 来源
- Kaggle: https://www.kaggle.com/datasets/vasundharauppuluri/deepship-dataset-audio
- 论文: Irfan et al., "DeepShip: An underwater acoustic benchmark dataset and a separable convolution based autoencoder for classification", *Expert Systems with Applications*, 2021.

## 目录结构

```
data/DeepShip/
├── Cargo/                12 个 wav + cargo-metafile
├── Passengership/        20 个 wav + passengership-metafile
├── Tanker/               28 个 wav + tanker-metafile
└── Tug/                   3 个 wav + tug-metafile
```

**单层结构**：每类的 wav 直接放在类目录下，无嵌套子目录。

### -metafile 说明

每个类目录下有一个 `xxx-metafile` 文本文件，记录每段录音的附加信息：

```
序号,船型代码,船名,录制日期,时间戳,时长(秒),频率范围(Hz)
```

例如 Cargo 的第一行：
```
1,70,SEASPAN SWIFT,20171104,203623,458,1583-1981
```

本项目只用 wav 文件，**metafile 仅作参考**，Dataset 加载时会自动跳过非 wav 文件。

## 数据集统计

| 项目 | 详情 |
|------|------|
| 类别数 | 4 |
| 类别 | Cargo(货船) / Passengership(客船) / Tanker(油轮) / Tug(拖船) |
| 原始 wav 数 | 12 + 20 + 28 + 3 = **63 个** |
| 格式 | WAV，采样率不统一 |
| 预处理 | 重采样 16kHz → 3 秒切段 → 梅尔频谱图 |
