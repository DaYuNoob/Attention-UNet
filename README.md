# 基于 YOLO-AttentionUNet 的零件边缘检测

工业零件边缘检测与分割，结合 **YOLO 分割模型** 与 **Attention U-Net**，支持从合成数据生成、视频帧自动标注到模型训练与推理的完整流程。

## ✨ 项目亮点

- **实际工业场景驱动** — 针对真实焊接质检需求设计，面向实际产线落地，而非公开数据集竞赛刷榜。
- **完整技术链路** — 从数据采集、LabelMe 标注、YOLO 粗分割、Attention U-Net / Swin Transformer 精修到 mAP 评估，全流程跑通。
- **模块化架构** — YOLO 负责粗定位与伪标签生成，Attention U-Net / Swin-Attention U-Net 负责边缘精修，两个模块可独立迭代、灵活替换。
- **小样本落地验证** — 用少量数据（50 张精标 + 伪标签自动扩增策略）完成模型微调，验证了低成本方案在工业场景的可落地性。
- **指标可量化** — mAP50 达到 95.6%，有明确的实验数据支撑。

## 🧠 模型架构

### 1. Attention U-Net
自定义 U-Net 结构，在跳跃连接中引入 **注意力门控（Attention Gate）**，让解码器聚焦于前景区域。

- 编码器：4 层 DoubleConv（32→64→128→256）+ MaxPool
- 瓶颈层：DoubleConv(256, 512)
- 解码器：4 层转置卷积上采样 + Attention Gate + Skip Connection
- 输出：1×1 Conv → 单通道分割掩码

### 2. Swin-Attention U-Net
以 **Swin Transformer** 替换 CNN 编码器，保留 Attention U-Net 解码器。

```
Swin Encoder → 1×1 Conv 通道对齐 → Attention U-Net Decoder → Mask
```

- 骨干网络：`swin_tiny_patch4_window7_224`（timm 预训练）
- 输出 4 个多尺度特征图：H/4, H/8, H/16, H/32
- 解码器结构与 Attention U-Net 一致，解码器宽度 [32, 64, 128, 256]

## 📁 项目结构

```
├── attention_unet_model.py        # Attention U-Net 模型 + 数据集 + 损失函数
├── attention_unet_train.ipynb     # Attention U-Net 训练 Notebook
├── attention_unet_test.py         # Attention U-Net 推理可视化
├── swin_trans_unet_model.py       # Swin-Attention U-Net 模型
├── swin_trans_unet_train.ipynb    # Swin-Attention U-Net 训练 Notebook
├── swin_attention_unet_test.py    # Swin-Attention U-Net 推理可视化
├── swin-trans_unet_test.py        # Swin-Attention U-Net 备选测试脚本
├── train.py                       # YOLO 分割训练脚本
├── predict.py                     # YOLO 分割推理脚本
├── mask_generate.py               # 视频抽帧 + YOLO 自动标注生成训练数据
├── generate_synthetic.py          # 六边形零件合成数据生成器
├── json2txt.py                    # LabelMe JSON → YOLO 分割格式转换
├── results/                       # 推理可视化结果
├── runs/segment/train-4/          # YOLO 训练输出（曲线/权重/混淆矩阵）
└── pyproject.toml
```

## ⚙️ 依赖

```
torch >= 2.0
ultralytics (YOLOv8)
timm >= 0.9
albumentations
opencv-python
numpy
matplotlib
Pillow
tqdm
```

## 🚀 快速开始

### 1. 生成合成数据

生成不规则六边形零件的合成图像用于 YOLO 分割训练：

```bash
python generate_synthetic.py
```

配置参数在 `generate_synthetic.py` 的 `CONFIG` 字典中：
- `num_train` / `num_val`：训练/验证集数量
- `image_size`：图像尺寸（默认 256×256）
- `edge_ratios`：六边形边长比例
- `bg_type_weights`：背景类型权重（纯色/渐变/纹理）

### 2. 训练 YOLO 分割模型

```bash
python train.py
```

默认使用 `yolov8n-seg.pt` 预训练权重。训练参数可在 `train.py` 中调整。

### 3. 视频抽帧 + 自动标注

用训练好的 YOLO 模型从视频中均匀抽帧，自动生成分割掩码作为 Attention U-Net 的训练数据：

```bash
python mask_generate.py
```

配置项：
- `VIDEO_DIR`：视频文件目录
- `MODEL_PATH`：训练好的 YOLO 模型路径
- `TARGET_FRAMES`：目标总帧数

### 4. 训练 Attention U-Net

使用 Jupyter Notebook 或在脚本中导入：

```python
from attention_unet_model import AttentionUNet, UNetDataset, CombinedLoss

model = AttentionUNet()
# 详见 attention_unet_train.ipynb
```

### 5. 训练 Swin-Attention U-Net

```python
from swin_trans_unet_model import SwinAttentionUNet
from attention_unet_model import UNetDataset, CombinedLoss

model = SwinAttentionUNet(pretrained=True)
# 详见 swin_trans_unet_train.ipynb
```

### 6. 推理与可视化

```bash
# Attention U-Net 推理
python attention_unet_test.py

# Swin-Attention U-Net 推理
python swin_attention_unet_test.py
```

结果保存到 `results/` 目录，每张图包含：原图 | 真实掩码 | 预测掩码。

## 📝 标签格式转换

LabelMe JSON 标注 → YOLO 分割 txt 格式：

```bash
python json2txt.py
```

支持形状类型：`rectangle`、`line`（自动扩展为条带多边形）、`polygon`、`linestrip`。

## 📊 损失函数

- **BCELoss + DiceLoss** 组合损失（`CombinedLoss`）
- 权重默认 0.5 : 0.5，可在初始化时调整
- 支持 `weight_bce` / `weight_dice` 参数

## 📋 数据目录结构

```
data/
├── images/
│   ├── train/          # 训练图像
│   └── val/            # 验证图像
├── labels/
│   ├── train/          # YOLO 标注 txt
│   └── val/
└── dataset.yaml        # YOLO 数据集配置

unet_data/              # Attention U-Net 数据
├── train/
│   ├── images/         # 训练图像
│   └── masks/          # 训练掩码（与图像同名）
└── val/
    ├── images/
    └── masks/
```
