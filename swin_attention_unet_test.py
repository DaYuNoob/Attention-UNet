import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # 解决 PyTorch MKL 与 OpenCV OpenMP 冲突

import torch
import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False  # 负号正常显示
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from swin_trans_unet_model import SwinAttentionUNet, CombinedLoss
from attention_unet_model import UNetDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ========== 推理 transform：必须和训练时一致 ==========
# 模型是用 Normalize(mean, std) 训练的，推理也必须走同样的归一化
MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)

transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

model = SwinAttentionUNet(pretrained=False).to(device)
model.load_state_dict(torch.load("swin_attention_unet_best.pth", map_location=device))
model.eval()

# 加载验证集（必须带 transform，和训练时一样）
val_dataset = UNetDataset(
    image_dir="unet_data/val/images",
    mask_dir="unet_data/val/masks",
    transform=transform
)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# 创建保存目录
os.makedirs("results", exist_ok=True)

# 推理
with torch.no_grad():
    for idx, (images, masks) in enumerate(val_loader):
        if idx >= 20:  # 只跑前20张，够看了
            break

        images = images.to(device)
        outputs = model(images)          # [1, 1, H, W] logits
        pred = torch.sigmoid(outputs)    # 转为概率 0~1
        pred = (pred > 0.5).float()      # 二值化

        # 转为 numpy
        # 原图：反归一化恢复到 0~1 才能正确显示
        img = images[0].cpu().permute(1, 2, 0).numpy()
        img = img * np.array(STD) + np.array(MEAN)
        img = np.clip(img, 0, 1)

        mask = masks[0].cpu().squeeze(0).numpy()
        pred = pred[0].cpu().squeeze(0).numpy()

        # 保存
        plt.figure(figsize=(15, 5))

        # 原图
        plt.subplot(1, 3, 1)
        plt.imshow(img)
        plt.title("原图")
        plt.axis('off')

        # 真实掩码
        plt.subplot(1, 3, 2)
        plt.imshow(mask, cmap='gray')
        plt.title("真实掩码")
        plt.axis('off')

        # 预测掩码
        plt.subplot(1, 3, 3)
        plt.imshow(pred, cmap='gray')
        plt.title("预测掩码")
        plt.axis('off')

        plt.savefig(f"results/result_{idx+1:03d}.png")
        plt.close()

print("可视化结果已保存到 results/ 文件夹")