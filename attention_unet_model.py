import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image


# ==================== 数据集 ====================
class UNetDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.image_ids = [i for i in os.listdir(image_dir)
                          if i.endswith(('.png', '.jpg'))]

        for img_id in self.image_ids:
            mask_path = os.path.join(mask_dir, img_id)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"掩码文件不存在: {mask_path}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        # 路径拼接
        img_path = os.path.join(self.image_dir, img_id)
        mask_path = os.path.join(self.mask_dir, img_id)
        # 通道转换
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        # 数据类型转换
        image = np.array(image)
        mask = np.array(mask)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            mask = mask.float().unsqueeze(0)
            if mask.max() > 1.0:
                mask = mask / 255.0
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).float().unsqueeze(0) / 255.0

        return image, mask


# ==================== 模型组件 ====================
class DoubleConv(nn.Module):
    """Conv → BN → ReLU → Conv → BN → ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """注意力门控"""
    def __init__(self, x_channels, g_channels, middle_channels):
        super().__init__()
        self.W_x = nn.Sequential(
            nn.Conv2d(x_channels, middle_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(middle_channels),
        )
        self.W_g = nn.Sequential(
            nn.Conv2d(g_channels, middle_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(middle_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(middle_channels, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x, g):
        g = F.interpolate(g, size=x.shape[2:], mode='bilinear',
                          align_corners=False)
        x1 = self.W_x(x)
        g1 = self.W_g(g)
        alpha = self.psi(F.relu(x1 + g1))
        return x * alpha


class AttentionUNet(nn.Module):
    """Attention U-Net"""
    def __init__(self):
        super().__init__()
        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.atte4 = AttentionGate(256, 256, 128)
        self.atte3 = AttentionGate(128, 128, 64)
        self.atte2 = AttentionGate(64, 64, 32)
        self.atte1 = AttentionGate(32, 32, 16)

        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)                             # (32,  256,256)
        e2 = self.enc2(self.pool(e1))                 # (64,  128,128)
        e3 = self.enc3(self.pool(e2))                 # (128,  64, 64)
        e4 = self.enc4(self.pool(e3))                 # (256,  32, 32)

        b = self.bottleneck(self.pool(e4))            # (512,  16, 16)

        d4 = self.up4(b)                              # (256,  32, 32)
        d4 = self.dec4(torch.cat([d4, self.atte4(e4, d4)], dim=1))

        d3 = self.up3(d4)                             # (128,  64, 64)
        d3 = self.dec3(torch.cat([d3, self.atte3(e3, d3)], dim=1))

        d2 = self.up2(d3)                             # (64,  128,128)
        d2 = self.dec2(torch.cat([d2, self.atte2(e2, d2)], dim=1))

        d1 = self.up1(d2)                             # (32,  256,256)
        d1 = self.dec1(torch.cat([d1, self.atte1(e1, d1)], dim=1))

        return self.out_conv(d1)


# ==================== 损失函数 ====================
def dice_coeff(pred_logits, target, smooth=1e-6):
    """Dice 系数，pred_logits 为原始 logits"""
    pred = torch.sigmoid(pred_logits)   # 将 logits 转成概率
    intersection = (pred * target).sum()    # 计算交集，实际意义是计算每个像素的权重图，然后加起来
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


class CombinedLoss(nn.Module):
    """BCE + Dice 组合损失"""
    def __init__(self, weight_bce=0.5, weight_dice=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = 1 - dice_coeff(pred, target)
        return self.weight_bce * bce_loss + self.weight_dice * dice_loss
