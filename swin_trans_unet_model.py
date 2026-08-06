"""
Swin Transformer + Attention U-Net 分割模型
===========================================
架构思路 (三步拼接)：
  ① Swin 编码器 → 4 个多尺度特征图 (timm, features_only=True)
  ② 1×1 Conv 通道对齐  → 映射到解码器期望的通道数
  ③ Attention U-Net 解码器 → 逐层上采样 + 注意力门控 → 分割掩码

Swin-B 特征维度 (输入 224×224):
  Stage 0: (B, 128, 56, 56)    Stage 1: (B, 256, 28, 28)
  Stage 2: (B, 512, 14, 14)    Stage 3: (B, 1024, 7, 7)

解码器通道: [32, 64, 128, 256]

注意: Swin window attention 限制输入必须是 patch_size × window_size = 28 的倍数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from attention_unet_model import CombinedLoss


# ==================== 基础组件 ====================
class DoubleConv(nn.Module):
    """Conv→BN→ReLU→Conv→BN→ReLU"""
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
    """注意力门控: g(解码器) 过滤 x(编码器跳跃连接)"""
    def __init__(self, x_ch, g_ch, mid_ch):
        super().__init__()
        self.W_x = nn.Sequential(nn.Conv2d(x_ch, mid_ch, 1), nn.BatchNorm2d(mid_ch))
        self.W_g = nn.Sequential(nn.Conv2d(g_ch, mid_ch, 1), nn.BatchNorm2d(mid_ch))
        self.psi = nn.Sequential(nn.Conv2d(mid_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, x, g):
        g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(F.relu(self.W_x(x) + self.W_g(g)))


# ==================== 主模型 ====================
class SwinAttentionUNet(nn.Module):
    """
    Swin Transformer (编码器) + Attention U-Net (解码器/分割头)

    拼接方式:
      Swin Stage0 ──→ skip_conv (128→32)  ──→ Attention Gate ──→ Decoder
      Swin Stage1 ──→ skip_conv (256→64)  ──→ Attention Gate ──→ Decoder
      Swin Stage2 ──→ skip_conv (512→128) ──→ Attention Gate ──→ Decoder
      Swin Stage3 ──→ skip_conv (1024→256)──→ Bottleneck ──────→ Decoder
    """

    def __init__(self,
                 model_name='swin_tiny_patch4_window7_224',
                 pretrained=True,
                 freeze_backbone=False):
        super().__init__()

        # ===== ① Swin 编码器 =====
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,  # 加载预训练参数
            num_classes=0,
            features_only=True  # 不返回最终结果，而是返回四个阶段的特征图
        )
        # 解除输入尺寸限制 + 启用动态 attention mask
        self.encoder.patch_embed.img_size = None
        self._enable_dynamic_mask()

        enc_chs = self.encoder.feature_info.channels()   # [96, 192, 384, 768] 获得每个特征图的通道数
        dec_chs = [32, 64, 128, 256]

        if freeze_backbone:
            self.encoder.requires_grad_(False)

        # ===== ② 通道对齐层 (1×1 Conv) =====
        self.skip1 = nn.Conv2d(enc_chs[0], dec_chs[0], 1)   # 96 → 32
        self.skip2 = nn.Conv2d(enc_chs[1], dec_chs[1], 1)   # 192 → 64
        self.skip3 = nn.Conv2d(enc_chs[2], dec_chs[2], 1)   # 384 → 128
        self.skip4 = nn.Conv2d(enc_chs[3], dec_chs[3], 1)   # 768 → 256

        # ===== ③ 解码器 (与 AttentionUNet 结构一致) =====
        # Bottleneck: 768 → 512
        self.bottleneck = DoubleConv(enc_chs[3], 512)

        # Level 4: 512 → 256 (H/32 → H/16)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = DoubleConv(512, 256)      # cat(up:256, skip:256) = 512
        self.att4 = AttentionGate(256, 256, 128)

        # Level 3: 256 → 128 (H/16 → H/8)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = DoubleConv(256, 128)      # cat(up:128, skip:128) = 256
        self.att3 = AttentionGate(128, 128, 64)

        # Level 2: 128 → 64 (H/8 → H/4)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = DoubleConv(128, 64)       # cat(up:64, skip:64) = 128
        self.att2 = AttentionGate(64, 64, 32)

        # Level 1: 64 → 32 (H/4 → H/2)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = DoubleConv(64, 32)        # cat(up:32, skip:32) = 64
        self.att1 = AttentionGate(32, 32, 16)

        # 输出: 32 → 1
        self.out_conv = nn.Conv2d(32, 1, 1)

    # ---- 辅助方法 ----
    # 这段代码是在给 timm 的 Swin 编码器开启“动态注意力掩码”，让模型能更稳妥地接受不同尺寸的图片。
    def _enable_dynamic_mask(self):
        from timm.models.swin_transformer import SwinTransformerBlock
        for m in self.encoder.modules():
            if isinstance(m, SwinTransformerBlock):
                m.dynamic_mask = True

    @staticmethod
    def _nchw(feat):
        """timm Swin 输出 (B,H,W,C) → PyTorch 标准 (B,C,H,W)"""
        return feat.permute(0, 3, 1, 2).contiguous()

    # ---- 前向传播 ----
    def forward(self, x):
        _, _, H, W = x.shape

        # 自动 padding 到 28 的倍数 (Swin window 要求)
        pad_h = (28 - H % 28) % 28
        pad_w = (28 - W % 28) % 28
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        # ---- ① Swin 编码器 ----
        feats = self.encoder(x)                    # 4×(B,H,W,C)

        # ---- ② 格式转换 + 通道对齐 ----
        s1 = self.skip1(self._nchw(feats[0]))      # (B, 32,  H/4,  W/4)
        s2 = self.skip2(self._nchw(feats[1]))      # (B, 64,  H/8,  W/8)
        s3 = self.skip3(self._nchw(feats[2]))      # (B, 128, H/16, W/16)
        s4 = self.skip4(self._nchw(feats[3]))      # (B, 256, H/32, W/32)

        # ---- ③ 解码器 + 注意力门控 ----
        b = self.bottleneck(self._nchw(feats[3]))  # (B, 512, H/32, W/32)

        d4 = self.up4(b)                           # (B, 256, H/16, W/16)
        d4 = self.dec4(torch.cat([d4, F.interpolate(
            self.att4(s4, d4), size=d4.shape[2:],
            mode='bilinear', align_corners=False)], dim=1)) # 注意力出来后的尺寸s4（x）的尺寸，所以还要再套一层，将其采样成d4(g)的尺寸

        d3 = self.up3(d4)                          # (B, 128, H/8, W/8)
        d3 = self.dec3(torch.cat([d3, F.interpolate(
            self.att3(s3, d3), size=d3.shape[2:],
            mode='bilinear', align_corners=False)], dim=1))

        d2 = self.up2(d3)                          # (B, 64, H/4, W/4)
        d2 = self.dec2(torch.cat([d2, F.interpolate(
            self.att2(s2, d2), size=d2.shape[2:],
            mode='bilinear', align_corners=False)], dim=1))

        d1 = self.up1(d2)                          # (B, 32, H/2, W/2)
        d1 = self.dec1(torch.cat([d1, F.interpolate(
            self.att1(s1, d1), size=d1.shape[2:],
            mode='bilinear', align_corners=False)], dim=1))

        # ---- 输出 + 裁剪 padding ----
        out = self.out_conv(d1)                    # (B, 1, H/2, W/2)
        out = F.interpolate(out, size=(H + pad_h, W + pad_w),
                            mode='bilinear', align_corners=False)
        if pad_h or pad_w:
            out = out[:, :, :H, :W]
        return out


# ==================== 快速测试 ====================
if __name__ == '__main__':
    print("1. 创建模型 (pretrained=False，不需要联网)...")
    model = SwinAttentionUNet(pretrained=False)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   总参数: {total/1e6:.2f}M  |  可训练: {trainable/1e6:.2f}M")

    print("\n2. 前向传播测试 (不同输入尺寸)...")
    model.eval()
    with torch.no_grad():
        for size in [224, 256, 280, 512]:
            x = torch.randn(2, 3, size, size)
            y = model(x)
            print(f"   {size}x{size}  ->  {y.shape[2]}x{y.shape[3]}  OK")

    print("\nModel ready for training!")
