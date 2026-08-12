import torch
import torch.nn as nn
from models.torch_wavelets import DWT_2D, IDWT_2D


class ChannelAttention(nn.Module):
    """通道注意力模块（SE风格）"""

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        attn = self.fc(self.gap(x))
        return x * attn


class WaveletAttentionBlock(nn.Module):
    """
    使用本地models.torch_wavelets库实现
    输入特征图尺寸必须为偶数
    """

    def __init__(self, channels, reduction=16, wave='haar'):
        super(WaveletAttentionBlock, self).__init__()
        self.channels = channels
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.dwt = DWT_2D(wave=wave)
        self.idwt = IDWT_2D(wave=wave)

        # 四个子带的通道注意力
        self.att_LL = ChannelAttention(channels, reduction)
        self.att_LH = ChannelAttention(channels, reduction)
        self.att_HL = ChannelAttention(channels, reduction)
        self.att_HH = ChannelAttention(channels, reduction)

    def forward(self, x):
        # 1. 3x3卷积
        conv_out = self.conv3x3(x)

        # 2. 小波分解，得到拼接张量 (B, 4*C, H/2, W/2)
        coeffs = self.dwt(conv_out)

        # 3. 拆分四个子带（每个子带形状 (B, C, H/2, W/2)）
        LL, LH, HL, HH = torch.chunk(coeffs, 4, dim=1)

        # 4. 对每个子带应用通道注意力
        LL = self.att_LL(LL)
        LH = self.att_LH(LH)
        HL = self.att_HL(HL)
        HH = self.att_HH(HH)

        # 5. 重新拼接四个子带
        coeffs_processed = torch.cat([LL, LH, HL, HH], dim=1)

        # 6. 逆小波变换
        recon = self.idwt(coeffs_processed)

        # 7. 与3x3卷积输出残差
        fused = conv_out + recon

        # 8. 与原始输入残差
        out = x + fused
        return out


# 测试代码
if __name__ == "__main__":
    # 输入尺寸必须为偶数
    x = torch.randn(2, 32, 64, 64)
    model = WaveletAttentionBlock(channels=32, reduction=8)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")