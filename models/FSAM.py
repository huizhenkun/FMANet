import torch
import torch.nn as nn

# 请确保已安装 torch-wavelets: pip install torch-wavelets
from models.torch_wavelets import DWT_2D, IDWT_2D   # 注意：实际导入可能为 from torch_wavelets import DWT_2D, IDWT_2D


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


class WaveletAttentionBranch(nn.Module):
    """频率域分支：小波变换 + 子带通道注意力"""
    def __init__(self, channels, reduction=16, wave='haar'):
        super(WaveletAttentionBranch, self).__init__()
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.dwt = DWT_2D(wave=wave)
        self.idwt = IDWT_2D(wave=wave)
        self.att_LL = ChannelAttention(channels, reduction)
        self.att_LH = ChannelAttention(channels, reduction)
        self.att_HL = ChannelAttention(channels, reduction)
        self.att_HH = ChannelAttention(channels, reduction)

    def forward(self, x):
        conv_out = self.conv3x3(x)
        coeffs = self.dwt(conv_out)           # 输出形状: [B, 4*C, H/2, W/2]
        LL, LH, HL, HH = torch.chunk(coeffs, 4, dim=1)
        LL = self.att_LL(LL)
        LH = self.att_LH(LH)
        HL = self.att_HL(HL)
        HH = self.att_HH(HH)
        coeffs_processed = torch.cat([LL, LH, HL, HH], dim=1)
        recon = self.idwt(coeffs_processed)   # 输出形状: [B, C, H, W]
        fused = conv_out + recon
        out = x + fused
        return out


class ParallelMultiScaleStripBranch(nn.Module):
    """空间域分支：并行多尺度条带卷积（水平+垂直）+ 原始特征跳跃连接"""
    def __init__(self, channels, groups=8):
        super(ParallelMultiScaleStripBranch, self).__init__()
        self.groups = groups
        assert channels % groups == 0
        inner_channels = channels // groups

        # 水平条带卷积（多尺度）
        self.horiz_convs = nn.ModuleList([
            nn.Conv2d(inner_channels, inner_channels, (1, 7), padding=(0, 3), groups=inner_channels),
            nn.Conv2d(inner_channels, inner_channels, (1, 11), padding=(0, 5), groups=inner_channels),
            nn.Conv2d(inner_channels, inner_channels, (1, 21), padding=(0, 10), groups=inner_channels)
        ])
        # 垂直条带卷积（多尺度）
        self.vert_convs = nn.ModuleList([
            nn.Conv2d(inner_channels, inner_channels, (7, 1), padding=(3, 0), groups=inner_channels),
            nn.Conv2d(inner_channels, inner_channels, (11, 1), padding=(5, 0), groups=inner_channels),
            nn.Conv2d(inner_channels, inner_channels, (21, 1), padding=(10, 0), groups=inner_channels)
        ])

        self.norm_h = nn.GroupNorm(inner_channels, inner_channels)
        self.norm_v = nn.GroupNorm(inner_channels, inner_channels)

        # 原始特征的 1x1 卷积
        self.shortcut_conv = nn.Conv2d(inner_channels, inner_channels, 1)

        # 最终融合卷积
        self.fusion_conv = nn.Conv2d(inner_channels, inner_channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        G = self.groups
        inner_c = C // G
        x_group = x.reshape(B * G, inner_c, H, W)

        # 水平分支
        horiz_out = 0
        for conv in self.horiz_convs:
            horiz_out = horiz_out + conv(x_group)
        horiz_out = self.norm_h(horiz_out)

        # 垂直分支
        vert_out = 0
        for conv in self.vert_convs:
            vert_out = vert_out + conv(x_group)
        vert_out = self.norm_v(vert_out)

        # 原始特征经过 1x1 卷积
        shortcut = self.shortcut_conv(x_group)

        # 融合并恢复形状
        combined = horiz_out + vert_out + shortcut
        out = self.fusion_conv(combined)
        out = out.reshape(B, C, H, W)
        return out


class FSA(nn.Module):
    """
    FSA (Frequency-Spatial Attention) 频率-空间注意力模块
    并行双分支：
        - 频率域分支：小波变换 + 子带通道注意力
        - 空间域分支：并行多尺度条带卷积 + 原始特征跳跃连接
    融合方式：通道拼接后 1x1 卷积
    """
    def __init__(self, channels, reduction=16, groups=8, wave='haar'):
        super(FSA, self).__init__()
        self.freq_branch = WaveletAttentionBranch(channels, reduction, wave)
        self.spatial_branch = ParallelMultiScaleStripBranch(channels, groups)
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(self, x):
        freq_out = self.freq_branch(x)
        spatial_out = self.spatial_branch(x)
        concat = torch.cat([freq_out, spatial_out], dim=1)
        out = self.fusion_conv(concat)
        return out


# 测试代码
if __name__ == "__main__":
    x = torch.randn(2, 32, 64, 64)
    model = FSA(channels=32, reduction=8, groups=8, wave='haar')
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape} (FSA)")