import torch
import torch.nn.functional as F
import torch.nn as nn
from models.MSFPConv import MSFPConv
from models.channel_attention import SRM
from models.WaveletAttentionBlock import WaveletAttentionBlock
from models.FSAM import FSA


# ========== 单尺度条状卷积模块 ==========
class StripConv(nn.Module):
    """条状卷积：先水平 (1,k) 再垂直 (k,1)，均为深度卷积（groups=channels）"""
    def __init__(self, channels, k=19):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, (1, k), padding=(0, k//2))
        self.conv2 = nn.Conv2d(channels, channels, (k, 1), padding=(k//2, 0))

    def forward(self, x):
        return self.conv2(self.conv1(x))


# ========== 多尺度条状卷积模块（cat 融合）==========
class MultiScaleStripConv(nn.Module):
    """并行多个尺度的 StripConv，输出通过 cat + 1×1 卷积融合"""
    def __init__(self, channels, kernels=(5, 7, 9)):
        """
        Args:
            channels: 输入通道数，也是最终输出通道数（通过 1×1 卷积调整）
            kernels: 条状卷积的核大小列表，如 (5,7,11)
        """
        super().__init__()
        self.branches = nn.ModuleList([StripConv(channels, k) for k in kernels])
        # 拼接后的通道数 = channels * len(kernels)，降回 channels
        self.fusion_conv = nn.Conv2d(channels * len(kernels), channels, kernel_size=1)

    def forward(self, x):
        # 各分支并行计算
        branch_outs = [branch(x) for branch in self.branches]
        # 在通道维度拼接
        concat = torch.cat(branch_outs, dim=1)   # shape: (B, C*N, H, W)
        # 1x1 卷积融合并降维
        out = self.fusion_conv(concat)            # shape: (B, C, H, W)
        return out


class encoder_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(encoder_block, self).__init__()
        self.down_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # ceil_mode参数取整的时候向上取整，该参数默认为False表示取整的时候向下取整
        self.pool = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        out = self.down_conv(x)
        out_pool = self.pool(out)
        return out, out_pool


class MultiModalInit(nn.Module):
    """多模态分开初始化：分别处理多光谱(4)、SAR(2)、DEM(1)，输出拼接为7通道。
    """
    def __init__(self):
        super(MultiModalInit, self).__init__()

        # 定义单个模态的初始化块（1x1卷积 + 深度可分离卷积）
        """def make_init_block(in_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 1),          # 1x1 卷积
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                # 深度可分离卷积
                nn.Conv2d(in_ch, in_ch, 7, stride=1, padding=3, groups=in_ch),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, in_ch, 1),          # pointwise
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True)
            )"""

        self.ms_init = MultiScaleStripConv(4, kernels=(5, 7, 9))   # 多光谱 4 通道
        self.sar_init = MultiScaleStripConv(2, kernels=(5, 7, 9))  # SAR 2 通道
        self.dem_init = MultiScaleStripConv(1, kernels=(5, 7, 9))  # DEM 1 通道

    def forward(self, x):
        """
        x: (B, 7, H, W) 其中前4通道为多光谱，接着2通道SAR，最后1通道DEM
        """
        ms = x[:, :4, :, :]      # (B,4,H,W)
        sar = x[:, 4:6, :, :]    # (B,2,H,W)
        dem = x[:, 6:7, :, :]    # (B,1,H,W)

        ms_out = self.ms_init(ms)   # (B,4,H,W)
        sar_out = self.sar_init(sar) # (B,2,H,W)
        dem_out = self.dem_init(dem) # (B,1,H,W)

        out = torch.cat([ms_out, sar_out, dem_out], dim=1)  # (B,7,H,W)
        return out


class encoder_1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(encoder_1, self).__init__()
        self.down_conv = nn.Sequential(
            MultiModalInit(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # ceil_mode参数取整的时候向上取整，该参数默认为False表示取整的时候向下取整
        self.pool = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        out = self.down_conv(x)
        out_pool = self.pool(out)
        return out, out_pool



"""class encoder_1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(encoder_1, self).__init__()
        self.down_conv = nn.Sequential(
            MultiModalInit(),
            # Depthwise convolution
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # Pointwise convolution
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # ceil_mode参数取整的时候向上取整，该参数默认为False表示取整的时候向下取整
        self.pool = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        out = self.down_conv(x)
        out_pool = self.pool(out)
        return out, out_pool"""


class Encoder(nn.Module):
    def __init__(self, in_ch):
        super(Encoder, self).__init__()
        self.encoder1 = encoder_1(in_ch, 64)
        self.encoder2 = encoder_block(64, 128)
        self.encoder3 = encoder_block(128, 256)
        self.encoder4 = encoder_block(256, 512)

    def forward(self, x):
        x0, x = self.encoder1(x)
        x1, x = self.encoder2(x)
        x2, x = self.encoder3(x)
        x3, x = self.encoder4(x)
        return x0, x1, x2, x3, x



class decoder(nn.Module):
    def __init__(self, in_channels):
        super(decoder, self).__init__()
        self.up = nn.ConvTranspose2d(2 * in_channels, in_channels, kernel_size=2, stride=2)
        self.Conv = nn.Conv2d(2 * in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.Attention = FSA(in_channels)
        self.up_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            #nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            #nn.GELU()
        )

    def forward(self, x_copy1, x):
        x = self.up(x)
        x = self.Conv(torch.cat([x_copy1, x], 1))
        x = self.Attention(x)
        x = self.up_conv(x)
        return x, x

class FMANet(nn.Module):
    def __init__(self,  num_class, in_ch=7, dims=[64, 128, 256, 512]):
        super(FMANet, self).__init__()
        self.Encoder = Encoder(in_ch)
        self.Bridge = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.Decoder1 = decoder(dims[3])
        self.Decoder2 = decoder(dims[2])
        self.Decoder3 = decoder(dims[1])
        self.Decoder4 = decoder(dims[0])
        self.final_conv = nn.Conv2d(dims[0], num_class, kernel_size=1, stride=1)
        self.Channel_attention = SRM(4 * num_class)
        self.final = nn.Sequential(
            nn.Conv2d(4 * num_class, 4 * num_class, kernel_size=3, stride=1, padding=1, groups=4 * num_class),
            nn.Conv2d(4 * num_class, num_class, kernel_size=1)
        )


        #上采样
        self.up2 = nn.ConvTranspose2d(dims[1], num_class, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(dims[2], num_class, kernel_size=4, stride=4)
        self.up8 = nn.ConvTranspose2d(dims[3], num_class, kernel_size=8, stride=8)

    def forward(self, x):
        xe0, xe1, xe2, xe3, xe = self.Encoder(x)
        x = self.Bridge(xe)
        xd3, x = self.Decoder1(xe3, x)
        xd2, x = self.Decoder2(xe2, x)
        xd1, x = self.Decoder3(xe1, x)
        x, _ = self.Decoder4(xe0, x)
        x = self.final_conv(x)
        xup8 = self.up8(xd3)
        xup4 = self.up4(xd2)
        xup2 = self.up2(xd1)
        x = self.final(self.Channel_attention(torch.cat([x, xup2, xup4, xup8], dim=1)))
        return x







