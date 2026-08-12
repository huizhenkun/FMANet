import torch
import torch.nn as nn
import torch.nn.functional as F

def _make_divisible(v, divisor=4, min_value=None):
    """确保数值能被 divisor 整除"""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class GroupPinwheelConv(nn.Module):
    """
    分组风车卷积（分辨率不变）
    要求 out_channels 能被 4 整除，且 out_channels//4 能被 groups 整除。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, groups=1, stride=1):
        super().__init__()
        # 不添加断言，但要求调用方保证整除性
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.groups = groups

        # 非对称填充
        pad_configs = [
            (kernel_size - 1, 0, 0, 0),
            (0, kernel_size - 1, 0, 0),
            (0, 0, kernel_size - 1, 0),
            (0, 0, 0, kernel_size - 1)
        ]
        self.pads = nn.ModuleList([nn.ZeroPad2d(p) for p in pad_configs])

        # 水平、垂直卷积，输出通道均为 out_channels // 4
        self.cw = nn.Conv2d(in_channels, out_channels // 4,
                            kernel_size=(1, kernel_size), stride=stride,
                            padding=0, groups=groups, bias=False)
        self.ch = nn.Conv2d(in_channels, out_channels // 4,
                            kernel_size=(kernel_size, 1), stride=stride,
                            padding=0, groups=groups, bias=False)

        # 1x1 融合
        self.fusion = nn.Conv2d(out_channels, out_channels, 1, bias=False)

    def forward(self, x):
        yw0 = self.cw(self.pads[0](x))
        yw1 = self.cw(self.pads[1](x))
        yh0 = self.ch(self.pads[2](x))
        yh1 = self.ch(self.pads[3](x))
        out = torch.cat([yw0, yw1, yh0, yh1], dim=1)
        return self.fusion(out)


class MultiScaleGroupPinwheelConv(nn.Module):
    """并行的多尺度分组风车卷积（4个尺度）"""
    def __init__(self, in_channels, out_channels, scales=[3,5,7,9], groups=4):
        super().__init__()
        # 确保 in_channels 能被 groups 整除
        in_channels = _make_divisible(in_channels, groups)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_branches = len(scales)

        # 每个分支输出通道数，必须同时被4和groups整除，即被4*groups整除
        branch_out = out_channels // self.num_branches
        branch_out = _make_divisible(branch_out, 4 * groups)  # 关键修改
        total_out = branch_out * self.num_branches
        self.branch_out = branch_out

        self.branches = nn.ModuleList()
        for k in scales:
            self.branches.append(
                GroupPinwheelConv(in_channels, branch_out, kernel_size=k, groups=groups)
            )

        if total_out != out_channels:
            self.adjust = nn.Conv2d(total_out, out_channels, 1, bias=False)
        else:
            self.adjust = nn.Identity()

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        out = torch.cat(outs, dim=1)
        return self.adjust(out)


class FourierFilter(nn.Module):
    """全局傅里叶频域滤波模块"""
    def __init__(self, channels, base_size=32):
        super().__init__()
        self.channels = channels
        self.base_size = base_size
        self.base_filter = nn.Parameter(torch.ones(1, channels, base_size, base_size//2 + 1))

    def forward(self, x):
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x, norm='ortho')
        filter_expanded = F.interpolate(self.base_filter, size=(H, x_fft.shape[-1]), mode='bilinear', align_corners=False)
        x_fft = x_fft * filter_expanded
        x_out = torch.fft.irfft2(x_fft, s=(H, W), norm='ortho')
        return x_out


class MSFPConv(nn.Module):
    """
    MSFPConv: Multi-Scale and Fourier Partial Convolution
    固定 split_ratio=0.5，多尺度部分使用风车卷积（4个尺度）。
    """
    def __init__(self, in_channels, out_channels=None, scales=[3,5,7,9], groups=4, base_fft_size=32):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        # 确保 in_channels 为偶数，以便平分
        if in_channels % 2 != 0:
            in_channels = _make_divisible(in_channels, 2)
        self.part_channels = in_channels // 2
        # 确保 part_channels 能被 groups 整除
        self.part_channels = _make_divisible(self.part_channels, groups)
        # 另一半通道数
        self.part2_channels = in_channels - self.part_channels
        if self.part2_channels <= 0:
            self.part_channels = _make_divisible(in_channels - 1, groups)
            self.part2_channels = in_channels - self.part_channels

        self.multi_scale_conv = MultiScaleGroupPinwheelConv(
            self.part_channels, self.part_channels, scales=scales, groups=groups
        )
        self.fft_filter = FourierFilter(self.part2_channels, base_size=base_fft_size)

        if out_channels != in_channels:
            self.fusion = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        else:
            self.fusion = nn.Identity()

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.part_channels, self.part2_channels], dim=1)
        out1 = self.multi_scale_conv(x1)
        out2 = self.fft_filter(x2)
        out = torch.cat([out1, out2], dim=1)
        out = self.fusion(out)
        out = self.bn(out)
        out = self.act(out)
        return out


# 测试
if __name__ == "__main__":
    model = MSFPConv(in_channels=64, out_channels=64, scales=[3,5,7,9], groups=4)
    x = torch.randn(2, 64, 32, 32)
    y = model(x)
    print(f"Output shape: {y.shape}")
    print(f"Part1 channels: {model.part_channels}, Part2 channels: {model.part2_channels}")