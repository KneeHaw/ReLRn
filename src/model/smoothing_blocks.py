import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothingBlock(nn.Module):
    def __init__(self, in_channels, channel_scalar, kernel_size):
        super().__init__()
        self.depthwise_separable = nn.Conv2d(in_channels, channel_scalar*in_channels, kernel_size, padding=(kernel_size-1)//2, groups=in_channels)
        self.channel_bottleneck = nn.Conv2d(channel_scalar*in_channels, in_channels, 1, padding=0)

    def forward(self, x):
        
        y = self.depthwise_separable(x)
        y = F.relu(y)
        y = self.channel_bottleneck(y)
        return y
    

# 1-3-1 conv series
class MobileNetBlock(nn.Module):
    def __init__(self, in_ch, expand_ratio, kernel_size):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 1, groups=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size, padding=(kernel_size-1)//2,
                      groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_ch, 1, groups=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return x + self.block(x)
    
    
# 3-1-3 conv series
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, expand_ratio, kernel_size):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size, padding=(kernel_size-1)//2, groups=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_ch, kernel_size, padding=(kernel_size-1)//2, groups=1, bias=False)
        )

    def forward(self, x):
        return x + self.block(x)
