"""
CSRNet generator adapted for complex STFT input.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymConvBlock(nn.Module):
    """
    Asymmetric convolution block: 1x3 + 3x3 + 3x1, summed.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_1x3 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        self.conv_3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_3x1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_1x3(x) + self.conv_3x3(x) + self.conv_3x1(x)


class OddEnhancementBlock(nn.Module):
    """
    Odd Enhancement Block (OEB) from CSRNet.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        self.branch1_a1 = AsymConvBlock(channels, channels)
        self.branch1_a2 = AsymConvBlock(channels, channels)
        self.branch1_a3 = AsymConvBlock(channels, channels)

        self.branch2_a1 = AsymConvBlock(channels, channels)
        self.branch2_a2 = AsymConvBlock(channels, channels)

        self.fuse_a = AsymConvBlock(channels * 2, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.relu(x)

        b1 = self.branch1_a1(x0)
        b1 = self.relu(b1)
        b1 = self.branch1_a2(b1)
        b1 = self.relu(b1)
        b1 = self.branch1_a3(b1)
        b1 = self.relu(b1)

        b2 = self.branch2_a1(x0)
        b2 = self.relu(b2)
        b2 = self.branch2_a2(b2)
        b2 = self.relu(b2)

        merged = torch.cat([b1, b2], dim=1)
        merged = self.relu(merged)
        merged = self.fuse_a(merged)
        merged = self.relu(merged)

        return merged + x0


class EvenEnhancementBlock(nn.Module):
    """
    Even Enhancement Block (EEB) from CSRNet.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out + x


class UpsampleBlock(nn.Module):
    def __init__(self, channels: int, freq_scale: int = 1) -> None:
        super().__init__()
        self.freq_scale = freq_scale
        if freq_scale > 1:
            self.upsample = nn.Upsample(scale_factor=(freq_scale, 1), mode="nearest")
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        else:
            self.upsample = None
            self.conv = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.upsample is not None:
            x = self.upsample(x)
        return self.conv(x)


class CSRNetGenerator(nn.Module):
    """
    CSRNet generator for complex STFT (real/imag) input.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_channels: int = 64,
        num_oeb: int = 16,
        num_eeb: int = 16,
        freq_upsample_factor: int = 1,
        local_residual_layers: Tuple[int, int] = (9, 21),
    ) -> None:
        super().__init__()

        self.local_residual_layers = local_residual_layers

        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList()

        total_blocks = num_oeb + num_eeb
        for idx in range(total_blocks):
            if idx % 2 == 0:
                self.blocks.append(OddEnhancementBlock(base_channels))
            else:
                self.blocks.append(EvenEnhancementBlock(base_channels))

        self.conv34 = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.upsample = UpsampleBlock(base_channels, freq_scale=freq_upsample_factor)
        self.conv36 = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1_out = self.conv1(x)
        x1 = conv1_out

        local_res = None
        for idx, block in enumerate(self.blocks, start=2):
            x1 = block(x1)
            if idx == self.local_residual_layers[0]:
                local_res = x1
            if idx == self.local_residual_layers[1] and local_res is not None:
                x1 = x1 + local_res

        x34 = self.conv34(x1)
        x34 = x34 + conv1_out

        x35 = self.upsample(x34)
        out = self.conv36(x35)
        return out
