import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """conv -> ReLU -> conv, plus a skip connection (no batch norm, as in EDSR)."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class SRNet(nn.Module):
    """Lite ESPCN/EDSR hybrid.

    LR image -> head conv -> residual blocks -> conv -> (+ head features)
             -> conv to 3*scale^2 channels -> PixelShuffle -> (+ bicubic upscale)

    Input : (N, 3, H, W)             values in [0, 1]
    Output: (N, 3, H*scale, W*scale)
    """

    def __init__(self, scale=2, num_feats=64, num_blocks=8, bicubic_skip=True):
        super().__init__()
        self.scale = scale
        self.bicubic_skip = bicubic_skip

        self.head = nn.Conv2d(3, num_feats, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            *[ResidualBlock(num_feats) for _ in range(num_blocks)],
            nn.Conv2d(num_feats, num_feats, kernel_size=3, padding=1),
        )
        # Sub-pixel convolution: all heavy work happens at low resolution,
        # the final PixelShuffle rearranges channels into a larger image.
        self.tail = nn.Sequential(
            nn.Conv2d(num_feats, 3 * scale ** 2, kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        feat = self.head(x)
        feat = feat + self.body(feat)          # global skip connection
        out = self.tail(feat)
        if self.bicubic_skip:
            out = out + F.interpolate(
                x, scale_factor=self.scale, mode="bicubic", align_corners=False
            )
        return out
