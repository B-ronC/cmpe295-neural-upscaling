import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Conv-ReLU-Conv block with a scaled residual connection (EDSR style, no BatchNorm)."""

    def __init__(self, num_features: int, res_scale: float = 1.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class SimpleSRModel(nn.Module):
    """Quality-focused lightweight SR network.

    EDSR-lite residual trunk + PixelShuffle upsampler. The network predicts a
    residual that is added to a bicubic upsample of the input, so an untrained
    network already behaves like bicubic interpolation and training only has to
    learn the missing high-frequency detail.

    Input / output are RGB tensors in [0, 1] with shape (N, 3, H, W) -> (N, 3, H*s, W*s).
    """

    def __init__(self, scale: int = 4, num_features: int = 64, num_blocks: int = 8, res_scale: float = 1.0):
        super().__init__()
        self.scale = scale

        self.head = nn.Conv2d(3, num_features, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(num_features, res_scale) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.tail = nn.Conv2d(num_features, 3 * scale * scale, kernel_size=3, padding=1)
        self.upsample = nn.PixelShuffle(scale)

        # Start as "bicubic": the residual branch outputs zero at init.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        base = F.interpolate(pixel_values, scale_factor=self.scale, mode="bicubic", align_corners=False)

        features = self.head(pixel_values)
        features = features + self.body_tail(self.body(features))
        residual = self.upsample(self.tail(features))

        return base + residual
