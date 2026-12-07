import torch
import torch.nn as nn
import torch.nn.functional as F


class FastSRModel(nn.Module):
    """Speed-focused SR network for real-time use (ESPCN / FSRCNN family).

    A few 3x3 convolutions in low-resolution space followed by a single
    PixelShuffle. Like SimpleSRModel it predicts a residual on top of bicubic
    upsampling, which keeps it stable and avoids colour shifts.
    """

    def __init__(self, scale: int = 2, num_features: int = 32, num_layers: int = 4):
        super().__init__()
        self.scale = scale

        layers: list[nn.Module] = [nn.Conv2d(3, num_features, kernel_size=3, padding=1), nn.PReLU(num_features)]
        for _ in range(num_layers - 1):
            layers += [nn.Conv2d(num_features, num_features, kernel_size=3, padding=1), nn.PReLU(num_features)]
        self.features = nn.Sequential(*layers)
        self.tail = nn.Conv2d(num_features, 3 * scale * scale, kernel_size=3, padding=1)
        self.upsample = nn.PixelShuffle(scale)

        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        base = F.interpolate(pixel_values, scale_factor=self.scale, mode="bicubic", align_corners=False)
        residual = self.upsample(self.tail(self.features(pixel_values)))
        return base + residual
