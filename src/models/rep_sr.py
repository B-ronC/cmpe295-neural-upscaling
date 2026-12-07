"""Re-parameterizable SR network (RepVGG / ECBSR / RepSR idea, adapted for real-time VR).

Training: every 3x3 conv is a block of parallel branches (3x3, 1x1, 1x1->3x3 expand-squeeze,
identity), which trains better than a single conv. Inference: the branches are linear, so they
are folded into ONE 3x3 conv (`reparameterize()`), giving the speed of a plain conv stack with
the accuracy of a wider multi-branch network. SREngine calls `reparameterize()` automatically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv3x3(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expand: int = 2):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        mid = max(out_channels, in_channels) * expand
        self.expand_1x1 = nn.Conv2d(in_channels, mid, 1)
        self.squeeze_3x3 = nn.Conv2d(mid, out_channels, 3, padding=0)  # padding handled via bias-padding below
        self.use_identity = in_channels == out_channels
        self.fused: nn.Conv2d | None = None

    def _expand_squeeze(self, x: torch.Tensor) -> torch.Tensor:
        y = self.expand_1x1(x)
        # pad with the 1x1 bias (not zeros) so the branch is exactly a 3x3 conv on x -> fusable
        b = self.expand_1x1.bias.view(1, -1, 1, 1)
        y = F.pad(y - b, (1, 1, 1, 1)) + b
        return self.squeeze_3x3(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused is not None:
            return self.fused(x)
        out = self.conv3(x) + self.conv1(x) + self._expand_squeeze(x)
        if self.use_identity:
            out = out + x
        return out

    @torch.no_grad()
    def reparameterize(self) -> None:
        if self.fused is not None:
            return
        weight = self.conv3.weight.clone()
        bias = self.conv3.bias.clone()
        weight += F.pad(self.conv1.weight, (1, 1, 1, 1))
        bias += self.conv1.bias
        # expand(1x1, W1,b1) then squeeze(3x3, W2,b2) == 3x3 conv with W = W2 * W1, b = b2 + sum(W2) b1
        w1 = self.expand_1x1.weight.squeeze(-1).squeeze(-1)  # (mid, in)
        w2 = self.squeeze_3x3.weight  # (out, mid, 3, 3)
        weight += torch.einsum("omhw,mi->oihw", w2, w1)
        bias += self.squeeze_3x3.bias + (w2.sum(dim=(2, 3)) @ self.expand_1x1.bias)
        if self.use_identity:
            identity = torch.zeros_like(weight)
            for c in range(self.out_channels):
                identity[c, c, 1, 1] = 1.0
            weight += identity
        fused = nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1).to(weight.device)
        fused.weight.copy_(weight)
        fused.bias.copy_(bias)
        self.fused = fused
        for name in ("conv3", "conv1", "expand_1x1", "squeeze_3x3"):
            delattr(self, name)


class RepSRModel(nn.Module):
    """Plain conv stack at inference: head -> N x (RepConv + PReLU) -> tail -> PixelShuffle, + bicubic."""

    def __init__(self, scale: int = 2, num_features: int = 32, num_blocks: int = 6):
        super().__init__()
        self.scale = scale
        self.head = RepConv3x3(3, num_features)
        self.body = nn.ModuleList([RepConv3x3(num_features, num_features) for _ in range(num_blocks)])
        self.acts = nn.ModuleList([nn.PReLU(num_features) for _ in range(num_blocks + 1)])
        self.tail = RepConv3x3(num_features, 3 * scale * scale)
        self.upsample = nn.PixelShuffle(scale)
        # residual branch outputs zero at init -> the untrained network equals bicubic upsampling
        for conv in (self.tail.conv3, self.tail.conv1, self.tail.squeeze_3x3):
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        base = F.interpolate(pixel_values, scale_factor=self.scale, mode="bicubic", align_corners=False)
        x = self.acts[0](self.head(pixel_values))
        for block, act in zip(self.body, self.acts[1:]):
            x = act(block(x))
        return base + self.upsample(self.tail(x))

    def reparameterize(self) -> None:
        for module in self.modules():
            if isinstance(module, RepConv3x3):
                module.reparameterize()
