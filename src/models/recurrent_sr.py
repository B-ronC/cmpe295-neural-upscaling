"""Causal recurrent video SR (report: Temporal Frame Buffer + Neural Super-Resolution Design).

Inspired by RLSP / BasicVSR (unidirectional) but alignment-free and lightweight, so it can run
live: each step only uses the current LR frame, the previous LR frame and a hidden feature state
carried from the previous step. No future frames are needed, so it adds no latency.

    forward(x)  x: (N, T, 3, H, W) clip  -> (N, T, 3, sH, sW)   (training / offline)
                x: (N, 3, H, W) image    -> (N, 3, sH, sW)      (single frame, empty state)
    step(lr_t, state) -> (sr_t, state)                          (streaming, used by SREngine)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.simple_sr import ResidualBlock


class RecurrentSRModel(nn.Module):
    is_recurrent = True

    def __init__(self, scale: int = 2, num_features: int = 48, num_blocks: int = 6):
        super().__init__()
        self.scale = scale
        self.num_features = num_features
        # inputs: LR_t, LR_{t-1}, hidden state h_{t-1}
        self.fuse = nn.Conv2d(3 + 3 + num_features, num_features, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])
        self.to_state = nn.Conv2d(num_features, num_features, 3, padding=1)
        self.tail = nn.Conv2d(num_features, 3 * scale * scale, 3, padding=1)
        self.upsample = nn.PixelShuffle(scale)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def init_state(self, lr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, _, h, w = lr.shape
        return lr, lr.new_zeros(n, self.num_features, h, w)

    def step(self, lr: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None):
        prev_lr, hidden = state if state is not None else self.init_state(lr)
        x = F.relu(self.fuse(torch.cat([lr, prev_lr, hidden], dim=1)))
        x = x + self.body(x)
        hidden = torch.tanh(self.to_state(x))
        base = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + self.upsample(self.tail(x)), (lr, hidden)

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        if pixel_values.dim() == 4:
            return self.step(pixel_values)[0]
        state, outputs = None, []
        for t in range(pixel_values.shape[1]):
            sr, state = self.step(pixel_values[:, t], state)
            outputs.append(sr)
        return torch.stack(outputs, dim=1)
