"""Trainable spatial filter (Step 12).

Replaces meta-heuristic optimization (GWO, WHO) with a 3x3 attention-aware
convolutional kernel whose weights are learned via backpropagation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainableSpatialFilter(nn.Module):
    """3x3 conv with attention gating, optimized end-to-end."""

    def __init__(self, kernel_size: int = 3, in_channels: int = 1):
        super().__init__()
        # Main filter
        self.filter = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True,
        )
        # Attention gate (1x1 conv → sigmoid)
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # Initialize close to identity (small filter perturbation)
        with torch.no_grad():
            self.filter.weight.data.zero_()
            center = kernel_size // 2
            self.filter.weight.data[:, :, center, center] = 1.0
            self.filter.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        filtered = self.filter(x)
        gate = self.attn(x)
        # Blend: gated filtered output + (1 - gate) * original
        return gate * filtered + (1 - gate) * x

    @property
    def filter_coefficients(self) -> torch.Tensor:
        """Return the learned 3x3 kernel weights for inspection / comparison."""
        return self.filter.weight.detach().clone()
