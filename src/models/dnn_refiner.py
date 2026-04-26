"""DNN pixel estimator (Step 11).

The paper trains two variants:
  - 3x3 window (8 neighbors → center pixel), hidden layers [20, 18, 5, 1]
  - 1x8 linear window (predicts trailing pixels), hidden layers [20, 18, 5, 2]

Implemented here as a small fully-connected MLP applied via unfold over
sliding windows for efficiency.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class DNNPixelRefiner(nn.Module):
    """Refines a coarse reconstruction by predicting each pixel from its window."""

    def __init__(
        self,
        window: str = "3x3",
        hidden_layers_3x3: List[int] = (20, 18, 5, 1),
        hidden_layers_1x8: List[int] = (20, 18, 5, 2),
    ):
        super().__init__()
        self.window = window
        if window == "3x3":
            self.in_dim = 8        # 8 neighbors of center pixel
            hidden = list(hidden_layers_3x3)
        elif window == "1x8":
            self.in_dim = 8        # 8 horizontal neighbors
            hidden = list(hidden_layers_1x8)
        else:
            raise ValueError(f"Unknown window: {window!r}. Use '3x3' or '1x8'.")

        layers = []
        prev = self.in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        # Last hidden was [20,18,5,1] so the network already terminates with size 1 (or 2)
        # Strip the trailing ReLU and re-add a clean Linear to size 1
        layers = layers[:-1]
        # Final projection to 1 channel (pixel intensity)
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def _extract_neighbors_3x3(self, x: torch.Tensor) -> torch.Tensor:
        """For each pixel, gather the 8 neighbors. Returns (B, 8, H, W)."""
        # Use F.unfold with kernel 3x3 → (B, C*9, H*W), then drop the center.
        B, C, H, W = x.shape
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        unfolded = F.unfold(x_pad, kernel_size=3)              # (B, C*9, H*W)
        unfolded = unfolded.reshape(B, C, 9, H * W)
        # Indices 0..8; center is index 4
        keep = [0, 1, 2, 3, 5, 6, 7, 8]
        neighbors = unfolded[:, :, keep, :]                    # (B, C, 8, H*W)
        # Squeeze C since we operate per-channel (grayscale=1)
        neighbors = neighbors.mean(dim=1)                      # (B, 8, H*W)
        return neighbors.reshape(B, 8, H, W)

    def _extract_neighbors_1x8(self, x: torch.Tensor) -> torch.Tensor:
        """For each pixel, gather 8 left-neighbors in the same row."""
        B, C, H, W = x.shape
        x_pad = F.pad(x, (8, 0, 0, 0), mode="reflect")
        # Build neighbors[:, k, i, j] = x_pad[:, :, i, j + k]   (for k in 0..7)
        windows = []
        for k in range(8):
            windows.append(x_pad[:, :, :, k:k + W])
        neighbors = torch.stack(windows, dim=2)                # (B, C, 8, H, W)
        neighbors = neighbors.mean(dim=1)                      # (B, 8, H, W)
        return neighbors

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict refined pixels. Input/output shape (B, 1, H, W)."""
        if self.window == "3x3":
            n = self._extract_neighbors_3x3(x)
        else:
            n = self._extract_neighbors_1x8(x)
        # n: (B, 8, H, W) → flatten spatial, apply MLP, reshape back
        B, _, H, W = n.shape
        flat = n.permute(0, 2, 3, 1).reshape(-1, 8)            # (B*H*W, 8)
        pred = self.mlp(flat)                                   # (B*H*W, 1)
        pred = pred.reshape(B, H, W, 1).permute(0, 3, 1, 2)
        # Residual connection — refine, don't replace
        return x + 0.1 * pred
