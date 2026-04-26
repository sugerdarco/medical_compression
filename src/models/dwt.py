"""Discrete Wavelet Transform (Step 2) and Inverse DWT (Step 10).

Implements a learnable-friendly DWT using fixed Haar (or other) wavelet filters
applied via 2D convolutions. The output has 4 sub-bands: LL, LH, HL, HH.

Inverse DWT reconstructs the spatial image from the 4 sub-bands.
"""

from __future__ import annotations

import math
from typing import Tuple

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_dwt_filters(wavelet: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the four 2D analysis filters (LL, LH, HL, HH) for given wavelet."""
    w = pywt.Wavelet(wavelet)
    lo = torch.tensor(w.dec_lo, dtype=torch.float32)
    hi = torch.tensor(w.dec_hi, dtype=torch.float32)

    # Outer products to get 2D filters
    LL = torch.outer(lo, lo)
    LH = torch.outer(hi, lo)
    HL = torch.outer(lo, hi)
    HH = torch.outer(hi, hi)

    # Stack into a 4-channel kernel: [4, 1, kH, kW]
    analysis = torch.stack([LL, LH, HL, HH], dim=0).unsqueeze(1)

    # Synthesis filters (for inverse DWT)
    rlo = torch.tensor(w.rec_lo, dtype=torch.float32)
    rhi = torch.tensor(w.rec_hi, dtype=torch.float32)
    sLL = torch.outer(rlo, rlo)
    sLH = torch.outer(rhi, rlo)
    sHL = torch.outer(rlo, rhi)
    sHH = torch.outer(rhi, rhi)
    synthesis = torch.stack([sLL, sLH, sHL, sHH], dim=0).unsqueeze(1)

    return analysis, synthesis


class DWT2D(nn.Module):
    """Single-level 2D DWT.

    Forward: image (B, C, H, W) → sub-bands (B, C, 4, H/2, W/2)
    where the 4 channels along dim=2 are [LL, LH, HL, HH].
    """

    def __init__(self, wavelet: str = "haar"):
        super().__init__()
        analysis, _ = _build_dwt_filters(wavelet)
        # analysis shape: [4, 1, k, k]
        self.register_buffer("filters", analysis)
        self.kernel_size = analysis.shape[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.kernel_size
        # Reflect-pad so output shape is exactly (H/2, W/2) for even H, W
        pad = k - 1
        x_padded = F.pad(x, (0, pad, 0, pad), mode="reflect")
        # Apply per-channel: reshape (B*C, 1, H, W), conv with 4 filters, stride 2
        x_flat = x_padded.reshape(B * C, 1, x_padded.shape[-2], x_padded.shape[-1])
        out = F.conv2d(x_flat, self.filters, stride=2)
        # out: (B*C, 4, H/2, W/2) → (B, C, 4, H/2, W/2)
        out = out.reshape(B, C, 4, out.shape[-2], out.shape[-1])
        return out


class IDWT2D(nn.Module):
    """Single-level 2D Inverse DWT.

    Forward: sub-bands (B, C, 4, H/2, W/2) → image (B, C, H, W)
    """

    def __init__(self, wavelet: str = "haar"):
        super().__init__()
        _, synthesis = _build_dwt_filters(wavelet)
        self.register_buffer("filters", synthesis)
        self.kernel_size = synthesis.shape[-1]

    def forward(self, subbands: torch.Tensor) -> torch.Tensor:
        B, C, S, h, w = subbands.shape
        assert S == 4, f"Expected 4 sub-bands, got {S}"
        k = self.kernel_size
        # Reshape so each (channel × subband) pair becomes a separate sample
        x = subbands.reshape(B * C, 4, h, w)
        # Transposed conv with stride 2 reconstructs full resolution
        out = F.conv_transpose2d(x, self.filters, stride=2)
        # Crop the reflect-padding
        pad = k - 1
        if pad > 0:
            out = out[..., :-pad, :-pad] if pad > 0 else out
        out = out.reshape(B, C, out.shape[-2], out.shape[-1])
        return out


def split_subbands(subbands: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience: split (B, C, 4, h, w) into four (B, C, h, w) tensors."""
    return (
        subbands[:, :, 0],
        subbands[:, :, 1],
        subbands[:, :, 2],
        subbands[:, :, 3],
    )
