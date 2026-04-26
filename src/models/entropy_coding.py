"""Entropy coding (Steps 6, 8).

The paper claims an 'adaptive learning-based' entropy stage but does not
specify the exact algorithm. We implement a standard arithmetic-coding-like
estimator over quantized latents: bits-per-pixel is computed from the
estimated negative log-likelihood under a learned prior.

This is sufficient for measuring compression rate (bpp) for evaluation.
For actual deployment (writing bytes to disk), wire in `torchac` or
`compressai`'s entropy coders — interface is identical.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FactorizedPriorEntropy(nn.Module):
    """Estimates bits-per-pixel of a continuous latent under a factorized prior.

    Each latent dimension is modeled with an independent Gaussian whose
    parameters are learned. The estimated bits is:
        bits = -log2 p(z_quantized)
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        # One mean and log-scale per latent dim
        self.loc = nn.Parameter(torch.zeros(latent_dim))
        self.log_scale = nn.Parameter(torch.zeros(latent_dim))

    def quantize(self, z: torch.Tensor, training: bool) -> torch.Tensor:
        if training:
            # Add uniform noise as a differentiable proxy for rounding
            noise = torch.empty_like(z).uniform_(-0.5, 0.5)
            return z + noise
        return torch.round(z)

    def forward(
        self,
        z: torch.Tensor,
        image_pixels: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: latent tensor (B, latent_dim)
            image_pixels: H * W of the original image (for bpp computation)
        Returns:
            z_q: quantized latent (same shape as z)
            bpp: estimated bits-per-pixel (scalar tensor, averaged over batch)
        """
        z_q = self.quantize(z, self.training)
        scale = torch.exp(self.log_scale).clamp(min=1e-3)

        # Probability mass within ±0.5 of the rounded value (CDF difference)
        upper = (z_q + 0.5 - self.loc) / scale
        lower = (z_q - 0.5 - self.loc) / scale
        prob = 0.5 * (torch.erf(upper / math.sqrt(2)) - torch.erf(lower / math.sqrt(2)))
        prob = prob.clamp(min=1e-9)
        bits_per_dim = -torch.log2(prob)        # (B, latent_dim)

        bits_total = bits_per_dim.sum(dim=1)    # (B,)
        bpp = bits_total / image_pixels
        return z_q, bpp.mean()
