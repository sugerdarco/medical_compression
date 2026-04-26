"""Variational Autoencoder (Steps 4–5 + 9).

Encoder: 4 conv layers (3x3, ReLU, BN, max-pool 2x2), produces mean and logvar.
Decoder: mirrors encoder with transposed convolutions and skip connections.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.bn(self.conv(x))))


class VAEEncoder(nn.Module):
    """Encoder producing (mu, logvar) for the latent distribution."""

    def __init__(
        self,
        in_channels: int = 64,
        encoder_channels: List[int] = (64, 128, 256, 512),
        latent_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        layers = []
        prev = in_channels
        for ch in self.encoder_channels:
            layers.append(ConvBlock(prev, ch, dropout=dropout))
            layers.append(nn.MaxPool2d(2, 2))   # 2x2 max-pool per paper
            prev = ch
        self.body = nn.ModuleList(layers)

        # Adaptive pool so the FC layer works for arbitrary input sizes
        self.flatten_pool = nn.AdaptiveAvgPool2d((4, 4))
        flat = self.encoder_channels[-1] * 4 * 4
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        skips: List[torch.Tensor] = []
        out = x
        for module in self.body:
            out = module(out)
            if isinstance(module, ConvBlock):
                skips.append(out)
        pooled = self.flatten_pool(out)
        flat = pooled.flatten(1)
        mu = self.fc_mu(flat)
        logvar = self.fc_logvar(flat)
        return mu, logvar, skips


class VAEDecoder(nn.Module):
    """Decoder mirroring encoder, with transposed convs and skip connections."""

    def __init__(
        self,
        latent_dim: int = 256,
        encoder_channels: List[int] = (64, 128, 256, 512),
        out_channels: int = 64,
        target_spatial: Tuple[int, int] = (16, 16),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        self.target_spatial = target_spatial
        deepest = self.encoder_channels[-1]

        # FC from latent to feature map
        self.fc = nn.Linear(latent_dim, deepest * target_spatial[0] * target_spatial[1])

        # Build mirror of encoder: upsample + conv blocks
        rev_channels = list(reversed(self.encoder_channels))
        modules = []
        prev = deepest
        for i, ch in enumerate(rev_channels[1:] + [out_channels]):
            modules.append(
                nn.ConvTranspose2d(prev, ch, kernel_size=4, stride=2, padding=1)
            )
            modules.append(nn.BatchNorm2d(ch))
            modules.append(nn.ReLU(inplace=True))
            if dropout > 0:
                modules.append(nn.Dropout2d(dropout))
            prev = ch
        self.body = nn.Sequential(*modules)

    def forward(
        self,
        z: torch.Tensor,
        skips: List[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B = z.shape[0]
        h = self.fc(z)
        h = h.reshape(B, self.encoder_channels[-1], *self.target_spatial)
        out = self.body(h)
        return out


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Standard VAE reparameterization trick: z = mu + eps * sigma."""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence between N(mu, sigma) and N(0, 1), averaged over batch."""
    return -0.5 * torch.mean(
        torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    )
