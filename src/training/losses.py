"""Loss functions for the compression pipeline.

L = lambda_1 * L_MSE + lambda_2 * L_Perceptual + lambda_3 * KL_divergence

Perceptual loss uses VGG16 features (luminance-replicated to 3 channels for
medical grayscale).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualLoss(nn.Module):
    """VGG16-based perceptual loss for grayscale medical images."""

    def __init__(self, layers: tuple[int, ...] = (3, 8, 15)):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        except Exception:
            # Fall back to no-weights init if download is unavailable
            vgg = models.vgg16(weights=None).features
        self.layers = layers
        self.vgg = nn.Sequential(*list(vgg.children())[: max(layers) + 1])
        for p in self.vgg.parameters():
            p.requires_grad = False
        # ImageNet mean/std for normalization
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        )

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, H, W) → (B, 3, H, W) by replication, then ImageNet-normalize
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        a = self._prep(recon)
        b = self._prep(target)
        loss = a.new_zeros(())
        for i, layer in enumerate(self.vgg):
            a = layer(a)
            b = layer(b)
            if i in self.layers:
                loss = loss + F.l1_loss(a, b)
        return loss


class CompressionLoss(nn.Module):
    """Composite loss: MSE + perceptual + KL divergence."""

    def __init__(
        self,
        mse_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        kl_weight: float = 0.001,
        use_perceptual: bool = True,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.perceptual_weight = perceptual_weight
        self.kl_weight = kl_weight
        self.use_perceptual = use_perceptual
        if use_perceptual and perceptual_weight > 0:
            self.perceptual = PerceptualLoss()
        else:
            self.perceptual = None

    def forward(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        kl: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        mse = F.mse_loss(recon, target)
        components = {"mse": mse, "kl": kl}
        total = self.mse_weight * mse + self.kl_weight * kl
        if self.perceptual is not None:
            perc = self.perceptual(recon, target)
            components["perceptual"] = perc
            total = total + self.perceptual_weight * perc
        components["total"] = total
        return components
