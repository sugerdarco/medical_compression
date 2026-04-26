"""End-to-end compression pipeline wiring all 12 steps.

    Input → DWT → CrossAttention → ConvEncoder → VAE Latent → Entropy →
    [storage] → Entropy Decode → VAE Decoder → iDWT → DNN Refiner →
    Spatial Filter → Output
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_attention import CrossAttentionBlock
from .dnn_refiner import DNNPixelRefiner
from .dwt import DWT2D, IDWT2D, split_subbands
from .entropy_coding import FactorizedPriorEntropy
from .spatial_filter import TrainableSpatialFilter
from .vae import VAEDecoder, VAEEncoder, kl_divergence, reparameterize


class CompressionPipeline(nn.Module):
    """The full end-to-end model."""

    def __init__(
        self,
        wavelet: str = "haar",
        attention_heads: int = 8,
        embed_dim: int = 64,
        encoder_channels: List[int] = (64, 128, 256, 512),
        latent_dim: int = 256,
        dnn_window: str = "3x3",
        dnn_hidden_3x3: List[int] = (20, 18, 5, 1),
        dnn_hidden_1x8: List[int] = (20, 18, 5, 2),
        spatial_filter_size: int = 3,
        dropout: float = 0.3,
        image_size: int = 512,
    ):
        super().__init__()

        # Step 2: DWT
        self.dwt = DWT2D(wavelet=wavelet)
        # Step 10: iDWT
        self.idwt = IDWT2D(wavelet=wavelet)

        # Step 3: Cross-Attention
        self.cross_attn = CrossAttentionBlock(
            in_channels=1,                    # grayscale sub-band
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=0.0,
        )

        # Steps 4–5: VAE encoder
        # The encoder gets `embed_dim` channels from cross-attention output.
        self.vae_encoder = VAEEncoder(
            in_channels=embed_dim,
            encoder_channels=encoder_channels,
            latent_dim=latent_dim,
            dropout=dropout,
        )

        # Steps 6, 8: entropy module
        self.entropy = FactorizedPriorEntropy(latent_dim=latent_dim)

        # Step 9: VAE decoder
        # Determine target spatial: image_size / 2 (DWT halves) / (2 ** num_pools)
        num_pools = len(encoder_channels)
        post_dwt = image_size // 2
        decoder_target = max(2, post_dwt // (2 ** num_pools))
        self.vae_decoder = VAEDecoder(
            latent_dim=latent_dim,
            encoder_channels=encoder_channels,
            out_channels=4,                   # 4 sub-bands for iDWT
            target_spatial=(decoder_target, decoder_target),
            dropout=dropout,
        )

        # Step 11: DNN pixel refiner
        self.refiner = DNNPixelRefiner(
            window=dnn_window,
            hidden_layers_3x3=dnn_hidden_3x3,
            hidden_layers_1x8=dnn_hidden_1x8,
        )

        # Step 12: Trainable spatial filter
        self.spatial_filter = TrainableSpatialFilter(
            kernel_size=spatial_filter_size, in_channels=1
        )

        self.image_size = image_size
        self.latent_dim = latent_dim

    # ---------------------------------------------------------------- forward

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            x: input image (B, 1, H, W) in [0, 1]
            return_intermediates: if True, returns sub-bands, attention, latent
                                   (used by inference for per-image saving)

        Returns:
            dict with keys:
                'reconstruction': final filtered output (B, 1, H, W)
                'mu', 'logvar', 'z': VAE latents
                'bpp': estimated bits-per-pixel (scalar)
                'kl': KL divergence (scalar)
                'timings_ms': dict of per-stage durations
                (and intermediates if requested)
        """
        timings: Dict[str, float] = {}
        cuda_sync = torch.cuda.is_available()

        def _tick():
            if cuda_sync:
                torch.cuda.synchronize()
            return time.perf_counter()

        intermediates: Dict[str, torch.Tensor] = {}
        H, W = x.shape[-2], x.shape[-1]

        # --- Step 2: DWT ---
        t0 = _tick()
        subbands = self.dwt(x)                                # (B, 1, 4, H/2, W/2)
        timings["dwt"] = (_tick() - t0) * 1000
        ll, lh, hl, hh = split_subbands(subbands)
        if return_intermediates:
            intermediates["LL"] = ll.detach()
            intermediates["LH"] = lh.detach()
            intermediates["HL"] = hl.detach()
            intermediates["HH"] = hh.detach()

        # --- Step 3: Cross-Attention ---
        t0 = _tick()
        attn_features, attn_map = self.cross_attn(ll, lh, hl, hh)
        timings["cross_attention"] = (_tick() - t0) * 1000
        if return_intermediates:
            intermediates["attention_map"] = attn_map.detach()

        # --- Step 4–5: VAE Encoder + Latent ---
        t0 = _tick()
        mu, logvar, _skips = self.vae_encoder(attn_features)
        z = reparameterize(mu, logvar)
        timings["vae_encode"] = (_tick() - t0) * 1000

        # --- Step 6: Entropy ---
        t0 = _tick()
        z_q, bpp = self.entropy(z, image_pixels=H * W)
        timings["entropy_code"] = (_tick() - t0) * 1000
        if return_intermediates:
            intermediates["latent"] = z_q.detach()

        # --- Step 8 + 9: VAE Decoder ---
        t0 = _tick()
        decoded_subbands = self.vae_decoder(z_q)              # (B, 4, h, w)
        timings["vae_decode"] = (_tick() - t0) * 1000

        # Resize to match DWT sub-band size (H/2, W/2)
        target_hw = (H // 2, W // 2)
        if decoded_subbands.shape[-2:] != target_hw:
            decoded_subbands = F.interpolate(
                decoded_subbands, size=target_hw, mode="bilinear", align_corners=False
            )
        # Reshape to (B, 1, 4, h, w) for iDWT
        decoded_subbands = decoded_subbands.unsqueeze(1)

        # --- Step 10: iDWT ---
        t0 = _tick()
        coarse = self.idwt(decoded_subbands)
        # iDWT may over-/under-shoot by a pixel — resize to original
        if coarse.shape[-2:] != (H, W):
            coarse = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)
        timings["idwt"] = (_tick() - t0) * 1000
        if return_intermediates:
            intermediates["reconstructed_raw"] = coarse.detach()

        # --- Step 11: DNN refiner ---
        t0 = _tick()
        refined = self.refiner(coarse)
        timings["dnn_refine"] = (_tick() - t0) * 1000
        if return_intermediates:
            intermediates["dnn_refined"] = refined.detach()

        # --- Step 12: Spatial filter ---
        t0 = _tick()
        out = self.spatial_filter(refined)
        out = torch.clamp(out, 0.0, 1.0)
        timings["spatial_filter"] = (_tick() - t0) * 1000
        if return_intermediates:
            intermediates["final_filtered"] = out.detach()

        result: Dict[str, Any] = {
            "reconstruction": out,
            "mu": mu,
            "logvar": logvar,
            "z": z_q,
            "bpp": bpp,
            "kl": kl_divergence(mu, logvar),
            "timings_ms": timings,
        }
        if return_intermediates:
            result["intermediates"] = intermediates
        return result
