# model.py — improved architecture over the paper

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ── Building Blocks ───────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Simple residual block with optional downsampling."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            if in_ch != out_ch or stride != 1 else nn.Identity()
        )

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class ResBlockUp(nn.Module):
    """Residual block with 2× upsampling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear',
                                align_corners=False)
        self.conv = ResBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.up(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation — channel attention in 4 lines."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, ch // reduction),
            nn.GELU(),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


# ── Change 1: Learnable Wavelet Transform ────────────────────────────

class LearnableWavelet(nn.Module):
    """
    Starts from Haar wavelet filters but learns
    modality-specific decomposition during training.
    Improvement over paper's fixed DWT.
    """

    def __init__(self, in_ch=1):
        super().__init__()
        # Initialized to Haar wavelets
        lo = torch.tensor([0.5,  0.5]).float()
        hi = torch.tensor([0.5, -0.5]).float()

        self.lo = nn.Parameter(lo.view(1, 1, 1, 2).expand(in_ch, 1, 1, 2).clone())
        self.hi = nn.Parameter(hi.view(1, 1, 1, 2).expand(in_ch, 1, 1, 2).clone())

        # Per-subband learnable scale
        self.scale = nn.Parameter(torch.ones(4))

    def forward(self, x):
        # Horizontal pass
        lo_h = F.conv2d(x, self.lo, groups=x.size(1), padding=(0, 1),
                        stride=(1, 2))
        hi_h = F.conv2d(x, self.hi, groups=x.size(1), padding=(0, 1),
                        stride=(1, 2))

        # Vertical pass
        lo_v = self.lo.transpose(2, 3)
        hi_v = self.hi.transpose(2, 3)

        LL = F.conv2d(lo_h, lo_v, groups=lo_h.size(1),
                      padding=(1, 0), stride=(2, 1))
        LH = F.conv2d(lo_h, hi_v, groups=lo_h.size(1),
                      padding=(1, 0), stride=(2, 1))
        HL = F.conv2d(hi_h, lo_v, groups=hi_h.size(1),
                      padding=(1, 0), stride=(2, 1))
        HH = F.conv2d(hi_h, hi_v, groups=hi_h.size(1),
                      padding=(1, 0), stride=(2, 1))

        subbands = torch.cat([LL, LH, HL, HH], dim=1)  # (B, 4C, H/2, W/2)
        return subbands * self.scale.view(1, 4, 1, 1)


# ── Change 2: Multi-Scale Feature Pyramid ────────────────────────────

class FPN(nn.Module):
    """
    Bottom-up + top-down feature pyramid.
    Captures both global anatomy and fine local details.
    Improvement over paper's single-scale processing.
    """

    def __init__(self, in_ch, channels=None):
        super().__init__()
        channels = channels or config.FPN_CHANNELS   # [32,64,128,256]

        # Bottom-up (encoder)
        self.c1 = ResBlock(in_ch,        channels[0])
        self.c2 = ResBlock(channels[0],  channels[1], stride=2)
        self.c3 = ResBlock(channels[1],  channels[2], stride=2)
        self.c4 = ResBlock(channels[2],  channels[3], stride=2)

        # Lateral connections (top-down)
        self.lat3 = nn.Conv2d(channels[3], channels[2], 1)
        self.lat2 = nn.Conv2d(channels[2], channels[1], 1)
        self.lat1 = nn.Conv2d(channels[1], channels[0], 1)

        # Fuse all scales back to channels[1]
        total = sum(channels)
        self.fuse = nn.Conv2d(total, channels[1], 1)
        self.se   = SEBlock(channels[1])

        self.out_ch = channels[1]

    def forward(self, x):
        # Bottom-up
        c1 = self.c1(x)
        c2 = self.c2(c1)
        c3 = self.c3(c2)
        c4 = self.c4(c3)

        # Top-down with lateral connections
        p3 = c3 + F.interpolate(self.lat3(c4), size=c3.shape[2:],
                                mode='bilinear', align_corners=False)
        p2 = c2 + F.interpolate(self.lat2(p3), size=c2.shape[2:],
                                mode='bilinear', align_corners=False)
        p1 = c1 + F.interpolate(self.lat1(p2), size=c1.shape[2:],
                                mode='bilinear', align_corners=False)

        # Fuse all scales at original resolution
        H, W = p1.shape[2:]
        fused = self.fuse(torch.cat([
            p1,
            F.interpolate(p2, (H, W), mode='bilinear', align_corners=False),
            F.interpolate(p3, (H, W), mode='bilinear', align_corners=False),
            F.interpolate(c4, (H, W), mode='bilinear', align_corners=False),
        ], dim=1))

        return self.se(fused)


# ── Change 3: Deformable Cross-Attention ─────────────────────────────

class DeformableCrossAttention(nn.Module):
    """
    Learns WHERE to look (deformable offsets) instead of
    attending to all positions uniformly.
    Critical for medical images where ~80% of pixels are background.
    Improvement over paper's standard Q-K-V attention.
    """

    def __init__(self, dim, num_heads=8, num_points=4):
        super().__init__()
        self.heads  = num_heads
        self.points = num_points
        self.scale  = (dim // num_heads) ** -0.5

        # Predict spatial offsets: where to look
        self.offset_net = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, 2 * num_points * num_heads, 1),
        )

        # Predict importance weights for each sampled point
        self.weight_net = nn.Sequential(
            nn.Conv2d(dim, num_points * num_heads, 1),
            nn.Softmax(dim=1),
        )

        self.v_proj  = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)
        self.norm    = nn.GroupNorm(8, dim)

    def forward(self, query, context):
        B, C, H, W = query.shape

        # Predict where to attend
        offsets = self.offset_net(query)             # (B, 2*P*nH, H, W)
        offsets = torch.tanh(offsets) * 0.1          # constrain range

        # Build base grid
        gy, gx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=query.device),
            torch.linspace(-1, 1, W, device=query.device),
            indexing='ij'
        )
        base = torch.stack([gx, gy], dim=0).unsqueeze(0)  # (1,2,H,W)

        # Sample from context at learned positions
        nPH = self.points * self.heads
        offsets_xy = offsets.view(B, self.points, self.heads, 2, H, W)
        v = self.v_proj(context)

        # Average over sampled points (simplified deformable attention)
        # For full implementation use F.grid_sample per point
        grid = (base + offsets[:, :2]).permute(0, 2, 3, 1).clamp(-1, 1)
        sampled = F.grid_sample(v, grid, align_corners=True,
                                mode='bilinear', padding_mode='border')

        # Weight by importance
        weights = self.weight_net(query).mean(dim=1, keepdim=True)
        out = sampled * weights

        return self.norm(self.out_proj(out) + query)


# ── Change 4: VQ-VAE ─────────────────────────────────────────────────

class VectorQuantizer(nn.Module):
    """
    Replaces Gaussian VAE sampling with discrete codebook lookup.
    Eliminates posterior collapse → sharper reconstructions.
    Improvement over paper's basic VAE.
    """

    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super().__init__()
        self.num_embeddings  = num_embeddings
        self.embedding_dim   = embedding_dim
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embedding.weight,
                         -1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z):
        # z: (B, D, H, W)  →  flat: (B*H*W, D)
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim)

        # Euclidean distance to each codebook entry
        dist = (z_flat.pow(2).sum(1, keepdim=True)
                + self.embedding.weight.pow(2).sum(1)
                - 2 * z_flat @ self.embedding.weight.T)

        idx  = dist.argmin(1)
        z_q  = self.embedding(idx).view(z.shape[0], z.shape[2],
                                        z.shape[3], self.embedding_dim)
        z_q  = z_q.permute(0, 3, 1, 2).contiguous()

        # VQ loss
        loss = (F.mse_loss(z_q.detach(), z) +
                self.commitment_cost * F.mse_loss(z_q, z.detach()))

        # Straight-through gradient estimator
        z_q_st = z + (z_q - z).detach()

        # Codebook perplexity (how many codes are being used)
        enc_oh = F.one_hot(idx, self.num_embeddings).float()
        avg_probs = enc_oh.mean(0)
        perplexity = torch.exp(-(avg_probs * (avg_probs + 1e-10).log()).sum())

        return z_q_st, loss, perplexity


# ── Change 5: Edge-Aware Reconstruction Head ─────────────────────────

class EdgeAwareHead(nn.Module):
    """
    Dual-branch output: main reconstruction + edge reconstruction.
    Edges are weighted higher in the loss for sharper boundaries.
    Improvement over paper's single decoder output.
    """

    def __init__(self, in_ch):
        super().__init__()
        self.main  = nn.Sequential(ResBlock(in_ch, 32),
                                   nn.Conv2d(32, 1, 3, padding=1),
                                   nn.Sigmoid())
        self.edge  = nn.Sequential(ResBlock(in_ch, 16),
                                   nn.Conv2d(16, 1, 3, padding=1),
                                   nn.Sigmoid())
        self.gate  = nn.Sequential(nn.Conv2d(2, 2, 1),
                                   nn.Softmax(dim=1))

    def forward(self, x):
        main = self.main(x)
        edge = self.edge(x)
        g    = self.gate(torch.cat([main, edge], dim=1))
        out  = g[:, 0:1] * main + g[:, 1:2] * edge
        return out, edge   # edge returned separately for loss computation


# ── Full Model ────────────────────────────────────────────────────────

class MedicalCompressor(nn.Module):
    """
    Full pipeline:
      LearnableWavelet → FPN → DeformableCrossAttention
      → VQ-VAE → EdgeAwareHead

    Combines all 5 improvements over the paper.
    """

    def __init__(self):
        super().__init__()
        in_ch = 4   # DWT produces 4 subbands

        # Encoder
        self.wavelet  = LearnableWavelet(in_ch=1)
        self.fpn      = FPN(in_ch=4, channels=config.FPN_CHANNELS)
        self.attn     = DeformableCrossAttention(
                            dim=config.FPN_CHANNELS[1],
                            num_heads=config.NUM_HEADS,
                            num_points=config.NUM_POINTS)

        # VQ-VAE bottleneck
        self.enc_proj = nn.Conv2d(config.FPN_CHANNELS[1],
                                  config.LATENT_DIM, 1)
        self.vq       = VectorQuantizer(
                            config.NUM_EMBEDDINGS,
                            config.LATENT_DIM,
                            config.COMMITMENT_COST)

        # Decoder
        self.dec = nn.Sequential(
            nn.Conv2d(config.LATENT_DIM, config.FPN_CHANNELS[2], 1),
            SEBlock(config.FPN_CHANNELS[2]),
            ResBlockUp(config.FPN_CHANNELS[2], config.FPN_CHANNELS[1]),
            ResBlockUp(config.FPN_CHANNELS[1], config.FPN_CHANNELS[0]),
            ResBlock(config.FPN_CHANNELS[0], 32),
        )
        self.head = EdgeAwareHead(32)

    def forward(self, x):
        """
        x: (B, 1, H, W)  raw grayscale image
        returns: recon (B,1,H,W), edge (B,1,H,W), vq_loss, perplexity
        """
        # Encode
        sb    = self.wavelet(x)              # (B, 4, H/2, W/2)
        feat  = self.fpn(sb)                 # (B, C, H/2, W/2)
        feat  = self.attn(feat, feat)        # self cross-attention
        z     = self.enc_proj(feat)          # (B, latent_dim, H/2, W/2)
        z_q, vq_loss, perplexity = self.vq(z)

        # Decode
        # Upsample back to original resolution
        dec   = self.dec(z_q)
        dec   = F.interpolate(dec, size=x.shape[2:],
                              mode='bilinear', align_corners=False)
        recon, edge = self.head(dec)

        return recon, edge, vq_loss, perplexity


# ── Quick sanity check ────────────────────────────────────────────────

if __name__ == "__main__":
    model = MedicalCompressor()
    x     = torch.randn(2, 1, 512, 512)
    recon, edge, vq_loss, ppl = model(x)

    total_params = sum(p.numel() for p in model.parameters())

    print(f"Input  : {x.shape}")
    print(f"Recon  : {recon.shape}")
    print(f"VQ loss: {vq_loss.item():.4f}")
    print(f"Codebook perplexity: {ppl.item():.1f}")
    print(f"Total parameters   : {total_params:,}")
