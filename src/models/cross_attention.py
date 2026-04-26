"""Cross-Attention Learning module (Step 3).

Implements multi-head cross-attention from the paper (Eqs. 3 and 4):

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_o

Q is derived from structural (low-frequency) features (LL sub-band).
K, V are derived from high-frequency details (LH, HL, HH).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    """Multi-head cross-attention between LL (structure) and high-freq (details).

    Inputs are sub-band feature maps after a small projection to embed_dim.
    Output has the same spatial shape as Q's spatial size.
    """

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 64,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Project the sub-bands to embed_dim before attention.
        # LL → Q. LH/HL/HH stacked → K, V.
        self.q_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1)
        self.kv_proj = nn.Conv2d(in_channels * 3, embed_dim * 2, kernel_size=1)
        self.out_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

        # Layer norm over channel dim, applied at sequence level
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        ll: torch.Tensor,           # (B, C, H, W)
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            out: (B, embed_dim, H, W) — attention-weighted features
            attn_map: (B, H, W) — averaged attention map for visualization
        """
        B, C, H, W = ll.shape
        N = H * W

        # Project Q from LL
        q = self.q_proj(ll)                     # (B, E, H, W)

        # Project K, V from concatenated high-freq sub-bands
        hf = torch.cat([lh, hl, hh], dim=1)     # (B, 3C, H, W)
        kv = self.kv_proj(hf)                   # (B, 2E, H, W)
        k, v = kv.chunk(2, dim=1)               # each (B, E, H, W)

        # Reshape to (B, num_heads, head_dim, N) then to (B, num_heads, N, head_dim)
        def reshape_for_heads(t: torch.Tensor) -> torch.Tensor:
            t = t.reshape(B, self.num_heads, self.head_dim, N)
            return t.permute(0, 1, 3, 2).contiguous()  # (B, h, N, d)

        qh = reshape_for_heads(q)
        kh = reshape_for_heads(k)
        vh = reshape_for_heads(v)

        # Scaled dot-product attention
        # scores: (B, h, N, N)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to V
        out = torch.matmul(attn, vh)            # (B, h, N, d)
        out = out.permute(0, 1, 3, 2).contiguous()  # (B, h, d, N)
        out = out.reshape(B, self.embed_dim, H, W)

        # Final linear projection
        out = self.out_proj(out)

        # LayerNorm over channels (treat spatial as sequence)
        out_seq = out.reshape(B, self.embed_dim, N).transpose(1, 2)  # (B, N, E)
        out_seq = self.norm(out_seq)
        out = out_seq.transpose(1, 2).reshape(B, self.embed_dim, H, W)

        # Attention map for visualization: average over heads, mean over query dim
        attn_map = attn.mean(dim=1).mean(dim=1)  # (B, N)
        attn_map = attn_map.reshape(B, H, W)

        return out, attn_map
