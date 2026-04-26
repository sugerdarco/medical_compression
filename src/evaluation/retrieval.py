"""Average Retrieval Precision (ARP) — for reproducing paper Figs 16 and 17.

Given latent codes for a database of images and their folder/class labels,
ARP measures how often a query's nearest neighbors are from the same class.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch


def average_retrieval_precision(
    latents: torch.Tensor,
    labels: Sequence[int],
    top_k: int = 5,
) -> float:
    """
    Args:
        latents: (N, D) tensor of latent codes (one per image).
        labels: length-N sequence of class IDs (e.g., folder index).
        top_k: number of nearest neighbors to consider per query.

    Returns:
        Mean precision over all queries.
    """
    if latents.dim() != 2:
        raise ValueError(f"latents must be 2D (N, D), got shape {latents.shape}")
    N = latents.shape[0]
    if N < 2:
        return 0.0

    labels_t = torch.tensor(list(labels))
    z = torch.nn.functional.normalize(latents, dim=1)
    sim = z @ z.t()                                  # (N, N) cosine similarity
    sim.fill_diagonal_(-float("inf"))                # exclude self-match

    k = min(top_k, N - 1)
    _, idx = sim.topk(k, dim=1)                      # (N, k)
    neighbor_labels = labels_t[idx]                  # (N, k)
    matches = (neighbor_labels == labels_t.unsqueeze(1)).float()
    return float(matches.mean().item())


def arp_sweep(
    latents: torch.Tensor,
    labels: Sequence[int],
    codeword_counts: Sequence[int] = (100, 150, 200, 250),
    sample_counts: Sequence[int] = (2, 3, 4, 5),
    top_k: int = 5,
) -> List[dict]:
    """ARP across (codewords, training samples) grid, mirroring paper Fig 17.

    'codewords' here approximates by quantizing latent dimensions to N levels.
    'samples' subsets the database by per-class sample count.

    Returns:
        List of {"codewords": int, "samples": int, "arp": float} entries.
    """
    results: List[dict] = []
    labels_t = torch.tensor(list(labels))
    for n_code in codeword_counts:
        # Quantize latent values into n_code levels
        z_min = latents.min()
        z_max = latents.max()
        if z_max <= z_min:
            quantized = latents.clone()
        else:
            scaled = (latents - z_min) / (z_max - z_min)
            quantized = torch.round(scaled * (n_code - 1)) / (n_code - 1)

        for n_samp in sample_counts:
            # Subset: keep up to n_samp samples per class
            keep_mask = torch.zeros(latents.shape[0], dtype=torch.bool)
            for c in labels_t.unique():
                cls_idx = (labels_t == c).nonzero(as_tuple=True)[0]
                keep = cls_idx[:n_samp]
                keep_mask[keep] = True
            sub_z = quantized[keep_mask]
            sub_lbl = labels_t[keep_mask].tolist()
            arp = average_retrieval_precision(sub_z, sub_lbl, top_k=top_k)
            results.append({
                "codewords": n_code,
                "samples": n_samp,
                "arp": arp,
            })
    return results
