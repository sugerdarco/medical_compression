"""Quantitative evaluation metrics matching the paper's reporting.

All functions accept torch tensors or numpy arrays in [0, 1] (single image
or batched). Outputs are Python floats.
"""

from __future__ import annotations

import math
from typing import Dict, Union

import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[torch.Tensor, np.ndarray]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def mse(original: ArrayLike, reconstructed: ArrayLike) -> float:
    o = _to_numpy(original).astype(np.float64)
    r = _to_numpy(reconstructed).astype(np.float64)
    return float(np.mean((o - r) ** 2))


def psnr(original: ArrayLike, reconstructed: ArrayLike, max_val: float = 1.0) -> float:
    """PSNR in dB. For images in [0, 1] use max_val=1.0; for [0, 255] use 255."""
    err = mse(original, reconstructed)
    if err <= 1e-12:
        return float("inf")
    return float(20.0 * math.log10(max_val / math.sqrt(err)))


def ssim(
    original: ArrayLike,
    reconstructed: ArrayLike,
    data_range: float = 1.0,
) -> float:
    """SSIM via skimage for accuracy (paper Eq. 5)."""
    try:
        from skimage.metrics import structural_similarity as sk_ssim
    except ImportError as e:
        raise ImportError(
            "scikit-image required for SSIM. Install: pip install scikit-image"
        ) from e
    o = _to_numpy(original).astype(np.float64).squeeze()
    r = _to_numpy(reconstructed).astype(np.float64).squeeze()
    if o.ndim == 3 and o.shape[0] in (1, 3):
        o = o[0]
        r = r[0]
    return float(sk_ssim(o, r, data_range=data_range))


def correlation_coefficient(original: ArrayLike, reconstructed: ArrayLike) -> float:
    """Pearson correlation coefficient between flattened images."""
    o = _to_numpy(original).astype(np.float64).ravel()
    r = _to_numpy(reconstructed).astype(np.float64).ravel()
    if o.std() < 1e-12 or r.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(o, r)[0, 1])


def normalized_cross_correlation(
    original: ArrayLike, reconstructed: ArrayLike
) -> float:
    """NCC per paper Eq. 8: sum(W * Whatehat) / (||W|| * ||Whatehat||)."""
    o = _to_numpy(original).astype(np.float64).ravel()
    r = _to_numpy(reconstructed).astype(np.float64).ravel()
    num = float(np.sum(o * r))
    den = float(np.sqrt(np.sum(o ** 2)) * np.sqrt(np.sum(r ** 2)))
    if den < 1e-12:
        return 0.0
    return num / den


def compute_all(
    original: ArrayLike,
    reconstructed: ArrayLike,
    bpp: float = float("nan"),
    time_ms: float = float("nan"),
) -> Dict[str, float]:
    """Compute all paper-reported metrics in one call."""
    return {
        "mse": mse(original, reconstructed),
        "psnr_db": psnr(original, reconstructed, max_val=1.0),
        "ssim": ssim(original, reconstructed, data_range=1.0),
        "cc": correlation_coefficient(original, reconstructed),
        "ncc": normalized_cross_correlation(original, reconstructed),
        "bpp": float(bpp),
        "time_ms": float(time_ms),
    }
