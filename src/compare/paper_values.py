"""Paper's reported values, hardcoded for direct comparison.

These come from Tables 1, 3, and Figs 5/6/16 of:
Fan Dai (2025) Sci. Rep. 15:40008.
"""

from __future__ import annotations

# Paper Table 3 — per-image performance of the proposed method
PAPER_TABLE_3 = [
    {"image_id": "MRI-1", "modality": "Brain",   "mse": 0.683, "psnr_db": 39.82, "cc": 0.9978, "ssim": 0.9721, "bpp": 3.05, "time_ms": 652.0},
    {"image_id": "MRI-2", "modality": "Brain",   "mse": 0.728, "psnr_db": 38.91, "cc": 0.9969, "ssim": 0.9664, "bpp": 3.22, "time_ms": 684.0},
    {"image_id": "MRI-3", "modality": "Brain",   "mse": 0.591, "psnr_db": 41.45, "cc": 0.9985, "ssim": 0.9782, "bpp": 2.98, "time_ms": 611.0},
    {"image_id": "MRI-4", "modality": "Brain",   "mse": 0.705, "psnr_db": 39.21, "cc": 0.9973, "ssim": 0.9706, "bpp": 3.10, "time_ms": 663.0},
    {"image_id": "CT-1",  "modality": "Thorax",  "mse": 0.476, "psnr_db": 42.08, "cc": 0.9987, "ssim": 0.9769, "bpp": 2.61, "time_ms": 598.0},
    {"image_id": "CT-2",  "modality": "Head",    "mse": 0.522, "psnr_db": 41.30, "cc": 0.9979, "ssim": 0.9735, "bpp": 2.72, "time_ms": 604.0},
    {"image_id": "CT-3",  "modality": "Lung",    "mse": 0.613, "psnr_db": 40.16, "cc": 0.9971, "ssim": 0.9693, "bpp": 2.85, "time_ms": 622.0},
    {"image_id": "CT-4",  "modality": "Abdomen", "mse": 0.589, "psnr_db": 40.50, "cc": 0.9968, "ssim": 0.9650, "bpp": 2.76, "time_ms": 647.0},
]

# Paper averages (last block of Table 3)
PAPER_AVERAGE = {
    "mse": 0.613, "psnr_db": 40.43, "cc": 0.9975,
    "ssim": 0.9715, "bpp": 2.91, "time_ms": 635.1,
}

# Paper Table 3 — baselines (mixed modality)
PAPER_BASELINES = [
    {"name": "Qin et al. [20]",     "mse": 0.812, "psnr_db": 38.05, "cc": 0.9945, "ssim": 0.9582, "bpp": 3.10, "time_ms": 690.0},
    {"name": "Niyaz et al. [33]",   "mse": 0.766, "psnr_db": 39.02, "cc": 0.9953, "ssim": 0.9621, "bpp": 2.85, "time_ms": 725.0},
    {"name": "Bhosekar [40]",       "mse": 0.698, "psnr_db": 40.10, "cc": 0.9960, "ssim": 0.9687, "bpp": 2.95, "time_ms": 710.0},
    {"name": "HiFiC [41]",          "mse": 0.880, "psnr_db": 37.10, "cc": 0.9938, "ssim": 0.9551, "bpp": 3.20, "time_ms": 735.0},
    {"name": "Token Fusion [42]",   "mse": 0.730, "psnr_db": 38.75, "cc": 0.9962, "ssim": 0.9605, "bpp": 2.88, "time_ms": 705.0},
]

# Paper Table 1 — spatial filter comparison
PAPER_SPATIAL_FILTER = [
    {"method": "GWO",      "objective": 4.56, "psnr_db": 27.4, "ssim": 0.86},
    {"method": "WHO",      "objective": 4.36, "psnr_db": 28.1, "ssim": 0.88},
    {"method": "Proposed", "objective": 3.21, "psnr_db": 31.7, "ssim": 0.91},
]

# DNN pixel estimator convergence (Figs 5, 6)
PAPER_DNN_CONVERGENCE = {
    "3x3": {"best_mse": 6.1e-6, "epoch": 333, "regression_R": 0.99744},
    "1x8": {"best_mse": 1.394e-6, "epoch": 294, "regression_R": 0.95186},
}

# ARP retrieval ranges per dataset (Figs 16, 17)
PAPER_ARP_RANGES = {
    "LIDC-IDRI-CT": (0.94, 0.97),
    "LUNA16-CT":    (0.89, 0.93),
    "MosMed-CT":    (0.975, 0.995),
}
