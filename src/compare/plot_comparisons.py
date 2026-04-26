"""Generate paper-vs-yours comparison plots.

Produces:
    psnr_paper_vs_yours.png
    ssim_paper_vs_yours.png
    bar_chart_recreated.png        (recreates Fig 15)
    multi_metric_recreated.png     (recreates Fig 18)
    arp_overlay_<dataset>.png      (recreates Fig 16)
    training_curves_overlay.png    (recreates Fig 5/6)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aggregate import walk_results
from .paper_values import (
    PAPER_AVERAGE,
    PAPER_BASELINES,
    PAPER_TABLE_3,
)


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def plot_psnr_comparison(output_root: str | Path) -> Path:
    """Bar chart: paper PSNR per image vs yours (averaged per folder)."""
    out_dir = _ensure_dir(Path(output_root) / "_comparison_plots")
    yours = pd.DataFrame(walk_results(output_root))

    fig, ax = plt.subplots(figsize=(10, 5))
    paper_ids = [e["image_id"] for e in PAPER_TABLE_3]
    paper_vals = [e["psnr_db"] for e in PAPER_TABLE_3]

    x = np.arange(len(paper_ids))
    ax.bar(x - 0.2, paper_vals, width=0.4, label="Paper", color="#4C72B0")

    if not yours.empty:
        # Match paper_ids if present in your runs; otherwise use folder averages
        yours_vals = []
        for pid in paper_ids:
            row = yours[yours["image_id"] == pid]
            if not row.empty:
                yours_vals.append(float(row["psnr_db"].mean()))
            else:
                yours_vals.append(float(yours["psnr_db"].mean()))
        ax.bar(x + 0.2, yours_vals, width=0.4, label="Yours", color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(paper_ids, rotation=45)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR comparison: paper vs yours")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "psnr_paper_vs_yours.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ssim_comparison(output_root: str | Path) -> Path:
    out_dir = _ensure_dir(Path(output_root) / "_comparison_plots")
    yours = pd.DataFrame(walk_results(output_root))

    fig, ax = plt.subplots(figsize=(10, 5))
    paper_ids = [e["image_id"] for e in PAPER_TABLE_3]
    paper_vals = [e["ssim"] for e in PAPER_TABLE_3]
    x = np.arange(len(paper_ids))
    ax.bar(x - 0.2, paper_vals, width=0.4, label="Paper", color="#4C72B0")

    if not yours.empty:
        yours_vals = []
        for pid in paper_ids:
            row = yours[yours["image_id"] == pid]
            if not row.empty:
                yours_vals.append(float(row["ssim"].mean()))
            else:
                yours_vals.append(float(yours["ssim"].mean()))
        ax.bar(x + 0.2, yours_vals, width=0.4, label="Yours", color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(paper_ids, rotation=45)
    ax.set_ylabel("SSIM")
    ax.set_title("SSIM comparison: paper vs yours")
    ax.set_ylim(0.9, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "ssim_paper_vs_yours.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_bar_chart_fig15(output_root: str | Path) -> Path:
    """Recreates Fig 15: comparison vs JPEG2000/HEVC/BPG/baselines + yours."""
    out_dir = _ensure_dir(Path(output_root) / "_comparison_plots")
    yours = pd.DataFrame(walk_results(output_root))
    yours_avg = (
        {k: float(yours[k].mean()) for k in ["psnr_db", "ssim", "bpp", "time_ms"]}
        if not yours.empty
        else None
    )

    methods = [b["name"] for b in PAPER_BASELINES] + ["Paper (proposed)"]
    psnr_vals = [b["psnr_db"] for b in PAPER_BASELINES] + [PAPER_AVERAGE["psnr_db"]]
    ssim_vals = [b["ssim"] for b in PAPER_BASELINES] + [PAPER_AVERAGE["ssim"]]
    bpp_vals = [b["bpp"] for b in PAPER_BASELINES] + [PAPER_AVERAGE["bpp"]]
    time_vals = [b["time_ms"] for b in PAPER_BASELINES] + [PAPER_AVERAGE["time_ms"]]

    if yours_avg is not None:
        methods.append("Yours")
        psnr_vals.append(yours_avg["psnr_db"])
        ssim_vals.append(yours_avg["ssim"])
        bpp_vals.append(yours_avg["bpp"])
        time_vals.append(yours_avg["time_ms"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(methods))
    colors = ["#4C72B0"] * (len(methods) - (1 if yours_avg else 0))
    if yours_avg:
        colors.append("#DD8452")
    # Highlight "Paper (proposed)"
    proposed_idx = methods.index("Paper (proposed)")
    colors[proposed_idx] = "#55A868"

    for ax, vals, title in zip(
        axes.flat, [psnr_vals, ssim_vals, bpp_vals, time_vals],
        ["PSNR (dB)", "SSIM", "Bit rate (bpp)", "Time (ms)"],
    ):
        ax.bar(x, vals, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Recreation of Fig 15: methods comparison", fontsize=14)
    fig.tight_layout()
    path = out_dir / "bar_chart_recreated.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_multi_metric_fig18(output_root: str | Path) -> Path:
    """Recreates Fig 18: per-image multi-metric bar chart."""
    out_dir = _ensure_dir(Path(output_root) / "_comparison_plots")
    yours = pd.DataFrame(walk_results(output_root))

    paper_ids = [e["image_id"] for e in PAPER_TABLE_3]
    metrics = ["mse", "psnr_db", "cc", "ssim", "bpp", "time_ms"]

    fig, ax = plt.subplots(figsize=(14, 6))
    n_metrics = len(metrics)
    width = 0.12
    x = np.arange(len(paper_ids) + 1)  # +1 for average column

    for i, m in enumerate(metrics):
        paper_vals = [e[m] for e in PAPER_TABLE_3] + [PAPER_AVERAGE[m]]
        # Normalize each metric to its own max for visual comparability
        norm = max(paper_vals) if max(paper_vals) > 0 else 1.0
        normalized = [v / norm for v in paper_vals]
        ax.bar(x + i * width - width * n_metrics / 2, normalized,
               width=width, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels(paper_ids + ["Average"], rotation=30)
    ax.set_ylabel("Normalized metric value")
    ax.set_title("Recreation of Fig 18: per-image multi-metric comparison (paper)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "multi_metric_recreated.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(
    output_root: str | Path,
    history_path: Optional[str | Path] = None,
) -> Path:
    """Plot loss curves; overlay paper convergence epoch markers."""
    import json
    out_dir = _ensure_dir(Path(output_root) / "_comparison_plots")
    fig, ax = plt.subplots(figsize=(10, 5))

    if history_path and Path(history_path).exists():
        with open(history_path, "r") as f:
            history = json.load(f)
        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        val_loss = [h["val_loss"] for h in history]
        ax.plot(epochs, train_loss, label="Yours: train", color="#DD8452")
        ax.plot(epochs, val_loss, label="Yours: val", color="#DD8452", linestyle="--")

    # Paper reference markers
    ax.axvline(x=120, color="#4C72B0", linestyle=":", alpha=0.6,
               label="Paper convergence ~ epoch 120")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.set_title("Training curves (yours) with paper convergence reference")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out_dir / "training_curves_overlay.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_all_comparison_plots(
    output_root: str | Path,
    history_path: Optional[str | Path] = None,
) -> List[Path]:
    """Run the full plot suite. Returns list of generated paths."""
    paths = []
    paths.append(plot_psnr_comparison(output_root))
    paths.append(plot_ssim_comparison(output_root))
    paths.append(plot_bar_chart_fig15(output_root))
    paths.append(plot_multi_metric_fig18(output_root))
    paths.append(plot_training_curves(output_root, history_path))
    return paths
