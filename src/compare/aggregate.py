"""Walk output/, aggregate per-image metrics, build comparison CSVs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .paper_values import PAPER_AVERAGE, PAPER_TABLE_3


def walk_results(output_root: str | Path) -> List[Dict]:
    """Find every metrics.json under output/<folder>/<image_id>/."""
    root = Path(output_root)
    records: List[Dict] = []
    for metrics_path in root.rglob("metrics.json"):
        # Skip aggregated summaries
        if "_summary" in metrics_path.parts or "_global_summary" in metrics_path.parts:
            continue
        try:
            with open(metrics_path, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        records.append({
            "folder": data.get("input_folder", metrics_path.parts[-3]),
            "image_id": data.get("image_id", metrics_path.parts[-2]),
            "modality": data.get("modality", "UNKNOWN"),
            "psnr_db": data["metrics"].get("psnr_db"),
            "ssim": data["metrics"].get("ssim"),
            "mse": data["metrics"].get("mse"),
            "cc": data["metrics"].get("cc"),
            "bpp": data["metrics"].get("bpp"),
            "time_ms": data["metrics"].get("time_ms"),
        })
    return records


def build_global_summary(output_root: str | Path) -> Path:
    """Write _global_summary/all_results_combined.csv and per_folder_averages.csv."""
    root = Path(output_root)
    records = walk_results(root)
    if not records:
        raise RuntimeError(f"No metrics.json files found under {root}")

    df = pd.DataFrame(records)
    summary_dir = root / "_global_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    combined_csv = summary_dir / "all_results_combined.csv"
    df.to_csv(combined_csv, index=False)

    # Per-folder averages
    numeric_cols = ["psnr_db", "ssim", "mse", "cc", "bpp", "time_ms"]
    folder_avg = df.groupby("folder")[numeric_cols].mean().reset_index()
    folder_avg.to_csv(summary_dir / "per_folder_averages.csv", index=False)

    return combined_csv


def build_comparison_vs_paper(output_root: str | Path) -> Path:
    """Build comparison_vs_paper.csv by joining your results with paper values."""
    root = Path(output_root)
    records = walk_results(root)
    yours_df = pd.DataFrame(records)

    paper_df = pd.DataFrame(PAPER_TABLE_3).rename(
        columns={c: f"paper_{c}" for c in
                 ["mse", "psnr_db", "cc", "ssim", "bpp", "time_ms"]}
    )

    # If your image_ids don't match paper's "MRI-1", "CT-1" etc., we still
    # report a side-by-side using folder averages vs paper average.
    long_rows = []

    if not yours_df.empty:
        # Per-image comparison
        for metric in ["psnr_db", "ssim", "mse", "cc", "bpp", "time_ms"]:
            yours_avg = float(yours_df[metric].mean())
            paper_val = float(PAPER_AVERAGE[metric])
            delta = yours_avg - paper_val
            delta_pct = (delta / paper_val * 100.0) if paper_val else 0.0
            long_rows.append({
                "scope": "overall_average",
                "image_id": "ALL",
                "metric": metric,
                "paper_value": paper_val,
                "your_value": yours_avg,
                "delta": delta,
                "delta_pct": delta_pct,
            })

        # Per-folder vs paper average (rough proxy if names don't match)
        for folder, sub in yours_df.groupby("folder"):
            for metric in ["psnr_db", "ssim", "mse", "cc", "bpp", "time_ms"]:
                yours_avg = float(sub[metric].mean())
                paper_val = float(PAPER_AVERAGE[metric])
                delta = yours_avg - paper_val
                delta_pct = (delta / paper_val * 100.0) if paper_val else 0.0
                long_rows.append({
                    "scope": "per_folder",
                    "image_id": folder,
                    "metric": metric,
                    "paper_value": paper_val,
                    "your_value": yours_avg,
                    "delta": delta,
                    "delta_pct": delta_pct,
                })

    # Always include the paper's per-image table for reference (your_value blank)
    for entry in PAPER_TABLE_3:
        for metric in ["psnr_db", "ssim", "mse", "cc", "bpp", "time_ms"]:
            long_rows.append({
                "scope": "paper_per_image",
                "image_id": entry["image_id"],
                "metric": metric,
                "paper_value": entry[metric],
                "your_value": None,
                "delta": None,
                "delta_pct": None,
            })

    out_df = pd.DataFrame(long_rows)
    summary_dir = root / "_global_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    path = summary_dir / "comparison_vs_paper.csv"
    out_df.to_csv(path, index=False)
    return path


def build_folder_summaries(output_root: str | Path) -> List[Path]:
    """Write per-folder _summary/all_metrics.csv."""
    root = Path(output_root)
    records = walk_results(root)
    df = pd.DataFrame(records)
    written = []
    if df.empty:
        return written
    for folder, sub in df.groupby("folder"):
        summary_dir = root / folder / "_summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        path = summary_dir / "all_metrics.csv"
        sub.to_csv(path, index=False)
        written.append(path)
        # Folder averages
        numeric = ["psnr_db", "ssim", "mse", "cc", "bpp", "time_ms"]
        avgs = sub[numeric].mean().to_dict()
        with open(summary_dir / "folder_averages.json", "w") as f:
            json.dump(avgs, f, indent=2)
    return written
