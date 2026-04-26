"""Walk output/, aggregate all metrics.json, and compare against the paper.

Run this after compress_folder.py has populated output/<folder>/<image>/.

Produces:
    output/_global_summary/all_results_combined.csv
    output/_global_summary/per_folder_averages.csv
    output/_global_summary/comparison_vs_paper.csv
    output/<folder>/_summary/all_metrics.csv
    output/<folder>/_summary/folder_averages.json
    output/_comparison_plots/*.png

Usage:
    python scripts/aggregate_and_compare.py --output-root output/
    python scripts/aggregate_and_compare.py --output-root output/ \
        --history checkpoints/history.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.compare.aggregate import (
    build_comparison_vs_paper,
    build_folder_summaries,
    build_global_summary,
)
from src.compare.plot_comparisons import generate_all_comparison_plots
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate results and compare to paper")
    p.add_argument("--output-root", type=str, required=True,
                   help="Root containing per-image output folders")
    p.add_argument("--history", type=str, default=None,
                   help="Path to checkpoints/history.json (for training-curve plot)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip plot generation (CSVs only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("aggregate")

    root = Path(args.output_root)
    if not root.exists():
        raise SystemExit(f"Output root not found: {root}")

    logger.info(f"Aggregating from {root.resolve()}")

    try:
        combined = build_global_summary(root)
        logger.info(f"  ✓ Wrote {combined}")
    except RuntimeError as e:
        logger.error(str(e))
        return

    folder_summaries = build_folder_summaries(root)
    for s in folder_summaries:
        logger.info(f"  ✓ Wrote {s}")

    comparison = build_comparison_vs_paper(root)
    logger.info(f"  ✓ Wrote {comparison}")

    if not args.no_plots:
        logger.info("Generating comparison plots...")
        try:
            paths = generate_all_comparison_plots(root, history_path=args.history)
            for p in paths:
                logger.info(f"  ✓ Plot: {p}")
        except Exception as e:
            logger.warning(f"Plot generation failed: {e}")

    logger.info("Aggregation complete.")
    logger.info(f"Open: {root / '_global_summary' / 'comparison_vs_paper.csv'}")


if __name__ == "__main__":
    main()
