"""Batch-compress a whole folder tree of medical images.

Walks ~/data/medical/<folder>/images/ (or any root you specify), runs the
pipeline on each image, and writes per-image output folders.

Usage:
    python scripts/compress_folder.py --input-root ~/data/medical \
        --output-root output/ \
        --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.data.dataset import MedicalImageDataset
from src.evaluation.metrics import compute_all
from src.models.pipeline import CompressionPipeline
from src.utils.gpu_setup import describe_gpus, get_device, setup_gpus
from src.utils.io import (
    append_log,
    build_metrics_record,
    get_image_output_dir,
    load_config,
    save_image,
    save_metrics_json,
    save_numpy,
)
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-compress a folder of medical images")
    p.add_argument("--input-root", type=str, required=True,
                   help="Root containing <folder>/images/ structure")
    p.add_argument("--output-root", type=str, default="output",
                   help="Output root; per-image folders created inside")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to trained model checkpoint")
    p.add_argument("--config", type=str, default=None,
                   help="Optional config (else uses checkpoint's saved config)")
    p.add_argument("--gpu-mode", choices=["single", "multi"], default="single")
    p.add_argument("--folders", nargs="*", default=None,
                   help="Restrict to specific folder names under input-root")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N images (for quick checks)")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip images that already have a metrics.json written")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("compress_folder")

    setup_gpus(mode=args.gpu_mode)
    device = get_device(0)
    logger.info(describe_gpus())

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["config"]

    model = CompressionPipeline(
        wavelet=cfg["model"]["wavelet"],
        attention_heads=cfg["model"]["attention_heads"],
        embed_dim=cfg["model"]["embed_dim"],
        encoder_channels=cfg["model"]["encoder_channels"],
        latent_dim=cfg["model"]["latent_dim"],
        dnn_window=cfg["model"]["dnn_window"],
        dnn_hidden_3x3=cfg["model"]["dnn_hidden_layers_3x3"],
        dnn_hidden_1x8=cfg["model"]["dnn_hidden_layers_1x8"],
        spatial_filter_size=cfg["model"]["spatial_filter_size"],
        dropout=0.0,
        image_size=cfg["data"]["image_size"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dataset = MedicalImageDataset(
        input_root=args.input_root,
        image_size=cfg["data"]["image_size"],
        supported_extensions=cfg["data"]["supported_extensions"],
        folders=args.folders,
    )
    logger.info(f"Discovered {len(dataset)} images")

    indices = list(range(len(dataset)))
    if args.limit:
        indices = indices[: args.limit]

    output_root = Path(args.output_root)
    successes, failures = 0, 0
    pbar = tqdm(indices, desc="Compressing")
    for idx in pbar:
        sample = dataset.samples[idx]
        out_dir = get_image_output_dir(output_root, sample.folder, sample.image_id)

        if args.skip_existing and (out_dir / "metrics.json").exists():
            successes += 1
            continue

        try:
            x_tensor, meta = dataset[idx]
            x = x_tensor.unsqueeze(0).to(device)
            arr = x_tensor.squeeze(0).cpu().numpy()

            t_start = time.perf_counter()
            with torch.no_grad():
                result = model(x, return_intermediates=True)
            total_time_ms = (time.perf_counter() - t_start) * 1000.0

            inter = result["intermediates"]

            save_image(arr, out_dir / "01_original.png")
            save_image(inter["LL"][0, 0].cpu().numpy(), out_dir / "02_dwt_LL.png")
            save_image(inter["LH"][0, 0].cpu().numpy(), out_dir / "03_dwt_LH.png")
            save_image(inter["HL"][0, 0].cpu().numpy(), out_dir / "04_dwt_HL.png")
            save_image(inter["HH"][0, 0].cpu().numpy(), out_dir / "05_dwt_HH.png")
            attn = inter["attention_map"][0].cpu().numpy()
            if attn.max() > attn.min():
                attn = (attn - attn.min()) / (attn.max() - attn.min())
            save_image(attn, out_dir / "06_attention_map.png")
            save_numpy(inter["latent"][0].cpu().numpy(), out_dir / "07_latent_repr.npy")
            save_image(inter["reconstructed_raw"][0, 0].cpu().numpy(),
                       out_dir / "08_reconstructed_raw.png")
            save_image(inter["dnn_refined"][0, 0].cpu().numpy(),
                       out_dir / "09_dnn_refined.png")
            final = inter["final_filtered"][0, 0].cpu().numpy()
            save_image(final, out_dir / "10_final_filtered.png")
            diff = np.abs(arr - final)
            if diff.max() > 0:
                diff = diff / diff.max()
            save_image(diff, out_dir / "11_difference_map.png")

            metrics = compute_all(
                original=arr,
                reconstructed=final,
                bpp=float(result["bpp"].item()),
                time_ms=total_time_ms,
            )
            record = build_metrics_record(
                image_id=sample.image_id,
                input_folder=sample.folder,
                input_path=sample.path,
                shape=arr.shape,
                modality=meta["modality"],
                metrics=metrics,
                stage_timings_ms=result["timings_ms"],
                config={
                    "batch_size": cfg["training"]["batch_size"],
                    "epochs": cfg["training"]["epochs"],
                    "lr": cfg["training"]["learning_rate"],
                    "attention_heads": cfg["model"]["attention_heads"],
                    "embed_dim": cfg["model"]["embed_dim"],
                    "dnn_window": cfg["model"]["dnn_window"],
                },
            )
            save_metrics_json(record, out_dir)

            append_log(out_dir, f"Source: {sample.path}")
            append_log(out_dir, f"Modality: {meta['modality']}")
            append_log(out_dir, f"Total time: {total_time_ms:.1f} ms")
            for stage, t in result["timings_ms"].items():
                append_log(out_dir, f"  {stage}: {t:.2f} ms")
            append_log(out_dir,
                       f"PSNR: {metrics['psnr_db']:.2f} dB | "
                       f"SSIM: {metrics['ssim']:.4f} | "
                       f"bpp: {metrics['bpp']:.3f}")

            successes += 1
            pbar.set_postfix(
                psnr=f"{metrics['psnr_db']:.2f}",
                ssim=f"{metrics['ssim']:.4f}",
                ok=successes,
                fail=failures,
            )

        except Exception as e:
            failures += 1
            append_log(out_dir, f"ERROR: {type(e).__name__}: {e}")
            logger.warning(f"Failed on {sample.path}: {e}")

    logger.info(f"Done. Successful: {successes}, Failed: {failures}")
    logger.info(f"Outputs written under: {output_root.resolve()}")


if __name__ == "__main__":
    main()
