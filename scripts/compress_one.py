"""Run the trained pipeline on a single image and write per-image outputs.

Output layout:
    output/<input_folder>/<image_id>/
        01_original.png
        02..05_dwt_*.png
        06_attention_map.png
        07_latent_repr.npy
        08_reconstructed_raw.png
        09_dnn_refined.png
        10_final_filtered.png
        11_difference_map.png
        metrics.json
        log.txt

Usage:
    python scripts/compress_one.py --input ~/data/medical/LIDC-IDRI/images/img001.png \
        --output-root output/ --checkpoint checkpoints/best.pt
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

from src.data.transforms import load_image_any
from src.evaluation.metrics import compute_all
from src.models.pipeline import CompressionPipeline
from src.utils.gpu_setup import get_device, setup_gpus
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
    p = argparse.ArgumentParser(description="Compress one medical image")
    p.add_argument("--input", type=str, required=True,
                   help="Path to input image (any supported format)")
    p.add_argument("--output-root", type=str, default="output",
                   help="Root output dir (per-image folder created inside)")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to trained model checkpoint")
    p.add_argument("--config", type=str, default=None,
                   help="Optional config (else uses checkpoint's saved config)")
    p.add_argument("--gpu-mode", choices=["single", "multi"], default="single")
    p.add_argument("--folder-name", type=str, default=None,
                   help="Override input folder name in output path")
    return p.parse_args()


def _resize_to(arr: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def main() -> None:
    args = parse_args()
    logger = get_logger("compress_one")

    # GPU setup
    setup_gpus(mode=args.gpu_mode)
    device = get_device(0)

    # Load checkpoint and config
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["config"]

    # Build model and load weights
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
        dropout=0.0,    # Inference: no dropout
        image_size=cfg["data"]["image_size"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Load input image
    input_path = Path(args.input).expanduser()
    arr, fmt = load_image_any(input_path)
    image_size = cfg["data"]["image_size"]
    if arr.shape != (image_size, image_size):
        arr = _resize_to(arr, image_size)
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W)

    # Determine output folder
    folder_name = args.folder_name or input_path.parent.parent.name
    image_id = input_path.stem
    out_dir = get_image_output_dir(args.output_root, folder_name, image_id)

    logger.info(f"Compressing {input_path} → {out_dir}")

    # Run inference
    t_start = time.perf_counter()
    with torch.no_grad():
        result = model(x, return_intermediates=True)
    total_time_ms = (time.perf_counter() - t_start) * 1000.0

    inter = result["intermediates"]

    # Save all per-stage artifacts
    save_image(arr, out_dir / "01_original.png")
    save_image(inter["LL"][0, 0].cpu().numpy(), out_dir / "02_dwt_LL.png")
    save_image(inter["LH"][0, 0].cpu().numpy(), out_dir / "03_dwt_LH.png")
    save_image(inter["HL"][0, 0].cpu().numpy(), out_dir / "04_dwt_HL.png")
    save_image(inter["HH"][0, 0].cpu().numpy(), out_dir / "05_dwt_HH.png")
    # Attention map: normalize for visualization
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

    # Compute metrics
    metrics = compute_all(
        original=arr,
        reconstructed=final,
        bpp=float(result["bpp"].item()),
        time_ms=total_time_ms,
    )

    # Build record and write metrics.json
    modality = "CT" if "ct" in input_path.name.lower() else (
        "MRI" if "mri" in input_path.name.lower() else fmt)
    record = build_metrics_record(
        image_id=image_id,
        input_folder=folder_name,
        input_path=str(input_path),
        shape=arr.shape,
        modality=modality,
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

    # Per-image log
    append_log(out_dir, f"Source: {input_path}")
    append_log(out_dir, f"Format: {fmt}, Modality: {modality}")
    append_log(out_dir, f"Total time: {total_time_ms:.1f} ms")
    for stage, t in result["timings_ms"].items():
        append_log(out_dir, f"  {stage}: {t:.2f} ms")
    append_log(out_dir, f"PSNR: {metrics['psnr_db']:.2f} dB | "
                       f"SSIM: {metrics['ssim']:.4f} | "
                       f"MSE: {metrics['mse']:.6f} | "
                       f"bpp: {metrics['bpp']:.3f}")

    logger.info(
        f"Done. PSNR={metrics['psnr_db']:.2f} dB, SSIM={metrics['ssim']:.4f}, "
        f"bpp={metrics['bpp']:.3f}, time={total_time_ms:.1f}ms"
    )


if __name__ == "__main__":
    main()
