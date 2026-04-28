# evaluate.py — test set evaluation and visual comparison

import os
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from dataset import get_loaders
from model   import MedicalCompressor
from utils   import compute_metrics, load_checkpoint


def evaluate(checkpoint_path: str = None):
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best.pt')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load model ────────────────────────────────────────────────────
    model = MedicalCompressor().to(device)
    epoch, ckpt_metrics = load_checkpoint(model, None, checkpoint_path)
    model.eval()
    print(f"\n[Eval] Loaded checkpoint from epoch {epoch}")
    print(f"[Eval] Checkpoint val metrics: {ckpt_metrics}\n")

    # ── Data ──────────────────────────────────────────────────────────
    _, _, test_loader = get_loaders()

    # ── Evaluate ──────────────────────────────────────────────────────
    all_metrics = []
    saved_samples = []

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            x = batch.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(
                    enabled=config.MIXED_PRECISION and device.type == 'cuda'):
                recon, _, _, _ = model(x)

            pred_np   = recon.float().cpu().squeeze(1).numpy()
            target_np = x.float().cpu().squeeze(1).numpy()

            for p, t in zip(pred_np, target_np):
                m = compute_metrics(p, t)
                all_metrics.append(m)

            # Save first 8 samples for visual comparison
            if i == 0:
                saved_samples = list(zip(
                    target_np[:8], pred_np[:8]
                ))

    # ── Aggregate ─────────────────────────────────────────────────────
    keys = all_metrics[0].keys()
    avg  = {k: float(np.mean([m[k] for m in all_metrics])) for k in keys}
    std  = {k: float(np.std( [m[k] for m in all_metrics])) for k in keys}

    print("=" * 50)
    print("  TEST SET RESULTS")
    print("=" * 50)
    print(f"  Images evaluated : {len(all_metrics)}")
    print(f"  PSNR  : {avg['psnr']:.2f} ± {std['psnr']:.2f}  dB")
    print(f"  SSIM  : {avg['ssim']:.4f} ± {std['ssim']:.4f}")
    print(f"  MSE   : {avg['mse']:.4f} ± {std['mse']:.4f}")
    print(f"  CC    : {avg['cc']:.4f} ± {std['cc']:.4f}")
    print(f"  BPP   : {avg['bpp']:.2f} ± {std['bpp']:.2f}")
    print("=" * 50)

    # Comparison with paper
    paper = {'psnr': 40.43, 'ssim': 0.9715, 'mse': 0.613,
             'cc': 0.9975, 'bpp': 2.91}
    print("\n  COMPARISON WITH PAPER")
    print(f"  {'Metric':<8} {'Paper':>8} {'Ours':>8} {'Gain':>8}")
    print(f"  {'-'*36}")
    for k in ['psnr', 'ssim', 'mse', 'cc', 'bpp']:
        gain = avg[k] - paper[k]
        sign = '+' if gain > 0 else ''
        # For MSE and BPP, lower is better
        better = '✓' if (k in ('mse', 'bpp') and gain < 0) or \
                        (k not in ('mse', 'bpp') and gain > 0) else ' '
        print(f"  {k.upper():<8} {paper[k]:>8.4f} {avg[k]:>8.4f} "
              f"{sign}{gain:>6.4f} {better}")

    # ── Visual comparison ─────────────────────────────────────────────
    _save_visual_comparison(saved_samples, avg)

    return avg


def _save_visual_comparison(samples, metrics):
    n = len(samples)
    if n == 0:
        return

    fig, axes = plt.subplots(3, n, figsize=(2.5 * n, 7))
    fig.suptitle(
        f"Test Results — PSNR: {metrics['psnr']:.2f} dB | "
        f"SSIM: {metrics['ssim']:.4f}",
        fontsize=12
    )

    row_labels = ['Original', 'Reconstructed', 'Difference (×10)']

    for col, (orig, recon) in enumerate(samples):
        diff = np.abs(orig - recon) * 10
        imgs = [orig, recon, diff]

        for row, img in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=9)

    plt.tight_layout()
    out = os.path.join(config.LOG_DIR, 'visual_comparison.png')
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n  Visual comparison saved to: {out}")


if __name__ == "__main__":
    evaluate()
