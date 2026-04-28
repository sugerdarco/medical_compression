# utils.py — metrics, logging, async computation

import os
import time
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from skimage.metrics import (
    peak_signal_noise_ratio as _psnr,
    structural_similarity  as _ssim,
)


# ── Metrics ───────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """
    pred, target: numpy arrays in [0, 1], shape (H, W) or (B, H, W)
    Returns dict with psnr, ssim, mse, cc.
    """
    if pred.ndim == 3:
        results = [compute_metrics(p, t) for p, t in zip(pred, target)]
        return {k: float(np.mean([r[k] for r in results]))
                for k in results[0]}

    psnr = _psnr(target, pred, data_range=1.0)
    ssim = _ssim(target, pred, data_range=1.0)
    mse  = float(np.mean((target - pred) ** 2))
    # Correlation coefficient
    cc   = float(np.corrcoef(pred.flatten(), target.flatten())[0, 1])
    bpp  = _estimate_bpp(pred)

    return {'psnr': psnr, 'ssim': ssim, 'mse': mse, 'cc': cc, 'bpp': bpp}


def _estimate_bpp(img: np.ndarray) -> float:
    """Rough bpp estimate via entropy of quantized image."""
    quantized = (img * 255).astype(np.uint8).flatten()
    _, counts = np.unique(quantized, return_counts=True)
    probs = counts / counts.sum()
    entropy = -np.sum(probs * np.log2(probs + 1e-10))
    return float(entropy)


# ── Async Metric Computer ─────────────────────────────────────────────

class AsyncMetrics:
    """
    Submits metric computation to a CPU thread pool so the GPU
    is never stalled waiting for metric calculation.
    Collect results at end of each epoch.
    """

    def __init__(self, workers: int = 4):
        self.pool    = ThreadPoolExecutor(max_workers=workers)
        self.futures = []

    def submit(self, pred: torch.Tensor, target: torch.Tensor):
        # Move to CPU numpy — non-blocking
        p = pred.detach().float().cpu().squeeze(1).numpy()
        t = target.detach().float().cpu().squeeze(1).numpy()
        self.futures.append(self.pool.submit(compute_metrics, p, t))

    def collect(self) -> dict:
        """Block briefly at epoch end to gather all results."""
        all_results = [f.result() for f in self.futures]
        self.futures.clear()
        return {k: float(np.mean([r[k] for r in all_results]))
                for k in all_results[0]}

    def close(self):
        self.pool.shutdown(wait=False)


# ── Logger ────────────────────────────────────────────────────────────

class Logger:
    """Simple CSV + console logger. No external dependencies."""

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.path  = os.path.join(log_dir, 'metrics.csv')
        self._init = False
        self.t0    = time.time()

    def log(self, epoch: int, phase: str, metrics: dict,
            loss: float = None):
        row = {'epoch': epoch, 'phase': phase, **metrics}
        if loss is not None:
            row['loss'] = round(loss, 6)
        row['elapsed_min'] = round((time.time() - self.t0) / 60, 2)

        # Write header once
        if not self._init:
            with open(self.path, 'w') as f:
                f.write(','.join(row.keys()) + '\n')
            self._init = True

        with open(self.path, 'a') as f:
            f.write(','.join(str(v) for v in row.values()) + '\n')

        # Console
        metric_str = ' | '.join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in row.items()
        )
        print(f"[{phase.upper():5s}] {metric_str}")


# ── Checkpoint ────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch: int,
                    metrics: dict, path: str):
    torch.save({
        'epoch':      epoch,
        'state_dict': model.state_dict(),
        'optimizer':  optimizer.state_dict(),
        'metrics':    metrics,
    }, path)


def load_checkpoint(model, optimizer, path: str):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt['epoch'], ckpt['metrics']


# ── GPU Monitor ───────────────────────────────────────────────────────

def gpu_memory_str() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    used  = torch.cuda.memory_allocated()  / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"VRAM {used:.1f}/{total:.1f} GB"
