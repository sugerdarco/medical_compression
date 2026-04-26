"""Smoke test: builds the pipeline, runs a forward pass on synthetic data,
and verifies output shapes + metrics computation. Run with `pytest tests/`
or directly: `python tests/test_pipeline_smoke.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.evaluation.metrics import compute_all
from src.models.pipeline import CompressionPipeline


def test_forward_pass_shapes():
    """End-to-end forward pass on a small synthetic image."""
    image_size = 128
    model = CompressionPipeline(
        wavelet="haar",
        attention_heads=4,
        embed_dim=32,
        encoder_channels=[32, 64],
        latent_dim=64,
        dnn_window="3x3",
        dnn_hidden_3x3=[20, 18, 5, 1],
        dnn_hidden_1x8=[20, 18, 5, 2],
        spatial_filter_size=3,
        dropout=0.0,
        image_size=image_size,
    ).eval()

    x = torch.rand(2, 1, image_size, image_size)
    with torch.no_grad():
        out = model(x, return_intermediates=True)

    assert out["reconstruction"].shape == x.shape, \
        f"Expected reconstruction shape {x.shape}, got {out['reconstruction'].shape}"
    assert out["mu"].shape == (2, 64)
    assert out["logvar"].shape == (2, 64)
    assert "bpp" in out and out["bpp"].dim() == 0
    assert "kl" in out and out["kl"].dim() == 0

    inter = out["intermediates"]
    assert "LL" in inter and "LH" in inter and "HL" in inter and "HH" in inter
    assert inter["LL"].shape[-1] == image_size // 2
    assert "attention_map" in inter
    assert "latent" in inter
    assert "final_filtered" in inter

    print("  ✓ Forward pass shapes OK")
    return out


def test_metrics_computation():
    """Compute metrics on simple arrays."""
    rng = np.random.RandomState(0)
    a = rng.rand(64, 64).astype(np.float32)
    # Identical images → PSNR == inf, SSIM == 1
    m_identical = compute_all(a, a, bpp=1.0, time_ms=10.0)
    assert m_identical["mse"] < 1e-10
    assert m_identical["ssim"] > 0.999
    assert m_identical["cc"] > 0.999

    # Slightly noisy reconstruction → finite PSNR
    b = a + 0.01 * rng.randn(64, 64).astype(np.float32)
    b = np.clip(b, 0.0, 1.0)
    m_noisy = compute_all(a, b, bpp=1.0, time_ms=10.0)
    assert 0 < m_noisy["mse"] < 0.1
    assert m_noisy["psnr_db"] > 20.0
    assert m_noisy["ssim"] > 0.5

    print("  ✓ Metrics computation OK")


def test_dwt_roundtrip():
    """DWT followed by iDWT should approximately reconstruct the input."""
    from src.models.dwt import DWT2D, IDWT2D

    dwt = DWT2D(wavelet="haar")
    idwt = IDWT2D(wavelet="haar")
    x = torch.rand(1, 1, 64, 64)
    sub = dwt(x)
    rec = idwt(sub)
    # Resize if shape mismatch (Haar should be exact for even sizes)
    if rec.shape != x.shape:
        import torch.nn.functional as F
        rec = F.interpolate(rec, size=x.shape[-2:], mode="bilinear", align_corners=False)
    err = (rec - x).abs().mean().item()
    assert err < 0.05, f"DWT roundtrip error too high: {err}"
    print(f"  ✓ DWT roundtrip OK (mean abs error: {err:.4f})")


def test_gpu_setup_single():
    """GPU setup helper returns a sensible config in single mode."""
    import os
    # Clear CUDA_VISIBLE_DEVICES so the test is deterministic
    saved = os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        from src.utils.gpu_setup import setup_gpus
        cfg = setup_gpus(mode="single", single_device_id=0)
        assert cfg.mode == "single"
        assert cfg.world_size == 1
        assert cfg.use_ddp is False
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"

        cfg2 = setup_gpus(mode="multi", multi_device_ids=[3, 7])
        assert cfg2.mode == "multi"
        assert cfg2.world_size == 2
        assert cfg2.use_ddp is True
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3,7"
        print("  ✓ GPU setup OK (single & multi)")
    finally:
        if saved is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


def test_multi_format_loader():
    """Multi-format loader handles a synthetic PNG."""
    import tempfile
    from PIL import Image
    from src.data.transforms import load_image_any

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        arr = (np.random.rand(64, 64) * 255).astype(np.uint8)
        Image.fromarray(arr).save(f.name)
        loaded, fmt = load_image_any(f.name)
        assert loaded.shape == (64, 64)
        assert 0.0 <= loaded.min() and loaded.max() <= 1.0
        assert fmt == "PNG"
    print("  ✓ Multi-format loader (PNG) OK")


if __name__ == "__main__":
    print("Running smoke tests...")
    test_metrics_computation()
    test_dwt_roundtrip()
    test_gpu_setup_single()
    test_multi_format_loader()
    test_forward_pass_shapes()
    print("\nAll smoke tests passed.")
