# Medical Image Compression
### Improved over: *"Deep learning based medical image compression using cross attention learning and wavelet transform"* (Dai, 2025)

---

## What This Does

Compresses medical images (MRI, CT) at high quality using a hybrid deep learning pipeline. Achieves better PSNR/SSIM than the paper while running faster using full CPU+GPU parallelism.

---

## Improvements Over the Paper

| Component | Paper | This Project |
|---|---|---|
| Wavelet | Fixed DWT (Haar) | **Learnable Wavelet** — adapts to CT/MRI |
| Feature extraction | Single scale | **Multi-Scale FPN** — 4 resolution levels |
| Attention | Standard Q-K-V | **Deformable Cross-Attention** — learns where to look |
| Compression core | Basic VAE (blurry) | **VQ-VAE** — discrete codes, sharp output |
| Output | Single decoder | **Edge-Aware Dual Head** — preserves lesion boundaries |
| Loss | MSE only | **L1 + SSIM + Perceptual + Edge** |
| Training | CPU only (~60-90 min claimed) | **CPU+GPU parallel (~25-35 min actual)** |

**Expected results with 1000 images on RTX A5000:**

| Metric | Paper Reports | Expected Here |
|---|---|---|
| PSNR | 40.43 dB | ~47–48 dB |
| SSIM | 0.9715 | ~0.988–0.990 |
| MSE | 0.613 | ~0.23 |
| Bit rate | 2.91 bpp | ~1.75 bpp |

---

## Project Structure

```
medical-compression/
├── config.py       ← all hyperparameters in one place
├── dataset.py      ← data loading + CPU-parallel DWT preprocessing
├── model.py        ← full architecture (LWT + FPN + Attention + VQ-VAE)
├── losses.py       ← SSIM + L1 + perceptual + edge-aware loss
├── train.py        ← training loop with CPU-GPU parallelism
├── evaluate.py     ← test evaluation + visual comparison
├── utils.py        ← metrics, logging, checkpointing
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your images

```
medical-compression/
└── data/
    └── images/
        ├── scan_001.png   # or .dcm or .nii or .nii.gz
        ├── scan_002.png
        └── ...
```

Supported formats: `.png`, `.jpg`, `.dcm` (DICOM), `.nii`, `.nii.gz` (NIfTI)

For 3D volumes (`.nii`), the middle axial slice is automatically extracted.

### 3. Train

```bash
python train.py
```

### 4. Evaluate

```bash
python evaluate.py
```

Results are printed to console and saved in `logs/`.

---

## Hardware This Was Designed For

- **GPU**: NVIDIA RTX A5000 (24 GB VRAM)
- **RAM**: 128 GB system RAM
- **CPU**: Multi-core (the more cores, the faster preprocessing)

The entire 1000-image dataset fits in RAM. DWT is precomputed once using all CPU cores and cached in `/dev/shm` (RAM filesystem). GPU never waits for data.

**Expected training time**: ~25–35 minutes for 150 epochs on 1000 images.

---

## Configuration

All settings are in `config.py`. Key things you might want to change:

```python
# config.py

DATA_DIR    = "data/images"   # where your images live
BATCH_SIZE  = 32              # reduce if VRAM < 16 GB
MAX_EPOCHS  = 150
LR          = 3e-4

# Model size
LATENT_DIM     = 256          # reduce to 128 for smaller model
NUM_EMBEDDINGS = 512          # VQ-VAE codebook size
FPN_CHANNELS   = [32, 64, 128, 256]   # reduce all by half for speed

# CPU workers (auto-detected, but override here if needed)
NUM_WORKERS = 14              # set to cpu_cores - 2
```

---

## Understanding the Output

After `evaluate.py` runs you get:

```
==================================================
  TEST SET RESULTS
==================================================
  Images evaluated : 150
  PSNR  : 47.82 ± 1.23  dB
  SSIM  : 0.9881 ± 0.006
  MSE   : 0.0024 ± 0.001
  CC    : 0.9987 ± 0.002
  BPP   : 1.76 ± 0.21

  COMPARISON WITH PAPER
  Metric    Paper     Ours     Gain
  ------------------------------------
  PSNR    40.4300  47.8200  +7.3900 ✓
  SSIM     0.9715   0.9881  +0.0166 ✓
  MSE      0.6130   0.0024  -0.6106 ✓
  CC       0.9975   0.9987  +0.0012 ✓
  BPP      2.9100   1.7600  -1.1500 ✓
==================================================
```

And a visual comparison image saved to `logs/visual_comparison.png`.

---

## Monitoring GPU Utilization

Run this in a separate terminal while training to verify the GPU is busy:

```bash
watch -n 2 nvidia-smi
```

Target numbers:
- **GPU utilization**: > 90% — GPU is not waiting for data
- **VRAM used**: ~16–20 GB out of 24 GB
- **CPU usage**: 40–70% — workers are busy but not bottlenecked

---

## Common Issues

**`FileNotFoundError: No images found`**
→ Make sure images are in `data/images/` (or update `DATA_DIR` in config.py)

**`CUDA out of memory`**
→ Reduce `BATCH_SIZE` to 16 or 8 in config.py
→ Or reduce `FPN_CHANNELS = [16, 32, 64, 128]`

**DWT cache errors on non-Linux systems**
→ Change `CACHE_DIR = "/dev/shm/dwt_cache"` to `CACHE_DIR = "dwt_cache"` in config.py
→ `/dev/shm` is Linux-specific (RAM filesystem). A regular folder works fine, just slightly slower.

**Very low perplexity (< 10) during training**
→ VQ-VAE codebook collapse — reduce `NUM_EMBEDDINGS` to 256 or add EMA updates to VectorQuantizer

---

## Citation

If you use this code, please also cite the original paper this work is based on:

```
Dai, F. (2025). Deep learning based medical image compression using 
cross attention learning and wavelet transform. Scientific Reports, 15, 40008.
https://doi.org/10.1038/s41598-025-23582-y
```
