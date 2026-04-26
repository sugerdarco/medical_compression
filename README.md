# Medical Image Compression — DWT + Cross-Attention + VAE

PyTorch implementation of the hybrid medical image compression framework from:

> Fan Dai, "Deep learning based medical image compression using cross attention learning and wavelet transform," *Scientific Reports* (2025) 15:40008.

## Pipeline (12 steps)

Input → DWT → Cross-Attention → Conv Encoder → VAE Latent → Entropy Code →
[Storage] → Entropy Decode → VAE Decoder → Inverse DWT → DNN Pixel Refiner →
Trainable Spatial Filter → Output

## Quick Start

### Install
```bash
pip install -r requirements.txt
```

### Train (single 24GB GPU — default)
```bash
python scripts/train.py --config configs/default.yaml
```

### Train (A6000 server — uses GPU 3 and 7)
```bash
python scripts/train.py --config configs/multi_gpu.yaml --gpu-mode multi
```

### Compress one image
```bash
python scripts/compress_one.py --input ~/data/medical/LIDC-IDRI/images/img001.png \
    --output output/LIDC-IDRI/img001/ \
    --checkpoint checkpoints/best.pt
```

### Compress whole folder (writes per-image output folders)
```bash
python scripts/compress_folder.py --input-root ~/data/medical \
    --output-root output/ \
    --checkpoint checkpoints/best.pt
```

### Aggregate all results and compare against the paper
```bash
python scripts/aggregate_and_compare.py --output-root output/
```

## GPU Modes

| Flag | Hardware | Behavior |
|------|----------|----------|
| `--gpu-mode single` (default) | One 24GB GPU | Standard training |
| `--gpu-mode multi` | A6000 server | Uses GPU 3 and 7 only via DDP |

## Supported Input Formats

- PNG, JPG, JPEG, BMP, TIFF
- DICOM (`.dcm`)
- NIfTI (`.nii`, `.nii.gz`) — middle slice taken for 2D pipeline

## Output Layout (per image)

```
output/<input_folder>/<image_id>/
├── 01_original.png
├── 02_dwt_LL.png  03_dwt_LH.png  04_dwt_HL.png  05_dwt_HH.png
├── 06_attention_map.png
├── 07_latent_repr.npy
├── 08_reconstructed_raw.png
├── 09_dnn_refined.png
├── 10_final_filtered.png
├── 11_difference_map.png
├── metrics.json
└── log.txt
```

## Project Structure

See `PROJECT_REFERENCE.md` (separate doc) for the full workflow, parameter tables,
and comparison framework.
