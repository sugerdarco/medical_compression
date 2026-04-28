# config.py — all hyperparameters in one place

import os
import psutil

# ── Paths ─────────────────────────────────────────────────────────────
DATA_DIR      = "data/images"          # put your .png / .nii / .dcm here
CACHE_DIR     = "/dev/shm/dwt_cache"   # RAM-backed filesystem (Linux)
CHECKPOINT_DIR = "checkpoints"
LOG_DIR        = "logs"

# ── Data ──────────────────────────────────────────────────────────────
IMAGE_SIZE   = 512
TRAIN_SPLIT  = 0.70
VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.15

# ── Model ─────────────────────────────────────────────────────────────
LATENT_DIM      = 256
NUM_EMBEDDINGS  = 512      # VQ-VAE codebook size
COMMITMENT_COST = 0.25     # VQ-VAE commitment loss weight
NUM_HEADS       = 8        # attention heads
NUM_POINTS      = 4        # deformable attention sampling points
FPN_CHANNELS    = [32, 64, 128, 256]

# ── Training ──────────────────────────────────────────────────────────
BATCH_SIZE   = 32
MAX_EPOCHS   = 150
LR           = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE     = 10          # early stopping

# Loss weights
W_L1          = 0.30
W_SSIM        = 0.30
W_PERCEPTUAL  = 0.20
W_EDGE        = 0.10
W_VQ          = 0.10

# KL annealing — ramp up over first 30% of training
KL_ANNEAL_EPOCHS = int(MAX_EPOCHS * 0.3)

# ── CPU / GPU ─────────────────────────────────────────────────────────
CPU_CORES      = psutil.cpu_count(logical=False)
NUM_WORKERS    = max(4, CPU_CORES - 2)   # leave 2 cores for OS + main
PREFETCH       = 4
PIN_MEMORY     = True
MIXED_PRECISION = True     # FP16 on GPU

# ── Wavelet ───────────────────────────────────────────────────────────
WAVELET = "db4"
WAVELET_LEVEL = 3

# ── Logging ───────────────────────────────────────────────────────────
LOG_EVERY   = 10    # batches
SAVE_EVERY  = 10    # epochs

# ── Create dirs ───────────────────────────────────────────────────────
os.makedirs(CACHE_DIR,      exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR,        exist_ok=True)
