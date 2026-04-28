# dataset.py — data loading with full CPU-GPU parallelism

import os
import glob
import numpy as np
import pywt
import torch
from torch.utils.data import Dataset, DataLoader
from concurrent.futures import ThreadPoolExecutor
import albumentations as A
from PIL import Image
import config


# ── Wavelet Preprocessor (runs on CPU, once before training) ──────────

class WaveletPreprocessor:
    """
    Precomputes DWT for every image using all available CPU cores.
    Results are stored in /dev/shm (RAM filesystem) for ~50 GB/s reads.
    Only needs to run once per dataset.
    """

    def __init__(self):
        self.wavelet = config.WAVELET
        self.level   = config.WAVELET_LEVEL
        self.workers = config.NUM_WORKERS

    def run(self, image_paths):
        os.makedirs(config.CACHE_DIR, exist_ok=True)
        total = len(image_paths)

        # Skip already-cached files
        todo = [p for p in image_paths
                if not os.path.exists(self._cache_path(p))]

        if not todo:
            print(f"[DWT] All {total} files already cached — skipping.")
            return

        print(f"[DWT] Preprocessing {len(todo)}/{total} images "
              f"using {self.workers} CPU cores...")

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._process, p): p for p in todo}
            done = 0
            for f in futures:
                f.result()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)}")

        print("[DWT] Done.")

    def _process(self, path):
        img = self._load(path)
        coeffs = pywt.wavedec2(img, self.wavelet, level=self.level)
        arr, _  = pywt.coeffs_to_array(coeffs)
        np.save(self._cache_path(path), arr.astype(np.float32))

    def _cache_path(self, path):
        name = os.path.splitext(os.path.basename(path))[0]
        return os.path.join(config.CACHE_DIR, f"{name}.npy")

    @staticmethod
    def _load(path):
        ext = path.lower().split('.')[-1]

        if ext in ('nii', 'gz'):
            import nibabel as nib
            vol = nib.load(path).get_fdata()
            # Take middle slice for 3-D volumes
            mid = vol.shape[2] // 2
            img = vol[:, :, mid].astype(np.float32)

        elif ext == 'dcm':
            import pydicom
            ds  = pydicom.dcmread(path)
            img = ds.pixel_array.astype(np.float32)

        else:
            img = np.array(Image.open(path).convert('L'),
                           dtype=np.float32)

        # Resize to config.IMAGE_SIZE
        from PIL import Image as PILImage
        img_pil = PILImage.fromarray(img).resize(
            (config.IMAGE_SIZE, config.IMAGE_SIZE),
            PILImage.BILINEAR
        )
        img = np.array(img_pil, dtype=np.float32)

        # Normalize to [0, 1]
        lo, hi = img.min(), img.max()
        return (img - lo) / (hi - lo + 1e-8)


# ── Dataset ───────────────────────────────────────────────────────────

class MedicalDataset(Dataset):
    """
    Loads pre-computed DWT coefficients from RAM cache.
    Augmentation runs inside worker processes (on CPU),
    fully overlapping with GPU training.
    """

    _AUGMENT = A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=15, p=0.4),
        A.ElasticTransform(alpha=60, sigma=60 * 0.05, p=0.3),
        A.GaussNoise(var_limit=(5, 25), p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    ])

    def __init__(self, image_paths, augment=False):
        self.paths   = image_paths
        self.augment = augment
        self.preprocessor = WaveletPreprocessor()

        # Load everything into RAM once
        print(f"[Dataset] Loading {len(image_paths)} cached arrays to RAM...")
        self.ram = [
            np.load(self.preprocessor._cache_path(p))
            for p in image_paths
        ]
        print(f"[Dataset] RAM load complete.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = self.ram[idx].copy()

        if self.augment:
            # Inverse DWT → augment in image space → forward DWT
            img = self._arr_to_img(arr)
            img_u8 = (img * 255).astype(np.uint8)
            aug    = self._AUGMENT(image=img_u8)['image']
            img    = aug.astype(np.float32) / 255.0
            arr    = self._img_to_arr(img)

        # Shape: (1, H, W) — single-channel medical image
        return torch.from_numpy(arr).unsqueeze(0)

    # ── helpers ──
    def _arr_to_img(self, arr):
        coeffs = pywt.array_to_coeffs(
            arr,
            self._get_coeff_slices(arr),
            output_format='wavedec2'
        )
        return pywt.waverec2(coeffs, config.WAVELET).astype(np.float32)

    def _img_to_arr(self, img):
        coeffs = pywt.wavedec2(img, config.WAVELET,
                               level=config.WAVELET_LEVEL)
        arr, _ = pywt.coeffs_to_array(coeffs)
        return arr.astype(np.float32)

    @staticmethod
    def _get_coeff_slices(arr):
        # Reconstruct slice info from array shape
        dummy = np.zeros_like(arr)
        _, slices = pywt.coeffs_to_array(
            pywt.wavedec2(dummy, config.WAVELET,
                          level=config.WAVELET_LEVEL)
        )
        return slices


# ── Factory ───────────────────────────────────────────────────────────

def get_loaders(data_dir=config.DATA_DIR):
    """
    Returns (train_loader, val_loader, test_loader).
    Call this once from train.py.
    """
    # Collect image paths
    exts = ('*.png', '*.jpg', '*.dcm', '*.nii', '*.nii.gz')
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(data_dir, '**', ext),
                           recursive=True)

    if not paths:
        raise FileNotFoundError(
            f"No images found in {data_dir}. "
            "Add .png/.dcm/.nii files there."
        )

    paths = sorted(paths)
    print(f"[Data] Found {len(paths)} images in {data_dir}")

    # Precompute DWT (CPU parallel, runs once)
    WaveletPreprocessor().run(paths)

    # Split
    n       = len(paths)
    n_train = int(n * config.TRAIN_SPLIT)
    n_val   = int(n * config.VAL_SPLIT)

    train_paths = paths[:n_train]
    val_paths   = paths[n_train:n_train + n_val]
    test_paths  = paths[n_train + n_val:]

    print(f"[Data] Train={len(train_paths)}  "
          f"Val={len(val_paths)}  Test={len(test_paths)}")

    # Datasets
    train_ds = MedicalDataset(train_paths, augment=True)
    val_ds   = MedicalDataset(val_paths,   augment=False)
    test_ds  = MedicalDataset(test_paths,  augment=False)

    # Shared DataLoader kwargs
    loader_kwargs = dict(
        batch_size       = config.BATCH_SIZE,
        num_workers      = config.NUM_WORKERS,
        pin_memory       = config.PIN_MEMORY,
        persistent_workers = True,
        prefetch_factor  = config.PREFETCH,
        drop_last        = True,
    )

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
