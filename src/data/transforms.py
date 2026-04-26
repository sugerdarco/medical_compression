"""Multi-format image loading.

Supports:
    - PNG / JPG / JPEG / BMP / TIFF — via PIL
    - DICOM (.dcm) — via pydicom
    - NIfTI (.nii, .nii.gz) — via nibabel (middle axial slice for 2D pipeline)

All loaders return a 2D numpy array (H, W) of float32 in [0, 1].
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_image_any(path: str | Path) -> Tuple[np.ndarray, str]:
    """Load any supported format.

    Returns:
        arr: (H, W) float32 in [0, 1]
        modality_hint: one of "PNG", "JPEG", "BMP", "TIFF", "DICOM", "NIFTI"
    """
    p = Path(path)
    suffixes = "".join(p.suffixes).lower()       # handles .nii.gz
    suffix = p.suffix.lower()

    if suffixes.endswith(".nii.gz") or suffix == ".nii":
        return _load_nifti(p)
    if suffix == ".dcm":
        return _load_dicom(p)
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        return _load_pil(p)

    raise ValueError(f"Unsupported file format: {p}")


def _load_pil(path: Path) -> Tuple[np.ndarray, str]:
    img = Image.open(path)
    img = img.convert("L")                       # force grayscale
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    fmt = (img.format or "").upper() or "PNG"
    return arr, fmt


def _load_dicom(path: Path) -> Tuple[np.ndarray, str]:
    try:
        import pydicom
    except ImportError as e:
        raise ImportError(
            "pydicom is required for DICOM files. Install with: pip install pydicom"
        ) from e

    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    # Common DICOM normalization: rescale slope + intercept if present
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept
    # Min-max normalize to [0, 1]
    arr_min, arr_max = float(arr.min()), float(arr.max())
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr)
    if arr.ndim > 2:
        # Multi-frame DICOM — take middle frame
        arr = arr[arr.shape[0] // 2]
    return arr, "DICOM"


def _load_nifti(path: Path) -> Tuple[np.ndarray, str]:
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError(
            "nibabel is required for NIfTI files. Install with: pip install nibabel"
        ) from e

    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    # 2D pipeline: take middle axial slice
    if data.ndim == 3:
        data = data[:, :, data.shape[2] // 2]
    elif data.ndim == 4:
        data = data[:, :, data.shape[2] // 2, 0]
    elif data.ndim != 2:
        raise ValueError(f"Unsupported NIfTI shape: {data.shape}")
    arr_min, arr_max = float(data.min()), float(data.max())
    if arr_max > arr_min:
        data = (data - arr_min) / (arr_max - arr_min)
    else:
        data = np.zeros_like(data)
    return data, "NIFTI"
