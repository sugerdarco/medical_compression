"""Dataset that walks ~/data/medical/<folder>/images/ and yields (image, metadata).

Each sample exposes its source folder name and image stem so that the
inference pipeline can write outputs to output/<folder>/<image_stem>/.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import load_image_any


@dataclass
class SampleMeta:
    folder: str        # e.g. "LIDC-IDRI"
    image_id: str      # e.g. "img001"  (filename stem)
    path: str          # full path
    modality: str      # "DICOM" / "PNG" / etc., set after loading


class MedicalImageDataset(Dataset):
    """Discovers and loads medical images from a multi-folder root."""

    def __init__(
        self,
        input_root: str | Path,
        image_size: int = 512,
        supported_extensions: Sequence[str] = (
            ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff",
            ".dcm", ".nii", ".nii.gz",
        ),
        folders: Optional[Sequence[str]] = None,
        transform: Optional[Callable] = None,
    ):
        self.input_root = Path(input_root).expanduser()
        self.image_size = image_size
        self.supported_extensions = tuple(e.lower() for e in supported_extensions)
        self.transform = transform

        self.samples: List[SampleMeta] = self._discover_samples(folders)
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found under {self.input_root}. "
                f"Expected layout: {self.input_root}/<folder>/images/<file>"
            )

    # ------------------------------------------------------------------ helpers

    def _discover_samples(self, folders: Optional[Sequence[str]]) -> List[SampleMeta]:
        samples: List[SampleMeta] = []
        if not self.input_root.is_dir():
            raise RuntimeError(f"Input root does not exist: {self.input_root}")

        target_folders: List[Path] = []
        if folders:
            target_folders = [self.input_root / f for f in folders]
        else:
            target_folders = [d for d in sorted(self.input_root.iterdir()) if d.is_dir()]

        for folder in target_folders:
            images_dir = folder / "images"
            search_dir = images_dir if images_dir.is_dir() else folder
            for path in sorted(search_dir.rglob("*")):
                if not path.is_file():
                    continue
                name_lower = path.name.lower()
                if not any(name_lower.endswith(ext) for ext in self.supported_extensions):
                    continue
                # Strip multi-suffix (.nii.gz) to get clean stem
                stem = path.name
                for ext in self.supported_extensions:
                    if name_lower.endswith(ext):
                        stem = path.name[: -len(ext)]
                        break
                samples.append(SampleMeta(
                    folder=folder.name,
                    image_id=stem,
                    path=str(path),
                    modality="UNKNOWN",
                ))
        return samples

    # ----------------------------------------------------------------- Dataset

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        meta = self.samples[idx]
        arr, fmt = load_image_any(meta.path)
        meta.modality = self._infer_modality(meta.path, fmt)

        # Resize to target size via PIL (preserves quality better than nearest)
        if arr.shape != (self.image_size, self.image_size):
            arr = self._resize(arr, self.image_size)

        # Final clamp + to tensor (1, H, W)
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
        tensor = torch.from_numpy(arr).unsqueeze(0)

        if self.transform is not None:
            tensor = self.transform(tensor)

        meta_dict = {
            "folder": meta.folder,
            "image_id": meta.image_id,
            "path": meta.path,
            "modality": meta.modality,
        }
        return tensor, meta_dict

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _resize(arr: np.ndarray, size: int) -> np.ndarray:
        from PIL import Image
        # Convert to uint8 PNG-friendly form for PIL resize, then back to float
        img8 = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil = Image.fromarray(img8).resize((size, size), Image.BILINEAR)
        return np.asarray(pil, dtype=np.float32) / 255.0

    @staticmethod
    def _infer_modality(path: str, fmt: str) -> str:
        # Best-effort modality tag — actual modality often encoded in path
        p = path.lower()
        if "mri" in p:
            return "MRI"
        if any(k in p for k in ("ct", "computed_tomography")):
            return "CT"
        if "ultrasound" in p:
            return "US"
        if fmt == "DICOM":
            return "DICOM"
        if fmt == "NIFTI":
            return "NIFTI"
        return "UNKNOWN"


def split_dataset(
    dataset: MedicalImageDataset,
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Stratified-by-folder split. Returns indices for train/val/test."""
    if not abs(train + val + test - 1.0) < 1e-6:
        raise ValueError("train + val + test must sum to 1.0")

    rng = random.Random(seed)
    by_folder: dict[str, List[int]] = {}
    for i, meta in enumerate(dataset.samples):
        by_folder.setdefault(meta.folder, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    for folder, indices in by_folder.items():
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * train)
        n_val = int(n * val)
        train_idx += indices[:n_train]
        val_idx += indices[n_train:n_train + n_val]
        test_idx += indices[n_train + n_val:]
    return train_idx, val_idx, test_idx
