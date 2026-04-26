"""IO helpers — config loading and per-image output writing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml
from PIL import Image


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file, expanding ~ in any path-like values."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    # Expand ~ in known path fields
    if "data" in cfg and "input_root" in cfg["data"]:
        cfg["data"]["input_root"] = os.path.expanduser(cfg["data"]["input_root"])
    if "experiment" in cfg:
        for key in ("output_root", "checkpoint_dir"):
            if key in cfg["experiment"]:
                cfg["experiment"][key] = os.path.expanduser(cfg["experiment"][key])
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Write config back to disk (used to record the exact config of a run)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)


def get_image_output_dir(
    output_root: str | Path,
    input_folder: str,
    image_id: str,
) -> Path:
    """Return output/<input_folder>/<image_id>/ and create it."""
    out_dir = Path(output_root) / input_folder / image_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_image(array: np.ndarray, path: str | Path) -> None:
    """Save a numpy array as a grayscale PNG.

    Accepts float arrays in [0,1] or uint8 in [0,255]; auto-converts.
    """
    arr = np.asarray(array)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr.squeeze(-1)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def save_metrics_json(
    metrics: Dict[str, Any],
    out_dir: str | Path,
    filename: str = "metrics.json",
) -> None:
    """Write metrics.json to the per-image folder."""
    path = Path(out_dir) / filename
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=_json_default)


def append_log(out_dir: str | Path, message: str) -> None:
    """Append a line to log.txt in the per-image folder."""
    path = Path(out_dir) / "log.txt"
    with open(path, "a") as f:
        f.write(message + "\n")


def save_numpy(array: np.ndarray, path: str | Path) -> None:
    """Save a numpy array (e.g., latent representation)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def _json_default(obj: Any) -> Any:
    """JSON serializer for numpy + torch scalars."""
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return str(obj)


def build_metrics_record(
    image_id: str,
    input_folder: str,
    input_path: str,
    shape: tuple,
    modality: str,
    metrics: Dict[str, float],
    stage_timings_ms: Dict[str, Optional[float]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the metrics.json record per the project spec."""
    return {
        "image_id": image_id,
        "input_folder": input_folder,
        "input_path": str(input_path),
        "shape": list(shape),
        "modality": modality,
        "metrics": {
            "psnr_db": float(metrics.get("psnr_db", float("nan"))),
            "ssim": float(metrics.get("ssim", float("nan"))),
            "mse": float(metrics.get("mse", float("nan"))),
            "cc": float(metrics.get("cc", float("nan"))),
            "bpp": float(metrics.get("bpp", float("nan"))),
            "time_ms": float(metrics.get("time_ms", float("nan"))),
        },
        "stage_timings_ms": dict(stage_timings_ms),
        "config": dict(config),
    }
