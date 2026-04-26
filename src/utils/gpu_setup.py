"""GPU configuration handler.

Two modes:
    - single: One 24GB GPU (default).
    - multi:  A6000 server, uses GPU 3 and 7 only via DistributedDataParallel.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class GPUConfig:
    mode: str                       # "single" or "multi"
    world_size: int                 # 1 for single, 2 for multi
    use_ddp: bool                   # True only for multi
    physical_device_ids: List[int]  # The actual GPU IDs requested by the user
    ddp_backend: str = "nccl"


def setup_gpus(
    mode: str = "single",
    single_device_id: int = 0,
    multi_device_ids: Optional[List[int]] = None,
    ddp_backend: str = "nccl",
) -> GPUConfig:
    """Configure GPUs based on the chosen mode.

    For mode=multi, this sets CUDA_VISIBLE_DEVICES *before* any CUDA calls.
    After this is set, the visible GPUs are remapped: physical GPU 3 becomes
    cuda:0, physical GPU 7 becomes cuda:1.

    Args:
        mode: "single" or "multi".
        single_device_id: Physical GPU id when mode=single.
        multi_device_ids: List of physical GPU ids for multi mode.
                          Defaults to [3, 7] (the A6000 server constraint).
        ddp_backend: NCCL on Linux + NVIDIA, gloo elsewhere.

    Returns:
        GPUConfig describing the resolved setup.
    """
    if multi_device_ids is None:
        multi_device_ids = [3, 7]

    if mode == "single":
        # Restrict to the requested single GPU. After this remap, the chosen
        # physical GPU appears as cuda:0 inside the process.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(single_device_id)
        return GPUConfig(
            mode="single",
            world_size=1,
            use_ddp=False,
            physical_device_ids=[single_device_id],
            ddp_backend=ddp_backend,
        )

    elif mode == "multi":
        ids_str = ",".join(str(i) for i in multi_device_ids)
        os.environ["CUDA_VISIBLE_DEVICES"] = ids_str
        return GPUConfig(
            mode="multi",
            world_size=len(multi_device_ids),
            use_ddp=True,
            physical_device_ids=list(multi_device_ids),
            ddp_backend=ddp_backend,
        )

    else:
        raise ValueError(f"Unknown gpu mode: {mode!r}. Expected 'single' or 'multi'.")


def get_device(local_rank: int = 0) -> torch.device:
    """Return the torch device for the current process.

    For DDP, local_rank corresponds to the position within CUDA_VISIBLE_DEVICES,
    NOT the physical GPU id. So local_rank=0 → cuda:0 (which is physical 3 if
    CUDA_VISIBLE_DEVICES=3,7), local_rank=1 → cuda:1 (physical 7).
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def describe_gpus() -> str:
    """Pretty-print available GPUs (after CUDA_VISIBLE_DEVICES has been set)."""
    if not torch.cuda.is_available():
        return "CUDA not available — running on CPU"
    lines = [f"CUDA available — {torch.cuda.device_count()} visible device(s):"]
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / (1024 ** 3)
        lines.append(f"  cuda:{i}  {props.name}  ({mem_gb:.1f} GB)")
    return "\n".join(lines)
