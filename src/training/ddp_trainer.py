"""Distributed Data Parallel trainer.

Used when --gpu-mode multi (A6000 server, GPU 3 and 7 only).

The flow:
  1. The launcher script sets CUDA_VISIBLE_DEVICES="3,7" via gpu_setup.
  2. After that, GPU 3 appears as cuda:0 and GPU 7 as cuda:1 inside the process.
  3. torch.multiprocessing.spawn launches 2 worker processes, one per GPU.
  4. Each worker rank corresponds to a local cuda:rank device.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from ..models.pipeline import CompressionPipeline
from .trainer import SingleGPUTrainer


def _ddp_setup(rank: int, world_size: int, backend: str = "nccl") -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def _ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _ddp_worker(
    rank: int,
    world_size: int,
    config: Dict[str, Any],
    train_indices: list[int],
    val_indices: list[int],
    dataset_pickle_path: str,
) -> None:
    """Worker process for one GPU."""
    import pickle
    _ddp_setup(rank, world_size, backend=config["gpu"]["ddp_backend"])

    device = torch.device(f"cuda:{rank}")

    # Reload dataset within the worker process
    with open(dataset_pickle_path, "rb") as f:
        dataset = pickle.load(f)
    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, val_indices)

    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True
    )
    val_sampler = DistributedSampler(
        val_set, num_replicas=world_size, rank=rank, shuffle=False
    )

    train_loader = DataLoader(
        train_set,
        batch_size=config["training"]["batch_size"],
        sampler=train_sampler,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["training"]["batch_size"],
        sampler=val_sampler,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
    )

    model = CompressionPipeline(
        wavelet=config["model"]["wavelet"],
        attention_heads=config["model"]["attention_heads"],
        embed_dim=config["model"]["embed_dim"],
        encoder_channels=config["model"]["encoder_channels"],
        latent_dim=config["model"]["latent_dim"],
        dnn_window=config["model"]["dnn_window"],
        dnn_hidden_3x3=config["model"]["dnn_hidden_layers_3x3"],
        dnn_hidden_1x8=config["model"]["dnn_hidden_layers_1x8"],
        spatial_filter_size=config["model"]["spatial_filter_size"],
        dropout=config["training"]["dropout"],
        image_size=config["data"]["image_size"],
    ).to(device)

    model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    # Reuse SingleGPUTrainer's logic; it only needs a model + loaders + device.
    # We hot-swap the underlying model attribute for DDP-aware saving.
    trainer = SingleGPUTrainer(
        model=model.module,            # Wrap inner module for criterion init
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )
    trainer.model = model              # Replace with DDP wrapper

    # Only rank 0 writes checkpoints
    if rank != 0:
        trainer._save_checkpoint = lambda *a, **kw: None  # type: ignore
        trainer._save_history = lambda *a, **kw: None     # type: ignore

    try:
        trainer.train()
    finally:
        _ddp_cleanup()


def run_ddp_training(
    config: Dict[str, Any],
    dataset,
    train_indices: list[int],
    val_indices: list[int],
) -> None:
    """Spawn DDP workers (one per GPU) and run training."""
    import pickle
    import tempfile

    world_size = config["gpu"]["world_size"]

    # Pickle the dataset so worker processes can reload it (avoids re-discovery)
    tmp = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    pickle.dump(dataset, tmp)
    tmp.close()
    try:
        mp.spawn(
            _ddp_worker,
            args=(world_size, config, train_indices, val_indices, tmp.name),
            nprocs=world_size,
            join=True,
        )
    finally:
        Path(tmp.name).unlink(missing_ok=True)
