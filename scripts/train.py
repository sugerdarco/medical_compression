"""Main training entry point.

Usage:
    # Single 24GB GPU (default)
    python scripts/train.py --config configs/default.yaml

    # A6000 server, GPU 3 and 7 only
    python scripts/train.py --config configs/multi_gpu.yaml --gpu-mode multi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `src.*` imports when running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import MedicalImageDataset, split_dataset
from src.models.pipeline import CompressionPipeline
from src.training.trainer import SingleGPUTrainer
from src.utils.gpu_setup import describe_gpus, get_device, setup_gpus
from src.utils.io import load_config, save_config
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train medical image compression model")
    p.add_argument("--config", type=str, required=True,
                   help="Path to YAML config file")
    p.add_argument("--gpu-mode", choices=["single", "multi"], default=None,
                   help="GPU mode. single = one 24GB GPU (default); "
                        "multi = A6000 server using GPU 3 and 7 only. "
                        "Overrides config['gpu']['mode'] if given.")
    p.add_argument("--input-root", type=str, default=None,
                   help="Override data.input_root from config")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.gpu_mode is not None:
        cfg["gpu"]["mode"] = args.gpu_mode
    if args.input_root is not None:
        cfg["data"]["input_root"] = args.input_root

    # ---- IMPORTANT: configure GPUs *before* any CUDA call ----
    gpu_cfg = setup_gpus(
        mode=cfg["gpu"]["mode"],
        single_device_id=cfg["gpu"].get("single_device_id", 0),
        multi_device_ids=cfg["gpu"].get("multi_device_ids", [3, 7]),
        ddp_backend=cfg["gpu"].get("ddp_backend", "nccl"),
    )
    cfg["gpu"]["world_size"] = gpu_cfg.world_size
    cfg["gpu"]["use_ddp"] = gpu_cfg.use_ddp

    logger = get_logger("train")
    logger.info(f"GPU mode: {gpu_cfg.mode} | physical IDs: {gpu_cfg.physical_device_ids}")
    logger.info(describe_gpus())

    # Reproducibility
    seed = cfg["experiment"].get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ---- Build dataset ----
    dataset = MedicalImageDataset(
        input_root=cfg["data"]["input_root"],
        image_size=cfg["data"]["image_size"],
        supported_extensions=cfg["data"]["supported_extensions"],
    )
    logger.info(f"Discovered {len(dataset)} images across "
                f"{len(set(s.folder for s in dataset.samples))} folder(s)")

    train_idx, val_idx, test_idx = split_dataset(
        dataset,
        train=cfg["data"]["train_split"],
        val=cfg["data"]["val_split"],
        test=cfg["data"]["test_split"],
        seed=seed,
    )
    logger.info(f"Splits — train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    # Save the resolved config for reproducibility
    ckpt_dir = Path(cfg["experiment"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, ckpt_dir / "resolved_config.yaml")

    # ---- Build model + trainer ----
    if gpu_cfg.use_ddp:
        # Multi-GPU path — delegate to DDP trainer
        from src.training.ddp_trainer import run_ddp_training
        run_ddp_training(
            config=cfg,
            dataset=dataset,
            train_indices=train_idx,
            val_indices=val_idx,
        )
    else:
        # Single-GPU path
        device = get_device(local_rank=0)
        model = CompressionPipeline(
            wavelet=cfg["model"]["wavelet"],
            attention_heads=cfg["model"]["attention_heads"],
            embed_dim=cfg["model"]["embed_dim"],
            encoder_channels=cfg["model"]["encoder_channels"],
            latent_dim=cfg["model"]["latent_dim"],
            dnn_window=cfg["model"]["dnn_window"],
            dnn_hidden_3x3=cfg["model"]["dnn_hidden_layers_3x3"],
            dnn_hidden_1x8=cfg["model"]["dnn_hidden_layers_1x8"],
            spatial_filter_size=cfg["model"]["spatial_filter_size"],
            dropout=cfg["training"]["dropout"],
            image_size=cfg["data"]["image_size"],
        )

        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=cfg["training"]["batch_size"],
            shuffle=True,
            num_workers=cfg["data"]["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx),
            batch_size=cfg["training"]["batch_size"],
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
            pin_memory=True,
        )

        trainer = SingleGPUTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=cfg,
            device=device,
        )

        if args.resume:
            ckpt = torch.load(args.resume, map_location=device)
            trainer.model.load_state_dict(ckpt["model_state"])
            trainer.optimizer.load_state_dict(ckpt["optimizer_state"])
            logger.info(f"Resumed from {args.resume} (epoch {ckpt.get('epoch')})")

        trainer.train()


if __name__ == "__main__":
    main()
