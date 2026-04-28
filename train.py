# train.py — full training loop with CPU-GPU parallelism

import os
import torch
import torch.nn as nn

import config
from dataset import get_loaders
from model   import MedicalCompressor
from losses  import TotalLoss
from utils   import AsyncMetrics, Logger, save_checkpoint, gpu_memory_str


def train():

    # ── Device ────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*55}")
    print(f"  Medical Image Compression — Training")
    print(f"  Device : {device}")
    print(f"  VRAM   : {gpu_memory_str()}")
    print(f"  Workers: {config.NUM_WORKERS} CPU cores")
    print(f"{'='*55}\n")

    # ── Data ──────────────────────────────────────────────────────────
    train_loader, val_loader, _ = get_loaders()

    # ── Model ─────────────────────────────────────────────────────────
    model = MedicalCompressor().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Parameters: {n_params:,}\n")

    # ── Optimizer & Scheduler ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2, eta_min=1e-6
    )
    criterion = TotalLoss().to(device)

    # Mixed precision scaler (FP16 on GPU)
    scaler = torch.cuda.amp.GradScaler(enabled=config.MIXED_PRECISION
                                        and device.type == 'cuda')

    # ── Helpers ───────────────────────────────────────────────────────
    logger       = Logger(config.LOG_DIR)
    async_metrics = AsyncMetrics(workers=4)

    best_psnr    = 0.0
    patience_cnt = 0

    # ── Training Loop ─────────────────────────────────────────────────
    for epoch in range(1, config.MAX_EPOCHS + 1):

        # ── Train ────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            # non_blocking=True: CPU→GPU transfer overlaps with GPU compute
            x = batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                    enabled=config.MIXED_PRECISION and device.type == 'cuda'):
                recon, edge, vq_loss, perplexity = model(x)
                loss, loss_parts = criterion(
                    recon, x, edge, vq_loss, epoch
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

            # Submit metric computation to CPU thread pool
            # Runs in background — zero GPU stall
            if batch_idx % config.LOG_EVERY == 0:
                async_metrics.submit(recon, x)

        scheduler.step()

        avg_train_loss = train_loss / len(train_loader)
        train_metrics  = async_metrics.collect()

        # ── Validate ─────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                x = batch.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(
                        enabled=config.MIXED_PRECISION and device.type == 'cuda'):
                    recon, edge, vq_loss, _ = model(x)
                    loss, _ = criterion(recon, x, edge, vq_loss, epoch)
                val_loss += loss.item()
                async_metrics.submit(recon, x)

        avg_val_loss  = val_loss / len(val_loader)
        val_metrics   = async_metrics.collect()

        # ── Log ──────────────────────────────────────────────────────
        logger.log(epoch, 'train', train_metrics, avg_train_loss)
        logger.log(epoch, 'val',   val_metrics,   avg_val_loss)
        print(f"  VRAM usage: {gpu_memory_str()}")

        # ── Checkpoint ───────────────────────────────────────────────
        if epoch % config.SAVE_EVERY == 0:
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(config.CHECKPOINT_DIR,
                             f'epoch_{epoch:03d}.pt')
            )

        # ── Save best ────────────────────────────────────────────────
        if val_metrics['psnr'] > best_psnr:
            best_psnr = val_metrics['psnr']
            patience_cnt = 0
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(config.CHECKPOINT_DIR, 'best.pt')
            )
            print(f"  ✓ New best PSNR: {best_psnr:.2f} dB  "
                  f"(saved to checkpoints/best.pt)")
        else:
            patience_cnt += 1
            if patience_cnt >= config.PATIENCE:
                print(f"\n[Early Stop] No improvement for "
                      f"{config.PATIENCE} epochs.")
                break

        print()

    async_metrics.close()
    print(f"\nTraining complete. Best PSNR: {best_psnr:.2f} dB")
    print(f"Best model saved to: {config.CHECKPOINT_DIR}/best.pt\n")


if __name__ == "__main__":
    train()
