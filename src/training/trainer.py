"""Single-GPU trainer.

Used when --gpu-mode single. Implements the paper's training schedule:
Adam optimizer, MSE + perceptual + KL loss, early stopping, periodic eval.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..evaluation.metrics import compute_all
from ..models.pipeline import CompressionPipeline
from ..utils.logger import get_logger
from .losses import CompressionLoss


class SingleGPUTrainer:
    def __init__(
        self,
        model: CompressionPipeline,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.lr = train_cfg["learning_rate"]
        self.betas = tuple(train_cfg["adam_betas"])
        self.early_stop_patience = train_cfg["early_stopping_patience"]
        self.save_every = train_cfg["save_every_n_epochs"]
        self.val_every = train_cfg["validate_every_n_epochs"]
        self.log_every = train_cfg["log_every_n_steps"]

        loss_w = train_cfg["loss_weights"]
        self.criterion = CompressionLoss(
            mse_weight=loss_w["mse"],
            perceptual_weight=loss_w["perceptual"],
            kl_weight=loss_w["kl_divergence"],
        ).to(device)

        self.optimizer = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.lr, betas=self.betas,
        )

        ckpt_dir = Path(config["experiment"]["checkpoint_dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = ckpt_dir

        log_file = ckpt_dir / "train.log"
        self.logger = get_logger("trainer", log_file=str(log_file))

        # Apply Xavier init
        self._apply_init(train_cfg.get("weight_initialization", "xavier_normal"))

    def _apply_init(self, scheme: str) -> None:
        if scheme != "xavier_normal":
            return
        for m in self.model.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Linear)):
                torch.nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    # -------------------------------------------------------------- train loop

    def train(self) -> None:
        best_val = float("inf")
        epochs_without_improvement = 0
        history = []

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            val_loss, val_metrics = self._validate(epoch)

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **val_metrics,
            })
            self.logger.info(
                f"Epoch {epoch}/{self.epochs} | "
                f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
                f"PSNR={val_metrics.get('psnr_db', 0):.2f} | "
                f"SSIM={val_metrics.get('ssim', 0):.4f}"
            )

            improved = val_loss < best_val - 1e-6
            if improved:
                best_val = val_loss
                epochs_without_improvement = 0
                self._save_checkpoint("best.pt", epoch, val_loss)
            else:
                epochs_without_improvement += 1

            if epoch % self.save_every == 0:
                self._save_checkpoint(f"epoch_{epoch:03d}.pt", epoch, val_loss)

            if epochs_without_improvement >= self.early_stop_patience:
                self.logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {epochs_without_improvement} epochs)"
                )
                break

        self._save_history(history)
        self.logger.info(f"Best validation loss: {best_val:.5f}")

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        running = 0.0
        n = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False)
        for step, (x, _meta) in enumerate(pbar):
            x = x.to(self.device, non_blocking=True)
            out = self.model(x)
            losses = self.criterion(out["reconstruction"], x, out["kl"])
            loss = losses["total"]

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            bs = x.size(0)
            running += loss.item() * bs
            n += bs
            if step % self.log_every == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        return running / max(1, n)

    @torch.no_grad()
    def _validate(self, epoch: int) -> tuple[float, Dict[str, float]]:
        self.model.eval()
        running = 0.0
        n = 0
        agg_metrics: Dict[str, float] = {"psnr_db": 0.0, "ssim": 0.0, "mse": 0.0}
        for x, _meta in tqdm(self.val_loader, desc=f"Epoch {epoch} [val]", leave=False):
            x = x.to(self.device, non_blocking=True)
            out = self.model(x)
            losses = self.criterion(out["reconstruction"], x, out["kl"])
            bs = x.size(0)
            running += losses["total"].item() * bs
            n += bs
            # Per-image metrics, summed for averaging later
            for i in range(bs):
                m = compute_all(x[i], out["reconstruction"][i],
                                bpp=out["bpp"].item())
                agg_metrics["psnr_db"] += m["psnr_db"] if m["psnr_db"] != float("inf") else 100.0
                agg_metrics["ssim"] += m["ssim"]
                agg_metrics["mse"] += m["mse"]
        if n > 0:
            for k in agg_metrics:
                agg_metrics[k] /= n
        return running / max(1, n), agg_metrics

    # -------------------------------------------------------------- checkpoints

    def _save_checkpoint(self, name: str, epoch: int, val_loss: float) -> None:
        path = self.ckpt_dir / name
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "config": self.config,
        }, path)

    def _save_history(self, history: list) -> None:
        import json
        with open(self.ckpt_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
