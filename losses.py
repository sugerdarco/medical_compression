# losses.py — all loss components

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ── SSIM Loss ─────────────────────────────────────────────────────────

class SSIMLoss(nn.Module):
    """
    Directly optimizes SSIM during training.
    Paper only optimized MSE then reported SSIM — suboptimal.
    """

    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        kernel = self._gaussian_kernel(window_size, sigma)
        self.register_buffer('kernel', kernel)

    @staticmethod
    def _gaussian_kernel(size, sigma):
        coords = torch.arange(size).float() - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        kernel = g.unsqueeze(0) * g.unsqueeze(1)
        return kernel.unsqueeze(0).unsqueeze(0)

    def forward(self, pred, target):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        k = self.kernel.expand(pred.size(1), 1, -1, -1)

        mu_p  = F.conv2d(pred,   k, padding=self.window_size//2,
                         groups=pred.size(1))
        mu_t  = F.conv2d(target, k, padding=self.window_size//2,
                         groups=target.size(1))

        mu_pp = mu_p * mu_p
        mu_tt = mu_t * mu_t
        mu_pt = mu_p * mu_t

        sig_pp = F.conv2d(pred*pred,     k, padding=self.window_size//2,
                          groups=pred.size(1)) - mu_pp
        sig_tt = F.conv2d(target*target, k, padding=self.window_size//2,
                          groups=target.size(1)) - mu_tt
        sig_pt = F.conv2d(pred*target,   k, padding=self.window_size//2,
                          groups=pred.size(1)) - mu_pt

        ssim_map = ((2*mu_pt + C1) * (2*sig_pt + C2)) / \
                   ((mu_pp + mu_tt + C1) * (sig_pp + sig_tt + C2))

        return 1.0 - ssim_map.mean()   # loss = 1 - SSIM


# ── Edge-Aware Loss ────────────────────────────────────────────────────

class EdgeAwareLoss(nn.Module):
    """
    Computes Sobel edges of ground truth and penalizes
    edge errors more than flat-region errors (5× weight).
    Critical for preserving lesion boundaries.
    """

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
        ).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _edges(self, x):
        ex = F.conv2d(x, self.sobel_x, padding=1)
        ey = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(ex**2 + ey**2 + 1e-8)

    def forward(self, pred, target, pred_edge):
        gt_edge = self._edges(target)

        # Edge map reconstruction loss
        edge_loss = F.l1_loss(pred_edge, gt_edge)

        # Weighted pixel loss (edges weighted 5×)
        weight = 1.0 + 4.0 * gt_edge
        recon_loss = (F.mse_loss(pred, target, reduction='none')
                      * weight).mean()

        return recon_loss + 0.5 * edge_loss


# ── Perceptual Loss (lightweight VGG-free version) ────────────────────

class PerceptualLoss(nn.Module):
    """
    Feature-space similarity using a small conv network.
    Avoids VGG dependency — lighter and trains faster.
    """

    def __init__(self, in_ch=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        # Freeze after init — acts as a fixed feature extractor
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        return F.mse_loss(self.features(pred), self.features(target))


# ── Combined Loss ─────────────────────────────────────────────────────

class TotalLoss(nn.Module):
    """
    Weighted combination of all loss components.
    Weights defined in config.py.
    """

    def __init__(self):
        super().__init__()
        self.ssim       = SSIMLoss()
        self.edge       = EdgeAwareLoss()
        self.perceptual = PerceptualLoss()

    def forward(self, pred, target, pred_edge, vq_loss, epoch):
        # Pixel-level fidelity (L1 better than MSE for edges)
        l1   = F.l1_loss(pred, target)

        # Structural similarity (directly optimize eval metric)
        ssim = self.ssim(pred, target)

        # Feature-space similarity
        perc = self.perceptual(pred, target)

        # Edge preservation
        edge = self.edge(pred, target, pred_edge)

        # KL / VQ annealing — ramp up gradually
        vq_weight = min(1.0, epoch / max(1, config.KL_ANNEAL_EPOCHS))

        total = (config.W_L1         * l1
               + config.W_SSIM       * ssim
               + config.W_PERCEPTUAL * perc
               + config.W_EDGE       * edge
               + config.W_VQ         * vq_weight * vq_loss)

        return total, {
            'l1': l1.item(), 'ssim': ssim.item(),
            'perceptual': perc.item(), 'edge': edge.item(),
            'vq': vq_loss.item()
        }
