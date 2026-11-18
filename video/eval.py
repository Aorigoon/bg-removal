"""Evaluation metrics for video logo removal.

- PSNR / SSIM: reconstruction quality of the cleaned frames.
- Mask IoU / F1: logo detection quality (mask thresholded at 0.5).
- Flicker (dtSSD-style): mean absolute frame-to-frame change of the
  output minus that of the clean clip — 0 means perfectly stable.
"""

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(torch.tensor(max_val) / torch.sqrt(torch.tensor(mse))).item()


def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3,
                     device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean SSIM over the batch (expects (B, C, H, W) in [0, 1])."""
    channels = pred.size(1)
    window = _gaussian_window(channels=channels, device=pred.device)
    mu1 = F.conv2d(pred, window, padding=5, groups=channels)
    mu2 = F.conv2d(target, window, padding=5, groups=channels)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, window, padding=5, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=5, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=5, groups=channels) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean().item()


def mask_iou_f1(pred: torch.Tensor, target: torch.Tensor, thresh: float = 0.5):
    """IoU and F1 for binary masks (any shape, values in [0, 1])."""
    p = (pred > thresh).float()
    t = (target > 0.5).float()
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum()
    iou = (inter / union.clamp(min=1)).item()
    f1 = (2 * inter / (p.sum() + t.sum()).clamp(min=1)).item()
    return iou, f1


def flicker(out: torch.Tensor, clean: torch.Tensor) -> float:
    """Temporal instability: excess frame-to-frame change vs the clean clip.

    Inputs are clips (B, T, C, H, W). Returns a non-negative float; lower
    is more stable.
    """
    if out.size(1) < 2:
        return 0.0
    d_out = (out[:, 1:] - out[:, :-1]).abs().mean().item()
    d_clean = (clean[:, 1:] - clean[:, :-1]).abs().mean().item()
    return max(0.0, d_out - d_clean)


def evaluate_clip(out: torch.Tensor, mask_pred: torch.Tensor,
                  clean: torch.Tensor, mask: torch.Tensor) -> dict:
    """Full metric dict for one batch of clips (B, T, C, H, W)."""
    b, t, c, h, w = out.shape
    out_f = out.reshape(b * t, c, h, w)
    clean_f = clean.reshape(b * t, c, h, w)
    iou, f1 = mask_iou_f1(mask_pred, mask)
    return {
        "psnr": psnr(out_f, clean_f),
        "ssim": ssim(out_f, clean_f),
        "mask_iou": iou,
        "mask_f1": f1,
        "flicker": flicker(out, clean),
    }
