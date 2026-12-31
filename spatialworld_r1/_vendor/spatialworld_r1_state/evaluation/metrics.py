"""Generation-side metrics (latent MSE, PSNR, SSIM) bucketed by time."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TIME_BUCKETS = {"early": (0, 53), "mid": (53, 106), "late": (106, 158)}
LATENT_BUCKETS = {"early": (0, 16), "mid": (16, 32), "late": (32, 47)}


def latent_mse(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.float().reshape(24, 47, 48, 84)
    target = target.float().reshape(24, 47, 48, 84)
    err = (pred - target).square().mean(dim=(0, 2, 3))
    out = {"latent_mse": float(err.mean())}
    for name, (a, b) in LATENT_BUCKETS.items():
        out[f"latent_mse_{name}"] = float(err[a:b].mean())
    return out


def _gaussian_window(size: int = 11, sigma: float = 1.5, device: str = "cpu") -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(3, 1, size, size).contiguous()


def ssim_frames(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-frame SSIM of ``[T,3,H,W]`` tensors in [0,1] (gaussian window, per channel)."""

    window = _gaussian_window(device=a.device)
    c1, c2 = 0.01**2, 0.03**2
    mu_a = F.conv2d(a, window, padding=5, groups=3)
    mu_b = F.conv2d(b, window, padding=5, groups=3)
    var_a = F.conv2d(a * a, window, padding=5, groups=3) - mu_a**2
    var_b = F.conv2d(b * b, window, padding=5, groups=3) - mu_b**2
    cov = F.conv2d(a * b, window, padding=5, groups=3) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return s.mean(dim=(1, 2, 3))


@torch.no_grad()
def frame_metrics(pred: np.ndarray, target: np.ndarray, *, stride: int = 3, device: str = "cuda") -> dict[str, float]:
    """PSNR/SSIM on every ``stride``-th frame (uint8 ``[T,H,W,3]``), at half resolution for SSIM."""

    idx = np.arange(0, pred.shape[0], stride)
    a = torch.from_numpy(pred[idx]).to(device).permute(0, 3, 1, 2).float() / 255.0
    b = torch.from_numpy(target[idx]).to(device).permute(0, 3, 1, 2).float() / 255.0
    mse = (a - b).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    psnr = 10 * torch.log10(1.0 / mse)
    small_a = F.interpolate(a, scale_factor=0.5, mode="area")
    small_b = F.interpolate(b, scale_factor=0.5, mode="area")
    ssim = ssim_frames(small_a, small_b)
    out = {"psnr": float(psnr.mean()), "ssim": float(ssim.mean())}
    frames = torch.from_numpy(idx)
    for name, (lo, hi) in TIME_BUCKETS.items():
        sel = (frames >= lo) & (frames < hi)
        if sel.any():
            out[f"psnr_{name}"] = float(psnr[sel.to(psnr.device)].mean())
            out[f"ssim_{name}"] = float(ssim[sel.to(ssim.device)].mean())
    return out
