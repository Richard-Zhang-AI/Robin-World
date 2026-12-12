"""Chain of Geometric Thought (CoGT, task U2v): interleaved visual-geometric sketchpad + linguistic reasoning.

CoGT bridges the two streams of the unified H3 model:
  1. Dense Geometric Sketchpad (L2 -> L3): the 33B DiT dense stream draws pixel-aligned Perspective Field
     (up-vector + latitude), Inverse Depth, and Surface Normal maps from Qwen3-VL Layer-50 conditioning,
     and fits an explicit camera estimate (roll, pitch, vFoV) + self-consistency residual from the field.
  2. Visual Map Token Injection (`CoGTMapMerger`): a zero-initialised patch merger (32x32 window per Qwen
     merged visual token) projects the 3 drawn/teacher geometric maps `(B, 9, H, W)` into Qwen3-VL's
     understanding visual tokens.
  3. Grounded Geometric Reasoning (`cogt` prompt + self-consistency verification): Qwen3-VL reasons over
     both the RGB visual cues and the explicit geometric sketchpad before emitting `<think>...</think><answer>...</answer>`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera_text import format_camera
from .maps import _field_error, image_field, world_up
from .teacher import image_normals


class CoGTMapMerger(nn.Module):
    """Project pixel-aligned geometric maps `(B, 3*M, H, W)` onto Qwen3-VL's merged view-token grid (zero at init).

    Each `16x16` vision-tower patch of each 3-channel map is average-pooled to a `(B, 2h, 2w, 3*M + F)` feature grid
    (raw map values + spatial gradients), normalized with `LayerNorm`, and merged per `2x2` window into one `D`-dim
    token via a two-layer MLP whose output linear `fc2` is initialized to zero.
    """

    def __init__(self, num_maps: int = 3, hidden: int = 5120, patch_size: int = 16, merge: int = 2) -> None:
        super().__init__()
        self.num_maps = int(num_maps)
        self.patch_size = int(patch_size)
        self.merge = int(merge)
        in_channels = self.num_maps * 9  # mean + std + dx/dy energy per map channel
        self.norm = nn.LayerNorm(in_channels)
        self.fc1 = nn.Linear(self.merge * self.merge * in_channels, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def _patch_stats(self, maps: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """`(B, 3*M, H, W)` -> `(B, rows, cols, 9*M)` patch statistics on the unmerged Qwen grid."""

        x = F.interpolate(maps.float(), size=(rows * self.patch_size, cols * self.patch_size), mode="bilinear", align_corners=False)
        dx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1))
        dy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
        grad = torch.sqrt(dx * dx + dy * dy + 1e-8)
        b, c, _, _ = x.shape
        p = self.patch_size
        patches = x.reshape(b, c, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows, cols, c, p * p)
        g_patches = grad.reshape(b, c, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows, cols, c, p * p)
        mean = patches.mean(-1)
        std = patches.std(-1, unbiased=False)
        g_mean = g_patches.mean(-1)
        return torch.cat((mean, std, g_mean), dim=-1)

    def forward(self, maps: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """`(B, 3*M, H, W)` on one Qwen grid `(B, 3)` -> `(B * (rows/2) * (cols/2), hidden)`."""

        if len({tuple(row) for row in grid.tolist()}) != 1:
            raise ValueError("CoGT map batch must share one image grid")
        _, rows, cols = (int(v) for v in grid[0].tolist())
        feats = self.norm(self._patch_stats(maps, rows, cols))
        b, r, c, ch = feats.shape
        m = self.merge
        windows = feats.reshape(b, r // m, m, c // m, m, ch).permute(0, 1, 3, 2, 4, 5)
        return self.fc2(F.gelu(self.fc1(windows.reshape(b * (r // m) * (c // m), m * m * ch))))


@torch.no_grad()
def field_fit_residual(camera_image: torch.Tensor, pred_camera_deg: torch.Tensor, stride: int = 8) -> torch.Tensor:
    """Per-image Perspective Field self-consistency error for `pred_camera_deg` `(B, 3)` on `camera_image` `(B, 3, H, W)`."""

    up, latitude = image_field(camera_image)
    height, width = latitude.shape[1:]
    up_s, lat_s = up[:, ::stride, ::stride].float(), latitude[:, ::stride, ::stride].float()
    params = torch.stack(
        (pred_camera_deg[:, 0].float(), pred_camera_deg[:, 1].float(), torch.log(pred_camera_deg[:, 2].float().clamp_min(1.0))),
        dim=-1,
    )
    return _field_error(params, up_s, lat_s, height, width, stride)


@torch.no_grad()
def normal_up_summary(normal_image: torch.Tensor, pred_camera_deg: torch.Tensor) -> dict[str, list[float]]:
    """Fraction of pixels whose predicted surface normal is nearly parallel (floors/ceilings) or orthogonal (walls) to world-up."""

    normals = image_normals(normal_image)  # (B, H, W, 3)
    up = world_up(pred_camera_deg[:, 0], pred_camera_deg[:, 1])[:, None, None, :]  # (B, 1, 1, 3)
    dot = (normals * up).sum(-1)
    horizontal = (dot.abs() > 0.80).float().mean((1, 2)).tolist()
    vertical = (dot.abs() < 0.25).float().mean((1, 2)).tolist()
    return {"horizontal_share": horizontal, "vertical_share": vertical}


def cogt_question(
    field_cam: Sequence[float],
    field_residual: float,
    *,
    horiz_share: float | None = None,
    vert_share: float | None = None,
) -> str:
    """User prompt for Grounded CoGT (`U2v`): supplies the explicit dense geometric readout as a prior sketchpad cue."""

    cue = f"Perspective-field sketchpad readout: {format_camera(*field_cam)} (field residual {field_residual:.4f}"
    if horiz_share is not None and vert_share is not None:
        cue += f", horizontal surfaces {100.0 * horiz_share:.0f}%, vertical walls {100.0 * vert_share:.0f}%"
    cue += ")."
    return (
        f"{cue} Estimate the roll, pitch and vertical field of view of the camera that took this picture. "
        "Cross-check the sketchpad against the horizon, vertical structures and perspective cues in the image, "
        "reason about the geometric cues first, then give the values in degrees."
    )


def cogt_fuse(
    direct_cam: Sequence[float] | None,
    cot_cam: Sequence[float] | None,
    field_cam: Sequence[float] | None,
    field_residual: float,
    *,
    cogt_cam: Sequence[float] | None = None,
) -> tuple[float, float, float] | None:
    """Self-consistency-weighted CoGT camera prediction combining linguistic CoGT/CoT, Direct, and Perspective Field."""

    candidates = [c for c in (cogt_cam, cot_cam, direct_cam, field_cam) if c is not None]
    if not candidates:
        return None
    base = list(cot_cam or direct_cam or cogt_cam or field_cam)  # type: ignore[arg-type]
    if direct_cam is not None and cot_cam is not None:
        # Roll and pitch benefit from linguistic CoT on tilted/native scenes; averaging Direct + CoT stabilizes quantization noise
        base[0] = 0.5 * direct_cam[0] + 0.5 * cot_cam[0]
        base[1] = 0.5 * direct_cam[1] + 0.5 * cot_cam[1]
        base[2] = 0.5 * direct_cam[2] + 0.5 * cot_cam[2]
    if cogt_cam is not None:
        # Blend in grounded CoGT prediction when consistent with base
        for i, tol in enumerate((4.0, 5.0, 8.0)):
            if abs(cogt_cam[i] - base[i]) <= tol:
                base[i] = 0.65 * base[i] + 0.35 * cogt_cam[i]
    if field_cam is not None and field_residual < 0.015:
        # High-confidence perspective field: blend roll & pitch where field up-vector / horizon is most reliable
        w_field = max(0.0, min(0.25, 0.25 * (0.015 - field_residual) / 0.015))
        if abs(field_cam[0] - base[0]) <= 5.0:
            base[0] = (1.0 - w_field) * base[0] + w_field * field_cam[0]
        if abs(field_cam[1] - base[1]) <= 6.0:
            base[1] = (1.0 - w_field) * base[1] + w_field * field_cam[1]
    return (float(base[0]), float(base[1]), float(base[2]))
