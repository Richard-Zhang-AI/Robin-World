"""Geometry inference routines for SpatialWorld-R1:
1. Stage-I 1-NFE E2E high-resolution (640x864) Metric Depth, Surface Normals (DSINE), and 3D Point Maps (`dense_e2e_640`).
2. Stage-C 20-step Flow-Matching Multi-Frame (T=8) Geometry & Perspective Field (`dense_flow20_video`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import SpatialWorldR1GeometryBackbone

H_HR, W_HR = 640, 864
Z_MIN = 0.4
Z_SPAN = 5.8


def linear_y_to_z(y_3hw: torch.Tensor) -> torch.Tensor:
    """Decode Stage-I linear metric depth encoding: [0.4m, 6.2m] <-> [0.9, 0.1]."""
    y = y_3hw.float().mean(dim=0)
    return (Z_MIN + Z_SPAN * (0.9 - y) / 0.8).clamp(min=0.15, max=12.0)


def decode_dsine_normal(n_3hw: torch.Tensor, is_flip: bool = False) -> torch.Tensor:
    """Decode 3-channel VAE output to unit DSINE normal (H, W, 3)."""
    sign_t = torch.tensor([-1.0, 1.0, 1.0], device=n_3hw.device)
    n_hw3 = F.normalize(((n_3hw.float() - 0.5) / 0.4).permute(1, 2, 0), dim=-1, eps=1e-6) * sign_t
    if is_flip:
        n_hw3[..., 0] = -n_hw3[..., 0]
    return n_hw3


def intrinsics_from_vfov(vfov_deg: float, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Normalized pinhole intrinsics (3, 3) from vertical FoV in degrees."""
    fy = 0.5 / float(np.tan(np.deg2rad(vfov_deg) / 2.0))
    fx = fy * (h / w)
    return torch.tensor([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)


def crop_box(h: int, w: int, scale: float) -> tuple[int, int, int, int]:
    ch, cw = int(round(h * scale)), int(round(w * scale))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return y0, y0 + ch, x0, x0 + cw


def align_crop_z_to_full(
    z_crop_hw: torch.Tensor,
    z_full_hw: torch.Tensor,
    box: tuple[int, int, int, int],
    weight: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unsupervised 1/z^2-weighted affine alignment of zoomed metric depth onto full-image depth (16px feathering)."""
    y0, y1, x0, x1 = box
    ch, cw = y1 - y0, x1 - x0
    zc = F.interpolate(z_crop_hw[None, None].float(), size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
    zf = z_full_hw.float()[y0:y1, x0:x1]
    x = zc[4:-4, 4:-4].reshape(-1).double()
    y = zf[4:-4, 4:-4].reshape(-1).double()
    w = 1.0 / (y * y).clamp_min(0.1)
    ws = w.sum()
    wx, wy_m = (w * x).sum() / ws, (w * y).sum() / ws
    a = ((w * (x - wx) * (y - wy_m)).sum() / (w * (x - wx) ** 2).sum().clamp_min(1e-12)).clamp(0.5, 2.0)
    b = wy_m - a * wx
    zc_aligned = (a * zc.double() + b).float().clamp(min=0.15, max=12.0)

    wy = torch.ones(ch, device=zc.device)
    wx2 = torch.ones(cw, device=zc.device)
    ramp = torch.linspace(0.0, 1.0, 16, device=zc.device)
    wy[:16] = ramp
    wy[-16:] = ramp.flip(0)
    wx2[:16] = ramp
    wx2[-16:] = ramp.flip(0)
    w2d = (wy[:, None] * wx2[None, :]) * weight
    out = torch.zeros_like(z_full_hw.float())
    wfull = torch.zeros_like(out)
    out[y0:y1, x0:x1] = zc_aligned * w2d
    wfull[y0:y1, x0:x1] = w2d
    return out, wfull


def place_crop_normal(
    n_crop_hw3: torch.Tensor,
    box: tuple[int, int, int, int],
    *,
    full_h: int = 480,
    full_w: int = 640,
    weight: float = 0.80,
) -> torch.Tensor:
    y0, y1, x0, x1 = box
    ch, cw = y1 - y0, x1 - x0
    nc = F.normalize(
        F.interpolate(n_crop_hw3.permute(2, 0, 1)[None].float(), size=(ch, cw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0),
        dim=-1,
        eps=1e-6,
    )
    wy = torch.ones(ch, device=nc.device)
    wx = torch.ones(cw, device=nc.device)
    ramp = torch.linspace(0.0, 1.0, 16, device=nc.device)
    wy[:16] = ramp
    wy[-16:] = ramp.flip(0)
    wx[:16] = ramp
    wx[-16:] = ramp.flip(0)
    w2d = (wy[:, None] * wx[None, :]) * weight
    out = torch.zeros((full_h, full_w, 3), dtype=torch.float32, device=nc.device)
    out[y0:y1, x0:x1] = nc * w2d[..., None]
    return out


@dataclass
class GeometryOutput:
    depth_m: torch.Tensor        # (H_out, W_out) metric depth in meters
    normal_dsine: torch.Tensor   # (H_out, W_out, 3) unit DSINE normals
    points_3d: torch.Tensor | None = None  # (H_out, W_out, 3) uncalibrated 3D point map if vfov_deg provided


@torch.no_grad()
def predict_1nfe_640(
    backbone: SpatialWorldR1GeometryBackbone,
    im_hr_u8: torch.Tensor,
    hidden: torch.Tensor,
    tags: torch.Tensor,
    *,
    is_flip: bool = False,
    out_size: tuple[int, int] = (480, 640),
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-view 1-NFE Stage-I prediction at 640x864 resized cleanly to `out_size`."""
    from spatialworld_r1_state.understanding.dense import patchify, unpatchify

    if backbone.active_slot != "dense_e2e_640":
        backbone.switch_slot("dense_e2e_640")
    model = backbone.dense
    device = backbone.device
    ids_dn = model.map_ids(["depth", "normal"])

    inp = torch.flip(im_hr_u8, dims=[2]) if is_flip else im_hr_u8
    kf = model.encode(inp[None].to(device=device, dtype=torch.float32).div(255.0), seed=42)
    lh, lw = kf.shape[-2], kf.shape[-1]
    rows = patchify(kf.float().to(device))
    gs = torch.Generator(device=device).manual_seed(seed)
    anc = torch.randn(rows.shape, device=device, generator=gs, dtype=torch.float32)
    st = torch.randn((1, 2, rows.shape[1], rows.shape[2]), device=device, generator=gs, dtype=torch.float32)
    ctx = model.context(hidden[None].to(device), tags.to(device), kf, 0.0, noise=anc)
    clean = st + model.velocity(ctx, ids_dn, st).float()
    y_out = model.decode(unpatchify(clean[:, 0], lh, lw))[0]
    n_out = model.decode(unpatchify(clean[:, 1], lh, lw))[0]
    if is_flip:
        y_out = torch.flip(y_out, dims=[2])
        n_out = torch.flip(n_out, dims=[2])

    z_hr = linear_y_to_z(y_out)
    z_out = F.interpolate(z_hr[None, None], size=out_size, mode="bilinear", align_corners=False)[0, 0]
    n_hr = decode_dsine_normal(n_out, is_flip=is_flip)
    n_out_hw3 = F.normalize(
        F.interpolate(n_hr.permute(2, 0, 1)[None], size=out_size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0),
        dim=-1,
        eps=1e-6,
    )
    return z_out, n_out_hw3


@torch.no_grad()
def predict_geometry_ms4(
    backbone: SpatialWorldR1GeometryBackbone,
    im_480_u8: torch.Tensor,
    prefixes: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    vfov_deg: float | None = None,
    mode: str = "flip2",
) -> GeometryOutput:
    """Run Stage-I E2E single-image geometry (`base1`, `flip2` [default], or `ms4` = 4 NFE).

    `prefixes` keys:
      - `"orig"`: (hidden, tags) for 640x864 full image
      - `"flip"`: (hidden, tags) for horizontally flipped 640x864 full image (required for flip2/ms4)
      - `"crop092"`: (hidden, tags) for 0.92x center crop resized to 640x864 (required for ms4)
      - `"crop092_flip"`: (hidden, tags) for flipped 0.92x center crop (required for ms4)
    """
    im_hr = F.interpolate(im_480_u8[None].float(), size=(H_HR, W_HR), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
    z0, n0 = predict_1nfe_640(backbone, im_hr, *prefixes["orig"], is_flip=False)
    if mode == "base1":
        z_pred, n_pred = z0, n0
    else:
        zf, nf = predict_1nfe_640(backbone, im_hr, *prefixes["flip"], is_flip=True)
        z_flip2 = 0.5 * (z0 + zf)
        n_flip2 = F.normalize(n0 + nf, dim=-1, eps=1e-6)
        if mode == "flip2":
            z_pred, n_pred = z_flip2, n_flip2
        elif mode == "ms4":
            box = crop_box(480, 640, 0.92)
            y0, y1, x0, x1 = box
            imc = F.interpolate(im_480_u8[:, y0:y1, x0:x1][None].float(), size=(H_HR, W_HR), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
            zc0, nc0 = predict_1nfe_640(backbone, imc, *prefixes["crop092"], is_flip=False)
            zcf, ncf = predict_1nfe_640(backbone, imc, *prefixes["crop092_flip"], is_flip=True)
            z_add, w_add = align_crop_z_to_full(0.5 * (zc0 + zcf), z_flip2, box, weight=0.80)
            z_pred = (z_flip2 + z_add) / (1.0 + w_add)
            n_acc = n_flip2 + place_crop_normal(F.normalize(nc0 + ncf, dim=-1, eps=1e-6), box, weight=0.80)
            n_pred = F.normalize(n_acc, dim=-1, eps=1e-6)
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'base1', 'flip2', or 'ms4'")

    pts = None
    if vfov_deg is not None:
        Kp = intrinsics_from_vfov(float(vfov_deg), 480, 640, backbone.device)
        try:
            import utils3d_moge as utils3d

            pts = utils3d.pt.depth_map_to_point_map(z_pred, intrinsics=Kp)
        except ImportError:
            h, w = z_pred.shape
            u = (torch.arange(w, device=z_pred.device, dtype=torch.float32) + 0.5) / float(w)
            v = (torch.arange(h, device=z_pred.device, dtype=torch.float32) + 0.5) / float(h)
            vv, uu = torch.meshgrid(v, u, indexing="ij")
            x = (uu - Kp[0, 2]) / Kp[0, 0] * z_pred.float()
            y = (vv - Kp[1, 2]) / Kp[1, 1] * z_pred.float()
            pts = torch.stack([x, y, z_pred.float()], dim=-1)
    return GeometryOutput(depth_m=z_pred, normal_dsine=n_pred, points_3d=pts)


@torch.no_grad()
def predict_geometry_flow20(
    backbone: SpatialWorldR1GeometryBackbone,
    frames_f32: torch.Tensor,
    text: torch.Tensor,
    text_tags: torch.Tensor,
    *,
    map_names: Sequence[str] = ("camera", "depth", "normal"),
    steps: int = 10,
    shift: float = 3.0,
    seed: int = 0,
) -> torch.Tensor:
    """Run Stage-C Flow-Matching multi-frame (`T=8`) prediction via `dense_flow20_video` (default `steps=10`)."""
    if backbone.active_slot != "dense_flow20_video":
        backbone.switch_slot("dense_flow20_video")
    model = backbone.dense
    map_ids = model.map_ids(list(map_names))
    kf = model.encode(frames_f32.to(backbone.device), seed=42)
    latents = model.sample(text, text_tags, kf, map_ids, steps=steps, shift=shift, seed=seed)
    return model.decode_batch(latents)
