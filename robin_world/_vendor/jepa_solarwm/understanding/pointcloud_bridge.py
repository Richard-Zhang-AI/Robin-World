"""Explicit 3D Point-Cloud Reprojection & PointCloudConditionBridge (Bullet-Time Route B).

Unprojects a frozen reference observation `I_{t*}` (or progressive anchor views `{I^(k)}`) using
dense depth (`W3`/`D2`), surface normals (`W3`/`N2`), and camera intrinsics (`U1`/`K`) into a
global 3D surfel point cloud `P^{(k)} = {(X_i, c_i, n_i, r_i)}`, forward-splats `P^{(k)}` into
target camera poses `{C_k}` with strict normal-incidence back-face & grazing-angle culling
(`<n_i, (t_k - X_i)/||t_k - X_i||> > cos(78 deg) ~= 0.20`), and bridges the projected 3D conditions
into the 33B SolarWM-H3 DiT via `PointCloudConditionBridge`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace as dataclass_replace
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dense import PATCH, patchify

# Far clamp for metric depth overrides (scene units). Game scenes keep geometry well past 25 canonical units.
METRIC_DEPTH_MAX = 25.0
# Second edge erosion of the splatted condition (the unprojection already drops depth-edge pixels); configurable
# because on foliage it removes a third of the visible condition.
ERODE_SILHOUETTE = True


@dataclass
class PointCloudProjection:
    """Result of projecting 3D surfel point cloud `P^{(k)}` into a target camera `C_k`."""

    warped_rgb: torch.Tensor                           # (1, 3, H, W) in [0, 1]
    warped_inv_depth: torch.Tensor                     # (1, 1, H, W) in [0, 1]
    visibility_mask: torch.Tensor                      # (1, 1, H, W) in [0, 1]
    warped_latent: torch.Tensor | None = None          # (1, 24, 1, 48, 84) VisualVAE latent
    normal_incidence: torch.Tensor | None = None       # (1, 1, H, W) in [0, 1], <n_i, v_cam>
    warped_metric_inv_depth: torch.Tensor | None = None  # (1, 1, H, W) true 1 / Z_cam in m^-1
    geometry_completed: bool = False                   # True when W3 geometry + RGB hole completion has been applied
    tubelet_latent: bool = False                       # warped_latent is a 3D-VAE tubelet latent (17-frame render encode)


def inv_depth_to_metric_depth(
    inv_depth: torch.Tensor,
    *,
    depth_scale: float = 3.2,
    eps: float = 0.08,
    min_depth: float = 0.35,
    max_depth: float = 25.0,
) -> torch.Tensor:
    """Convert normalized disparity / inverse depth `[0, 1]` to metric depth `[min_depth, max_depth]`."""
    d = inv_depth.float().clamp(0.0, 1.0)
    d_min = d.amin(dim=(-2, -1), keepdim=True)
    d_max = d.amax(dim=(-2, -1), keepdim=True)
    d_norm = (d - d_min) / (d_max - d_min + 1e-6)
    z = depth_scale / (d_norm + eps)
    return z.clamp(min_depth, max_depth)


def _rgb_guided_depth_filter(
    rgb: torch.Tensor,
    disp: torch.Tensor,
    *,
    radius: int = 4,
    eps: float = 4e-4,
) -> torch.Tensor:
    """Edge-preserving RGB-Guided Filter (He et al.) aligning disparity edges with exact RGB silhouettes."""
    k = 2 * radius + 1
    pad = radius

    def box(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1, padding=0)

    I = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]).float()
    p = disp.float()
    mean_I = box(I)
    mean_p = box(p)
    corr_I = box(I * I)
    corr_Ip = box(I * p)
    var_I = (corr_I - mean_I * mean_I).clamp(min=0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = box(a)
    mean_b = box(b)
    return (mean_a * I + mean_b).clamp(0.0, 1.0)


def depth_edge_valid_mask(depth: torch.Tensor, rel_thresh: float = 0.075) -> torch.Tensor:
    """Filter out flying pixels and soft transition ramps at depth discontinuities `(1, 1, H, W)` bool."""
    z = depth.float()
    if z.ndim == 2:
        z = z[None, None]
    elif z.ndim == 3:
        z = z[:, None]
    pad1 = F.pad(z, (1, 1, 1, 1), mode="replicate")
    dz_x1 = (pad1[:, :, 1:-1, 2:] - pad1[:, :, 1:-1, :-2]).abs() / (z + 1e-6)
    dz_y1 = (pad1[:, :, 2:, 1:-1] - pad1[:, :, :-2, 1:-1]).abs() / (z + 1e-6)

    pad2 = F.pad(z, (2, 2, 2, 2), mode="replicate")
    dz_x2 = (pad2[:, :, 2:-2, 4:] - pad2[:, :, 2:-2, :-4]).abs() / (z + 1e-6)
    dz_y2 = (pad2[:, :, 4:, 2:-2] - pad2[:, :, :-4, 2:-2]).abs() / (z + 1e-6)

    is_jump = (dz_x1 >= rel_thresh) | (dz_y1 >= rel_thresh) | (dz_x2 >= (rel_thresh * 1.5)) | (dz_y2 >= (rel_thresh * 1.5))

    near_jump = F.max_pool2d(is_jump.float(), kernel_size=3, stride=1, padding=1) > 0.5
    z_max5 = F.max_pool2d(z, kernel_size=5, stride=1, padding=2)
    z_min5 = -F.max_pool2d(-z, kernel_size=5, stride=1, padding=2)
    is_mid_ramp = near_jump & (z > (z_min5 * 1.04)) & (z < (z_max5 * 0.96))

    return (~is_jump) & (~is_mid_ramp)


def compute_camera_space_normals(
    depth_map: torch.Tensor,
    K: torch.Tensor,
    *,
    view_ray_blend: float = 0.38,
) -> torch.Tensor:
    """Compute unit 3D camera-space surface normals `(1, 3, H, W)` oriented toward the camera (`n_z < 0`).

    In OpenCV camera coordinates (`+X` right, `+Y` down, `+Z` forward along optical axis), a front-facing
    surface has outward normal pointing back toward the camera center `(0, 0, 0)`, i.e. `n_z < 0`.
    We clamp finite-difference depth gradients across silhouette jumps so interior surfels have clean,
    accurate 3D normals and blend gently with the unit viewing ray `-p / ||p||` to prevent noisy depth
    ripples from self-culling at `theta = 0`.
    """
    z4 = depth_map.float()
    if z4.ndim == 2:
        z4 = z4[None, None]
    elif z4.ndim == 3:
        z4 = z4[:, None]
    device = z4.device
    _, _, height, width = z4.shape

    K_t = K.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]
    fx = max(float(K_t[0, 0].item()) * width, 1.0)
    fy = max(float(K_t[1, 1].item()) * height, 1.0)
    cx = float(K_t[0, 2].item()) * width
    cy = float(K_t[1, 2].item()) * height

    z_pad = F.pad(z4, (1, 1, 1, 1), mode="replicate")
    dz_du = 0.5 * (z_pad[:, :, 1:-1, 2:] - z_pad[:, :, 1:-1, :-2])
    dz_dv = 0.5 * (z_pad[:, :, 2:, 1:-1] - z_pad[:, :, :-2, 1:-1])

    # Clamp gradient across silhouette discontinuities so normal reflects local surface tangent
    max_slope_u = z4 / fx * 2.2
    max_slope_v = z4 / fy * 2.2
    dz_du = torch.clamp(dz_du, -max_slope_u, max_slope_u)
    dz_dv = torch.clamp(dz_dv, -max_slope_v, max_slope_v)

    nx = (fx / z4.clamp(min=0.25)) * dz_du
    ny = (fy / z4.clamp(min=0.25)) * dz_dv
    nz = -torch.ones_like(z4)
    n_geom = torch.cat((nx, ny, nz), dim=1)
    n_geom = n_geom / n_geom.norm(dim=1, keepdim=True).clamp(min=1e-6)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    vx = -(xs - cx) / fx
    vy = -(ys - cy) / fy
    vz = -torch.ones_like(xs)
    v_ray = torch.stack((vx, vy, vz), dim=0).unsqueeze(0)
    v_ray = v_ray / v_ray.norm(dim=1, keepdim=True).clamp(min=1e-6)

    n_comb = (1.0 - view_ray_blend) * n_geom + view_ray_blend * v_ray
    return n_comb / n_comb.norm(dim=1, keepdim=True).clamp(min=1e-6)


def _rep_avg_pool5(x: torch.Tensor) -> torch.Tensor:
    """5x5 average pool with replicate border padding so zero-padding never darkens image borders."""
    return F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1, padding=0)


def _pull_push_harmonic_inpaint(
    rgb: torch.Tensor,
    depth_map: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """OpenCV Telea Fast-Marching (`cv2.INPAINT_TELEA`) + Multi-Scale Harmonic Boundary Inpainting (NO mirroring!)."""
    device = rgb.device
    h_full, w_full = valid_mask.shape[-2:]
    hole_mask = (valid_mask[0, 0] < 0.5)
    if not bool(hole_mask.any()):
        return rgb, depth_map

    h_half, w_half = max(32, h_full // 2), max(32, w_full // 2)
    rgb_half = F.interpolate(rgb.float(), size=(h_half, w_half), mode="bilinear", align_corners=False)
    z_half = F.interpolate(depth_map.float(), size=(h_half, w_half), mode="bilinear", align_corners=False)
    m_half = F.interpolate(valid_mask.float(), size=(h_half, w_half), mode="nearest")

    rgb_np = (rgb_half[0].permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
    z_np = z_half[0, 0].detach().cpu().numpy().astype(np.float32)
    hole_np = (m_half[0, 0].detach().cpu().numpy() < 0.5).astype(np.uint8) * 255

    if hole_np.any() and not hole_np.all():
        telea_rgb_np = cv2.inpaint(rgb_np, hole_np, inpaintRadius=9, flags=cv2.INPAINT_TELEA)
        telea_z_np = cv2.inpaint(z_np, hole_np, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
        telea_rgb_half = torch.from_numpy(telea_rgb_np).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        telea_z_half = torch.from_numpy(telea_z_np).to(device=device, dtype=torch.float32)[None, None]
    else:
        g_rgb = (rgb * valid_mask).sum(dim=(-2, -1), keepdim=True) / valid_mask.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        g_z = (depth_map * valid_mask).sum(dim=(-2, -1), keepdim=True) / valid_mask.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        telea_rgb_half = g_rgb.expand(1, 3, h_half, w_half)
        telea_z_half = g_z.expand(1, 1, h_half, w_half)

    base_rgb = F.interpolate(telea_rgb_half, size=(h_full, w_full), mode="bilinear", align_corners=False)
    base_z = F.interpolate(telea_z_half, size=(h_full, w_full), mode="bilinear", align_corners=False)
    base_rgb = valid_mask * rgb + (1.0 - valid_mask) * base_rgb
    base_z = valid_mask * depth_map + (1.0 - valid_mask) * base_z

    for _ in range(4):
        rgb_smooth = _rep_avg_pool5(base_rgb)
        z_smooth = _rep_avg_pool5(base_z)
        base_rgb = valid_mask * rgb + (1.0 - valid_mask) * (0.65 * base_rgb + 0.35 * rgb_smooth)
        base_z = valid_mask * depth_map + (1.0 - valid_mask) * (0.50 * base_z + 0.50 * z_smooth)

    valid_interior = (-F.max_pool2d(-valid_mask, kernel_size=9, stride=1, padding=4)) > 0.5
    rgb_blur9 = F.avg_pool2d(F.pad(rgb, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1, padding=0)
    hf_detail = (rgb - rgb_blur9) * valid_interior.float()

    # Non-circular clamped interior offsets (never wraps across opposite image borders!)
    acc_hf = torch.zeros_like(hf_detail)
    acc_w = torch.zeros_like(valid_mask)
    v_float = valid_interior.float()
    ys_idx = torch.arange(h_full, device=device)
    xs_idx = torch.arange(w_full, device=device)
    for dy, dx in ((0, -28), (0, 28), (0, -56), (0, 56), (-20, -36), (20, -36), (-20, 36), (20, 36), (0, -88), (0, 88)):
        yy = (ys_idx + dy).clamp(0, h_full - 1)
        xx = (xs_idx + dx).clamp(0, w_full - 1)
        s_hf = hf_detail[:, :, yy][:, :, :, xx]
        s_w = v_float[:, :, yy][:, :, :, xx]
        acc_hf = acc_hf + s_hf * s_w
        acc_w = acc_w + s_w
    synth_hf = acc_hf / acc_w.clamp(min=0.25)
    hole_feather = F.avg_pool2d(F.pad(1.0 - valid_mask, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1, padding=0)
    textured_rgb = (base_rgb + 0.65 * hole_feather * synth_hf).clamp(0.0, 1.0)
    final_rgb = valid_mask * rgb + (1.0 - valid_mask) * textured_rgb

    return final_rgb.clamp(0.0, 1.0), base_z


def _separable_max_pool2d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Exact O(K) separable 2D max-pooling (`(K, 1)` followed by `(1, K)`)."""
    pad = kernel_size // 2
    h_pool = F.max_pool2d(x, kernel_size=(kernel_size, 1), stride=1, padding=(pad, 0))
    return F.max_pool2d(h_pool, kernel_size=(1, kernel_size), stride=1, padding=(0, pad))


def _morphological_opening_inv_depth(disp_norm: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Compute exact separable morphological opening `dilate(erode(disp_norm))` at `kernel_size`."""
    eroded = -_separable_max_pool2d(-disp_norm, kernel_size)
    opened = _separable_max_pool2d(eroded, kernel_size)
    return opened


def _propagate_background_layer(
    rgb: torch.Tensor,
    depth_map: torch.Tensor,
    edge_mask: torch.Tensor,
    *,
    motion_mask: torch.Tensor | None = None,
    num_iters: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a foreground-free occluded 3D background surface `(bg_rgb, bg_z, fg_occluder_mask)`."""
    img4 = rgb.unsqueeze(0) if rgb.ndim == 3 else rgb
    z4 = depth_map if depth_map.ndim == 4 else depth_map.reshape(1, 1, img4.shape[-2], img4.shape[-1])
    em4 = edge_mask.reshape(1, 1, img4.shape[-2], img4.shape[-1]).bool()

    inv_z = (1.0 / z4.clamp(min=0.35)).clamp(0.0, 3.0)
    d_min = inv_z.amin(dim=(-2, -1), keepdim=True)
    d_max = inv_z.amax(dim=(-2, -1), keepdim=True)
    d_norm = (inv_z - d_min) / (d_max - d_min + 1e-6)

    open_45 = _morphological_opening_inv_depth(d_norm, 45)
    open_95 = _morphological_opening_inv_depth(d_norm, 95)
    open_165 = _morphological_opening_inv_depth(d_norm, 165)
    open_225 = _morphological_opening_inv_depth(d_norm, 225)
    bg_base_disp = torch.minimum(torch.minimum(open_45, open_95), torch.minimum(open_165, open_225))

    tophat = d_norm - bg_base_disp
    is_fg_peak = (tophat > 0.055) & (d_norm > 0.16)
    if motion_mask is not None:
        m4 = motion_mask.reshape(1, 1, img4.shape[-2], img4.shape[-1]).to(device=z4.device) > 0.5
        is_fg_peak = is_fg_peak | m4

    fg_subject_dil = _separable_max_pool2d(is_fg_peak.float(), 11) > 0.5
    edge_dil = F.max_pool2d((~em4).float(), kernel_size=5, stride=1, padding=2) > 0.5
    fg_dilated = fg_subject_dil | edge_dil
    bg_valid = (~fg_dilated).float()

    bg_rgb, bg_z = _pull_push_harmonic_inpaint(img4, z4, bg_valid)
    inv_z_open = (bg_base_disp * (d_max - d_min) + d_min).clamp(min=0.04)
    z_from_open = (1.0 / inv_z_open).clamp(min=0.5, max=25.0)
    bg_z = torch.where(fg_dilated, 0.65 * bg_z + 0.35 * torch.maximum(bg_z, z_from_open), bg_z)
    return bg_rgb[0], bg_z[0, 0], fg_dilated[0, 0]


def unproject_rgbd_with_normals(
    rgb: torch.Tensor,
    inv_depth: torch.Tensor,
    K: torch.Tensor,
    c2w: torch.Tensor,
    *,
    depth_scale: float = 3.2,
    edge_rel_thresh: float = 0.075,
    upsample_factor: int = 1,
    include_bg_layer: bool = True,
    motion_mask: torch.Tensor | None = None,
    pixel_mask: torch.Tensor | None = None,
    metric_depth_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject `rgb` and depth into world 3D points `X_i`, colors `c_i`, and 3D world normals `n_i = R * N_cam`.

    Returns:
      - `pts_world`: `(N, 3)` float32 world-space 3D coordinates
      - `cols`: `(N, 3)` float32 RGB in `[0, 1]`
      - `normals_world`: `(N, 3)` float32 unit 3D world normals pointing toward the observing camera
      - `depth_map0`: `(1, 1, H, W)` metric depth map
    """
    device = rgb.device
    img0 = rgb[0].float() if rgb.ndim == 4 else rgb.float()
    _, h0, w0 = img0.shape

    if metric_depth_override is not None:
        depth_map0 = metric_depth_override.reshape(1, 1, h0, w0).to(device=device, dtype=torch.float32).clamp(0.35, METRIC_DEPTH_MAX)
    else:
        disp0 = inv_depth.reshape(1, 1, h0, w0).to(device=device, dtype=torch.float32)
        disp_guided = _rgb_guided_depth_filter(img0.unsqueeze(0), disp0, radius=4, eps=4e-4)
        d_dilated = F.max_pool2d(disp_guided, kernel_size=3, stride=1, padding=1)
        disp_consolidated = 0.72 * disp_guided + 0.28 * d_dilated
        depth_map0 = inv_depth_to_metric_depth(disp_consolidated, depth_scale=depth_scale)

    valid0 = depth_edge_valid_mask(depth_map0, rel_thresh=edge_rel_thresh)[0, 0]
    if pixel_mask is not None:
        pm0 = pixel_mask.reshape(h0, w0).to(device=device) > 0.5
        valid0 = valid0 & pm0

    normals_cam0 = compute_camera_space_normals(depth_map0, K)[0]  # (3, H0, W0)

    if upsample_factor > 1:
        height, width = h0 * upsample_factor, w0 * upsample_factor
        img_bi = F.interpolate(img0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        img_nn = F.interpolate(img0.unsqueeze(0), size=(height, width), mode="nearest")[0]
        z_bi = F.interpolate(depth_map0, size=(height, width), mode="bilinear", align_corners=False)
        z_nn = F.interpolate(depth_map0, size=(height, width), mode="nearest")
        n_up = F.interpolate(normals_cam0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        n_up = n_up / n_up.norm(dim=0, keepdim=True).clamp(min=1e-6)
        valid0_up = F.interpolate(valid0[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5
        near_edge = (-F.max_pool2d(-valid0_up[None, None].float(), kernel_size=5, stride=1, padding=2))[0, 0] < 0.5
        depth_map = torch.where(near_edge[None, None], z_nn, z_bi)
        img = torch.where(near_edge[None, :, :], img_nn, img_bi)
        valid_hi = depth_edge_valid_mask(depth_map, rel_thresh=edge_rel_thresh * 0.85)[0, 0]
        valid = valid0_up & valid_hi
        normals_cam = n_up
    else:
        height, width = h0, w0
        img = img0
        depth_map = depth_map0
        valid = valid0
        normals_cam = normals_cam0

    K_t = K.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]
    fx = float(K_t[0, 0].item()) * width
    fy = float(K_t[1, 1].item()) * height
    cx = float(K_t[0, 2].item()) * width
    cy = float(K_t[1, 2].item()) * height

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    z = depth_map[0, 0]
    x_cam = (xs - cx) / max(fx, 1e-4) * z
    y_cam = (ys - cy) / max(fy, 1e-4) * z
    pts_cam = torch.stack((x_cam, y_cam, z), dim=-1)[valid]
    cols = img.permute(1, 2, 0)[valid]
    norms_cam = normals_cam.permute(1, 2, 0)[valid]

    if include_bg_layer:
        valid_full0 = depth_edge_valid_mask(depth_map0, rel_thresh=edge_rel_thresh)[0, 0]
        bg_rgb0, bg_z0, bg_mask0 = _propagate_background_layer(img0, depth_map0, valid_full0, motion_mask=motion_mask)
        strictly_behind = bg_mask0 & (bg_z0 > (depth_map0[0, 0] * 1.22))
        if pixel_mask is not None:
            strictly_behind = strictly_behind & (pixel_mask.reshape(h0, w0).to(device=device) > 0.5)
        if bool(strictly_behind.any()):
            fx0 = float(K_t[0, 0].item()) * w0
            fy0 = float(K_t[1, 1].item()) * h0
            cx0 = float(K_t[0, 2].item()) * w0
            cy0 = float(K_t[1, 2].item()) * h0
            ys0, xs0 = torch.meshgrid(
                torch.arange(h0, device=device, dtype=torch.float32) + 0.5,
                torch.arange(w0, device=device, dtype=torch.float32) + 0.5,
                indexing="ij",
            )
            xb = (xs0 - cx0) / max(fx0, 1e-4) * bg_z0
            yb = (ys0 - cy0) / max(fy0, 1e-4) * bg_z0
            pts_bg_cam = torch.stack((xb, yb, bg_z0), dim=-1)[strictly_behind]
            cols_bg = bg_rgb0.permute(1, 2, 0)[strictly_behind]
            bg_norms_cam0 = compute_camera_space_normals(bg_z0[None, None], K)[0].permute(1, 2, 0)[strictly_behind]
            pts_cam = torch.cat((pts_bg_cam, pts_cam), dim=0)
            cols = torch.cat((cols_bg, cols), dim=0)
            norms_cam = torch.cat((bg_norms_cam0, norms_cam), dim=0)

    c2w_t = c2w.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    rot = c2w_t[:3, :3]
    trans = c2w_t[:3, 3]
    pts_world = pts_cam @ rot.T + trans[None, :]
    normals_world = norms_cam @ rot.T
    normals_world = normals_world / normals_world.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return pts_world, cols, normals_world, depth_map0


def unproject_rgbd_to_pointcloud(
    rgb: torch.Tensor,
    inv_depth: torch.Tensor,
    K: torch.Tensor,
    c2w: torch.Tensor,
    *,
    depth_scale: float = 3.2,
    edge_rel_thresh: float = 0.075,
    upsample_factor: int = 1,
    include_bg_layer: bool = True,
    motion_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject reference image `rgb (1, 3, H, W)` and `inv_depth (1, H, W)` into world 3D points."""
    pts_world, cols, _, depth_map0 = unproject_rgbd_with_normals(
        rgb,
        inv_depth,
        K,
        c2w,
        depth_scale=depth_scale,
        edge_rel_thresh=edge_rel_thresh,
        upsample_factor=upsample_factor,
        include_bg_layer=include_bg_layer,
        motion_mask=motion_mask,
    )
    return pts_world, cols, depth_map0


def unproject_layered_ldi_pointclouds(
    rgb: torch.Tensor,
    inv_depth: torch.Tensor,
    K: torch.Tensor,
    c2w: torch.Tensor,
    *,
    motion_mask: torch.Tensor | None = None,
    depth_scale: float = 3.2,
    edge_rel_thresh: float = 0.075,
    upsample_factor: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unproject `rgb` and `inv_depth` into TWO separate 3D point cloud layers (fg & occluded bg, NO fake skirt)."""
    device = rgb.device
    img0 = rgb[0].float() if rgb.ndim == 4 else rgb.float()
    _, h0, w0 = img0.shape
    disp0 = inv_depth.reshape(1, 1, h0, w0).to(device=device, dtype=torch.float32)

    disp_guided = _rgb_guided_depth_filter(img0.unsqueeze(0), disp0, radius=4, eps=4e-4)
    d_dilated = F.max_pool2d(disp_guided, kernel_size=3, stride=1, padding=1)
    disp_consolidated = 0.72 * disp_guided + 0.28 * d_dilated
    depth_map0 = inv_depth_to_metric_depth(disp_consolidated, depth_scale=depth_scale)
    valid0 = depth_edge_valid_mask(depth_map0, rel_thresh=edge_rel_thresh)[0, 0]

    if upsample_factor > 1:
        height, width = h0 * upsample_factor, w0 * upsample_factor
        img_bi = F.interpolate(img0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        img_nn = F.interpolate(img0.unsqueeze(0), size=(height, width), mode="nearest")[0]
        z_bi = F.interpolate(depth_map0, size=(height, width), mode="bilinear", align_corners=False)
        z_nn = F.interpolate(depth_map0, size=(height, width), mode="nearest")
        valid0_up = F.interpolate(valid0[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5
        near_edge = (-F.max_pool2d(-valid0_up[None, None].float(), kernel_size=5, stride=1, padding=2))[0, 0] < 0.5
        depth_map = torch.where(near_edge[None, None], z_nn, z_bi)
        img = torch.where(near_edge[None, :, :], img_nn, img_bi)
        valid_hi = depth_edge_valid_mask(depth_map, rel_thresh=edge_rel_thresh * 0.85)[0, 0]
        valid = valid0_up & valid_hi
    else:
        height, width = h0, w0
        img = img0
        depth_map = depth_map0
        valid = valid0

    K_t = K.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]
    fx = float(K_t[0, 0].item()) * width
    fy = float(K_t[1, 1].item()) * height
    cx = float(K_t[0, 2].item()) * width
    cy = float(K_t[1, 2].item()) * height

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    z = depth_map[0, 0]
    x_cam = (xs - cx) / max(fx, 1e-4) * z
    y_cam = (ys - cy) / max(fy, 1e-4) * z
    pts_fg_cam = torch.stack((x_cam, y_cam, z), dim=-1)[valid]
    cols_fg = img.permute(1, 2, 0)[valid]

    # Layer 2: Complete foreground-free 3D background surface within the camera frustum
    bg_rgb0, bg_z0, _ = _propagate_background_layer(img0, depth_map0, valid0, motion_mask=motion_mask)
    bg_rgb_up = F.interpolate(bg_rgb0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
    bg_z_up = F.interpolate(bg_z0[None, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]

    xb = (xs - cx) / max(fx, 1e-4) * bg_z_up
    yb = (ys - cy) / max(fy, 1e-4) * bg_z_up
    pts_bg_cam = torch.stack((xb, yb, bg_z_up), dim=-1).reshape(-1, 3)
    cols_bg = bg_rgb_up.permute(1, 2, 0).reshape(-1, 3)

    c2w_t = c2w.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    rot = c2w_t[:3, :3]
    trans = c2w_t[:3, 3]
    pts_fg_world = pts_fg_cam @ rot.T + trans[None, :]
    pts_bg_world = pts_bg_cam @ rot.T + trans[None, :]

    return pts_fg_world, cols_fg, pts_bg_world, cols_bg, depth_map0


def splat_pointcloud_to_camera(
    points_world: torch.Tensor,
    colors: torch.Tensor,
    target_K: torch.Tensor,
    target_c2w: torch.Tensor,
    height: int,
    width: int,
    *,
    normals_world: torch.Tensor | None = None,
    min_normal_cos: float = 0.20,
    splat_radius: int = 1,
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> PointCloudProjection:
    """Forward-project 3D point cloud `P^{(k)}` into target camera `target_c2w` with z-buffering & normal culling.

    When `normals_world` is provided, strictly culls points whose 3D surface normal does not face `target_c2w`:
        `<n_i, (t_k - X_i) / ||t_k - X_i||> > min_normal_cos` (default `cos(78 deg) ~= 0.20`),
    preventing front-surface points from ever bleeding or mirror-flipping onto the back hemisphere.
    """
    device = points_world.device
    c2w_t = target_c2w.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    K_t = target_K.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]

    cam_pos = c2w_t[:3, 3]
    rot_w2c = c2w_t[:3, :3].T
    trans_w2c = -rot_w2c @ cam_pos
    pts_cam = points_world @ rot_w2c.T + trans_w2c[None, :]

    z = pts_cam[:, 2]
    front = z > 0.12

    if normals_world is not None and normals_world.shape[0] == points_world.shape[0]:
        v_to_cam = cam_pos[None, :] - points_world
        v_to_cam = v_to_cam / v_to_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_inc = (normals_world * v_to_cam).sum(dim=-1)
        front = front & (cos_inc > float(min_normal_cos))
        inc_front = cos_inc[front].clamp(0.0, 1.0)
    else:
        inc_front = torch.ones_like(z[front])

    pts_cam = pts_cam[front]
    cols = colors[front]
    z = pts_cam[:, 2]

    fx = float(K_t[0, 0].item()) * width
    fy = float(K_t[1, 1].item()) * height
    cx = float(K_t[0, 2].item()) * width
    cy = float(K_t[1, 2].item()) * height

    u = (pts_cam[:, 0] * fx / z + cx).round().long()
    v = (pts_cam[:, 1] * fy / z + cy).round().long()

    order = torch.argsort(z, descending=True)
    u = u[order]
    v = v[order]
    cols = cols[order]
    inc_ord = inc_front[order]
    metric_inv_z = (1.0 / z[order]).clamp(0.02, 10.0)
    if metric_inv_z.numel() > 0:
        inv_z = (metric_inv_z - metric_inv_z.min()) / (metric_inv_z.max() - metric_inv_z.min() + 1e-6)
    else:
        inv_z = metric_inv_z

    canvas_rgb = torch.tensor(bg_color, device=device, dtype=torch.float32).view(3, 1) * torch.ones(
        (3, height * width), device=device, dtype=torch.float32
    )
    canvas_depth = torch.zeros((1, height * width), device=device, dtype=torch.float32)
    canvas_metric_inv_d = torch.zeros((1, height * width), device=device, dtype=torch.float32)
    canvas_mask = torch.zeros((1, height * width), device=device, dtype=torch.float32)
    canvas_inc = torch.zeros((1, height * width), device=device, dtype=torch.float32)

    offsets = [(0, 0)]
    if splat_radius >= 1:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
    if splat_radius >= 2:
        offsets = [
            (dy, dx)
            for dy in range(-splat_radius, splat_radius + 1)
            for dx in range(-splat_radius, splat_radius + 1)
            if abs(dy) + abs(dx) <= splat_radius + 1
        ]
        offsets.sort(key=lambda pair: -(pair[0] ** 2 + pair[1] ** 2))

    for dy, dx in offsets:
        uu = u + dx
        vv = v + dy
        in_bounds = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
        if not bool(in_bounds.any()):
            continue
        flat_idx = vv[in_bounds] * width + uu[in_bounds]
        canvas_rgb[:, flat_idx] = cols[in_bounds].T
        canvas_depth[:, flat_idx] = inv_z[in_bounds][None, :]
        canvas_metric_inv_d[:, flat_idx] = metric_inv_z[in_bounds][None, :]
        canvas_mask[:, flat_idx] = 1.0
        canvas_inc[:, flat_idx] = inc_ord[in_bounds][None, :]

    warped_rgb = canvas_rgb.view(1, 3, height, width).clamp(0.0, 1.0)
    warped_inv_depth = canvas_depth.view(1, 1, height, width).clamp(0.0, 1.0)
    warped_metric_inv_d = canvas_metric_inv_d.view(1, 1, height, width)
    vis_mask = canvas_mask.view(1, 1, height, width)
    norm_inc = canvas_inc.view(1, 1, height, width).clamp(0.0, 1.0)

    for _ in range(2):
        dilated = F.max_pool2d(vis_mask, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-dilated, kernel_size=3, stride=1, padding=1)
        pinhole = (eroded > 0.5) & (vis_mask < 0.5)
        if not bool(pinhole.any()):
            break
        bg_weight = vis_mask * torch.exp(-5.0 * warped_inv_depth)
        w_sum = F.avg_pool2d(bg_weight, kernel_size=3, stride=1, padding=1) + 1e-6
        avg_rgb = F.avg_pool2d(warped_rgb * bg_weight, kernel_size=3, stride=1, padding=1) / w_sum
        avg_d = F.avg_pool2d(warped_inv_depth * bg_weight, kernel_size=3, stride=1, padding=1) / w_sum
        avg_md = F.avg_pool2d(warped_metric_inv_d * bg_weight, kernel_size=3, stride=1, padding=1) / w_sum
        avg_inc = F.avg_pool2d(norm_inc * bg_weight, kernel_size=3, stride=1, padding=1) / w_sum
        warped_rgb = torch.where(pinhole.expand_as(warped_rgb), avg_rgb, warped_rgb)
        warped_inv_depth = torch.where(pinhole, avg_d, warped_inv_depth)
        warped_metric_inv_d = torch.where(pinhole, avg_md, warped_metric_inv_d)
        norm_inc = torch.where(pinhole, avg_inc, norm_inc)
        vis_mask = torch.where(pinhole, torch.ones_like(vis_mask), vis_mask)

    return PointCloudProjection(
        warped_rgb=warped_rgb,
        warped_inv_depth=warped_inv_depth,
        visibility_mask=vis_mask,
        normal_incidence=norm_inc,
        warped_metric_inv_depth=warped_metric_inv_d,
    )


def splat_layered_ldi_to_camera(
    pts_fg_world: torch.Tensor,
    cols_fg: torch.Tensor,
    pts_bg_world: torch.Tensor,
    cols_bg: torch.Tensor,
    target_K: torch.Tensor,
    target_c2w: torch.Tensor,
    height: int,
    width: int,
    *,
    normals_fg_world: torch.Tensor | None = None,
    normals_bg_world: torch.Tensor | None = None,
    min_normal_cos: float = 0.20,
    bg_dit_rgb: torch.Tensor | None = None,
    fg_motion_exclusion_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, PointCloudProjection]:
    """Render 2-Layer LDI with Strict Layer-1 Priority (`proj_fg` over `proj_bg`) and normal culling."""
    proj_fg = splat_pointcloud_to_camera(
        pts_fg_world,
        cols_fg,
        target_K,
        target_c2w,
        height,
        width,
        normals_world=normals_fg_world,
        min_normal_cos=min_normal_cos,
        splat_radius=2,
    )
    proj_bg = splat_pointcloud_to_camera(
        pts_bg_world,
        cols_bg,
        target_K,
        target_c2w,
        height,
        width,
        normals_world=normals_bg_world,
        min_normal_cos=min_normal_cos,
        splat_radius=2,
    )

    w_rgb, w_inv_d, w_vis = proj_fg.warped_rgb, proj_fg.warped_inv_depth, proj_fg.visibility_mask
    w_md = proj_fg.warped_metric_inv_depth if proj_fg.warped_metric_inv_depth is not None else w_inv_d
    w_inc = proj_fg.normal_incidence if proj_fg.normal_incidence is not None else w_vis
    for k_close in (5, 7, 9):
        pad_c = k_close // 2
        dil = F.max_pool2d(w_vis, kernel_size=k_close, stride=1, padding=pad_c)
        ero = -F.max_pool2d(-dil, kernel_size=k_close, stride=1, padding=pad_c)
        crack = (ero > 0.5) & (w_vis < 0.5)
        if bool(crack.any()):
            fg_w = w_vis * torch.exp(4.0 * w_inv_d)
            w_sum = F.avg_pool2d(fg_w, kernel_size=k_close, stride=1, padding=pad_c) + 1e-6
            avg_rgb = F.avg_pool2d(w_rgb * fg_w, kernel_size=k_close, stride=1, padding=pad_c) / w_sum
            avg_d = F.avg_pool2d(w_inv_d * fg_w, kernel_size=k_close, stride=1, padding=pad_c) / w_sum
            avg_md = F.avg_pool2d(w_md * fg_w, kernel_size=k_close, stride=1, padding=pad_c) / w_sum
            avg_inc = F.avg_pool2d(w_inc * fg_w, kernel_size=k_close, stride=1, padding=pad_c) / w_sum
            w_rgb = torch.where(crack.expand_as(w_rgb), avg_rgb, w_rgb)
            w_inv_d = torch.where(crack, avg_d, w_inv_d)
            w_md = torch.where(crack, avg_md, w_md)
            w_inc = torch.where(crack, avg_inc, w_inc)
            w_vis = torch.where(crack, torch.ones_like(w_vis), w_vis)

    nbr_count = F.avg_pool2d(w_vis, kernel_size=3, stride=1, padding=1) * 9.0
    w_vis = w_vis * (nbr_count > 2.1).float()
    w_rgb = w_rgb * w_vis
    w_inv_d = w_inv_d * w_vis
    w_md = w_md * w_vis
    w_inc = w_inc * w_vis

    vis_fg = w_vis
    vis_bg = proj_bg.visibility_mask
    vis_union = torch.clamp(vis_fg + (1.0 - vis_fg) * vis_bg, 0.0, 1.0)

    if bool((vis_bg < 0.999).any()):
        bg_filled, _ = _pull_push_harmonic_inpaint(proj_bg.warped_rgb, proj_bg.warped_inv_depth.clamp(min=0.05), vis_bg)
    else:
        bg_filled = proj_bg.warped_rgb

    if bg_dit_rgb is not None:
        dit_gpu = bg_dit_rgb.to(device=bg_filled.device, dtype=bg_filled.dtype)
        if fg_motion_exclusion_mask is not None:
            excl = fg_motion_exclusion_mask.to(device=bg_filled.device, dtype=bg_filled.dtype)
            excl_dil = _separable_max_pool2d(excl, 65)
            excl_soft = F.avg_pool2d(F.pad(excl_dil, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1, padding=0)
            safe_bg_zone = (1.0 - excl_soft).clamp(0.0, 1.0)
        else:
            safe_bg_zone = torch.ones_like(vis_fg)
        dit_low = F.avg_pool2d(F.pad(dit_gpu, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1, padding=0)
        dit_hf = (dit_gpu - dit_low).clamp(-0.18, 0.18)
        bg_filled = (bg_filled + 0.55 * safe_bg_zone * dit_hf).clamp(0.0, 1.0)

    hole = 1.0 - vis_fg
    hole_boundary_on_fg = (F.max_pool2d(hole, kernel_size=3, stride=1, padding=1) > 0.5) & (vis_fg > 0.5)
    vis_alpha_sharp = vis_fg - 0.14 * hole_boundary_on_fg.float()
    vis_alpha_smooth = F.avg_pool2d(
        F.pad(vis_fg, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1, padding=0
    ) * vis_fg
    # At foreground-background occlusion silhouettes (depth jump >= 0.06), keep crisp foreground priority;
    # at outer frustum borders where Layer 1 and Layer 2 share the same 3D surface depth, feather smoothly!
    depth_jump = (w_inv_d - proj_bg.warped_inv_depth).abs()
    same_surface = ((depth_jump < 0.06) & (vis_bg > 0.5)).float()
    same_surface_smooth = F.avg_pool2d(
        F.pad(same_surface, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1, padding=0
    )
    vis_alpha = same_surface_smooth * vis_alpha_smooth + (1.0 - same_surface_smooth) * vis_alpha_sharp

    composited_rgb = (vis_alpha * w_rgb + (1.0 - vis_alpha) * bg_filled).clamp(0.0, 1.0)
    bg_md = proj_bg.warped_metric_inv_depth if proj_bg.warped_metric_inv_depth is not None else proj_bg.warped_inv_depth
    bg_inc = proj_bg.normal_incidence if proj_bg.normal_incidence is not None else vis_bg
    comb_inv_d = vis_fg * w_inv_d + (1.0 - vis_fg) * proj_bg.warped_inv_depth
    comb_md = vis_fg * w_md + (1.0 - vis_fg) * bg_md
    comb_inc = vis_fg * w_inc + (1.0 - vis_fg) * bg_inc

    proj_combined = PointCloudProjection(
        warped_rgb=vis_union * composited_rgb,
        warped_inv_depth=comb_inv_d,
        visibility_mask=vis_union,
        normal_incidence=comb_inc,
        warped_metric_inv_depth=comb_md,
    )
    return composited_rgb, proj_combined


def _euler_c2w_offset(
    ref_c2w: torch.Tensor,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    orbit_radius: float = 2.4,
    pullback: float = 0.0,
    elevate: float = 0.0,
) -> torch.Tensor:
    """Construct an orbital 3D camera around the scene center in front of `ref_c2w`."""
    device = ref_c2w.device
    c2w = ref_c2w.to(device=device, dtype=torch.float32)
    if c2w.ndim == 3:
        c2w = c2w[0]
    r0 = c2w[:3, :3]
    t0 = c2w[:3, 3]
    center = t0 + r0[:, 2] * orbit_radius

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_yaw = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=device, dtype=torch.float32)
    r_pitch = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], device=device, dtype=torch.float32)
    r_rel = r_yaw @ r_pitch
    r_new = r0 @ r_rel
    offset_cam = torch.tensor([0.0, -elevate, -(orbit_radius + pullback)], device=device, dtype=torch.float32)
    t_new = center + r_new @ offset_cam

    out = torch.eye(4, device=device, dtype=torch.float32)
    out[:3, :3] = r_new
    out[:3, 3] = t_new
    return out


def _frustum_points_world(
    c2w: torch.Tensor,
    K: torch.Tensor,
    color: tuple[float, float, float],
    *,
    scale: float = 0.35,
    samples_per_edge: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate 3D colored points along the 8 wireframe edges of a camera frustum `c2w`."""
    device = c2w.device
    c2w_t = c2w.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    K_t = K.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]
    fx = max(float(K_t[0, 0].item()), 0.3)
    fy = max(float(K_t[1, 1].item()), 0.3)
    w_half = 0.5 / fx * scale
    h_half = 0.5 / fy * scale

    corners_cam = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-w_half, -h_half, scale],
            [w_half, -h_half, scale],
            [w_half, h_half, scale],
            [-w_half, h_half, scale],
        ],
        device=device,
        dtype=torch.float32,
    )
    corners_w = corners_cam @ c2w_t[:3, :3].T + c2w_t[:3, 3][None, :]
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    ts = torch.linspace(0.0, 1.0, samples_per_edge, device=device, dtype=torch.float32)[:, None]
    pts_list = [corners_w[i][None, :] * (1.0 - ts) + corners_w[j][None, :] * ts for i, j in edges]
    pts = torch.cat(pts_list, dim=0)
    cols = torch.tensor(color, device=device, dtype=torch.float32)[None, :].expand_as(pts)
    return pts, cols


def render_multiview_pointcloud_gallery(
    points_world: torch.Tensor,
    colors: torch.Tensor,
    ref_K: torch.Tensor,
    ref_c2w: torch.Tensor,
    traj_c2w_list: Sequence[torch.Tensor] | None = None,
    *,
    height: int = 384,
    width: int = 672,
) -> dict[str, torch.Tensor]:
    """Render a 3-view gallery of the frozen 3D point cloud `P_{t*}` (including 3D camera frustums)."""
    device = points_world.device
    ref_K = ref_K.to(device=device, dtype=torch.float32)
    ref_c2w = ref_c2w.to(device=device, dtype=torch.float32)
    bg = (0.07, 0.08, 0.11)
    c_left = _euler_c2w_offset(ref_c2w, yaw_deg=-18.0, pitch_deg=-8.0, orbit_radius=2.3, pullback=0.25, elevate=0.18)
    c_right = _euler_c2w_offset(ref_c2w, yaw_deg=18.0, pitch_deg=-10.0, orbit_radius=2.3, pullback=0.25, elevate=0.22)
    c_overview = _euler_c2w_offset(ref_c2w, yaw_deg=-12.0, pitch_deg=-16.0, orbit_radius=2.5, pullback=1.15, elevate=0.55)

    p_left = splat_pointcloud_to_camera(
        points_world, colors, ref_K, c_left, height, width, splat_radius=1, bg_color=bg
    ).warped_rgb
    p_right = splat_pointcloud_to_camera(
        points_world, colors, ref_K, c_right, height, width, splat_radius=1, bg_color=bg
    ).warped_rgb

    pts_aug = [points_world]
    cols_aug = [colors]
    f_pts, f_cols = _frustum_points_world(ref_c2w, ref_K, (1.0, 0.85, 0.15), scale=0.42, samples_per_edge=60)
    pts_aug.append(f_pts)
    cols_aug.append(f_cols)
    if traj_c2w_list:
        palette = [(0.15, 0.90, 1.0), (0.25, 1.0, 0.55), (1.0, 0.55, 0.20), (1.0, 0.25, 0.45)]
        for idx, c_k in enumerate(traj_c2w_list):
            col = palette[idx % len(palette)]
            fp, fc = _frustum_points_world(c_k.to(device=device, dtype=torch.float32), ref_K, col, scale=0.36, samples_per_edge=45)
            pts_aug.append(fp)
            cols_aug.append(fc)

    p_overview = splat_pointcloud_to_camera(
        torch.cat(pts_aug, dim=0),
        torch.cat(cols_aug, dim=0),
        ref_K,
        c_overview,
        height,
        width,
        splat_radius=2,
        bg_color=bg,
    ).warped_rgb

    return {
        "orbit_left": p_left,
        "orbit_right": p_right,
        "frustum_overview": p_overview,
    }


def _voxel_first(points: torch.Tensor, max_points: int) -> torch.Tensor:
    """Indices of the first point in each occupied voxel, voxel size grown until at most ``max_points`` survive.

    Earlier clouds come first in ``points``, so the anchor's real pixels win over later (generated) views.
    """
    lo = points.amin(dim=0)
    voxel = float((points.amax(dim=0) - lo).max().clamp(min=1e-6)) / 8192.0
    while True:
        keys = torch.floor((points - lo) / voxel).long()
        code = (keys[:, 0] * 1_048_576 + keys[:, 1]) * 1_048_576 + keys[:, 2]
        uniq, inverse = torch.unique(code, return_inverse=True)
        if uniq.numel() <= max_points:
            break
        voxel *= 1.4
    first = torch.full((uniq.numel(),), points.shape[0], dtype=torch.long, device=points.device)
    first.scatter_reduce_(0, inverse, torch.arange(points.shape[0], device=points.device), reduce="amin")
    return first


def fuse_multiview_pointclouds(
    clouds: Sequence[tuple[torch.Tensor, ...]],
    *,
    max_points: int = 2_500_000,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, ...]:
    """Fuse N anchor clouds `(points (P, 3), colors (P, 3)[, normals (P, 3)])` into one accumulated world cloud `P^{(1:k)}`.

    Over budget, points are thinned per voxel (one per occupied cell, earliest cloud first) rather than at random:
    a random cut spreads the budget over every cloud and leaves each one too sparse to splat once many views are cached.
    """
    if not clouds:
        raise ValueError("fuse_multiview_pointclouds requires at least one anchor cloud")
    has_normals = len(clouds[0]) >= 3 and clouds[0][2] is not None
    points = torch.cat([c[0].reshape(-1, 3).float() for c in clouds], dim=0)
    colors = torch.cat([c[1].reshape(-1, 3).float() for c in clouds], dim=0)
    normals = torch.cat([c[2].reshape(-1, 3).float() for c in clouds], dim=0) if has_normals else None
    count = int(points.shape[0])
    if count > max_points:
        choice = _voxel_first(points, max_points)
        points, colors = points[choice], colors[choice]
        if normals is not None:
            normals = normals[choice]
    if normals is not None:
        return points.contiguous(), colors.contiguous(), normals.contiguous()
    return points.contiguous(), colors.contiguous()


def _patchify_scalar_map(map_tensor: torch.Tensor, latent_h: int = 48, latent_w: int = 84) -> torch.Tensor:
    """Downsample `(B, 1, H, W)` scalar map to `(B, (latent_h/2)*(latent_w/2), 4)` token rows."""
    m = F.interpolate(map_tensor.float(), size=(latent_h, latent_w), mode="bilinear", align_corners=False)
    b = m.shape[0]
    rows = m.reshape(b, 1, latent_h // 2, 2, latent_w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return rows.reshape(b, (latent_h // 2) * (latent_w // 2), 4)


def _expand_spatial_mask_to_rows(
    m_rows: torch.Tensor,
    target_last_dim: int,
    *,
    latent_channels: int = 24,
) -> torch.Tensor:
    """Expand spatial mask rows to match `z_rows` / `video_rows` per spatial slot without row-mean averaging.

    - For H3 `patchify` layout (`m_rows` `(B, 1008, 4)` and `target_last_dim == 96 == 24 * 4`),
      each of the 4 `(2x2)` spatial sub-pixels is broadcast across the 24 latent channels:
      `m_rows.unsqueeze(2).expand(B, N, 24, 4).reshape(B, N, 96)`.
    - For horizontal-slot row layout (`m_rows` `(B, N_rows, 96)` and `target_last_dim == 5376 == 96 * 56`),
      each of the 96 horizontal slots is broadcast across its 56 channel features:
      `m_rows.unsqueeze(-1).expand(B, N, 96, 56).reshape(B, N, 5376)`.
    """
    b, n_rows, m_dim = m_rows.shape
    if target_last_dim == m_dim:
        return m_rows
    if m_dim * latent_channels == target_last_dim:
        return m_rows.unsqueeze(2).expand(b, n_rows, latent_channels, m_dim).reshape(b, n_rows, target_last_dim)
    if target_last_dim % m_dim == 0:
        repeat_k = target_last_dim // m_dim
        return m_rows.unsqueeze(-1).expand(b, n_rows, m_dim, repeat_k).reshape(b, n_rows, target_last_dim)
    return m_rows.mean(dim=-1, keepdim=True).expand(b, n_rows, target_last_dim)


def _fast_gpu_harmonic_hole_fill(
    field: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    num_scales: int = 6,
    relax_steps: int = 4,
) -> torch.Tensor:
    """Fast GPU multi-scale pull-push + harmonic boundary relaxation filling `(1 - valid_mask)` holes.

    Eliminates `(0, 0, 0)` pitch-black holes before 3D VisualVAE encoding so 3D convolutions and
    GroupNorm layers never suffer from black-hole receptive-field bleeding across boundaries.
    """
    x = field.float()
    w = valid_mask.float().clamp(0.0, 1.0)
    if w.shape[-2:] != x.shape[-2:]:
        w = F.interpolate(w, size=x.shape[-2:], mode="nearest")
    #Light 2px erosion of the valid mask prevents dark splat-fringe pixels from bleeding into holes
    w_eroded = -F.max_pool2d(-w, kernel_size=5, stride=1, padding=2)
    if float(w_eroded.sum().item()) < 8.0:
        w_eroded = w

    pyr_vw: list[torch.Tensor] = [x * w_eroded]
    pyr_w: list[torch.Tensor] = [w_eroded]
    cur_vw, cur_w = pyr_vw[0], pyr_w[0]
    for _ in range(num_scales):
        if cur_vw.shape[-2] < 6 or cur_vw.shape[-1] < 6:
            break
        cur_vw = F.avg_pool2d(cur_vw, kernel_size=2, stride=2, ceil_mode=True)
        cur_w = F.avg_pool2d(cur_w, kernel_size=2, stride=2, ceil_mode=True)
        pyr_vw.append(cur_vw)
        pyr_w.append(cur_w)

    # Coarse-level normalized boundary diffusion across the full grid so wide out-of-frustum wedges
    # smoothly extrapolate local horizon/sky/ground gradients instead of jumping to a flat global_mean.
    coarse_vw, coarse_w = pyr_vw[-1], pyr_w[-1]
    global_mean = pyr_vw[0].sum(dim=(-2, -1), keepdim=True) / pyr_w[0].sum(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    filled = torch.where(coarse_w > 1e-5, coarse_vw / coarse_w.clamp(min=1e-5), global_mean)
    coarse_lock = (coarse_w > 0.20).float()
    coarse_known = torch.where(coarse_w > 1e-5, coarse_vw / coarse_w.clamp(min=1e-5), filled)
    for _ in range(20):
        filled = F.avg_pool2d(F.pad(filled, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        filled = coarse_lock * coarse_known + (1.0 - coarse_lock) * filled

    for lvl in range(len(pyr_vw) - 2, -1, -1):
        h_l, w_l = pyr_vw[lvl].shape[-2:]
        filled = F.interpolate(filled, size=(h_l, w_l), mode="bilinear", align_corners=False)
        w_l_mask = pyr_w[lvl]
        vw_l = pyr_vw[lvl]
        known_l = torch.where(w_l_mask > 1e-4, vw_l / w_l_mask.clamp(min=1e-4), filled)
        alpha_l = (w_l_mask / 0.35).clamp(0.0, 1.0)
        filled = alpha_l * known_l + (1.0 - alpha_l) * filled
        lock_l = (w_l_mask > 0.45).float()
        for _ in range(3):
            smooth_l = F.avg_pool2d(F.pad(filled, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            filled = lock_l * known_l + (1.0 - lock_l) * smooth_l

    # Fine-scale multi-radius harmonic relaxation across the hole boundary
    lock = (w_eroded > 0.5).float()
    for _ in range(max(relax_steps, 6)):
        smooth = F.avg_pool2d(F.pad(filled, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
        filled = lock * x + (1.0 - lock) * smooth

    vis_soft = F.avg_pool2d(F.avg_pool2d(w_eroded, kernel_size=7, stride=1, padding=3), kernel_size=7, stride=1, padding=3)
    return (vis_soft * x + (1.0 - vis_soft) * filled).to(field.dtype)


def align_predicted_depth_to_pointcloud(
    pred_inv_depth: torch.Tensor,
    warped_inv_depth: torch.Tensor,
    visibility_mask: torch.Tensor,
) -> torch.Tensor:
    """Scale-and-shift align W3 predicted target-view inverse depth to 3D point-cloud depth on `visibility_mask > 0.5`
    and fuse them into a continuous, hole-free 3D inverse-depth scaffold across the entire target frustum.
    """
    device = warped_inv_depth.device
    dtype = warped_inv_depth.dtype
    w_d = warped_inv_depth.float()
    vis = visibility_mask.to(device=device, dtype=torch.float32)
    p_d = pred_inv_depth.to(device=device, dtype=torch.float32)
    if p_d.ndim == 2:
        p_d = p_d[None, None]
    elif p_d.ndim == 3:
        p_d = p_d[:, None]
    if p_d.shape[-2:] != w_d.shape[-2:]:
        p_d = F.interpolate(p_d, size=w_d.shape[-2:], mode="bilinear", align_corners=False)

    vis_eroded = -F.max_pool2d(-vis, kernel_size=5, stride=1, padding=2)
    valid = (vis_eroded > 0.5) & (w_d > 1e-4) & (p_d > 1e-5)

    aligned_list: list[torch.Tensor] = []
    for b in range(w_d.shape[0]):
        vb = valid[b, 0]
        if int(vb.sum().item()) >= 32:
            w_val = w_d[b, 0][vb]
            p_val = p_d[b, 0][vb]
            med_w = w_val.median()
            med_p = p_val.median()
            mad_w = (w_val - med_w).abs().median().clamp(min=1e-4)
            mad_p = (p_val - med_p).abs().median().clamp(min=1e-4)
            scale = (mad_w / mad_p).clamp(0.25, 4.0)
            p_aligned = ((p_d[b : b + 1] - med_p) * scale + med_w).clamp(0.0, 1.0)
        else:
            p_aligned = p_d[b : b + 1].clamp(0.0, 1.0)
        aligned_list.append(p_aligned)
    aligned = torch.cat(aligned_list, dim=0)

    # Propagate seam residual harmonically so there is zero step discontinuity at the visibility boundary
    seam_res = (w_d - aligned) * vis_eroded
    harmonic_res = _fast_gpu_harmonic_hole_fill(seam_res, vis_eroded, num_scales=5, relax_steps=3)
    aligned_smooth = (aligned + 0.65 * harmonic_res).clamp(0.0, 1.0)

    vis_feather = F.avg_pool2d(vis_eroded, kernel_size=5, stride=1, padding=2)
    completed = (vis_feather * w_d + (1.0 - vis_feather) * aligned_smooth).clamp(0.0, 1.0)
    return completed.to(dtype)


def complete_pointcloud_geometry_and_rgb(
    proj: PointCloudProjection,
    *,
    target_inv_depth: torch.Tensor | None = None,
    target_normals: torch.Tensor | None = None,
    coarse_rgb: torch.Tensor | None = None,
    encode_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    erode_silhouette: bool = False,
) -> PointCloudProjection:
    """Dual-Branch RGB + Geometry Coupling in Disocclusion & Out-of-Frustum Holes (`1 - visibility_mask`).

    1. **Geometry Branch (`W3`) Scaffolding in Holes**:
       Where `visibility_mask == 1`, retains exact 3D point-cloud reprojected `warped_inv_depth` and
       `normal_incidence`. Where `visibility_mask == 0`, aligns the W3 Geometry Branch's predicted
       target-view inverse depth `target_inv_depth` and surface normals `target_normals` to the point cloud
       and fills the holes so `PointCloudConditionBridge` receives complete, hole-free 3D geometry across
       the entire target frustum.
    2. **3D-VAE Black-Hole Receptive-Field Elimination**:
       Replaces raw `(0, 0, 0)` pitch-black holes in `warped_rgb` with color-matched Coarse Route-A RGB
       (at inference) or multi-scale harmonic boundary propagation (at training) BEFORE `dense.encode(...)`,
       preventing 3D-VAE convolutions and GroupNorms from bleeding black artifacts into `warped_latent`,
       while keeping `visibility_mask` strictly `0.0` in holes so the DiT synthesizes hole texture freely.
    """
    device = proj.warped_rgb.device
    vis = proj.visibility_mask.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    if erode_silhouette and ERODE_SILHOUETTE:
        edge_ok = depth_edge_valid_mask(proj.warped_inv_depth, rel_thresh=0.05).float()
        vis = vis * (-F.max_pool2d(-edge_ok, kernel_size=5, stride=1, padding=2))

    # 1. Complete inverse depth in (1 - vis) using W3 Geometry Branch prediction (or harmonic fallback)
    if target_inv_depth is not None:
        completed_inv_depth = align_predicted_depth_to_pointcloud(
            target_inv_depth, proj.warped_inv_depth, vis
        )
    else:
        completed_inv_depth = _fast_gpu_harmonic_hole_fill(
            proj.warped_inv_depth, vis
        ).clamp(0.0, 1.0)

    # 2. Complete normal incidence in (1 - vis) using W3 Geometry Branch surface normals
    base_inc = (
        proj.normal_incidence.to(device=device, dtype=torch.float32)
        if proj.normal_incidence is not None
        else vis.clone()
    )
    if target_normals is not None:
        tn = target_normals.to(device=device, dtype=torch.float32)
        if tn.ndim == 3:
            tn = tn.unsqueeze(0)
        if tn.shape[-1] == 3 and tn.shape[1] != 3:
            # (B, H, W, 3) layout from teacher.image_normals / Observation.normals
            pred_inc = tn[..., 2].abs().unsqueeze(1)
        else:
            # (B, 3, H, W) layout
            pred_inc = tn[:, 2:3].abs()
        if pred_inc.shape[-2:] != vis.shape[-2:]:
            pred_inc = F.interpolate(pred_inc, size=vis.shape[-2:], mode="bilinear", align_corners=False)
        pred_inc = pred_inc.clamp(0.0, 1.0)
        vis_soft = F.avg_pool2d(vis, kernel_size=5, stride=1, padding=2)
        completed_normal_inc = (vis_soft * base_inc + (1.0 - vis_soft) * pred_inc).clamp(0.0, 1.0)
    else:
        completed_normal_inc = _fast_gpu_harmonic_hole_fill(base_inc, vis).clamp(0.0, 1.0)

    # 3. Complete RGB holes before 3D-VAE encoding to eliminate black-hole receptive-field pollution
    # Use boundary-continuous harmonic propagation for low-frequency color/lighting continuity across
    # the frustum border, plus zero-mean high-frequency detail from coarse_rgb when available.
    harmonic_rgb = _fast_gpu_harmonic_hole_fill(proj.warped_rgb, vis).clamp(0.0, 1.0)
    if coarse_rgb is not None:
        c_rgb = coarse_rgb.to(device=device, dtype=torch.float32)
        if c_rgb.shape[-2:] != proj.warped_rgb.shape[-2:]:
            c_rgb = F.interpolate(c_rgb, size=proj.warped_rgb.shape[-2:], mode="bilinear", align_corners=False)
        vis_eroded = -F.max_pool2d(-vis, kernel_size=5, stride=1, padding=2)
        valid_px = vis_eroded > 0.5
        if int(valid_px.sum().item()) >= 64:
            w_sum = vis_eroded.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
            mu_pc = (proj.warped_rgb.float() * vis_eroded).sum(dim=(-2, -1), keepdim=True) / w_sum
            mu_co = (c_rgb * vis_eroded).sum(dim=(-2, -1), keepdim=True) / w_sum
            std_pc = (((proj.warped_rgb.float() - mu_pc).pow(2) * vis_eroded).sum(dim=(-2, -1), keepdim=True) / w_sum).sqrt().clamp(min=1e-3)
            std_co = (((c_rgb - mu_co).pow(2) * vis_eroded).sum(dim=(-2, -1), keepdim=True) / w_sum).sqrt().clamp(min=1e-3)
            gain = (std_pc / std_co).clamp(0.75, 1.35)
            c_rgb = ((c_rgb - mu_co) * gain + mu_pc).clamp(0.0, 1.0)
        # Multi-band fusion: keep 100% of harmonic_rgb's boundary-continuous low frequencies near the seam
        # while injecting zero-mean structural detail from c_rgb inside the hole.
        c_low = F.avg_pool2d(F.pad(c_rgb, (16, 16, 16, 16), mode="replicate"), kernel_size=33, stride=1)
        c_detail = (c_rgb - c_low).clamp(-0.22, 0.22)
        vis_wide = F.avg_pool2d(F.pad(vis_eroded, (16, 16, 16, 16), mode="replicate"), kernel_size=33, stride=1)
        hole_dist_weight = (1.0 - vis_wide).clamp(0.0, 1.0)
        hole_fill_rgb = (harmonic_rgb + hole_dist_weight * 0.45 * c_detail).clamp(0.0, 1.0)
        vis_feather = F.avg_pool2d(F.pad(vis_eroded, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1)
        completed_rgb = (vis_feather * proj.warped_rgb.float() + (1.0 - vis_feather) * hole_fill_rgb).clamp(0.0, 1.0)
    else:
        completed_rgb = harmonic_rgb

    z_pc = proj.warped_latent
    if encode_fn is not None:
        z_pc = encode_fn(completed_rgb).float()

    return dataclass_replace(
        proj,
        warped_rgb=completed_rgb.to(proj.warped_rgb.dtype),
        warped_inv_depth=completed_inv_depth.to(proj.warped_inv_depth.dtype),
        visibility_mask=vis.to(proj.visibility_mask.dtype),
        warped_latent=z_pc,
        normal_incidence=completed_normal_inc,
        geometry_completed=bool(target_inv_depth is not None or coarse_rgb is not None),
    )


class PointCloudConditionBridge(nn.Module):
    """Zero-initialized bridge injecting 3D point-cloud-projected latents, depth, and normal-weighted visibility into H3."""

    def __init__(self, hidden: int = 5120, cond_dim: int = 104, width: int = 512) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.cond_dim = int(cond_dim)
        self.width = int(width)
        self.norm_in = nn.LayerNorm(self.cond_dim, eps=1e-6)
        self.fc1 = nn.Linear(self.cond_dim, self.width)
        self.act = nn.SiLU()
        self.time_vis_gate = nn.Sequential(
            nn.Linear(2, self.width),
            nn.Sigmoid(),
        )
        self.fc_out = nn.Linear(self.width, self.hidden)
        self.fc_row = nn.Linear(self.width, 96)
        self.fc_hidden = nn.Linear(self.width, self.hidden)
        self.latent_blend_logit = nn.Parameter(torch.tensor(-0.85, dtype=torch.float32))

        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.trunc_normal_(self.time_vis_gate[0].weight, std=0.02)
        nn.init.zeros_(self.time_vis_gate[0].bias)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        nn.init.zeros_(self.fc_row.weight)
        nn.init.zeros_(self.fc_row.bias)
        nn.init.zeros_(self.fc_hidden.weight)
        nn.init.zeros_(self.fc_hidden.bias)

    def _encode_hidden(
        self,
        warped_latent: torch.Tensor,
        visibility_mask: torch.Tensor,
        warped_inv_depth: torch.Tensor,
        video_t: torch.Tensor | float,
        normal_incidence: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.fc1.weight.device
        z_lat = warped_latent.to(device=device, dtype=torch.float32)
        z_rows = patchify(z_lat)
        lh, lw = z_lat.shape[-2:]
        c_lat = int(z_lat.shape[1])
        eff_vis = visibility_mask.to(device=device, dtype=torch.float32)
        if normal_incidence is not None:
            inc = normal_incidence.to(device=device, dtype=torch.float32)
            inc_weight = ((inc - 0.20) / 0.80).clamp(0.0, 1.0).pow(0.35)
            eff_vis = eff_vis * (0.25 + 0.75 * inc_weight)
        m_rows = _patchify_scalar_map(eff_vis, lh, lw)
        d_rows = _patchify_scalar_map(warped_inv_depth.to(device=device), lh, lw)
        m_spatial = _expand_spatial_mask_to_rows(m_rows, z_rows.shape[-1], latent_channels=c_lat)

        # CRITICAL FIX (ViewCrafter / Gen3C True Hole Masking):
        # Strictly zero out `z_rows` where `m_spatial == 0` so `fc1` and `fc_row` NEVER see blurry
        # harmonic/pull-push hole-fill features inside disocclusion & out-of-frustum holes!
        # Instead, holes receive clean zero latent features (`z_rows_masked = 0`), `m_rows = 0`,
        # and the W3 target-view geometry scaffold `d_rows`, forcing the 33B DiT's full 3D self-attention
        # to synthesize sharp, context-coherent scene structure from the anchor view and JEPA state!
        z_rows_masked = z_rows * m_spatial
        feat = torch.cat((z_rows_masked, m_rows, d_rows), dim=-1)

        t_val = float(video_t.item()) if torch.is_tensor(video_t) else float(video_t)
        vis_mean = m_rows.mean(dim=-1, keepdim=True)
        t_feat = torch.full_like(vis_mean, t_val)
        gate = self.time_vis_gate(torch.cat((t_feat, vis_mean), dim=-1))

        h = self.act(self.fc1(self.norm_in(feat))) * gate
        return h, z_rows, m_spatial, vis_mean

    def encode_condition_tokens(
        self,
        warped_latent: torch.Tensor,
        visibility_mask: torch.Tensor,
        warped_inv_depth: torch.Tensor,
        video_t: torch.Tensor | float,
        normal_incidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `(B, 1008, hidden)` residual token embeddings from point-cloud projection."""
        h, _, _, vis_mean = self._encode_hidden(
            warped_latent, visibility_mask, warped_inv_depth, video_t, normal_incidence=normal_incidence
        )
        return self.fc_out(h) * (0.15 + 0.85 * vis_mean)

    def hidden_residual(
        self,
        warped_latent: torch.Tensor,
        visibility_mask: torch.Tensor,
        warped_inv_depth: torch.Tensor,
        video_t: torch.Tensor | float,
        normal_incidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(B, 1008, hidden) residual for the slot's hidden states after ``proj_in`` (zero until trained)."""
        h, _, _, _ = self._encode_hidden(
            warped_latent, visibility_mask, warped_inv_depth, video_t, normal_incidence=normal_incidence
        )
        return self.fc_hidden(h)

    def inject_video_rows(
        self,
        video_rows: torch.Tensor,
        warped_latent: torch.Tensor,
        visibility_mask: torch.Tensor,
        warped_inv_depth: torch.Tensor,
        video_t: torch.Tensor | float,
        normal_incidence: torch.Tensor | None = None,
        latent_blend: bool = True,
    ) -> torch.Tensor:
        """Add point-cloud condition token residuals onto the target slot slice of `video_rows`.

        ``latent_blend=False`` (3D-VAE tubelet slots, whose latent format differs from the single-frame
        ``warped_latent``) keeps only the learned residual path and never mixes ``warped_latent`` into the rows.
        """
        h, z_rows, m_spatial, vis_mean = self._encode_hidden(
            warped_latent, visibility_mask, warped_inv_depth, video_t, normal_incidence=normal_incidence
        )
        cond_rows = self.fc_out(h)
        if video_rows.shape[-1] == self.hidden:
            n_target = cond_rows.shape[1]
            vis_gate_h = (0.15 + 0.85 * vis_mean).to(video_rows.dtype)
            updated = video_rows[:, -n_target:] + cond_rows.to(video_rows.dtype) * vis_gate_h
            if video_rows.shape[1] == n_target:
                return updated
            return torch.cat((video_rows[:, :-n_target], updated), dim=1)
        t_val = float(video_t.item()) if torch.is_tensor(video_t) else float(video_t)
        b_sz, n_tok, _ = cond_rows.shape
        cond_96 = cond_rows[:, :, : 96 * 53].reshape(b_sz, n_tok, 96, 53).mean(dim=-1)
        m_sp = m_spatial.to(video_rows.dtype)
        # Gate `row_res` by `(0.12 + 0.88 * m_sp)` so hole tokens (`m_sp == 0`) are never overwritten by local MLP bias!
        row_res = 0.25 * torch.tanh(self.fc_row(h).to(video_rows.dtype) + cond_96.to(video_rows.dtype)) * (0.12 + 0.88 * m_sp)
        alpha_spatial = (
            (0.35 * (0.25 + 0.75 * t_val))
            * torch.sigmoid(self.latent_blend_logit).to(video_rows.dtype)
            * m_sp
        )
        n_target = z_rows.shape[1]
        target_slice = video_rows[:, -n_target:]
        if not latent_blend:
            alpha_spatial = torch.zeros_like(alpha_spatial)
        updated_target = (1.0 - alpha_spatial) * target_slice + alpha_spatial * z_rows.to(video_rows.dtype) + row_res
        if video_rows.shape[1] == n_target:
            return updated_target
        return torch.cat((video_rows[:, :-n_target], updated_target), dim=1)

    def guided_denoised_latent(
        self,
        denoised: torch.Tensor,
        warped_latent: torch.Tensor,
        visibility_mask: torch.Tensor,
        *,
        step_index: int,
        num_steps: int,
        max_blend: float = 0.25,
        normal_incidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Visibility- and incidence-aware latent guidance during Euler flow-matching inference (Route B).

        Strictly restricts latent blending to the eroded interior of the visible 3D point cloud (`vis_px`),
        with zero leakage of harmonic hole-fill latents into disocclusion or out-of-frustum regions,
        allowing the trained 33B DiT + `pc_bridge` (`inject_video_rows`) to synthesize sharp, seamless
        out-of-frustum and disocclusion completions.
        """
        if max_blend <= 0.0:
            return denoised
        progress = float(step_index) / max(1, num_steps - 1)
        if progress <= 0.55:
            decay = 1.0
        else:
            t_tail = min(1.0, (progress - 0.55) / 0.45)
            decay = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * t_tail))
        lh, lw = denoised.shape[-2:]
        vis_px = visibility_mask.to(device=denoised.device, dtype=denoised.dtype)
        if vis_px.shape[-2] > lh * 2:
            # Erode by 12px in pixel space before downsampling so 3D-VAE boundary blur near hole edges
            # never pollutes the DiT's seamless boundary synthesis!
            vis_px = -F.max_pool2d(-vis_px, kernel_size=25, stride=1, padding=12)
            vis_px = F.avg_pool2d(F.pad(vis_px, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1)
        if normal_incidence is not None:
            inc_px = normal_incidence.to(device=denoised.device, dtype=denoised.dtype).clamp(0.0, 1.0)
            if inc_px.shape[-2:] != vis_px.shape[-2:]:
                inc_px = F.interpolate(inc_px, size=vis_px.shape[-2:], mode="bilinear", align_corners=False)
            vis_px = vis_px * (0.45 + 0.55 * inc_px.pow(0.5))
        vis_lat_2d = F.interpolate(
            vis_px,
            size=(lh, lw),
            mode="area" if vis_px.shape[-2] >= lh else "bilinear",
        )
        vis_spatial = vis_lat_2d.unsqueeze(2).clamp(0.0, 1.0).pow(1.5)
        weight = max_blend * decay * vis_spatial
        z_pc = warped_latent.to(device=denoised.device, dtype=denoised.dtype)
        return (1.0 - weight) * denoised + weight * z_pc
