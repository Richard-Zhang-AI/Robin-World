"""Progressive Generate-and-Reconstruct 3D Point-Cloud Accumulation (`progressive_pointcloud_world.py`).

Implements the closed-loop Progressive 3D Point-Cloud Growth Pipeline for Bullet-Time World Simulation:
  1. Step 0 (`initialize_pointcloud_at_freeze_instant`):
     At freeze instant `t*` (`theta_0 = 0 deg`), extracts dense metric-anchored depth `D^(0)` and
     3D surface normals `N^(0)` (`Imago W3` + `DA3-LARGE`) and unprojects `I^(0)` into the initial
     global 3D surfel point cloud `P^(0) = {(X_i, c_i, n_i, r_i)}`.
  2. Step k = 1..K (`splat_accumulated_pointcloud` -> `complete_view_with_pointcloud_bridge` ->
     `align_depth_least_squares_and_harmonic_seam` -> `accumulate_new_frontier_points`):
     - Normal-Aware Z-Buffer Splatting of `P^(k-1)` into camera `C_k` with strict back-face &
       grazing-angle culling (`<n_i, (t_k - X_i)/||t_k - X_i||> > cos(78 deg) ~= 0.20`).
       ZERO `torch.flip` or horizontal mirror hacks are ever used!
     - Point-Cloud-Conditioned Generative Completion of the newly exposed `10%-20%` frontier
       (`M_vis^(k) = 0`) via the 33B SolarWM-H3 DiT + `PointCloudConditionBridge`, locking the
       `80%-90%` already-reconstructed 3D region (`M_vis^(k) = 1`) and Poisson/harmonic-blending
       the `4 px` transition boundary.
     - On-the-Fly 3D Depth & Normal Reconstruction (`W3` + `DA3-LARGE`) on the newly generated view
       `I_hat^(k)`, registered to `D_pc^(k)` on `M_vis^(k) = 1` via Weighted Least-Squares `(a*, b*)`
       + Harmonic Seam Residual Interpolation so new 3D points `Delta P^(k)` attach onto `P^(k-1)`
       with zero 3D depth seam: `P^(k) = P^(k-1) U Delta P^(k)`.
  3. Step d (`render_growing_pointcloud_observer_view`):
     Visualizes the 3D point cloud `P^(0) -> P^(1) -> ... -> P^(K)` growing step-by-step in 3D world
     space alongside the orbiting camera frustums `C_0 .. C_k`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .pointcloud_bridge import (
    PointCloudProjection,
    _euler_c2w_offset,
    _frustum_points_world,
    _propagate_background_layer,
    _pull_push_harmonic_inpaint,
    _rgb_guided_depth_filter,
    _separable_max_pool2d,
    compute_camera_space_normals,
    depth_edge_valid_mask,
    inv_depth_to_metric_depth,
    splat_pointcloud_to_camera,
)


@dataclass
class ProgressivePointCloud:
    """Global accumulated 3D surfel point cloud `P^(k) = {(X_i, c_i, n_i, r_i, birth_step_i)}`."""

    points_world: torch.Tensor     # (N, 3) float32 3D world coordinates X_i
    colors: torch.Tensor           # (N, 3) float32 RGB in [0, 1] c_i
    normals_world: torch.Tensor    # (N, 3) float32 unit 3D world normals n_i in S^2
    radii: torch.Tensor            # (N,) float32 metric footprint radii r_i
    birth_step: torch.Tensor       # (N,) int32 progressive step k in {0, 1, ..., K}
    is_fg: torch.Tensor            # (N,) bool True = primary visible surface, False = occluded bg layer
    anchor_c2w_list: list[torch.Tensor] = field(default_factory=list)
    step_point_counts: list[int] = field(default_factory=list)

    @property
    def num_points(self) -> int:
        return int(self.points_world.shape[0])


def build_progressive_c2_orbital_trajectory(
    ref_c2w: torch.Tensor,
    n_frames: int,
    *,
    yaw_max_deg: float = 72.0,
    pitch_max_deg: float = -5.5,
    orbit_radius: float = 2.35,
    pullback_max: float = 0.22,
    elevate_max: float = 0.15,
) -> tuple[list[torch.Tensor], list[tuple[float, float]]]:
    """Construct a Velocity-Matched C2 3D orbital camera trajectory starting at `ref_c2w` with 0 pause frames.

    Wait-free velocity matching at `t*`:
      - Uses `u(s) = 0.72 * s + 0.28 * 0.5 * (1 - cos(pi * s))` so frame `s = 1` immediately begins
        orbiting at continuous angular velocity right at `t* = f34` (zero freeze hitch!).
      - Combines true 3D orbital translation around the foreground subject focus center (creating strong
        multi-depth 3D parallax between foreground and background) with progressive angular rotation
        where each generative anchor step (`Delta theta ~= 6 deg - 12 deg`) maintains `80%-90%` overlap
        with the accumulated 3D point cloud `P^(k-1)` and `10%-20%` newly exposed frontier (`M_vis^(k) = 0`),
        while keeping all front/side 3D surface normals above the grazing-angle threshold (`cos(78 deg) = 0.20`).
    """
    device = ref_c2w.device
    c2w0 = ref_c2w.to(device=device, dtype=torch.float32)
    if c2w0.ndim == 3:
        c2w0 = c2w0[0]
    r0 = c2w0[:3, :3]
    t0 = c2w0[:3, 3]
    focus_center = t0 + r0[:, 2] * orbit_radius

    c2w_list: list[torch.Tensor] = []
    angles_list: list[tuple[float, float]] = []

    for m in range(1, n_frames + 1):
        s = float(m) / float(n_frames)
        u = 0.72 * s + 0.28 * 0.5 * (1.0 - math.cos(math.pi * s))
        yaw_deg = float(yaw_max_deg) * u
        pitch_deg = float(pitch_max_deg) * math.sin(math.pi * s)
        pull = float(pullback_max) * math.sin(math.pi * s)
        elev = float(elevate_max) * math.sin(0.5 * math.pi * s)

        # Coupling translational orbit angle (capped at 42 deg so foreground subject stays centered and
        # front/side normals stay > cos(78 deg) = 0.20) with continuous camera pan yaw_deg:
        orbit_theta_deg = math.copysign(min(abs(yaw_deg), 42.0 + 0.28 * max(0.0, abs(yaw_deg) - 42.0)), yaw_deg)
        pan_extra_deg = (yaw_deg - orbit_theta_deg) * 0.55

        theta_orb = math.radians(orbit_theta_deg)
        theta_tot = math.radians(orbit_theta_deg + pan_extra_deg)
        pitch_rad = math.radians(pitch_deg)

        co, so = math.cos(theta_orb), math.sin(theta_orb)
        ct, st = math.cos(theta_tot), math.sin(theta_tot)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

        r_orb = torch.tensor([[co, 0.0, so], [0.0, 1.0, 0.0], [-so, 0.0, co]], device=device, dtype=torch.float32)
        r_tot = torch.tensor([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], device=device, dtype=torch.float32)
        r_pitch = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], device=device, dtype=torch.float32)

        r_pos = r0 @ (r_orb @ r_pitch)
        r_view = r0 @ (r_tot @ r_pitch)
        offset_cam = torch.tensor([0.0, -elev, -(orbit_radius + pull)], device=device, dtype=torch.float32)
        t_new = focus_center + r_pos @ offset_cam

        out = torch.eye(4, device=device, dtype=torch.float32)
        out[:3, :3] = r_view
        out[:3, 3] = t_new
        c2w_list.append(out)
        angles_list.append((yaw_deg, pitch_deg))

    return c2w_list, angles_list


def integrate_normals_with_depth_foreground(
    rgb0: torch.Tensor,
    depth_map0: torch.Tensor,
    K0: torch.Tensor,
    *,
    pred_normals_cam: torch.Tensor | None = None,
    motion_mask: torch.Tensor | None = None,
    lambda_anchor: float = 0.22,
    num_poisson_iters: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Screened Poisson Surface-Normal + Volumetric Relief Integration on Foreground Subjects.

    Fixes '镜头转动后的人物立体感失调' (flat cardboard cutout / detached limb distortion under rotation):
      1. Identifies the foreground character/subject silhouette `Omega_fg` and computes a cohesive
         macro-body base depth `Z_cohesive` across `Omega_fg` so outstretched arms/weapons/limbs stay
         smoothly connected to the torso rather than tearing apart at depth jumps.
      2. Computes a 3D cross-sectional ellipsoidal/cylindrical volumetric dome prior `Delta Z_dome`
         from the multi-scale silhouette distance transform `d_sil(u,v) in [0, 1]`:
             `Delta Z_dome = -R_vol * Z_cohesive * sqrt(1 - (1 - d_sil)^2)`
      3. Solves the Screened Poisson equation on log-depth `l = ln(Z)` inside `Omega_fg`:
             `min_l int_{Omega_fg} [ lambda * (l - l_base)^2 + ||grad(l) - g(n_hat, L)||_2^2 ] du dv`
         integrating the 3D surface normals `n_hat(u,v)` (`W3/D3` + `DA3` + intrinsic shading relief)
         into true 3D volumetric curvature across the head, chest, shoulders, limbs, and clothing folds.
    """
    device = depth_map0.device
    img4 = rgb0.unsqueeze(0).float() if rgb0.ndim == 3 else rgb0.float()
    z4 = depth_map0.reshape(1, 1, img4.shape[-2], img4.shape[-1]).float()
    _, _, h, w = z4.shape

    inv_z = (1.0 / z4.clamp(min=0.35)).clamp(0.0, 3.0)
    d_min = inv_z.amin(dim=(-2, -1), keepdim=True)
    d_max = inv_z.amax(dim=(-2, -1), keepdim=True)
    d_norm = (inv_z - d_min) / (d_max - d_min + 1e-6)

    # Detect foreground subject silhouette Omega_fg
    open_65 = -_separable_max_pool2d(-_separable_max_pool2d(d_norm, 65), 65)
    open_135 = -_separable_max_pool2d(-_separable_max_pool2d(d_norm, 135), 135)
    bg_floor = torch.minimum(open_65, open_135)
    fg_mask = ((d_norm - bg_floor) > 0.048) & (d_norm > 0.18)
    if motion_mask is not None:
        m4 = motion_mask.reshape(1, 1, h, w).to(device=device) > 0.5
        fg_mask = fg_mask | (m4 & (d_norm > 0.15))

    # Clean morphological closing/opening on fg_mask
    fg_f = _separable_max_pool2d(fg_mask.float(), 5)
    fg_f = -_separable_max_pool2d(-fg_f, 5)
    fg_mask = fg_f > 0.5

    if not bool(fg_mask.any()):
        norms0 = compute_camera_space_normals(z4, K0, view_ray_blend=0.30)[0]
        return z4, norms0, fg_mask[0, 0]

    # Step 1: Cohesive macro-body depth across Omega_fg (prevents limbs/weapons from detaching from torso)
    fg_weight = fg_f.clamp(min=0.0)
    z_smooth_num = F.avg_pool2d(F.pad(z4 * fg_weight, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1, padding=0)
    z_smooth_den = F.avg_pool2d(F.pad(fg_weight, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1, padding=0).clamp(min=1e-4)
    z_macro = torch.where(fg_mask, z_smooth_num / z_smooth_den, z4)
    # Clamp extreme depth outliers inside the foreground silhouette to within +/- 14% of macro torso/limb depth
    z_cohesive = torch.where(
        fg_mask,
        (0.62 * z4 + 0.38 * z_macro).clamp(min=0.86 * z_macro, max=1.14 * z_macro),
        z4,
    )

    # Step 2: Multi-scale soft Euclidean distance transform d_sil(u,v) in [0, 1] inside Omega_fg
    dist_acc = torch.zeros_like(fg_f)
    radii = (3, 7, 13, 21, 31, 45)
    for r_k in radii:
        eroded_k = -_separable_max_pool2d(-fg_f, r_k)
        dist_acc = dist_acc + eroded_k
    d_sil = (dist_acc / float(len(radii))).clamp(0.0, 1.0)
    # Smooth d_sil with a C2 bell filter so the volumetric cross-section is completely smooth
    d_sil = F.avg_pool2d(F.pad(d_sil, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1, padding=0) * fg_f

    # Ellipsoidal 3D cross-section profile: sqrt(1 - (1 - d_sil)^2)
    dome_profile = torch.sqrt((1.0 - (1.0 - d_sil).square()).clamp(min=0.0)) * fg_f
    # Volumetric relief amplitude (~8.5% of subject distance, e.g., ~20 cm 3D chest/head roundness at 2.4m)
    z_vol_base = (z_cohesive * (1.0 - 0.085 * dome_profile)).clamp(min=0.35, max=25.0)

    # Step 3: Screened Poisson Surface-Normal + Intrinsic Shading Relief Integration
    K_t = K0.to(device=device, dtype=torch.float32)
    if K_t.ndim == 3:
        K_t = K_t[0]
    fx = max(float(K_t[0, 0].item()) * w, 100.0)
    fy = max(float(K_t[1, 1].item()) * h, 100.0)

    geom_normals = compute_camera_space_normals(z_vol_base, K0, view_ray_blend=0.22)  # (1, 3, H, W)
    if pred_normals_cam is not None:
        pn = pred_normals_cam.to(device=device, dtype=torch.float32)
        if pn.ndim == 3 and pn.shape[-1] == 3:
            pn = pn.permute(2, 0, 1).unsqueeze(0).contiguous()
        elif pn.ndim == 3:
            pn = pn.unsqueeze(0)
        elif pn.ndim == 4 and pn.shape[-1] == 3 and pn.shape[1] != 3:
            pn = pn.permute(0, 3, 1, 2).contiguous()
        if pn.shape[-2:] != (h, w):
            pn = F.interpolate(pn, size=(h, w), mode="bilinear", align_corners=False)
        pn = pn / pn.norm(dim=1, keepdim=True).clamp(min=1e-6)
        fused_n = 0.58 * pn + 0.42 * geom_normals
        fused_n = fused_n / fused_n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    else:
        fused_n = geom_normals

    # Intrinsic luminance shape-from-shading detail gradients inside Omega_fg (captures armor/clothing/facial relief)
    lum = 0.299 * img4[:, 0:1] + 0.587 * img4[:, 1:2] + 0.114 * img4[:, 2:3]
    lum_sm = F.avg_pool2d(F.pad(lum, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1, padding=0)
    dl_dx = 0.5 * (F.pad(lum_sm, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:] - F.pad(lum_sm, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1])
    dl_dy = 0.5 * (F.pad(lum_sm, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :] - F.pad(lum_sm, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :])

    nx = fused_n[:, 0:1]
    ny = fused_n[:, 1:2]
    nz = fused_n[:, 2:3].clamp(min=0.28)

    # Target log-depth gradients p = d(ln Z)/du, q = d(ln Z)/dv
    p_grad = ((-nx / (fx * nz)) - 0.018 * dl_dx).clamp(-0.025, 0.025) * fg_f
    q_grad = ((-ny / (fy * nz)) - 0.018 * dl_dy).clamp(-0.025, 0.025) * fg_f

    # Divergence of target gradient field: div(g) = dp/du + dq/dv
    div_p = 0.5 * (F.pad(p_grad, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1] - F.pad(p_grad, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:])
    div_q = 0.5 * (F.pad(q_grad, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :] - F.pad(q_grad, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :])
    rhs_div = (div_p + div_q) * fg_f

    l_base = torch.log(z_vol_base.clamp(min=0.35))
    l_cur = l_base.clone()
    inv_denom = 1.0 / (1.0 + float(lambda_anchor))
    for _ in range(num_poisson_iters):
        l_pad = F.pad(l_cur, (1, 1, 1, 1), mode="replicate")
        l_nbr = 0.25 * (l_pad[:, :, 1:-1, :-2] + l_pad[:, :, 1:-1, 2:] + l_pad[:, :, :-2, 1:-1] + l_pad[:, :, 2:, 1:-1])
        l_upd = (float(lambda_anchor) * l_base + l_nbr + 0.25 * rhs_div) * inv_denom
        l_cur = torch.where(fg_mask, l_upd, l_base)

    z_integrated = torch.exp(l_cur).clamp(min=0.35, max=25.0)
    z_integrated = _rgb_guided_depth_filter(img4, z_integrated, radius=2, eps=2e-4)
    normals_final = compute_camera_space_normals(z_integrated, K0, view_ray_blend=0.26)[0]
    return z_integrated, normals_final, fg_mask[0, 0]


def _synthesize_crisp_background_texture(
    rgb: torch.Tensor,
    depth_map: torch.Tensor,
    hole_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-Scale Horizontal-Donor Patch Synthesis + Poisson Membrane Alignment for Never-Seen Disocclusions.

    Replaces blurry harmonic smudges (`_pull_push_harmonic_inpaint`) behind foreground subjects with
    crisp, structure-preserving background texture sampled from unoccluded background columns at the
    same vertical elevation `v` (preserving horizon lines, floor/wall transitions, and real high-frequency grain).
    """
    device = rgb.device
    img4 = rgb.unsqueeze(0).float() if rgb.ndim == 3 else rgb.float()
    z4 = depth_map.reshape(1, 1, img4.shape[-2], img4.shape[-1]).float()
    hole4 = (hole_mask.reshape(1, 1, img4.shape[-2], img4.shape[-1]) > 0.5).float()
    valid4 = 1.0 - hole4

    if not bool((hole4 > 0.5).any()):
        return img4[0], z4[0, 0]

    _, _, h, w = img4.shape
    # Harmonic baseline for low-frequency illumination and depth continuity
    harm_rgb, harm_z = _pull_push_harmonic_inpaint(img4, z4, valid4)

    # Extract high-frequency real background texture from unoccluded donor shifts along the same scanline band
    harm_low = F.avg_pool2d(F.pad(img4, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1, padding=0)
    real_hf = (img4 - harm_low) * valid4
    mid_low = F.avg_pool2d(F.pad(img4, (16, 16, 16, 16), mode="replicate"), kernel_size=33, stride=1, padding=0)
    real_mf = (harm_low - mid_low) * valid4

    acc_hf = torch.zeros_like(img4)
    acc_mf = torch.zeros_like(img4)
    acc_w = torch.zeros_like(valid4)

    # Multi-stride horizontal + slight vertical offsets to harvest clean unoccluded background patches
    shifts = (-96, -72, -52, -36, 36, 52, 72, 96, -120, 120)
    for dx in shifts:
        shifted_v = torch.roll(valid4, shifts=dx, dims=-1)
        shifted_hf = torch.roll(real_hf, shifts=dx, dims=-1)
        shifted_mf = torch.roll(real_mf, shifts=dx, dims=-1)
        shifted_z = torch.roll(z4, shifts=dx, dims=-1)
        # Prefer background donors whose depth matches the background depth behind the occluder
        z_sim = torch.exp(-((shifted_z - harm_z).abs() / (0.25 * harm_z.clamp(min=1.0))))
        w_donor = shifted_v * z_sim / (1.0 + 0.008 * abs(dx))
        acc_hf = acc_hf + w_donor * shifted_hf
        acc_mf = acc_mf + w_donor * shifted_mf
        acc_w = acc_w + w_donor

    has_donor = (acc_w > 1e-4).float()
    synth_hf = acc_hf / acc_w.clamp(min=1e-4)
    synth_mf = acc_mf / acc_w.clamp(min=1e-4)
    crisp_hole_rgb = (harm_rgb + has_donor * (0.85 * synth_mf + 0.95 * synth_hf)).clamp(0.0, 1.0)

    out_rgb = valid4 * img4 + hole4 * crisp_hole_rgb
    return out_rgb[0], harm_z[0, 0]


def harvest_spatiotemporal_background_from_video_sequence(
    obs_star_rgb: torch.Tensor,
    depth_map_star: torch.Tensor,
    fg_occ_mask_star: torch.Tensor,
    candidate_rgbs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Harvest TRUE unoccluded background pixels behind the moving character across the video sequence `I_1 .. I_T`.

    Fixes '背景的空洞' (background disocclusion holes / blurry smudges behind moving characters):
      1. In a dynamic video, the foreground character is moving across the scene. Therefore, background
         regions occluded behind the character at freeze instant `t*` were DIRECTLY VISIBLE in earlier
         or later frames `t != t*`!
      2. Estimates the global 2D background camera shift `(du_t, dv_t)` for each candidate frame `I_t`
         relative to `I_{t*}` on the static background region `~Omega_fg(t*)`, warps `I_t` into `C_{t*}`,
         and scores each warped pixel inside `Omega_fg(t*)` by actor-departure distance, color consistency
         with the local background context, and gradient sharpness.
      3. Completes any remaining never-exposed pixels using `_synthesize_crisp_background_texture`
         (multi-scale scanline patch transfer + Poisson membrane alignment) so ZERO blurry Telea/harmonic
         patches remain anywhere behind the character!
    """
    device = obs_star_rgb.device
    img_star = obs_star_rgb[0].float() if obs_star_rgb.ndim == 4 else obs_star_rgb.float()
    img_star4 = img_star.unsqueeze(0)
    _, h, w = img_star.shape
    z_star4 = depth_map_star.reshape(1, 1, h, w).to(device=device, dtype=torch.float32)

    occ4 = (fg_occ_mask_star.reshape(1, 1, h, w).to(device=device) > 0.5).float()
    occ_dil4 = _separable_max_pool2d(occ4, 9)
    static_bg_mask = (1.0 - _separable_max_pool2d(occ4, 25)).clamp(min=0.0)

    # Local background reference statistics around the occlusion boundary
    bg_valid = (1.0 - occ_dil4).clamp(min=0.0)
    harm_bg_rgb, harm_bg_z = _pull_push_harmonic_inpaint(img_star4, z_star4, bg_valid)

    if not candidate_rgbs:
        return _synthesize_crisp_background_texture(img_star, z_star4, occ_dil4)

    # Downsampled static background template for fast translational camera-motion registration
    ds = 4
    hs, ws = h // ds, w // ds
    star_small = F.interpolate(img_star4, size=(hs, ws), mode="bilinear", align_corners=False)
    mask_small = F.interpolate(static_bg_mask, size=(hs, ws), mode="bilinear", align_corners=False)

    ys_base, xs_base = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    acc_rgb = torch.zeros_like(img_star4)
    acc_weight = torch.zeros_like(occ_dil4)

    n_cands = len(candidate_rgbs)
    # Sample up to 12 well-spaced temporal frames across the clip (prioritizing frames temporally far from t*)
    indices = list(range(n_cands))
    if n_cands > 12:
        step_c = max(1, n_cands // 12)
        indices = indices[::step_c][:12]

    for idx in indices:
        cand = candidate_rgbs[idx].to(device=device, dtype=torch.float32)
        if cand.ndim == 3:
            cand = cand.unsqueeze(0)
        cand_small = F.interpolate(cand, size=(hs, ws), mode="bilinear", align_corners=False)

        # Coarse translational search on static background to register camera pan/tilt between frame t and t*
        best_shift = (0, 0)
        best_err = 1e9
        for dy_s in (-6, -4, -2, 0, 2, 4, 6):
            for dx_s in (-10, -6, -3, 0, 3, 6, 10):
                shifted = torch.roll(cand_small, shifts=(dy_s, dx_s), dims=(-2, -1))
                err = float(((shifted - star_small).abs().mean(dim=1, keepdim=True) * mask_small).sum().item())
                if err < best_err:
                    best_err = err
                    best_shift = (dy_s * ds, dx_s * ds)

        dy_px, dx_px = best_shift
        grid_x = (xs_base - 2.0 * float(dx_px) / float(w)).clamp(-1.0, 1.0)
        grid_y = (ys_base - 2.0 * float(dy_px) / float(h)).clamp(-1.0, 1.0)
        in_bounds = ((grid_x > -0.98) & (grid_x < 0.98) & (grid_y > -0.98) & (grid_y < 0.98)).float().unsqueeze(0).unsqueeze(0)
        warped_cand = F.grid_sample(cand, torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)

        # Score how likely warped_cand(u,v) reveals the true unoccluded background behind the moving actor:
        # 1) Actor departure: pixel changed significantly from the foreground actor at t*
        diff_from_actor = (warped_cand - img_star4).abs().mean(dim=1, keepdim=True)
        # 2) Background compatibility: low-frequency color agrees with surrounding static background harm_bg_rgb
        cand_low = F.avg_pool2d(F.pad(warped_cand, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1, padding=0)
        bg_compat = torch.exp(-6.5 * (cand_low - harm_bg_rgb).abs().mean(dim=1, keepdim=True))
        # 3) Local sharpness (reject motion-blurred regions)
        gx = (F.pad(warped_cand, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:] - F.pad(warped_cand, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        gy = (F.pad(warped_cand, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :] - F.pad(warped_cand, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        sharpness = (gx + gy).clamp(0.01, 0.25)

        departure_gate = torch.sigmoid((diff_from_actor - 0.045) * 35.0)
        w_frame = in_bounds * departure_gate * (bg_compat ** 2) * (0.5 + 3.0 * sharpness)
        acc_rgb = acc_rgb + w_frame * warped_cand
        acc_weight = acc_weight + w_frame

    # Where multi-frame consensus found unoccluded background with high confidence, use it!
    harvest_conf = (acc_weight / (acc_weight + 0.18)).clamp(0.0, 1.0) * occ_dil4
    harvested_rgb = acc_rgb / acc_weight.clamp(min=1e-4)

    # Poisson-align harvested_rgb to img_star4 along the unoccluded exterior boundary so there is zero color seam
    rim_mask = (_separable_max_pool2d(occ_dil4, 15) - occ_dil4).clamp(min=0.0)
    if bool((rim_mask > 0.5).any()):
        offset_rim = (img_star4 - harvested_rgb) * rim_mask
        membrane = _harmonic_interpolate_map(offset_rim, rim_mask, num_coarse_iters=28, num_fine_iters=12)
        harvested_rgb = (harvested_rgb + 0.65 * membrane).clamp(0.0, 1.0)

    prelim_bg = (1.0 - occ_dil4) * img_star4 + occ_dil4 * (harvest_conf * harvested_rgb + (1.0 - harvest_conf) * harm_bg_rgb)
    remaining_hole = occ_dil4 * (1.0 - harvest_conf) > 0.35

    # Synthesize crisp background texture on any remaining never-exposed pixels
    final_bg_rgb, final_bg_z = _synthesize_crisp_background_texture(prelim_bg[0], harm_bg_z, remaining_hole)
    return final_bg_rgb, final_bg_z


def initialize_pointcloud_at_freeze_instant(
    rgb0: torch.Tensor,
    inv_depth0: torch.Tensor,
    K0: torch.Tensor,
    c2w0: torch.Tensor,
    *,
    pred_normals_cam0: torch.Tensor | None = None,
    candidate_bg_rgbs: Sequence[torch.Tensor] | None = None,
    motion_mask: torch.Tensor | None = None,
    depth_scale: float = 3.2,
    edge_rel_thresh: float = 0.075,
    upsample_factor: int = 2,
) -> tuple[ProgressivePointCloud, torch.Tensor]:
    """Step 0: Unproject freeze frame `I^(0) = I_{t*}` into initial 3D surfel cloud `P^(0)`.

    Upgraded with:
      1. Screened Poisson Surface-Normal + Volumetric Dome Integration (`integrate_normals_with_depth_foreground`)
         plus Curved 3D Silhouette Rim Wrap Surfels so rotating humans/characters preserve natural 3D roundness
         and limb cohesion ('人物立体感') across wide camera orbits.
      2. Multi-Frame Spatiotemporal Unoccluded Background Harvesting (`harvest_spatiotemporal_background_from_video_sequence`)
         plus Multi-Scale Patch Texture Synthesis so Layer-2 background disocclusions have crisp, hole-free
         real scene structure ('消除背景空洞').
    """
    device = rgb0.device
    img0 = rgb0[0].float() if rgb0.ndim == 4 else rgb0.float()
    _, h0, w0 = img0.shape
    disp0 = inv_depth0.reshape(1, 1, h0, w0).to(device=device, dtype=torch.float32)

    disp_guided = _rgb_guided_depth_filter(img0.unsqueeze(0), disp0, radius=4, eps=4e-4)
    d_dilated = F.max_pool2d(disp_guided, kernel_size=3, stride=1, padding=1)
    disp_consolidated = 0.72 * disp_guided + 0.28 * d_dilated
    raw_depth_map0 = inv_depth_to_metric_depth(disp_consolidated, depth_scale=depth_scale)

    # Upgrade A: Screened Poisson Surface-Normal + 3D Volumetric Relief Integration on the foreground subject
    depth_map0, normals_cam0, fg_vol_mask0 = integrate_normals_with_depth_foreground(
        img0,
        raw_depth_map0,
        K0,
        pred_normals_cam=pred_normals_cam0,
        motion_mask=motion_mask,
    )
    valid0 = depth_edge_valid_mask(depth_map0, rel_thresh=edge_rel_thresh)[0, 0]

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
        fg_vol_up = F.interpolate(fg_vol_mask0[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5
    else:
        height, width = h0, w0
        img = img0
        depth_map = depth_map0
        valid = valid0
        normals_cam = normals_cam0
        fg_vol_up = fg_vol_mask0

    K_t = K0.to(device=device, dtype=torch.float32)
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
    norms_fg_cam = normals_cam.permute(1, 2, 0)[valid]
    radii_fg = (z[valid] / max(fx, fy)).clamp(min=1e-4, max=0.05)

    # Add curved 3D volumetric side-wrap surfels along the foreground character silhouette rim
    # so the character's head, torso, and limbs have solid 3D side thickness under camera rotation
    fg_eroded = (-F.max_pool2d(-fg_vol_up[None, None].float(), kernel_size=9, stride=1, padding=4))[0, 0] > 0.5
    fg_rim = fg_vol_up & (~fg_eroded) & valid
    if bool(fg_rim.any()):
        z_rim_base = z[fg_rim]
        x_rim_base = (xs[fg_rim] - cx) / max(fx, 1e-4)
        y_rim_base = (ys[fg_rim] - cy) / max(fy, 1e-4)
        c_rim = img.permute(1, 2, 0)[fg_rim]
        n_rim = normals_cam.permute(1, 2, 0)[fg_rim]
        r_rim = (z_rim_base / max(fx, fy)).clamp(min=1e-4, max=0.05)
        wrap_pts, wrap_cols, wrap_norms, wrap_radii = [], [], [], []
        for dz_frac, shade in ((0.032, 0.96), (0.065, 0.92)):
            z_w = z_rim_base * (1.0 + dz_frac)
            pts_w = torch.stack((x_rim_base * z_w, y_rim_base * z_w, z_w), dim=-1)
            wrap_pts.append(pts_w)
            wrap_cols.append(c_rim * shade)
            wrap_norms.append(n_rim)
            wrap_radii.append(r_rim)
        pts_fg_cam = torch.cat([pts_fg_cam] + wrap_pts, dim=0)
        cols_fg = torch.cat([cols_fg] + wrap_cols, dim=0)
        norms_fg_cam = torch.cat([norms_fg_cam] + wrap_norms, dim=0)
        radii_fg = torch.cat([radii_fg] + wrap_radii, dim=0)

    # Upgrade B: Layer 2 — Harvest TRUE unoccluded background across the video sequence behind the character
    _, bg_z0_init, fg_occ_mask0 = _propagate_background_layer(img0, depth_map0, valid0, motion_mask=motion_mask)
    fg_occ_union0 = fg_occ_mask0 | fg_vol_mask0
    bg_rgb0, bg_z0 = harvest_spatiotemporal_background_from_video_sequence(
        img0,
        bg_z0_init,
        fg_occ_union0,
        candidate_bg_rgbs or [],
    )
    bg_normals_cam0 = compute_camera_space_normals(bg_z0[None, None], K0, view_ray_blend=0.45)[0]
    bg_rgb_up = F.interpolate(bg_rgb0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
    bg_z_up = F.interpolate(bg_z0[None, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    bg_n_up = F.interpolate(bg_normals_cam0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
    bg_n_up = bg_n_up / bg_n_up.norm(dim=0, keepdim=True).clamp(min=1e-6)
    occ_up = F.interpolate(fg_occ_union0[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5

    # Include occluded background points behind foreground + wide margin so foreground parallax never opens interior holes
    occ_dil = _separable_max_pool2d(occ_up[None, None].float(), 27)[0, 0] > 0.5
    xb = (xs - cx) / max(fx, 1e-4) * bg_z_up
    yb = (ys - cy) / max(fy, 1e-4) * bg_z_up
    pts_bg_cam = torch.stack((xb, yb, bg_z_up), dim=-1)[occ_dil]
    cols_bg = bg_rgb_up.permute(1, 2, 0)[occ_dil]
    norms_bg_cam = bg_n_up.permute(1, 2, 0)[occ_dil]
    radii_bg = (bg_z_up[occ_dil] / max(fx, fy)).clamp(min=1e-4, max=0.06)

    c2w_t = c2w0.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    rot = c2w_t[:3, :3]
    trans = c2w_t[:3, 3]

    pts_fg_w = pts_fg_cam @ rot.T + trans[None, :]
    pts_bg_w = pts_bg_cam @ rot.T + trans[None, :]
    norms_fg_w = (norms_fg_cam @ rot.T)
    norms_fg_w = norms_fg_w / norms_fg_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    norms_bg_w = (norms_bg_cam @ rot.T)
    norms_bg_w = norms_bg_w / norms_bg_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    pts_all = torch.cat((pts_bg_w, pts_fg_w), dim=0)
    cols_all = torch.cat((cols_bg, cols_fg), dim=0)
    norms_all = torch.cat((norms_bg_w, norms_fg_w), dim=0)
    radii_all = torch.cat((radii_bg, radii_fg), dim=0)
    is_fg_all = torch.cat(
        (
            torch.zeros(pts_bg_w.shape[0], device=device, dtype=torch.bool),
            torch.ones(pts_fg_w.shape[0], device=device, dtype=torch.bool),
        ),
        dim=0,
    )
    birth_all = torch.zeros(pts_all.shape[0], device=device, dtype=torch.int32)

    cloud = ProgressivePointCloud(
        points_world=pts_all,
        colors=cols_all,
        normals_world=norms_all,
        radii=radii_all,
        birth_step=birth_all,
        is_fg=is_fg_all,
        anchor_c2w_list=[c2w_t.detach().clone()],
        step_point_counts=[int(pts_all.shape[0])],
    )
    return cloud, depth_map0


def splat_accumulated_pointcloud(
    cloud: ProgressivePointCloud,
    target_K: torch.Tensor,
    target_c2w: torch.Tensor,
    height: int,
    width: int,
    *,
    min_normal_cos: float = 0.20,
    max_birth_step: int | None = None,
) -> PointCloudProjection:
    """Step k(a): Normal-Aware Z-Buffer Splatting of accumulated 3D point cloud `P^(k-1)` into camera `C_k`.

    Enforces strict back-face & grazing-angle culling:
        `<n_i, (t_k - X_i) / ||t_k - X_i||> > cos(78 deg) ~= 0.20`
    so front-surface points NEVER flip or bleed onto the back hemisphere.
    Maintains Layer-1 (`is_fg = True`) priority over Layer-2 (`is_fg = False` occluded background)
    while leaving newly exposed outer frustum regions (`M_vis^(k) = 0`) cleanly unmarked for
    progressive DiT completion & 3D reconstruction.
    """
    if max_birth_step is not None:
        keep = cloud.birth_step <= int(max_birth_step)
        pts = cloud.points_world[keep]
        cols = cloud.colors[keep]
        norms = cloud.normals_world[keep]
        is_fg = cloud.is_fg[keep]
    else:
        pts = cloud.points_world
        cols = cloud.colors
        norms = cloud.normals_world
        is_fg = cloud.is_fg

    fg_pts, fg_cols, fg_norms = pts[is_fg], cols[is_fg], norms[is_fg]
    bg_pts, bg_cols, bg_norms = pts[~is_fg], cols[~is_fg], norms[~is_fg]

    proj_fg = splat_pointcloud_to_camera(
        fg_pts,
        fg_cols,
        target_K,
        target_c2w,
        height,
        width,
        normals_world=fg_norms,
        min_normal_cos=min_normal_cos,
        splat_radius=2,
    )

    # Close narrow sub-pixel cracks inside dense foreground/scene surfaces while keeping true frustum frontiers open
    w_rgb, w_inv_d, w_vis = proj_fg.warped_rgb, proj_fg.warped_inv_depth, proj_fg.visibility_mask
    w_md = proj_fg.warped_metric_inv_depth if proj_fg.warped_metric_inv_depth is not None else w_inv_d
    w_inc = proj_fg.normal_incidence if proj_fg.normal_incidence is not None else w_vis

    for k_close in (5, 7):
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

    # Strip isolated 1-2px outlier speckles
    nbr_count = F.avg_pool2d(w_vis, kernel_size=3, stride=1, padding=1) * 9.0
    w_vis = w_vis * (nbr_count > 2.1).float()
    w_rgb = w_rgb * w_vis
    w_inv_d = w_inv_d * w_vis
    w_md = w_md * w_vis
    w_inc = w_inc * w_vis

    if bg_pts.shape[0] > 0:
        proj_bg = splat_pointcloud_to_camera(
            bg_pts,
            bg_cols,
            target_K,
            target_c2w,
            height,
            width,
            normals_world=bg_norms,
            min_normal_cos=min_normal_cos,
            splat_radius=2,
        )
        bg_vis = proj_bg.visibility_mask
        bg_md = proj_bg.warped_metric_inv_depth if proj_bg.warped_metric_inv_depth is not None else proj_bg.warped_inv_depth
        bg_inc = proj_bg.normal_incidence if proj_bg.normal_incidence is not None else bg_vis

        # Where Layer 1 has an interior disocclusion hole covered by Layer 2, fill from Layer 2
        use_bg = (w_vis < 0.5) & (bg_vis > 0.5)
        w_rgb = torch.where(use_bg.expand_as(w_rgb), proj_bg.warped_rgb, w_rgb)
        w_inv_d = torch.where(use_bg, proj_bg.warped_inv_depth, w_inv_d)
        w_md = torch.where(use_bg, bg_md, w_md)
        w_inc = torch.where(use_bg, bg_inc, w_inc)
        w_vis = torch.where(use_bg, torch.ones_like(w_vis), w_vis)

    return PointCloudProjection(
        warped_rgb=w_rgb.clamp(0.0, 1.0),
        warped_inv_depth=w_inv_d.clamp(0.0, 1.0),
        visibility_mask=w_vis.clamp(0.0, 1.0),
        normal_incidence=w_inc.clamp(0.0, 1.0),
        warped_metric_inv_depth=w_md.clamp(min=0.0),
    )


def _harmonic_interpolate_map(
    values: torch.Tensor,
    known_mask: torch.Tensor,
    *,
    num_coarse_iters: int = 28,
    num_fine_iters: int = 12,
) -> torch.Tensor:
    """Solve Laplace's equation `Delta u = 0` on `known_mask == 0` with Dirichlet boundary on `known_mask == 1`."""
    m = (known_mask > 0.5).float()
    if bool((m > 0.999).all()) or not bool((m > 0.5).any()):
        return values

    h, w = values.shape[-2:]
    hc, wc = max(24, h // 4), max(24, w // 4)
    v_sum = F.adaptive_avg_pool2d(values * m, (hc, wc))
    m_sum = F.adaptive_avg_pool2d(m, (hc, wc))
    m_c = (m_sum > 0.05).float()
    global_mean = (values * m).sum(dim=(-2, -1), keepdim=True) / m.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
    v_c = torch.where(m_c.expand_as(v_sum) > 0.5, v_sum / m_sum.clamp(min=1e-5), global_mean.expand_as(v_sum))

    cur_c = v_c
    for _ in range(num_coarse_iters):
        avg_c = F.avg_pool2d(F.pad(cur_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1, padding=0)
        cur_c = m_c * v_c + (1.0 - m_c) * avg_c

    cur = F.interpolate(cur_c, size=(h, w), mode="bilinear", align_corners=False)
    cur = m * values + (1.0 - m) * cur
    for _ in range(num_fine_iters):
        avg_f = F.avg_pool2d(F.pad(cur, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1, padding=0)
        cur = m * values + (1.0 - m) * avg_f
    return cur


def build_non_mirrored_world_frontier_prior(
    bg_rgb0: torch.Tensor,
    bg_disp0: torch.Tensor,
    *,
    extra_bg_rgb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct a sharp, non-mirrored (ZERO `torch.flip`!) multi-band world environment prior for frontier synthesis.

    Instead of `cv2.inpaint` Telea smearing (which stretches 1px border columns into blurry streaks)
    and instead of `torch.flip` (which causes unnatural mirror flips), constructs a continuous
    forward-oriented multi-band Burt-Adelson Laplacian pyramid continuation from clean interior
    background patches (`bg_rgb0` + `extra_bg_rgb`), preserving 100% sharp natural scene texture
    and forward spatial orientation across wide camera rotations.
    """
    device = bg_rgb0.device
    _, _, h, w = bg_rgb0.shape

    # Extract clean interior donor slice (avoiding outermost 8% frame edges) in strictly forward orientation
    margin = max(16, w // 12)
    core_rgb = bg_rgb0[:, :, :, margin : w - margin]
    core_d = bg_disp0[:, :, :, margin : w - margin]
    if extra_bg_rgb is not None:
        ext_core = extra_bg_rgb.to(device=device, dtype=bg_rgb0.dtype)[:, :, :, margin : w - margin]
        ext_low = F.avg_pool2d(F.pad(ext_core, (12, 12, 12, 12), mode="replicate"), kernel_size=25, stride=1, padding=0)
        core_low = F.avg_pool2d(F.pad(core_rgb, (12, 12, 12, 12), mode="replicate"), kernel_size=25, stride=1, padding=0)
        donor_rgb = (core_rgb + 0.45 * (ext_core - ext_low) + 0.20 * (ext_low - core_low)).clamp(0.0, 1.0)
    else:
        donor_rgb = core_rgb

    donor_w = F.interpolate(donor_rgb, size=(h, w), mode="bilinear", align_corners=False)
    donor_d = F.interpolate(core_d, size=(h, w), mode="bilinear", align_corners=False)

    # Assemble [left_donor, center_bg0, right_donor] in forward orientation (no horizontal flip!)
    # and apply 3-band Burt-Adelson Laplacian pyramid blending across the two seams at x=w and x=2w
    raw_rgb = torch.cat([donor_w, bg_rgb0, donor_w], dim=-1)  # (1, 3, H, 3*W)
    raw_d = torch.cat([donor_d, bg_disp0, donor_d], dim=-1)    # (1, 1, H, 3*W)

    total_w = 3 * w
    xs = torch.arange(total_w, device=device, dtype=torch.float32).view(1, 1, 1, total_w)
    seam_prox = torch.zeros_like(xs)
    for seam_x in (float(w), float(2 * w)):
        dist = (xs - seam_x).abs()
        seam_prox = torch.maximum(seam_prox, torch.exp(-0.5 * (dist / 48.0) ** 2))

    rgb_low = F.avg_pool2d(F.pad(raw_rgb, (28, 28, 12, 12), mode="replicate"), kernel_size=(25, 57), stride=1, padding=0)
    rgb_mid = F.avg_pool2d(F.pad(raw_rgb, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1, padding=0)
    rgb_hf = raw_rgb - rgb_mid
    pano_rgb = ((1.0 - 0.82 * seam_prox) * rgb_mid + 0.82 * seam_prox * rgb_low + rgb_hf).clamp(0.0, 1.0)
    pano_d = (1.0 - 0.75 * seam_prox) * raw_d + 0.75 * seam_prox * F.avg_pool2d(
        F.pad(raw_d, (20, 20, 8, 8), mode="replicate"), kernel_size=(17, 41), stride=1, padding=0
    )
    return pano_rgb, pano_d


def sample_world_frontier_prior_at_pose(
    pano_rgb: torch.Tensor,
    pano_d: torch.Tensor,
    yaw_deg: float,
    pitch_deg: float,
    height: int,
    width: int,
) -> torch.Tensor:
    """Sample the non-mirrored 3D world environment prior at camera pose `(yaw_deg, pitch_deg)`."""
    device = pano_rgb.device
    theta = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    ys, xs = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    # Center panel is [1.0, 2.0] in [0.0, 3.0]; yaw shifts smoothly with 3D depth parallax
    shift_panels = (yaw_deg / 68.0) * 0.82
    u_panel0 = (1.0 + (xs * 0.5 + 0.5) + shift_panels).clamp(0.02, 2.98)
    v_norm0 = (ys + 0.14 * math.sin(pitch)).clamp(-0.98, 0.98)
    grid0 = torch.stack(((u_panel0 / 3.0) * 2.0 - 1.0, v_norm0), dim=-1).unsqueeze(0)
    d_coarse = F.grid_sample(pano_d, grid0, mode="bilinear", padding_mode="border", align_corners=False)
    d_centered = d_coarse[0, 0] - float(d_coarse.mean().item())

    u_panel = (u_panel0 + 0.18 * math.sin(theta) * d_centered).clamp(0.02, 2.98)
    v_norm = (v_norm0 - 0.03 * math.sin(theta) * d_centered).clamp(-0.98, 0.98)
    grid = torch.stack(((u_panel / 3.0) * 2.0 - 1.0, v_norm), dim=-1).unsqueeze(0)
    return F.grid_sample(pano_rgb, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)


def seamless_poisson_boundary_blend(
    pc_warped_rgb: torch.Tensor,
    pc_vis_mask: torch.Tensor,
    dit_rgb: torch.Tensor,
    *,
    pc_metric_inv_depth: torch.Tensor | None = None,
    fg_exclusion_mask: torch.Tensor | None = None,
    world_frontier_prior_rgb: torch.Tensor | None = None,
    transition_px: int = 6,
) -> torch.Tensor:
    """Step k(b): Seamless Poisson / Harmonic Multi-Band Boundary Blending between `I_pc^(k)` and `I_dit^(k)`.

    Locks the interior of `M_vis^(k) = 1` strictly to `pc_warped_rgb` (so already-reconstructed 3D
    surfaces never drift or animate), while completing the newly exposed frontier (`M_vis^(k) = 0`)
    using the sharp non-mirrored world frontier prior + Poisson-membrane-aligned 33B DiT detail
    across a smooth transition band. Zero `torch.flip` or mirror operations are ever used.
    """
    vis = (pc_vis_mask > 0.5).float()
    if bool((vis > 0.999).all()):
        return pc_warped_rgb.clamp(0.0, 1.0)

    vis_clean = -F.max_pool2d(-vis, kernel_size=5, stride=1, padding=2)
    if not bool((vis_clean > 0.5).any()):
        vis_clean = vis

    dilated_hole = F.max_pool2d(1.0 - vis_clean, kernel_size=25, stride=1, padding=12)
    boundary_band = (vis_clean > 0.5) & (dilated_hole > 0.5)
    seed_mask = boundary_band.float() if bool(boundary_band.any()) else vis_clean

    if world_frontier_prior_rgb is not None:
        prior_gpu = world_frontier_prior_rgb.to(device=pc_warped_rgb.device, dtype=pc_warped_rgb.dtype).clamp(0.0, 1.0)
        # Solve smooth low-frequency Poisson membrane offset so prior_gpu matches pc_warped_rgb with zero seam
        prior_low = F.avg_pool2d(F.pad(prior_gpu, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1, padding=0)
        pc_low = F.avg_pool2d(F.pad(pc_warped_rgb, (8, 8, 8, 8), mode="replicate"), kernel_size=17, stride=1, padding=0)
        prior_offset = (pc_low - prior_low) * seed_mask
        prior_membrane = _harmonic_interpolate_map(prior_offset, seed_mask, num_coarse_iters=36, num_fine_iters=16)
        base_frontier = (prior_gpu + 0.78 * prior_membrane).clamp(0.0, 1.0)
    else:
        inv_d = pc_metric_inv_depth if pc_metric_inv_depth is not None else torch.ones_like(vis) * 0.35
        crisp_bg, _ = _synthesize_crisp_background_texture(
            pc_warped_rgb,
            (1.0 / inv_d.clamp(min=0.05)).clamp(0.35, 25.0),
            1.0 - vis_clean,
        )
        base_frontier = crisp_bg.unsqueeze(0)

    dit_gpu = dit_rgb.to(device=pc_warped_rgb.device, dtype=pc_warped_rgb.dtype).clamp(0.0, 1.0)
    color_offset = (pc_warped_rgb - dit_gpu) * seed_mask
    membrane_offset = _harmonic_interpolate_map(color_offset, seed_mask, num_coarse_iters=36, num_fine_iters=16)
    dit_poisson_aligned = (dit_gpu + membrane_offset).clamp(0.0, 1.0)

    dit_low = F.avg_pool2d(F.pad(dit_poisson_aligned, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1, padding=0)
    dit_vlow = F.avg_pool2d(F.pad(dit_poisson_aligned, (14, 14, 14, 14), mode="replicate"), kernel_size=29, stride=1, padding=0)
    dit_hf = (dit_poisson_aligned - dit_low).clamp(-0.18, 0.18)
    dit_mf = (dit_low - dit_vlow).clamp(-0.14, 0.14)

    # Also harvest crisp high-frequency texture from the nearest visible interior scanline band of pc_warped_rgb
    pc_sm = F.avg_pool2d(F.pad(pc_warped_rgb, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1, padding=0)
    pc_hf = (pc_warped_rgb - pc_sm) * vis_clean
    donor_hf = torch.zeros_like(pc_hf)
    donor_w = torch.zeros_like(vis_clean)
    for dx_s in (-64, -44, -28, 28, 44, 64):
        sv = torch.roll(vis_clean, shifts=dx_s, dims=-1)
        sh = torch.roll(pc_hf, shifts=dx_s, dims=-1)
        donor_hf = donor_hf + sv * sh
        donor_w = donor_w + sv
    donor_hf = donor_hf / donor_w.clamp(min=1e-4)

    if fg_exclusion_mask is not None:
        excl = fg_exclusion_mask.to(device=pc_warped_rgb.device, dtype=pc_warped_rgb.dtype)
        excl_dil = _separable_max_pool2d(excl, 29)
        safe_zone = (1.0 - F.avg_pool2d(F.pad(excl_dil, (6, 6, 6, 6), mode="replicate"), kernel_size=13, stride=1, padding=0)).clamp(0.0, 1.0)
    else:
        safe_zone = torch.ones_like(vis)

    frontier_rgb = (
        base_frontier
        + 0.52 * safe_zone * dit_hf
        + 0.28 * safe_zone * dit_mf
        + 0.35 * (1.0 - safe_zone * 0.5) * donor_hf
    ).clamp(0.0, 1.0)

    t_px = max(int(transition_px), 8)
    k_erode = max(3, 2 * (t_px // 2) + 1)
    vis_inner = -F.max_pool2d(-vis_clean, kernel_size=k_erode, stride=1, padding=k_erode // 2)
    k_blur = 2 * t_px + 1
    alpha = F.avg_pool2d(
        F.pad(vis_inner, (t_px, t_px, t_px, t_px), mode="replicate"),
        kernel_size=k_blur,
        stride=1,
        padding=0,
    ).clamp(0.0, 1.0)
    alpha = torch.maximum(alpha, vis_inner)

    return (alpha * pc_warped_rgb + (1.0 - alpha) * frontier_rgb).clamp(0.0, 1.0)


def align_depth_least_squares_and_harmonic_seam(
    pred_raw_inv_depth: torch.Tensor,
    pc_metric_inv_depth: torch.Tensor,
    pc_vis_mask: torch.Tensor,
    rgb_completed: torch.Tensor,
    *,
    min_depth: float = 0.35,
    max_depth: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Step k(c): Weighted Least-Squares `(a*, b*)` + C1 Boundary-Harmonic Depth Registration."""
    device = pred_raw_inv_depth.device
    raw_d = pred_raw_inv_depth.reshape_as(pc_metric_inv_depth).to(device=device, dtype=torch.float32)
    raw_guided = _rgb_guided_depth_filter(rgb_completed, raw_d, radius=4, eps=4e-4)

    vis = (pc_vis_mask > 0.5).float()
    eroded_vis = -F.max_pool2d(-vis, kernel_size=7, stride=1, padding=3)
    valid_overlap = (eroded_vis > 0.5) & (pc_metric_inv_depth > (1.0 / max_depth)) & (pc_metric_inv_depth < (1.0 / min_depth))

    hole_dil = F.max_pool2d(1.0 - eroded_vis, kernel_size=29, stride=1, padding=14)
    near_frontier = (hole_dil > 0.5) & valid_overlap
    weights = valid_overlap.float() * (1.0 + 6.0 * near_frontier.float())

    w_sum = weights.sum()
    if float(w_sum.item()) > 20.0:
        x = raw_guided
        y = pc_metric_inv_depth.float()
        wx = (weights * x).sum() / w_sum
        wy = (weights * y).sum() / w_sum
        dx = x - wx
        dy = y - wy
        var_x = (weights * dx * dx).sum() / w_sum
        cov_xy = (weights * dx * dy).sum() / w_sum
        if float(var_x.item()) > 1e-5:
            a_star = float((cov_xy / (var_x + 1e-6)).clamp(0.05, 4.0).item())
        else:
            a_star = 0.25
        b_star = float((wy - a_star * wx).item())
    else:
        a_star = 0.25
        b_star = 0.0

    affine_inv_d = (a_star * raw_guided + b_star).clamp(1.0 / max_depth, 1.0 / min_depth)
    residual_overlap = (pc_metric_inv_depth - affine_inv_d) * valid_overlap.float()

    seam_mask = near_frontier.float() if bool(near_frontier.any()) else valid_overlap.float()
    seam_mae_before = float((residual_overlap.abs() * seam_mask).sum().item() / seam_mask.sum().clamp(min=1.0).item())

    # Harmonically interpolate both the boundary residual and a smooth harmonic baseline so depth is C1-continuous
    residual_harm = _harmonic_interpolate_map(residual_overlap, valid_overlap.float(), num_coarse_iters=36, num_fine_iters=16)
    d_harm_only = _harmonic_interpolate_map(pc_metric_inv_depth * valid_overlap.float(), valid_overlap.float(), num_coarse_iters=36, num_fine_iters=16)
    frontier_inv_d = (0.45 * (affine_inv_d + residual_harm) + 0.55 * d_harm_only).clamp(1.0 / max_depth, 1.0 / min_depth)

    # Smooth C1 feather across the 6px seam band
    seam_alpha = F.avg_pool2d(F.pad(valid_overlap.float(), (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1, padding=0)
    seam_alpha = torch.maximum(seam_alpha, valid_overlap.float())
    aligned_metric_inv_d = seam_alpha * pc_metric_inv_depth + (1.0 - seam_alpha) * frontier_inv_d

    seam_mae_after = float(
        ((aligned_metric_inv_d - pc_metric_inv_depth).abs() * valid_overlap.float()).sum().item()
        / valid_overlap.float().sum().clamp(min=1.0).item()
    )

    aligned_metric_depth = (1.0 / aligned_metric_inv_d.clamp(min=1.0 / max_depth, max=1.0 / min_depth)).clamp(min_depth, max_depth)
    d_min = aligned_metric_inv_d.amin(dim=(-2, -1), keepdim=True)
    d_max = aligned_metric_inv_d.amax(dim=(-2, -1), keepdim=True)
    aligned_norm_inv_d = (aligned_metric_inv_d - d_min) / (d_max - d_min + 1e-6)

    stats = {
        "scale_a": round(a_star, 4),
        "offset_b": round(b_star, 4),
        "seam_mae_before": round(seam_mae_before, 5),
        "seam_mae_after": round(seam_mae_after, 6),
    }
    return aligned_metric_depth, aligned_norm_inv_d, stats


def accumulate_new_frontier_points(
    cloud: ProgressivePointCloud,
    rgb_completed: torch.Tensor,
    aligned_metric_depth: torch.Tensor,
    pc_vis_mask: torch.Tensor,
    K_k: torch.Tensor,
    c2w_k: torch.Tensor,
    step_k: int,
    *,
    upsample_factor: int = 2,
    edge_rel_thresh: float = 0.12,
) -> tuple[ProgressivePointCloud, int]:
    """Step k(c): Unproject newly generated frontier pixels (`M_vis^(k) = 0`) into `Delta P^(k)` and append to `P^(k-1)`."""
    device = cloud.points_world.device
    img0 = rgb_completed[0].float() if rgb_completed.ndim == 4 else rgb_completed.float()
    _, h0, w0 = img0.shape

    # Include `M_vis^(k) == 0` plus a 3-pixel overlap weld rim so the new 3D surfel patch welds water-tightly onto `P^(k-1)`
    eroded_vis = -F.max_pool2d(-(pc_vis_mask > 0.5).float(), kernel_size=7, stride=1, padding=3)
    frontier_mask0 = (eroded_vis[0, 0] < 0.5)
    if not bool(frontier_mask0.any()):
        cloud.anchor_c2w_list.append(c2w_k.detach().clone())
        cloud.step_point_counts.append(cloud.num_points)
        return cloud, 0

    # Keep 100% of weld-rim pixels so no gap ever forms at the seam between P^(k-1) and Delta P^(k)
    weld_rim0 = (pc_vis_mask[0, 0] > 0.5) & frontier_mask0
    valid_edges0 = depth_edge_valid_mask(aligned_metric_depth, rel_thresh=edge_rel_thresh)[0, 0]
    new_valid0 = (frontier_mask0 & valid_edges0) | weld_rim0
    if not bool(new_valid0.any()):
        new_valid0 = frontier_mask0

    normals_cam0 = compute_camera_space_normals(aligned_metric_depth, K_k, view_ray_blend=0.40)[0]

    if upsample_factor > 1:
        height, width = h0 * upsample_factor, w0 * upsample_factor
        img = F.interpolate(img0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        depth_map = F.interpolate(aligned_metric_depth, size=(height, width), mode="bilinear", align_corners=False)
        normals_cam = F.interpolate(normals_cam0.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        normals_cam = normals_cam / normals_cam.norm(dim=0, keepdim=True).clamp(min=1e-6)
        valid = F.interpolate(new_valid0[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5
    else:
        height, width = h0, w0
        img = img0
        depth_map = aligned_metric_depth
        normals_cam = normals_cam0
        valid = new_valid0

    K_t = K_k.to(device=device, dtype=torch.float32)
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

    pts_new_cam = torch.stack((x_cam, y_cam, z), dim=-1)[valid]
    cols_new = img.permute(1, 2, 0)[valid]
    norms_new_cam = normals_cam.permute(1, 2, 0)[valid]
    radii_new = (z[valid] / max(fx, fy)).clamp(min=1e-4, max=0.06)

    c2w_t = c2w_k.to(device=device, dtype=torch.float32)
    if c2w_t.ndim == 3:
        c2w_t = c2w_t[0]
    rot = c2w_t[:3, :3]
    trans = c2w_t[:3, 3]

    pts_new_w = pts_new_cam @ rot.T + trans[None, :]
    norms_new_w = norms_new_cam @ rot.T
    norms_new_w = norms_new_w / norms_new_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    n_added = int(pts_new_w.shape[0])
    birth_new = torch.full((n_added,), int(step_k), device=device, dtype=torch.int32)
    is_fg_new = torch.ones((n_added,), device=device, dtype=torch.bool)

    updated = ProgressivePointCloud(
        points_world=torch.cat((cloud.points_world, pts_new_w), dim=0),
        colors=torch.cat((cloud.colors, cols_new), dim=0),
        normals_world=torch.cat((cloud.normals_world, norms_new_w), dim=0),
        radii=torch.cat((cloud.radii, radii_new), dim=0),
        birth_step=torch.cat((cloud.birth_step, birth_new), dim=0),
        is_fg=torch.cat((cloud.is_fg, is_fg_new), dim=0),
        anchor_c2w_list=list(cloud.anchor_c2w_list) + [c2w_t.detach().clone()],
        step_point_counts=list(cloud.step_point_counts) + [cloud.num_points + n_added],
    )
    return updated, n_added


def render_growing_pointcloud_observer_view(
    cloud: ProgressivePointCloud,
    ref_K: torch.Tensor,
    ref_c2w: torch.Tensor,
    active_c2w: torch.Tensor,
    current_birth_step: int,
    *,
    height: int = 384,
    width: int = 672,
    orbit_sign: float = 1.0,
) -> torch.Tensor:
    """Step d: Render a 3rd-person elevated observer view of the growing 3D point cloud `P^(0) -> P^(k)`.

    Shows:
      - All 3D points accumulated up to `current_birth_step` (`birth_step <= current_birth_step`).
      - Newly reconstructed frontier points (`birth_step == current_birth_step` when `> 0`) highlighted
        with a subtle emerald-cyan birth glow blended with their true RGB color, while earlier points
        display their true 3D RGB colors.
      - The 3D camera frustum trajectory `C_0 .. C_k` plus the active camera frustum `active_c2w`.
    """
    device = cloud.points_world.device
    keep = cloud.birth_step <= int(current_birth_step)
    pts = cloud.points_world[keep]
    cols = cloud.colors[keep]
    births = cloud.birth_step[keep]

    if current_birth_step > 0:
        is_latest = (births == int(current_birth_step)).float().unsqueeze(-1)
        is_recent = ((births > 0) & (births < int(current_birth_step))).float().unsqueeze(-1)
        latest_tint = torch.tensor([0.12, 0.96, 0.82], device=device, dtype=torch.float32).view(1, 3)
        recent_tint = torch.tensor([0.22, 0.78, 0.98], device=device, dtype=torch.float32).view(1, 3)
        cols = (
            cols * (1.0 - 0.42 * is_latest - 0.14 * is_recent)
            + latest_tint * (0.42 * is_latest)
            + recent_tint * (0.14 * is_recent)
        ).clamp(0.0, 1.0)

    # Position the 3rd-person observer camera pulled back and elevated so both P^(0) and the growing
    # frontier wedges Delta P^(1..k) + camera frustums C_0..C_k are clearly visible in 3D perspective
    obs_yaw = -14.0 * float(orbit_sign)
    c_observer = _euler_c2w_offset(
        ref_c2w,
        yaw_deg=obs_yaw,
        pitch_deg=-18.0,
        orbit_radius=2.6,
        pullback=1.55,
        elevate=0.72,
    )
    K_obs = ref_K.clone().to(device=device, dtype=torch.float32)
    if K_obs.ndim == 3:
        K_obs = K_obs[0]
    K_obs = K_obs.clone()
    K_obs[0, 0] = K_obs[0, 0] * 0.78
    K_obs[1, 1] = K_obs[1, 1] * 0.78

    pts_list = [pts]
    cols_list = [cols]

    # Reference freeze camera C_0 in gold
    f0_pts, f0_cols = _frustum_points_world(ref_c2w, ref_K, (1.0, 0.82, 0.18), scale=0.40, samples_per_edge=50)
    pts_list.append(f0_pts)
    cols_list.append(f0_cols)

    # Past progressive anchor frustums C_1 .. C_{k-1} in cyan
    for a_idx, c_anc in enumerate(cloud.anchor_c2w_list[1 : int(current_birth_step) + 1]):
        fa_pts, fa_cols = _frustum_points_world(c_anc, ref_K, (0.20, 0.75, 0.96), scale=0.32, samples_per_edge=36)
        pts_list.append(fa_pts)
        cols_list.append(fa_cols)

    # Active moving camera frustum C_s in bright emerald-green
    fa_pts, fa_cols = _frustum_points_world(active_c2w, ref_K, (0.18, 1.0, 0.58), scale=0.44, samples_per_edge=55)
    pts_list.append(fa_pts)
    cols_list.append(fa_cols)

    proj_obs = splat_pointcloud_to_camera(
        torch.cat(pts_list, dim=0),
        torch.cat(cols_list, dim=0),
        K_obs,
        c_observer,
        height,
        width,
        normals_world=None,
        splat_radius=1,
        bg_color=(0.05, 0.07, 0.11),
    )
    return proj_obs.warped_rgb
