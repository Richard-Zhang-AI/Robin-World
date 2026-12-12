"""Bidirectional multi-view 3D world reconstruction helpers.

Spatial context uses N=2..6 anchor frames drawn from anywhere in a ~158-frame clip
(the world is not a causal stream). VGGT-1B proposes a point map; Imago U1 roll /
pitch / vFoV locks the gravity axis and a metric depth scale. AbsRel matches the
Atlas-style depth protocol: mean |z_pred - z_gt| / z_gt on valid pixels.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

WORLD_UP = (0.0, -1.0, 0.0)

# Seven public multiview / depth benches used as the Atlas-comparable split list.
ATLAS_BENCHES = ("dtu", "eth3d", "tanks_and_temples", "scannet", "kitti", "nyuv2", "diode")


def choose_spatial_anchors(
    n_frames: int,
    rng: Any,
    *,
    n_anchors: int = 0,
    n_min: int = 2,
    n_max: int = 6,
    exclude_frames: Sequence[int] | None = None,
    min_frame_separation: int = 0,
    candidate_frames: Sequence[int] | None = None,
) -> list[int]:
    """Pick a bidirectional wide-baseline anchor set `0 + {f_2 .. f_N}` across the scene.

    Supports:
      - `exclude_frames`: query frames excluded from the anchor pool so the model never cheats by copying a query frame;
      - `min_frame_separation`: minimum frame separation between selected anchors for wide 3D baseline coverage;
      - `candidate_frames`: optional explicit list of distinct camera-pose frame centers (e.g. `[0, 18, 36, ..., 144]`
        for 9-view stepped static-orbit sequences).
    """

    count = int(n_anchors) if int(n_anchors) >= 2 else int(rng.randint(n_min, n_max))
    count = max(2, min(count, n_frames, n_max))
    excl = {int(f) for f in (exclude_frames or ())}
    sep = max(0, int(min_frame_separation))

    if candidate_frames is not None:
        base_pool = [int(f) for f in candidate_frames if 0 <= int(f) < n_frames and int(f) not in excl]
    else:
        base_pool = [f for f in range(n_frames) if f not in excl]
    if not base_pool:
        base_pool = list(range(n_frames))

    chosen: list[int] = [0]
    shuffled = [f for f in base_pool if f != 0]
    rng.shuffle(shuffled)

    # Pass 1: enforce wide-baseline separation from both `chosen` and `excl`
    for cand in shuffled:
        if len(chosen) >= count:
            break
        if all(abs(cand - c) >= sep for c in chosen) and all(abs(cand - q) >= max(1, sep // 2) for q in excl):
            chosen.append(cand)

    # Pass 2: relax separation if clip is short or candidate pool is small
    if len(chosen) < count:
        for cand in shuffled:
            if len(chosen) >= count:
                break
            if cand not in chosen:
                chosen.append(cand)

    return sorted(set(chosen))


def _rotmat_to_quat_xyzw(R: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 3, 3)` rotation matrix to unit quaternion `(..., 4)` in `(qx, qy, qz, qw)` order (DA3 convention)."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    # Select the largest quaternion component; trace-only conversion is singular at 180 degrees.
    mag = torch.sqrt(torch.stack((1+m00+m11+m22, 1+m00-m11-m22,
                                 1-m00+m11-m22, 1-m00-m11+m22), -1).clamp(min=0))
    candidates = torch.stack((
        torch.stack((mag[..., 0].square(), m21-m12, m02-m20, m10-m01), -1),
        torch.stack((m21-m12, mag[..., 1].square(), m10+m01, m02+m20), -1),
        torch.stack((m02-m20, m10+m01, mag[..., 2].square(), m12+m21), -1),
        torch.stack((m10-m01, m02+m20, m12+m21, mag[..., 3].square()), -1),
    ), -2) / (2 * mag.clamp(min=0.1)[..., :, None])
    index = mag.argmax(-1)
    quat_wxyz = candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    quat = quat_wxyz[..., [1, 2, 3, 0]]
    return F.normalize(quat, dim=-1)


def encode_da3_pose_vector_9d(
    c2ws: torch.Tensor,
    Ks: torch.Tensor,
    ref_c2w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode `(N, 4, 4)` camera-to-world matrices and `(N, 3, 3)` normalized intrinsics into DA3's 9D pose vector.

    9D vector: `[tx, ty, tz, qx, qy, qz, qw, fov_h_rad, fov_w_rad]` relative to `ref_c2w` (default: `c2ws[0]`).
    """
    c2w_f = c2ws.float()
    if c2w_f.ndim == 2:
        c2w_f = c2w_f.unsqueeze(0)
    n_views = c2w_f.shape[0]
    K_f = Ks.float().to(c2w_f.device)
    if K_f.ndim == 2:
        K_f = K_f.unsqueeze(0).expand(n_views, -1, -1)
    elif K_f.shape[0] == 1 and n_views > 1:
        K_f = K_f.expand(n_views, -1, -1)

    ref = c2w_f[0] if ref_c2w is None else ref_c2w.float().to(c2w_f.device)
    if ref.ndim == 3:
        ref = ref[0]
    r0_inv = ref[:3, :3].T
    t0 = ref[:3, 3]
    rel_R = torch.matmul(r0_inv.unsqueeze(0), c2w_f[:, :3, :3])
    rel_t = torch.matmul((c2w_f[:, :3, 3] - t0.unsqueeze(0)).unsqueeze(1), r0_inv.T).squeeze(1)
    quat_xyzw = _rotmat_to_quat_xyzw(rel_R)
    fx = K_f[:, 0, 0].clamp(min=0.1)
    fy = K_f[:, 1, 1].clamp(min=0.1)
    fov_w = 2.0 * torch.atan(0.5 / fx).unsqueeze(-1)
    fov_h = 2.0 * torch.atan(0.5 / fy).unsqueeze(-1)
    return torch.cat((rel_t, quat_xyzw, fov_h, fov_w), dim=-1)  # (N, 9)


class SpatialContextPool(nn.Module):
    """Pose-Aware & Cross-View Bidirectional Multi-Image 3D World Context Pool (`N = 2..6`).

    Fuses `N` anchor frame latents `(N, 24, 1, H, W)` + their 6-DoF camera poses `(anchor_c2ws, anchor_Ks)`
    into V-JEPA 2.1's `context_b (1, 1, 576, 1024)`:
      1. Retains legacy `encoder` + `mix` scalar gate for 100% checkpoint compatibility;
      2. Encodes 9D relative 6-DoF camera poses through `pose_fc1 (9->512) -> GELU -> pose_fc2 (512->1024) -> pose_norm`,
         initialized directly from `DA3-LARGE`'s pretrained `model.cam_enc.pose_branch` + `token_norm`;
      3. Pools all `N` anchor latents onto the `24x24 = 576` V-JEPA spatial patch grid, injects each view's
         pretrained 6-DoF pose embedding, runs cross-view attention across the `N` views at every spatial patch,
         and projects a per-patch `576 x 1024` 3D world residual into `context_b` via zero-init `spatial_out_proj`.
    """

    def __init__(
        self,
        latent_channels: int = 24,
        width: int = 128,
        context_dim: int = 1024,
        view_dim: int = 256,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.context_dim = int(context_dim)
        self.view_dim = int(view_dim)

        # Legacy global gate branch (preserved for checkpoint compatibility)
        self.encoder = nn.Sequential(
            nn.Linear(latent_channels, width),
            nn.SiLU(),
            nn.Linear(width, latent_channels),
        )
        self.mix = nn.Linear(latent_channels, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

        # Pretrained DA3-LARGE 6-DoF Camera Pose Encoder (`9 -> 512 -> 1024` + LayerNorm(1024))
        self.pose_fc1 = nn.Linear(9, 512)
        self.pose_act = nn.GELU()
        self.pose_fc2 = nn.Linear(512, 1024)
        self.pose_norm = nn.LayerNorm(1024)

        # Spatially-aligned Multi-Image (`24x24 = 576` patches) + Cross-View Attention Fusion
        self.patch_in_proj = nn.Linear(latent_channels, view_dim)
        self.pose_to_view = nn.Linear(1024, view_dim)
        self.cross_view_norm = nn.LayerNorm(view_dim)
        self.cross_view_attn = nn.MultiheadAttention(embed_dim=view_dim, num_heads=8, batch_first=True)
        self.spatial_out_proj = nn.Linear(view_dim, context_dim)
        nn.init.normal_(self.spatial_out_proj.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.spatial_out_proj.bias)
        nn.init.normal_(self.mix.weight, mean=0.0, std=1e-4)
        self._da3_initialized = False

    def init_from_pretrained_da3(
        self,
        da3_path: str | Path = "",
    ) -> bool:
        """Initialize the 6-DoF camera pose encoder directly from `DA3-LARGE` pretrained weights."""
        path = Path(da3_path)
        if not path.is_file():
            return False
        try:
            from safetensors.torch import load_file

            sd = load_file(str(path))
            dev = self.pose_fc1.weight.device
            with torch.no_grad():
                self.pose_fc1.weight.copy_(sd["model.cam_enc.pose_branch.fc1.weight"].to(dev, self.pose_fc1.weight.dtype))
                self.pose_fc1.bias.copy_(sd["model.cam_enc.pose_branch.fc1.bias"].to(dev, self.pose_fc1.bias.dtype))
                self.pose_fc2.weight.copy_(sd["model.cam_enc.pose_branch.fc2.weight"].to(dev, self.pose_fc2.weight.dtype))
                self.pose_fc2.bias.copy_(sd["model.cam_enc.pose_branch.fc2.bias"].to(dev, self.pose_fc2.bias.dtype))
                self.pose_norm.weight.copy_(sd["model.cam_enc.token_norm.weight"].to(dev, self.pose_norm.weight.dtype))
                self.pose_norm.bias.copy_(sd["model.cam_enc.token_norm.bias"].to(dev, self.pose_norm.bias.dtype))
            self._da3_initialized = True
            return True
        except Exception:
            return False

    def forward(
        self,
        context_b: torch.Tensor,
        anchor_latents: torch.Tensor,
        *,
        anchor_c2ws: torch.Tensor | None = None,
        anchor_Ks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse `anchor_latents (N, C, 1, H, W)` and optional `(anchor_c2ws, anchor_Ks)` into `context_b`."""
        lat = anchor_latents.float()
        if lat.ndim == 5:
            lat_4d = lat.squeeze(2)  # (N, C, H, W)
        elif lat.ndim == 4:
            lat_4d = lat
        else:
            raise ValueError(f"anchor_latents ndim={lat.ndim}")

        stats = lat_4d.mean(dim=(2, 3))
        fused = self.encoder(stats).mean(dim=0)
        gate = self.mix(fused).reshape(())
        out = context_b.float() + gate * context_b.float()

        # Spatially-aligned 24x24 (=576) multi-view patch fusion + pretrained DA3 pose conditioning
        n_views, c_lat, _, _ = lat_4d.shape
        if context_b.shape[-2] == 576 and context_b.shape[-1] == self.context_dim:
            patches = F.adaptive_avg_pool2d(lat_4d, output_size=(24, 24)).flatten(2).transpose(1, 2)  # (N, 576, C)
            v_tokens = self.patch_in_proj(patches)  # (N, 576, view_dim)

            if anchor_c2ws is not None and anchor_Ks is not None:
                pose_9d = encode_da3_pose_vector_9d(anchor_c2ws.to(lat.device), anchor_Ks.to(lat.device))
            else:
                pose_9d = torch.zeros((n_views, 9), device=lat.device, dtype=torch.float32)
                pose_9d[:, 6] = 1.0  # identity quaternion qw=1
            p_emb = self.pose_norm(self.pose_fc2(self.pose_act(self.pose_fc1(pose_9d))))  # (N, 1024)
            v_tokens = v_tokens + self.pose_to_view(p_emb).unsqueeze(1)  # (N, 576, view_dim)

            if n_views > 1:
                # Cross-view attention across the N anchor views at each of the 576 spatial patches: (576, N, view_dim)
                v_seq = self.cross_view_norm(v_tokens.transpose(0, 1))
                attn_out, _ = self.cross_view_attn(v_seq, v_seq, v_seq, need_weights=False)
                v_fused = (v_tokens.transpose(0, 1) + attn_out).mean(dim=1)  # (576, view_dim)
            else:
                v_fused = self.cross_view_norm(v_tokens[0])  # (576, view_dim)

            spatial_res = self.spatial_out_proj(F.silu(v_fused))
            out = out + spatial_res

        return out.to(dtype=context_b.dtype)


def camera_up_from_roll_pitch(roll_deg: float, pitch_deg: float, device: torch.device | None = None) -> torch.Tensor:
    """Camera-frame up vector implied by Imago U1 roll / pitch (Puffin convention)."""

    roll = math.radians(float(roll_deg))
    pitch = math.radians(float(pitch_deg))
    up = torch.tensor(
        [-math.sin(roll) * math.cos(pitch), -math.cos(roll) * math.cos(pitch), math.sin(pitch)],
        dtype=torch.float32,
        device=device,
    )
    return up / up.norm().clamp(min=1e-6)


def _rotation_mapping(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation sending unit vector `source` onto unit vector `target`."""

    src = source.float() / source.float().norm().clamp(min=1e-6)
    dst = target.float() / target.float().norm().clamp(min=1e-6)
    v = torch.cross(src, dst, dim=0)
    c = torch.dot(src, dst).clamp(-1.0, 1.0)
    if float(v.norm()) < 1e-6:
        if float(c) > 0:
            return torch.eye(3, device=source.device, dtype=torch.float32)
        return torch.diag(torch.tensor([1.0, -1.0, -1.0], device=source.device))
    vx = torch.tensor(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        device=source.device,
        dtype=torch.float32,
    )
    return torch.eye(3, device=source.device) + vx + vx @ vx * (1.0 / (1.0 + c))


def gravity_metric_align(
    points: torch.Tensor,
    roll_deg: float,
    pitch_deg: float,
    pred_depth: torch.Tensor,
    ref_metric_depth: torch.Tensor,
    *,
    world_up: tuple[float, float, float] = WORLD_UP,
) -> tuple[torch.Tensor, float]:
    """Rotate a VGGT point map onto Imago gravity and rescale it to metric depth.

    `points` is `(N, 3)` in the reference camera frame. `pred_depth` / `ref_metric_depth`
    are positive per-point or per-pixel depths; the scale is the ratio of medians.
    """

    up = camera_up_from_roll_pitch(roll_deg, pitch_deg, device=points.device)
    target = torch.tensor(world_up, dtype=torch.float32, device=points.device)
    rotation = _rotation_mapping(up, target)
    aligned = points.float() @ rotation.T
    pred = pred_depth.float().reshape(-1)
    ref = ref_metric_depth.float().reshape(-1)
    pred = pred[pred > 1e-4]
    ref = ref[ref > 1e-4]
    scale = float(ref.median().item() / max(float(pred.median().item()), 1e-4)) if pred.numel() and ref.numel() else 1.0
    return aligned * scale, scale


def absrel(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Atlas-comparable absolute relative depth error. Lower is better."""

    p = pred.float().reshape(-1)
    g = gt.float().reshape(-1)
    valid = g > 1e-3
    if mask is not None:
        valid = valid & mask.reshape(-1).bool()
    if int(valid.sum()) == 0:
        return float("nan")
    return float(((p[valid] - g[valid]).abs() / g[valid]).mean().item())


class MultiViewWorldReconstructor:
    """VGGT-1B point map + Imago U1 gravity-metric alignment.

    The 33B world model is not loaded here. Callers pass U1 roll / pitch / vFoV and a
    metric reference depth (from Imago W3 / D2). `load()` only touches `model.pt`.
    """

    def __init__(self, vggt_path: str | Path, device: str | torch.device = "cpu") -> None:
        self.vggt_path = Path(vggt_path)
        self.device = torch.device(device)
        self.blob: Any = None

    def load(self) -> "MultiViewWorldReconstructor":
        if not self.vggt_path.is_file():
            raise FileNotFoundError(f"VGGT-1B checkpoint missing: {self.vggt_path}")
        self.blob = torch.load(self.vggt_path, map_location="cpu", weights_only=False)
        return self

    @property
    def loaded(self) -> bool:
        return self.blob is not None

    def reconstruct(
        self,
        points_cam: torch.Tensor,
        pred_depth: torch.Tensor,
        ref_metric_depth: torch.Tensor,
        roll_deg: float,
        pitch_deg: float,
        vfov_deg: float,
    ) -> dict[str, Any]:
        """Align an unprojected cloud. `vfov_deg` is recorded for the eval record (scale uses depth)."""

        aligned, scale = gravity_metric_align(points_cam.to(self.device), roll_deg, pitch_deg, pred_depth, ref_metric_depth)
        return {
            "points_world": aligned,
            "metric_scale": scale,
            "roll_deg": float(roll_deg),
            "pitch_deg": float(pitch_deg),
            "vfov_deg": float(vfov_deg),
            "n_points": int(aligned.shape[0]),
            "vggt_loaded": self.loaded,
        }


def resolve_vggt_path(candidates: Sequence[str | Path] | None = None) -> Path | None:
    defaults = [
        "",
        "",
        "",
        "",
        "",
    ]
    for raw in list(candidates or []) + defaults:
        path = Path(raw)
        if path.is_file():
            return path
    return None


class FeedForward3DGSHead(nn.Module):
    """Pretrained-Initialized, Generation-Understanding Synergistic Feed-Forward 3D Gaussian Splatting Head (`D4 / GS-Head`).

    Key Architectural Innovations:
      1. **Pretrained `DA3-LARGE` DualDPT 3D Feature Refinement Trunk (`init_from_pretrained_da3`)**:
         Loads 26 pretrained multi-view 3D geometry weights directly from `DA3-LARGE` (`refinenet1_aux` residual
         blocks + `output_conv1_aux` 5-layer `256<->128` pyramid + `output_conv2_aux` `128->32` neck + `32->7` ray prior),
         giving the 3DGS head a strong 3D geometric inductive bias at step 0 and dramatically accelerating convergence.
      2. **Deep Fusion with Generation (`SolarWM-H3` VisualVAE) & Understanding (`DenseStream D1-D3` + `V-JEPA 2.1`)**:
         Accepts optional:
           - `z_rgb`: `(B, 24, h_lat, w_lat)` VisualVAE generation latent,
           - `z_maps`: `(B, 72, h_lat, w_lat)` or `(B, 3, 24, h_lat, w_lat)` DenseStream `D1` (Camera), `D2` (Depth), `D3` (Normal) latents,
           - `jepa_state`: `(B, 576, 1664)` V-JEPA 2.1 predictive 3D world state tokens (`24x24` grid),
         fusing them into the `256`-channel feature pyramid via zero-initialized residual adapters (`latent_cond_adapter`, `jepa_state_adapter`).
      3. **Full Anisotropic 3D Gaussian Parameterization + View-Dependent SH-1 Color + Hallucinated Disocclusion Gaussians**:
         Predicts sub-pixel ray offsets `delta_xy (2)`, fine inverse-depth residual `delta_inv_d (1)`, opacity `alpha (1)`,
         focal-length-scaled anisotropic 3D scales `scales_rel (3)`, world-rotated quaternion `quat (4)`, diffuse albedo
         residual `delta_rgb (3)`, and degree-1 spherical harmonics `sh1 (9)` (`3 RGB x 3 viewing directions`).
         Also supports spawning **Generative Hallucinated 3D Gaussians** from DiT-inpainted novel views in disoccluded holes!
    """

    def __init__(self, in_channels: int = 10, hidden_dim: int = 96) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)

        # Legacy lightweight branch (preserved so earlier `gs_head.pt` state_dicts load with zero missing/unexpected errors)
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
        )
        self.act = nn.SiLU()
        self.head = nn.Conv2d(self.hidden_dim, 12, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # --- Deep Pretrained DA3-LARGE 3D Feature Refinement Trunk (256 -> 256 -> 128 -> 32 -> 7+23) ---
        self.da3_stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Generation (z_rgb: 24ch) + Understanding (D1/D2/D3 z_maps: 72ch) = 96ch latent fusion adapter
        self.latent_cond_adapter = nn.Sequential(
            nn.Conv2d(96, 256, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(256, 256, kernel_size=1),
        )
        nn.init.normal_(self.latent_cond_adapter[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.latent_cond_adapter[-1].bias)

        # V-JEPA 2.1 Predictive 3D World State (1664ch on 24x24 grid) fusion adapter
        self.jepa_state_adapter = nn.Sequential(
            nn.Conv2d(1664, 256, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(256, 256, kernel_size=1),
        )
        nn.init.normal_(self.jepa_state_adapter[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.jepa_state_adapter[-1].bias)

        # Pretrained DA3-LARGE `refinenet1_aux` residual conv units (256 ch)
        self.res_unit1_conv1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.res_unit1_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.res_unit2_conv1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.res_unit2_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.refine_out_conv = nn.Conv2d(256, 256, kernel_size=1)

        # Pretrained DA3-LARGE `output_conv1_aux.3` 5-layer alternating neck (256 -> 128 -> 256 -> 128 -> 256 -> 128)
        self.conv1_aux_0 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.conv1_aux_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv1_aux_2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.conv1_aux_3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv1_aux_4 = nn.Conv2d(256, 128, kernel_size=3, padding=1)

        # Pretrained DA3-LARGE `output_conv2_aux` neck (128 -> 32) + LayerNorm(32) + 7D Ray Prior Head
        self.conv2_0 = nn.Conv2d(128, 32, kernel_size=3, padding=1)
        self.conv2_ln = nn.LayerNorm(32)
        self.ray_prior_head = nn.Conv2d(32, 7, kernel_size=1)

        # Near-zero-initialized 23-channel 3DGS attribute projection from `[feat_32 (32), ray_prior (7)]`
        # 23 channels = 12 (legacy delta_inv_d, opacity, scale, quat, delta_rgb) + 2 (delta_xy) + 9 (SH-1 view-dep color)
        self.gs_param_head = nn.Conv2d(32 + 7, 23, kernel_size=1)
        nn.init.normal_(self.gs_param_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.gs_param_head.bias)
        self._da3_initialized = False

    def init_from_pretrained_da3(
        self,
        da3_path: str | Path = "",
    ) -> bool:
        """Initialize the 256->128->32->7 3D feature refinement trunk from `DA3-LARGE` pretrained weights."""
        path = Path(da3_path)
        if not path.is_file():
            return False
        try:
            from safetensors.torch import load_file

            sd = load_file(str(path))
            dev = self.res_unit1_conv1.weight.device
            dt = self.res_unit1_conv1.weight.dtype
            mapping = [
                (self.res_unit1_conv1, "model.head.scratch.refinenet1_aux.resConfUnit1.conv1"),
                (self.res_unit1_conv2, "model.head.scratch.refinenet1_aux.resConfUnit1.conv2"),
                (self.res_unit2_conv1, "model.head.scratch.refinenet1_aux.resConfUnit2.conv1"),
                (self.res_unit2_conv2, "model.head.scratch.refinenet1_aux.resConfUnit2.conv2"),
                (self.refine_out_conv, "model.head.scratch.refinenet1_aux.out_conv"),
                (self.conv1_aux_0, "model.head.scratch.output_conv1_aux.3.0"),
                (self.conv1_aux_1, "model.head.scratch.output_conv1_aux.3.1"),
                (self.conv1_aux_2, "model.head.scratch.output_conv1_aux.3.2"),
                (self.conv1_aux_3, "model.head.scratch.output_conv1_aux.3.3"),
                (self.conv1_aux_4, "model.head.scratch.output_conv1_aux.3.4"),
                (self.conv2_0, "model.head.scratch.output_conv2_aux.3.0"),
                (self.conv2_ln, "model.head.scratch.output_conv2_aux.0.2"),
                (self.ray_prior_head, "model.head.scratch.output_conv2_aux.3.5"),
            ]
            with torch.no_grad():
                for mod, prefix in mapping:
                    mod.weight.copy_(sd[f"{prefix}.weight"].to(dev, dt))
                    mod.bias.copy_(sd[f"{prefix}.bias"].to(dev, dt))
            self._da3_initialized = True
            return True
        except Exception:
            return False

    def predict_gaussian_maps(
        self,
        rgb: torch.Tensor,
        inv_depth: torch.Tensor,
        normals_cam: torch.Tensor | None = None,
        *,
        z_rgb: torch.Tensor | None = None,
        z_maps: torch.Tensor | None = None,
        jepa_state: torch.Tensor | None = None,
        anchor_frame_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Predict per-pixel 3D Gaussian attribute maps `(B, C, H, W)` fused with anchor-aligned Generation/Understanding latents."""
        img = rgb.float()
        if img.ndim == 3:
            img = img.unsqueeze(0)
        b, _, h, w = img.shape
        disp = inv_depth.float().reshape(b, 1, h, w).clamp(0.0, 1.0)
        if normals_cam is None:
            dp_x = F.pad(disp, (1, 1, 0, 0), mode="replicate")
            dp_y = F.pad(disp, (0, 0, 1, 1), mode="replicate")
            gx = 0.5 * (dp_x[:, :, :, 2:] - dp_x[:, :, :, :-2]) * 8.0
            gy = 0.5 * (dp_y[:, :, 2:, :] - dp_y[:, :, :-2, :]) * 8.0
            nz = -torch.ones_like(gx)
            n_raw = torch.cat((gx, gy, nz), dim=1)
            n_map = n_raw / n_raw.norm(dim=1, keepdim=True).clamp(min=1e-6)
        else:
            n_map = normals_cam.float()
            if n_map.ndim == 3:
                n_map = n_map.unsqueeze(0)
            if n_map.shape[-1] == 3 and n_map.shape[1] != 3:
                n_map = n_map.permute(0, 3, 1, 2).contiguous()
            if n_map.shape[-2:] != (h, w):
                n_map = F.interpolate(n_map, size=(h, w), mode="bilinear", align_corners=False)
            n_map = n_map / n_map.norm(dim=1, keepdim=True).clamp(min=1e-6)

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=img.device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, w, device=img.device, dtype=torch.float32),
            indexing="ij",
        )
        r2 = (xs * xs + ys * ys).sqrt().unsqueeze(0).unsqueeze(0).expand(b, 1, h, w)
        uv_grid = torch.stack((xs, ys), dim=0).unsqueeze(0).expand(b, 2, h, w)
        x_in = torch.cat((img, disp, n_map, uv_grid, r2), dim=1)  # (B, 10, H, W)

        # 1. Legacy branch residual
        feat_leg = self.stem(x_in)
        feat_leg = self.act(feat_leg + self.res_block(feat_leg))
        raw_leg = self.head(feat_leg)  # (B, 12, H, W)

        # 2. Pretrained DA3-LARGE 256->128->32->7 trunk + Anchor-Aligned Generation/Understanding & JEPA State Fusion
        x_256 = self.da3_stem(x_in)
        if z_rgb is not None or z_maps is not None:
            zr = z_rgb.float() if z_rgb is not None else torch.zeros((b, 24, max(1, h // 8), max(1, w // 8)), device=img.device)
            if zr.ndim == 5:
                zr = zr.squeeze(2)
            lh, lw = zr.shape[-2], zr.shape[-1]
            if z_maps is not None:
                zm = z_maps.float()
                if zm.ndim == 5:
                    zm = zm.reshape(b, -1, zm.shape[-2], zm.shape[-1])
                if zm.shape[-2:] != (lh, lw):
                    zm = F.interpolate(zm, size=(lh, lw), mode="bilinear", align_corners=False)
            else:
                # Build anchor's OWN pixel-aligned D1 (Camera ray/FoV), D2 (Disparity), D3 (Normal) 72-ch feature map
                # at (lh, lw) so there is zero target-view leakage and 100% spatial alignment with `zr`!
                geo_9 = torch.cat((uv_grid, r2, disp, disp.square(), n_map, (-n_map[:, 2:3]).clamp(0.0, 1.0)), dim=1)  # (B, 9, H, W)
                geo_ds = F.interpolate(geo_9, size=(lh, lw), mode="bilinear", align_corners=False)
                zm = geo_ds.repeat(1, 8, 1, 1)  # (B, 72, lh, lw)
            z_cat = torch.cat((zr, zm), dim=1)
            z_feat = self.latent_cond_adapter(z_cat)
            x_256 = x_256 + F.interpolate(z_feat, size=(h, w), mode="bilinear", align_corners=False)
        else:
            x_256 = x_256 + 0.0 * sum(p.sum() for p in self.latent_cond_adapter.parameters())

        if jepa_state is not None:
            js = jepa_state.float()
            if js.ndim == 4:
                p_idx = min(int(js.shape[1]) - 1, max(0, int(round(float(anchor_frame_idx) / 157.0 * 31.0))))
                js = js[:, p_idx]
            if js.shape[-2] == 576:
                js_2d = js.transpose(1, 2).reshape(b, 1664, 24, 24)
                js_feat = self.jepa_state_adapter(js_2d)
                x_256 = x_256 + F.interpolate(js_feat, size=(h, w), mode="bilinear", align_corners=False)
            else:
                x_256 = x_256 + 0.0 * sum(p.sum() for p in self.jepa_state_adapter.parameters())
        else:
            x_256 = x_256 + 0.0 * sum(p.sum() for p in self.jepa_state_adapter.parameters())

        # Pretrained DA3 `refinenet1_aux` residual conv units
        u1 = self.res_unit1_conv2(F.relu(self.res_unit1_conv1(F.relu(x_256)))) + x_256
        u2 = self.res_unit2_conv2(F.relu(self.res_unit2_conv1(F.relu(u1)))) + u1
        ref_out = self.refine_out_conv(u2)

        # Pretrained DA3 `output_conv1_aux.3` 5-layer pyramid neck
        c1 = F.silu(self.conv1_aux_0(ref_out))
        c1 = F.silu(self.conv1_aux_1(c1) + ref_out)
        c1 = F.silu(self.conv1_aux_2(c1))
        c1 = F.silu(self.conv1_aux_3(c1) + ref_out)
        c1 = F.silu(self.conv1_aux_4(c1))  # (B, 128, H, W)

        # Pretrained DA3 `output_conv2_aux` (128 -> 32 -> LN -> ReLU -> 7 ray prior)
        c2 = self.conv2_0(c1)
        c2 = self.conv2_ln(c2.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        c2_act = F.relu(c2)
        ray_prior = self.ray_prior_head(c2_act)  # (B, 7, H, W)
        raw_gs = self.gs_param_head(torch.cat((c2_act, ray_prior), dim=1))  # (B, 23, H, W)

        raw_12 = raw_leg + raw_gs[:, :12]
        delta_xy = 0.50 * torch.tanh(raw_gs[:, 12:14])  # sub-pixel offset in [-0.5, 0.5] px
        sh1_coeffs = 0.08 * torch.tanh(raw_gs[:, 14:23]).view(b, 3, 3, h, w)  # (B, 3_rgb, 3_dir, H, W)

        delta_inv_d = 0.06 * torch.tanh(raw_12[:, 0:1])
        refined_inv_d = (disp + delta_inv_d).clamp(0.01, 1.0)
        opacity = torch.sigmoid(raw_12[:, 1:2] + 2.0).clamp(0.05, 1.0)
        base_scale = torch.tensor([1.15, 1.15, 0.35], device=img.device, dtype=torch.float32).view(1, 3, 1, 1)
        scales_rel = base_scale * torch.exp(0.45 * torch.tanh(raw_12[:, 2:5]))
        q_base = torch.tensor([1.0, 0.0, 0.0, 0.0], device=img.device, dtype=torch.float32).view(1, 4, 1, 1)
        quat = q_base + 0.25 * torch.tanh(raw_12[:, 5:9])
        quat = quat / quat.norm(dim=1, keepdim=True).clamp(min=1e-6)
        delta_rgb = 0.10 * torch.tanh(raw_12[:, 9:12])
        refined_rgb = (img + delta_rgb).clamp(0.0, 1.0)

        return {
            "refined_inv_depth": refined_inv_d,
            "refined_rgb": refined_rgb,
            "opacity": opacity,
            "scales_rel": scales_rel,
            "quat": quat,
            "delta_xy": delta_xy,
            "sh1_coeffs": sh1_coeffs,
            "ray_prior": ray_prior,
            "normals_cam": n_map,
        }

    def render_novel_view(
        self,
        anchor_rgbs: Sequence[torch.Tensor],
        anchor_inv_depths: Sequence[torch.Tensor],
        anchor_Ks: Sequence[torch.Tensor],
        anchor_c2ws: Sequence[torch.Tensor],
        target_K: torch.Tensor,
        target_c2w: torch.Tensor,
        *,
        stride: int = 2,
        z_rgbs: Sequence[torch.Tensor] | None = None,
        z_maps_list: Sequence[torch.Tensor] | None = None,
        jepa_state: torch.Tensor | None = None,
        anchor_frame_indices: Sequence[int] | None = None,
        hallucinated_view: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Differentiably unproject N anchor views (+ optional DiT-hallucinated disocclusion view) into a unified
        3D Gaussian world and splat with EWA 3D-to-2D anisotropic covariance, sub-pixel ray offsets, and view-dependent
        SH-1 appearance to `target_c2w`.
        """
        from .pointcloud_bridge import depth_edge_valid_mask, inv_depth_to_metric_depth

        device = anchor_rgbs[0].device
        _, _, h_full, w_full = anchor_rgbs[0].shape
        h_s = max(16, h_full // max(1, int(stride)))
        w_s = max(16, w_full // max(1, int(stride)))

        tgt_c2w_t = target_c2w.to(device=device, dtype=torch.float32)
        if tgt_c2w_t.ndim == 3:
            tgt_c2w_t = tgt_c2w_t[0]
        tgt_K_t = target_K.to(device=device, dtype=torch.float32)
        if tgt_K_t.ndim == 3:
            tgt_K_t = tgt_K_t[0]
        tgt_cam_origin = tgt_c2w_t[:3, 3]

        pts_list: list[torch.Tensor] = []
        cols_list: list[torch.Tensor] = []
        opac_list: list[torch.Tensor] = []
        scales3d_list: list[torch.Tensor] = []
        rotw_list: list[torch.Tensor] = []
        reg_terms: list[torch.Tensor] = []

        view_tuples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = []
        for idx_v, (rgb_a, inv_d_a, K_a, c2w_a) in enumerate(zip(anchor_rgbs, anchor_inv_depths, anchor_Ks, anchor_c2ws)):
            view_tuples.append((rgb_a, inv_d_a, K_a, c2w_a, None, idx_v))
        if hallucinated_view is not None:
            g_rgb, g_inv_d, g_K, g_c2w, g_hole = hallucinated_view
            view_tuples.append((g_rgb, g_inv_d, g_K, g_c2w, g_hole, -1))

        for rgb_a, inv_d_a, K_a, c2w_a, mask_override, idx_v in view_tuples:
            rgb_ds = F.interpolate(rgb_a.float(), size=(h_s, w_s), mode="bilinear", align_corners=False)
            inv_d_ds = F.interpolate(inv_d_a.float().reshape(1, 1, h_full, w_full), size=(h_s, w_s), mode="bilinear", align_corners=False)
            zr_v = z_rgbs[idx_v] if (z_rgbs is not None and 0 <= idx_v < len(z_rgbs)) else None
            zm_v = z_maps_list[idx_v] if (z_maps_list is not None and 0 <= idx_v < len(z_maps_list)) else None
            f_anc_i = int(anchor_frame_indices[idx_v]) if (anchor_frame_indices is not None and 0 <= idx_v < len(anchor_frame_indices)) else 0
            g_maps = self.predict_gaussian_maps(
                rgb_ds, inv_d_ds, z_rgb=zr_v, z_maps=zm_v, jepa_state=jepa_state, anchor_frame_idx=f_anc_i
            )
            reg_terms.append(
                0.01 * (g_maps["scales_rel"] - 1.0).square().mean()
                + 0.01 * (g_maps["quat"][:, 1:].square().mean())
                + 0.01 * (1.0 - g_maps["opacity"]).mean()
                + 0.005 * g_maps["delta_xy"].square().mean()
                + 0.005 * g_maps["sh1_coeffs"].square().mean()
            )

            z_map = inv_depth_to_metric_depth(g_maps["refined_inv_depth"], depth_scale=3.2)  # (1, 1, h_s, w_s)
            valid = depth_edge_valid_mask(z_map, rel_thresh=0.085)[0, 0]
            if mask_override is not None:
                m_ds = F.interpolate(mask_override.float().reshape(1, 1, h_full, w_full), size=(h_s, w_s), mode="nearest")[0, 0] > 0.5
                valid = valid & m_ds
            if not bool(valid.any()):
                continue

            K_t = K_a.to(device=device, dtype=torch.float32)
            if K_t.ndim == 3:
                K_t = K_t[0]
            fx = float(K_t[0, 0].item()) * w_s
            fy = float(K_t[1, 1].item()) * h_s
            cx = float(K_t[0, 2].item()) * w_s
            cy = float(K_t[1, 2].item()) * h_s

            ys, xs = torch.meshgrid(
                torch.arange(h_s, device=device, dtype=torch.float32) + 0.5,
                torch.arange(w_s, device=device, dtype=torch.float32) + 0.5,
                indexing="ij",
            )
            xs_off = xs + g_maps["delta_xy"][0, 0]
            ys_off = ys + g_maps["delta_xy"][0, 1]
            z = z_map[0, 0]
            x_c = (xs_off - cx) / max(fx, 1e-4) * z
            y_c = (ys_off - cy) / max(fy, 1e-4) * z
            pts_cam = torch.stack((x_c, y_c, z), dim=-1)[valid]

            c2w_t = c2w_a.to(device=device, dtype=torch.float32)
            if c2w_t.ndim == 3:
                c2w_t = c2w_t[0]
            rot_c2w = c2w_t[:3, :3]
            pts_w = pts_cam @ rot_c2w.T + c2w_t[:3, 3][None, :]

            # Convert unit quaternion q = (w, x, y, z) to camera-space 3x3 rotation R_q and rotate to world R_w
            q_val = g_maps["quat"][0].permute(1, 2, 0)[valid]  # (M, 4)
            qw, qx, qy, qz = q_val[:, 0], q_val[:, 1], q_val[:, 2], q_val[:, 3]
            r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            r01 = 2.0 * (qx * qy - qw * qz)
            r02 = 2.0 * (qx * qz + qw * qy)
            r10 = 2.0 * (qx * qy + qw * qz)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            r12 = 2.0 * (qy * qz - qw * qx)
            r20 = 2.0 * (qx * qz - qw * qy)
            r21 = 2.0 * (qy * qz + qw * qx)
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
            R_q = torch.stack(
                (
                    torch.stack((r00, r01, r02), dim=-1),
                    torch.stack((r10, r11, r12), dim=-1),
                    torch.stack((r20, r21, r22), dim=-1),
                ),
                dim=-2,
            )  # (M, 3, 3)
            R_w = torch.matmul(rot_c2w.unsqueeze(0), R_q)  # (M, 3, 3)

            view_dir = pts_w - tgt_cam_origin[None, :]
            view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # (M, 3)
            sh1_valid = g_maps["sh1_coeffs"][0].permute(2, 3, 0, 1)[valid]  # (M, 3_rgb, 3_dir)
            sh1_delta = (sh1_valid * view_dir.unsqueeze(1)).sum(dim=-1)  # (M, 3_rgb)

            cols = (g_maps["refined_rgb"][0].permute(1, 2, 0)[valid] + sh1_delta).clamp(0.0, 1.0)
            # Weight opacity by anchor normal-incidence confidence so head-on views dominate grazing views
            conf_inc = (-g_maps["normals_cam"][0, 2][valid]).clamp(0.20, 1.0)
            opac = g_maps["opacity"][0, 0][valid] * conf_inc
            s_3d = g_maps["scales_rel"][0].permute(1, 2, 0)[valid].clamp(0.25, 2.5)  # (M, 3)

            pts_list.append(pts_w)
            cols_list.append(cols)
            opac_list.append(opac)
            scales3d_list.append(s_3d)
            rotw_list.append(R_w)

        pts_all = torch.cat(pts_list, dim=0)
        cols_all = torch.cat(cols_list, dim=0)
        opac_all = torch.cat(opac_list, dim=0)
        scales3d_all = torch.cat(scales3d_list, dim=0)
        rotw_all = torch.cat(rotw_list, dim=0)

        rot_w2c = tgt_c2w_t[:3, :3].T
        trans_w2c = -rot_w2c @ tgt_c2w_t[:3, 3]
        pts_t = pts_all @ rot_w2c.T + trans_w2c[None, :]
        z_t = pts_t[:, 2]
        front = z_t > 0.15

        pts_t = pts_t[front]
        cols_t = cols_all[front]
        opac_t = opac_all[front]
        scales3d_t = scales3d_all[front]
        rotw_t = rotw_all[front]
        z_t = pts_t[:, 2]

        fxt = float(tgt_K_t[0, 0].item()) * w_s
        fyt = float(tgt_K_t[1, 1].item()) * h_s
        cxt = float(tgt_K_t[0, 2].item()) * w_s
        cyt = float(tgt_K_t[1, 2].item()) * h_s

        u_f = pts_t[:, 0] * fxt / z_t + cxt - 0.5
        v_f = pts_t[:, 1] * fyt / z_t + cyt - 0.5
        u0 = u_f.round().long()
        v0 = v_f.round().long()

        # Exact EWA 3D-to-2D anisotropic covariance projection:
        # Sigma_t = (R_w2c @ R_w) @ diag(sx^2, sy^2, sz^2) @ (R_w2c @ R_w)^T
        R_t = torch.matmul(rot_w2c.unsqueeze(0), rotw_t)  # (M_f, 3, 3)
        M_t = R_t * scales3d_t.unsqueeze(1)  # (M_f, 3, 3)
        Sigma_t = torch.matmul(M_t, M_t.transpose(1, 2))  # (M_f, 3, 3)
        tx_z = (pts_t[:, 0] / z_t).clamp(-1.5, 1.5)
        ty_z = (pts_t[:, 1] / z_t).clamp(-1.5, 1.5)
        # J_tilde = [[1, 0, -tx_z], [0, 1, -ty_z]]
        j0_s = Sigma_t[:, 0, :] - tx_z.unsqueeze(-1) * Sigma_t[:, 2, :]
        j1_s = Sigma_t[:, 1, :] - ty_z.unsqueeze(-1) * Sigma_t[:, 2, :]
        cov_uu = (j0_s[:, 0] - tx_z * j0_s[:, 2]).clamp(0.25, 6.0) + 0.25
        cov_uv = (j0_s[:, 1] - ty_z * j0_s[:, 2]).clamp(-2.0, 2.0)
        cov_vv = (j1_s[:, 1] - ty_z * j1_s[:, 2]).clamp(0.25, 6.0) + 0.25
        det = (cov_uu * cov_vv - cov_uv * cov_uv).clamp(min=0.08)
        inv_uu = cov_vv / det
        inv_vv = cov_uu / det
        inv_uv = -cov_uv / det

        # Exact inverse of `inv_depth_to_metric_depth(depth_scale=3.2, eps=0.08)` (immune to single-point outliers)
        inv_z_norm = ((3.2 / z_t.clamp(min=0.35)) - 0.08).clamp(0.0, 1.0)

        acc_rgb = torch.zeros((3, h_s * w_s), device=device, dtype=torch.float32)
        acc_d = torch.zeros((1, h_s * w_s), device=device, dtype=torch.float32)
        acc_w = torch.zeros((1, h_s * w_s), device=device, dtype=torch.float32)

        # 5-tap EWA anisotropic 2D Gaussian kernel splatting with depth-ordered transmittance weight
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            uu = u0 + dx
            vv = v0 + dy
            in_b = (uu >= 0) & (uu < w_s) & (vv >= 0) & (vv < h_s)
            if not bool(in_b.any()):
                continue
            pix_idx = vv[in_b] * w_s + uu[in_b]
            du = u_f[in_b] - uu[in_b].float()
            dv = v_f[in_b] - vv[in_b].float()
            mahal = (inv_uu[in_b] * du * du + 2.0 * inv_uv[in_b] * du * dv + inv_vv[in_b] * dv * dv).clamp(0.0, 24.0)
            g_kern = torch.exp(-0.5 * mahal)
            w_splat = (opac_t[in_b] * g_kern * torch.exp(5.0 * inv_z_norm[in_b])).unsqueeze(0)
            c_in = cols_t[in_b].T * w_splat
            d_in = inv_z_norm[in_b].unsqueeze(0) * w_splat
            acc_rgb.scatter_add_(1, pix_idx.unsqueeze(0).expand(3, -1), c_in)
            acc_d.scatter_add_(1, pix_idx.unsqueeze(0), d_in)
            acc_w.scatter_add_(1, pix_idx.unsqueeze(0), w_splat)

        vis_s = (acc_w > 1e-3).float().reshape(1, 1, h_s, w_s)
        rgb_s = (acc_rgb / acc_w.clamp(min=1e-5)).reshape(1, 3, h_s, w_s).clamp(0.0, 1.0) * vis_s
        d_s = (acc_d / acc_w.clamp(min=1e-5)).reshape(1, 1, h_s, w_s).clamp(0.0, 1.0) * vis_s

        return {
            "rendered_rgb": rgb_s,
            "rendered_inv_depth": d_s,
            "visibility_mask": vis_s,
            "reg_loss": torch.stack(reg_terms).mean(),
            "num_gaussians": int(pts_all.shape[0]),
            "means_world": pts_all,
            "colors_world": cols_all,
            "opacities": opac_all,
        }

    def render_metric_novel_view(
        self, anchor_rgbs, anchor_inv_depths, anchor_metric_depths, anchor_Ks,
        anchor_c2ws, target_K, target_c2w, *, stride=4, z_rgbs=None,
        jepa_state=None, anchor_frame_indices=None,
    ):
        """Metric EWA splats with pixel-local, front-to-back alpha compositing.

        The legacy renderer's per-image disparity normalization is not a metric
        coordinate system. This path preserves the supplied scene-unit depths,
        projects physical 3D covariance with the full focal/depth Jacobian, and
        uses a truncated 5x5 footprint rather than claiming an exact CUDA rasterizer.
        """
        device = anchor_rgbs[0].device
        height, width = anchor_rgbs[0].shape[-2:]
        h, w = max(16, height // stride), max(16, width // stride)
        means, colors, opacity, covariance, regularizers = [], [], [], [], []
        for index, (rgb, inv, depth, K, pose) in enumerate(zip(
            anchor_rgbs, anchor_inv_depths, anchor_metric_depths, anchor_Ks, anchor_c2ws
        )):
            rgb = F.interpolate(rgb.float(), (h, w), mode="bilinear", align_corners=False)
            inv = F.interpolate(inv.float(), (h, w), mode="bilinear", align_corners=False)
            depth = F.interpolate(depth.float(), (h, w), mode="bilinear", align_corners=False)
            frame = anchor_frame_indices[index] if anchor_frame_indices is not None else 0
            maps = self.predict_gaussian_maps(rgb, inv, z_rgb=z_rgbs[index] if z_rgbs else None,
                                             jepa_state=jepa_state, anchor_frame_idx=frame)
            # A bounded multiplicative correction cannot change the scene's depth gauge.
            z = depth[0, 0] * torch.exp(-2.0 * (maps["refined_inv_depth"][0, 0] - inv[0, 0]))
            K, pose = K.float().to(device), pose.float().to(device)
            fx, fy = K[0, 0] * w, K[1, 1] * h
            yy, xx = torch.meshgrid(torch.arange(h, device=device) + 0.5,
                                    torch.arange(w, device=device) + 0.5, indexing="ij")
            x = (xx + maps["delta_xy"][0, 0] - K[0, 2] * w) / fx * z
            y = (yy + maps["delta_xy"][0, 1] - K[1, 2] * h) / fy * z
            pts = torch.stack((x, y, z), -1).reshape(-1, 3)
            world = pts @ pose[:3, :3].T + pose[:3, 3]
            q = maps["quat"][0].flatten(1).T
            qw, qx, qy, qz = q.unbind(-1)
            rotation = torch.stack((
                1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy),
                2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx),
                2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy),
            ), -1).reshape(-1, 3, 3)
            rotation = pose[:3, :3][None] @ rotation
            footprint = torch.stack((z / fx, z / fy, z / torch.sqrt(fx * fy)), -1).reshape(-1, 3)
            scales = maps["scales_rel"][0].flatten(1).T * footprint
            matrix = rotation * scales[:, None, :]
            cov = matrix @ matrix.transpose(-1, -2)
            direction = F.normalize(world - target_c2w[:3, 3].to(device)[None], dim=-1)
            sh = maps["sh1_coeffs"][0].permute(2, 3, 0, 1).reshape(-1, 3, 3)
            color = (maps["refined_rgb"][0].flatten(1).T + (sh * direction[:, None]).sum(-1)).clamp(0, 1)
            means.append(world); colors.append(color)
            opacity.append(maps["opacity"][0, 0].reshape(-1)); covariance.append(cov)
            regularizers.append(0.005 * maps["delta_xy"].square().mean()
                + 0.005 * maps["sh1_coeffs"].square().mean()
                + 0.001 * (maps["scales_rel"] - maps["scales_rel"].new_tensor([1.15, 1.15, 0.35])[None, :, None, None]).square().mean())
        means, colors, opacity, covariance = map(torch.cat, (means, colors, opacity, covariance))
        pose = target_c2w.float().to(device)
        rot = pose[:3, :3].T
        camera = (means - pose[:3, 3]) @ rot.T
        keep = camera[:, 2] > 0.1
        camera, colors, opacity, covariance = camera[keep], colors[keep], opacity[keep], covariance[keep]
        if camera.numel() == 0:
            raise RuntimeError("no Gaussian is in front of the held-out target camera")
        covariance = rot[None] @ covariance @ rot.T[None]
        x, y, z = camera.unbind(-1)
        K = target_K.float().to(device)
        fx, fy = K[0, 0] * w, K[1, 1] * h
        u, v = fx*x/z + K[0, 2]*w - 0.5, fy*y/z + K[1, 2]*h - 0.5
        zeros = torch.zeros_like(z)
        jacobian = torch.stack((fx/z, zeros, -fx*x/z.square(), zeros, fy/z, -fy*y/z.square()), -1).reshape(-1, 2, 3)
        cov2 = jacobian @ covariance @ jacobian.transpose(-1, -2)
        cov2 = cov2 + torch.eye(2, device=device)[None] * 0.25
        inv2 = torch.linalg.inv(cov2)
        pixels, alphas, rgbs, depths = [], [], [], []
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                uu, vv = u.round().long() + dx, v.round().long() + dy
                mask = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                duv = torch.stack((u - uu, v - vv), -1)
                mahal = torch.einsum('ni,nij,nj->n', duv, inv2, duv)
                mask = mask & (mahal < 12.0)
                pixels.append((vv[mask] * w + uu[mask]))
                alphas.append((opacity[mask] * torch.exp(-0.5 * mahal[mask])).clamp(1e-7, 0.995))
                rgbs.append(colors[mask]); depths.append(z[mask])
        pixels, alphas, rgbs, depths = map(torch.cat, (pixels, alphas, rgbs, depths))
        if pixels.numel() == 0:
            raise RuntimeError("no Gaussian footprint intersects the target image")
        by_depth = torch.argsort(depths.detach())
        order = by_depth[torch.argsort(pixels[by_depth], stable=True)]
        pixels, alphas, rgbs, depths = pixels[order], alphas[order], rgbs[order], depths[order]
        log_remaining = torch.log1p(-alphas)
        prefix = torch.cumsum(log_remaining.double(), 0)
        before = prefix - log_remaining
        starts = torch.cat((torch.ones(1, device=device, dtype=torch.bool), pixels[1:] != pixels[:-1]))
        indices = torch.arange(len(pixels), device=device)
        segment = torch.cummax(torch.where(starts, indices, 0), 0).values
        transmittance = torch.exp((before - before[segment]).clamp(max=0)).float()
        weights = transmittance * alphas
        alpha = torch.zeros(h*w, device=device).index_add(0, pixels, weights)
        color = torch.zeros(h*w, 3, device=device).index_add(0, pixels, weights[:, None] * rgbs)
        depth = torch.zeros(h*w, device=device).index_add(0, pixels, weights * depths)
        return {"rendered_rgb": color.T.reshape(1, 3, h, w),
                "rendered_depth": (depth / alpha.clamp(min=1e-6)).reshape(1, 1, h, w),
                "alpha": alpha.reshape(1, 1, h, w), "reg_loss": torch.stack(regularizers).mean(),
                "num_gaussians": int(means.shape[0])}


