"""CoGT v6 Architecture: Semantic-Keyed 3D World-Coordinate Cross-Attention + Lightweight Regularized Top-Layer Readout.

Solves BOTH fundamental bottlenecks uncovered in CoGT v5.1:
  1. Semantic-3D Binding (`CoGTSemantic3DMemoryV6`):
       - `mem_k` pools the FROZEN visual semantic embeddings (`direct_view.embeds`, Qwen3-VL + DINOv3)
         onto the 4x4 (multi-view) / 8x8 (single-view) grid + 2D/time Fourier PE. Now text queries in
         LLM layers 52..63 ("wooden chair", "bed", "View 2") directly localize the exact visual region!
       - `mem_v` contains 100% PURE EXPLICIT 3D WORLD-SPACE GEOMETRY:
           * Explicit 3D unprojection `P_w(t, y, x) = R_t @ (d * K_t^-1 u) + t_t` into Frame-0 shared
             3D scene coordinates (centroid-subtracted & scale-normalized -> exact relative 3D positions!)
           * Combined with centered 9-ch maps (linear pinhole ramp removed) + per-frame 3D camera pose
             `(R_t - I, t_t)`, intrinsics, and depth stats.
           * ZERO visual semantics, ZERO bias terms, ZERO PE, strictly odd `tanh` -> neutral map gives
             EXACT `0.0000` output and zero self-selection correlation!
  2. Lightweight Anti-Overfit Readout (`CoGTTopLayerReadoutV6`):
       - Bottleneck `mem_dim=512, num_heads=8, head_dim=64 (inner=512)` with `dropout=0.10` across
         layers 52, 56, 60, 63 (~26M total trainable params vs 110M in v5.1 -> prevents Camera overfit).
  3. Map-Derived 3D Geometric Summary (`format_cogt_3d_hint`):
       - 100% deterministic, zero-label readout of the CoGT maps (MindCube/SAT relative 3D camera
         moves & yaw, Camera 3D-extractor vFoV + ray gravity estimate, VSI relative camera path & depth span).
  4. Hard Invariants:
       - `extra_lora_count == 0` (true single unified LoRA), `direct_frozen == True` (0.0 Direct drift),
         `h3_layer50_diff == 0.0` (layers 0..49 & vision tower 100% frozen), checkpoint-safe `cogt_memory_scope`.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogt_v2_1_arch import _fourier_time, atomic_replace
from spatialworld_r1_state.understanding.experts import _Route

TOP_READOUT_LAYERS = (52, 56, 60, 63)


def _fourier_2d(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.cat((_fourier_time(y), _fourier_time(x)), dim=-1)


def format_cogt_3d_hint(
    pack: dict,
    *,
    source: str,
    n_views: int = 1,
) -> str:
    """Build a compact, 100% map-derived, zero-label 3D geometric thought prefix for CoGT."""
    ext = pack["extrinsics"].float()   # (K, 3, 4) rel c2w anchored at frame 0
    intr = pack["intrinsics"].float()  # (K, 3, 3) normalized to [0, 1]
    st = pack["scene_stats"].float()   # (K, 8)
    K = int(ext.shape[0])

    if source == "camera":
        vfov_3d = float(st[0, 5]) * 90.0
        roll_fit = float(st[0, 6]) * 45.0
        pitch_fit = float(st[0, 7]) * 45.0
        d_med = float(st[0, 2])
        return (
            f"[3D Geometry Prior] 3D-extractor vertical FoV={vfov_3d:.1f}°, "
            f"ray-map roll={roll_fit:+.1f}°, pitch={pitch_fit:+.1f}°, rel-depth={d_med:.2f}.\n"
        )

    if source in ("mindcube", "sat") and K >= 2:
        parts = []
        for k in range(1, min(K, 4)):
            t = ext[k, :3, 3]
            fwd = ext[k, :3, 2]
            yaw_deg = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
            lr = "right" if float(t[0]) >= 0 else "left"
            fb = "forward" if float(t[2]) >= 0 else "backward"
            parts.append(
                f"View 1->{k+1}: moved {lr} {abs(float(t[0])):.2f}, {fb} {abs(float(t[2])):.2f}, yaw {yaw_deg:+.0f}°"
            )
        return "[3D Multi-View Pose] " + "; ".join(parts) + ".\n"

    if source == "vsi" and K >= 2:
        # Path length + net yaw + depth span (strictly scale-honest!)
        ts = ext[:, :3, 3]
        step_d = (ts[1:] - ts[:-1]).norm(dim=-1).sum().item()
        fwd_end = ext[-1, :3, 2]
        yaw_end = math.degrees(math.atan2(float(fwd_end[0]), float(fwd_end[2])))
        d_lo = float(st[:, 0].median())
        d_hi = float(st[:, 4].median())
        vfov_m = float(st[:, 5].median()) * 90.0
        return (
            f"[3D Video Geometry] {K} frames, camera path={step_d:.2f}u, end-yaw={yaw_end:+.0f}°, "
            f"vFoV={vfov_m:.0f}°, rel-depth=[{d_lo:.2f}, {d_hi:.2f}].\n"
        )

    return ""


class CoGTSemantic3DMemoryV6(nn.Module):
    """Semantic-Keyed 3D World-Coordinate Memory returning `(mem_k, mem_v)` of shape `(L_mem, mem_dim)`.

    - `mem_k`: Frozen visual semantics (`direct_view.embeds`) pooled onto `(bins x bins)` + 2D/time PE.
      Contains ZERO map values -> zero self-selection correlation, enables object-level text-to-3D lookup!
    - `mem_v`: Pure explicit 3D world-space coordinates `(X_w, Y_w, Z_w)` + centered 9-ch maps + 3D poses.
      Contains ZERO semantics, ZERO bias, ZERO PE, strictly odd `tanh` -> neutral map gives EXACT 0.0!
    """

    def __init__(self, hidden_sem: int = 5120, mem_dim: int = 512) -> None:
        super().__init__()
        self.hidden_sem = int(hidden_sem)
        self.mem_dim = int(mem_dim)

        # Semantic Key projection (visual embeddings + 2D/time PE -> mem_k)
        self.sem_norm = nn.RMSNorm(self.hidden_sem, eps=1e-5)
        self.sem_key_proj = nn.Linear(self.hidden_sem, self.mem_dim, bias=False)
        self.key_pe_proj = nn.Linear(25, self.mem_dim, bias=False)  # 8(time) + 16(y,x) + 1(is_pose)
        self.key_norm = nn.RMSNorm(self.mem_dim, eps=1e-5)

        # Pure 3D Physical Value projection:
        # 12 physical channels = 3ch unprojected 3D world XYZ + 9ch ramp-cleaned map -> 4 moments = 48 dims
        self.sp_in = 48
        self.sp_v_fc1 = nn.Linear(self.sp_in, self.mem_dim, bias=False)
        self.sp_v_fc2 = nn.Linear(self.mem_dim, self.mem_dim, bias=False)
        self.diff_proj = nn.Linear(self.mem_dim, self.mem_dim, bias=False)

        # Per-frame 3D Pose + Intrinsics + Stats Value token (24 strictly zero-centered scalars)
        self.pose_in = 24
        self.pose_v_fc1 = nn.Linear(self.pose_in, self.mem_dim, bias=False)
        self.pose_v_fc2 = nn.Linear(self.mem_dim, self.mem_dim, bias=False)

        self.v_scale = nn.Parameter(torch.ones(self.mem_dim))

    def _rms_zero_safe(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        return (x / rms) * self.v_scale.to(x.dtype)

    def _unproject_world_xyz(
        self,
        maps: torch.Tensor,
        extrinsics: torch.Tensor | None,
        intrinsics: torch.Tensor | None,
        bins: int,
    ) -> torch.Tensor:
        """Unproject 3D-extractor depth into Frame-0 unified 3D world coordinates `(K, 3, bins, bins)` (zero-centered)."""
        K, _, H, W = maps.shape
        device = maps.device
        # Neutral map check: if maps is flat 0.5, return exact 0.0!
        if float((maps - 0.5).abs().max()) <= 1e-6:
            return torch.zeros((K, 3, bins, bins), device=device, dtype=torch.float32)

        # Metric/rel depth from ch5 (VSI/QA) or ch4 (Camera); adaptive pool to (bins x bins)
        # Note: in v5/v6 3D maps, ch3=shared_disp, ch5=log_depth (QA/VSI) or vfov_slope (Camera, where ch4=log_depth)
        # Use shared disparity ch3 -> robust positive depth proxy `1 / (0.1 + disp)` that works uniformly for ALL sources!
        disp = maps[:, 3:4].float().clamp(0.0, 1.0)
        d_proxy = 1.0 / (0.15 + 1.85 * disp)  # smooth positive depth in [0.5, 6.67]
        d_bin = F.adaptive_avg_pool2d(d_proxy, (bins, bins))[:, 0]  # (K, bins, bins)

        ys = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / float(bins)
        xs = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / float(bins)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        if extrinsics is None:
            ext = torch.eye(3, 4, device=device, dtype=torch.float32).unsqueeze(0).repeat(K, 1, 1)
        else:
            ext = extrinsics.to(device=device, dtype=torch.float32)
            ext = ext.repeat((K + ext.shape[0] - 1) // ext.shape[0], 1, 1)[:K] if ext.shape[0] < K else ext[:K]
        if intrinsics is None:
            fx = torch.ones((K,), device=device)
            fy = torch.ones((K,), device=device)
            cx = torch.full((K,), 0.5, device=device)
            cy = torch.full((K,), 0.5, device=device)
        else:
            intr = intrinsics.to(device=device, dtype=torch.float32)
            intr = intr.repeat((K + intr.shape[0] - 1) // intr.shape[0], 1, 1)[:K] if intr.shape[0] < K else intr[:K]
            fx = intr[:, 0, 0].clamp(0.15, 5.0)
            fy = intr[:, 1, 1].clamp(0.15, 5.0)
            cx = intr[:, 0, 2].clamp(0.1, 0.9)
            cy = intr[:, 1, 2].clamp(0.1, 0.9)

        pw_list = []
        for t in range(K):
            z = d_bin[t]
            z_m = z.mean().clamp_min(0.1)
            px = (xx - cx[t]) / fx[t] * z
            py = (yy - cy[t]) / fy[t] * z
            pc = torch.stack((px, py, z), dim=-1)  # (b, b, 3)
            # Subtract canonical flat plane at mean depth in Frame-0 so left-right/top-bottom ramp cancels!
            px0 = (xx - 0.5) * z_m
            py0 = (yy - 0.5) * z_m
            pc0 = torch.stack((px0, py0, torch.full_like(z, float(z_m))), dim=-1)
            pw = torch.einsum("ij,hwj->hwi", ext[t, :3, :3], pc) + ext[t, :3, 3] - pc0
            pw_list.append(pw.permute(2, 0, 1))
        pw_all = torch.stack(pw_list, dim=0)  # (K, 3, b, b)
        pw_c = pw_all - pw_all.mean(dim=(0, 2, 3), keepdim=True)
        rad = torch.sqrt(pw_c.pow(2).sum(dim=1, keepdim=True).mean() + 1e-4)
        return (pw_c / rad).clamp(-3.0, 3.0)

    def _bin_stats_48(self, c: torch.Tensor, pw_xyz: torch.Tensor, bins: int) -> torch.Tensor:
        """Compute 48 strictly zero-mean 3D physical features per `(bins x bins)` cell."""
        K = c.shape[0]
        # Upsample/align pw_xyz is already (K, 3, bins, bins); pool c (K, 9, H, W)
        dx = F.pad(c[:, :, :, 1:] - c[:, :, :, :-1], (0, 1))
        dy = F.pad(c[:, :, 1:, :] - c[:, :, :-1, :], (0, 0, 0, 1))

        mean9 = F.adaptive_avg_pool2d(c, (bins, bins))
        mean_sq9 = F.adaptive_avg_pool2d(c * c, (bins, bins))
        std9 = (torch.sqrt((mean_sq9 - mean9 * mean9).clamp_min(0.0) + 1e-6) - 1e-3).clamp_min(0.0)
        gx9 = F.adaptive_avg_pool2d(dx, (bins, bins)) * 4.0
        gy9 = F.adaptive_avg_pool2d(dy, (bins, bins)) * 4.0

        # Spatial derivatives of 3D world coordinates (replicate pad -> zero edge artifact)
        pw_dx = F.pad(pw_xyz[:, :, :, 1:] - pw_xyz[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
        pw_dy = F.pad(pw_xyz[:, :, 1:, :] - pw_xyz[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
        pw_lap = pw_xyz - F.avg_pool2d(F.pad(pw_xyz, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

        mean12 = torch.cat((pw_xyz, mean9), dim=1)       # (K, 12, b, b)
        std12 = torch.cat((pw_lap, std9), dim=1)         # (K, 12, b, b)
        gx12 = torch.cat((pw_dx, gx9), dim=1)            # (K, 12, b, b)
        gy12 = torch.cat((pw_dy, gy9), dim=1)            # (K, 12, b, b)

        # Zero-mean across all K*b*b cells -> eliminates DC shortcut!
        mean_r = mean12 - mean12.mean(dim=(0, 2, 3), keepdim=True)
        std_r = std12 - std12.mean(dim=(0, 2, 3), keepdim=True)
        gx_r = gx12 - gx12.mean(dim=(0, 2, 3), keepdim=True)
        gy_r = gy12 - gy12.mean(dim=(0, 2, 3), keepdim=True)

        feat = torch.cat((mean_r, std_r, gx_r, gy_r), dim=1)  # (K, 48, b, b)
        return feat.permute(0, 2, 3, 1).reshape(K, bins * bins, self.sp_in)

    def _centered_pose24(self, K: int, device, extrinsics, intrinsics, scene_stats) -> torch.Tensor:
        if extrinsics is None:
            ext = torch.eye(3, 4, device=device, dtype=torch.float32).unsqueeze(0).repeat(K, 1, 1)
        else:
            ext = extrinsics.to(device=device, dtype=torch.float32)
            ext = ext.repeat((K + ext.shape[0] - 1) // ext.shape[0], 1, 1)[:K] if ext.shape[0] < K else ext[:K]
        eye3 = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        rot_rel = (ext[:, :3, :3] - eye3).reshape(K, 9)
        trans_rel = ext[:, :3, 3].clamp(-10.0, 10.0)

        if intrinsics is None:
            intr_rel = torch.zeros((K, 4), device=device, dtype=torch.float32)
        else:
            intr = intrinsics.to(device=device, dtype=torch.float32)
            intr = intr.repeat((K + intr.shape[0] - 1) // intr.shape[0], 1, 1)[:K] if intr.shape[0] < K else intr[:K]
            intr_rel = torch.stack((
                torch.log(intr[:, 0, 0].clamp(0.1, 10.0)),
                torch.log(intr[:, 1, 1].clamp(0.1, 10.0)),
                intr[:, 0, 2] - 0.5,
                intr[:, 1, 2] - 0.5,
            ), dim=-1)

        if scene_stats is None:
            st_rel = torch.zeros((K, 8), device=device, dtype=torch.float32)
        else:
            st = scene_stats.to(device=device, dtype=torch.float32)
            st = st.repeat((K + st.shape[0] - 1) // st.shape[0], 1)[:K] if st.shape[0] < K else st[:K]
            d_q = torch.log1p(st[:, 0:5].clamp_min(0.0)) - 1.10
            vfov_c = st[:, 5:6] - 0.61
            extra_c = st[:, 6:8].clamp(-5.0, 5.0)
            st_rel = torch.cat((d_q, vfov_c, extra_c), dim=-1)

        return torch.cat((rot_rel, trans_rel, intr_rel, st_rel), dim=-1).clamp(-10.0, 10.0)

    def _pool_sem_keys(self, sem_embeds: torch.Tensor, grid_thw: torch.Tensor, bins: int) -> torch.Tensor:
        """Pool frozen visual semantics `(N_tok, D_sem)` to `(K * (bins*bins + 1), D_sem)`."""
        counts = [(int(t) * int(h) * int(w)) // 4 for t, h, w in grid_thw.tolist()]
        splits = torch.split(sem_embeds.detach(), counts, dim=0)
        out = []
        for s_f, grow in zip(splits, grid_thw.tolist()):
            gh, gw = max(1, int(grow[1]) // 2), max(1, int(grow[2]) // 2)
            # (1, D, gh, gw) -> adaptive_avg_pool2d -> (bins*bins, D)
            grid_2d = s_f.view(gh, gw, self.hidden_sem).permute(2, 0, 1).unsqueeze(0).float()
            pooled = F.adaptive_avg_pool2d(grid_2d, (bins, bins))[0].permute(1, 2, 0).reshape(bins * bins, self.hidden_sem)
            frame_mean = pooled.mean(dim=0, keepdim=True)
            out.append(torch.cat((pooled, frame_mean), dim=0))
        return torch.cat(out, dim=0)  # (K*(bins*bins+1), D_sem)

    def forward(
        self,
        sem_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        maps: torch.Tensor,
        *,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        scene_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = maps.device
        dtype = self.sp_v_fc1.weight.dtype
        K = int(maps.shape[0])
        bins = 4 if K > 1 else 8
        M = bins * bins

        # 1. Pure 3D physical Values (ZERO semantics, ZERO bias, ZERO PE!)
        c = ((maps.float() - 0.5) / 0.4).clamp(-2.0, 2.0)
        if float(c.abs().max()) > 1e-6:
            H, W = c.shape[-2:]
            ys_p = torch.linspace(-0.5, 0.5, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
            xs_p = torch.linspace(-0.5, 0.5, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
            c = c.clone()
            for ch_i, ramp in ((0, xs_p), (1, ys_p)):
                slope = (c[:, ch_i : ch_i + 1] * ramp).mean(dim=(2, 3), keepdim=True) / (ramp * ramp).mean().clamp_min(1e-6)
                c[:, ch_i : ch_i + 1] = c[:, ch_i : ch_i + 1] - slope * ramp

        pw_xyz = self._unproject_world_xyz(maps, extrinsics, intrinsics, bins=bins)
        sp_raw = self._bin_stats_48(c, pw_xyz, bins=bins).to(dtype)                  # (K, M, 48)
        v_sp = self.sp_v_fc2(torch.tanh(self.sp_v_fc1(sp_raw)))                      # (K, M, D)
        v_sp_m = v_sp.mean(dim=(0, 1), keepdim=True)
        v_sp = (v_sp - v_sp_m) + 0.35 * torch.tanh(self.diff_proj(v_sp - v_sp_m))
        v_sp = v_sp - v_sp.mean(dim=(0, 1), keepdim=True)

        p24 = self._centered_pose24(K, device, extrinsics, intrinsics, scene_stats).to(dtype)
        v_pose = self.pose_v_fc2(torch.tanh(self.pose_v_fc1(p24))).unsqueeze(1)      # (K, 1, D)
        if K > 1:
            v_pose = v_pose - 0.5 * v_pose.mean(dim=0, keepdim=True)

        v_all = torch.cat((v_sp, v_pose), dim=1).reshape(K * (M + 1), self.mem_dim)
        v_all = v_all - v_all.mean(dim=-1, keepdim=True)
        mem_v = self._rms_zero_safe(v_all)                                           # (L_mem, D)

        # 2. Semantic + 3D Coordinate Keys (ZERO map features -> object-level lookup & zero self-selection bias!)
        sem_pooled = self._pool_sem_keys(sem_embeds, grid_thw, bins=bins).to(dtype)  # (L_mem, 5120)
        sem_k = self.sem_key_proj(self.sem_norm(sem_pooled))

        ys = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / float(bins)
        xs = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / float(bins)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        yx_one = torch.cat((torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1), torch.full((1, 2), 0.5, device=device)), dim=0)
        is_pose_one = torch.cat((torch.zeros(M, 1, device=device), torch.ones(1, 1, device=device)), dim=0)
        pe_parts = []
        for ti in range(K):
            tau = torch.full((M + 1,), float(ti) / float(max(1, K - 1)), device=device, dtype=torch.float32)
            pe_parts.append(torch.cat((_fourier_time(tau), _fourier_2d(yx_one[:, 0], yx_one[:, 1]), is_pose_one), dim=-1))
        pe_all = torch.cat(pe_parts, dim=0).to(dtype)

        mem_k = self.key_norm(sem_k + self.key_pe_proj(pe_all))
        return mem_k, mem_v


class CoGTTopLayerReadoutV6(nn.Module):
    """Lightweight Regularized Zero-Init Cross-Attention Readout (inner=512, dropout=0.10) on LLM layer >= 50."""

    def __init__(self, hidden_size: int = 5120, mem_dim: int = 512, num_heads: int = 8, head_dim: int = 64, dropout: float = 0.10) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.mem_dim = int(mem_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim  # 512

        self.norm_h = nn.RMSNorm(self.hidden_size, eps=1e-5)
        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.mem_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.mem_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=False)
        self.drop = nn.Dropout(dropout)

        self.token_gate = nn.Sequential(
            nn.Linear(self.hidden_size, 128, bias=False),
            nn.SiLU(),
            nn.Linear(128, 1, bias=True),
        )
        nn.init.zeros_(self.token_gate[2].weight)
        nn.init.constant_(self.token_gate[2].bias, 0.5)
        # Task-split gates: QA vs Camera no longer share one alpha (v6.3 seesaw fix).
        self.alpha = nn.Parameter(torch.zeros(1))
        self.alpha_cam = nn.Parameter(torch.zeros(1))

    def _active_alpha(self, task: str = "qa") -> torch.Tensor:
        return self.alpha_cam if task == "camera" else self.alpha

    def forward(
        self,
        hidden_states: torch.Tensor,
        mem_pair: tuple[torch.Tensor, torch.Tensor],
        *,
        task: str = "qa",
    ) -> torch.Tensor:
        alpha_param = self._active_alpha(task)
        if not self.training and float(alpha_param.detach().abs()) == 0.0:
            return hidden_states
        mem_k, mem_v = mem_pair
        orig_dtype = hidden_states.dtype
        B, T, _ = hidden_states.shape
        L_m = mem_k.shape[0]
        with torch.autocast(device_type=hidden_states.device.type, dtype=torch.bfloat16):
            h_n = self.norm_h(hidden_states)
            q = self.q_proj(h_n).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(mem_k).view(1, L_m, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(mem_v).view(1, L_m, self.num_heads, self.head_dim).transpose(1, 2)
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)).float() * scale, dim=-1).to(v.dtype)
            attn = self.drop(attn)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.inner_dim)
            delta = self.drop(self.out_proj(ctx))
            g = torch.sigmoid(self.token_gate(h_n))
            alpha_s = torch.tanh(alpha_param).to(delta.dtype)
            out = hidden_states + (alpha_s * g * delta).to(orig_dtype)
        return out


def destroy_camera_geometry(
    maps: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    scene_stats: torch.Tensor,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Actively destroy Camera-usable geometry so shuffled memory cannot still solve calibration.

    Donor packs alone often keep plausible depth/FoV statistics (v6.3 cam_gain_shuf ~ 0). This
    applies spatial flips, depth-channel inversion, 180° extrinsic flip + translation noise, and
    intrinsics/scene_stats FoV cue inversion under a deterministic seed.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) & 0x7FFFFFFF)
    m = maps.detach().float().flip(-1).flip(-2).clone()
    for ch in (3, 4, 5):
        if ch < m.shape[1]:
            m[:, ch] = 1.0 - m[:, ch]
    noise = torch.randn(m.shape, generator=g, dtype=torch.float32) * 0.12
    m = (m + noise.to(device=m.device)).clamp(0.0, 1.0)

    ext = extrinsics.detach().float().clone()
    eye = torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=ext.dtype, device=ext.device))
    ext[:, :3, :3] = eye @ ext[:, :3, :3]
    t_noise = torch.randn(ext.shape[0], 3, generator=g, dtype=torch.float32).to(device=ext.device) * 2.0
    ext[:, :3, 3] = -ext[:, :3, 3] + t_noise

    intr = intrinsics.detach().float().clone()
    fx, fy = intr[:, 0, 0].clone(), intr[:, 1, 1].clone()
    scale = (0.50 + 1.00 * torch.rand(intr.shape[0], generator=g, dtype=torch.float32)).to(device=intr.device)
    intr[:, 0, 0] = fy * scale
    intr[:, 1, 1] = fx / scale.clamp_min(0.25)
    intr[:, 0, 2] = 1.0 - intr[:, 0, 2]
    intr[:, 1, 2] = 1.0 - intr[:, 1, 2]

    st = scene_stats.detach().float().clone()
    st_noise = torch.randn(st.shape, generator=g, dtype=torch.float32).to(device=st.device) * 0.45
    st = st + st_noise
    if st.shape[-1] > 5:
        st[:, 5] = 1.25 - st[:, 5]
    if st.shape[0] > 1:
        st = st.flip(0)
    return m, ext, intr, st


@contextlib.contextmanager
def cogt_memory_scope(model: Any, mem_pair: tuple[torch.Tensor, torch.Tensor] | None):
    prev = getattr(model, "_active_cogt_memory", None)
    model._active_cogt_memory = mem_pair
    try:
        yield
    finally:
        model._active_cogt_memory = prev


def attach_cogt_v6(
    model: Any,
    *,
    readout_layers: tuple[int, ...] = TOP_READOUT_LAYERS,
    mem_dim: int = 512,
    dropout: float = 0.10,
    direct_2d_mode: bool = False,
    unfreeze_3d_geo: bool = False,
) -> dict[str, list[nn.Parameter]]:
    """Attach CoGT v6 (Semantic-Keyed 3D World XYZ + Lightweight Regularized Top-Layer Readout).

    When `direct_2d_mode=True`:
      - Direct (`cogt_maps=None`) runs clean 2D vision (Qwen3-VL + DINOv3-H+, 3D feature extractor zeroed, SGF off).
      - CoGT (`cogt_maps!=None`) runs full 3D geometry (Qwen3-VL + DINOv3-H+ + 3D feature extractor + SGF + CoGT v6).
      - When `unfreeze_3d_geo=True` alongside `direct_2d_mode=True`, the 3D feature extractor adapters + `sgf_merger`
        are ALSO trainable exclusively on the 3D CoGT path (0.0 effect on 2D Direct & 0.0 H3 Layer-50 diff!).
    """
    from spatialworld_r1_state.understanding.model import ImageView
    from spatialworld_r1_state.understanding.experts import understanding_route

    for li in readout_layers:
        if li < model.generation_layer:
            raise ValueError(f"Readout layer {li} must be >= generation_layer ({model.generation_layer})!")

    device = model.device
    hidden = model.text_encoder.model.visual.merger.linear_fc2.out_features

    # Freeze ENTIRE base model (2D Direct `off` is 100.000% locked!)
    model.eval().requires_grad_(False)

    sem3d_mem = CoGTSemantic3DMemoryV6(hidden_sem=hidden, mem_dim=mem_dim).to(device=device, dtype=torch.float32)
    top_readouts = nn.ModuleDict({
        str(li): CoGTTopLayerReadoutV6(hidden_size=hidden, mem_dim=mem_dim, num_heads=8, head_dim=64, dropout=dropout).to(device=device, dtype=torch.float32)
        for li in readout_layers
    })

    model.experts.cogt_v6_memory = sem3d_mem
    model.experts.cogt_v6_readouts = top_readouts
    model.cogt_enabled = True
    model._cogt_v6_layers = tuple(readout_layers)
    model._cogt_v6_direct_2d = bool(direct_2d_mode)
    model._active_cogt_memory = None

    sem3d_mem.requires_grad_(True)
    top_readouts.requires_grad_(True)

    geo_3d_params: list[nn.Parameter] = []
    if direct_2d_mode and unfreeze_3d_geo:
        # Unfreeze ONLY the 3D feature extractor LoRA adapters (keep sgf_merger FROZEN to prevent Camera drift!)
        geo3d_prefix = f"geometry_{model.geometry[1].geometry_name}_" if (model.geometry is not None and len(model.geometry) > 1) else ""
        for name, ex in model.experts.experts.items():
            if geo3d_prefix and name.startswith(geo3d_prefix):
                ex.a.requires_grad_(True)
                ex.b.requires_grad_(True)
                geo_3d_params.extend([ex.a, ex.b])

    model._cogt_task = "qa"
    handles = []
    for li in readout_layers:
        mod = top_readouts[str(li)]
        def _make_hook(readout_mod: CoGTTopLayerReadoutV6):
            def _hook(_layer, _inputs, output):
                mem_pair = getattr(model, "_active_cogt_memory", None)
                if mem_pair is None or not _Route.enabled:
                    return output
                task = getattr(model, "_cogt_task", "qa")
                if isinstance(output, tuple):
                    return (readout_mod(output[0], mem_pair, task=task), *output[1:])
                return readout_mod(output, mem_pair, task=task)
            return _hook
        handles.append(model.language_model.layers[li].register_forward_hook(_make_hook(mod)))
    model._cogt_v6_hooks = handles

    orig_view_images = model.view_images

    def build_2d_direct_view(pixel_values, image_grid_thw, images=None):
        """Clean 2D Direct view: Qwen3-VL + DINOv3-H+ only (3D feature extractor zeroed, SGF off)."""
        with torch.no_grad():
            grid = image_grid_thw.to(device)
            with understanding_route():
                features = model.text_encoder.model.get_image_features(
                    pixel_values.to(device, model.text_encoder.dtype), grid
                )
                if isinstance(features, tuple):
                    image_embeds, deepstack = features
                else:
                    image_embeds, deepstack = features.pooler_output, features.deepstack_features
                embeds_q = torch.cat(list(image_embeds))
                deepstack_list = list(deepstack)
                if model.geometry is not None and images is not None:
                    n_imgs = int(grid.shape[0])
                    geo_parts = []
                    for s in range(0, n_imgs, 4):
                        e = min(n_imgs, s + 4)
                        f_sub, g_sub = images[s:e], grid[s:e]
                        _, rows, cols = (int(v) for v in g_sub[0].tolist())
                        imgs_f = f_sub.to(device).float() / 255.0
                        p0 = model.geometry[0].tokens(imgs_f, (rows, cols))
                        p1 = torch.zeros((*p0.shape[:-1], model.geometry[1].width), device=device, dtype=p0.dtype)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                            gp = model.experts.geometry_merger([p0, p1])
                        geo_parts.append(gp)
                    embeds_q = embeds_q + torch.cat(geo_parts, dim=0).to(embeds_q.dtype)
            return ImageView(embeds_q, grid, deepstack_list)

    def build_clean_direct_view(pixel_values, image_grid_thw, images=None, *, force_3d: bool = False):
        if direct_2d_mode and not force_3d:
            return build_2d_direct_view(pixel_values, image_grid_thw, images=images)
        # Full 3D geometry view (Qwen3-VL + DINOv3 + 3D feature extractor + SGF); keeps grad if unfreeze_3d_geo & training!
        keep_grad = bool(unfreeze_3d_geo and torch.is_grad_enabled() and len(geo_3d_params) > 0)
        ctx = contextlib.nullcontext() if keep_grad else torch.no_grad()
        from torch.utils.checkpoint import checkpoint as grad_ckpt
        with ctx:
            grid = image_grid_thw.to(device)
            with understanding_route():
                with torch.no_grad():
                    features = model.text_encoder.model.get_image_features(
                        pixel_values.to(device, model.text_encoder.dtype), grid
                    )
                    if isinstance(features, tuple):
                        image_embeds, deepstack = features
                    else:
                        image_embeds, deepstack = features.pooler_output, features.deepstack_features
                    embeds_q = torch.cat(list(image_embeds))
                    deepstack_list = list(deepstack)
                if model.geometry is not None and images is not None:
                    n_imgs = int(grid.shape[0])
                    geo_parts = []
                    for s in range(0, n_imgs, 4):
                        e = min(n_imgs, s + 4)
                        f_sub, g_sub = images[s:e], grid[s:e]
                        if keep_grad and n_imgs > 4:
                            def _gfn(fi, gi):
                                with understanding_route():
                                    return model.geometry_tokens(fi, gi)
                            geo_parts.append(grad_ckpt(_gfn, f_sub, g_sub, use_reentrant=False))
                        else:
                            geo_parts.append(model.geometry_tokens(f_sub, g_sub))
                    geo_part = torch.cat(geo_parts, dim=0).to(embeds_q.dtype)
                    embeds_q = embeds_q + geo_part
                    if model.sgf_enabled:
                        with torch.autocast(device_type=embeds_q.device.type, dtype=torch.bfloat16):
                            embeds_q = model.experts.sgf_merger(embeds_q, geo_part, grid).to(embeds_q.dtype)
            return ImageView(embeds_q, grid, deepstack_list)

    def encode_cogt_memory(direct_view, cogt_maps, *, extrinsics=None, intrinsics=None, scene_stats=None):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            return model.experts.cogt_v6_memory(
                direct_view.embeds,
                direct_view.grid_thw,
                cogt_maps.to(device),
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                scene_stats=scene_stats,
            )

    def view_images_v6(
        pixel_values,
        image_grid_thw,
        images=None,
        cogt_maps=None,
        validity_mask=None,
        *,
        multi_seq: bool = False,
        extrinsics=None,
        intrinsics=None,
        scene_stats=None,
    ):
        if cogt_maps is None or not _Route.enabled:
            model._active_cogt_memory = None
            return build_clean_direct_view(pixel_values, image_grid_thw, images=images, force_3d=False)
        view_3d = build_clean_direct_view(pixel_values, image_grid_thw, images=images, force_3d=True)
        model._active_cogt_memory = encode_cogt_memory(
            view_3d, cogt_maps, extrinsics=extrinsics, intrinsics=intrinsics, scene_stats=scene_stats
        )
        return view_3d

    model.build_2d_direct_view = build_2d_direct_view
    model.build_clean_direct_view = build_clean_direct_view
    model.encode_cogt_memory = encode_cogt_memory
    model.view_images = view_images_v6

    orig_encode_prefix = model.encode_prefix
    def encode_prefix_v6(*args, **kwargs):
        with cogt_memory_scope(model, None):
            return orig_encode_prefix(*args, **kwargs)
    model.encode_prefix = encode_prefix_v6

    alpha_params = []
    for li in readout_layers:
        alpha_params.append(top_readouts[str(li)].alpha)
        alpha_params.append(top_readouts[str(li)].alpha_cam)
    alpha_ids = {id(x) for x in alpha_params}
    readout_rest = [p for p in top_readouts.parameters() if id(p) not in alpha_ids]
    out_pg = {
        "alpha_gates": alpha_params,
        "top_readouts": readout_rest,
        "sem3d_memory": list(sem3d_mem.parameters()),
    }
    if geo_3d_params:
        out_pg["geo_3d"] = geo_3d_params
    return out_pg


def trainable_state_dict_v6(model: Any) -> dict[str, torch.Tensor]:
    sd = {}
    for prefix, mod in (
        ("cogt_v6_memory", model.experts.cogt_v6_memory),
        ("cogt_v6_readouts", model.experts.cogt_v6_readouts),
    ):
        for k, v in mod.state_dict().items():
            sd[f"{prefix}.{k}"] = v.detach().cpu().clone()
    for name, ex in model.experts.experts.items():
        parts = name.split("_", 1)
        is_top = len(parts) == 2 and parts[0].isdigit() and int(parts[0]) >= model.generation_layer
        if is_top or name.startswith("geometry_"):
            sd[f"experts.{name}.a"] = ex.a.detach().cpu().clone()
            sd[f"experts.{name}.b"] = ex.b.detach().cpu().clone()
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        for k, v in model.experts.geometry_merger.state_dict().items():
            sd[f"geometry_merger.{k}"] = v.detach().cpu().clone()
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        for k, v in model.experts.sgf_merger.state_dict().items():
            sd[f"sgf_merger.{k}"] = v.detach().cpu().clone()
    return sd


def load_trainable_state_dict_v6(model: Any, state: dict[str, torch.Tensor]) -> None:
    device = model.device
    for prefix, mod in (
        ("cogt_v6_memory.", model.experts.cogt_v6_memory),
        ("cogt_v6_readouts.", model.experts.cogt_v6_readouts),
    ):
        sub = {k.removeprefix(prefix): v.to(device) for k, v in state.items() if k.startswith(prefix)}
        # v6.3 ckpts lack alpha_cam; keep zero-init for missing keys.
        missing, unexpected = mod.load_state_dict(sub, strict=False)
        bad_missing = [k for k in missing if not k.endswith("alpha_cam")]
        if bad_missing or unexpected:
            raise RuntimeError(f"CoGT v6 load mismatch missing={bad_missing} unexpected={unexpected}")
    with torch.no_grad():
        for name, ex in model.experts.experts.items():
            if f"experts.{name}.a" in state and f"experts.{name}.b" in state:
                ex.a.copy_(state[f"experts.{name}.a"].to(ex.a))
                ex.b.copy_(state[f"experts.{name}.b"].to(ex.b))
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        gm = {k.removeprefix("geometry_merger."): v.to(device) for k, v in state.items() if k.startswith("geometry_merger.")}
        if gm:
            model.experts.geometry_merger.load_state_dict(gm, strict=True)
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        sm = {k.removeprefix("sgf_merger."): v.to(device) for k, v in state.items() if k.startswith("sgf_merger.")}
        if sm:
            model.experts.sgf_merger.load_state_dict(sm, strict=True)
