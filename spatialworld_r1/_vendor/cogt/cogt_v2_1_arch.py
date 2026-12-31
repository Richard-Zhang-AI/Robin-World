"""CoGT v2.1 Architecture: CoGT v2 + Zero-Init Multi-Frame Tile & Cross-Frame Geometric Attention.

Backward-compatible with CoGT v2 checkpoints via `load_trainable_state_dict(..., strict=False)`:
  - Single-image inputs (validity_mask=None or <=1 frame tile) run identically to CoGT v2.
  - Multi-frame mosaics (4x3 training12, 8x4 primary32, etc.) activate two zero-init residual modules:
      1. CoGTMapEncoderV2.mf_bridge: per-frame depth normalization, cross-frame relative scale,
         per-frame camera/normal summaries, and frame-to-frame camera/depth motion deltas.
      2. CoGTSpatialGroundedFusion.mf_attn: temporal-order-aware cross-frame attention over all T
         frame-level geometric summaries, gated by tanh(alpha_mf) with alpha_mf=0 at init.
  - Neutral 0.5 maps still produce exact 0.0 tokens and exact Direct outputs even on multi-frame masks.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spatialworld_r1_state.understanding.experts import _Route, experts_disabled


class _CoGTRoute:
    active: bool = False


class cogt_route:
    def __init__(self, active: bool) -> None:
        self.active = bool(active)
        self.prev = False

    def __enter__(self) -> None:
        self.prev = _CoGTRoute.active
        _CoGTRoute.active = self.active

    def __exit__(self, *args) -> None:
        _CoGTRoute.active = self.prev


def install_cogt_route_hooks() -> None:
    if getattr(_Route, "_cogt_v2_hooked", False):
        return
    orig_snapshot = _Route.snapshot
    orig_restore = _Route.restore

    @classmethod
    def snapshot_with_cogt(cls):
        return (*orig_snapshot(), _CoGTRoute.active)

    @classmethod
    def restore_with_cogt(cls, state):
        if len(state) == 4:
            orig_restore(state[:3])
            _CoGTRoute.active = bool(state[3])
        else:
            orig_restore(state)

    _Route.snapshot = snapshot_with_cogt
    _Route.restore = restore_with_cogt
    _Route._cogt_v2_hooked = True


class CoGTRoutedExpert(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0, **kwargs) -> None:
        super().__init__()
        self.scale = float(alpha) / float(rank)
        self.a = nn.Parameter(torch.empty(rank, in_features))
        self.b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def hook(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
        if not (_Route.enabled and _CoGTRoute.active):
            return None
        x = inputs[0]
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
        return output + delta


def _contiguous_spans(mask_1d: torch.Tensor) -> list[tuple[int, int]]:
    vals = mask_1d.bool().tolist()
    spans: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(vals):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(vals)))
    return spans


def detect_frame_tiles(valid_2d: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Detect row-major rectangular frame tiles `(y0, y1, x0, x1)` from a `(H, W)` bool mask."""
    row_spans = _contiguous_spans(valid_2d.any(dim=1))
    tiles: list[tuple[int, int, int, int]] = []
    for y0, y1 in row_spans:
        col_spans = _contiguous_spans(valid_2d[y0:y1, :].any(dim=0))
        for x0, x1 in col_spans:
            if valid_2d[y0:y1, x0:x1].any():
                tiles.append((y0, y1, x0, x1))
    return tiles


def _fourier_time(tau: torch.Tensor) -> torch.Tensor:
    """Encode normalized time `tau` in `[0, 1]` into 8 sin/cos harmonics."""
    freqs = tau.new_tensor([1.0, 2.0, 4.0, 8.0]) * math.pi
    ang = tau[..., None] * freqs
    return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)


class CoGTMapEncoderV2(nn.Module):
    """Modality-separated, scale-preserving patch encoder + zero-init multi-frame tile bridge."""

    def __init__(self, hidden: int = 5120, patch_size: int = 16, merge: int = 2) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.patch_size = int(patch_size)
        self.merge = int(merge)
        m2 = self.merge * self.merge

        # Base CoGT v2 projections (100% compatible with run2 checkpoints)
        self.cam_in = 12
        self.depth_in = 9
        self.normal_in = 9

        self.cam_norm = nn.RMSNorm(self.cam_in, eps=1e-5)
        self.depth_norm = nn.RMSNorm(self.depth_in, eps=1e-5)
        self.normal_norm = nn.RMSNorm(self.normal_in, eps=1e-5)

        self.cam_proj = nn.Linear(m2 * self.cam_in, 1024, bias=False)
        self.depth_proj = nn.Linear(m2 * self.depth_in, 1024, bias=False)
        self.normal_proj = nn.Linear(m2 * self.normal_in, 1024, bias=False)

        self.out_proj = nn.Linear(3072, self.hidden, bias=False)
        self.out_norm = nn.RMSNorm(self.hidden, eps=1e-5)

        # v2.1 Multi-frame tile bridge (zero-init out_proj -> step-0 == run2 exact; 0 on neutral 0.5 maps!)
        self.mf_in = 13  # d_tile_z(1), d_tile_rel(1), d_tile_std(1), c_tile(3), n_tile(3), dc_dt(3), dd_dt(1)
        self.mf_norm = nn.RMSNorm(self.mf_in, eps=1e-5)
        self.mf_proj = nn.Linear(m2 * self.mf_in, 512, bias=False)
        self.mf_out_proj = nn.Linear(512, self.hidden, bias=False)
        nn.init.zeros_(self.mf_out_proj.weight)

    def _masked_resample(self, maps: torch.Tensor, rows: int, cols: int, mask: torch.Tensor | None):
        size = (rows * self.patch_size, cols * self.patch_size)
        x = maps.float()
        if mask is None:
            vals = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            valid = torch.ones((x.shape[0], 1, *size), dtype=torch.bool, device=x.device)
            return vals, valid
        if mask.ndim == 3:
            mask = mask[:, None]
        m = mask.bool()
        if tuple(m.shape) != (x.shape[0], 1, *x.shape[-2:]):
            raise ValueError("Validity mask must align with (B, 1, H, W) maps")
        clean = torch.where(m, x, torch.zeros_like(x))
        w = F.interpolate(m.float(), size=size, mode="bilinear", align_corners=False)
        vals = F.interpolate(clean, size=size, mode="bilinear", align_corners=False) / w.clamp_min(1e-6)
        valid = w >= (1.0 - 1e-6)
        vals = torch.where(valid, vals, torch.zeros_like(vals))
        return vals, valid

    def _patch_moments(self, tensor: torch.Tensor, valid: torch.Tensor, rows: int, cols: int):
        b, _, _, _ = tensor.shape
        p = self.patch_size
        dx = F.pad(tensor[:, :, :, 1:] - tensor[:, :, :, :-1], (0, 1))
        dy = F.pad(tensor[:, :, 1:, :] - tensor[:, :, :-1, :], (0, 0, 0, 1))
        right = F.pad(valid[:, :, :, 1:], (0, 1), value=False)
        below = F.pad(valid[:, :, 1:, :], (0, 0, 0, 1), value=False)
        gx_v = valid & right
        gy_v = valid & below
        g_v = gx_v & gy_v
        g_sq = dx * dx + dy * dy
        gmag = torch.sqrt(g_sq.clamp_min(1e-12)) * (g_sq > 0)

        def pack(arr):
            return arr.reshape(b, arr.shape[1], rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows, cols, arr.shape[1], p * p)

        pix = pack(tensor)
        w = pack(valid.float())
        cnt = w.sum(-1)
        mean = (pix * w).sum(-1) / cnt.clamp_min(1.0)
        var = (((pix - mean[..., None]) ** 2) * w).sum(-1) / cnt.clamp_min(1.0)
        std = torch.sqrt(var.clamp_min(1e-12)) * (var > 0)

        gx_m = (pack(dx) * pack(gx_v.float())).sum(-1) / pack(gx_v.float()).sum(-1).clamp_min(1.0)
        gy_m = (pack(dy) * pack(gy_v.float())).sum(-1) / pack(gy_v.float()).sum(-1).clamp_min(1.0)
        gm_m = (pack(gmag) * pack(g_v.float())).sum(-1) / pack(g_v.float()).sum(-1).clamp_min(1.0)

        inf_hi = torch.where(w > 0, pix, torch.full_like(pix, 1e6))
        inf_lo = torch.where(w > 0, pix, torch.full_like(pix, -1e6))
        has = cnt > 0
        pmin = torch.where(has, inf_hi.amin(-1), torch.zeros_like(mean))
        pmax = torch.where(has, inf_lo.amax(-1), torch.zeros_like(mean))
        coverage = cnt[..., 0] / float(p * p)
        nonempty = cnt[..., 0] > 0
        return mean, std, pmin, pmax, gx_m, gy_m, gm_m, coverage, nonempty

    def _patch_mean(self, tensor: torch.Tensor, valid: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        b, c, _, _ = tensor.shape
        p = self.patch_size
        pix = tensor.reshape(b, c, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows, cols, c, p * p)
        w = valid.float().reshape(b, 1, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows, cols, 1, p * p)
        return (pix * w).sum(-1) / w.sum(-1).clamp_min(1.0)

    def forward(
        self,
        maps: torch.Tensor,
        grid: torch.Tensor,
        validity_mask: torch.Tensor | None = None,
        *,
        multi_seq: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        if len({tuple(row) for row in grid.tolist()}) != 1:
            raise ValueError("CoGT map batch must share one image grid")
        _, rows, cols = (int(v) for v in grid[0].tolist())
        vals, valid = self._masked_resample(maps, rows, cols, validity_mask)
        b = vals.shape[0]
        H, W = vals.shape[-2:]

        centered = (vals - 0.5) / 0.4
        cam = centered[:, 0:3]
        depth_scalar = centered[:, 3:6].mean(dim=1, keepdim=True)
        normal = centered[:, 6:9]

        vf = valid.float()
        if multi_seq and b > 1:
            vsum_seq = vf.sum(dim=(0, 2, 3), keepdim=True).clamp_min(1.0)
            d_img_mean = ((depth_scalar * vf).sum(dim=(0, 2, 3), keepdim=True) / vsum_seq).expand(b, 1, 1, 1)
            d_img_var = ((((depth_scalar - d_img_mean) ** 2) * vf).sum(dim=(0, 2, 3), keepdim=True) / vsum_seq).expand(b, 1, 1, 1)
        else:
            vsum = vf.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
            d_img_mean = (depth_scalar * vf).sum(dim=(2, 3), keepdim=True) / vsum
            d_img_var = (((depth_scalar - d_img_mean) ** 2) * vf).sum(dim=(2, 3), keepdim=True) / vsum
        d_img_std = torch.sqrt(d_img_var).clamp_min(0.05)
        d_centered = torch.where(valid, depth_scalar - d_img_mean, torch.zeros_like(depth_scalar))
        d_zscore = torch.where(valid, (depth_scalar - d_img_mean) / d_img_std, torch.zeros_like(depth_scalar))

        c_mean, c_std, _, _, c_gx, c_gy, _, cov, nonempty = self._patch_moments(cam, valid, rows, cols)
        d_mean, d_std, d_min, d_max, d_gx, d_gy, d_gm, _, _ = self._patch_moments(depth_scalar, valid, rows, cols)
        dc_mean, *_ = self._patch_moments(d_centered, valid, rows, cols)
        dz_mean, *_ = self._patch_moments(d_zscore, valid, rows, cols)
        n_mean, n_std, _, _, _, _, n_gm, _, _ = self._patch_moments(normal, valid, rows, cols)

        cam_feat = self.cam_norm(torch.cat((c_mean, c_std, c_gx, c_gy), dim=-1)) * nonempty[..., None]
        depth_feat = self.depth_norm(torch.cat((d_mean, d_min, d_max, d_std, dc_mean, dz_mean, d_gx, d_gy, d_gm), dim=-1)) * nonempty[..., None]
        norm_feat = self.normal_norm(torch.cat((n_mean, n_std, n_gm), dim=-1)) * nonempty[..., None]

        m = self.merge
        def merge2x2(feat):
            w = feat.reshape(b, rows // m, m, cols // m, m, feat.shape[-1]).permute(0, 1, 3, 2, 4, 5)
            return w.reshape(b * (rows // m) * (cols // m), m * m * feat.shape[-1])

        h = torch.cat(
            (
                F.gelu(self.cam_proj(merge2x2(cam_feat))),
                F.gelu(self.depth_proj(merge2x2(depth_feat))),
                F.gelu(self.normal_proj(merge2x2(norm_feat))),
            ),
            dim=-1,
        )
        tokens = self.out_norm(self.out_proj(F.gelu(h)))
        token_valid = cov.reshape(b, rows // m, m, cols // m, m).permute(0, 1, 3, 2, 4).flatten(-2).mean(-1).reshape(-1)

        # Multi-frame tile representation (either validity_mask >1 tiles OR native multi_seq b>1)
        t_per_img: list[int] = [1] * b
        tok_per_img = (rows // m) * (cols // m)
        token_frame_id = torch.full((b * tok_per_img,), -1, dtype=torch.long, device=vals.device)

        if multi_seq and b > 1:
            mf_map = vals.new_zeros((b, self.mf_in, H, W))
            prev_c = vals.new_zeros((3,))
            prev_d = vals.new_zeros((1,))
            img_mean_s = d_img_mean[0, 0, 0, 0]
            img_std_s = d_img_std[0, 0, 0, 0]
            for ti in range(b):
                vm_t = valid[ti, 0]
                vf_t = vm_t.float()
                cnt_t = vf_t.sum().clamp_min(1.0)
                d_t = depth_scalar[ti, 0]
                c_t = cam[ti]
                n_t = normal[ti]
                d_t_mean = (d_t * vf_t).sum() / cnt_t
                d_t_var = (((d_t - d_t_mean) ** 2) * vf_t).sum() / cnt_t
                d_t_std = torch.sqrt(d_t_var.clamp_min(1e-12)) * (d_t_var > 0)
                d_t_z = torch.where(d_t_std > 0, (d_t - d_t_mean) / d_t_std.clamp_min(0.02), torch.zeros_like(d_t))
                d_t_rel = (d_t_mean - img_mean_s) / img_std_s
                c_t_mean = (c_t * vf_t[None]).sum(dim=(1, 2)) / cnt_t
                n_t_mean = (n_t * vf_t[None]).sum(dim=(1, 2)) / cnt_t
                if ti == 0:
                    dc_dt = torch.zeros_like(c_t_mean)
                    dd_dt = torch.zeros_like(d_t_mean).unsqueeze(0)
                else:
                    dc_dt = c_t_mean - prev_c
                    dd_dt = (d_t_mean - prev_d.squeeze(0)).unsqueeze(0)
                prev_c = c_t_mean
                prev_d = d_t_mean.unsqueeze(0)
                mf_map[ti, 0] = torch.where(vm_t, d_t_z, 0.0)
                mf_map[ti, 1] = torch.where(vm_t, d_t_rel, 0.0)
                mf_map[ti, 2] = torch.where(vm_t, d_t_std, 0.0)
                mf_map[ti, 3:6] = torch.where(vm_t[None], c_t_mean[:, None, None], 0.0)
                mf_map[ti, 6:9] = torch.where(vm_t[None], n_t_mean[:, None, None], 0.0)
                mf_map[ti, 9:12] = torch.where(vm_t[None], dc_dt[:, None, None], 0.0)
                mf_map[ti, 12:13] = torch.where(vm_t[None], dd_dt[:, None, None], 0.0)
                token_frame_id[ti * tok_per_img : (ti + 1) * tok_per_img] = ti
            mf_patch = self._patch_mean(mf_map, valid, rows, cols)
            mf_feat = self.mf_norm(mf_patch) * nonempty[..., None]
            mf_tokens = self.mf_out_proj(F.gelu(self.mf_proj(merge2x2(mf_feat))))
            tokens = tokens + mf_tokens
            t_per_img = [b]
        elif validity_mask is not None:
            mf_map = vals.new_zeros((b, self.mf_in, H, W))
            any_mf = False
            for bi in range(b):
                tiles = detect_frame_tiles(valid[bi, 0])
                if len(tiles) <= 1:
                    continue
                any_mf = True
                T = len(tiles)
                t_per_img[bi] = T
                tile_id_hw = torch.full((H, W), -1, dtype=torch.long, device=vals.device)
                prev_c = vals.new_zeros((3,))
                prev_d = vals.new_zeros((1,))
                img_mean_b = d_img_mean[bi, 0, 0, 0]
                img_std_b = d_img_std[bi, 0, 0, 0]

                for ti, (y0, y1, x0, x1) in enumerate(tiles):
                    vm_t = valid[bi, 0, y0:y1, x0:x1]
                    if not vm_t.any():
                        continue
                    tile_id_hw[y0:y1, x0:x1] = torch.where(vm_t, ti, tile_id_hw[y0:y1, x0:x1])
                    vf_t = vm_t.float()
                    cnt_t = vf_t.sum().clamp_min(1.0)

                    d_t = depth_scalar[bi, 0, y0:y1, x0:x1]
                    c_t = cam[bi, :, y0:y1, x0:x1]
                    n_t = normal[bi, :, y0:y1, x0:x1]

                    d_t_mean = (d_t * vf_t).sum() / cnt_t
                    d_t_var = (((d_t - d_t_mean) ** 2) * vf_t).sum() / cnt_t
                    d_t_std = torch.sqrt(d_t_var.clamp_min(1e-12)) * (d_t_var > 0)
                    d_t_z = torch.where(d_t_std > 0, (d_t - d_t_mean) / d_t_std.clamp_min(0.02), torch.zeros_like(d_t))
                    d_t_rel = (d_t_mean - img_mean_b) / img_std_b

                    c_t_mean = (c_t * vf_t[None]).sum(dim=(1, 2)) / cnt_t
                    n_t_mean = (n_t * vf_t[None]).sum(dim=(1, 2)) / cnt_t

                    if ti == 0:
                        dc_dt = torch.zeros_like(c_t_mean)
                        dd_dt = torch.zeros_like(d_t_mean).unsqueeze(0)
                    else:
                        dc_dt = c_t_mean - prev_c
                        dd_dt = (d_t_mean - prev_d.squeeze(0)).unsqueeze(0)
                    prev_c = c_t_mean
                    prev_d = d_t_mean.unsqueeze(0)

                    mf_map[bi, 0, y0:y1, x0:x1] = torch.where(vm_t, d_t_z, 0.0)
                    mf_map[bi, 1, y0:y1, x0:x1] = torch.where(vm_t, d_t_rel, 0.0)
                    mf_map[bi, 2, y0:y1, x0:x1] = torch.where(vm_t, d_t_std, 0.0)
                    mf_map[bi, 3:6, y0:y1, x0:x1] = torch.where(vm_t[None], c_t_mean[:, None, None], 0.0)
                    mf_map[bi, 6:9, y0:y1, x0:x1] = torch.where(vm_t[None], n_t_mean[:, None, None], 0.0)
                    mf_map[bi, 9:12, y0:y1, x0:x1] = torch.where(vm_t[None], dc_dt[:, None, None], 0.0)
                    mf_map[bi, 12:13, y0:y1, x0:x1] = torch.where(vm_t[None], dd_dt[:, None, None], 0.0)

                # Assign each 2x2 merged token to its majority valid tile id
                p_all = self.patch_size * m
                tid_cells = tile_id_hw.reshape(rows // m, p_all, cols // m, p_all).permute(0, 2, 1, 3).reshape(tok_per_img, p_all * p_all)
                # Mode over >=0 ids (tiles are disjoint and separated by >=6px)
                tok_fid = torch.full((tok_per_img,), -1, dtype=torch.long, device=vals.device)
                best_cnt = torch.zeros((tok_per_img,), dtype=torch.long, device=vals.device)
                for ti in range(T):
                    cnt_ti = (tid_cells == ti).sum(dim=-1)
                    better = cnt_ti > best_cnt
                    tok_fid = torch.where(better, ti, tok_fid)
                    best_cnt = torch.maximum(best_cnt, cnt_ti)
                token_frame_id[bi * tok_per_img : (bi + 1) * tok_per_img] = tok_fid

            if any_mf:
                mf_patch = self._patch_mean(mf_map, valid, rows, cols)
                mf_feat = self.mf_norm(mf_patch) * nonempty[..., None]
                mf_tokens = self.mf_out_proj(F.gelu(self.mf_proj(merge2x2(mf_feat))))
                tokens = tokens + mf_tokens

        tokens = torch.where(token_valid[:, None] > 0, tokens * token_valid[:, None].to(tokens.dtype), torch.zeros_like(tokens))
        return tokens, token_valid, token_frame_id, t_per_img


class CoGTSpatialGroundedFusion(nn.Module):
    """Selective SGF cross-attention + local patch-aligned gate + zero-init Cross-Frame Geometric Attention."""

    def __init__(self, hidden_size: int = 5120, num_heads: int = 16, head_dim: int = 128, eps: float = 1e-4) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.eps = float(eps)

        self.norm_sem = nn.RMSNorm(self.hidden_size)
        self.norm_geo = nn.RMSNorm(self.hidden_size)

        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=False)

        self.importance_gate = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 8),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 8, self.num_heads),
        )
        self.local_gate = nn.Sequential(
            nn.Linear(self.hidden_size, 512),
            nn.SiLU(),
            nn.Linear(512, self.hidden_size),
        )
        self.local_proj = nn.Sequential(
            nn.Linear(self.hidden_size, 1024, bias=False),
            nn.GELU(),
            nn.Linear(1024, self.hidden_size, bias=False),
        )

        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_local = nn.Parameter(torch.zeros(1))

        # v2.1 Cross-Frame Geometric Summary Attention (8 heads x 128 = 1024; zero-init alpha_mf=0)
        self.mf_heads = 8
        self.mf_dim = 128
        self.mf_inner = self.mf_heads * self.mf_dim
        self.mf_q_proj = nn.Linear(self.hidden_size, self.mf_inner, bias=False)
        self.mf_k_proj = nn.Linear(self.hidden_size, self.mf_inner, bias=False)
        self.mf_v_proj = nn.Linear(self.hidden_size, self.mf_inner, bias=False)
        self.mf_out_proj = nn.Linear(self.mf_inner, self.hidden_size, bias=False)
        self.mf_time_q = nn.Linear(8, self.mf_inner, bias=False)
        self.mf_time_k = nn.Linear(8, self.mf_inner, bias=False)
        self.alpha_mf = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        sem_embeds: torch.Tensor,
        geo_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        token_valid: torch.Tensor | None = None,
        token_frame_id: torch.Tensor | None = None,
        t_per_img: list[int] | None = None,
        *,
        multi_seq: bool = False,
    ) -> torch.Tensor:
        counts = [(int(t) * int(h) * int(w)) // 4 for t, h, w in grid_thw.tolist()]
        sem_norm = self.norm_sem(sem_embeds)
        geo_norm = self.norm_geo(geo_embeds)

        sem_splits = torch.split(sem_norm, counts, dim=0)
        geo_splits = torch.split(geo_norm, counts, dim=0)
        val_splits = torch.split(token_valid, counts, dim=0) if token_valid is not None else [None] * len(counts)
        fid_splits = torch.split(token_frame_id, counts, dim=0) if token_frame_id is not None else [None] * len(counts)
        seq_mode = bool(multi_seq and len(counts) > 1)
        t_list = [1] * len(counts) if seq_mode else (t_per_img if t_per_img is not None else [1] * len(counts))

        outputs = []
        scale = 1.0 / math.sqrt(self.head_dim)
        mf_scale = 1.0 / math.sqrt(self.mf_dim)

        for s_f, g_f, v_f, f_id, T in zip(sem_splits, geo_splits, val_splits, fid_splits, t_list):
            L_i = s_f.shape[0]
            q = self.q_proj(s_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)
            k = self.k_proj(g_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)
            v = self.v_proj(g_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)

            imp = torch.sigmoid(self.importance_gate(s_f))
            imp_bias = torch.log(imp.transpose(0, 1).unsqueeze(1) + self.eps)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale + imp_bias
            if v_f is not None:
                key_ok = (v_f > 0).view(1, 1, L_i)
                if bool(key_ok.any()):
                    logits = logits.masked_fill(~key_ok, -1e9)
            attn = F.softmax(logits.float(), dim=-1).to(v.dtype)
            ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(L_i, self.inner_dim)
            attn_out = self.out_proj(ctx)

            lg = torch.sigmoid(self.local_gate(s_f))
            local_out = lg * self.local_proj(g_f)
            if v_f is not None:
                v_w = v_f.to(local_out.dtype)[:, None]
                attn_out = attn_out * (v_w > 0).to(attn_out.dtype)
                local_out = local_out * v_w

            delta = (
                torch.tanh(self.alpha_attn).to(sem_embeds.dtype) * attn_out
                + torch.tanh(self.alpha_local).to(sem_embeds.dtype) * local_out
            )

            # Cross-frame geometric summary attention for multi-frame mosaics (T > 1)
            if T > 1 and f_id is not None:
                frame_geo = g_f.new_zeros((T, self.hidden_size))
                frame_ok = torch.zeros((T,), dtype=torch.bool, device=g_f.device)
                for ti in range(T):
                    sel = f_id == ti
                    if bool(sel.any()):
                        if v_f is not None:
                            w_t = v_f[sel].to(g_f.dtype)[:, None]
                            frame_geo[ti] = (g_f[sel] * w_t).sum(dim=0) / w_t.sum().clamp_min(1e-6)
                        else:
                            frame_geo[ti] = g_f[sel].mean(dim=0)
                        frame_ok[ti] = True

                tau_frame = torch.arange(T, device=g_f.device, dtype=torch.float32) / float(max(1, T - 1))
                te_frame = _fourier_time(tau_frame).to(g_f.dtype)
                tau_tok = f_id.clamp_min(0).float() / float(max(1, T - 1))
                te_tok = _fourier_time(tau_tok).to(g_f.dtype)

                q_mf = (self.mf_q_proj(s_f) + self.mf_time_q(te_tok)).view(L_i, self.mf_heads, self.mf_dim).transpose(0, 1)
                k_mf = (self.mf_k_proj(frame_geo) + self.mf_time_k(te_frame)).view(T, self.mf_heads, self.mf_dim).transpose(0, 1)
                v_mf = self.mf_v_proj(frame_geo).view(T, self.mf_heads, self.mf_dim).transpose(0, 1)

                mf_logits = torch.matmul(q_mf, k_mf.transpose(-2, -1)) * mf_scale
                if bool(frame_ok.any()):
                    mf_logits = mf_logits.masked_fill(~frame_ok.view(1, 1, T), -1e9)
                mf_attn = F.softmax(mf_logits.float(), dim=-1).to(v_mf.dtype)
                mf_ctx = torch.matmul(mf_attn, v_mf).transpose(0, 1).contiguous().view(L_i, self.mf_inner)
                mf_out = self.mf_out_proj(mf_ctx)
                if v_f is not None:
                    mf_out = mf_out * (v_f.to(mf_out.dtype)[:, None] > 0).to(mf_out.dtype)
                delta = delta + torch.tanh(self.alpha_mf).to(sem_embeds.dtype) * mf_out

            outputs.append(delta.to(sem_embeds.dtype))

        if seq_mode:
            T_seq = len(counts)
            frame_geo = geo_norm.new_zeros((T_seq, self.hidden_size))
            frame_ok = torch.zeros((T_seq,), dtype=torch.bool, device=geo_norm.device)
            for ti in range(T_seq):
                g_t, v_t = geo_splits[ti], val_splits[ti]
                if v_t is not None:
                    w_t = v_t.to(g_t.dtype)[:, None]
                    if bool((w_t > 0).any()):
                        frame_geo[ti] = (g_t * w_t).sum(dim=0) / w_t.sum().clamp_min(1e-6)
                        frame_ok[ti] = True
                else:
                    frame_geo[ti] = g_t.mean(dim=0)
                    frame_ok[ti] = True
            tau_frame = torch.arange(T_seq, device=geo_norm.device, dtype=torch.float32) / float(max(1, T_seq - 1))
            te_frame = _fourier_time(tau_frame).to(geo_norm.dtype)
            k_mf = (self.mf_k_proj(frame_geo) + self.mf_time_k(te_frame)).view(T_seq, self.mf_heads, self.mf_dim).transpose(0, 1)
            v_mf = self.mf_v_proj(frame_geo).view(T_seq, self.mf_heads, self.mf_dim).transpose(0, 1)
            alpha_mf_s = torch.tanh(self.alpha_mf).to(sem_embeds.dtype)
            for ti in range(T_seq):
                s_f, v_t = sem_splits[ti], val_splits[ti]
                L_i = s_f.shape[0]
                tau_tok = torch.full((L_i,), float(ti) / float(max(1, T_seq - 1)), dtype=torch.float32, device=s_f.device)
                te_tok = _fourier_time(tau_tok).to(s_f.dtype)
                q_mf = (self.mf_q_proj(s_f) + self.mf_time_q(te_tok)).view(L_i, self.mf_heads, self.mf_dim).transpose(0, 1)
                mf_logits = torch.matmul(q_mf, k_mf.transpose(-2, -1)) * mf_scale
                if bool(frame_ok.any()):
                    mf_logits = mf_logits.masked_fill(~frame_ok.view(1, 1, T_seq), -1e9)
                mf_attn = F.softmax(mf_logits.float(), dim=-1).to(v_mf.dtype)
                mf_ctx = torch.matmul(mf_attn, v_mf).transpose(0, 1).contiguous().view(L_i, self.mf_inner)
                mf_out = self.mf_out_proj(mf_ctx)
                if v_t is not None:
                    mf_out = mf_out * (v_t.to(mf_out.dtype)[:, None] > 0).to(mf_out.dtype)
                outputs[ti] = (outputs[ti] + alpha_mf_s * mf_out).to(sem_embeds.dtype)

        return sem_embeds + torch.cat(outputs, dim=0)


def attach_cogt_v2_1(
    model: Any,
    *,
    expert_layers: range = range(48, 64),
    expert_rank: int = 16,
    expert_alpha: float = 32.0,
) -> dict[str, list[nn.Parameter]]:
    """Upgrade an existing H3Understanding instance with CoGT v2.1 without altering Direct."""
    from spatialworld_r1_state.understanding.experts import EXPERT_TARGETS, _target_linears
    from spatialworld_r1_state.understanding.model import ImageView

    install_cogt_route_hooks()
    device = model.device
    hidden = model.text_encoder.model.visual.merger.linear_fc2.out_features
    merge = model.processor.image_processor.merge_size

    model.eval().requires_grad_(False)

    cogt_encoder = CoGTMapEncoderV2(hidden=hidden, patch_size=16, merge=merge).to(device=device, dtype=torch.float32)
    cogt_sgf = CoGTSpatialGroundedFusion(hidden_size=hidden, num_heads=16, head_dim=128).to(device=device, dtype=torch.float32)
    model.experts.cogt_v2_encoder = cogt_encoder
    model.experts.cogt_v2_sgf = cogt_sgf
    model.cogt_enabled = True

    cogt_expert_params: list[nn.Parameter] = []
    for idx in expert_layers:
        layer = model.language_model.layers[idx]
        for tname, linear in _target_linears(layer, EXPERT_TARGETS):
            ename = f"cogtv2_{idx}_{tname}"
            ex = CoGTRoutedExpert(linear.in_features, linear.out_features, expert_rank, expert_alpha, routed=True, token_masked=False)
            ex.to(device=linear.weight.device, dtype=torch.float32)
            model.experts.experts[ename] = ex
            model.experts._handles.append(linear.register_forward_hook(ex.hook))
            cogt_expert_params.extend([ex.a, ex.b])

    cogt_encoder.requires_grad_(True)
    cogt_sgf.requires_grad_(True)
    for p in cogt_expert_params:
        p.requires_grad_(True)

    orig_view_images = model.view_images
    orig_language = model._language
    orig_generate = model.generate
    orig_generate_exp = model.generate_with_expected_decimals

    from cogt_postrepair_masked_context_v2 import current_validity

    def view_images_v2_1(pixel_values, image_grid_thw, images=None, cogt_maps=None, validity_mask=None):
        with cogt_route(False):
            direct_view = orig_view_images(pixel_values, image_grid_thw, images=images, cogt_maps=None)
        if cogt_maps is None or not _Route.enabled:
            direct_view.is_cogt = False
            return direct_view
        if validity_mask is None:
            validity_mask = current_validity()
        with torch.autocast(device_type=direct_view.embeds.device.type, dtype=torch.bfloat16):
            h_cogt, token_valid, token_fid, t_per_img = model.experts.cogt_v2_encoder(
                cogt_maps.to(device), image_grid_thw.to(device), validity_mask=validity_mask.to(device) if validity_mask is not None else None
            )
            embeds = model.experts.cogt_v2_sgf(
                direct_view.embeds,
                h_cogt.to(direct_view.embeds.dtype),
                image_grid_thw.to(device),
                token_valid=token_valid,
                token_frame_id=token_fid,
                t_per_img=t_per_img,
            ).to(direct_view.embeds.dtype)
        out = ImageView(embeds, direct_view.grid_thw, direct_view.deepstack)
        out.is_cogt = True
        return out

    def language_v2_1(embeds, positions, cache, slots, view):
        use_cogt = bool(getattr(view, "is_cogt", False)) if view is not None else _CoGTRoute.active
        with cogt_route(use_cogt):
            return orig_language(embeds, positions, cache, slots, view)

    def generate_v2_1(prefix, prompt_ids, *, view=None, max_new_tokens=256):
        with cogt_route(bool(getattr(view, "is_cogt", False))):
            return orig_generate(prefix, prompt_ids, view=view, max_new_tokens=max_new_tokens)

    def generate_exp_v2_1(prefix, prompt_ids, *, view=None, max_new_tokens=256):
        with cogt_route(bool(getattr(view, "is_cogt", False))):
            return orig_generate_exp(prefix, prompt_ids, view=view, max_new_tokens=max_new_tokens)

    model.view_images = view_images_v2_1
    model._language = language_v2_1
    model.generate = generate_v2_1
    model.generate_with_expected_decimals = generate_exp_v2_1

    mf_enc_params = [
        p for n, p in cogt_encoder.named_parameters() if n.startswith("mf_")
    ]
    base_enc_params = [
        p for n, p in cogt_encoder.named_parameters() if not n.startswith("mf_")
    ]
    mf_sgf_params = [
        p for n, p in cogt_sgf.named_parameters() if n.startswith("mf_") or n == "alpha_mf"
    ]
    base_sgf_params = [
        p for n, p in cogt_sgf.named_parameters() if not (n.startswith("mf_") or n == "alpha_mf")
    ]
    return {
        "map_encoder": base_enc_params,
        "cogt_sgf": base_sgf_params,
        "mf_encoder": mf_enc_params,
        "mf_sgf": mf_sgf_params,
        "cogt_experts": cogt_expert_params,
    }


def trainable_state_dict(model: Any) -> dict[str, torch.Tensor]:
    sd = {}
    for k, v in model.experts.cogt_v2_encoder.state_dict().items():
        sd[f"cogt_v2_encoder.{k}"] = v.detach().cpu().clone()
    for k, v in model.experts.cogt_v2_sgf.state_dict().items():
        sd[f"cogt_v2_sgf.{k}"] = v.detach().cpu().clone()
    for name, ex in model.experts.experts.items():
        if name.startswith("cogtv2_"):
            sd[f"experts.{name}.a"] = ex.a.detach().cpu().clone()
            sd[f"experts.{name}.b"] = ex.b.detach().cpu().clone()
    return sd


def load_trainable_state_dict(model: Any, state: dict[str, torch.Tensor], *, strict: bool = True) -> dict[str, list[str]]:
    device = model.device
    enc_sd = {k.removeprefix("cogt_v2_encoder."): v.to(device) for k, v in state.items() if k.startswith("cogt_v2_encoder.")}
    sgf_sd = {k.removeprefix("cogt_v2_sgf."): v.to(device) for k, v in state.items() if k.startswith("cogt_v2_sgf.")}
    enc_res = model.experts.cogt_v2_encoder.load_state_dict(enc_sd, strict=strict)
    sgf_res = model.experts.cogt_v2_sgf.load_state_dict(sgf_sd, strict=strict)
    if not strict:
        bad_missing = [k for k in (*enc_res.missing_keys, *sgf_res.missing_keys) if not (k.startswith("mf_") or k == "alpha_mf")]
        if bad_missing or enc_res.unexpected_keys or sgf_res.unexpected_keys:
            raise RuntimeError(
                f"Incompatible warm-start checkpoint: bad_missing={bad_missing}, "
                f"enc_unexpected={enc_res.unexpected_keys}, sgf_unexpected={sgf_res.unexpected_keys}"
            )
    with torch.no_grad():
        for name, ex in model.experts.experts.items():
            if name.startswith("cogtv2_"):
                ex.a.copy_(state[f"experts.{name}.a"].to(ex.a))
                ex.b.copy_(state[f"experts.{name}.b"].to(ex.b))
    return {
        "enc_missing": list(enc_res.missing_keys),
        "sgf_missing": list(sgf_res.missing_keys),
    }


def atomic_replace(path, writer) -> None:
    import os
    from pathlib import Path
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
