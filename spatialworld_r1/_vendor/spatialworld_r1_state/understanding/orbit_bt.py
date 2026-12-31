"""Bullet-time orbit (v2): real-pose orbit supervision and the point-cloud cache shared by training and inference.

Both sides build the DiT condition the same way:

* depth is DA3 depth rescaled to the camera path's unit (the anchor's subject surface at ``surface_z``;
  further views are aligned to the cache they extend), not the per-image normalised disparity of v1;
* the cache is the union of view clouds (anchor, plus real memory views in training / generated views at
  inference), splatted into the target camera with normal culling;
* holes stay holes: no target-view depth, normals or RGB enter the condition.

Orbit rows (``source == "orbit_ring_gt"``) carry an ``orbit`` record written by
``scripts/build_orbit_ring_store.py``: per view, its first / middle frame in the 158-frame layout, its signed
azimuth from the anchor along the path, its 3D rotation from the anchor, and the anchor's subject pixel and
surface depth.

Frozen-game rows (``scripts/build_game_frozen_store.py``) are OmniWorld-Game clips trained as a frozen moment at
frame 0: their ``game_frozen`` record gives each frame's rotation from frame 0 and the fraction of latent cells
whose real target is valid under frozen time (static scene, outside the anchor's dynamic footprint); the cells
themselves and the anchor's engine depth live in the sample's ``game.safetensors``.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .pointcloud_bridge import fuse_multiview_pointclouds, splat_pointcloud_to_camera, unproject_rgbd_with_normals

ANGLE_BINS = ((0.0, 30.0), (30.0, 60.0), (60.0, 90.0), (90.0, 120.0), (120.0, 150.0), (150.0, 181.0))
DEFAULT_SURFACE_Z = 3.0
NATIVE_CHUNK_RGB_FRAMES = 17
NATIVE_CHUNK_REPRESENTATIVE_FRAME = 14


def native_chunk_growth_frames(
    chunk: int,
    mode: str = "representative",
    *,
    max_frame: int = 157,
    include_anchor: bool = False,
) -> list[int]:
    """Return RGB frames used to extend the progressive cloud after native chunk ``chunk``.

    The native tubelet has 17 decoded RGB frames.  Its five latent support centers are
    frames ``0, 2, 6, 10, 14``; frame 14 is the final latent's center, which is why the
    original implementation used one representative.  ``all`` is an ablation mode: it adds every
    decoded frame, except the already-known anchor frame 0 by default.
    """
    c = int(chunk)
    if c < 0:
        raise ValueError(f"chunk must be non-negative, got {chunk}")
    lo = NATIVE_CHUNK_RGB_FRAMES * c
    hi = min(int(max_frame), lo + NATIVE_CHUNK_RGB_FRAMES - 1)
    if not include_anchor and c == 0:
        lo = max(lo, 1)
    if hi < lo:
        return []
    if mode in ("representative", "rep", "14"):
        frame = min(hi, lo + (NATIVE_CHUNK_REPRESENTATIVE_FRAME - (0 if c > 0 else 1)))
        return [frame]
    if mode in ("all", "all_generated"):
        return list(range(lo, hi + 1))
    raise ValueError(f"unknown native point-cloud growth mode: {mode!r}")


def window_median(z: torch.Tensor, u: float, v: float, radius: int = 18) -> float:
    """Median of ``z`` (H, W) around normalised pixel (u, v); the image centre when (u, v) is off-frame."""
    h, w = z.shape[-2:]
    px, py = u * w, v * h
    if not (0.0 <= px < w and 0.0 <= py < h):
        px, py = w / 2.0, h / 2.0
    xi, yi = int(px), int(py)
    patch = z[..., max(0, yi - radius) : yi + radius + 1, max(0, xi - radius) : xi + radius + 1]
    return float(patch.reshape(-1).median())


@torch.no_grad()
def canonical_depth(world: Any, rgb: torch.Tensor, surface_z: float = DEFAULT_SURFACE_Z, center_px: tuple[float, float] = (0.5, 0.5)) -> torch.Tensor:
    """DA3 depth of ``rgb`` (1, 3, H, W) rescaled so the median depth around ``center_px`` equals ``surface_z``."""
    depth, _ = world.teacher.depth(rgb.float())
    med = max(window_median(depth[0], float(center_px[0]), float(center_px[1])), 1e-6)
    return (depth * (float(surface_z) / med))[:, None]


def view_cloud(
    rgb: torch.Tensor, depth: torch.Tensor, K: torch.Tensor, c2w: torch.Tensor, pixel_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h, w = rgb.shape[-2:]
    pts, cols, norms, _ = unproject_rgbd_with_normals(
        rgb, torch.zeros(1, h, w, device=rgb.device), K, c2w, include_bg_layer=False, metric_depth_override=depth,
        pixel_mask=pixel_mask,
    )
    return pts, cols, norms


@torch.no_grad()
def aligned_depth(
    world: Any,
    rgb: torch.Tensor,
    K: torch.Tensor,
    c2w: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    fallback_surface_z: float = DEFAULT_SURFACE_Z,
    min_pixels: int = 4000,
) -> torch.Tensor:
    """DA3 depth of a further view, scaled to agree with what ``cache`` renders in that view (median ratio)."""
    h, w = rgb.shape[-2:]
    depth, _ = world.teacher.depth(rgb.float())
    pts, cols, norms = cache
    proj = splat_pointcloud_to_camera(pts, cols, K, c2w, h, w, normals_world=norms, splat_radius=1)
    vis = (proj.visibility_mask[0, 0] > 0.5) & (proj.warped_metric_inv_depth[0, 0] > 1e-4)
    if int(vis.sum()) >= min_pixels:
        z_ref = 1.0 / proj.warped_metric_inv_depth[0, 0][vis]
        ratio = float((z_ref / depth[0][vis].clamp(min=1e-6)).median())
    else:
        ratio = float(fallback_surface_z) / max(window_median(depth[0], 0.5, 0.5), 1e-6)
    return (depth * ratio)[:, None]


@torch.no_grad()
def grow_cloud(
    world: Any,
    clouds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    rgb: torch.Tensor,
    K: torch.Tensor,
    c2w: torch.Tensor,
    *,
    fallback_surface_z: float = DEFAULT_SURFACE_Z,
    min_fresh: float = 0.01,
) -> bool:
    """Progressive point-cloud completion: add the pixels of view ``rgb`` that ``clouds`` does not already cover.

    The view's DA3 depth is rescaled to the cache (median ratio over co-visible pixels). Only pixels outside the
    cache's raw splat, dilated by 4 px, are unprojected, so surfaces seen before keep their earlier points (the
    anchor's first) and the fused cloud carries no duplicates of them; ``fuse_multiview_pointclouds`` thins the rest
    per voxel, earliest cloud first. Returns True when the cloud grew.
    """
    h, w = rgb.shape[-2:]
    cache = merge_clouds(clouds)
    proj = splat_pointcloud_to_camera(cache[0], cache[1], K, c2w, h, w, normals_world=cache[2], splat_radius=2)
    fresh = 1.0 - F.max_pool2d(proj.visibility_mask.float(), kernel_size=9, stride=1, padding=4)
    if float(fresh.mean()) <= min_fresh:
        return False
    depth = aligned_depth(world, rgb, K, c2w, cache, fallback_surface_z=fallback_surface_z)
    pts, cols, norms, _ = unproject_rgbd_with_normals(
        rgb, torch.zeros(1, h, w, device=rgb.device), K, c2w, include_bg_layer=False, metric_depth_override=depth,
        pixel_mask=fresh[0, 0],
    )
    clouds.append((pts, cols, norms))
    return True


def merge_clouds(clouds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(clouds) == 1:
        return clouds[0]
    return fuse_multiview_pointclouds(clouds)


def is_orbit_row(row: dict[str, Any]) -> bool:
    return str(row.get("source", "")) == "orbit_ring_gt" and isinstance(row.get("orbit"), dict)


def choose_orbit_queries(meta: dict[str, Any], rng: random.Random, count: int) -> list[int]:
    """View indices (1..K-1) from ``count`` distinct rotation bins, bins drawn uniformly."""
    rot = meta["view_rot_deg"]
    by_bin: dict[int, list[int]] = {}
    for j in range(1, len(rot)):
        for b, (lo, hi) in enumerate(ANGLE_BINS):
            if lo <= float(rot[j]) < hi:
                by_bin.setdefault(b, []).append(j)
                break
    bins = list(by_bin)
    rng.shuffle(bins)
    picked = [rng.choice(by_bin[b]) for b in bins[:count]]
    while len(picked) < count:
        picked.append(rng.randrange(1, len(rot)))
    return picked


def choose_memory_views(meta: dict[str, Any], target: int, rng: random.Random, max_views: int = 2, min_gap: float = 10.0, max_gap: float = 75.0) -> list[int]:
    """Earlier views on the path that sit 10-75 deg short of the target (what progressive generation would hold)."""
    az = [abs(float(a)) for a in meta["view_rel_az_deg"]]
    cand = [j for j in range(1, target) if min_gap <= az[target] - az[j] <= max_gap]
    if not cand:
        return []
    cand.sort(key=lambda j: az[target] - az[j])
    n = rng.randint(1, min(max_views, len(cand)))
    return cand[:n]


def orbit_frame(meta: dict[str, Any], view: int) -> int:
    return int(meta["view_center_frames"][view])


def is_game_row(row: dict[str, Any]) -> bool:
    return isinstance(row.get("game_frozen"), dict)


def choose_game_queries(meta: dict[str, Any], rng: random.Random, count: int, min_static: float = 0.3, min_rot: float = 8.0) -> list[int]:
    """Frames from ``count`` distinct rotation bins among frames with enough valid frozen-time cells."""
    rot, frac = meta["view_rot_deg"], meta["static_frac"]
    by_bin: dict[int, list[int]] = {}
    for f in range(1, len(rot)):
        if float(frac[f]) < min_static or float(rot[f]) < min_rot:
            continue
        for b, (lo, hi) in enumerate(ANGLE_BINS):
            if lo <= float(rot[f]) < hi:
                by_bin.setdefault(b, []).append(f)
                break
    if not by_bin:
        return []
    bins = list(by_bin)
    rng.shuffle(bins)
    picked = [rng.choice(by_bin[b]) for b in bins[:count]]
    while len(picked) < count:
        picked.append(rng.choice(by_bin[rng.choice(bins)]))
    return picked


def choose_orbit_chunk(
    meta: dict[str, Any], rng: random.Random, count: int, max_span_deg: float = 70.0, n_history: int = 0
) -> list[int]:
    """``count`` views along the orbit (indices 1..K-1): optional ``n_history`` earlier keyframes + consecutive views."""
    az = [abs(float(a)) for a in meta["view_rel_az_deg"]]
    local = max(2, count - max(0, n_history))
    lo_start = (n_history + 4) if (n_history > 0 and len(az) - local >= n_history + 4) else 1
    starts = [j for j in range(lo_start, len(az) - local + 1) if az[j + local - 1] - az[j] <= max_span_deg]
    if not starts and lo_start > 1:
        starts = [j for j in range(1, len(az) - count + 1) if az[j + count - 1] - az[j] <= max_span_deg]
        n_history = 0
        local = count
    if not starts:
        return []
    j0 = rng.choice(starts)
    hist = [max(1, int(round((i + 1) * (j0 - 1) / (n_history + 1)))) for i in range(n_history)] if n_history > 0 else []
    return hist + list(range(j0, j0 + local))


def choose_game_chunk(
    meta: dict[str, Any], rng: random.Random, count: int, stride: int = 1, min_static: float = 0.3, min_rot: float = 8.0, n_history: int = 0
) -> list[int]:
    """``count`` clip frames: optional ``n_history`` earlier static keyframes + ``count - n_history`` frames ``stride`` apart."""
    rot, frac = meta["view_rot_deg"], meta["static_frac"]
    local = max(2, count - max(0, n_history))
    span = stride * (local - 1)
    starts = [
        f for f in range(1, len(rot) - span)
        if float(rot[f + span]) >= min_rot and all(float(frac[f + stride * i]) >= min_static for i in range(local))
    ]
    if not starts:
        return []
    with_hist = [f for f in starts if sum(1 for g in range(1, f) if float(frac[g]) >= min_static) >= n_history] if n_history > 0 else []
    if with_hist:
        f0 = rng.choice(with_hist)
        earlier = [g for g in range(1, f0) if float(frac[g]) >= min_static]
        hist = [earlier[min(len(earlier) - 1, int(round((i + 1) * (len(earlier) - 1) / (n_history + 1))))] for i in range(n_history)]
        return hist + [f0 + stride * i for i in range(local)]
    starts_full = [
        f for f in range(1, len(rot) - stride * (count - 1))
        if float(rot[f + stride * (count - 1)]) >= min_rot and all(float(frac[f + stride * i]) >= min_static for i in range(count))
    ]
    f0 = rng.choice(starts_full or starts)
    n_take = count if starts_full else local
    return [f0 + stride * i for i in range(n_take)]


def choose_orbit_spread(meta: dict[str, Any], rng: random.Random, count: int) -> list[int]:
    """Up to ``count`` views (indices 1..K-1, sorted) drawn from a random window of the orbit.

    The window spans anywhere from ``count`` neighbouring views to the whole orbit, so a query sees both fine
    spacing (frame to frame) and wide spacing (across the turn) in one bidirectional pass.
    """
    n = len(meta["view_rel_az_deg"]) - 1
    if n < 2:
        return []
    length = rng.randint(min(count, n), n)
    j0 = rng.randint(1, n - length + 1)
    return sorted(rng.sample(range(j0, j0 + length), min(count, length)))


def choose_game_spread(meta: dict[str, Any], rng: random.Random, count: int, min_static: float = 0.3, min_rot: float = 8.0) -> list[int]:
    """Up to ``count`` clip frames (sorted) with enough frozen-time cells, drawn from a random window of the clip."""
    rot, frac = meta["view_rot_deg"], meta["static_frac"]
    valid = [f for f in range(1, len(rot)) if float(frac[f]) >= min_static]
    if len(valid) < 2:
        return []
    for _ in range(4):
        length = rng.randint(min(count, len(valid)), len(valid))
        j0 = rng.randint(0, len(valid) - length)
        picked = sorted(rng.sample(valid[j0 : j0 + length], min(count, length)))
        if float(rot[picked[-1]]) >= min_rot:
            return picked
    return []


def choose_native_chunk_window(
    rng: random.Random, n_chunks: int = 3, max_latent: int = 47, min_static_mask: list[float] | None = None, min_static: float = 0.3
) -> tuple[list[int], list[int]]:
    """Select `n_chunks` consecutive 5-latent 3D-VAE chunks (`5*n_chunks` native latents) and return `(native_indices, representative_rgb_frames)`.

    Each 17-frame chunk `c` (`c in 0..8`) has 5 native latents `5c .. 5c+4` whose temporal support centers sit at
    RGB frames `[17c, 17c+2, 17c+6, 17c+10, 17c+14]`.
    """
    from ..geometry.time_grid import h3_latent_supports

    starts, lengths = h3_latent_supports(158)
    reps = [int(min(157, s + (l - 1) // 2)) for s, l in zip(starts, lengths)]
    max_c = (max_latent // 5) - n_chunks
    valid_c = list(range(0, max(1, max_c + 1)))
    if min_static_mask is not None:
        good_c = [
            c for c in valid_c
            if all(float(min_static_mask[reps[5 * c + k]]) >= min_static for k in range(5 * n_chunks))
        ]
        if good_c:
            valid_c = good_c
    c0 = rng.choice(valid_c)
    lat_idx = list(range(5 * c0, 5 * (c0 + n_chunks)))
    rep_frames = [reps[i] for i in lat_idx]
    return lat_idx, rep_frames


def game_tensors(frames_path: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(158, h, w) frozen-time loss cells and the (1, 1, H, W) anchor depth in the clip's canonical unit."""
    with safe_open(str(Path(frames_path).parent / "game.safetensors"), framework="pt") as f:
        return f.get_tensor("static_mask").to(device), f.get_tensor("anchor_depth").to(device, torch.float32)
