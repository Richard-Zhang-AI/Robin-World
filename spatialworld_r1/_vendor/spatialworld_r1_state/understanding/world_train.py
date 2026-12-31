"""Fork experiment: observation geometry inside the JEPA world model, trained jointly with the world model
(including optional Bullet-Time Route B `PointCloudConditionBridge` via `--set use_pc_bridge=True` and
progressive multi-anchor 3D point-cloud accumulation with normal-incidence culling `<n_i, v_cam> > 0.2`).

    python -m spatialworld_r1_state.understanding.world_train --config configs/h3d_world_geo.yaml [--set key=value ...]

Trainable: the P30 predictor (core, camera / time / gravity adapters), the StateBridges, optional
PointCloudConditionBridge (`use_pc_bridge=True`), and the dense stream (experts, map embeddings).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import random
import shutil
import time
from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from . import pointcloud_bridge
from .maps import read_camera
from .orbit_bt import (
    ANGLE_BINS,
    aligned_depth,
    canonical_depth,
    choose_game_chunk,
    choose_game_queries,
    choose_game_spread,
    choose_memory_views,
    choose_native_chunk_window,
    choose_orbit_chunk,
    choose_orbit_queries,
    choose_orbit_spread,
    game_tensors,
    grow_cloud,
    is_game_row,
    is_orbit_row,
    merge_clouds,
    native_chunk_growth_frames,
    orbit_frame,
    view_cloud,
)
from .teacher import aligned_disparity_error, image_depth, image_normals, normal_angle
from .train import Events, allreduce_mean, load_dataclass_config
from .world import Observation, WorldGeometry


@dataclasses.dataclass
class WorldTrainConfig:
    p30_config: str = "configs/p30s_joint_sparse.yaml"
    p30_checkpoint: str = ""
    dense_checkpoint: str = ""
    run_dir: str = ""
    queries_per_sample: int = 2
    geo_weight: float = 1.0
    lambda_state: float = 1.0
    context_loss_weight: float = 0.1
    use_pc_bridge: bool = False
    # 1 = single first-frame context (existing jobs). 0 = sample N uniformly from 2..6.
    n_spatial_anchors: int = 1
    spatial_anchor_min: int = 2
    spatial_anchor_max: int = 6
    lr_pc_bridge: float = 2.0e-5
    lr_predictor: float = 1.0e-5
    lr_adapters: float = 5.0e-5
    lr_bridges: float = 5.0e-5
    lr_dense: float = 5.0e-5
    lr_embed: float = 5.0e-4
    weight_decay: float = 0.0
    warmup_steps: int = 100
    max_steps: int = 30000
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    map_shift: float = 3.0
    log_every: int = 10
    eval_every: int = 2000
    eval_at_start: bool = True
    eval_samples: int = 3
    eval_frames: list[int] = dataclasses.field(default_factory=lambda: [17, 51, 102, 153])
    eval_rgb_steps: int = 20
    eval_map_steps: int = 20
    save_every: int = 2000
    keep_last: int = 2
    static_orbit_prob: float = 0.65
    mv_3dgs_start_step: int = 21600
    # Bullet-time v2: real-pose orbit rows (orbit_ring_gt) + Puffin rotation rows trained frozen with real targets,
    # OmniWorld trained unfrozen; native-RoPE slots, per-camera frozen state, no target geometry in the condition.
    bt_v2: bool = False
    p_orbit: float = 0.70
    p_static_rot: float = 0.15
    orbit_memory_prob: float = 0.5
    train_gs_head: bool = True
    heads_only: bool = False
    lr_gs_head: float = 8.0e-5
    lr_spatial_pool: float = 4.0e-5
    gs_render_stride: int = 4
    heads_batch_size: int = 1
    resume_heads: bool = False
    publish_heads: bool = False
    # Bullet-time v3: generation-route LoRA on the DiT, point-cloud residual on the slot's hidden states, and
    # OmniWorld-Game clips trained frozen at frame 0 on their static cells (game_frozen rows).
    gen_lora_rank: int = 0
    gen_lora_alpha: float = 32.0
    gen_lora_targets: str = "attn"
    lr_gen_lora: float = 5.0e-5
    pc_hidden: bool = False
    lr_pc_hidden: float = 4.0e-5
    pc_max_depth: float = 25.0
    p_game: float = 0.0
    game_min_static: float = 0.3
    game_eval_samples: int = 2
    # Frozen-game eval samples pinned by id (keeps the metric comparable when the game store grows).
    game_eval_ids: list[str] = dataclasses.field(default_factory=list)
    # Orbit rows are drawn by category first when set (e.g. {"zju_human": 0.2, "dl3dv": 0.3}); empty = uniform over rows.
    orbit_category_weights: dict[str, float] = dataclasses.field(default_factory=dict)
    # Held-out orbit categories evaluated as a separate set (metrics prefixed "x_"), one sample each.
    extra_eval_categories: list[str] = dataclasses.field(default_factory=list)
    # After a resume, ramp every group's learning rate up from zero over this many steps (new LRs take effect smoothly).
    lr_rewarm_steps: int = 0
    # Multi-frame queries: with probability mf_prob a frozen orbit / game sample is one query of mf_slots adjacent
    # views denoised jointly (native RoPE times, one point-cloud condition per slot, RGB loss only) instead of
    # queries_per_sample independent single-slot queries. Orbit chunks span at most mf_max_span_deg; game chunks
    # take clip frames mf_game_stride apart.
    mf_slots: int = 1
    mf_prob: float = 0.0
    mf_max_span_deg: float = 70.0
    mf_game_stride: int = 2
    # Gradient checkpointing on the DiT for multi-frame queries only (their activations would not fit otherwise).
    mf_grad_ckpt: bool = True
    # mf_spread: the slots are drawn from a random window of the whole orbit / clip (neighbouring up to the full turn)
    # instead of adjacent views, matching inference that renders the whole path in one bidirectional pass.
    # mf_memory=False: multi-frame queries condition on the anchor's point cloud only (inference has nothing else).
    mf_spread: bool = False
    mf_memory: bool = True
    # Leading slots of a multi-frame query given as clean context (condition timestep, no loss), one count drawn per
    # query, e.g. [0, 4, 6]: chunked inference feeds the previous chunk's last frames the same way.
    mf_context: list[int] = dataclasses.field(default_factory=list)
    # When n_ctx >= mf_history_slots + 2, the first mf_history_slots context frames are earlier historical keyframes
    # along the trajectory and the remaining context frames are immediately adjacent to the target frames.
    mf_history_slots: int = 0
    # Diffusion-Forcing minimum timestep for context frames (t_ctx ~ U[mf_context_min_time, 0.999]): prevents
    # overfitting to 100% clean GT context and eliminates late-sequence autoregressive blur accumulation.
    mf_context_min_time: float = 0.999
    # Weight on the first-order temporal velocity difference loss across consecutive frames + chunk boundary.
    mf_temporal_weight: float = 0.0
    # Probability that a multi-frame query with context replaces its context latents by the model's own one-step x0
    # estimate (self-forcing-style exposure to generated history; the anchor and point cloud stay exact).
    mf_self_context_prob: float = 0.0
    # Native queries: tubelet slots read the 3D-VAE encode of the 17-frame point-cloud render of their chunk (the
    # condition in the target's own latent format) instead of a single-frame point-cloud latent.
    mf_pc_video: bool = False
    # Native orbit queries: the condition cloud grows like the chunked sampler's, from the anchor plus one frame
    # (17c + 14) of every chunk before the window (and of the context chunk when it is given), ground-truth frames
    # here, generated frames at inference. Replaces the 10-75 deg memory views for these queries.
    mf_progressive_pc: bool = False
    # RGB frames from each completed native chunk used to extend the cloud. Keep the representative mode for the
    # existing recipe; ``all`` is an explicitly measured ablation and must be enabled on both train and inference.
    mf_pc_growth_frames: str = "representative"
    # Second silhouette erosion of the splatted condition (pointcloud_bridge.ERODE_SILHOUETTE).
    pc_erode: bool = True
    # Self-forcing (SpatialWorld-R1 Stage-2 adapted to bullet time): with this probability a native query with a context chunk
    # first generates that chunk itself (no grad, from the anchor + exact point-cloud condition, a step count drawn from
    # mf_rollout_steps = the random exit step), then the remaining chunks are trained against ground truth with the
    # rollout as their (Diffusion-Forcing noised) context. Replaces the one-step self_context when drawn.
    mf_rollout_prob: float = 0.0
    mf_rollout_steps: list[int] = dataclasses.field(default_factory=lambda: [4, 8])
    # Native 3D-VAE chunk mode: multi-frame queries operate over mf_native_chunks consecutive 5-latent 3D-VAE chunks
    # (5*C native latents = 17*C consecutive RGB frames, e.g. 2 chunks = 10 latents = 34 frames, 3 chunks = 15 latents = 51 frames).
    mf_native_chunks: int = 0
    seed: int = 0
    wandb_mode: str = "online"
    wandb_project: str = "spatialworld-r1-state"
    wandb_entity: str = ""
    wandb_group: str = "h3-dense"
    run_name: str = "h3d-world-geo-v1"


def lr_scale(step: int, cfg: WorldTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(1, cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def parameter_groups(world: WorldGeometry, cfg: WorldTrainConfig) -> dict[str, list[torch.nn.Parameter]]:
    predictor = world.predictor
    groups = {
        "predictor": list(predictor.state_predictor.parameters()),
        "adapters": list(predictor.camera_adapter.parameters()) + list(predictor.time_adapter.parameters()) + (list(predictor.gravity_adapter.parameters()) if hasattr(predictor, "gravity_adapter") else []),
        "bridges": list(world.bridges.parameters()),
        "dense": list(world.dense.experts.parameters()) + (list(world.dense.camera_cond.parameters()) if hasattr(world.dense, "camera_cond") else []),
        "embed": [world.dense.map_embed],
    }
    if cfg.use_pc_bridge and hasattr(world, "pc_bridge") and world.pc_bridge is not None:
        hidden_ids = {id(p) for p in world.pc_bridge.fc_hidden.parameters()}
        groups["pc_bridge"] = [p for p in world.pc_bridge.parameters() if id(p) not in hidden_ids]
        if cfg.pc_hidden:
            groups["pc_hidden"] = list(world.pc_bridge.fc_hidden.parameters())
    if getattr(world, "spatial_pool", None) is not None:
        groups["spatial_pool"] = list(world.spatial_pool.parameters())
    if getattr(world, "gs_head", None) is not None:
        groups["gs_head"] = list(world.gs_head.parameters())
    if world.gen_lora is not None:
        groups["gen_lora"] = list(world.gen_lora.parameters())
    for params in groups.values():
        for p in params:
            p.requires_grad_(True)
    return groups


def sheet(rows: Sequence[Sequence[torch.Tensor]], height: int = 160, width: int = 280) -> Image.Image:
    tiles = [torch.cat([F.interpolate(t[None].float(), size=(height, width), mode="bilinear", antialias=True)[0] for t in row], dim=-1) for row in rows]
    return Image.fromarray(torch.cat(tiles, dim=-2).clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())


def _is_static_orbit_row(row: dict[str, Any]) -> bool:
    """Return True if ``row`` comes from the dedicated static camera-orbit pool (excluding Puffin-Traj / Puffin-XView / OmniWorld)."""
    src = str(row.get("source", "")).lower()
    sid = str(row.get("sample_id", "")).lower()
    if src in {"puffin_traj", "puffin_xview", "omniworld_game"} or sid.startswith(("puffin_traj__", "puffin_xview__", "omniworld_game__")):
        return False
    static_keys = (
        "mvimgnet",
        "omnicam",
        "tnt",
        "mipnerf",
        "zju",
        "renderpeople",
        "co3d",
        "easymocap",
        "static",
        "orbit",
        "dl3dv",
        "re10k",
        "360",
    )
    return bool(row.get("is_static_orbit", False)) or any(k in src or k in sid for k in static_keys)


def _is_static_scene_row(row: dict[str, Any]) -> bool:
    """Return True if ``row`` is a static 3D scene (static camera-orbit or Puffin multi-view/trajectory without moving characters)."""
    src = str(row.get("source", "")).lower()
    sid = str(row.get("sample_id", "")).lower()
    return _is_static_orbit_row(row) or ("puffin" in src) or ("puffin" in sid)


@torch.no_grad()
def evaluate(world: WorldGeometry, rows: Sequence[dict[str, Any]], cfg: WorldTrainConfig) -> tuple[dict[str, float], list[dict[str, Any]], list[list[torch.Tensor]]]:
    """Render observations of static-orbit / trajectory samples, read their maps in-model, compare with the true frames."""

    world.predictor.eval()
    records, previews = [], []
    for row in rows[: cfg.eval_samples]:
        base_item = world.item(row)
        is_static = _is_static_scene_row(row)
        ref_rgbd = world.anchor_rgbd(base_item, 0) if cfg.use_pc_bridge else None
        for f_i, raw_frame in enumerate(cfg.eval_frames):
            n_cam = int(base_item["h3_tensors"]["camera_c2w"].shape[0])
            frame = min(int(raw_frame), n_cam - 1)
            anchor_frames = (
                [f for f in (0, 17, 51, 85, 119) if f < n_cam and abs(f - frame) >= 12][:4]
                if cfg.n_spatial_anchors != 1
                else [0]
            )
            if not anchor_frames:
                anchor_frames = [0]
            if cfg.n_spatial_anchors != 1 and getattr(world, "spatial_pool", None) is not None and len(anchor_frames) >= 2:
                item = world.attach_spatial_context(base_item, anchor_frames)
            else:
                item = base_item
            h3_batch = world.h3_batch(item)
            raw_state = world.predict_frozen(item, 0) if (cfg.use_pc_bridge and is_static) else world.predict(item, streaming=world.config.jepa.temporal_causal)
            packet = world.packet(item, raw_state)
            obs = world.observation(item, frame)
            eval_query = world.query_bullet_time(item, 0, frame, freeze_time=True, rope_frozen_frame=1.0) if (cfg.use_pc_bridge and is_static) else obs.query
            if cfg.use_pc_bridge and ref_rgbd is not None:
                if len(anchor_frames) >= 2:
                    pc_proj = world.build_multiview_pointcloud_condition(
                        item, anchor_frames, frame, erode_silhouette=True,
                    )
                else:
                    tensors = item["h3_tensors"]
                    K = tensors["camera_K"]
                    c2w = tensors["camera_c2w"]
                    ref_K = K[0] if K.ndim == 3 else K
                    tgt_K = K[frame] if K.ndim == 3 else K
                    ref_rgb, ref_inv_d = ref_rgbd
                    pc_proj, _, _ = world.build_pointcloud_condition(
                        ref_rgb, ref_inv_d, ref_K, c2w[0], tgt_K, c2w[frame],
                        erode_silhouette=True,
                    )
                rendered = world.sample_bullet_time_route_b(
                    h3_batch, eval_query, packet, pc_proj,
                    world_seed=42, num_inference_steps=max(16, cfg.eval_rgb_steps),
                    video_shift=world.config.render.sparse_video_shift,
                    max_blend=0.25,
                )
            else:
                rendered = world.core.sample_sparse(
                    h3_batch, eval_query, world_seed=42, num_inference_steps=cfg.eval_rgb_steps, state=packet,
                    video_shift=world.config.render.sparse_video_shift,
                )
            true = obs.query.targets.unsqueeze(0).to(world.device, torch.float32)
            rgb = world.decode(rendered)
            maps = world.readout(h3_batch, eval_query, packet, rendered, steps=cfg.eval_map_steps, shift=cfg.map_shift, seed=42)
            drawn = [world.dense.decode(m[None]) for m in maps]
            camera = read_camera(drawn[0], world.dense.roundtrip)
            camera_err = (camera - obs.camera).abs()[0].tolist()
            records.append(
                {
                    "sample": item["sample_id"][0],
                    "frame": frame,
                    "latent_mse": float(((rendered - true) ** 2).mean()),
                    "psnr": float(-10.0 * torch.log10(((rgb - obs.rgb) ** 2).mean())),
                    "depth_l1": float(aligned_disparity_error(image_depth(drawn[1]), image_depth(obs.images[:, 1]))[0]),
                    "normal_deg": float(normal_angle(image_normals(drawn[2]), obs.normals, obs.surface.float())[0]),
                    "roll_err": camera_err[0],
                    "pitch_err": camera_err[1],
                    "fov_err": camera_err[2],
                }
            )
            if f_i == 0 and len(previews) < cfg.eval_samples:
                previews.append([obs.rgb[0], rgb[0], obs.images[0, 0], drawn[0][0], obs.images[0, 1], drawn[1][0], obs.images[0, 2], drawn[2][0]])
    world.predictor.train()
    keys = ["latent_mse", "psnr", "depth_l1", "normal_deg"]
    metrics = {k: float(np.mean([r[k] for r in records])) for k in keys}
    for name in ("roll_err", "pitch_err", "fov_err"):
        metrics[name.replace("_err", "/median_err")] = float(np.median([r[name] for r in records]))
    for label, chosen in (("near", cfg.eval_frames[: len(cfg.eval_frames) // 2]), ("far", cfg.eval_frames[len(cfg.eval_frames) // 2 :])):
        for k in ("latent_mse", "depth_l1", "normal_deg"):
            metrics[f"{k}_{label}"] = float(np.mean([r[k] for r in records if r["frame"] in chosen]))
    return metrics, records, previews


@torch.no_grad()
def evaluate_orbit(world: WorldGeometry, rows: Sequence[dict[str, Any]], cfg: WorldTrainConfig) -> tuple[dict[str, float], list[dict[str, Any]], list[list[torch.Tensor]]]:
    """Single-step views from the anchor-only cache at ~30/60/90/135/180 deg on held-out real orbits.

    No latent blending in the sampler (max_blend=0) and PSNR is against the real view, so the numbers are what
    the DiT itself renders at each angle.
    """
    world.predictor.eval()
    device = world.device
    records: list[dict[str, Any]] = []
    previews: list[list[torch.Tensor]] = []
    targets = (30.0, 60.0, 90.0, 135.0, 180.0)
    for row in rows[: cfg.eval_samples]:
        meta = row["orbit"]
        item = world.item(row)
        tensors = item["h3_tensors"]
        if world.spatial_pool is not None and "anchor_latents" in tensors:
            z0 = tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32)
            item = dict(item)
            item["context_b"] = world.spatial_pool(item["context_b"].to(device).float(), z0).to(item["context_b"].dtype)
        K, c2w = tensors["camera_K"], tensors["camera_c2w"]
        packet = world.packet(item, world.predict_orbit(item))
        h3_batch = world.h3_batch(item)
        rgb0 = world.decode(tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32))
        d0 = canonical_depth(world, rgb0, float(meta["anchor_surface_z"]), tuple(meta["anchor_center_px"]))
        cache = view_cloud(rgb0, d0, K[0] if K.ndim == 3 else K, c2w[0])
        rot = meta["view_rot_deg"]
        picks: list[int] = []
        for target in targets:
            j = min(range(1, len(rot)), key=lambda v: abs(float(rot[v]) - target))
            if j not in picks:
                picks.append(j)
        tiles = [rgb0[0]]
        for j in picks:
            f = orbit_frame(meta, j)
            tgt_K = K[f] if K.ndim == 3 else K
            pc = world.splat_cached_pointcloud_condition(*cache, rgb0.shape[-2], rgb0.shape[-1], tgt_K, c2w[f], erode_silhouette=True)
            q = world.query_bullet_time(item, 0, f, freeze_time=True, rope_frozen_frame=None)
            slot = world.sample_bullet_time_route_b(
                h3_batch, q, packet, pc, world_seed=42, num_inference_steps=cfg.eval_rgb_steps,
                video_shift=world.config.render.sparse_video_shift, max_blend=0.0, couple_geometry_branch=False,
            )
            true = q.targets.unsqueeze(0).to(device, torch.float32)
            rgb, gt = world.decode(slot), world.decode(true)
            records.append(
                {
                    "sample": row["sample_id"],
                    "category": meta["category"],
                    "view": j,
                    "rot_deg": float(rot[j]),
                    "psnr": float(-10.0 * torch.log10(((rgb - gt) ** 2).mean().clamp(min=1e-10))),
                    "latent_mse": float(((slot - true) ** 2).mean()),
                    "cond_visible": float(pc.visibility_mask.mean()),
                }
            )
            tiles += [gt[0], rgb[0]]
        while len(tiles) < 1 + 2 * len(targets):
            tiles.append(torch.zeros_like(rgb0[0]))
        previews.append(tiles)
    world.predictor.train()
    metrics = {k: float(np.mean([r[k] for r in records])) for k in ("psnr", "latent_mse", "cond_visible")}
    for name, lo, hi in (("near", 0.0, 45.0), ("mid", 45.0, 110.0), ("far", 110.0, 181.0)):
        sel = [r for r in records if lo <= r["rot_deg"] < hi]
        if sel:
            metrics[f"psnr_{name}"] = float(np.mean([r["psnr"] for r in sel]))
            metrics[f"latent_mse_{name}"] = float(np.mean([r["latent_mse"] for r in sel]))
    return metrics, records, previews


@torch.no_grad()
def evaluate_game(world: WorldGeometry, rows: Sequence[dict[str, Any]], cfg: WorldTrainConfig) -> dict[str, float]:
    """Frozen-time views of held-out OmniWorld-Game clips, scored on their static cells only (latent MSE, PSNR)."""
    world.predictor.eval()
    device = world.device
    records: list[dict[str, float]] = []
    for row in rows[: cfg.game_eval_samples]:
        meta = row["game_frozen"]
        item = world.item(row)
        tensors = item["h3_tensors"]
        if world.spatial_pool is not None and "anchor_latents" in tensors:
            z0 = tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32)
            item = dict(item)
            item["context_b"] = world.spatial_pool(item["context_b"].to(device).float(), z0).to(item["context_b"].dtype)
        K, c2w = tensors["camera_K"], tensors["camera_c2w"]
        static, depth0 = game_tensors(item["frames_path"], device)
        packet = world.packet(item, world.predict_orbit(item))
        h3_batch = world.h3_batch(item)
        rgb0 = world.decode(tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32))
        cache = view_cloud(rgb0, depth0, K[0], c2w[0], pixel_mask=(depth0 > 0).float())
        rot, frac = meta["view_rot_deg"], meta["static_frac"]
        ok = [f for f in range(1, len(rot)) if float(frac[f]) >= cfg.game_min_static]
        picks = sorted({min(ok, key=lambda f: abs(float(rot[f]) - t)) for t in (30.0, 60.0, 90.0, 135.0)}) if ok else []
        for f in picks:
            pc = world.splat_cached_pointcloud_condition(*cache, rgb0.shape[-2], rgb0.shape[-1], K[f], c2w[f], erode_silhouette=True)
            q = world.query_bullet_time(item, 0, f, freeze_time=True, rope_frozen_frame=None)
            slot = world.sample_bullet_time_route_b(
                h3_batch, q, packet, pc, world_seed=42, num_inference_steps=cfg.eval_rgb_steps,
                video_shift=world.config.render.sparse_video_shift, max_blend=0.0, couple_geometry_branch=False,
            )
            true = q.targets.unsqueeze(0).to(device, torch.float32)
            m = static[f].float()[None, None]
            lat_mse = float((((slot - true) ** 2).mean(dim=(1, 2), keepdim=False) * m[0]).sum() / m.sum().clamp(min=1.0))
            rgb, gt = world.decode(slot), world.decode(true)
            m_px = F.interpolate(m, size=rgb.shape[-2:], mode="nearest")
            mse = (((rgb - gt) ** 2) * m_px).sum() / (m_px.sum() * 3).clamp(min=1.0)
            records.append({"rot_deg": float(rot[f]), "latent_mse": lat_mse, "psnr": float(-10.0 * torch.log10(mse.clamp(min=1e-10)))})
    world.predictor.train()
    if not records:
        return {}
    out = {f"game_{k}": float(np.mean([r[k] for r in records])) for k in ("latent_mse", "psnr")}
    far = [r for r in records if r["rot_deg"] >= 75.0]
    if far:
        out["game_latent_mse_far"] = float(np.mean([r["latent_mse"] for r in far]))
    return out


def _copy_rank_tensor_(dst: torch.Tensor, src: torch.Tensor) -> str:
    """Copy a same-rank or expanded LoRA tensor into ``dst`` without allocating another full tensor."""
    if tuple(dst.shape) == tuple(src.shape):
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return "exact"
    if dst.ndim != 2 or src.ndim != 2:
        raise ValueError(f"cannot migrate non-matrix tensor {tuple(src.shape)} -> {tuple(dst.shape)}")
    src_on_dst = src.to(device=dst.device, dtype=dst.dtype)
    if dst.shape[1] == src.shape[1] and dst.shape[0] > src.shape[0]:
        dst.zero_()
        dst[: src.shape[0], :].copy_(src_on_dst)
        return "pad_dim0"
    if dst.shape[0] == src.shape[0] and dst.shape[1] > src.shape[1]:
        dst.zero_()
        dst[:, : src.shape[1]].copy_(src_on_dst)
        return "pad_dim1"
    raise ValueError(f"incompatible LoRA tensor shape {tuple(src.shape)} -> {tuple(dst.shape)}")


def migrate_gen_lora_state(module: torch.nn.Module, saved: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    """Expand a saved generation LoRA in place, preserving its old B@A update and zero-padding new rank."""
    current = module.state_dict()
    if set(saved) != set(current):
        missing = sorted(set(current) - set(saved))
        extra = sorted(set(saved) - set(current))
        raise RuntimeError(f"gen_lora target mismatch during rank migration: missing={missing[:4]} extra={extra[:4]}")
    old_ranks = {int(v.shape[0]) for k, v in saved.items() if k.endswith(".a") and v.ndim == 2}
    new_ranks = {int(v.shape[0]) for k, v in current.items() if k.endswith(".a") and v.ndim == 2}
    if len(old_ranks) != 1 or len(new_ranks) != 1:
        raise RuntimeError(f"gen_lora rank metadata is inconsistent: old={old_ranks} new={new_ranks}")
    old_rank, new_rank = old_ranks.pop(), new_ranks.pop()
    expanded = 0
    with torch.no_grad():
        for key, dst in current.items():
            action = _copy_rank_tensor_(dst, saved[key])
            expanded += action != "exact"
    return old_rank, new_rank, expanded


def load_optimizer_by_group(
    optimizer: torch.optim.Optimizer,
    saved: dict[str, Any],
    migrate_groups: set[str] | None = None,
) -> list[str]:
    """Restore matching Adam groups, optionally zero-padding rank-expanded tensors in selected groups."""
    migrate_groups = migrate_groups or set()
    by_name = {g.get("name"): g for g in saved["param_groups"]}
    restored = []
    for group in optimizer.param_groups:
        group_name = str(group.get("name"))
        old = by_name.get(group.get("name"))
        if old is None or len(old["params"]) != len(group["params"]):
            continue
        candidates = []
        valid = True
        for pid, p in zip(old["params"], group["params"]):
            state = saved["state"].get(pid)
            if not state:
                candidates.append((p, None))
                continue
            migrated_state: dict[str, Any] = {}
            try:
                for key, value in state.items():
                    if not torch.is_tensor(value):
                        migrated_state[key] = value
                    elif value.ndim == 0 or tuple(value.shape) == tuple(p.shape):
                        migrated_state[key] = value.to(p.device)
                    elif group_name in migrate_groups:
                        expanded = torch.zeros(tuple(p.shape), dtype=value.dtype, device=p.device)
                        _copy_rank_tensor_(expanded, value)
                        migrated_state[key] = expanded
                    else:
                        raise ValueError(f"state tensor {key} shape {tuple(value.shape)} != parameter {tuple(p.shape)}")
            except (RuntimeError, ValueError):
                valid = False
                break
            candidates.append((p, migrated_state))
        if not valid:
            continue
        for p, state in candidates:
            if state is not None:
                optimizer.state[p] = state
        restored.append(group_name)
    return restored


def _reentrant_checkpoint(module: torch.nn.Module, *args: Any) -> Any:
    """Use the legacy replay mode for routed DiT blocks; non-reentrant replay rejects route-dependent hook tensors."""
    return torch.utils.checkpoint.checkpoint(module.__call__, *args, use_reentrant=True)


def save(run_dir: Path, step: int, world: WorldGeometry, optimizer: torch.optim.Optimizer, cfg: WorldTrainConfig) -> None:
    root = run_dir / "checkpoints"
    final, tmp = root / f"step-{step:06d}", root / f".tmp-step-{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(world.predictor.state_dict(), tmp / "predictor.pt")
    torch.save(world.bridges.state_dict(), tmp / "bridges.pt")
    if hasattr(world, "pc_bridge") and world.pc_bridge is not None:
        torch.save(world.pc_bridge.state_dict(), tmp / "pc_bridge.pt")
    if getattr(world, "spatial_pool", None) is not None:
        torch.save(world.spatial_pool.state_dict(), tmp / "spatial_pool.pt")
    if getattr(world, "gs_head", None) is not None:
        torch.save(world.gs_head.state_dict(), tmp / "gs_head.pt")
    if world.gen_lora is not None:
        torch.save(world.gen_lora.state_dict(), tmp / "gen_lora.pt")
    save_file({k: v.detach().contiguous().cpu() for k, v in world.dense.trainable_state().items()}, str(tmp / "dense.safetensors"))
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps({"step": step, "config": dataclasses.asdict(cfg)}, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    keep_dir = run_dir / "keep" / f"step-{step:06d}"
    keep_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(keep_dir, ignore_errors=True)
    shutil.copytree(final, keep_dir)
    # Automatically sync World/Bullet-Time/MV-Recon/3DGS/Dense weights into the single unified release (production run only)
    unified_dir = Path("")
    if unified_dir.is_dir() and run_dir.name == "h3d_imago_unified_world_bt_mv":
        for fname in ("predictor.pt", "bridges.pt", "pc_bridge.pt", "spatial_pool.pt", "gs_head.pt", "dense.safetensors"):
            src_f = final / fname
            if src_f.is_file():
                tmp_u = unified_dir / f".tmp_{fname}"
                shutil.copy2(src_f, tmp_u)
                tmp_u.replace(unified_dir / fname)
    for old in sorted(int(p.name.split("-")[1]) for p in root.glob("step-*"))[: -cfg.keep_last]:
        shutil.rmtree(root / f"step-{old:06d}", ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> None:
    from ..data.dataset import select_rows
    from ..models.sparse import draw_observation_frames
    from ..training.objective import state_loss

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    cfg = load_dataclass_config(WorldTrainConfig, args.config, args.overrides)
    if cfg.heads_only:
        from .mv_heads_train import train_heads
        train_heads(cfg)
        return
    if cfg.mf_rollout_prob > 0.0 and cfg.mf_native_chunks < 2:
        raise ValueError("mf_rollout_prob requires mf_native_chunks >= 2 so a generated context chunk precedes the supervised chunk")
    if cfg.mf_rollout_prob > 0.0 and (not cfg.mf_progressive_pc or not cfg.mf_pc_video):
        raise ValueError("generated native handoff requires mf_progressive_pc and mf_pc_video for train/inference PC parity")
    cfg.queries_per_sample = int(os.environ.get("H3U_FAST_QUERIES", str(cfg.queries_per_sample)))
    cfg.n_spatial_anchors = int(os.environ.get("H3U_FAST_ANCHORS", str(cfg.n_spatial_anchors)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    # A reserve is useful against unrelated jobs, but rank-expanded LoRA runs need an explicit zero-reserve mode.
    reserve_gib = max(float(os.environ.get("H3U_RESERVE_GIB", "23.5")), 0.0)
    headroom_gib = min(float(os.environ.get("H3U_HEADROOM_GIB", "6.5")), 6.5)
    target_used_gib = max(float(os.environ.get("H3U_TARGET_USED_GIB", "174.0")), 174.0)
    _vram_workspace = None
    _reserve_attempted = False
    if world_size > 1:
        ddp_backend = os.environ.get("H3U_DDP_BACKEND", "nccl").strip().lower()
        if ddp_backend == "gloo":
            dist.init_process_group("gloo", timeout=timedelta(seconds=3600))
        else:
            dist.init_process_group("nccl", timeout=timedelta(seconds=3600), device_id=device)
    is_main = rank == 0
    run_dir = Path(cfg.run_dir)
    if is_main:
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    events = Events(cfg, run_dir, is_main)
    world = WorldGeometry.load(cfg.p30_config, cfg.p30_checkpoint, cfg.dense_checkpoint, device=device)
    grad_ckpt_env = os.environ.get("H3U_GRAD_CKPT", "0").strip().lower()
    if grad_ckpt_env in {"1", "true", "on", "yes"}:
        use_grad_ckpt = True
    elif grad_ckpt_env in {"0", "false", "off", "no"}:
        use_grad_ckpt = False
    else:
        use_grad_ckpt = False
    dense_ckpt_env = os.environ.get("H3U_DENSE_CKPT", "1").strip().lower()
    if dense_ckpt_env in {"0", "false", "off", "no"}:
        world.dense.checkpointing = False
    elif dense_ckpt_env in {"1", "true", "on", "yes"}:
        world.dense.checkpointing = True
    transformer = world.dense.transformer
    if use_grad_ckpt and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing(_reentrant_checkpoint)
    else:
        if hasattr(transformer, "disable_gradient_checkpointing"):
            transformer.disable_gradient_checkpointing()
        transformer.gradient_checkpointing = False
        for blk in getattr(transformer, "transformer_blocks", ()):
            if hasattr(blk, "gradient_checkpointing"):
                blk.gradient_checkpointing = False
    print(
        f"[world_train] rank={rank} gradient_checkpointing={'on' if use_grad_ckpt else 'off'} "
        f"dense_checkpointing={'on' if world.dense.checkpointing else 'off'} "
        f"queries_per_sample={cfg.queries_per_sample}",
        flush=True,
    )

    @contextlib.contextmanager
    def checkpointed(on: bool) -> Iterator[None]:
        """Gradient checkpointing on the DiT for one query while the run itself keeps it off."""
        if not on or use_grad_ckpt or not hasattr(transformer, "enable_gradient_checkpointing"):
            yield
            return
        transformer.enable_gradient_checkpointing(_reentrant_checkpoint)
        try:
            yield
        finally:
            if hasattr(transformer, "disable_gradient_checkpointing"):
                transformer.disable_gradient_checkpointing()
            transformer.gradient_checkpointing = False
            for blk in getattr(transformer, "transformer_blocks", ()):
                if hasattr(blk, "gradient_checkpointing"):
                    blk.gradient_checkpointing = False

    def _alloc_vram_reserve() -> torch.Tensor | None:
        """After a real step, take a few GiB so other jobs cannot fit.

        Leave the headroom plus whatever the caching allocator has given back, so the next
        step can reach the same peak again without the reserve pushing it into OOM.
        """
        if reserve_gib <= 0:
            return None
        free_b, total_b = torch.cuda.mem_get_info(device)
        free_gib = free_b / 2**30
        used_gib = (total_b - free_b) / 2**30
        peak_gib = torch.cuda.max_memory_reserved(device) / 2**30
        replay = max(0.0, peak_gib - used_gib)
        room = max(0.0, free_gib - headroom_gib - replay)
        gap = max(0.0, target_used_gib - max(used_gib, peak_gib))
        safe_gib = min(reserve_gib, room, gap)
        if safe_gib >= 0.5:
            print(
                f"[world_train] rank={rank} vram reserve {safe_gib:.2f} GiB "
                f"(used {used_gib:.1f} GiB, peak {peak_gib:.1f} GiB, free {free_gib:.1f} GiB, target {target_used_gib:.0f})",
                flush=True,
            )
            return torch.empty(int(safe_gib * 2**30), dtype=torch.uint8, device=device)
        print(
            f"[world_train] rank={rank} vram reserve skipped "
            f"(used {used_gib:.1f} GiB, peak {peak_gib:.1f} GiB, free {free_gib:.1f} GiB, headroom {headroom_gib:.0f})",
            flush=True,
        )
        return None
    world.enable_spatial_context()
    world.enable_gs_head()
    if cfg.gen_lora_rank > 0:
        world.enable_gen_lora(cfg.gen_lora_rank, cfg.gen_lora_alpha, cfg.gen_lora_targets)
        print(
            f"[world_train] gen_lora configured rank={cfg.gen_lora_rank} alpha={cfg.gen_lora_alpha:g} "
            f"scale={float(cfg.gen_lora_alpha) / cfg.gen_lora_rank:.6f} targets={cfg.gen_lora_targets}",
            flush=True,
        )
    world.pc_hidden = bool(cfg.pc_hidden)
    pointcloud_bridge.METRIC_DEPTH_MAX = float(cfg.pc_max_depth)
    pointcloud_bridge.ERODE_SILHOUETTE = bool(cfg.pc_erode)
    groups = parameter_groups(world, cfg)
    if not cfg.train_gs_head and "gs_head" in groups:
        for p in groups.pop("gs_head"):
            p.requires_grad_(False)
    lrs = {
        "predictor": cfg.lr_predictor,
        "adapters": cfg.lr_adapters,
        "bridges": cfg.lr_bridges,
        "dense": cfg.lr_dense,
        "embed": cfg.lr_embed,
        "pc_bridge": cfg.lr_pc_bridge,
        "spatial_pool": cfg.lr_pc_bridge,
        "gs_head": cfg.lr_pc_bridge * 2.0,
        "pc_hidden": cfg.lr_pc_hidden,
        "gen_lora": cfg.lr_gen_lora,
    }
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": lrs[name], "name": name} for name, params in groups.items()],
        betas=(0.9, 0.95), eps=1e-8, weight_decay=cfg.weight_decay,
    )
    resume_at = {"step": 0}

    def scheduled(s: int) -> float:
        scale = lr_scale(s, cfg)
        if cfg.lr_rewarm_steps > 0 and resume_at["step"] > 0 and s >= resume_at["step"]:
            scale *= min(1.0, (s - resume_at["step"] + 1) / cfg.lr_rewarm_steps)
        return scale

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scheduled)
    start_step = 0
    done = sorted((p for p in (run_dir / "checkpoints").glob("step-*") if (p / "state.json").is_file()), key=lambda p: int(p.name.split("-")[1]))
    if done:
        last = done[-1]
        world.predictor.load_state_dict(torch.load(last / "predictor.pt", map_location=device, weights_only=True), strict=False)
        world.bridges.load_state_dict(torch.load(last / "bridges.pt", map_location=device, weights_only=True), strict=False)
        if (last / "pc_bridge.pt").is_file() and hasattr(world, "pc_bridge") and world.pc_bridge is not None:
            world.pc_bridge.load_state_dict(torch.load(last / "pc_bridge.pt", map_location=device, weights_only=True), strict=False)
        if world.spatial_pool is not None and (last / "spatial_pool.pt").is_file():
            world.spatial_pool.load_state_dict(torch.load(last / "spatial_pool.pt", map_location=device, weights_only=True), strict=False)
        if world.gs_head is not None and (last / "gs_head.pt").is_file():
            world.gs_head.load_state_dict(torch.load(last / "gs_head.pt", map_location=device, weights_only=True), strict=False)
        lora_rank_migrated = False
        if world.gen_lora is not None:
            lora_path = last / "gen_lora.pt"
            if not lora_path.is_file():
                raise RuntimeError(f"checkpoint {last} has no gen_lora.pt; refusing to restart rank {cfg.gen_lora_rank} from B=0")
            saved_lora = torch.load(lora_path, map_location=device, weights_only=True)
            current = world.gen_lora.state_dict()
            mismatched = [k for k, v in saved_lora.items() if k not in current or tuple(v.shape) != tuple(current[k].shape)]
            mismatched.extend(k for k in current if k not in saved_lora)
            if mismatched:
                old_rank, new_rank, expanded = migrate_gen_lora_state(world.gen_lora, saved_lora)
                if new_rank != int(cfg.gen_lora_rank):
                    raise RuntimeError(f"migrated gen_lora rank {new_rank} does not match config rank {cfg.gen_lora_rank}")
                lora_rank_migrated = True
                print(
                    f"[world_train] gen_lora migrated rank {old_rank} -> {new_rank}; "
                    f"copied old A/B slices, zero-padded {expanded} tensors, scale={float(cfg.gen_lora_alpha) / new_rank:.6f}",
                    flush=True,
                )
            else:
                world.gen_lora.load_state_dict(saved_lora)
                print(f"[world_train] gen_lora restored at rank {cfg.gen_lora_rank} without migration", flush=True)
            del saved_lora
        world.dense.load_trainable_state(load_file(str(last / "dense.safetensors")))
        if (last / "optimizer.pt").is_file():
            saved_opt = torch.load(last / "optimizer.pt", map_location=device, weights_only=True)
            if lora_rank_migrated:
                restored = load_optimizer_by_group(optimizer, saved_opt, migrate_groups={"gen_lora"})
                print(f"[world_train] optimizer state migrated/restored by group: {restored}", flush=True)
            else:
                try:
                    optimizer.load_state_dict(saved_opt)
                except Exception as exc:
                    restored = load_optimizer_by_group(optimizer, saved_opt)
                    print(f"[world_train] optimizer state partially restored for {restored} ({exc!r})", flush=True)
            del saved_opt
        start_step = json.loads((last / "state.json").read_text())["step"]
        if start_step > 0:
            resume_at["step"] = start_step
            scheduler.last_epoch = start_step - 1
            scheduler.step()
    train_rows = select_rows(world.config, world.config.data.train_split)
    val_rows_raw = select_rows(world.config, world.config.data.val_split)
    static_orbit_rows = [r for r in train_rows if _is_static_orbit_row(r)]
    general_world_rows = [r for r in train_rows if not _is_static_orbit_row(r)]
    xview_rows = [r for r in general_world_rows if "puffin_xview" in (str(r.get("source", "")) + " " + str(r.get("sample_id", ""))).lower()]
    omni_rows = [r for r in general_world_rows if "omniworld" in (str(r.get("source", "")) + " " + str(r.get("sample_id", ""))).lower()]
    traj_rows = [
        r for r in general_world_rows
        if "puffin_traj" in (str(r.get("source", "")) + " " + str(r.get("sample_id", ""))).lower()
        and "__rep" not in str(r.get("sample_id", "")).lower()
    ]
    general_world_buckets: list[list[dict[str, Any]]] = [b for b in (xview_rows, traj_rows, omni_rows) if b]
    human_subject_rows = [
        r for r in static_orbit_rows
        if any(k in (str(r.get("source", "")) + " " + str(r.get("sample_id", ""))).lower() for k in ("zju", "renderpeople", "easymocap", "mvimgnet", "mipnerf", "tnt", "co3d"))
    ]
    # Use curated static camera-orbit + general multi-view training sequences directly for validation/preview
    if static_orbit_rows:
        eval_pool = human_subject_rows if len(human_subject_rows) >= cfg.eval_samples else static_orbit_rows
        # Pick diverse representatives (human orbit, dynamic world, trajectory, cross-view indoor)
        picked_eval: list[dict[str, Any]] = []
        seen_prefixes: set[str] = set()
        for r in eval_pool + train_rows:
            prefix = str(r.get("source", "")) + ":" + str(r.get("sample_id", ""))[:12]
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                picked_eval.append(r)
            if len(picked_eval) >= max(cfg.eval_samples, 8):
                break
        val_rows = picked_eval if len(picked_eval) >= cfg.eval_samples else ( static_orbit_rows[: cfg.eval_samples] + val_rows_raw )[: cfg.eval_samples]
    else:
        val_rows = val_rows_raw
    scene_groups: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        sid = r.get("scene_id")
        if sid and "__rep" not in str(r.get("sample_id", "")):
            scene_groups.setdefault(sid, []).append(r)

    def _tag(r: dict[str, Any]) -> str:
        return (str(r.get("source", "")) + " " + str(r.get("sample_id", ""))).lower()

    orbit_rows = [r for r in train_rows if is_orbit_row(r) and "__rep" not in str(r.get("sample_id", ""))]
    static_rot_rows = [
        r for r in train_rows
        if not is_orbit_row(r) and ("puffin_traj" in _tag(r) or "puffin_xview" in _tag(r)) and "__rep" not in str(r.get("sample_id", ""))
    ]
    dyn_rows = [r for r in train_rows if "omniworld" in _tag(r) and not is_game_row(r) and "__rep" not in str(r.get("sample_id", ""))]
    game_rows = [r for r in train_rows if is_game_row(r) and "__rep" not in str(r.get("sample_id", ""))]
    game_eval_rows = [r for r in val_rows_raw if is_game_row(r)][: cfg.game_eval_samples]
    if cfg.game_eval_ids:
        by_id = {r["sample_id"]: r for r in val_rows_raw if is_game_row(r)}
        game_eval_rows = [by_id[i] for i in cfg.game_eval_ids if i in by_id]
    orbit_by_category: dict[str, list[dict[str, Any]]] = {}
    for r in orbit_rows:
        orbit_by_category.setdefault(str(r["orbit"]["category"]), []).append(r)
    orbit_weight_cats = [c for c in cfg.orbit_category_weights if c in orbit_by_category]
    extra_eval_rows = []
    for cat in cfg.extra_eval_categories:
        pool = [r for r in val_rows_raw if is_orbit_row(r) and r["orbit"]["category"] == cat]
        if pool:
            extra_eval_rows.append(pool[len(pool) // 2])
    orbit_eval_rows: list[dict[str, Any]] = []
    for cat in ("zju_human", "mipnerf360", "mvimgnet", "zju_human", "dl3dv", "uco3d", "dl3dv", "uco3d"):
        if len(orbit_eval_rows) >= 4:
            break
        pool = [r for r in val_rows_raw if is_orbit_row(r) and r["orbit"]["category"] == cat and r not in orbit_eval_rows]
        if pool:
            orbit_eval_rows.append(pool[len(pool) // 2] if len(orbit_eval_rows) < 2 else pool[0])
    if cfg.bt_v2 and not orbit_rows:
        raise RuntimeError("bt_v2 needs orbit_ring_gt rows in the store")

    def bt_v2_step(step: int) -> dict[str, float]:
        """One bullet-time v2 sample: frozen real-target orbit / rotation rows, or an unfrozen dynamic row."""
        from ..models.sparse import load_frame_latents

        u = rng.random()
        if u < cfg.p_orbit:
            kind, pool = "orbit", orbit_rows
            if orbit_weight_cats:
                cat = rng.choices(orbit_weight_cats, [cfg.orbit_category_weights[c] for c in orbit_weight_cats])[0]
                pool = orbit_by_category[cat]
        elif u < cfg.p_orbit + cfg.p_game and game_rows:
            kind, pool = "game", game_rows
        elif u < cfg.p_orbit + cfg.p_game + cfg.p_static_rot and static_rot_rows:
            kind, pool = "static", static_rot_rows
        else:
            kind, pool = "dynamic", (dyn_rows or static_rot_rows or orbit_rows)
        item, row = None, None
        for _retry in range(8):
            row = rng.choice(pool)
            try:
                cand = world.item(row)
                c2w_t = cand["h3_tensors"]["camera_c2w"]
                K_t = cand["h3_tensors"]["camera_K"]
                fx = K_t[..., 0, 0]
                fy = K_t[..., 1, 1]
                sane_k = bool(((fx > 0.15) & (fx < 3.5) & (fy > 0.15) & (fy < 6.0)).all()) if float(fx.max()) < 10.0 else True
                if int(c2w_t.shape[0]) >= 4 and torch.isfinite(c2w_t).all() and torch.isfinite(K_t).all() and sane_k:
                    world.h3_batch(cand)  # raises on camera paths H3 rejects
                    item = cand
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"[world_train] rank={rank} skipping bad sample {row.get('sample_id')!r}: {exc!r}", flush=True)
        if item is None:
            raise RuntimeError(f"no loadable {kind} sample after 8 tries")
        tensors = item["h3_tensors"]
        K, c2w = tensors["camera_K"], tensors["camera_c2w"]
        num_frames = min(158, int(c2w.shape[0]))
        if world.spatial_pool is not None and "anchor_latents" in tensors:
            z0_stack = tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32)
            item = dict(item)
            item["context_b"] = world.spatial_pool(item["context_b"].to(device).float(), z0_stack).to(item["context_b"].dtype)

        meta = row.get("orbit") if kind == "orbit" else None
        game_meta = row.get("game_frozen") if kind == "game" else None
        views: list[int] = []
        native_latents: list[int] = []
        multi = (cfg.mf_slots > 1 or cfg.mf_native_chunks > 0) and kind in ("orbit", "game") and rng.random() < cfg.mf_prob
        use_native = bool(
            multi and cfg.mf_native_chunks > 0
            and (game_meta is not None or (meta is not None and len(meta.get("view_center_frames", ())) >= 150))
        )
        n_ctx = int(rng.choice(cfg.mf_context)) if (multi and cfg.mf_context) else 0
        n_hist = int(cfg.mf_history_slots) if (multi and not use_native and n_ctx >= cfg.mf_history_slots + 2) else 0
        if use_native:
            static_frac = game_meta["static_frac"] if game_meta is not None else None
            native_latents, frames = choose_native_chunk_window(rng, cfg.mf_native_chunks, min_static_mask=static_frac, min_static=cfg.game_min_static)
            if meta is not None:
                views = list(frames)
        elif kind == "orbit":
            if multi:
                rig_slots = min(cfg.mf_slots, 8)
                views = (choose_orbit_spread(meta, rng, rig_slots) if cfg.mf_spread
                         else choose_orbit_chunk(meta, rng, rig_slots, cfg.mf_max_span_deg, n_history=n_hist))
            multi = len(views) > 1
            if multi and n_ctx > 0:
                n_ctx = min(n_ctx, len(views) // 2)
            if not multi:
                views = choose_orbit_queries(meta, rng, cfg.queries_per_sample)
            frames = [orbit_frame(meta, j) for j in views]
        elif kind == "game":
            frames = []
            if multi:
                frames = (choose_game_spread(game_meta, rng, cfg.mf_slots, min_static=cfg.game_min_static) if cfg.mf_spread
                          else choose_game_chunk(game_meta, rng, cfg.mf_slots, cfg.mf_game_stride, min_static=cfg.game_min_static, n_history=n_hist))
            multi = bool(frames)
            if not multi:
                frames = choose_game_queries(game_meta, rng, cfg.queries_per_sample, min_static=cfg.game_min_static)
            if not frames:
                kind, game_meta = "dynamic", None
                moved = torch.where((c2w[:num_frames] - c2w[0:1]).abs().amax(dim=(1, 2)) > 1e-3)[0]
                lo = min(max(1, int(moved[0].item()) if len(moved) > 0 else 1), max(1, num_frames - 2))
                frames = draw_observation_frames(list(range(lo, num_frames)), cfg.queries_per_sample, rng, stratified=True)
        elif kind == "static" and "puffin_xview" in _tag(row) and num_frames >= 40:
            frames = rng.sample([f for f in (38, 51, 68, 85, 102, 119, 136, 150) if f < num_frames], cfg.queries_per_sample)
        else:
            active = (torch.where((c2w[1:num_frames] - c2w[:num_frames - 1]).abs().amax(dim=(1, 2)) > 1e-4)[0] + 1).tolist()
            if len(active) >= cfg.queries_per_sample:
                frames = draw_observation_frames(active, cfg.queries_per_sample, rng, stratified=True)
            else:
                moved = torch.where((c2w[:num_frames] - c2w[0:1]).abs().amax(dim=(1, 2)) > 1e-3)[0]
                first_move = int(moved[0].item()) if len(moved) > 0 else 1
                lo = min(max(1, first_move), max(1, num_frames - 2))
                frames = draw_observation_frames(list(range(lo, num_frames)), cfg.queries_per_sample, rng, stratified=True)

        frozen = kind != "dynamic"
        raw = world.predict_orbit(item) if frozen else world.predict(item)
        teacher = item["teacher"].to(device)
        valid = item["teacher_valid"].to(device)
        sl = state_loss(raw, teacher, valid, context_weight=cfg.context_loss_weight, beta=1.0)
        packet = world.packet(item, raw)
        leaf = packet.state.detach().requires_grad_(True)
        render = dataclasses.replace(packet, state=leaf)
        generator = torch.Generator(device=device).manual_seed(cfg.seed * 1_000_003 + step * 31 + rank)
        h3_batch = world.h3_batch(item)
        stats: dict[str, float] = {
            "state_loss": float(sl.total),
            "frac_orbit": float(kind == "orbit"),
            "frac_static": float(kind == "static"),
            "frac_dynamic": float(kind == "dynamic"),
            "frac_game": float(kind == "game"),
            "frac_multi": float(multi),
            "cond_visible": 0.0,
            "memory_views": 0.0,
        }
        anchor_cloud = None
        game_static = None
        if frozen and cfg.use_pc_bridge:
            rgb0 = world.decode(tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32))
            K0 = K[0] if K.ndim == 3 else K
            if game_meta is not None:
                game_static, d0 = game_tensors(item["frames_path"], device)
                anchor_cloud = view_cloud(rgb0, d0, K0, c2w[0], pixel_mask=(d0 > 0).float())
            else:
                if meta is not None:
                    d0 = canonical_depth(world, rgb0, float(meta["anchor_surface_z"]), tuple(meta["anchor_center_px"]))
                else:
                    d0 = canonical_depth(world, rgb0)
                anchor_cloud = view_cloud(rgb0, d0, K0, c2w[0])
        # Each group is one query: all chunk frames jointly (multi), or one frame each.
        groups = [list(range(len(frames)))] if multi else [[i] for i in range(len(frames))]
        for group in groups:
            g_frames = [frames[i] for i in group]
            if game_meta is not None or multi:
                obs = Observation(None, None, None, None, None, None, None)
            else:
                obs = world.observation(item, g_frames[0])
            pc_proj = None
            rollout = None
            rollout_steps = None
            context = list(range(min(n_ctx, len(g_frames) - 1))) if multi else []
            if frozen:
                if use_native:
                    q_bt = world.query_bullet_time_native(item, native_latents)
                else:
                    q_bt = world.query_bullet_time(item, 0, g_frames if multi else g_frames[0], freeze_time=True, rope_frozen_frame=None)
                obs = dataclasses.replace(obs, query=q_bt)
                if anchor_cloud is not None:
                    clouds = [anchor_cloud]
                    h_px, w_px = rgb0.shape[-2:]
                    pc_vid = bool(use_native and cfg.mf_pc_video)

                    def build_projections(
                        cloud_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                        latent_ids: list[int],
                        frame_ids: list[int],
                    ) -> list[Any]:
                        """Build the same per-slot cloud condition used by the native sampler."""
                        pts_w, cols_w, norms_w = merge_clouds(cloud_list)
                        enc_slot = [not pc_vid or n % 5 == 0 for n in latent_ids] if use_native else [True] * len(frame_ids)
                        projs = [
                            world.splat_cached_pointcloud_condition(
                                pts_w, cols_w, norms_w, h_px, w_px, K[f] if K.ndim == 3 else K, c2w[f],
                                erode_silhouette=True, encode_latent=e,
                            )
                            for f, e in zip(frame_ids, enc_slot)
                        ]
                        if pc_vid:
                            projs = world.tubelet_pc_condition(pts_w, cols_w, norms_w, h_px, w_px, K, c2w, latent_ids, projs)
                        return projs

                    # Orbit rows only: game clips are dynamic recordings, so growing the frozen cloud from their later
                    # GT frames would paste moving subjects at other times into it (game rows keep the anchor cloud).
                    native_pc_meta = meta
                    if use_native and native_pc_meta is not None and cfg.mf_progressive_pc:
                        c_first = int(native_latents[0]) // 5
                        fallback_surface_z = float(native_pc_meta.get("anchor_surface_z", 3.0))
                        context_chunks = len(context) // 5
                        rollout_requested = bool(
                            context_chunks > 0
                            and len(context) < len(native_latents)
                            and cfg.mf_rollout_prob > 0.0
                            and rng.random() < cfg.mf_rollout_prob
                        )
                        if rollout_requested:
                            if len(context) % 5 != 0:
                                raise RuntimeError(
                                    f"native handoff needs complete context chunks, got {len(context)} slots for {len(native_latents)}"
                                )
                            # Match inference: the preceding cloud is complete, then the first
                            # chunk in this window is generated from that cloud and grows it.
                            for c in range(0, c_first):
                                for fm in native_chunk_growth_frames(c, cfg.mf_pc_growth_frames, max_frame=num_frames - 1):
                                    rgb_m = world.decode(
                                        load_frame_latents(item["frames_path"], [fm]).unsqueeze(0).to(device, torch.float32)
                                    )
                                    if grow_cloud(
                                        world, clouds, rgb_m, K[fm] if K.ndim == 3 else K, c2w[fm],
                                        fallback_surface_z=fallback_surface_z,
                                    ):
                                        stats["memory_views"] += 1.0 / len(groups)
                            ctx_latents = native_latents[: len(context)]
                            ctx_frames = g_frames[: len(context)]
                            ctx_proj = build_projections(clouds, ctx_latents, ctx_frames)
                            n_sf = int(rng.choice(cfg.mf_rollout_steps))
                            q_ctx = world.query_bullet_time_native(item, ctx_latents, with_targets=False)
                            with torch.no_grad():
                                rollout = world.sample_bullet_time_route_b(
                                    h3_batch, q_ctx, dataclasses.replace(packet, state=packet.state.detach()),
                                    ctx_proj, world_seed=cfg.seed * 7919 + step * 31 + rank,
                                    num_inference_steps=n_sf, video_shift=world.config.render.sparse_video_shift,
                                    max_blend=0.15, couple_geometry_branch=False,
                                )
                            rollout_steps = n_sf
                            if int(rollout.shape[2]) != len(context):
                                raise RuntimeError(
                                    f"native handoff rollout shape {tuple(rollout.shape)} does not match context slots {len(context)}"
                                )
                            generated_clip = world.decode_native_chunks(rollout)
                            generated_growth = 0
                            for fm in native_chunk_growth_frames(c_first, cfg.mf_pc_growth_frames, max_frame=num_frames - 1):
                                local_f = fm - 17 * c_first
                                if not 0 <= local_f < int(generated_clip.shape[0]):
                                    continue
                                if grow_cloud(
                                    world, clouds, generated_clip[local_f].unsqueeze(0),
                                    K[fm] if K.ndim == 3 else K, c2w[fm],
                                    fallback_surface_z=fallback_surface_z,
                                ):
                                    generated_growth += 1
                            stats["sf_pc_growth"] = float(generated_growth) / len(groups)
                            del generated_clip, ctx_proj, q_ctx
                            # The no-grad context rollout has a separate peak from the supervised
                            # two-chunk forward; release its cached blocks before constructing the
                            # 10-slot loss condition on rank-384 runs.
                            torch.cuda.empty_cache()
                        else:
                            # Teacher-forced native supervision may use completed GT context
                            # chunks, but never the target chunk's own pixels.
                            last = c_first + context_chunks - 1
                            for c in range(0, last + 1):
                                for fm in native_chunk_growth_frames(c, cfg.mf_pc_growth_frames, max_frame=num_frames - 1):
                                    rgb_m = world.decode(
                                        load_frame_latents(item["frames_path"], [fm]).unsqueeze(0).to(device, torch.float32)
                                    )
                                    if grow_cloud(
                                        world, clouds, rgb_m, K[fm] if K.ndim == 3 else K, c2w[fm],
                                        fallback_surface_z=fallback_surface_z,
                                    ):
                                        stats["memory_views"] += 1.0 / len(groups)
                        pc_proj = build_projections(clouds, native_latents, g_frames)
                    elif meta is not None and cfg.mf_progressive_pc:
                        v_ref = views[min(n_ctx, len(views) - 1)] if (multi and n_ctx > 0) else views[group[0]]
                        for j in choose_memory_views(meta, v_ref, rng):
                            fm = orbit_frame(meta, j)
                            rgb_m = world.decode(load_frame_latents(item["frames_path"], [fm]).unsqueeze(0).to(device, torch.float32))
                            if grow_cloud(world, clouds, rgb_m, K[fm] if K.ndim == 3 else K, c2w[fm], fallback_surface_z=float(meta["view_center_z"][j])):
                                stats["memory_views"] += 1.0 / len(groups)
                        pc_proj = build_projections(clouds, [int(f) for f in g_frames], g_frames)
                    elif meta is not None and (cfg.mf_memory or not multi) and rng.random() < cfg.orbit_memory_prob:
                        for j in choose_memory_views(meta, views[group[0]], rng):
                            fm = orbit_frame(meta, j)
                            rgb_m = world.decode(load_frame_latents(item["frames_path"], [fm]).unsqueeze(0).to(device, torch.float32))
                            K_m = K[fm] if K.ndim == 3 else K
                            d_m = aligned_depth(world, rgb_m, K_m, c2w[fm], merge_clouds(clouds), fallback_surface_z=float(meta["view_center_z"][j]))
                            clouds.append(view_cloud(rgb_m, d_m, K_m, c2w[fm]))
                            stats["memory_views"] += 1.0 / len(groups)
                        pc_proj = build_projections(clouds, [int(f) for f in g_frames], g_frames)
                    else:
                        pc_proj = build_projections(clouds, native_latents if use_native else [int(f) for f in g_frames], g_frames)
                    if use_native and isinstance(pc_proj, list) and len(pc_proj) != len(native_latents):
                        raise RuntimeError(
                            f"native point-cloud condition has {len(pc_proj)} slots for {len(native_latents)} native latents"
                        )
                    stats["cond_visible"] += sum(float(p.visibility_mask.mean()) for p in (pc_proj if isinstance(pc_proj, list) else [pc_proj])) / len(g_frames) / len(groups)
            loss_mask = torch.stack([game_static[f].float() for f in g_frames])[:, None] if game_static is not None else None
            if multi:
                stats["mf_context"] = float(len(context))
                if rollout is not None:
                    stats["sf_rollout"] = stats.get("sf_rollout", 0.0) + 1.0 / len(groups)
                    stats["sf_steps"] = float(rollout_steps)
                with checkpointed(cfg.mf_grad_ckpt):
                    out = world.losses(
                        h3_batch, obs, render, generator=generator, map_shift=cfg.map_shift, pc_proj=pc_proj,
                        loss_mask=loss_mask, with_maps=False, bullet_time=frozen, backward_scale=1.0 / len(groups),
                        context_slots=context, context_min_time=cfg.mf_context_min_time,
                        temporal_weight=cfg.mf_temporal_weight,
                        self_context=bool(context) and rollout is None and rng.random() < cfg.mf_self_context_prob,
                        context_override=rollout,
                    )
                stats["temp_loss"] = stats.get("temp_loss", 0.0) + float(out.get("temp", 0.0)) / len(groups)
            else:
                out = world.losses(
                    h3_batch, obs, render, generator=generator, map_shift=cfg.map_shift, pc_proj=pc_proj,
                    loss_mask=loss_mask, with_maps=game_meta is None, bullet_time=frozen,
                )
                ((out["rgb"] + cfg.geo_weight * out["maps"].mean()) / len(groups)).backward()
            rgb_val = float(out["rgb"].detach())
            stats["rgb_loss"] = stats.get("rgb_loss", 0.0) + rgb_val / len(groups)
            t_bin = min(2, int(float(out["video_t"]) * 3))
            for key in (f"rgbt{t_bin}", f"rgbkind_{kind}") + (("rgbkind_multi",) if multi else ()):
                stats[f"{key}_sum"] = stats.get(f"{key}_sum", 0.0) + rgb_val
                stats[f"{key}_n"] = stats.get(f"{key}_n", 0.0) + 1.0
            for name, value in zip(("camera", "depth", "normal"), out["maps"].detach().tolist()):
                stats[f"map_loss_{name}"] = stats.get(f"map_loss_{name}", 0.0) + value / len(groups)
            for i, slot_val in zip(group, out["rgb_slots"]):
                if slot_val is None:
                    continue
                rot = None
                if meta is not None:
                    rot = float(meta["view_rot_deg"][views[i]])
                elif game_meta is not None:
                    rot = float(game_meta["view_rot_deg"][frames[i]])
                    scored = sum(v is not None for v in out["rgb_slots"]) if multi else len(frames)
                    stats["game_rgb_loss"] = stats.get("game_rgb_loss", 0.0) + slot_val / scored
                    stats["game_static_frac"] = stats.get("game_static_frac", 0.0) + float(game_meta["static_frac"][frames[i]]) / scored
                if rot is not None:
                    prefix = "gamebin" if game_meta is not None else "rgbbin"
                    for b, (lo_b, hi_b) in enumerate(ANGLE_BINS):
                        if lo_b <= rot < hi_b:
                            stats[f"{prefix}{b}_sum"] = stats.get(f"{prefix}{b}_sum", 0.0) + slot_val
                            stats[f"{prefix}{b}_n"] = stats.get(f"{prefix}{b}_n", 0.0) + 1.0
            del out
        outputs, grads = [cfg.lambda_state * sl.total * (0.0 if kind == "game" else 1.0)], [None]
        if leaf.grad is not None:
            outputs.append(packet.state)
            grads.append(leaf.grad)
        torch.autograd.backward(outputs, grads)
        return stats

    events.log("setup", start_step, train_clips=len(train_rows), static_orbit_clips=len(static_orbit_rows),
               general_world_clips=len(general_world_rows), static_orbit_prob=cfg.static_orbit_prob,
               val_clips=len(val_rows), resumed=bool(done),
               trainable=sum(p.numel() for params in groups.values() for p in params),
               grad_ckpt=bool(use_grad_ckpt), dense_ckpt=bool(world.dense.checkpointing), queries=cfg.queries_per_sample,
               bt_v2=bool(cfg.bt_v2), orbit_clips=len(orbit_rows), static_rot_clips=len(static_rot_rows),
               dynamic_clips=len(dyn_rows), orbit_eval=len(orbit_eval_rows), game_clips=len(game_rows),
               game_eval=len(game_eval_rows), gen_lora_params=sum(p.numel() for p in groups.get("gen_lora", [])),
               gen_lora_rank=cfg.gen_lora_rank, gen_lora_alpha=cfg.gen_lora_alpha,
               gen_lora_scale=(float(cfg.gen_lora_alpha) / cfg.gen_lora_rank if cfg.gen_lora_rank > 0 else 0.0),
               mf_native_chunks=cfg.mf_native_chunks, mf_context_max=max(cfg.mf_context or [0]),
               mf_rollout_prob=cfg.mf_rollout_prob, mf_rollout_steps_max=max(cfg.mf_rollout_steps or [0]),
               mf_pc_growth_all=float(cfg.mf_pc_growth_frames in ("all", "all_generated")),
               mf_progressive_pc=bool(cfg.mf_progressive_pc), pc_hidden=bool(cfg.pc_hidden),
               extra_eval=len(extra_eval_rows),
               **{f"orbit_rows_{c}": len(v) for c, v in orbit_by_category.items()})

    def run_eval(step: int) -> None:
        nonlocal _vram_workspace, _reserve_attempted
        _vram_workspace = None
        torch.cuda.empty_cache()
        try:
            if cfg.bt_v2:
                metrics, records, previews = evaluate_orbit(world, orbit_eval_rows, cfg)
                if game_eval_rows:
                    metrics.update(evaluate_game(world, game_eval_rows, cfg))
                if extra_eval_rows:
                    x_metrics, x_records, x_previews = evaluate_orbit(world, extra_eval_rows, dataclasses.replace(cfg, eval_samples=len(extra_eval_rows)))
                    metrics.update({f"x_{k}": v for k, v in x_metrics.items()})
                    records += x_records
                    previews += x_previews
            else:
                metrics, records, previews = evaluate(world, val_rows, cfg)
            events.log("eval_world", step, **metrics)
            (run_dir / "eval" / f"step-{step:06d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            picture = sheet(previews)
            picture.save(run_dir / "eval" / f"step-{step:06d}.png")
            if events.wandb is not None:
                caption = f"step {step}: true RGB | rendered RGB | camera true | drawn | depth true | drawn | normal true | drawn"
                events.media(step, {"world/observations": events.wandb.Image(picture, caption=caption)})
        except Exception as exc:
            print(f"[world_train] WARNING: run_eval at step {step} caught exception ({exc!r}); continuing training", flush=True)
            torch.cuda.empty_cache()
        finally:
            world.predictor.train()
            _vram_workspace = None
            _reserve_attempted = False

    if start_step == 0 and cfg.eval_at_start:
        if is_main:
            run_eval(0)
        if world_size > 1:
            dist.barrier()
    all_params = [param for params in groups.values() for param in params]
    rng = random.Random(cfg.seed * 1_000_003 + start_step + rank * 7919)
    world.predictor.train()
    window: dict[str, float] = {}
    tick = time.time()
    for step in range(start_step, cfg.max_steps):
        if cfg.bt_v2:
            stats = bt_v2_step(step)
            mv_3dgs_active = False
        else:
            item = None
            for _retry in range(8):
                if static_orbit_rows and (not general_world_rows or rng.random() < cfg.static_orbit_prob):
                    if human_subject_rows and rng.random() < 0.80:
                        row = rng.choice(human_subject_rows)
                    else:
                        row = rng.choice(static_orbit_rows)
                elif xview_rows and omni_rows:
                    # Prioritize high-hole cross-view (puffin_xview: 50% holes) and dynamic 3D world (omniworld: 40-65% holes)
                    u_gen = rng.random()
                    if u_gen < 0.425:
                        row = rng.choice(xview_rows)
                    elif u_gen < 0.850:
                        row = rng.choice(omni_rows)
                    elif traj_rows:
                        row = rng.choice(traj_rows)
                    else:
                        row = rng.choice(general_world_rows)
                elif general_world_buckets:
                    row = rng.choice(rng.choice(general_world_buckets))
                elif general_world_rows:
                    row = rng.choice(general_world_rows)
                else:
                    row = rng.choice(train_rows)
                try:
                    cand_item = world.item(row)
                    c2w_t = cand_item["h3_tensors"]["camera_c2w"]
                    K_t = cand_item["h3_tensors"]["camera_K"]
                    if (
                        int(c2w_t.shape[0]) >= 4
                        and torch.isfinite(c2w_t).all()
                        and torch.isfinite(K_t).all()
                        and float((c2w_t - c2w_t[0:1]).abs().max().item()) > 1e-3
                    ):
                        item = cand_item
                        break
                except Exception as exc:
                    print(f"[world_train] rank={rank} skipping bad sample {row.get('sample_id')!r}: {exc!r}", flush=True)
            if item is None:
                item = world.item(static_orbit_rows[0] if static_orbit_rows else train_rows[0])
            num_frames = min(158, int(item["h3_tensors"]["camera_c2w"].shape[0]))
            freeze_mode = bool(cfg.use_pc_bridge and (step % 4 != 3))
            mv_3dgs_active = bool(step >= cfg.mv_3dgs_start_step)
            is_so_row = _is_static_orbit_row(row)
            is_xview_dup = str(row.get("source", "")).startswith("puffin_xview") or ("__00" in str(row.get("sample_id", "")) and "puffin_xview" in str(row.get("sample_id", "")))
            if is_so_row and num_frames >= 145:
                # Sample strictly from the 8 non-zero 6-DoF camera block centers so query != anchor0
                so_q_cands = [f for f in (18, 36, 54, 72, 90, 108, 126, 144) if f < num_frames]
                frames = rng.sample(so_q_cands, min(cfg.queries_per_sample, len(so_q_cands)))
            elif is_xview_dup and num_frames >= 40:
                # In puffin_xview, frames 0..33 are the static anchor prefix; target cross-view starts at frame 34
                xv_q_cands = [f for f in (38, 51, 68, 85, 102, 119, 136, 150) if f < num_frames]
                frames = rng.sample(xv_q_cands, min(cfg.queries_per_sample, len(xv_q_cands)))
            else:
                c2w_chk = item["h3_tensors"]["camera_c2w"][:num_frames]
                moved_idx = torch.where((c2w_chk - c2w_chk[0:1]).abs().amax(dim=(1, 2)) > 1e-3)[0]
                first_move = int(moved_idx[0].item()) if len(moved_idx) > 0 else 12
                min_q_frame = min(max(12 if freeze_mode else 1, first_move), max(1, num_frames - 2))
                frames = draw_observation_frames(list(range(min_q_frame, max(min_q_frame + 1, num_frames))), cfg.queries_per_sample, rng, stratified=True)
            anchor_frames: list[int] = []
            sibling_anchors: list[dict[str, Any]] = []
            scene_id = row.get("scene_id")
            sib_pool = [r for r in scene_groups.get(scene_id, []) if r.get("sample_id") != row.get("sample_id")] if scene_id else []
            if cfg.n_spatial_anchors != 1 and world.spatial_pool is not None:
                from .multiview import choose_spatial_anchors

                if is_xview_dup and len(sib_pool) >= 2:
                    n_sib = rng.randint(max(1, cfg.spatial_anchor_min - 1), min(len(sib_pool), max(2, cfg.spatial_anchor_max - 1)))
                    sibling_anchors = rng.sample(sib_pool, n_sib)
                elif not is_xview_dup and num_frames >= 8:
                    anchor_frames = choose_spatial_anchors(
                        num_frames,
                        rng,
                        n_anchors=cfg.n_spatial_anchors,
                        n_min=cfg.spatial_anchor_min,
                        n_max=cfg.spatial_anchor_max,
                        exclude_frames=frames,
                        min_frame_separation=min(18, max(2, num_frames // 8)),
                        candidate_frames=(0, 18, 36, 54, 72, 90, 108, 126, 144) if is_so_row else None,
                    )
                    item = world.attach_spatial_context(item, anchor_frames)
            elif mv_3dgs_active and world.spatial_pool is not None:
                # Stage 2 (activated ONLY after user confirmation): Multi-Image (N=2..4) 3D World Construction
                # IMPORTANT: `sibling_anchors` is used ONLY for `puffin_xview` (where siblings share frame 0's coordinate frame).
                # For `static_orbit_bt_gt` (`is_so_row`), all 9 views in the clip `[0, 18, ..., 144]` share the exact same
                # calibrated 6-DoF coordinate system, whereas sibling arcs in `scene_groups` have independent local `c2w[0] = I`!
                if is_xview_dup and len(sib_pool) >= 2:
                    n_sib = rng.randint(1, min(len(sib_pool), 3))
                    sibling_anchors = rng.sample(sib_pool, n_sib)
                elif is_so_row and num_frames >= 145:
                    cand_anc = [f for f in (18, 36, 54, 72, 90, 108, 126, 144) if f < num_frames and all(abs(f - qf) >= 16 for qf in frames)]
                    if cand_anc:
                        k_extra = min(len(cand_anc), rng.choice((1, 2, 3)))
                        anchor_frames = sorted([0] + rng.sample(cand_anc, k_extra))
                        item = world.attach_spatial_context(item, anchor_frames)
                elif not is_xview_dup and num_frames >= 28 and rng.random() < 0.50:
                    cand_anc = [f for f in (18, 36, 54, 72, 90, 108, 126) if f < num_frames and all(abs(f - qf) >= 12 for qf in frames)]
                    if cand_anc:
                        k_extra = min(len(cand_anc), rng.choice((1, 2, 3)))
                        anchor_frames = sorted([0] + rng.sample(cand_anc, k_extra))
                        item = world.attach_spatial_context(item, anchor_frames)
                if not sibling_anchors and len(anchor_frames) <= 1 and "anchor_latents" in item["h3_tensors"]:
                    z0_stack = item["h3_tensors"]["anchor_latents"].unsqueeze(0).to(device, torch.float32)
                    ctx_b = item["context_b"].to(device, torch.float32)
                    item = dict(item)
                    item["context_b"] = world.spatial_pool(ctx_b, z0_stack).to(ctx_b.dtype)
            elif world.spatial_pool is not None and "anchor_latents" in item["h3_tensors"]:
                # Fast single-anchor path during Stage 1 (pure Bullet-Time optimization): zero extra PFS disk I/O
                z0_stack = item["h3_tensors"]["anchor_latents"].unsqueeze(0).to(device, torch.float32)
                ctx_b = item["context_b"].to(device, torch.float32)
                item = dict(item)
                item["context_b"] = world.spatial_pool(ctx_b, z0_stack).to(ctx_b.dtype)

            # Precompute multi-anchor or single-anchor 3D point cloud ONCE outside `for frame in frames:`
            tensors = item["h3_tensors"]
            K = tensors["camera_K"]
            c2w = tensors["camera_c2w"]
            ref_K = K[0] if K.ndim == 3 else K
            precomputed_cloud: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None
            anchor_views_for_gs: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | None = None
            anchor_z_rgbs_for_gs: list[torch.Tensor] | None = None
            anchor_f_indices_for_gs: list[int] | None = None
            if freeze_mode or (cfg.use_pc_bridge and (len(sibling_anchors) >= 1 or len(anchor_frames) >= 2)):
                from .pointcloud_bridge import unproject_rgbd_with_normals

                if len(sibling_anchors) >= 1:
                    # Populate `item["_anchor_cloud_cache"]` and `item["context_b"]` ONCE before `world.predict`
                    item, _ = world.build_scene_group_multiview_condition(
                        item, sibling_anchors, frames[0], erode_silhouette=freeze_mode
                    )
                    precomputed_cloud = item["_anchor_cloud_cache"]["data"]
                    anchor_views_for_gs = item["_anchor_cloud_cache"].get("views")
                    anchor_z_rgbs_for_gs = item["_anchor_cloud_cache"].get("z_rgbs")
                    anchor_f_indices_for_gs = item["_anchor_cloud_cache"].get("frame_indices")
                elif len(anchor_frames) >= 2:
                    _ = world.build_multiview_pointcloud_condition(
                        item, anchor_frames, frames[0], erode_silhouette=freeze_mode
                    )
                    precomputed_cloud = item["_anchor_cloud_cache"]["data"]
                    anchor_views_for_gs = item["_anchor_cloud_cache"].get("views")
                    anchor_z_rgbs_for_gs = item["_anchor_cloud_cache"].get("z_rgbs")
                    anchor_f_indices_for_gs = item["_anchor_cloud_cache"].get("frame_indices")
                else:
                    ref_rgb, ref_inv_d = world.anchor_rgbd(item, 0)
                    ref_h, ref_w = ref_rgb.shape[-2:]
                    pts0, cols0, norms0, _ = unproject_rgbd_with_normals(
                        ref_rgb, ref_inv_d, ref_K, c2w[0], include_bg_layer=False
                    )
                    precomputed_cloud = (pts0, cols0, norms0, ref_h, ref_w)
                    anchor_views_for_gs = ([ref_rgb], [ref_inv_d], [ref_K], [c2w[0]])
                    if "anchor_latents" in tensors:
                        anchor_z_rgbs_for_gs = [tensors["anchor_latents"].unsqueeze(0).to(device, torch.float32)]
                    anchor_f_indices_for_gs = [0]

            h3_batch = world.h3_batch(item)
            raw = world.predict_frozen(item, 0) if freeze_mode else world.predict(item)
            teacher = item["teacher"].to(device)
            if freeze_mode:
                # Zero-motion-inertia state supervision: lock target JEPA state across all planes to plane 0
                teacher = teacher[:, 0:1].expand_as(teacher).contiguous()
            valid = item["teacher_valid"].to(device)
            sl = state_loss(raw, teacher, valid, context_weight=cfg.context_loss_weight, beta=1.0)
            packet = world.packet(item, raw)
            leaf = packet.state.detach().requires_grad_(True)
            render = dataclasses.replace(packet, state=leaf)
            generator = torch.Generator(device=device).manual_seed(cfg.seed * 1_000_003 + step)
            stats: dict[str, float] = {"state_loss": float(sl.total)}
            for frame in frames:
                obs = world.observation(item, frame)
                tgt_inv_d = image_depth(obs.images[:, 1])
                tgt_normals = obs.normals
                tgt_K = K[frame] if K.ndim == 3 else K
                pc_proj = None
                if freeze_mode:
                    q_bt = world.query_bullet_time(item, 0, frame, freeze_time=True, rope_frozen_frame=1.0)
                    pc_proj_full = None
                    if precomputed_cloud is not None:
                        pts_w, cols_w, norms_w, h_px, w_px = precomputed_cloud
                        use_oracle_geo = rng.random() < 0.50
                        pc_proj_full = world.splat_cached_pointcloud_condition(
                            pts_w,
                            cols_w,
                            norms_w,
                            h_px,
                            w_px,
                            tgt_K,
                            c2w[frame],
                            target_inv_depth=tgt_inv_d if use_oracle_geo else None,
                            target_normals=tgt_normals if use_oracle_geo else None,
                            erode_silhouette=True,
                        )
                    if pc_proj_full is not None and pc_proj_full.warped_latent is not None:
                        is_static_multiview = _is_static_scene_row(row)
                        if is_static_multiview:
                            # On all static multi-view / camera-orbit scenes (MVImgNet, OmniCam, ZJU-MoCap, RenderPeople,
                            # Mip-NeRF 360, TnT 360, CO3D-360, Puffin-Traj/360/xview), obs.query.targets is the exact,
                            # sharp, hole-free ground-truth view at c2w[frame]. Keep targets = obs.query.targets so
                            # DiT + pc_bridge learns BOTH to sharpen the central subject AND to inpaint disocclusion holes!
                            q_bt = dataclasses.replace(q_bt, targets=obs.query.targets)
                        else:
                            # On dynamic character clips (OmniWorld), blend the harmonically completed frozen point-cloud
                            # view with color-matched background detail from obs.rgb across a wide 21px feather so
                            # targets have ZERO black holes AND ZERO hard binary seam!
                            vis_eroded = -F.max_pool2d(-pc_proj_full.visibility_mask, kernel_size=5, stride=1, padding=2)
                            vis_feather = F.avg_pool2d(F.pad(vis_eroded, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1)
                            obs_low = F.avg_pool2d(F.pad(obs.rgb, (16, 16, 16, 16), mode="replicate"), kernel_size=33, stride=1)
                            pc_low = F.avg_pool2d(F.pad(pc_proj_full.warped_rgb, (16, 16, 16, 16), mode="replicate"), kernel_size=33, stride=1)
                            obs_color_matched = (pc_low + (obs.rgb - obs_low)).clamp(0.0, 1.0)
                            gt_hole_free_rgb = (vis_feather * pc_proj_full.warped_rgb + (1.0 - vis_feather) * obs_color_matched).clamp(0.0, 1.0)
                            with torch.no_grad():
                                z_gt_bt = world.dense.encode(gt_hole_free_rgb, seed=None).float()
                            q_bt = dataclasses.replace(q_bt, targets=z_gt_bt[0].detach().to(q_bt.targets.dtype))
                        pc_proj = pc_proj_full
                    obs = dataclasses.replace(obs, query=q_bt)
                elif cfg.use_pc_bridge and precomputed_cloud is not None:
                    pts_w, cols_w, norms_w, h_px, w_px = precomputed_cloud
                    pc_proj = world.splat_cached_pointcloud_condition(
                        pts_w,
                        cols_w,
                        norms_w,
                        h_px,
                        w_px,
                        tgt_K,
                        c2w[frame],
                        target_inv_depth=tgt_inv_d,
                        target_normals=tgt_normals,
                        erode_silhouette=False,
                    )
                out = world.losses(h3_batch, obs, render, generator=generator, map_shift=cfg.map_shift, pc_proj=pc_proj)
                ((out["rgb"] + cfg.geo_weight * out["maps"].mean()) / len(frames)).backward()
                stats["rgb_loss"] = stats.get("rgb_loss", 0.0) + float(out["rgb"].detach()) / len(frames)
                for name, value in zip(("camera", "depth", "normal"), out["maps"].detach().tolist()):
                    stats[f"map_loss_{name}"] = stats.get(f"map_loss_{name}", 0.0) + value / len(frames)
                del out
                gs_loss = torch.tensor(0.0, device=device)
                gs_weight = 0.25 if mv_3dgs_active else 1e-4
                if world.gs_head is not None:
                    from .dense import unpatchify

                    obs_z_rgb = obs.query.targets.squeeze(1).unsqueeze(0).to(device, torch.float32)  # (1, 24, 48, 84)
                    obs_z_maps = unpatchify(obs.rows.flatten(0, 1).to(device, torch.float32), 48, 84).squeeze(2).reshape(1, 72, 48, 84)
                    jepa_st = packet.state.detach()
                    has_6dof_baseline = bool(_is_static_scene_row(row) and float(c2w[:, :3, 3].norm(dim=-1).max().item()) > 0.05)
                    if mv_3dgs_active and anchor_views_for_gs is not None and has_6dof_baseline:
                        anc_rgbs, anc_inv_ds, anc_Ks, anc_c2ws = anchor_views_for_gs
                        gs_out = world.gs_head.render_novel_view(
                            anc_rgbs,
                            anc_inv_ds,
                            anc_Ks,
                            anc_c2ws,
                            tgt_K,
                            c2w[frame],
                            stride=2,
                            z_rgbs=anchor_z_rgbs_for_gs,
                            z_maps_list=None,
                            jepa_state=jepa_st,
                            anchor_frame_indices=anchor_f_indices_for_gs,
                        )
                        gs_vis = gs_out["visibility_mask"]
                        gt_rgb_ds = F.interpolate(obs.rgb.float(), size=gs_vis.shape[-2:], mode="bilinear", align_corners=False)
                        gt_d_ds = F.interpolate(tgt_inv_d.float().reshape(1, 1, obs.rgb.shape[-2], obs.rgb.shape[-1]), size=gs_vis.shape[-2:], mode="bilinear", align_corners=False)
                        denom_gs = gs_vis.sum().clamp(min=1.0)
                        l1_rgb_gs = ((gs_out["rendered_rgb"] - gt_rgb_ds).abs().mean(dim=1, keepdim=True) * gs_vis).sum() / denom_gs
                        l1_d_gs = ((gs_out["rendered_inv_depth"] - gt_d_ds).abs() * gs_vis).sum() / denom_gs
                        gs_loss = l1_rgb_gs + 0.35 * l1_d_gs + gs_out["reg_loss"]
                    else:
                        # Self-view 3D Gaussian consistency regularizer at 1/2 resolution (matching render_novel_view stride=2)
                        obs_rgb_ds = F.interpolate(obs.rgb.float(), scale_factor=0.5, mode="bilinear", align_corners=False)
                        tgt_d_ds = F.interpolate(tgt_inv_d.float().reshape(1, 1, obs.rgb.shape[-2], obs.rgb.shape[-1]), size=obs_rgb_ds.shape[-2:], mode="bilinear", align_corners=False)
                        g_self = world.gs_head.predict_gaussian_maps(
                            obs_rgb_ds,
                            tgt_d_ds,
                            z_rgb=obs_z_rgb,
                            z_maps=obs_z_maps,
                            jepa_state=jepa_st,
                            anchor_frame_idx=int(frame),
                        )
                        gs_loss = (
                            F.l1_loss(g_self["refined_rgb"], obs_rgb_ds)
                            + 0.35 * F.l1_loss(g_self["refined_inv_depth"], tgt_d_ds)
                            + 0.01 * (g_self["scales_rel"] - 1.0).square().mean()
                            + 0.01 * g_self["quat"][:, 1:].square().mean()
                            + 0.01 * (1.0 - g_self["opacity"]).mean()
                            + 0.005 * g_self["delta_xy"].square().mean()
                            + 0.005 * g_self["sh1_coeffs"].square().mean()
                        )
                    (gs_weight * gs_loss / len(frames)).backward()
                stats["gs_loss"] = stats.get("gs_loss", 0.0) + float(gs_loss.detach()) / len(frames)
            outputs, grads = [cfg.lambda_state * sl.total], [None]
            if leaf.grad is not None:
                outputs.append(packet.state)
                grads.append(leaf.grad)
            torch.autograd.backward(outputs, grads)
        allreduce_mean(all_params, world_size)
        for name, params in groups.items():
            stats[f"grad_{name}"] = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if not _reserve_attempted:
            _reserve_attempted = True
            _vram_workspace = _alloc_vram_reserve()
        for key, value in stats.items():
            window[key] = window.get(key, 0.0) + value
        done_steps = step + 1
        force_save_now = False
        force_eval_now = False
        if done_steps % 10 == 0:
            local_ov = run_dir / "runtime_overrides.json"
            global_ov = Path("")
            overrides_path = local_ov if local_ov.is_file() else (global_ov if run_dir.name == "h3d_imago_unified_world_bt_mv" else local_ov)
            if overrides_path.is_file():
                try:
                    ov = json.loads(overrides_path.read_text())
                    new_save = int(ov.get("save_every", cfg.save_every))
                    new_eval = int(ov.get("eval_every", cfg.eval_every))
                    new_keep = int(ov.get("keep_last", cfg.keep_last))
                    new_max_steps = int(ov.get("max_steps", cfg.max_steps))
                    new_so_prob = float(ov.get("static_orbit_prob", cfg.static_orbit_prob))
                    new_mv_start = int(ov.get("mv_3dgs_start_step", cfg.mv_3dgs_start_step))
                    if (new_save, new_eval, new_keep, new_max_steps, round(new_so_prob, 4), new_mv_start) != (
                        cfg.save_every,
                        cfg.eval_every,
                        cfg.keep_last,
                        cfg.max_steps,
                        round(cfg.static_orbit_prob, 4),
                        cfg.mv_3dgs_start_step,
                    ):
                        if is_main:
                            print(
                                f"[world_train] step={done_steps} hot-reloaded runtime_overrides.json: "
                                f"save_every {cfg.save_every}->{new_save}, eval_every {cfg.eval_every}->{new_eval}, "
                                f"keep_last {cfg.keep_last}->{new_keep}, max_steps {cfg.max_steps}->{new_max_steps}, "
                                f"static_orbit_prob {cfg.static_orbit_prob:.2f}->{new_so_prob:.2f}, "
                                f"mv_3dgs_start_step {cfg.mv_3dgs_start_step}->{new_mv_start}",
                                flush=True,
                            )
                        cfg.save_every = max(10, new_save)
                        cfg.eval_every = max(10, new_eval)
                        cfg.keep_last = max(1, new_keep)
                        cfg.max_steps = max(done_steps + 10, new_max_steps)
                        cfg.static_orbit_prob = min(1.0, max(0.0, new_so_prob))
                        cfg.mv_3dgs_start_step = max(0, new_mv_start)
                    if int(ov.get("force_save_step", -1)) == done_steps:
                        force_save_now = True
                    if int(ov.get("force_eval_step", -1)) == done_steps:
                        force_eval_now = True
                except Exception as exc:
                    if is_main:
                        print(f"[world_train] runtime_overrides.json read skipped: {exc!r}", flush=True)
        if done_steps % cfg.log_every == 0:
            elapsed = time.time() - tick
            events.log(
                "train", done_steps,
                **{k: v / cfg.log_every for k, v in window.items()},
                lr_dense=scheduler.get_last_lr()[3], step_s=elapsed / cfg.log_every,
                mem_gb=torch.cuda.max_memory_allocated(device) / 2**30,
            )
            window, tick = {}, time.time()
        if done_steps % cfg.save_every == 0 or force_save_now or done_steps == cfg.max_steps:
            if is_main:
                save(run_dir, done_steps, world, optimizer, cfg)
            if world_size > 1:
                dist.barrier()
        if done_steps % cfg.eval_every == 0 or force_eval_now or done_steps == cfg.max_steps:
            if is_main:
                run_eval(done_steps)
            if world_size > 1:
                dist.barrier()


if __name__ == "__main__":
    main()
