"""Continuous camera-trajectory 4-step causal Memory generation (v19_sota / h3_v18_sota)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import ReleasePaths, ensure_runtime_paths, resolve_release_paths


def load_wbench_camera_module(wbench_root: str | Path | None = None):
    wb = Path(wbench_root or os.environ.get("SPATIALWM_WBENCH_ROOT", ""))
    if not str(wb) or not wb.is_dir():
        raise FileNotFoundError("Set SPATIALWM_WBENCH_ROOT or pass wbench_root to load the WBench camera module.")
    import sys

    if str(wb) not in sys.path:
        sys.path.insert(0, str(wb))
    from src.models.camera import spatialwm as cam_mod

    return cam_mod


def load_memory_generator(
    *,
    device: str | torch.device = "cuda:0",
    paths: ReleasePaths | None = None,
    wbench_backbone_root: str | Path | None = None,
) -> Dict[str, Any]:
    """Load unified Stage2+Memory 33B transformer + Stage0.5 24x VAE (merged BF16 transformer)."""
    rel = paths or resolve_release_paths()
    ensure_runtime_paths(backbone_root=wbench_backbone_root)

    backend = os.environ.setdefault("SPATIALWM_H3_ATTENTION", "cudnn").strip().lower()
    if backend not in {"flash", "cudnn"}:
        raise ValueError("SPATIALWM_H3_ATTENTION must be flash or cudnn")

    from diffusers import AutoencoderKLMiniMaxH3
    from spatialwm_backbone.backends.minimax_h3.artifacts import load_silence_latents
    from spatialwm_backbone.backends.minimax_h3.optional import load_transformer

    dev = torch.device(device)
    cfg = {
        "checkpoint_path": str(rel.backbone_dir),
        "torch_dtype": "bfloat16",
        "local_files_only": True,
        "attention_backend": "_native_cudnn" if backend == "cudnn" else "flash",
    }
    transformer = load_transformer(cfg, device=dev).transformer
    transformer.eval().requires_grad_(False)

    vae = AutoencoderKLMiniMaxH3.from_pretrained(
        str(rel.vae_dir),
        subfolder="vae" if (rel.vae_dir / "vae/config.json").is_file() else None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    vae.set_attention_backend("_native_cudnn")
    vae.eval().requires_grad_(False)

    silence_raw, _ = load_silence_latents(str(rel.silence_path), pixel_frames=158)
    silence_mem = silence_raw.to(dev).float().unsqueeze(0).permute(0, 1, 3, 2).reshape(1, -1, 32).contiguous()
    return {"transformer": transformer, "vae": vae, "silence_mem": silence_mem, "device": dev}


@torch.no_grad()
def generate_trajectory_video(
    generator_bundle: Dict[str, Any],
    *,
    prompt_embeds: torch.Tensor,
    text_token_tags: torch.Tensor,
    anchor_latents: torch.Tensor,
    c2w_px: np.ndarray | None = None,
    viewmats: torch.Tensor | np.ndarray | None = None,
    K: torch.Tensor | np.ndarray | None = None,
    video_length: int = 381,
    seed: int = 42,
    sp_size: int = 1,
) -> torch.Tensor | None:
    """Run 4-step causal Memory rollout (`Stage2MemoryForward`, video_shift=12.0, audio_shift=3.0, anchor=0.999)."""
    from spatialwm_backbone.backends.minimax_h3.camera import wan_fixed_intrinsics_like
    from spatialwm_backbone.backends.minimax_h3.distributed import broadcast_sp_tensor, get_sp_rank
    from spatialwm_backbone.backends.minimax_h3.full_length import full_length_geometry
    from spatialwm_backbone.backends.minimax_h3.layout import patchify_video
    from spatialwm_backbone.backends.minimax_h3.memory_stage2_rollout import Stage2MemoryForward
    from spatialwm_backbone.backends.minimax_h3.sgf_rollout import H3SGFInputs, h3_sgf_rollout
    from spatialwm_backbone.backends.minimax_h3.stream_decode import decoded_chunks
    from spatialwm_backbone.backends.minimax_h3.torch_flow import sample_shifted_timestep, scale_noise
    from spatialwm_backbone.backends.minimax_h3.torch_prope import _invert_se3

    dev = generator_bundle["device"]
    transformer = generator_bundle["transformer"]
    vae = generator_bundle["vae"]
    silence_mem = generator_bundle["silence_mem"]

    geometry = full_length_geometry(int(video_length))
    if viewmats is not None:
        views_t = torch.as_tensor(viewmats, dtype=torch.float32)
        poses_np = np.linalg.inv(views_t.numpy().astype(np.float64))
        k_in = np.asarray(K, dtype=np.float32) if K is not None else np.broadcast_to(
            np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
            (len(views_t), 3, 3),
        )
        fixed_K = wan_fixed_intrinsics_like(k_in).copy()
    else:
        assert c2w_px is not None
        c2w_sel = c2w_px if len(c2w_px) == len(geometry.camera_indices) else c2w_px[list(geometry.camera_indices)]
        poses_t = torch.from_numpy(c2w_sel).float()
        relative = _invert_se3(poses_t[:1]) @ poses_t
        relative[0] = torch.eye(4)
        views_t = _invert_se3(relative).contiguous()
        fixed_K = wan_fixed_intrinsics_like(
            np.broadcast_to(
                np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
                (len(geometry.camera_indices), 3, 3),
            )
        ).copy()
        poses_np = np.linalg.inv(views_t.numpy().astype(np.float64))

    if prompt_embeds.ndim == 2:
        prompt_embeds = prompt_embeds.unsqueeze(0)
    if anchor_latents.ndim == 4:
        anchor_latents = anchor_latents.unsqueeze(0)

    sp_enabled = int(sp_size) > 1
    rng = torch.Generator(device=dev).manual_seed(int(seed))

    def _rand_like(t: torch.Tensor) -> torch.Tensor:
        out = torch.randn(t.shape, device=dev, dtype=torch.float32, generator=rng)
        if sp_enabled:
            broadcast_sp_tensor(out)
        return out

    anchor_noisy = scale_noise(anchor_latents.to(dev).float(), _rand_like(anchor_latents), 0.999)
    audio_t = sample_shifted_timestep(1, 3.0, dev, torch.float32, generator=rng).reshape(())
    if sp_enabled:
        broadcast_sp_tensor(audio_t)
    audio = scale_noise(silence_mem, _rand_like(silence_mem), audio_t)

    mf = Stage2MemoryForward(poses_np, fixed_K, enabled=True)
    views = torch.cat((views_t.unsqueeze(0).to(dev)[:, :1], views_t.unsqueeze(0).to(dev)), 1)
    intrinsics = torch.cat((torch.from_numpy(fixed_K).unsqueeze(0).to(dev)[:, :1], torch.from_numpy(fixed_K).unsqueeze(0).to(dev)), 1)

    inputs = H3SGFInputs(
        prompt_embeds.to(dev).bfloat16(),
        text_token_tags.to(dev),
        patchify_video(anchor_noisy),
        audio,
        audio_t,
        views,
        intrinsics,
        48,
        84,
        0.999,
        sp_enabled,
    )
    noise = _rand_like(torch.empty((1, 24, geometry.rollout_latents, 48, 84), device=dev, dtype=torch.float32))
    rollout = h3_sgf_rollout(
        student=transformer,
        inputs=inputs,
        noise=noise,
        exit_index=3,
        generator=rng,
        video_shift=12.0,
        inference_full_length=True,
        output_device="cpu",
        inference_forward=mf,
    )
    if sp_enabled and get_sp_rank() != 0:
        return None
    lat = rollout.cache_target[:, :, : geometry.decode_latents].float().cpu().contiguous()

    pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    vae.to(dev)
    frames = []
    try:
        for chunk in decoded_chunks(vae, lat, device=dev):
            for dec in chunk[0].unbind(1):
                if len(frames) < video_length:
                    fr = (dec.float() * pixel_std + pixel_mean).clamp(0, 1)
                    frames.append(fr.mul(255).round().byte().permute(1, 2, 0).cpu())
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    return torch.stack(frames[:video_length], dim=0)


@torch.no_grad()
def generate_video(
    generator_bundle: Dict[str, Any],
    *,
    mode: str = "normal",
    prompt_embeds: torch.Tensor,
    text_token_tags: torch.Tensor,
    anchor_latents: torch.Tensor | None = None,
    c2w_px: np.ndarray | None = None,
    camera_c2w: torch.Tensor | np.ndarray | None = None,
    camera_K: torch.Tensor | np.ndarray | None = None,
    anchor_rgb: np.ndarray | None = None,
    depth_m: np.ndarray | None = None,
    protect_mask: np.ndarray | None = None,
    subject_box: tuple[int, int, int, int] | None = None,
    reference_latents: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    geometry_meta: dict[str, Any] | None = None,
    video_length: int = 158,
    seed: int = 42,
    use_source_intrinsics: bool | None = None,
    sp_size: int = 1,
    foreground_case: str = "",
    endpoint_return_blend: int = 6,
) -> Dict[str, Any]:
    """Unified request-scoped SpatialWM video generator (`mode='normal'` or `mode='freeze'`).

    Both modes share the exact same frozen `H3-33B` transformer,
    `asset-repair-v1` 24x VAE, silence latents, and `imago_understanding_final_merged.pt`
    conditioning. `freeze` mode scopes `ObservedSurfaceReadout` and visible-surface
    reprojection strictly to the current request without mutating any shared model weights.
    """
    from .bullet_time import (
        align_endpoint_return,
        apply_foreground_ray_stabilization,
        apply_visible_surface_finish,
        build_bullet_time_condition,
        resolve_physical_shift_poses,
        run_bullet_time_rollout,
        visible_surface_enabled,
    )

    if mode not in ("normal", "freeze"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'normal' or 'freeze'")

    if mode == "normal":
        if c2w_px is not None:
            assert anchor_latents is not None
            frames_t = generate_trajectory_video(
                generator_bundle,
                prompt_embeds=prompt_embeds,
                text_token_tags=text_token_tags,
                anchor_latents=anchor_latents,
                c2w_px=c2w_px,
                video_length=video_length,
                seed=seed,
            )
            frames_np = frames_t.numpy()
            trace = []
        else:
            assert anchor_latents is not None and camera_c2w is not None and camera_K is not None
            frames_np, trace = run_bullet_time_rollout(
                generator_bundle,
                prompt_embeds=prompt_embeds,
                text_token_tags=text_token_tags,
                anchor_latents=anchor_latents,
                camera_c2w=torch.as_tensor(camera_c2w, dtype=torch.float32),
                camera_K=torch.as_tensor(camera_K, dtype=torch.float32),
                mode="stock",
                seed=seed,
                use_source_intrinsics=bool(use_source_intrinsics) if use_source_intrinsics is not None else False,
                sp_size=sp_size,
            )
        return {
            "mode": "normal",
            "frames": frames_np,
            "raw_frames": frames_np,
            "memory_trace": trace,
            "surface_finish": {"method": "off"},
        }

    # mode == "freeze"
    if reference_latents is None or gate is None or anchor_latents is None:
        assert anchor_rgb is not None and depth_m is not None and camera_K is not None and camera_c2w is not None
        k0 = np.asarray(camera_K[0] if np.asarray(camera_K).ndim == 3 else camera_K, dtype=np.float64)
        cond = build_bullet_time_condition(
            anchor_rgb,
            depth_m,
            k0,
            np.asarray(camera_c2w, dtype=np.float64),
            generator_bundle["vae"],
            device=generator_bundle["device"],
            subject_box=subject_box,
        )
        anchor_latents = cond.anchor_latents
        reference_latents = cond.reference_latents
        gate = cond.gate
        camera_c2w = cond.camera_c2w
        camera_K = cond.camera_K

    assert camera_c2w is not None and camera_K is not None
    raw_frames, trace = run_bullet_time_rollout(
        generator_bundle,
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        anchor_latents=anchor_latents,
        camera_c2w=torch.as_tensor(camera_c2w, dtype=torch.float32),
        camera_K=torch.as_tensor(camera_K, dtype=torch.float32),
        reference_latents=reference_latents,
        gate=gate,
        mode="freeze-observed",
        seed=seed,
        use_source_intrinsics=True if use_source_intrinsics is None else bool(use_source_intrinsics),
        sp_size=sp_size,
    )
    if raw_frames is None:
        return {"mode": "freeze", "frames": None, "raw_frames": None, "memory_trace": trace, "surface_finish": {"method": "rank_nonzero"}}

    if not visible_surface_enabled():
        return {
            "mode": "freeze",
            "frames": raw_frames,
            "raw_frames": raw_frames,
            "memory_trace": trace,
            "surface_finish": {"method": "off"},
        }

    assert anchor_rgb is not None and depth_m is not None
    k_np = np.asarray(camera_K, dtype=np.float64)
    k0 = k_np[0] if k_np.ndim == 3 else k_np
    poses_np = resolve_physical_shift_poses(np.asarray(camera_c2w, dtype=np.float64), k0, k_np, geometry_meta)
    final_frames, surf_stats = apply_visible_surface_finish(
        raw_frames,
        anchor_rgb,
        depth_m,
        k0,
        poses_np,
        protect_mask=protect_mask,
        subject_box=subject_box if protect_mask is None else None,
    )
    if foreground_case == "v37_kneeboard" and protect_mask is None:
        final_frames = apply_foreground_ray_stabilization(
            final_frames, anchor_rgb, depth_m, k0, poses_np, case_name=foreground_case, subject_box=subject_box
        )
        surf_stats["foreground_stabilized"] = True
    if endpoint_return_blend > 0:
        final_frames = align_endpoint_return(final_frames, anchor_rgb, blend_frames=endpoint_return_blend)
    return {
        "mode": "freeze",
        "frames": final_frames,
        "raw_frames": raw_frames,
        "memory_trace": trace,
        "surface_finish": surf_stats,
    }
