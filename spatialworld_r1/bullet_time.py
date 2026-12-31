"""Bullet-Time Generation (`ObservedSurfaceReadout` + `visible_surface_reprojection`) on unified Stage2+Memory 33B.

Zero additional LoRAs or learned heads: uses the shared frozen `H3-33B`
backbone, `AutoencoderKLMiniMaxH3` 24x VAE, and Layer-50 conditioning from `imago_understanding_final_merged.pt`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .config import ReleasePaths, ensure_runtime_paths, resolve_release_paths

_PIXEL_INDICES_47 = tuple(
    base + offset
    for base in range(0, 158, 17)
    for offset in (0, 1, 5, 9, 13)
    if base + offset < 158
)


def _load_surface_lib() -> ctypes.CDLL:
    csrc = Path(__file__).resolve().parent / "csrc/surface_mesh.cpp"
    cache_dir = Path(os.environ.get("SPATIALWORLD_R1_CACHE_DIR", str(Path.home() / ".cache/spatialworld_r1")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(csrc.read_bytes()).hexdigest()[:12]
    so_path = cache_dir / f"surface-mesh-{tag}.so"
    if not so_path.is_file():
        with TemporaryDirectory(dir=cache_dir) as td:
            built = Path(td) / so_path.name
            subprocess.run(["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(csrc), "-o", str(built)], check=True)
            built.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.raster.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 6
    lib.raster_depth.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
    return lib


class TriangleSurfaceRenderer:
    """Z-buffered textured mesh rasterizer that disconnects foreground depth jumps."""

    def __init__(self, image_u8: np.ndarray, depth_f32: np.ndarray, K_px: np.ndarray) -> None:
        self.lib = _load_surface_lib()
        self.im = np.ascontiguousarray(image_u8, dtype=np.uint8)
        self.z = np.ascontiguousarray(depth_f32, dtype=np.float32)
        self.K = np.ascontiguousarray(K_px, dtype=np.float64)

    def project(self, pose_4x4: np.ndarray, with_depth: bool = False):
        h, w = self.z.shape
        if np.array_equal(pose_4x4, np.eye(4)):
            res = (self.im.copy(), (self.z > 0).astype(np.uint8))
            return (*res, self.z.copy()) if with_depth else res
        rgb = np.zeros_like(self.im)
        mask = np.zeros((h, w), dtype=np.uint8)
        pose = np.ascontiguousarray(pose_4x4, dtype=np.float64)
        args = [v.ctypes.data for v in (self.im, self.z, self.K, pose, rgb, mask)]
        if with_depth:
            depth = np.empty_like(self.z)
            self.lib.raster_depth(w, h, *args, depth.ctypes.data)
            return rgb, mask, depth
        self.lib.raster(w, h, *args)
        return rgb, mask


def visibility_from_confidence(confidence: torch.Tensor) -> torch.Tensor:
    """Convert `(T, 1008, 4)` patch coverage into interior latent gate `(1, 1, T, 48, 84)`."""
    t, rows, slots = confidence.shape
    assert rows == 1008 and slots == 4, f"Expected (T, 1008, 4), got {confidence.shape}"
    c = confidence.reshape(t, 24, 42, 2, 2).permute(0, 1, 3, 2, 4).reshape(t, 1, 48, 84)
    interior = -F.max_pool2d(-c, 3, stride=1, padding=1)
    return (c * interior).transpose(0, 1).unsqueeze(0).contiguous()


def composite_visible_surface(
    generated: np.ndarray,
    projected: np.ndarray,
    support: np.ndarray,
    *,
    feather_px: float,
) -> np.ndarray:
    """Blend aligned uint8 RGB frames using inward distance-transform feathering on `support`."""
    if generated.ndim != 3 or generated.shape[2] != 3 or generated.shape != projected.shape:
        raise ValueError("Both frames must have the same H x W x 3 shape")
    valid = support != 0
    if valid.all():
        return projected.copy()
    try:
        import cv2

        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        w = np.clip((dist - 0.5) / float(feather_px), 0.0, 1.0).astype(np.float32, copy=False)
        return cv2.blendLinear(projected, generated, w, 1.0 - w)
    except ImportError:
        dist = distance_transform_edt(valid)
        w = np.clip((dist - 0.5) / float(feather_px), 0.0, 1.0).astype(np.float32)[..., None]
        return np.rint(w * projected + (1.0 - w) * generated).astype(np.uint8)


class ObservedSurfaceReadout:
    """Anchor reliable, source-observed x0 cells during each 4-step SGF denoising chunk."""

    strengths = (0.8, 0.95, 0.98, 1.0)

    def __init__(self, memory: Any, reference: torch.Tensor, coverage: torch.Tensor) -> None:
        self.memory = memory
        self.reference = reference
        interior = -F.max_pool3d(-coverage, (1, 3, 3), stride=1, padding=(0, 1, 1))
        self.gate = ((interior - 0.5) / 0.45).clamp(0.0, 1.0)
        self.step = 0

    def __call__(self, *args: Any, chunk_index: int, cache: Any, commit_cache: bool = False) -> torch.Tensor:
        clean = self.memory(*args, chunk_index=chunk_index, cache=cache, commit_cache=commit_cache)
        if commit_cache:
            if self.step != len(self.strengths):
                raise RuntimeError("Expected 4 clean predictions before cache commit")
            self.step = 0
            return clean
        strength = self.strengths[self.step]
        self.step += 1
        start = chunk_index * 5
        n = min(int(clean.shape[2]), int(self.reference.shape[2]) - start)
        if n <= 0:
            return clean
        ref_slice = self.reference[:, :, start : start + n].float()
        vis_slice = self.gate[:, :, start : start + n].float()
        live = torch.lerp(clean[:, :, :n].float(), ref_slice, vis_slice * strength)
        return torch.cat((live, clean[:, :, n:].float()), dim=2) if n < clean.shape[2] else live


@dataclass
class BulletTimeCondition:
    anchor_latents: torch.Tensor   # (24, 1, 48, 84)
    reference_latents: torch.Tensor  # (1, 24, 47, 48, 84)
    gate: torch.Tensor             # (1, 1, 47, 48, 84)
    camera_c2w: torch.Tensor       # (158, 4, 4)
    camera_K: torch.Tensor         # (158, 3, 3)
    warped_rgb: np.ndarray         # (158, H, W, 3) uint8
    seen_masks: np.ndarray         # (158, H, W) uint8


@torch.no_grad()
def build_bullet_time_condition(
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
    vae: Any,
    *,
    device: str | torch.device = "cuda:0",
    subject_box: tuple[int, int, int, int] | None = None,
    edt_mode: str = "eroded",
) -> BulletTimeCondition:
    """Reproject `anchor_rgb` + `depth_m` along `poses_c2w` (158,4,4) and encode VAE conditioning."""
    ensure_runtime_paths()
    from spatialworld_r1_backbone.backends.minimax_h3.official_codec import H3_VIDEO_VAE_SEED, OfficialH3Codec

    h, w = anchor_rgb.shape[:2]
    assert (h, w) == (768, 1344), f"Expected 768x1344 anchor, got {(h, w)}"
    valid = (depth_m > 0) & np.isfinite(depth_m)
    fill_far = float(np.percentile(depth_m[valid], 99)) if valid.any() else 10.0
    if subject_box is not None and valid.any():
        l, t, r, b = subject_box
        patch = depth_m[t:b, l:r]
        good = patch[(patch > 0) & np.isfinite(patch)]
        if good.size > 0:
            fill_far = max(float(np.median(good)) * 12.0, fill_far)
    z_clean = np.where(valid, depth_m, fill_far).astype(np.float32)
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    renderer = TriangleSurfaceRenderer(anchor_rgb, z_clean, K_px)

    n_frames = len(poses_c2w)
    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    seen_all = np.empty((n_frames, h, w), dtype=np.uint8)
    gates = np.empty((n_frames, 48, 84), dtype=np.float32)
    for i, pose in enumerate(poses_c2w):
        rgb_w, seen = renderer.project(pose)
        seen_all[i] = seen
        missing = ~seen.astype(bool)
        if missing.any():
            if edt_mode == "eroded":
                import cv2

                bg_seed = cv2.erode(seen.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
                seed_missing = ~bg_seed if bg_seed.any() else missing
            elif edt_mode == "direct":
                seed_missing = missing
            else:
                raise ValueError(f"Unsupported edt_mode={edt_mode!r}; expected 'eroded' or 'direct'")
            yy, xx = distance_transform_edt(seed_missing, return_distances=False, return_indices=True)
            rgb_w[missing] = rgb_w[yy[missing], xx[missing]]
        frames[i] = rgb_w
        gates[i] = seen.reshape(48, 16, 84, 16).mean((1, 3))

    cov = torch.from_numpy(gates[list(_PIXEL_INDICES_47)].reshape(47, 24, 2, 42, 2).transpose(0, 1, 3, 2, 4).copy().reshape(47, 1008, 4))
    cov[0] = 0

    codec = OfficialH3Codec.__new__(OfficialH3Codec)
    codec.video_vae = vae
    dev = torch.device(device)
    vae.to(dev)
    try:
        px0 = torch.from_numpy(frames[:1]).permute(3, 0, 1, 2)[None].contiguous().to(dev)
        px_all = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].contiguous().to(dev)
        anc_lat = codec._video_latents(px0, seed=H3_VIDEO_VAE_SEED)[0].cpu()
        ref_lat = codec._video_latents(px_all, seed=H3_VIDEO_VAE_SEED).cpu()
    finally:
        vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return BulletTimeCondition(
        anchor_latents=anc_lat,
        reference_latents=ref_lat,
        gate=visibility_from_confidence(cov),
        camera_c2w=torch.from_numpy(np.asarray(poses_c2w, dtype=np.float32)),
        camera_K=torch.from_numpy(np.broadcast_to(K_norm.astype(np.float32), (n_frames, 3, 3)).copy()),
        warped_rgb=frames,
        seen_masks=seen_all,
    )


@torch.no_grad()
def build_multiview_bullet_time_condition(
    views_rgb: list[np.ndarray],
    views_depth: list[np.ndarray],
    views_pose_world: np.ndarray,
    K_norm: np.ndarray,
    path_world: np.ndarray,
    vae: Any,
    *,
    device: str | torch.device = "cuda:0",
) -> BulletTimeCondition:
    """Multi-view frozen RGB-D reference prep (`ops/v34_sim/reference.py` / `die360` showcase)."""
    ensure_runtime_paths()
    from spatialworld_r1_backbone.backends.minimax_h3.official_codec import H3_VIDEO_VAE_SEED, OfficialH3Codec

    n_views = len(views_rgb)
    assert n_views == len(views_depth) == len(views_pose_world) and n_views >= 1
    h, w = views_rgb[0].shape[:2]
    assert (h, w) == (768, 1344), f"Expected 768x1344 view0, got {(h, w)}"
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    refs = [TriangleSurfaceRenderer(rgb, np.where((d > 0) & np.isfinite(d), d, 0.0).astype(np.float32), K_px) for rgb, d in zip(views_rgb, views_depth)]
    w2ref = np.linalg.inv(views_pose_world)
    centers = np.asarray(views_pose_world)[:, :3, 3]

    n_frames = len(path_world)
    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    seen_all = np.empty((n_frames, h, w), dtype=np.uint8)
    gates = np.empty((n_frames, 48, 84), dtype=np.float32)

    for i, pose in enumerate(path_world):
        if i in (0, n_frames - 1):
            rgb = refs[0].im.copy()
            mask = refs[0].z > 0
        elif n_views == 1:
            rgb, seen_u8 = refs[0].project(w2ref[0] @ pose)
            mask = seen_u8.astype(bool)
        else:
            distances = np.linalg.norm(centers - pose[:3, 3], axis=1)
            ids = np.argsort(distances)[:3]
            layers = [refs[j].project(w2ref[j] @ pose, with_depth=True) for j in ids]
            depth = np.stack([np.where(v[1], v[2], np.inf) for v in layers])
            front = depth.min(axis=0)
            mask = np.isfinite(front)
            valid = (depth <= front + 0.018) & np.isfinite(depth)
            weights = valid * np.exp(-0.85 * (distances[ids] - distances[ids].min())[:, None, None])
            rgb = np.uint8(np.clip(sum(wt[..., None] * v[0] for wt, v in zip(weights, layers)) / weights.sum(0).clip(1e-8)[..., None], 0, 255))
        seen_all[i] = mask.astype(np.uint8)
        if not mask.all() and mask.any():
            miss = ~mask
            yy, xx = distance_transform_edt(miss, return_distances=False, return_indices=True)
            rgb[miss] = rgb[yy[miss], xx[miss]]
        frames[i] = rgb
        gates[i] = mask.reshape(48, 16, 84, 16).mean((1, 3))

    cov = torch.from_numpy(gates[list(_PIXEL_INDICES_47)].reshape(47, 24, 2, 42, 2).transpose(0, 1, 3, 2, 4).copy().reshape(47, 1008, 4))
    cov[0] = 0

    codec = OfficialH3Codec.__new__(OfficialH3Codec)
    codec.video_vae = vae
    dev = torch.device(device)
    vae.to(dev)
    try:
        px0 = torch.from_numpy(frames[:1]).permute(3, 0, 1, 2)[None].contiguous().to(dev)
        px_all = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].contiguous().to(dev)
        anc_lat = codec._video_latents(px0, seed=H3_VIDEO_VAE_SEED)[0].cpu()
        ref_lat = codec._video_latents(px_all, seed=H3_VIDEO_VAE_SEED).cpu()
    finally:
        vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rel = np.linalg.inv(path_world[0]) @ path_world
    rel[[0, -1]] = np.eye(4)
    return BulletTimeCondition(
        anchor_latents=anc_lat,
        reference_latents=ref_lat,
        gate=visibility_from_confidence(cov),
        camera_c2w=torch.from_numpy(rel.astype(np.float32)),
        camera_K=torch.from_numpy(np.broadcast_to(K_norm.astype(np.float32), (n_frames, 3, 3)).copy()),
        warped_rgb=frames,
        seen_masks=seen_all,
    )


def visible_surface_enabled() -> bool:
    """Resolve `BULLET_VISIBLE_SURFACE` contract (`'1'` default, `'0'` disables RGB post-processing)."""
    val = os.environ.get("BULLET_VISIBLE_SURFACE", "1")
    if val not in ("0", "1"):
        raise ValueError(f"BULLET_VISIBLE_SURFACE must be '0' or '1', got {val!r}")
    return val == "1"


def resolve_physical_shift_poses(
    poses_c2w: np.ndarray,
    anchor_K: np.ndarray,
    camera_K: np.ndarray,
    geometry_meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Restore physical translation scale when `physical_shift_m` rectified poses used fixed intrinsics."""
    poses = np.asarray(poses_c2w, dtype=np.float64).copy()
    if geometry_meta and "physical_shift_m" in geometry_meta:
        k_cam = np.asarray(camera_K, dtype=np.float64)
        k_anc = np.asarray(anchor_K, dtype=np.float64)
        scale = (k_cam[:, 0, 0] if k_cam.ndim == 3 else k_cam[0, 0]) / float(k_anc[0, 0])
        poses[:, 0, 3] *= scale
    return poses


@torch.no_grad()
def run_bullet_time_rollout(
    generator_bundle: dict[str, Any],
    *,
    prompt_embeds: torch.Tensor,
    text_token_tags: torch.Tensor,
    anchor_latents: torch.Tensor,
    camera_c2w: torch.Tensor,
    camera_K: torch.Tensor,
    reference_latents: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    mode: str = "freeze-observed",
    seed: int = 42,
    use_source_intrinsics: bool = True,
    sp_size: int = 1,
) -> tuple[np.ndarray | None, list[Any]]:
    """Run 4-step Stage2+Memory rollout in `stock` or `freeze-observed` bullet-time mode."""
    ensure_runtime_paths()
    import torch.distributed as dist
    from spatialworld_r1_backbone.backends.minimax_h3.camera import wan_fixed_intrinsics_like
    from spatialworld_r1_backbone.backends.minimax_h3.distributed import broadcast_sp_tensor
    from spatialworld_r1_backbone.backends.minimax_h3.full_length import full_length_geometry
    from spatialworld_r1_backbone.backends.minimax_h3.layout import patchify_video
    from spatialworld_r1_backbone.backends.minimax_h3.memory_stage2_rollout import Stage2MemoryForward
    from spatialworld_r1_backbone.backends.minimax_h3.sgf_rollout import H3SGFInputs, h3_sgf_rollout
    from spatialworld_r1_backbone.backends.minimax_h3.stream_decode import decoded_chunks
    from spatialworld_r1_backbone.backends.minimax_h3.torch_flow import sample_shifted_timestep, scale_noise
    from spatialworld_r1_wm.backends.minimax_h3.artifacts import align_h3_camera

    dev = generator_bundle["device"]
    transformer = generator_bundle["transformer"]
    vae = generator_bundle.get("vae")
    silence_mem = generator_bundle["silence_mem"]
    sp_enabled = int(sp_size) > 1
    rank = dist.get_rank() if (sp_enabled and dist.is_initialized()) else 0

    g = full_length_geometry(158)
    views, K = align_h3_camera({"camera_c2w": camera_c2w, "camera_K": camera_K})
    if not use_source_intrinsics:
        K = torch.from_numpy(wan_fixed_intrinsics_like(K.numpy()).copy())
    views = torch.cat((views, views[-1:].expand(g.tail_camera_rows, -1, -1)))
    K = torch.cat((K, K[-1:].expand(g.tail_camera_rows, -1, -1)))
    memory = Stage2MemoryForward(np.linalg.inv(views.numpy().astype(np.float64)), K.numpy())
    views_in = torch.cat((views[:1], views))[None].to(dev)
    K_in = torch.cat((K[:1], K))[None].to(dev)

    rng = torch.Generator(device=dev).manual_seed(int(seed))

    def _randn(shape):
        t = torch.randn(shape, device=dev, dtype=torch.float32, generator=rng)
        if sp_enabled:
            broadcast_sp_tensor(t)
        return t

    a = anchor_latents.reshape(1, 24, 1, 48, 84).to(dev).float()
    anchor = scale_noise(a, _randn(a.shape), 0.999)
    audio_t = sample_shifted_timestep(1, 3.0, dev, torch.float32, generator=rng).reshape(())
    if sp_enabled:
        broadcast_sp_tensor(audio_t)
    audio = scale_noise(silence_mem, _randn(silence_mem.shape), audio_t)
    if prompt_embeds.ndim == 2:
        prompt_embeds = prompt_embeds.unsqueeze(0)

    inputs = H3SGFInputs(
        prompt_embeds.to(dev).bfloat16(),
        text_token_tags.flatten().to(dev),
        patchify_video(anchor),
        audio,
        audio_t,
        views_in,
        K_in,
        48,
        84,
        0.999,
        sp_enabled,
    )
    if mode == "stock":
        forward = memory
    elif mode == "freeze-observed":
        assert reference_latents is not None and gate is not None
        forward = ObservedSurfaceReadout(memory, reference_latents.to(dev), gate.to(dev))
    else:
        raise ValueError(f"Unsupported bullet-time mode={mode!r}; expected 'stock' or 'freeze-observed'")

    noise = _randn((1, 24, g.rollout_latents, 48, 84))
    z = h3_sgf_rollout(
        student=transformer,
        inputs=inputs,
        noise=noise,
        exit_index=3,
        generator=rng,
        video_shift=12.0,
        inference_full_length=True,
        output_device="cpu",
        inference_forward=forward,
    ).cache_target[:, :, : g.decode_latents].float().cpu().contiguous()
    trace = list(getattr(memory, "records", []))

    del inputs, noise, anchor, audio, views_in, K_in, forward, memory
    torch.cuda.empty_cache()
    if sp_enabled and dist.is_initialized():
        dist.barrier()

    if rank != 0 or vae is None:
        return None, trace

    pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    offloaded = False
    try:
        vae.to(dev)
    except torch.OutOfMemoryError:
        transformer.to("cpu")
        torch.cuda.empty_cache()
        vae.to(dev)
        offloaded = True
    frames = []
    try:
        for chunk in decoded_chunks(vae, z, device=dev):
            for dec in chunk[0].unbind(1):
                if len(frames) < 158:
                    fr = (dec.float() * pixel_std + pixel_mean).clamp(0, 1)
                    frames.append(fr.mul(255).round().byte().permute(1, 2, 0).numpy())
    finally:
        vae.to("cpu")
        if offloaded:
            transformer.to(dev)
        torch.cuda.empty_cache()
    return np.stack(frames[:158], axis=0), trace


def apply_visible_surface_finish(
    generated_frames: np.ndarray,
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
    *,
    protect_mask: np.ndarray | None = None,
    subject_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reproject static visible surfaces from `anchor_rgb` onto `generated_frames`, protecting subject regions."""
    h, w = anchor_rgb.shape[:2]
    if depth_m.shape != (h, w) or not np.isfinite(poses_c2w).all() or poses_c2w.shape != (len(generated_frames), 4, 4):
        raise ValueError(
            f"Invalid source depth/poses shape: anchor={(h, w)}, depth={depth_m.shape}, poses={poses_c2w.shape}, frames={len(generated_frames)}"
        )
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, 0.0).astype(np.float32)
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    renderer = TriangleSurfaceRenderer(anchor_rgb, z, K_px)

    protected = None
    mask_source = "all visible surfaces"
    if protect_mask is not None:
        prot = np.where(protect_mask > 0, 255, 0).astype(np.uint8)
        protected = TriangleSurfaceRenderer(np.repeat(prot[:, :, None], 3, axis=2), z, K_px)
        mask_source = "protect.png"
    elif subject_box is not None:
        l, t, r, b = subject_box
        prot = np.zeros((h, w), dtype=np.uint8)
        prot[t:b, l:r] = 255
        protected = TriangleSurfaceRenderer(np.repeat(prot[:, :, None], 3, axis=2), z, K_px)
        mask_source = "subject_box"

    feather = 6.0 * w / 1344.0
    out = np.empty_like(generated_frames)
    coverage = []
    for i, pose in enumerate(poses_c2w):
        proj, seen = renderer.project(pose)
        support = seen != 0
        if protected is not None:
            pm, _ = protected.project(pose)
            support &= pm[..., 0] < 32
        coverage.append(float(support.mean()))
        out[i] = composite_visible_surface(generated_frames[i], proj, support, feather_px=feather)

    stats = {
        "method": "visible_surface_reprojection",
        "protection": mask_source,
        "frames": len(poses_c2w),
        "feather_px": feather,
        "min_support": float(min(coverage)),
        "mean_support": float(np.mean(coverage)),
    }
    return out, stats


def _smoothstep(v: np.ndarray) -> np.ndarray:
    t = np.clip(v, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_kneeboard_foreground_layer(
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[slice, slice]]:
    """Exact smooth foreground depth + feathered alpha from `v37_actions/stabilize_board.py`.

    Prevents hard MoGe depth cliffs on thin board edges/forearms from tearing or duplicating the board/handle.
    """
    import cv2

    outline = np.array(
        [
            (691, 449), (692, 253), (710, 144), (736, 102), (760, 114), (767, 179),
            (804, 163), (866, 156), (908, 181), (944, 185), (968, 208), (1020, 227),
            (1036, 261), (1035, 302), (1008, 324), (995, 424), (963, 439), (922, 437),
            (879, 408), (854, 395), (831, 368), (814, 325), (769, 340), (748, 353), (730, 449),
        ],
        dtype=np.int32,
    )
    roi = np.s_[32:532, 590:1140]
    shape = depth_m.shape
    polygon = cv2.fillPoly(np.zeros(shape, dtype=np.uint8), [outline], 1)
    board_pts = np.array(
        [(741, 166), (737, 194), (731, 222), (729, 251), (724, 287), (720, 317), (716, 352), (712, 382), (708, 411)],
        dtype=int,
    )
    xy = board_pts.astype(np.float64)
    inv_z = np.array([1.0 / np.median(depth_m[y - 3 : y + 4, x - 3 : x + 4]) for x, y in board_pts])
    slope, intercept = np.polyfit(xy[:, 1], inv_z, 1)
    yy, xx = np.indices(shape, dtype=np.float32)
    board_x = 742.0 - 0.132 * (yy - 166.0)
    binding_depth = float(np.median(depth_m[216:252, 777:818]))
    binding_mix = _smoothstep((xx - board_x - 12.0) / 60.0)
    torso_mix = _smoothstep((xx - board_x - 86.0) / 92.0)
    torso_pts = [(900, 221), (945, 270), (969, 286), (965, 367), (870, 357)]
    torso_depth = float(np.median([np.median(depth_m[y - 3 : y + 4, x - 3 : x + 4]) for x, y in torso_pts]))
    board_zinv = slope * np.clip(yy, 115.0, 445.0) + intercept
    inverse = (1.0 - binding_mix) * board_zinv + binding_mix / binding_depth
    inverse = (1.0 - torso_mix) * inverse + torso_mix / torso_depth
    dist = cv2.distanceTransform(1 - polygon, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha = np.clip((47.0 - dist) / 33.0, 0.0, 1.0).astype(np.float32)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    return anchor_rgb, (1.0 / inverse).astype(np.float32), alpha, roi


def apply_foreground_ray_stabilization(
    frames: np.ndarray,
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
    *,
    case_name: str = "",
    subject_box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """5-iteration inverse ray-depth intersection over smooth foreground depth (`stabilize_board.py` mechanism).

    Eliminates depth-tear ghosting on thin foreground structures (boards, limbs, handles) where
    triangle-mesh discontinuity culling leaves cracks next to sharp silhouettes.
    """
    import cv2

    h, w = anchor_rgb.shape[:2]
    K_px = (K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]).astype(np.float32)

    if case_name == "v37_kneeboard":
        anc, fg_depth, alpha, roi = build_kneeboard_foreground_layer(anchor_rgb, depth_m)
    elif subject_box is not None:
        # General smooth-foreground ray-warp over subject_box when thin limbs tear in mesh projection
        l, t, r, b = subject_box
        pad = 24
        y0, y1 = max(0, t - pad), min(h, b + pad)
        x0, x1 = max(0, l - pad), min(w, r + pad)
        roi = np.s_[y0:y1, x0:x1]
        valid = (depth_m > 0) & np.isfinite(depth_m)
        z_fill = np.where(valid, depth_m, float(np.percentile(depth_m[valid], 99)) if valid.any() else 10.0).astype(np.float32)
        # Smooth foreground depth inside box so thin extremities (legs/ears/arms) stay continuous
        patch = z_fill[t:b, l:r]
        fg_thresh = float(np.percentile(patch, 55))
        fg_mask = ((z_fill <= fg_thresh * 1.15) & (np.indices((h, w))[0] >= t - 12) & (np.indices((h, w))[0] <= b + 12) & (np.indices((h, w))[1] >= l - 12) & (np.indices((h, w))[1] <= r + 12)).astype(np.uint8)
        if not fg_mask.any():
            return frames
        inv_z = cv2.GaussianBlur((1.0 / np.clip(z_fill, 0.2, 100.0)).astype(np.float32), (0, 0), sigmaX=7.0, sigmaY=7.0)
        fg_depth = (1.0 / np.clip(inv_z, 1e-3, 5.0)).astype(np.float32)
        dist = cv2.distanceTransform(1 - fg_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        alpha = np.clip((18.0 - dist) / 14.0, 0.0, 1.0).astype(np.float32)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        anc = anchor_rgb
    else:
        return frames

    y_grid, x_grid = np.mgrid[roi].astype(np.float32)
    out = frames.copy()
    for i, pose in enumerate(poses_c2w):
        if np.array_equal(pose, np.eye(4)):
            continue
        rays = np.stack(
            [(x_grid - K_px[0, 2]) / K_px[0, 0], (y_grid - K_px[1, 2]) / K_px[1, 1], np.ones_like(x_grid)],
            axis=-1,
        ) @ pose[:3, :3].T
        center = pose[:3, 3]
        sx, sy = x_grid, y_grid
        for _ in range(5):
            z = cv2.remap(fg_depth, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pt = rays * ((z - center[2]) / rays[:, :, 2])[:, :, None] + center
            sx = (K_px[0, 0] * pt[:, :, 0] / pt[:, :, 2] + K_px[0, 2]).astype(np.float32)
            sy = (K_px[1, 1] * pt[:, :, 1] / pt[:, :, 2] + K_px[1, 2]).astype(np.float32)
        photo = cv2.remap(anc, sx, sy, cv2.INTER_CUBIC)
        weight = cv2.remap(alpha, sx, sy, cv2.INTER_LINEAR)[:, :, None]
        out[i][roi] = np.rint(weight * photo + (1.0 - weight) * out[i][roi]).clip(0, 255).astype(np.uint8)
    return out


def align_endpoint_return(frames: np.ndarray, anchor_rgb: np.ndarray, blend_frames: int = 6) -> np.ndarray:
    """Smoothly lock endpoints (`0` and `-1`) back to `anchor_rgb` (`v39_rail/stabilize.py`)."""
    out = frames.copy()
    n = len(out)
    for j in range(n):
        e = min(j, n - 1 - j)
        if e < blend_frames:
            u = float(e) / float(blend_frames)
            w = u * u * (3.0 - 2.0 * u)
            out[j] = np.rint(w * out[j].astype(np.float32) + (1.0 - w) * anchor_rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return out
