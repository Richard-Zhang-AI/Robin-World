"""Sparse observation queries: H3 renders only the queried instants.

A query is a tuple of *slots*; each slot is one 1008-row VisualVAE latent with
its own RoPE time and camera, and the packed document becomes::

    [Qwen | anchor I0 | audio | slot_1 .. slot_K]

Time and camera follow H3's own convention: a latent sits at RoPE time
``origin + 5/3 * f`` and carries the camera of ``f``, where ``f`` is the first
pixel frame of its VisualVAE support.  The encoder works on independent
17-frame chunks whose first latent covers exactly one frame, so a slot at a
chunk start ``f = 17c`` is native latent ``5c`` with the other 46 target
latents removed (same latent, RoPE time and camera).  Any other trajectory
frame is a single-frame latent placed at ``5/3 * f`` with the camera of ``f``;
its training target is the frame's single-frame VAE latent
(``frames.safetensors``), the encoding the anchor uses (chunk starts keep the
clip's native latent; both share the posterior mean, not the noise draw).

Query invariance needs every slot to be rendered from inputs that do not
depend on the other queries: slot noise is keyed by ``(world_seed, frame,
native)`` and each query group is its own packed document.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contracts import (
    H3_LATENT_CHANNELS,
    H3_LATENT_FRAMES,
    H3_LATENT_H,
    H3_LATENT_W,
    H3_PIXEL_FRAMES,
    H3_ROWS_PER_LATENT,
)
from ..geometry.time_grid import (
    h3_latent_supports,
    jepa_plane_center_frames,
    nearest_planes,
    temporal_interp_matrix,
)

H3_CHUNK_FRAMES = 17
H3_CHUNK_LATENTS = 5
H3_AUDIO_LATENTS = 263
H3_ROPE_FRAME = 5.0 / 3.0


def _supports() -> tuple[np.ndarray, np.ndarray]:
    return h3_latent_supports(H3_PIXEL_FRAMES)


def chunk_start_frames() -> np.ndarray:
    """Pixel frames whose native latent is a single-frame (chunk-start) latent."""

    start, length = _supports()
    return start[length == 1]


@dataclass(frozen=True)
class QuerySlots:
    frames: tuple[int, ...]  # first pixel frame of each slot's support
    native: tuple[int, ...]  # native latent index, or -1 for an off-grid single-frame latent
    # Optional RoPE placement (pixel-frame units) decoupled from the physical time/camera of the slot.
    rope_frames: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.frames or len(self.frames) != len(self.native):
            raise ValueError("a query needs at least one slot and one native index per slot")
        if self.rope_frames is not None and len(self.rope_frames) != len(self.frames):
            raise ValueError("rope_frames needs one entry per slot")
        start, length = _supports()
        for frame, native in zip(self.frames, self.native):
            if not 0 <= frame < H3_PIXEL_FRAMES:
                raise ValueError(f"query frame {frame} outside [0,{H3_PIXEL_FRAMES})")
            if native >= 0:
                if native >= H3_LATENT_FRAMES or int(start[native]) != frame:
                    raise ValueError(f"native latent {native} does not start at frame {frame}")
            elif native != -1:
                raise ValueError("off-grid slots use native=-1")

    @property
    def size(self) -> int:
        return len(self.frames)

    @property
    def all_native(self) -> bool:
        return all(n >= 0 for n in self.native)

    def support_lengths(self) -> np.ndarray:
        _, length = _supports()
        return np.asarray([int(length[n]) if n >= 0 else 1 for n in self.native], dtype=np.int64)

    def center_frames(self) -> np.ndarray:
        """Physical time of each slot (frame-index space), matching the dense timeline."""

        return np.asarray(self.frames, dtype=np.float64) + (self.support_lengths() - 1) / 2.0

    def key(self) -> str:
        key = ",".join(f"{f}:{n}" for f, n in zip(self.frames, self.native))
        return key if self.rope_frames is None else key + "@" + ",".join(f"{r:g}" for r in self.rope_frames)

    def with_rope_start(self, start: float) -> QuerySlots:
        """Shift the RoPE placement so the first slot sits at pixel frame ``start`` (relative spacing kept)."""

        base = float(self.frames[0])
        return dataclasses.replace(self, rope_frames=tuple(float(start) + f - base for f in self.frames))


def frame_query(frames: Sequence[int]) -> QuerySlots:
    """Single-frame slots; chunk starts resolve to their native latent."""

    start, length = _supports()
    by_frame = {int(s): i for i, (s, n) in enumerate(zip(start, length)) if n == 1}
    frames = tuple(int(f) for f in frames)
    return QuerySlots(frames=frames, native=tuple(by_frame.get(f, -1) for f in frames))


def draw_observation_frames(candidates: Sequence[int], count: int, rng: Any, *, stratified: bool) -> list[int]:
    """``count`` observation frames: one per consecutive equal segment of ``candidates`` when stratified."""

    if stratified and len(candidates) >= count:
        return [int(rng.choice(list(seg))) for seg in np.array_split(np.asarray(candidates), count)]
    return [int(rng.choice(list(candidates))) for _ in range(count)]


def render_query(frame: int, rope_start: float = -1.0) -> QuerySlots:
    """The single-frame query used for training and serving, with the configured RoPE placement."""

    slots = frame_query([int(frame)])
    return slots if rope_start < 0 else slots.with_rope_start(rope_start)


def latent_query(latents: Sequence[int]) -> QuerySlots:
    start, _ = _supports()
    latents = tuple(int(i) for i in latents)
    return QuerySlots(frames=tuple(int(start[i]) for i in latents), native=latents)


def chunk_query(chunk: int) -> QuerySlots:
    """All native latents of one 17-frame encoder chunk (the last chunk is partial)."""

    first = H3_CHUNK_LATENTS * int(chunk)
    if not 0 <= first < H3_LATENT_FRAMES:
        raise ValueError(f"chunk {chunk} outside the clip")
    return latent_query(range(first, min(first + H3_CHUNK_LATENTS, H3_LATENT_FRAMES)))


def slot_time_map(slots: QuerySlots, xattn_planes: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame-index reference of the slot→plane map for the dense 32-plane state.

    The model derives the map from the packet's own plane times
    (``JepaH3Core._time_map``), which also covers compressed states.
    """

    jepa = jepa_plane_center_frames(H3_PIXEL_FRAMES)
    centers = slots.center_frames()
    return temporal_interp_matrix(jepa, centers), nearest_planes(jepa, centers, xattn_planes)


def stable_seed(*parts: Any) -> int:
    digest = hashlib.blake2s("/".join(str(p) for p in parts).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


# V1 noise namespace, frozen independently of project and package names.
# Changing these bytes changes the sampled noise even for a fixed user seed.
_V1_NOISE_NAMESPACE = bytes.fromhex("7370617469616c776f726c642d72312d7374617465").decode("ascii")


def slot_seed(world_seed: int, frame: int, native: int) -> int:
    return stable_seed(_V1_NOISE_NAMESPACE, "slot", int(world_seed), int(frame), int(native))


def world_seed_for(world_seed: int, stream: str) -> int:
    return stable_seed(_V1_NOISE_NAMESPACE, "world", int(world_seed), stream)


def build_sparse_layout(text_token_tags: Any, slots: QuerySlots) -> Any:
    """Stage0.5 packed layout whose target is exactly the query slots."""

    from ..upstream import ensure_spatialwm_wm

    ensure_spatialwm_wm()
    from spatialwm_wm.backends.minimax_h3.geometry import temporal_position_grid
    from spatialwm_wm.backends.minimax_h3.layout import build_stage0p5_layout

    tags = np.asarray(text_token_tags, dtype=np.int64)
    base = build_stage0p5_layout(tags, slots.size, H3_LATENT_H, H3_LATENT_W, H3_AUDIO_LATENTS)
    origin = float(tags.size)
    native_times = temporal_position_grid(H3_LATENT_FRAMES, origin)
    if slots.rope_frames is not None:
        times = origin + H3_ROPE_FRAME * np.asarray(slots.rope_frames, dtype=np.float64)
    else:
        times = np.asarray(
            [native_times[n] if n >= 0 else origin + H3_ROPE_FRAME * f for f, n in zip(slots.frames, slots.native)],
            dtype=np.float64,
        )
    position_ids = base.position_ids.copy()
    rows = base.target_video_indices.reshape(slots.size, H3_ROWS_PER_LATENT)
    position_ids[rows, 0] = times[:, None]
    # Camera row 0 is the anchor (frame 0); slot j reads camera row j + 1.
    camera_frame_ids = base.camera_frame_ids.copy()
    camera_frame_ids[base.num_condition_video_rows :] = np.repeat(
        np.arange(1, slots.size + 1, dtype=np.int64), H3_ROWS_PER_LATENT
    )
    return dataclasses.replace(base, position_ids=position_ids, camera_frame_ids=camera_frame_ids)


def _invert_se3(matrices: Any) -> Any:
    import torch

    rotation_inverse = matrices[..., :3, :3].transpose(-1, -2)
    output = torch.zeros_like(matrices)
    output[..., :3, :3] = rotation_inverse
    output[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation_inverse, matrices[..., :3, 3])
    output[..., 3, 3] = 1.0
    return output


H3_CAMERA_GUARD = 20.0


def camera_guard_violations(camera_c2w: Any) -> list[int]:
    """Frames whose first-frame-relative H3 camera breaks SpatialWM's magnitude guard (|t| or any entry > 20).

    Upstream checks only the 47 latent-start frames; a sparse query can observe any frame.
    """

    import torch

    c2w = torch.as_tensor(camera_c2w, dtype=torch.float32).cpu()
    relative = torch.matmul(_invert_se3(c2w[:1])[0].unsqueeze(0), c2w)
    relative[0] = torch.eye(4, dtype=relative.dtype)
    views = _invert_se3(relative)
    bad = (torch.linalg.vector_norm(views[:, :3, 3], dim=-1) > H3_CAMERA_GUARD) | (views.abs().flatten(1).amax(1) > H3_CAMERA_GUARD)
    return torch.nonzero(bad).flatten().tolist()


def slot_cameras(camera_c2w: Any, camera_K: Any, frames: Sequence[int]) -> tuple[Any, Any]:
    """H3 first-frame-relative w2c and K for ``[anchor, *frames]`` (``upstream.align_h3_camera`` math)."""

    import torch

    c2w = camera_c2w.detach().cpu()
    K = camera_K.detach().cpu()
    if c2w.dtype != torch.float32 or K.dtype != torch.float32:
        raise TypeError("H3 cameras must be FP32")
    if c2w.shape[0] != H3_PIXEL_FRAMES:
        raise ValueError("sparse queries need the per-pixel-frame camera_c2w [158,4,4]")
    index = torch.as_tensor([0, *[int(f) for f in frames]], dtype=torch.long)
    first_w2c = _invert_se3(c2w[:1])[0]
    relative = torch.matmul(first_w2c.unsqueeze(0), c2w.index_select(0, index))
    relative[index == 0] = torch.eye(4, dtype=relative.dtype)
    views = _invert_se3(relative).contiguous()
    if float(torch.linalg.vector_norm(views[:, :3, 3], dim=-1).max()) > H3_CAMERA_GUARD or float(views.abs().max()) > H3_CAMERA_GUARD:
        raise ValueError("H3 camera exceeds the magnitude guards")
    if K.shape == (3, 3):
        intrinsics = K.unsqueeze(0).expand(index.numel(), -1, -1).clone()
    elif K.shape[0] == H3_PIXEL_FRAMES:
        intrinsics = K.index_select(0, index).contiguous()
    else:
        raise ValueError("camera_K must be static [3,3] or per-pixel-frame [158,3,3]")
    return views, intrinsics


OBS_GEOMETRY_DIMS = 15  # R_rel(9) | logd4 t_rel(3) | log1p path length | rotation angle | trajectory progress


def descriptor_dim(periods: Sequence[float]) -> int:
    return 1 + 2 * len(periods) + OBS_GEOMETRY_DIMS


def observation_descriptors(
    camera_c2w: Any, frames: Sequence[int], centers: Sequence[float], fps: float, periods: Sequence[float]
) -> np.ndarray:
    """What separates each observation from the anchor ``[K, descriptor_dim]``.

    A query is one isolated latent: nothing between it and ``I0`` is rendered, so the gap is
    stated explicitly — physical time (raw + Fourier), trajectory progress, pose relative to
    ``I0`` (rotation, logd4 translation), rotation angle and camera path length travelled.
    """

    from ..geometry.camera import logd4_translation, relative_c2w, time_features

    rel = relative_c2w(np.asarray(camera_c2w, dtype=np.float64))
    steps = np.linalg.norm(np.diff(rel[:, :3, 3], axis=0), axis=-1)
    path = np.concatenate(([0.0], np.cumsum(steps)))
    centers = np.asarray(centers, dtype=np.float64)
    rows = []
    for frame, center in zip(frames, centers):
        rot = rel[int(frame), :3, :3]
        angle = float(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)))
        rows.append(
            np.concatenate(
                (
                    rot.reshape(-1),
                    logd4_translation(rel[int(frame), :3, 3]),
                    [np.log1p(path[int(frame)]), angle, center / (H3_PIXEL_FRAMES - 1)],
                )
            )
        )
    return np.concatenate((time_features(centers / float(fps), periods), np.stack(rows)), axis=1).astype(np.float32)


@dataclass
class SparseQuery:
    slots: QuerySlots
    viewmats: Any  # [K+1,4,4] FP32, row 0 = anchor
    intrinsics: Any  # [K+1,3,3]
    targets: Any | None  # [24,K,48,84] normalised clean latents (training/eval), None for pure inference
    descriptors: Any | None = None  # [K, descriptor_dim] observation descriptors (when the bridges read them)


def load_frame_latents(path: str | Any, frames: Sequence[int]) -> Any:
    """Single-frame latents ``[24,K,48,84]`` of ``frames`` from ``frames.safetensors`` (only those slices are read)."""

    import time

    import torch
    from safetensors import safe_open

    for attempt in range(4):  # the shared file system occasionally reports present files as missing
        try:
            with safe_open(str(path), framework="pt") as handle:
                sliced = handle.get_slice("frame_latents")
                if tuple(sliced.get_shape()) != (H3_LATENT_CHANNELS, H3_PIXEL_FRAMES, H3_LATENT_H, H3_LATENT_W):
                    raise ValueError(f"{path}: frame_latents shape {tuple(sliced.get_shape())}")
                return torch.cat([sliced[:, int(f) : int(f) + 1] for f in frames], dim=1).contiguous()
        except FileNotFoundError:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))


def make_sparse_query(
    h3_tensors: dict[str, Any],
    slots: QuerySlots,
    *,
    with_targets: bool,
    frames_path: str | None = None,
    descriptor: tuple[float, Sequence[float]] | None = None,
) -> SparseQuery:
    """Cameras (+ clean targets, + observation descriptors) of one query.

    Native slots use the clip's own latent (identical to the dense target);
    other frames use their single-frame latent from ``frames_path``.
    ``descriptor=(fps, time_periods)`` adds the observation descriptors.
    """

    import torch

    if "camera_token_viewmats" in h3_tensors:
        raise ValueError("sparse queries need per-frame camera_c2w; per-token camera artifacts are not supported")
    views, K = slot_cameras(h3_tensors["camera_c2w"], h3_tensors["camera_K"], slots.frames)
    targets = None
    if with_targets:
        latents = h3_tensors["target_latents"]
        if tuple(latents.shape) != (H3_LATENT_CHANNELS, H3_LATENT_FRAMES, H3_LATENT_H, H3_LATENT_W):
            raise ValueError(f"target_latents shape {tuple(latents.shape)}")
        off = [f for f, n in zip(slots.frames, slots.native) if n < 0]
        if off and not frames_path:
            raise ValueError(f"frames {off} are not chunk starts; their targets need frames.safetensors (prepare --stage frames)")
        extra = iter(load_frame_latents(frames_path, off).unbind(1)) if off else iter(())
        parts = [latents[:, n] if n >= 0 else next(extra) for n in slots.native]
        targets = torch.stack(parts, dim=1).to(latents.dtype).contiguous()
    descriptors = None
    if descriptor is not None:
        fps, periods = descriptor
        descriptors = torch.from_numpy(
            observation_descriptors(h3_tensors["camera_c2w"].double().numpy(), slots.frames, slots.center_frames(), fps, periods)
        )
    return SparseQuery(slots=slots, viewmats=views, intrinsics=K, targets=targets, descriptors=descriptors)


def decode_slot_latents(vae: Any, latents: Any, *, device: Any) -> Any:
    """Decode ``[1,24,T,48,84]`` normalised latents as one VisualVAE window → ``[1,3,4T-3,H,W]`` in [0,1].

    ``latents`` must be one slot or one contiguous run of native latents starting at a chunk
    start (a window is decoded as consecutive video); render separate slots one at a time.
    The official ``decode`` requires whole 17-frame chunks, and the ViT decoder
    needs temporal context: a lone latent decodes at ~23 dB against the
    full-clip decode.  Repeating the last latent to fill the window restores
    it (lone → 5-latent window: ~36 dB; a chunk → 7-latent window: ~41 dB,
    P05 on OmniWorld); the padded tail frames are dropped.
    """

    import torch

    count = int(latents.shape[2])
    window = 5 if count == 1 else max(7, count)
    if window > count:
        latents = torch.cat([latents, latents[:, :, -1:].expand(-1, -1, window - count, -1, -1)], dim=2)
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    z = latents.to(device=device, dtype=torch.float32) * std + mean
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        clip = vae._decode_clip(z)
    clip = clip[:, :, vae.frame_pre_padding : vae.frame_pre_padding + 4 * count - 3]
    pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
    return (clip.float() * pixel_std + pixel_mean).clamp(0, 1)


def encode_pixels_mode(vae: Any, frames_uint8: Any, *, device: Any) -> Any:
    """Posterior-mode normalised latents of uint8 ``[F,H,W,3]`` frames (official normalisation)."""

    import torch

    pixels = torch.as_tensor(frames_uint8).to(device).permute(3, 0, 1, 2).unsqueeze(0).float()
    pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
    normalized = (pixels / 255.0 - pixel_mean) / pixel_std
    with torch.no_grad():
        posterior = vae.encode(normalized, return_dict=False)[0]
    latent = posterior.mode().float()
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    return (latent - mean) / std


def to_uint8_frames(video: Any) -> np.ndarray:
    """``[1,3,F,H,W]`` in [0,1] → uint8 ``[F,H,W,3]``."""

    return video[0].permute(1, 2, 3, 0).mul(255).round().clamp(0, 255).to(dtype=__import__("torch").uint8).cpu().numpy()


__all__ = [
    "H3_CHUNK_FRAMES",
    "H3_CHUNK_LATENTS",
    "QuerySlots",
    "SparseQuery",
    "build_sparse_layout",
    "chunk_query",
    "chunk_start_frames",
    "decode_slot_latents",
    "descriptor_dim",
    "encode_pixels_mode",
    "observation_descriptors",
    "frame_query",
    "latent_query",
    "load_frame_latents",
    "make_sparse_query",
    "render_query",
    "slot_cameras",
    "slot_seed",
    "slot_time_map",
    "stable_seed",
    "to_uint8_frames",
    "world_seed_for",
]
