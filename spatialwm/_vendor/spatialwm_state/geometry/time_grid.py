"""The three time axes of one 158-frame clip (RGB, JEPA, H3).

Everything is defined in *frame-index* space first and converted to seconds
with the clip fps, so the JEPA↔H3 correspondence does not depend on fps.

* RGB: frames ``0..157``.
* JEPA: 64 sampled frames ``round(j*157/63)``; tubelet ``m`` covers sampled
  frames ``(2m, 2m+1)`` and its time is the centre of those two frames.  Plane
  0 is replaced by an independent encoding of ``I0`` and therefore sits at 0.
* H3: 47 latents with VisualVAE supports ``[0]``, ``[1-4]``, ``[5-8]``,
  ``[9-12]``, ``[13-16]`` per 17-frame period (upstream geometry); the latent
  time is the centre of its support.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import H3_LATENT_FRAMES, H3_PIXEL_FRAMES, JEPA_PLANES, JEPA_SAMPLED_FRAMES

_H3_PERIOD = 17
_H3_OFFSETS = (0, 1, 5, 9, 13)


def h3_latent_supports(pixel_frames: int = H3_PIXEL_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Start frame and length of each VisualVAE latent's temporal support."""

    starts: list[int] = []
    for base in range(0, pixel_frames, _H3_PERIOD):
        starts.extend(base + o for o in _H3_OFFSETS if base + o < pixel_frames)
    start = np.asarray(starts, dtype=np.int64)
    length = np.diff(np.append(start, pixel_frames))
    return start, length


def h3_latent_center_frames(pixel_frames: int = H3_PIXEL_FRAMES) -> np.ndarray:
    start, length = h3_latent_supports(pixel_frames)
    return start + (length - 1) / 2.0


def jepa_rgb_indices(pixel_frames: int = H3_PIXEL_FRAMES, samples: int = JEPA_SAMPLED_FRAMES) -> np.ndarray:
    positions = np.arange(samples, dtype=np.float64) * (pixel_frames - 1) / (samples - 1)
    return np.floor(positions + 0.5).astype(np.int64)


def jepa_plane_center_frames(
    pixel_frames: int = H3_PIXEL_FRAMES,
    samples: int = JEPA_SAMPLED_FRAMES,
    independent_first_plane: bool = True,
) -> np.ndarray:
    indices = jepa_rgb_indices(pixel_frames, samples).reshape(-1, 2).astype(np.float64)
    centers = indices.mean(axis=1)
    if independent_first_plane:
        centers[0] = 0.0
    return centers


def temporal_interp_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Row-stochastic ``[len(target), len(source)]`` linear interpolation (clamped)."""

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if np.any(np.diff(source) <= 0):
        raise ValueError("interpolation source times must be strictly increasing")
    weights = np.zeros((target.size, source.size), dtype=np.float64)
    for row, value in enumerate(target):
        if value <= source[0]:
            weights[row, 0] = 1.0
        elif value >= source[-1]:
            weights[row, -1] = 1.0
        else:
            hi = int(np.searchsorted(source, value, side="right"))
            lo = hi - 1
            alpha = (value - source[lo]) / (source[hi] - source[lo])
            weights[row, lo] = 1.0 - alpha
            weights[row, hi] = alpha
    return weights


def nearest_planes(source: np.ndarray, target: np.ndarray, count: int) -> np.ndarray:
    """Indices of the ``count`` source times nearest each target time (ascending order)."""

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not 1 <= count <= source.size:
        raise ValueError("count must lie in [1, len(source)]")
    distance = np.abs(target[:, None] - source[None, :])
    # Stable tie-break toward the earlier plane.
    order = np.argsort(distance + np.arange(source.size)[None, :] * 1e-9, axis=1, kind="stable")
    return np.sort(order[:, :count], axis=1)


def state_time_map(plane_times: np.ndarray, query_times: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights ``[K,P]`` and the ``min(count,P)`` nearest planes for query times (same unit as ``plane_times``).

    Works for any plane layout (dense 32 planes or a compressed state), so the
    bridges never assume a fixed JEPA time grid.
    """

    plane_times = np.asarray(plane_times, dtype=np.float64).reshape(-1)
    query_times = np.asarray(query_times, dtype=np.float64).reshape(-1)
    if plane_times.size == 1:
        return np.ones((query_times.size, 1)), np.zeros((query_times.size, 1), dtype=np.int64)
    return (
        temporal_interp_matrix(plane_times, query_times),
        nearest_planes(plane_times, query_times, min(int(count), plane_times.size)),
    )


def planes_needed(center_frames: np.ndarray, count: int) -> int:
    """Leading dense JEPA planes that queries at ``center_frames`` read (interpolation pair + ``count`` nearest).

    Any state prefix with at least this many planes gives those queries exactly the same
    interpolation weights and cross-attention planes as the full 32-plane state.
    """

    weights, nearest = state_time_map(jepa_plane_center_frames(), np.asarray(center_frames, dtype=np.float64), count)
    used = max(int(nearest.max()), int(np.nonzero(weights.any(axis=0))[0].max()))
    return used + 1


@dataclass(frozen=True)
class ClipTimeline:
    fps: float
    rgb_times: np.ndarray  # [158]
    jepa_rgb_indices: np.ndarray  # [64]
    jepa_plane_frames: np.ndarray  # [32] frame-index space
    jepa_times: np.ndarray  # [32] seconds
    h3_latent_start: np.ndarray  # [47]
    h3_latent_length: np.ndarray  # [47]
    h3_latent_frames: np.ndarray  # [47] frame-index space
    h3_latent_times: np.ndarray  # [47] seconds
    h3_from_jepa: np.ndarray  # [47, 32] interpolation weights
    h3_nearest_planes: np.ndarray  # [47, k]

    def as_dict(self) -> dict[str, list]:
        return {
            "fps": float(self.fps),
            "rgb_times_s": self.rgb_times.tolist(),
            "rgb_indices_for_jepa": self.jepa_rgb_indices.tolist(),
            "jepa_times_s": self.jepa_times.tolist(),
            "h3_latent_start_frame": self.h3_latent_start.tolist(),
            "h3_latent_support_len": self.h3_latent_length.tolist(),
            "h3_latent_times_s": self.h3_latent_times.tolist(),
        }


def build_timeline(fps: float, *, xattn_planes: int = 4, pixel_frames: int = H3_PIXEL_FRAMES) -> ClipTimeline:
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    start, length = h3_latent_supports(pixel_frames)
    if start.size != H3_LATENT_FRAMES:
        raise RuntimeError("H3 latent support table disagrees with the 47-latent contract")
    h3_frames = start + (length - 1) / 2.0
    jepa_frames = jepa_plane_center_frames(pixel_frames)
    if jepa_frames.size != JEPA_PLANES:
        raise RuntimeError("JEPA plane table disagrees with the 32-plane contract")
    return ClipTimeline(
        fps=float(fps),
        rgb_times=np.arange(pixel_frames, dtype=np.float64) / fps,
        jepa_rgb_indices=jepa_rgb_indices(pixel_frames),
        jepa_plane_frames=jepa_frames,
        jepa_times=jepa_frames / fps,
        h3_latent_start=start,
        h3_latent_length=length,
        h3_latent_frames=h3_frames,
        h3_latent_times=h3_frames / fps,
        h3_from_jepa=temporal_interp_matrix(jepa_frames, h3_frames),
        h3_nearest_planes=nearest_planes(jepa_frames, h3_frames, xattn_planes),
    )
