"""Camera arithmetic for the JEPA branch (NumPy, float64).

Conventions (identical to SpatialWorld-R1 storage):

* stored poses are absolute OpenCV camera-to-world ``c2w`` (x right, y down, z forward);
* intrinsics are *normalised* (``fx/W, fy/H, cx/W, cy/H``), which is invariant
  to the anisotropic full-FoV resize used for JEPA;
* the branch reference frame is the first camera: ``inv(c2w_0) @ c2w_t``;
* translations are compressed with SpatialWorld-R1's ``logd4`` transform before they
  are fed to any MLP, the same transform H3's fused PRoPE uses.

H3 itself keeps receiving the untouched upstream camera path
(``align_h3_camera`` → first-frame-relative w2c → logd4 inside PRoPE).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contracts import JEPA_GRID


def validate_c2w(c2w: np.ndarray, *, atol: float = 1e-3) -> np.ndarray:
    poses = np.asarray(c2w, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"c2w must be [T,4,4], got {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("c2w contains non-finite values")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=atol):
        raise ValueError("c2w bottom row must be [0,0,0,1]")
    rot = poses[:, :3, :3]
    if not np.allclose(np.swapaxes(rot, 1, 2) @ rot, np.eye(3), atol=atol):
        raise ValueError("c2w rotations must be orthonormal")
    if not np.allclose(np.linalg.det(rot), 1.0, atol=atol):
        raise ValueError("c2w rotations must have determinant +1")
    return poses


def validate_normalized_K(K: np.ndarray) -> np.ndarray:
    values = np.asarray(K, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (3, 3):
        raise ValueError(f"K must be [T,3,3], got {values.shape}")
    focal = values[:, (0, 1), (0, 1)]
    if not np.isfinite(values).all() or np.any(focal <= 0) or np.any(focal > 4):
        raise ValueError("normalised K requires finite 0 < fx,fy <= 4")
    return values


def invert_se3(matrices: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float64)
    out = np.zeros_like(matrices)
    rot_t = np.swapaxes(matrices[..., :3, :3], -1, -2)
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rot_t, matrices[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def relative_c2w(c2w: np.ndarray) -> np.ndarray:
    """First-frame rebased poses ``inv(c2w_0) @ c2w_t`` (frame 0 is exactly identity)."""

    poses = validate_c2w(c2w)
    rel = invert_se3(poses[:1]) @ poses
    rel[0] = np.eye(4)
    return rel


def logd4_translation(t: np.ndarray) -> np.ndarray:
    """SpatialWorld-R1 ``logd4``: ``t * log1p(|t|) / (4 |t|)`` (zero-safe)."""

    t = np.asarray(t, dtype=np.float64)
    radius = np.linalg.norm(t, axis=-1, keepdims=True)
    scale = np.zeros_like(radius)
    np.divide(np.log1p(radius), 4.0 * radius, out=scale, where=radius > 0)
    return t * scale


def _rot_to_quat(rot: np.ndarray) -> np.ndarray:
    """Rotation matrices → unit quaternions ``(w, x, y, z)`` with ``w >= 0``."""

    rot = np.asarray(rot, dtype=np.float64)
    q = np.empty(rot.shape[:-2] + (4,), dtype=np.float64)
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    flat_m = m.reshape(-1, 3, 3)
    flat_q = q.reshape(-1, 4)
    for i, (mat, tr) in enumerate(zip(flat_m, trace.reshape(-1))):
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            flat_q[i] = [0.25 * s, (mat[2, 1] - mat[1, 2]) / s, (mat[0, 2] - mat[2, 0]) / s, (mat[1, 0] - mat[0, 1]) / s]
        elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
            s = np.sqrt(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2]) * 2
            flat_q[i] = [(mat[2, 1] - mat[1, 2]) / s, 0.25 * s, (mat[0, 1] + mat[1, 0]) / s, (mat[0, 2] + mat[2, 0]) / s]
        elif mat[1, 1] > mat[2, 2]:
            s = np.sqrt(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2]) * 2
            flat_q[i] = [(mat[0, 2] - mat[2, 0]) / s, (mat[0, 1] + mat[1, 0]) / s, 0.25 * s, (mat[1, 2] + mat[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1]) * 2
            flat_q[i] = [(mat[1, 0] - mat[0, 1]) / s, (mat[0, 2] + mat[2, 0]) / s, (mat[1, 2] + mat[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q *= np.where(q[..., :1] < 0, -1.0, 1.0)
    return q


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rot = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    rot[..., 0, 0] = 1 - 2 * (y * y + z * z)
    rot[..., 0, 1] = 2 * (x * y - z * w)
    rot[..., 0, 2] = 2 * (x * z + y * w)
    rot[..., 1, 0] = 2 * (x * y + z * w)
    rot[..., 1, 1] = 1 - 2 * (x * x + z * z)
    rot[..., 1, 2] = 2 * (y * z - x * w)
    rot[..., 2, 0] = 2 * (x * z - y * w)
    rot[..., 2, 1] = 2 * (y * z + x * w)
    rot[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return rot


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / np.linalg.norm(out)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)


def interpolate_poses(poses: np.ndarray, frames: Sequence[float]) -> np.ndarray:
    """Poses at fractional frame indices: SLERP on rotation, linear translation."""

    poses = np.asarray(poses, dtype=np.float64)
    quats = _rot_to_quat(poses[:, :3, :3])
    out = np.zeros((len(frames), 4, 4), dtype=np.float64)
    out[:, 3, 3] = 1.0
    last = poses.shape[0] - 1
    for row, frame in enumerate(frames):
        f = float(np.clip(frame, 0.0, last))
        lo = int(np.floor(f))
        hi = min(lo + 1, last)
        alpha = f - lo
        if hi == lo or alpha == 0.0:
            out[row] = poses[lo]
            continue
        out[row, :3, :3] = _quat_to_rot(_slerp(quats[lo], quats[hi], alpha))
        out[row, :3, 3] = (1 - alpha) * poses[lo, :3, 3] + alpha * poses[hi, :3, 3]
    return out


def normalize_intrinsics_after_cover_crop(
    K_pixel: np.ndarray, source_w: int, source_h: int, target_w: int = 1344, target_h: int = 768
) -> np.ndarray:
    """Pixel K on the source frame → normalised K on SpatialWorld-R1's Lanczos cover-crop canvas.

    Mirrors ``spatialworld_r1_wm.backends.minimax_h3.raw_data`` (scale by the cover
    factor, subtract the centred crop offset, divide by the target size).
    """

    K = np.asarray(K_pixel, dtype=np.float64).copy()
    scale = max(target_w / source_w, target_h / source_h)
    resized_w = max(target_w, round(source_w * scale))
    resized_h = max(target_h, round(source_h * scale))
    left = max(0, (resized_w - target_w) // 2)
    top = max(0, (resized_h - target_h) // 2)
    K[..., 0, 0] *= resized_w / source_w
    K[..., 1, 1] *= resized_h / source_h
    K[..., 0, 2] = K[..., 0, 2] * resized_w / source_w - left
    K[..., 1, 2] = K[..., 1, 2] * resized_h / source_h - top
    K[..., 0, :] /= target_w
    K[..., 1, :] /= target_h
    K[..., 2, :] = (0.0, 0.0, 1.0)
    return K


@dataclass(frozen=True)
class CameraFeatures:
    plane_vectors: np.ndarray  # [32, 32]
    plucker: np.ndarray  # [32, 576, 6]
    time_features: np.ndarray  # [32, 17]
    plane_c2w_rel: np.ndarray  # [32, 4, 4]


def _patch_rays(K: np.ndarray, grid: int = JEPA_GRID) -> np.ndarray:
    """Unit viewing rays of patch centres in camera coordinates ``[grid*grid, 3]``."""

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    coords = (np.arange(grid, dtype=np.float64) + 0.5) / grid
    v, u = np.meshgrid(coords, coords, indexing="ij")
    rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def time_features(times: np.ndarray, periods: Sequence[float]) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    parts = [times[:, None]]
    for period in periods:
        phase = 2.0 * np.pi * times / float(period)
        parts.append(np.sin(phase)[:, None])
        parts.append(np.cos(phase)[:, None])
    return np.concatenate(parts, axis=1)


def camera_features(
    c2w: np.ndarray,
    K: np.ndarray,
    plane_frames: np.ndarray,
    plane_times: np.ndarray,
    periods: Sequence[float],
    *,
    pose_valid: bool = True,
    intrinsics_valid: bool = True,
) -> CameraFeatures:
    """Per-plane camera vectors, per-token Plücker rays and time features.

    Plane vector layout (32): R_rel(9) | logd4(t_rel)(3) | fx,fy,cx,cy (4) |
    R_delta(9) | logd4(t_delta)(3) | dtau | elapsed | pose_valid | K_valid.
    """

    rel = relative_c2w(c2w)
    K = validate_normalized_K(K)
    plane_poses = interpolate_poses(rel, plane_frames)
    plane_poses[np.asarray(plane_frames) <= 0.0] = np.eye(4)
    nearest = np.clip(np.rint(plane_frames).astype(np.int64), 0, K.shape[0] - 1)
    plane_K = K[nearest]
    planes = len(plane_frames)
    vectors = np.zeros((planes, 32), dtype=np.float64)
    plucker = np.zeros((planes, JEPA_GRID * JEPA_GRID, 6), dtype=np.float64)
    for m in range(planes):
        rot = plane_poses[m, :3, :3]
        trans = logd4_translation(plane_poses[m, :3, 3])
        if m == 0:
            rot_delta, t_delta, dtau = np.eye(3), np.zeros(3), 0.0
        else:
            prev = plane_poses[m - 1]
            rot_delta = prev[:3, :3].T @ rot
            t_delta = logd4_translation(prev[:3, :3].T @ (plane_poses[m, :3, 3] - prev[:3, 3]))
            dtau = float(plane_times[m] - plane_times[m - 1])
        k = plane_K[m]
        vectors[m] = np.concatenate(
            (
                rot.reshape(-1),
                trans,
                [k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
                rot_delta.reshape(-1),
                t_delta,
                [dtau, float(plane_times[m]), float(pose_valid), float(intrinsics_valid)],
            )
        )
        dirs = _patch_rays(k) @ rot.T
        plucker[m, :, :3] = dirs
        plucker[m, :, 3:] = np.cross(np.broadcast_to(trans, dirs.shape), dirs)
    return CameraFeatures(
        plane_vectors=vectors.astype(np.float32),
        plucker=plucker.astype(np.float32),
        time_features=time_features(plane_times, periods).astype(np.float32),
        plane_c2w_rel=plane_poses.astype(np.float32),
    )
