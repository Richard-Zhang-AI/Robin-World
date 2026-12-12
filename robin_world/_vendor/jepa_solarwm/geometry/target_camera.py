"""A described target camera -> a trajectory the discrete-observation world model can render.

The sparse world model (``render.mode: sparse``) answers "what does frame ``f`` of this trajectory look like".  A
*target camera* ("pitch -25, roll 10, vertical field of view 40", or "look steeply down") is the same question: put
the first frame's camera at frame 0, the target camera at the queried frame, and ask for that frame.  Nothing in the
model changes; only the trajectory is synthesised here.

Conventions (checked against the camera labels of the understanding model, see ``tests/test_target_camera.py``):

* world: x right, y down (gravity = +y), z forward; camera: OpenCV (x right, y down, z forward);
* ``R_c2w = Ry(yaw) @ Rx(pitch) @ Rz(roll)`` — positive pitch tilts the camera up, positive roll turns it
  clockwise about the optical axis (the horizon then tilts by ``-roll`` in the image);
* intrinsics are H3's normalised ones: ``fy = 0.5 / tan(vFoV / 2)``, ``fx = fy * H / W``, principal point (0.5, 0.5).

Roll, pitch and vertical field of view are absolute (relative to gravity), like the labels the understanding model
predicts; ``yaw`` has no absolute reference, so it is a turn relative to the first frame.  The first frame's own
roll/pitch come from the understanding model (``estimate`` below is whatever the caller provides) and its field of
view from the intrinsics, which closes the loop: *measure the first frame, then move the camera to the described one*.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from .camera import interpolate_poses

H3_FRAMES = 158
ASPECT = 768.0 / 1344.0  # H / W of the H3 canvas


@dataclass(frozen=True)
class Camera:
    roll: float  # degrees, clockwise positive
    pitch: float  # degrees, up positive
    vfov: float  # degrees


@dataclass(frozen=True)
class CameraSpec:
    """What a text states; ``None`` = not stated (keep the first frame's value)."""

    roll: float | None = None
    pitch: float | None = None
    vfov: float | None = None
    yaw: float = 0.0  # right positive, relative to the first frame

    def resolve(self, first: Camera) -> Camera:
        return Camera(
            first.roll if self.roll is None else self.roll,
            first.pitch if self.pitch is None else self.pitch,
            first.vfov if self.vfov is None else self.vfov,
        )


# --- text -> spec -------------------------------------------------------------------------------------------------

_NUM = r"([-+]?\d+(?:\.\d+)?)"
_DEG = r"\s*(?:°|deg(?:rees?)?)?"
_STRENGTH = (("steep", 40.0), ("strong", 40.0), ("sharp", 40.0), ("extreme", 45.0), ("large", 30.0), ("slight", 10.0), ("small", 10.0), ("gentle", 10.0))


def _strength(text: str, default: float) -> float:
    for word, value in _STRENGTH:
        if word in text:
            return value
    return default


def parse_camera_text(text: str) -> CameraSpec:
    """Numbers (``roll 30°, pitch -40°, vertical FoV 90°``, ``turn right 40°``) and a few words (tilt up/down, Dutch angle, wide/tele).

    Numbers win over words.  This is a deliberately small rule-based reader; the camera values themselves are what the
    model consumes, so any front end (an LLM, a UI with sliders) can build a :class:`CameraSpec` instead.
    """

    t = text.lower()
    roll = pitch = vfov = None
    yaw = 0.0
    m = re.search(rf"roll\s*[:=]?\s*{_NUM}{_DEG}", t)
    if m:
        roll = float(m.group(1))
    m = re.search(rf"pitch\s*[:=]?\s*{_NUM}{_DEG}", t)
    if m:
        pitch = float(m.group(1))
    m = re.search(rf"(?:vertical\s+)?(?:fov|field[\s-]of[\s-]view)\s*[:=]?\s*{_NUM}{_DEG}", t)
    if m:
        vfov = float(m.group(1))
    m = re.search(rf"(?:turn|pan|yaw|rotate)\w*\s*(left|right)?\s*(?:by\s*)?{_NUM}{_DEG}", t)
    if m:
        yaw = float(m.group(2)) * (-1.0 if m.group(1) == "left" else 1.0)
    clauses = [c for c in re.split(r"[,;.]", t) if c.strip()]

    def clause(*keys: str) -> str:
        hit = [c for c in clauses if any(k in c for k in keys)]
        return " ".join(hit) if hit else t

    if roll is None and ("dutch" in t or "rolled" in t or "tilted horizon" in t):
        c = clause("dutch", "rolled", "tilted horizon")
        size = _strength(c, 20.0)
        roll = -size if "counter" in c or "anticlockwise" in c else size
    if pitch is None:
        if re.search(r"(tilt\w*|look\w*|point\w*|angled?)\s+(steeply\s+|slightly\s+)?(up|upward)", t) or "low angle" in t or "low-angle" in t:
            pitch = _strength(clause("up", "low angle", "low-angle"), 25.0)
        elif re.search(r"(tilt\w*|look\w*|point\w*|angled?)\s+(steeply\s+|slightly\s+)?(down|downward)", t) or "high angle" in t or "high-angle" in t or "bird" in t:
            pitch = -_strength(clause("down", "high angle", "high-angle", "bird"), 25.0)
        elif "level" in t or "eye-level" in t or "horizontal view" in t:
            pitch = 0.0
    if roll is None and ("level horizon" in t or "perfectly level" in t or "straight horizon" in t):
        roll = 0.0
    if vfov is None:
        if "ultra-wide" in t or "ultra wide" in t or "fisheye" in t:
            vfov = 100.0
        elif "wide" in t:
            vfov = 80.0
        elif "telephoto" in t or "close-up" in t or "zoom" in t or "narrow" in t:
            vfov = 25.0
    return CameraSpec(roll, pitch, vfov, yaw)


# --- geometry -----------------------------------------------------------------------------------------------------


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rotation(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation of a gravity-aligned world (angles in degrees)."""

    return _ry(np.radians(yaw)) @ _rx(np.radians(pitch)) @ _rz(np.radians(roll))


def intrinsics(vfov: float, aspect: float = ASPECT) -> np.ndarray:
    fy = 0.5 / np.tan(np.radians(vfov) / 2.0)
    return np.array([[fy * aspect, 0, 0.5], [0, fy, 0.5], [0, 0, 1]], dtype=np.float64)


def vertical_fov(K: np.ndarray) -> float:
    return float(np.degrees(2.0 * np.arctan(0.5 / K[1, 1])))


def horizon(R_c2w: np.ndarray, vfov: float, width: float = 1.0, height: float = 1.0) -> tuple[float, float]:
    """(angle in degrees of the horizon in the image, signed offset below the image centre in pixels) of a camera."""

    f = 0.5 * height / np.tan(np.radians(vfov) / 2.0)
    pts = []
    for phi in (-0.4, 0.4):
        d_cam = R_c2w.T @ np.array([np.sin(phi), 0.0, np.cos(phi)])
        pts.append((f * d_cam[0] / d_cam[2], f * d_cam[1] / d_cam[2]))
    (x0, y0), (x1, y1) = pts
    angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    a = np.arctan2(y1 - y0, x1 - x0)
    normal = np.array([-np.sin(a), np.cos(a)])
    offset = float(np.dot(np.array([x0, y0]), normal))
    return angle, offset


def target_trajectory(
    first: Camera,
    target: Camera,
    *,
    yaw: float = 0.0,
    query_frame: int = 102,
    hold: int = 34,
    frames: int = H3_FRAMES,
    aspect: float = ASPECT,
) -> tuple[np.ndarray, np.ndarray]:
    """``camera_c2w [F,4,4]`` and normalised ``camera_K [F,3,3]``: stay at the first camera for ``hold`` frames, move to the
    target by ``query_frame`` (smoothstep, SLERP on the rotation, linear on the field of view) and stay there.

    Translation is zero — a described camera orientation/lens, not a described position.  ``query_frame`` is the frame to
    ask the world model for (sparse queries exist for frames up to 153).
    """

    if not 0 <= hold < query_frame < frames:
        raise ValueError("need 0 <= hold < query_frame < frames")
    R0, R1 = rotation(first.roll, first.pitch, 0.0), rotation(target.roll, target.pitch, yaw)
    keys = np.tile(np.eye(4), (2, 1, 1))
    keys[0, :3, :3], keys[1, :3, :3] = R0, R1
    t = np.arange(frames, dtype=np.float64)
    u = np.clip((t - hold) / float(query_frame - hold), 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)
    c2w = interpolate_poses(keys, s)
    fov = first.vfov + (target.vfov - first.vfov) * s
    K = np.stack([intrinsics(v, aspect) for v in fov])
    return c2w.astype(np.float32), K.astype(np.float32)


def with_target(first: Camera, text: str, **kwargs) -> tuple[Camera, CameraSpec, np.ndarray, np.ndarray]:
    """Parse ``text`` against the first frame's camera and build the trajectory."""

    spec = parse_camera_text(text)
    target = spec.resolve(first)
    c2w, K = target_trajectory(first, target, yaw=spec.yaw, **kwargs)
    return target, spec, c2w, K


__all__ = ["Camera", "CameraSpec", "parse_camera_text", "rotation", "intrinsics", "vertical_fov", "horizon", "target_trajectory", "with_target", "replace"]
