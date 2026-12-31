"""Self-contained preprocessing for official WBench navigation cases.

Uses the balanced_v5 prompt and the depth-aware h3_v4_balanced camera profile.
Camera poses are OpenCV camera-to-world matrices (X right, Y down, Z forward).

Navigation parsing and reference motion expansion are adapted from WBench:

MIT License

Copyright (c) 2026 LongCat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as ScipyR
from scipy.spatial.transform import Slerp

DEPTH_JSON = Path(__file__).resolve().parent.parent / "configs" / "wbench_init_depth.json"

FPS = 24
TEMPORAL_COMPRESSION = 4
FORWARD_SPEED = 0.08
YAW_SPEED = np.deg2rad(3)
PITCH_SPEED = np.deg2rad(3)
ORBIT_RADIUS = FORWARD_SPEED / YAW_SPEED


SINGLE_KEY_NAV = {
    "W":     {"move": [1, 0],  "yaw": 0,  "pitch": 0},
    "S":     {"move": [-1, 0], "yaw": 0,  "pitch": 0},
    "A":     {"move": [0, -1], "yaw": 0,  "pitch": 0},
    "D":     {"move": [0, 1],  "yaw": 0,  "pitch": 0},
    "→":     {"move": [0, 0],  "yaw": 1,  "pitch": 0},
    "right": {"move": [0, 0],  "yaw": 1,  "pitch": 0},
    "←":     {"move": [0, 0],  "yaw": -1, "pitch": 0},
    "left":  {"move": [0, 0],  "yaw": -1, "pitch": 0},
    "↑":     {"move": [0, 0],  "yaw": 0,  "pitch": 1},
    "up":    {"move": [0, 0],  "yaw": 0,  "pitch": 1},
    "↓":     {"move": [0, 0],  "yaw": 0,  "pitch": -1},
    "down":  {"move": [0, 0],  "yaw": 0,  "pitch": -1},
    "stop":  {"move": [0, 0],  "yaw": 0,  "pitch": 0},
}


NAV_KEYS = set(SINGLE_KEY_NAV.keys())


def action_to_navigation(action: str) -> Optional[Dict[str, Any]]:
    """Convert an action string to a navigation signal.

    Supports single keys ("W") and combinations joined by "+" ("W+D").
    Returns ``None`` if the action is not a navigation action (e.g. a
    subject-action or event-edit instruction), so callers can skip it.
    """
    parts = [p.strip() for p in action.split("+")]
    if not all(p in NAV_KEYS for p in parts):
        return None

    fwd, right, yaw, pitch = 0, 0, 0, 0
    for p in parts:
        nav = SINGLE_KEY_NAV[p]
        fwd += nav["move"][0]
        right += nav["move"][1]
        yaw += nav["yaw"]
        pitch += nav["pitch"]
    return {"move": [fwd, right], "yaw": yaw, "pitch": pitch}


def is_navigation_action(action: str) -> bool:
    """True if the action maps to a navigation signal."""
    return action_to_navigation(action) is not None


def case_to_navigation(case: Dict[str, Any], duration: float = 4.0) -> Dict[str, Any]:
    """Convert a WBench case into per-turn navigation signals.

    Args:
        case: Raw case dict (from a case JSON).
        duration: Seconds per turn. WBench navigation turns are fixed-length;
            override only if your data carries an explicit per-turn duration.

    Returns:
        {
            "perspective": "third_person" | "first_person",
            "navigation":  {"0": {move, yaw, pitch}, "1": {...}, ...},
            "chunk_length":{"0": duration, "1": duration, ...},
        }

    Non-navigation interactions (subject_action / event_edit) get a zero
    signal so turn indices stay aligned with ``case["interactions"]``.
    """
    settings = case.get("settings", {})
    perspective = settings.get("perspective", "third_person")
    interactions = case.get("interactions", [])

    navigation: Dict[str, Dict[str, Any]] = {}
    chunk_length: Dict[str, float] = {}

    for i, interaction in enumerate(interactions):
        idx = str(i)
        action = interaction.get("action", interaction.get("action_key", "stop"))
        nav = action_to_navigation(action)
        navigation[idx] = nav if nav is not None else {"move": [0, 0], "yaw": 0, "pitch": 0}
        chunk_length[idx] = duration

    return {
        "perspective": perspective,
        "navigation": navigation,
        "chunk_length": chunk_length,
    }


def navigation_to_motions(
    navigation: Dict[str, Dict[str, Any]],
    chunk_length: Dict[str, float],
    fps: int = FPS,
    temporal_compression: int = TEMPORAL_COMPRESSION,
) -> Tuple[List[Dict[str, float]], int]:
    """Expand per-turn navigation signals into a flat per-latent motion list.

    Returns (motions, total_latents). ``len(motions) == total_latents - 1``
    because the trajectory starts from an initial (identity/look-at) pose.
    The total latent count is padded up to a multiple of 4.
    """
    latent_rate = fps // temporal_compression
    chunk_keys = sorted(navigation.keys(), key=lambda x: int(x))

    chunk_latent_counts = [int(chunk_length[k] * latent_rate) for k in chunk_keys]
    total_latents = sum(chunk_latent_counts)

    remainder = total_latents % 4
    if remainder != 0:
        padding = 4 - remainder
        chunk_latent_counts[-1] += padding
        total_latents += padding

    motions: List[Dict[str, float]] = []
    for i, key in enumerate(chunk_keys):
        nav = navigation[key]
        move_fwd, move_right = nav["move"][0], nav["move"][1]
        yaw, pitch = nav["yaw"], nav["pitch"]

        # First chunk emits one fewer motion: the initial pose occupies slot 0.
        n_motions = chunk_latent_counts[i] - 1 if i == 0 else chunk_latent_counts[i]

        for _ in range(n_motions):
            motion: Dict[str, float] = {}
            if move_fwd != 0:
                motion["forward"] = FORWARD_SPEED * np.sign(move_fwd)
            if move_right != 0:
                motion["right"] = FORWARD_SPEED * np.sign(move_right)
            if yaw != 0:
                motion["yaw"] = YAW_SPEED * np.sign(yaw)
            if pitch != 0:
                motion["pitch"] = PITCH_SPEED * np.sign(pitch)
            motions.append(motion)

    return motions, total_latents


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _interpolate_se3(c2w: np.ndarray, sample_t: np.ndarray) -> np.ndarray:
    """SLERP rotations + linear-interpolate translations along latent-step trajectory."""
    n_lat = len(c2w)
    if n_lat == 1:
        return np.repeat(c2w[:1], len(sample_t), axis=0)
    ts = np.arange(n_lat, dtype=np.float64)
    t_clamped = np.clip(np.asarray(sample_t, dtype=np.float64), 0.0, float(n_lat - 1))
    slerp = Slerp(ts, ScipyR.from_matrix(c2w[:, :3, :3]))
    rots = slerp(t_clamped).as_matrix()
    trans = np.column_stack([np.interp(t_clamped, ts, c2w[:, i, 3]) for i in range(3)])
    out = np.broadcast_to(np.eye(4, dtype=np.float64), (len(t_clamped), 4, 4)).copy()
    out[:, :3, :3] = rots
    out[:, :3, 3] = trans
    return out


@lru_cache(maxsize=1)
def _load_depth_table() -> Dict[str, Any]:
    with DEPTH_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_camera_profile() -> Dict[str, Any]:
    name = (os.environ.get("SPATIALWORLD_R1_CAM_PROFILE") or "h3_v4_balanced").strip()
    if name != "h3_v4_balanced":
        raise ValueError(f"Unsupported SPATIALWORLD_R1_CAM_PROFILE={name!r}; expected 'h3_v4_balanced'")
    cfg: Dict[str, Any] = {
        "profile": name,
        "forward_speed": 0.068,
        "fwd_min": 0.058,
        "fwd_max": 0.082,
        "depth_p25_low": 0.27,
        "depth_p25_high": 0.84,
        "yaw_deg": 2.25,
        "pitch_deg": 1.85,
        "fp_max_pitch_deg": 65.0,
        "orbit_radius": 0.068 / float(np.deg2rad(2.25)),
        "_depth_table": _load_depth_table(),
    }
    if os.environ.get("SPATIALWORLD_R1_CAM_FORWARD_SPEED"):
        cfg["forward_speed"] = float(os.environ["SPATIALWORLD_R1_CAM_FORWARD_SPEED"])
    if os.environ.get("SPATIALWORLD_R1_CAM_YAW_DEG"):
        cfg["yaw_deg"] = float(os.environ["SPATIALWORLD_R1_CAM_YAW_DEG"])
    if os.environ.get("SPATIALWORLD_R1_CAM_PITCH_DEG"):
        cfg["pitch_deg"] = float(os.environ["SPATIALWORLD_R1_CAM_PITCH_DEG"])
    if os.environ.get("SPATIALWORLD_R1_CAM_FP_MAX_PITCH_DEG"):
        raw_max_p = os.environ["SPATIALWORLD_R1_CAM_FP_MAX_PITCH_DEG"].strip().lower()
        cfg["fp_max_pitch_deg"] = None if raw_max_p in {"none", "inf", ""} else float(raw_max_p)
    return cfg


def resolve_case_camera_cfg(
    base_cfg: Dict[str, Any],
    case_id: str,
    case: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return per-case camera settings with depth, perspective, and indoor calibration."""
    table = base_cfg.get("_depth_table") or {}
    cfg = dict(base_cfg)
    persp = str(((case or {}).get("settings") or {}).get("perspective", "first_person")).lower()
    scene_env = str((((case or {}).get("settings") or {}).get("scene") or {}).get("environment", "")).lower()
    is_indoor = scene_env == "indoor"
    is_tp = persp == "third_person"
    d_p25 = float(table[str(case_id)]["p25"]) if str(case_id) in table else 0.55
    d_lo = float(base_cfg.get("depth_p25_low", 0.27))
    d_hi = float(base_cfg.get("depth_p25_high", 0.84))
    alpha = float(np.clip((d_p25 - d_lo) / max(d_hi - d_lo, 1e-6), 0.0, 1.0))
    if is_tp:
        cfg["yaw_deg"] = 1.75
        cfg["pitch_deg"] = 1.45
        fwd = 0.052 + alpha * (0.068 - 0.052)
        if is_indoor:
            fwd = min(fwd, 0.062)
        cfg["forward_speed"] = fwd
        cfg["strafe_speed"] = 0.050 if is_indoor else max(0.054, 0.88 * fwd)
        cfg["backward_speed"] = 0.050 if is_indoor else max(0.052, 0.85 * fwd)
        cfg["orbit_radius"] = fwd / float(np.deg2rad(cfg["yaw_deg"]))
    else:
        cfg["yaw_deg"] = 2.25
        cfg["pitch_deg"] = 1.85
        fwd = 0.058 + alpha * (0.082 - 0.058)
        if is_indoor:
            fwd = min(fwd, 0.072)
        cfg["forward_speed"] = fwd
        if is_indoor:
            cfg["strafe_speed"] = 0.044 if d_p25 < 0.42 else 0.050
            cfg["backward_speed"] = 0.052
        else:
            cfg["strafe_speed"] = max(0.062, 0.90 * fwd)
            cfg["backward_speed"] = max(0.058, 0.85 * fwd)
        cfg["orbit_radius"] = fwd / float(np.deg2rad(cfg["yaw_deg"]))
    cfg["case_d_p25"] = d_p25
    cfg["scene_env"] = scene_env or "unknown"
    cfg["case_persp"] = persp
    return cfg


def adapt_motions(motions: List[Dict[str, float]], cam_cfg: Dict[str, Any]) -> List[Dict[str, float]]:
    """Rescale reference poses.py per-latent motions to the active camera profile."""
    fwd_scale = float(cam_cfg["forward_speed"]) / float(FORWARD_SPEED)
    strafe_speed = float(cam_cfg.get("strafe_speed", cam_cfg["forward_speed"]))
    back_speed = float(cam_cfg.get("backward_speed", cam_cfg["forward_speed"]))
    strafe_scale = strafe_speed / float(FORWARD_SPEED)
    back_scale = back_speed / float(FORWARD_SPEED)
    yaw_scale = float(np.deg2rad(cam_cfg["yaw_deg"])) / float(YAW_SPEED)
    pitch_scale = float(np.deg2rad(cam_cfg["pitch_deg"])) / float(PITCH_SPEED)
    if (
        abs(fwd_scale - 1.0) < 1e-12
        and abs(strafe_scale - 1.0) < 1e-12
        and abs(back_scale - 1.0) < 1e-12
        and abs(yaw_scale - 1.0) < 1e-12
        and abs(pitch_scale - 1.0) < 1e-12
    ):
        return motions
    out: List[Dict[str, float]] = []
    for mv in motions:
        scaled: Dict[str, float] = {}
        if "forward" in mv:
            val = float(mv["forward"])
            scaled["forward"] = val * (fwd_scale if val >= 0.0 else back_scale)
        if "right" in mv:
            scaled["right"] = float(mv["right"]) * strafe_scale
        if "yaw" in mv:
            scaled["yaw"] = float(mv["yaw"]) * yaw_scale
        if "pitch" in mv:
            scaled["pitch"] = float(mv["pitch"]) * pitch_scale
        out.append(scaled)
    return out


def build_opencv_c2w_trajectory(
    motions: List[Dict[str, float]],
    perspective: str,
    *,
    orbit_radius: Optional[float] = None,
    fp_max_pitch_deg: Optional[float] = None,
) -> np.ndarray:
    """Convert WBench per-latent motions to proper OpenCV camera-to-world [T, 4, 4] (det(R) = +1)."""
    if perspective == "first_person":
        poses = []
        T = np.eye(4, dtype=np.float64)
        poses.append(T.copy())
        pitch_acc = 0.0
        max_pitch_rad = None if fp_max_pitch_deg is None else float(np.deg2rad(fp_max_pitch_deg))
        for mv in motions:
            if "yaw" in mv:
                T[:3, :3] = T[:3, :3] @ _rot_y(mv["yaw"])
            if "pitch" in mv:
                dp = float(mv["pitch"])
                if max_pitch_rad is not None:
                    new_pitch = float(np.clip(pitch_acc + dp, -max_pitch_rad, max_pitch_rad))
                    dp = new_pitch - pitch_acc
                    pitch_acc = new_pitch
                if dp != 0.0:
                    T[:3, :3] = T[:3, :3] @ _rot_x(dp)
            fwd = mv.get("forward", 0.0)
            rgt = mv.get("right", 0.0)
            if fwd != 0.0 or rgt != 0.0:
                T[:3, 3] += T[:3, :3] @ np.array([rgt, 0.0, fwd], dtype=np.float64)
            poses.append(T.copy())
        return np.stack(poses, axis=0)

    radius = float(ORBIT_RADIUS if orbit_radius is None else orbit_radius)
    az = np.pi
    el = 0.0
    char_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def _cam_pose() -> np.ndarray:
        cx = char_pos[0] + radius * np.cos(el) * np.sin(az)
        cy = char_pos[1] - radius * np.sin(el)
        cz = char_pos[2] + radius * np.cos(el) * np.cos(az)
        pos = np.array([cx, cy, cz], dtype=np.float64)
        fwd = char_pos - pos
        fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
        right = np.cross(fwd, world_up)
        right = right / (np.linalg.norm(right) + 1e-8)
        down = np.cross(fwd, right)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = right
        T[:3, 1] = down
        T[:3, 2] = fwd
        T[:3, 3] = pos
        return T

    poses = [_cam_pose()]
    for mv in motions:
        if "yaw" in mv:
            az += mv["yaw"]
        if "pitch" in mv:
            el = float(np.clip(el - mv["pitch"], np.deg2rad(-60.0), np.deg2rad(60.0)))
        fwd = mv.get("forward", 0.0)
        rgt = mv.get("right", 0.0)
        if fwd != 0.0 or rgt != 0.0:
            cf = np.array([-np.sin(az), 0.0, -np.cos(az)], dtype=np.float64)
            cr = np.array([-np.cos(az), 0.0, np.sin(az)], dtype=np.float64)
            char_pos = char_pos + cf * fwd + cr * rgt
        poses.append(_cam_pose())
    return np.stack(poses, axis=0)


def _cover_crop_1344x768(img_path: str) -> np.ndarray:
    im = Image.open(img_path).convert("RGB")
    sw, sh = im.size
    tw, th = 1344, 768
    scale = max(tw / sw, th / sh)
    rw = max(tw, round(sw * scale))
    rh = max(th, round(sh * scale))
    left = max(0, (rw - tw) // 2)
    top = max(0, (rh - th) // 2)
    if (sw, sh) != (rw, rh):
        im = im.resize((rw, rh), Image.Resampling.LANCZOS)
    if (rw, rh) != (tw, th):
        im = im.crop((left, top, left + tw, top + th))
    return np.asarray(im, dtype=np.uint8)


_OFFSCREEN_SENTENCE_RE = re.compile(
    r"^(beyond|behind|further\s+(left|right|ahead|back)|to\s+the\s+(far\s+)?(left|right)|"
    r"on\s+the\s+(far\s+)?(left|right)|out\s+of\s+view|outside\s+the\s+current\s+view|"
    r"farther\b|around\s+the\s+corner|off\s+to\s+the)",
    re.IGNORECASE,
)
_OFFSCREEN_OR_META_RE = re.compile(
    r"\b(beyond\s+the\s+current\s+view|behind\s+the\s+(viewer|camera)|"
    r"adjacent\s+(aisle|room|hall)|perpendicular\s+aisle|branches\s+off|"
    r"leads\s+to\s+the|opens\s+into|first-person|eye\s+level|\bviewer\b|"
    r"camera\s+is\s+positioned|no\s+visible\s+character)\b",
    re.IGNORECASE,
)
_BYSTANDER_SENT_RE = re.compile(
    r"\b(shopper|shoppers|visitor|visitors|people|pedestrian|pedestrians|"
    r"customer|customers|student|students|passerby|passersby|passers-by|"
    r"crowd|crowds|tourist|tourists|diner|diners|patron|patrons|worker|workers)\b",
    re.IGNORECASE,
)
_BYSTANDER_CLAUSE_RE = re.compile(
    r"(?:,\s*(?:and|with)\s+|\s+(?:and|with)\s+)[^,.]*?"
    r"\b(?:shopper|shoppers|visitor|visitors|people|pedestrian|pedestrians|"
    r"customer|customers|student|students|passerby|passersby|passers-by|crowd|crowds)\b"
    r"[^.]*",
    re.IGNORECASE,
)


def _strip_bystanders(sent: str) -> str:
    """Remove bystander-people clauses while keeping the rest of a static scene sentence intact."""
    cleaned = _BYSTANDER_CLAUSE_RE.sub("", sent).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;])", r"\1", cleaned)
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    if _BYSTANDER_SENT_RE.search(cleaned):
        return ""
    return cleaned


_OVERHEAD_OR_GROUND_RE = re.compile(
    r"\b(directly\s+overhead|high\s+above|above,|far\s+below|lower\s+down|"
    r"higher\s+up|milky\s+way|constellations?|coffered\s+ceiling|vaulting|"
    r"ocean\s+surface\s+above|canopy\s+above|sky\s+overhead)\b",
    re.IGNORECASE,
)
_FP_PROP_RE = re.compile(
    r"\b(flashlight|lightsaber|katana|blade|handlebar|steering\s+wheel|"
    r"dashboard|windshield|cockpit|paraglider|diving\s+mask|goggles|"
    r"shopping\s+cart|beak)\b",
    re.IGNORECASE,
)


def _clean_env_prompt(
    env: str,
    max_words: int = 42,
    keep_vertical_cues: bool = False,
) -> str:
    """Keep static visible-scene sentences without offscreen, meta-POV, or bystander-people triggers."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", env.strip()) if s.strip()]
    kept: List[str] = []
    extra_vertical: List[str] = []
    for s in sents:
        if _OFFSCREEN_SENTENCE_RE.search(s) or _OFFSCREEN_OR_META_RE.search(s):
            continue
        s_clean = _strip_bystanders(s)
        if not s_clean:
            continue
        is_vert = bool(_OVERHEAD_OR_GROUND_RE.search(s_clean))
        if not kept or len((" ".join(kept) + " " + s_clean).split()) <= max_words:
            kept.append(s_clean)
        elif keep_vertical_cues and is_vert and len(extra_vertical) < 1:
            extra_vertical.append(s_clean)
    if extra_vertical:
        kept.extend(extra_vertical)
    if not kept and sents:
        fallback = _strip_bystanders(sents[0])
        kept = [fallback or sents[0]]
    return " ".join(kept)


def _clean_fp_char_and_props(case: Dict[str, Any]) -> str:
    """Preserve genuine first-person foreground props (cockpit, cart, flashlight, mask) without dummy 'viewer' text or duplicates."""
    parts: List[str] = []
    seen_tokens: set[str] = set()

    def _add_unique(sent: str) -> None:
        toks = set(re.findall(r"[a-z]{4,}", sent.lower()))
        # Skip if >60% of content words already covered by existing prop sentence
        if toks and seen_tokens and len(toks & seen_tokens) / len(toks) > 0.6:
            return
        seen_tokens.update(toks)
        parts.append(sent)

    char = (case.get("character_prompt") or "").strip()
    cl = char.lower().rstrip(".")
    if char and cl not in ("", "first-person viewer"):
        cleaned = re.sub(r"^first-person\s+viewer\s+(?:as\s+a\s+[^,]+,\s*)?", "", char, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\bA\s+first-person\s+shopper\b", "A shopper", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bfirst-person\b", "", cleaned, flags=re.IGNORECASE).strip(" ,.")
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        if cleaned:
            _add_unique(cleaned[0].upper() + cleaned[1:] + ("" if cleaned.endswith(".") else "."))

    persp_p = (case.get("perspective_prompt") or "").strip()
    if persp_p and _FP_PROP_RE.search(persp_p):
        for s in re.split(r"(?<=[.!?])\s+", persp_p):
            sl = s.lower()
            if "no visible" in sl or "no prominently" in sl or ("first-person" in sl and not _FP_PROP_RE.search(s)):
                continue
            if _FP_PROP_RE.search(s):
                m = re.search(r"\b(?:with|through)\s+([^.]+)", s, re.IGNORECASE)
                if m and _FP_PROP_RE.search(m.group(1)):
                    prop = m.group(1).strip().rstrip(".")
                    _add_unique(f"Visible in foreground: {prop}.")
                else:
                    s2 = re.sub(r"^(?:first-person\s+(?:view|pov)\s+)", "", s, flags=re.IGNORECASE).strip(" ,")
                    if s2:
                        _add_unique(s2[0].upper() + s2[1:])
    return " ".join(parts).strip()


def _neutral_scene_tag(case: Dict[str, Any]) -> str:
    """Return a concise, object-neutral 5-12 word setting/style tag for win_idx >= 1."""
    settings = case.get("settings") or {}
    sc = settings.get("scene") or {}
    name = str(sc.get("name") or "").replace("_", " ").strip()
    env = str(sc.get("environment") or "").strip()
    attr = str(sc.get("attribute") or "").strip()
    env_txt = case.get("environment_prompt") or ""
    style_hint = ""
    m_st = re.search(
        r"\b(oil[- ]painting|pencil sketch|ink wash(?:\s+painting)?|cartoon|watercolor|anime|cg rendered)\s+style\b",
        env_txt,
        re.IGNORECASE,
    )
    if m_st:
        style_hint = f" in {m_st.group(1).lower()} style"
    if name:
        prefix = f"{attr} {env} ".strip() if attr and env else (env or attr)
        return f"A {prefix} {name} scene{style_hint}.".replace("  ", " ").strip()
    return _clean_env_prompt(env_txt, max_words=16)


def _clean_subject_anchor(case: Dict[str, Any], include_motion: bool = True) -> str:
    """Return a clean subject description for third_person without directional facing cliches."""
    persp = (case.get("settings") or {}).get("perspective", "first_person")
    if persp != "third_person":
        return ""
    if include_motion:
        char = case.get("character_prompt", "").strip()
        if char and "first-person" not in char.lower() and "camera" not in char.lower():
            return char
    subj = ((case.get("settings") or {}).get("subject") or {}).get("desc", "").strip()
    if not subj:
        return ""
    subj = re.sub(r"^(?:the\s+main\s+subject\s+is\s+)", "", subj, flags=re.IGNORECASE).strip()
    subj = subj.rstrip(".,")
    return (subj[0].upper() + subj[1:] + ".") if subj else ""


def _has_vertical_pitch(case: Dict[str, Any]) -> bool:
    for it in case.get("interactions") or []:
        act = str(it.get("action", "")).lower()
        if "up" in act or "down" in act:
            return True
    return False


def _build_caption(case: Optional[Dict[str, Any]], win_idx: int = 0) -> str:
    """Build the balanced_v5 caption for a WBench case."""
    mode = os.environ.get("SPATIALWORLD_R1_PROMPT_MODE", "balanced_v5").strip().lower()
    if mode != "balanced_v5":
        raise ValueError(f"Unsupported SPATIALWORLD_R1_PROMPT_MODE={mode!r}; expected 'balanced_v5'")
    if not case:
        return ""
    persp = (case.get("settings") or {}).get("perspective", "first_person")
    if persp == "first_person":
        if win_idx == 0:
            env_clean = _clean_env_prompt(
                case.get("environment_prompt", ""),
                max_words=45,
                keep_vertical_cues=_has_vertical_pitch(case),
            )
            parts: List[str] = [env_clean] if env_clean else []
            fp_props = _clean_fp_char_and_props(case)
            if fp_props:
                parts.append(fp_props)
            return " ".join(parts).strip()
        tag = _neutral_scene_tag(case)
        fp_props = _clean_fp_char_and_props(case)
        return f"{tag} {fp_props}".strip() if fp_props else tag
    # third_person: concrete env anchor + subject anchor across all windows
    max_env_words = 42 if win_idx == 0 else 28
    env_clean = _clean_env_prompt(case.get("environment_prompt", ""), max_words=max_env_words)
    parts = [env_clean] if env_clean else []
    subj_str = _clean_subject_anchor(case, include_motion=(win_idx == 0))
    if subj_str:
        parts.append(subj_str)
    return " ".join(parts).strip()



def is_official_wbench_case(case: Dict[str, Any]) -> bool:
    """Identify a raw WBench case that needs conversion from navigation interactions."""
    return "c2w" not in case and "interactions" in case


def prepare_wbench_case(case: Dict[str, Any], wbench_root: str | Path) -> Dict[str, Any]:
    """Convert an official WBench case into image, per-frame trajectory, and prompt inputs."""
    root = Path(wbench_root)
    if case.get("image_path"):
        image_path = root / case["image_path"]
    else:
        initial_image = (case.get("settings") or {}).get("initial_image")
        if not initial_image:
            raise ValueError(f"WBench case {case.get('id')} has no settings.initial_image")
        image_path = root / "data" / initial_image
    if not image_path.is_file():
        raise FileNotFoundError(f"WBench case {case.get('id')}: initial image not found: {image_path}")

    if not case.get("interactions"):
        raise ValueError(f"WBench case {case.get('id')} has no interactions")
    nav = case_to_navigation(case, duration=4.0)
    motions, total_latents = navigation_to_motions(nav["navigation"], nav["chunk_length"])
    video_length = (total_latents - 1) * TEMPORAL_COMPRESSION + 1

    cam_cfg = resolve_case_camera_cfg(resolve_camera_profile(), str(case["id"]), case)
    motions = adapt_motions(motions, cam_cfg)
    c2w_lat = build_opencv_c2w_trajectory(
        motions,
        perspective=nav["perspective"],
        orbit_radius=cam_cfg["orbit_radius"],
        fp_max_pitch_deg=cam_cfg["fp_max_pitch_deg"],
    )
    sample_t = np.linspace(0.0, float(len(c2w_lat) - 1), int(video_length), dtype=np.float64)
    c2w_px = _interpolate_se3(c2w_lat, sample_t)
    return {
        "image_path": image_path,
        "c2w": c2w_px,
        "video_length": int(video_length),
        "prompt": _build_caption(case, win_idx=0),
    }


def load_wbench_image(image_path: str | Path) -> Image.Image:
    """Resize and center-crop an official WBench image to 1344x768."""
    return Image.fromarray(_cover_crop_1344x768(str(image_path)), mode="RGB")
