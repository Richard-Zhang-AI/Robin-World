"""OmniWorld-Game (local mirror): PNG frames in ``*_rgb_*.tar.gz`` + per-split cameras.

Camera convention follows the official loader (``scripts/utils.py``):
quaternions are ``(w,x,y,z)`` and, with ``trans``, form OpenCV world-to-camera
matrices; intrinsics are pixel-space ``focals/cx/cy`` on the 1280×720 frame;
metric scale multiplies the camera-to-world translation.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ...config import PrepareConfig
from ...contracts import H3_HEIGHT, H3_PIXEL_FRAMES, H3_WIDTH
from ...geometry.camera import invert_se3, normalize_intrinsics_after_cover_crop
from .base import RawClip


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rot = np.empty(q.shape[:-1] + (3, 3))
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


def _metric_scales(csv_path: str) -> dict[str, float]:
    scales: dict[str, float] = {}
    if not csv_path:
        return scales
    with open(csv_path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                scales[row["UID"]] = float(row["Metric Scale"])
            except (KeyError, ValueError):
                continue
    return scales


def _read_others(path: Path) -> tuple[dict, dict[str, dict], dict[str, dict], float]:
    split_info: dict = {}
    cameras: dict[str, dict] = {}
    texts: dict[str, dict] = {}
    fps = 24.0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name
            if name == "split_info.json":
                split_info = json.load(archive.extractfile(member))
            elif name.startswith("camera/split_") and name.endswith(".json"):
                cameras[Path(name).stem] = json.load(archive.extractfile(member))
            elif name.startswith("text/") and name.endswith(".json"):
                texts[Path(name).stem] = json.load(archive.extractfile(member))
            elif name == "fps.txt":
                text = archive.extractfile(member).read().decode(errors="replace")
                for token in text.replace(":", " ").split():
                    try:
                        fps = float(token)
                        break
                    except ValueError:
                        continue
    return split_info, cameras, texts, fps


def _caption_for(texts: dict[str, dict], first: int, last: int) -> str:
    best, overlap = "", -1
    for key, value in texts.items():
        try:
            lo, hi = (int(v) for v in key.split("_"))
        except ValueError:
            continue
        ov = min(hi, last) - max(lo, first)
        if ov > overlap:
            captions = value.get("captions", {})
            best = str(captions.get("Short_Caption") or captions.get("Background_Caption") or "")
            overlap = ov
    return best


def _load_frames(video_dir: Path, uid: str, frame_ids: list[int]) -> tuple[np.ndarray, int, int]:
    from PIL import Image

    wanted = {f"color/{i:06d}.png": n for n, i in enumerate(frame_ids)}
    frames: list[np.ndarray | None] = [None] * len(frame_ids)
    remaining = len(wanted)
    for tar_path in sorted(video_dir.glob(f"{uid}_rgb_*.tar.gz")):
        if remaining == 0:
            break
        with tarfile.open(tar_path, "r:gz") as archive:
            for member in archive:
                slot = wanted.get(member.name)
                if slot is None:
                    continue
                image = Image.open(io.BytesIO(archive.extractfile(member).read())).convert("RGB")
                frames[slot] = np.asarray(image, dtype=np.uint8)
                remaining -= 1
                if remaining == 0:
                    break
    if any(f is None for f in frames):
        missing = [frame_ids[i] for i, f in enumerate(frames) if f is None][:5]
        raise FileNotFoundError(f"OmniWorld {uid}: frames missing from rgb tars, e.g. {missing}")
    stack = np.stack(frames)
    return stack, stack.shape[2], stack.shape[1]


def _cover_crop(frames: np.ndarray) -> np.ndarray:
    from PIL import Image

    source_h, source_w = frames.shape[1:3]
    scale = max(H3_WIDTH / source_w, H3_HEIGHT / source_h)
    resized_w = max(H3_WIDTH, round(source_w * scale))
    resized_h = max(H3_HEIGHT, round(source_h * scale))
    left = max(0, (resized_w - H3_WIDTH) // 2)
    top = max(0, (resized_h - H3_HEIGHT) // 2)
    out = np.empty((frames.shape[0], H3_HEIGHT, H3_WIDTH, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        image = Image.fromarray(frame, mode="RGB")
        if image.size != (resized_w, resized_h):
            image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
        if image.size != (H3_WIDTH, H3_HEIGHT):
            image = image.crop((left, top, left + H3_WIDTH, top + H3_HEIGHT))
        out[index] = np.asarray(image, dtype=np.uint8)
    return out


def iter_omniworld_game(
    cfg: PrepareConfig, *, rank: int, world: int, skip: Callable[[str], bool] | None = None
) -> Iterator[RawClip]:
    root = Path(cfg.source_root)
    video_root = root / "videos" / "OmniWorld-Game"
    ann_root = root / "annotations" / "OmniWorld-Game"
    scales = _metric_scales(cfg.metadata_csv or str(root / "metadata" / "omniworld_game_metadata.csv"))
    uids = sorted(p.name for p in video_root.iterdir() if p.is_dir())
    emitted = 0
    ordinal = 0
    for uid in uids:
        if cfg.max_clips and emitted >= cfg.max_clips:
            return
        others = ann_root / uid / f"{uid}_others.tar.gz"
        if not others.is_file():
            continue
        split_info, cameras, texts, fps = _read_others(others)
        splits = split_info.get("split", [])
        taken = 0
        for split_idx, frame_ids in enumerate(splits):
            if taken >= max(1, cfg.clips_per_scene) or (cfg.max_clips and emitted >= cfg.max_clips):
                break
            if len(frame_ids) < max(cfg.min_split_frames, H3_PIXEL_FRAMES):
                continue
            if list(frame_ids[:H3_PIXEL_FRAMES]) != list(range(frame_ids[0], frame_ids[0] + H3_PIXEL_FRAMES)):
                continue
            cam = cameras.get(f"split_{split_idx}")
            if cam is None or len(cam.get("focals", [])) < H3_PIXEL_FRAMES:
                continue
            if cam.get("invalid_frame"):
                invalid = set(int(v) for v in cam["invalid_frame"])
                if invalid & set(range(H3_PIXEL_FRAMES)):
                    continue
            window = [int(v) for v in frame_ids[:H3_PIXEL_FRAMES]]
            w2c = np.repeat(np.eye(4)[None], H3_PIXEL_FRAMES, axis=0)
            w2c[:, :3, :3] = _quat_wxyz_to_rot(np.asarray(cam["quats"], dtype=np.float64)[:H3_PIXEL_FRAMES])
            w2c[:, :3, 3] = np.asarray(cam["trans"], dtype=np.float64)[:H3_PIXEL_FRAMES]
            c2w = invert_se3(w2c)
            scale = scales.get(uid)
            if scale is not None:
                c2w[:, :3, 3] *= scale
            if cfg.camera_prefilter:
                from ...models.sparse import camera_guard_violations

                if camera_guard_violations(c2w.astype(np.float32)):
                    continue
            taken += 1
            emitted += 1
            ordinal += 1
            if (ordinal - 1) % world != rank:
                continue
            sample_id = f"omniworld_game__{uid}__split{split_idx}__f{window[0]}"
            if skip is not None and skip(sample_id):
                continue
            frames_src, src_w, src_h = _load_frames(video_root / uid, uid, window)
            K_pix = np.repeat(np.eye(3)[None], H3_PIXEL_FRAMES, axis=0)
            focals = np.asarray(cam["focals"], dtype=np.float64)[:H3_PIXEL_FRAMES]
            K_pix[:, 0, 0] = focals
            K_pix[:, 1, 1] = focals
            K_pix[:, 0, 2] = float(cam.get("cx", src_w / 2))
            K_pix[:, 1, 2] = float(cam.get("cy", src_h / 2))
            K = normalize_intrinsics_after_cover_crop(K_pix, src_w, src_h)
            yield RawClip(
                sample_id=sample_id,
                scene_id=f"omniworld_game__{uid}",
                episode_id=f"omniworld_game__{uid}__split{split_idx}",
                source="omniworld_game",
                frames=_cover_crop(frames_src),
                c2w=c2w.astype(np.float32),
                K=K.astype(np.float32),
                caption=_caption_for(texts, window[0], window[-1]),
                fps=float(fps),
                source_frame_indices=np.asarray(window, dtype=np.int64),
                translation_unit="meter" if scale is not None else "relative",
                meta={"uid": uid, "split": split_idx, "metric_scale": scale, "source_size": [src_w, src_h]},
            )
