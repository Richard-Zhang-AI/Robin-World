"""Build small, reproducible raw-WDS inputs for H3 audio/camera demos."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spatialworld_r1_wm.errors import DataContractError

from .camera import WAN_FIXED_CX, WAN_FIXED_CY, WAN_FIXED_FX, WAN_FIXED_FY

PIXEL_FRAMES = 158
FPS = 24


def _piecewise(points: Sequence[Sequence[float]], frame_count: int = PIXEL_FRAMES) -> np.ndarray:
    """Interpolate normalized-time keyframes into one value per video frame."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] < 2:
        raise DataContractError("trajectory keyframes must be [[time, value], ...]")
    times = values[:, 0]
    if times[0] != 0 or times[-1] != 1 or np.any(np.diff(times) <= 0):
        raise DataContractError("trajectory keyframe times must increase exactly from 0 to 1")
    return np.interp(np.linspace(0, 1, frame_count), times, values[:, 1])


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Return an OpenCV-style camera-to-world rotation from radians."""

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=np.float64)
    rx = np.asarray(((1, 0, 0), (0, cp, -sp), (0, sp, cp)), dtype=np.float64)
    rz = np.asarray(((cr, -sr, 0), (sr, cr, 0), (0, 0, 1)), dtype=np.float64)
    return ry @ rx @ rz


def camera_trajectory(spec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Materialize a checked 158-frame absolute C2W track and fixed intrinsics."""

    required = ("x", "y", "z", "yaw", "pitch", "roll")
    tracks: dict[str, np.ndarray] = {}
    for name in required:
        raw = spec.get(name, [[0, 0], [1, 0]])
        if not isinstance(raw, Sequence):
            raise DataContractError(f"camera.{name} must be a keyframe sequence")
        tracks[name] = _piecewise(raw)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], PIXEL_FRAMES, axis=0)
    for index in range(PIXEL_FRAMES):
        poses[index, :3, :3] = _rotation(
            math.radians(float(tracks["yaw"][index])),
            math.radians(float(tracks["pitch"][index])),
            math.radians(float(tracks["roll"][index])),
        ).astype(np.float32)
        poses[index, :3, 3] = (
            tracks["x"][index],
            tracks["y"][index],
            tracks["z"][index],
        )
    # All demo trajectories are first-frame relative by construction. Enforce
    # this so edits to the YAML cannot silently rotate the visual anchor.
    if not np.array_equal(poses[0], np.eye(4, dtype=np.float32)):
        raise DataContractError("every demo camera track must begin at the identity pose")
    if not np.isfinite(poses).all() or float(np.max(np.abs(poses[:, :3, 3]))) > 20:
        raise DataContractError("demo camera track exceeds H3's finite 20-unit guard")
    intrinsics = np.zeros((PIXEL_FRAMES, 3, 3), dtype=np.float32)
    intrinsics[:, 0, 0] = WAN_FIXED_FX
    intrinsics[:, 1, 1] = WAN_FIXED_FY
    intrinsics[:, 0, 2] = WAN_FIXED_CX
    intrinsics[:, 1, 2] = WAN_FIXED_CY
    intrinsics[:, 2, 2] = 1
    return poses, intrinsics


def _run(command: Sequence[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        detail = result.stderr[-3000:].strip()
        raise DataContractError(f"command failed ({result.returncode}): {detail}")


def _encode_anchor_video(anchor: Path, destination: Path) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise DataContractError("preparing H3 demo data requires ffmpeg")
    _run(
        [
            executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-i",
            str(anchor),
            "-frames:v",
            str(PIXEL_FRAMES),
            "-vf",
            "scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "12",
            "-movflags",
            "+faststart",
            "-y",
            str(destination),
        ]
    )


def _tar_add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    archive.addfile(info, io.BytesIO(payload))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _npz_bytes(poses: np.ndarray, intrinsics: np.ndarray) -> bytes:
    payload = io.BytesIO()
    np.savez(payload, camera_c2w=poses, camera_K=intrinsics)
    return payload.getvalue()


def _load_plan(path: Path) -> Mapping[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataContractError(f"cannot load H3 demo plan {path}: {exc}") from exc
    if not isinstance(value, Mapping) or value.get("schema") != "spatialworld_r1_wm.h3-audio-demos.v1":
        raise DataContractError("H3 demo plan must use schema spatialworld_r1_wm.h3-audio-demos.v1")
    return value


def prepare_demo_data(
    plan_path: str | Path, assets_dir: str | Path, output_root: str | Path
) -> Path:
    """Create a raw-WDS shard and index, publishing ``COMPLETE.json`` last."""

    plan_file = Path(plan_path).resolve()
    asset_root = Path(assets_dir).resolve()
    output = Path(output_root).resolve()
    if output.exists() or output.is_symlink():
        raise DataContractError(f"H3 demo raw output already exists: {output}")
    plan = _load_plan(plan_file)
    raw_anchors = plan.get("anchors")
    raw_cases = plan.get("cases")
    if not isinstance(raw_anchors, Mapping) or not isinstance(raw_cases, Sequence):
        raise DataContractError("H3 demo plan requires anchors and cases")
    if len(raw_cases) < 1:
        raise DataContractError("H3 demo plan contains no cases")

    anchors: dict[str, Path] = {}
    for name, declaration in raw_anchors.items():
        if not isinstance(name, str) or not isinstance(declaration, Mapping):
            raise DataContractError("H3 demo anchor declarations must be mappings")
        relative = declaration.get("file")
        expected = str(declaration.get("sha256", "")).lower()
        candidate = (asset_root / str(relative)).resolve()
        if candidate.parent != asset_root or not candidate.is_file():
            raise DataContractError(f"missing or non-local H3 demo anchor: {relative!r}")
        if len(expected) != 64 or _sha256(candidate) != expected:
            raise DataContractError(f"H3 demo anchor digest mismatch: {relative!r}")
        anchors[name] = candidate

    output.mkdir(parents=True)
    working = output / ".working"
    working.mkdir()
    shard_path = output / "raw-demos.tar"
    index_path = output / "raw-index.jsonl"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        encoded_videos: dict[str, bytes] = {}
        for anchor_name, anchor_path in anchors.items():
            video_path = working / f"{anchor_name}.mp4"
            _encode_anchor_video(anchor_path, video_path)
            encoded_videos[anchor_name] = video_path.read_bytes()

        with tarfile.open(shard_path.with_suffix(".tar.partial"), "w:") as archive:
            for anchor_name, payload in encoded_videos.items():
                _tar_add_bytes(archive, f"anchors/{anchor_name}.mp4", payload)
            for raw_case in raw_cases:
                if not isinstance(raw_case, Mapping):
                    raise DataContractError("each H3 demo case must be a mapping")
                case_id = str(raw_case.get("id", "")).strip()
                anchor_name = str(raw_case.get("anchor", "")).strip()
                prompt = str(raw_case.get("prompt", "")).strip()
                if not case_id or case_id in seen or anchor_name not in anchors or not prompt:
                    raise DataContractError(f"invalid or duplicate H3 demo case: {case_id!r}")
                seen.add(case_id)
                camera = raw_case.get("camera")
                if not isinstance(camera, Mapping):
                    raise DataContractError(f"H3 demo case {case_id!r} lacks camera keyframes")
                poses, intrinsics = camera_trajectory(camera)
                camera_member = f"cases/{case_id}.camera.npz"
                manifest_member = f"cases/{case_id}.manifest.json"
                manifest = {
                    "schema": "spatialworld_r1_wm.h3-audio-demo-sample.v1",
                    "source_sample_id": case_id,
                    "video": {"fps": FPS, "num_frames": PIXEL_FRAMES},
                    "prompt": {"text": prompt},
                    "metadata": {
                        "scene": str(raw_case.get("scene", case_id)),
                        "priority": str(raw_case.get("priority", "normal")),
                        "camera_intent": str(raw_case.get("camera_intent", "")),
                        "audio_targets": list(raw_case.get("audio_targets", [])),
                    },
                }
                _tar_add_bytes(archive, camera_member, _npz_bytes(poses, intrinsics))
                _tar_add_bytes(
                    archive,
                    manifest_member,
                    (json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n").encode(),
                )
                rows.append(
                    {
                        "sample_id": case_id,
                        "key": case_id,
                        "shard": shard_path.name,
                        "video_member": f"anchors/{anchor_name}.mp4",
                        "camera_member": camera_member,
                        "manifest_member": manifest_member,
                        "caption": prompt,
                        "dataset": "omniwm-h3-audio-demos-v1",
                        "epoch_repeats": 1,
                        "num_frames": PIXEL_FRAMES,
                        "fps": FPS,
                        "start_frame": 0,
                        "source_frame_indices": list(range(PIXEL_FRAMES)),
                    }
                )
        os.replace(shard_path.with_suffix(".tar.partial"), shard_path)
        index_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        shard_bytes = shard_path.read_bytes()
        complete = {
            "schema": "spatialworld_r1_wm.h3-audio-demo-raw-complete.v1",
            "cases": len(rows),
            "fps": FPS,
            "pixel_frames": PIXEL_FRAMES,
            "duration_seconds": PIXEL_FRAMES / FPS,
            "plan": str(plan_file),
            "plan_sha256": _sha256(plan_file),
            "shard": shard_path.name,
            "shard_size": len(shard_bytes),
            "shard_sha256": hashlib.sha256(shard_bytes).hexdigest(),
            "shard_md5_b64": base64.b64encode(hashlib.md5(shard_bytes).digest()).decode(),
        }
        (output / "COMPLETE.json").write_text(
            json.dumps(complete, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    finally:
        shutil.rmtree(working, ignore_errors=True)
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--output-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = prepare_demo_data(args.plan, args.assets_dir, args.output_root)
    print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["FPS", "PIXEL_FRAMES", "camera_trajectory", "main", "prepare_demo_data"]
