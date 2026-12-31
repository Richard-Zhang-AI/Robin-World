"""Closed-loop camera feedback for discrete world-model observations."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import REPO_ROOT, ensure_runtime_paths, resolve_release_paths


def wrap_angle(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


def camera_error(target, actual) -> np.ndarray:
    d = np.asarray(target, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    d[0] = wrap_angle(d[0])
    return d


def correct_command(command, target, readback, gain: float = 0.85) -> list[float]:
    """b_cmd <- b_cmd + gain * (b_target - b_read)."""
    out = np.asarray(command, dtype=np.float64) + float(gain) * camera_error(target, readback)
    out[0] = wrap_angle(out[0])
    out[1] = float(np.clip(out[1], -89.0, 89.0))
    out[2] = float(np.clip(out[2], 5.0, 150.0))
    return [float(x) for x in out]


def to_pil(image: torch.Tensor) -> Image.Image:
    x = image.detach().float().cpu()
    if float(x.min()) < -0.05:
        x = (x + 1.0) * 0.5
    arr = (x.clamp(0, 1)[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).numpy()
    return Image.fromarray(arr)


def trajectory_camera(item: dict, frame: int) -> list[float]:
    from spatialworld_r1_state.understanding.world import camera_angles

    t = item["h3_tensors"]
    c2w = t["camera_c2w"].detach().cpu().float()
    k = t["camera_K"].detach().cpu().float()
    kf = k[frame:frame + 1] if k.ndim == 3 else k
    return [float(x) for x in camera_angles(c2w[frame:frame + 1], kf)[0].tolist()]


def corrected_item(item: dict, config, frame: int, command, initial_command) -> dict:
    """Apply a camera correction gradually along the trajectory, preserving the initial camera and translation."""
    from spatialworld_r1_state.geometry.camera import camera_features
    from spatialworld_r1_state.geometry.target_camera import rotation
    from spatialworld_r1_state.geometry.time_grid import build_timeline
    from spatialworld_r1_state.understanding.world import camera_angles

    if frame <= 0:
        raise ValueError("Feedback requires a query frame after the initial frame")
    out = dict(item)
    tensors = dict(item["h3_tensors"])
    orig_c2w, orig_k = tensors["camera_c2w"], tensors["camera_K"]
    c2w = orig_c2w.detach().cpu().double().clone()
    k = orig_k.detach().cpu().double().clone()
    if k.ndim == 2:
        k = k[None].repeat(len(c2w), 1, 1)
    angles = camera_angles(c2w, k).double().numpy()
    delta = camera_error(command, initial_command)
    poses = c2w.numpy().copy()
    ks = k.numpy().copy()
    for t in range(1, len(poses)):
        w = min(1.0, float(t) / float(frame))
        roll, pitch, vfov = angles[t]
        yaw = math.degrees(math.atan2(poses[t, 0, 2], poses[t, 2, 2]))
        new_roll = wrap_angle(roll + w * delta[0])
        new_pitch = float(np.clip(pitch + w * delta[1], -89.0, 89.0))
        new_vfov = float(np.clip(vfov + w * delta[2], 5.0, 150.0))
        # Preserve any deviation of the stored rotation from the Euler reconstruction.
        base = rotation(float(roll), float(pitch), yaw)
        changed = rotation(new_roll, new_pitch, yaw)
        poses[t, :3, :3] = changed @ base.T @ poses[t, :3, :3]
        scale = math.tan(math.radians(float(vfov)) / 2.0) / math.tan(math.radians(new_vfov) / 2.0)
        ks[t, 0, 0] *= scale
        ks[t, 1, 1] *= scale

    tensors["camera_c2w"] = torch.from_numpy(poses).to(device=orig_c2w.device, dtype=orig_c2w.dtype)
    new_k = torch.from_numpy(ks).to(device=orig_k.device, dtype=orig_k.dtype)
    tensors["camera_K"] = new_k
    timeline = build_timeline(float(item["fps"]), xattn_planes=config.bridge.xattn_planes)
    feats = camera_features(
        poses, ks, timeline.jepa_plane_frames, timeline.jepa_times,
        tuple(float(p) for p in config.jepa.time_periods),
    )
    for name, value in (
        ("plane_vectors", feats.plane_vectors),
        ("plucker", feats.plucker),
        ("time_feats", feats.time_features),
    ):
        old = item[name]
        out[name] = torch.from_numpy(value)[None].to(device=old.device, dtype=old.dtype)
    out["h3_tensors"] = tensors
    return out


@torch.no_grad()
def render_corrected(dw, row, frame: int, command, initial_command, *, steps: int, seed: int, pe, tags) -> torch.Tensor:
    world = dw.world
    item = world.item(row)
    item["h3_tensors"]["prompt_embeds"] = pe
    item["h3_tensors"]["text_token_tags"] = tags
    item = corrected_item(item, world.config, frame, command, initial_command)
    batch = world.h3_batch(item)
    packet = world.packet(item, world.predict(item))
    q = world.query(item, int(frame))
    lat = world.core.sample_sparse(
        batch, q, world_seed=int(seed), num_inference_steps=int(steps),
        state=packet, video_shift=float(world.config.render.sparse_video_shift),
    )
    return world.decode(lat[:, :, 0:1]).cpu()


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_cameras(image_paths: list[Path], work_dir: Path, paths, understanding_python: str) -> list[list[float]]:
    manifest = work_dir / "readback_input.json"
    output = work_dir / "readback_output.json"
    manifest.write_text(json.dumps([str(p.resolve()) for p in image_paths]))
    env = dict(os.environ)
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                 "GROUP_RANK", "TORCHELASTIC_RUN_ID"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    subprocess.run(
        [understanding_python, "-m", "spatialworld_r1.feedback",
         "--release-root", str(paths.release_root), "--input", str(manifest), "--output", str(output)],
        check=True, env=env,
    )
    values = json.loads(output.read_text())
    if len(values) != len(image_paths):
        raise RuntimeError("Camera readback returned an unexpected number of results")
    return values


def run_closed_loop(args, paths, store, rows, qframes, prefixes, device, out_dir: Path, psnr_ssim) -> list[dict]:
    from .discrete import SpatialWorldR1DiscreteWorld

    image_dir = out_dir / f"{args.store_name}.feedback.r{args.rank:02d}"
    image_dir.mkdir(parents=True, exist_ok=True)
    queries = []
    dw = SpatialWorldR1DiscreteWorld.load(device=device, paths=paths, store_root=store)
    for r in rows:
        sid = r["sample_id"]
        pe, tags = prefixes[sid]
        res = dw.query_sample(r, frames=qframes, steps=args.steps, seed=args.seed, prompt_embeds=pe, text_token_tags=tags)
        item = dw.world.item(r)
        for j, frame in enumerate(qframes):
            target = trajectory_camera(item, int(frame))
            p = image_dir / f"{sid}_{frame}_open.png"
            to_pil(res.images[j]).save(p)
            ps, ss = psnr_ssim(res.images[j].to(device), res.references[j].to(device))
            queries.append(dict(
                row=r, sample_id=sid, frame=int(frame), target=target, command=list(target),
                initial_command=list(target), image=p, open_psnr=ps, open_ssim=ss,
                reference=res.references[j].cpu(), history=[],
            ))
        del item, res
    del dw
    _free()

    initial_reads = read_cameras([q["image"] for q in queries], image_dir, paths, args.understanding_python)
    for q, read in zip(queries, initial_reads):
        q["open_readback"] = read
        q["readback"] = read

    for iteration in range(args.feedback_steps):
        for q in queries:
            q["command"] = correct_command(q["command"], q["target"], q["readback"], args.feedback_gain)
        dw = SpatialWorldR1DiscreteWorld.load(device=device, paths=paths, store_root=store)
        for q in queries:
            pe, tags = prefixes[q["sample_id"]]
            image = render_corrected(
                dw, q["row"], q["frame"], q["command"], q["initial_command"],
                steps=args.steps, seed=args.seed, pe=pe, tags=tags,
            )
            p = image_dir / f"{q['sample_id']}_{q['frame']}_closed{iteration + 1}.png"
            to_pil(image).save(p)
            q["image"] = p
            q["closed_psnr"], q["closed_ssim"] = psnr_ssim(image.to(device), q["reference"].to(device))
        del dw
        _free()
        reads = read_cameras([q["image"] for q in queries], image_dir, paths, args.understanding_python)
        for q, read in zip(queries, reads):
            q["readback"] = read
            q["history"].append(dict(command=list(q["command"]), readback=read))

    records = []
    for r in rows:
        sid = r["sample_id"]
        qs = [q for q in queries if q["sample_id"] == sid]
        frames = []
        for q in qs:
            frames.append(dict(
                frame=q["frame"],
                target=q["target"],
                open_readback=q["open_readback"],
                closed_readback=q["readback"],
                corrected_command=q["command"],
                open_error=np.abs(camera_error(q["target"], q["open_readback"])).tolist(),
                closed_error=np.abs(camera_error(q["target"], q["readback"])).tolist(),
                open_psnr=q["open_psnr"],
                open_ssim=q["open_ssim"],
                closed_psnr=q["closed_psnr"],
                closed_ssim=q["closed_ssim"],
                history=q["history"],
            ))
        records.append(dict(
            sample_id=sid,
            psnr_mean=round(float(np.mean([q["open_psnr"] for q in qs])), 3),
            ssim_mean=round(float(np.mean([q["open_ssim"] for q in qs])), 4),
            closed_psnr_mean=round(float(np.mean([q["closed_psnr"] for q in qs])), 3),
            closed_ssim_mean=round(float(np.mean([q["closed_ssim"] for q in qs])), 4),
            feedback=frames,
        ))
    return records


def summarize_feedback(rows: list[dict]) -> dict:
    frames = [f for r in rows for f in r["feedback"]]
    result = {"n_queries": len(frames)}
    for mode in ("open", "closed"):
        errors = np.asarray([f[f"{mode}_error"] for f in frames], dtype=np.float64)
        # Mean absolute roll and pitch error per query, in degrees.
        angular = errors[:, :2].mean(axis=1)
        result[f"{mode}_loop"] = dict(
            angular_mean_deg=round(float(angular.mean()), 4),
            angular_median_deg=round(float(np.median(angular)), 4),
            roll_mean_deg=round(float(errors[:, 0].mean()), 4),
            pitch_mean_deg=round(float(errors[:, 1].mean()), 4),
            vfov_mean_deg=round(float(errors[:, 2].mean()), 4),
            psnr_mean=round(float(np.mean([f[f"{mode}_psnr"] for f in frames])), 3),
            ssim_mean=round(float(np.mean([f[f"{mode}_ssim"] for f in frames])), 4),
        )
    return result


@torch.no_grad()
def _readback_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    paths = resolve_release_paths(release_root=args.release_root)
    ensure_runtime_paths()

    from cogt_v6_arch import cogt_memory_scope
    from spatialworld_r1_state.understanding.camera_text import QUESTIONS
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.train import dense_frame

    from .understanding import load_understanding_cogt

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = load_understanding_cogt(device=device, paths=paths, strict_tf_version=True)
    question, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
    out = []
    for p in json.loads(args.input.read_text()):
        with Image.open(p) as src:
            im = src.convert("RGB")
        pix, grid = model.vision_inputs([im])
        prefix = model.encode_prefix(pix, grid, hidden=False)
        frames = torch.stack([dense_frame(im)]) if model.geometry is not None else None
        view = model.build_clean_direct_view(pix, grid, images=frames, force_3d=True)
        prompt = model.image_block(model.image_tokens(grid)[0]) + question
        with cogt_memory_scope(model, None):
            _, estimates = model.generate_with_expected_decimals(prefix, [prompt], view=view, max_new_tokens=48)
        est = estimates[0]
        if est is None or len(est) != 3 or not all(math.isfinite(float(x)) for x in est):
            raise RuntimeError(f"Could not read camera parameters from {p}: {est}")
        out.append([float(x) for x in est])
    args.output.write_text(json.dumps(out))


if __name__ == "__main__":
    _readback_main()
