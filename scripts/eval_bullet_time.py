#!/usr/bin/env python3
"""Bullet-Time Evaluation & Case Visualization on Merged SpatialWM (Stage2+Memory 33B + Unified Understanding).

Supports SP=2 distributed rollout (`torch.distributed.run --standalone --nproc_per_node=2`) so
158-frame Stage2+Memory rollouts stay ~50-65 GiB/GPU and run fast across multi-GPU workers.
"""

from __future__ import annotations

import argparse
import gc
from datetime import timedelta
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialwm.bullet_time import (
    TriangleSurfaceRenderer,
    align_endpoint_return,
    apply_foreground_ray_stabilization,
    apply_visible_surface_finish,
    build_bullet_time_condition,
    run_bullet_time_rollout,
)
from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.generation import load_memory_generator
from spatialwm.understanding import encode_generation_conditioning, load_qwen_for_generation

BULLET_CAPTION = (
    "Bullet time from a real photograph. Time is completely frozen. The subject, its fine details, "
    "all background objects and shadows stay fixed in the same instant and pose. Only the camera "
    "moves smoothly closer, arcs around the subject, and returns to its starting viewpoint. Natural photographic texture."
)


# Only decoded rollouts have independent endpoints. The preview pins both to the anchor.
METRIC_PROTOCOL = "pilot-unblended-v2"
ARM_DESCRIPTIONS = {
    "stock": "Decoded stock rollout",
    "freeze_raw": "Decoded freeze-observed rollout (model_output.mp4)",
    "freeze_final": "Postprocessed, before endpoint blending. Reprojection is a compositing diagnostic only.",
}


def _finished(path: Path, seed: int) -> bool:
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    return record.get("protocol") == METRIC_PROTOCOL and record.get("seed") == seed


def discover_cases(data_root: Path) -> list[tuple[str, Path]]:
    base = data_root / "bullet_time_pilot"
    if not base.is_dir():
        base = data_root
    out = []
    for sub, group in (
        ("v36/real-short-20261124/sim", "v36"),
        ("v37/focus-short-20261124/sim", "v37"),
    ):
        if (base / sub).is_dir():
            for case_dir in sorted((base / sub).iterdir()):
                if (case_dir / "anchor.png").is_file() and (case_dir / "geometry.safetensors").is_file():
                    out.append((f"{group}_{case_dir.name}", case_dir))
    return out


def frame_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10.0 * math.log10((255.0 ** 2) / max(mse, 1e-12)))


def score_video(
    frames: np.ndarray,
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
    subject_box: tuple[int, int, int, int] | None,
    *,
    postprocessed: bool = False,
) -> dict[str, float | None]:
    if len(frames) != 158 or len(poses_c2w) != len(frames):
        raise ValueError("Expected 158 pilot frames and matching camera poses")
    h, w = anchor_rgb.shape[:2]
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, 0.0).astype(np.float32)
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    renderer = TriangleSurfaceRenderer(anchor_rgb, z, K_px)

    ret_mae = ret_psnr = None
    if not postprocessed:
        ret_mae = round(float(np.mean(np.abs(frames[0].astype(np.float32) - frames[-1].astype(np.float32)))), 3)
        ret_psnr = round(frame_psnr(frames[0], frames[-1]), 2)

    sample_idx = [20, 39, 58, 78, 98, 117, 138]
    bg_maes = []
    p_ren = None
    if subject_box is not None:
        l, t, r, b = subject_box
        prot = np.zeros((h, w), dtype=np.uint8)
        prot[t:b, l:r] = 255
        p_ren = TriangleSurfaceRenderer(np.repeat(prot[:, :, None], 3, axis=2), z, K_px)

    for fi in sample_idx:
        proj, seen = renderer.project(poses_c2w[fi])
        support = seen != 0
        if p_ren is not None:
            pm, _ = p_ren.project(poses_c2w[fi])
            support &= pm[..., 0] < 32
        if support.any():
            diff = np.abs(frames[fi].astype(np.float32) - proj.astype(np.float32))[support]
            bg_maes.append(float(diff.mean()))
    if not bg_maes:
        raise ValueError("No valid reprojection support for this case")
    return {
        "return_mae": ret_mae,
        "return_psnr": ret_psnr,
        "bg_reproj_mae": round(float(np.mean(bg_maes)), 3),
    }


def make_contact_sheet(
    out_path: Path,
    case_name: str,
    warped: np.ndarray,
    stock_frames: np.ndarray,
    raw_frames: np.ndarray,
    final_frames: np.ndarray,
    metrics: dict[str, Any],
) -> None:
    cols = [0, 39, 78, 117, 157]
    tw, th = 320, 183
    pad = 8
    header_h = 38
    label_w = 185
    W = label_w + len(cols) * (tw + pad) + pad
    H = header_h + 4 * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    st, rw, fn = metrics["stock"], metrics["freeze_raw"], metrics["freeze_final"]
    title = (
        f"SpatialWM Merged Bullet-Time | {case_name} | "
        f"Return MAE (stock vs raw): {st['return_mae']:.2f} vs {rw['return_mae']:.2f} | "
        f"BG Reproj MAE: {st['bg_reproj_mae']:.2f} -> {rw['bg_reproj_mae']:.2f} (raw) -> {fn['bg_reproj_mae']:.2f} (postprocessed)"
    )
    draw.text((12, 11), title, fill=(235, 240, 248))
    rows = [
        ("Projected Anchor\n(3D Depth Warp)", warped),
        ("Stock 33B\n(No Freeze Readout)", stock_frames),
        ("Bullet-Time Raw\n(ObservedSurface)", raw_frames),
        ("Postprocessed preview\n(endpoints aligned)", final_frames),
    ]
    for r_idx, (r_label, arr) in enumerate(rows):
        y = header_h + r_idx * (th + pad)
        draw.text((10, y + th // 2 - 14), r_label, fill=(210, 220, 235))
        for c_idx, f_idx in enumerate(cols):
            x = label_w + c_idx * (tw + pad)
            tile = Image.fromarray(arr[f_idx]).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x, y))
            draw.rectangle((x, y, x + 52, y + 18), fill=(12, 16, 22))
            draw.text((x + 5, y + 3), f"f={f_idx:03d}", fill=(255, 255, 255))
    canvas.save(out_path, quality=94)


def aggregate(out_dir: Path, n_cases: int, report_out: Path, *, case_names: set[str] | None = None) -> None:
    files = sorted((out_dir / "cases").glob("*/metrics.json"))
    if not n_cases or len(files) != n_cases:
        raise ValueError(f"Expected {n_cases} nonempty pilot cases, found {len(files)}")
    rows = [json.loads(p.read_text()) for p in files]
    if case_names is not None and {row["case"] for row in rows} != case_names:
        raise ValueError("Case IDs do not match the selected pilot cases")
    if any(r.get("protocol") != METRIC_PROTOCOL for r in rows) or len({r["seed"] for r in rows}) != 1:
        raise ValueError("Legacy or mixed pilot reports. Regenerate the cases using one seed.")
    summary = {"protocol": METRIC_PROTOCOL, "arms": ARM_DESCRIPTIONS, "n_cases": len(rows), "cases": rows, "mean": {}}
    for arm in ARM_DESCRIPTIONS:
        summary["mean"][arm] = {
            k: None if arm == "freeze_final" and k.startswith("return_")
            else round(float(np.mean([r[arm][k] for r in rows])), 3)
            for k in ("return_mae", "return_psnr", "bg_reproj_mae")
        }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["mean"], indent=2), flush=True)
    print(f"BULLET-TIME REPORT -> {report_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--worker-rank", type=int, default=0)
    ap.add_argument("--worker-world", type=int, default=8)
    ap.add_argument("--sp-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("SPATIALWM_H3_ATTENTION", "cudnn")
    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/bullet_time_eval")
    cases = discover_cases(paths.data_root or paths.release_root)
    if not cases:
        ap.error("No bullet-time pilot cases found under the data root")
    if args.aggregate:
        aggregate(out_dir, len(cases), paths.release_root / "reports/bullet_time_summary.json",
                  case_names={name for name, _ in cases})
        return

    my_cases = cases[args.worker_rank :: args.worker_world]
    if not my_cases:
        return

    sp_rank = 0
    if args.sp_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if not dist.is_initialized():
            # Rank 0 builds all Bullet-Time conditions before broadcasting.
            dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
        sp_rank = dist.get_rank()
        from spatialwm_backbone.backends.minimax_h3.distributed import init_sequence_parallel

        init_sequence_parallel(args.sp_size, timeout=timedelta(hours=6))
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    t0 = time.monotonic()

    # Pass 1 (sp_rank 0 only, then broadcast): Extract Layer-50 conditioning from imago_understanding_final_merged.pt
    conds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if sp_rank == 0:
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        for name, cdir in my_cases:
            pil = Image.open(cdir / "anchor.png").convert("RGB")
            conds[name] = encode_generation_conditioning(qwen, pil, BULLET_CAPTION)
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[bullet w{args.worker_rank:02d}] Qwen prefixes done ({len(my_cases)} cases) in {time.monotonic()-t0:.1f}s", flush=True)
    if args.sp_size > 1:
        obj = [conds]
        dist.broadcast_object_list(obj, src=0)
        conds = obj[0]
        dist.barrier()

    # Pass 1.5 (sp_rank 0 only): Build Bullet-Time conditions with ONLY VAE on GPU (avoids transformer CPU-offload RAM spikes)
    bt_cache: dict[str, dict[str, Any]] = {}
    if sp_rank == 0:
        from diffusers import AutoencoderKLMiniMaxH3

        vae_tmp = AutoencoderKLMiniMaxH3.from_pretrained(
            str(paths.vae_dir),
            subfolder="vae" if (paths.vae_dir / "vae/config.json").is_file() else None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        vae_tmp.set_attention_backend("_native_cudnn")
        vae_tmp.eval().requires_grad_(False)
        for name, cdir in my_cases:
            c_out = out_dir / "cases" / name
            if _finished(c_out / "metrics.json", args.seed):
                continue
            anchor_rgb = np.asarray(Image.open(cdir / "anchor.png").convert("RGB"))
            depth_m = np.load(cdir / "depth.npy")
            K_norm = np.load(cdir / "K.npy")
            cut = json.loads((cdir / "cut.json").read_text())
            sbox = tuple(cut["subject_box"]) if "subject_box" in cut else None
            geom = load_file(str(cdir / "geometry.safetensors"))
            poses_c2w = geom["camera_c2w"].numpy()
            bt_cond = build_bullet_time_condition(
                anchor_rgb, depth_m, K_norm, poses_c2w, vae_tmp, device=device, subject_box=sbox
            )
            bt_cache[name] = {
                "anchor_latents": bt_cond.anchor_latents,
                "reference_latents": bt_cond.reference_latents,
                "gate": bt_cond.gate,
                "camera_c2w": bt_cond.camera_c2w,
                "camera_K": bt_cond.camera_K,
                "warped_rgb": bt_cond.warped_rgb,
                "anchor_rgb": anchor_rgb,
                "depth_m": depth_m,
                "K_norm": K_norm,
                "poses_c2w": poses_c2w,
            }
        del vae_tmp
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[bullet w{args.worker_rank:02d}] Bullet-Time conditions built ({len(bt_cache)} cases)", flush=True)

    # Pass 2: Load unified Stage2+Memory 33B + clean VAE once and run paired stock vs freeze-observed
    bundle = load_memory_generator(device=device, paths=paths)
    for name, cdir in my_cases:
        c_out = out_dir / "cases" / name
        if _finished(c_out / "metrics.json", args.seed):
            continue
        c_out.mkdir(parents=True, exist_ok=True)
        bt_obj = [None]
        if sp_rank == 0:
            c = bt_cache[name]
            bt_obj[0] = {
                "anchor_latents": c["anchor_latents"],
                "reference_latents": c["reference_latents"],
                "gate": c["gate"],
                "camera_c2w": c["camera_c2w"],
                "camera_K": c["camera_K"],
            }
        if args.sp_size > 1:
            dist.broadcast_object_list(bt_obj, src=0)
            dist.barrier()
        btc = bt_obj[0]
        pe, tags = conds[name]

        stock_frames, _ = run_bullet_time_rollout(
            bundle,
            prompt_embeds=pe,
            text_token_tags=tags,
            anchor_latents=btc["anchor_latents"],
            camera_c2w=btc["camera_c2w"],
            camera_K=btc["camera_K"],
            mode="stock",
            seed=args.seed,
            sp_size=args.sp_size,
        )
        raw_frames, _ = run_bullet_time_rollout(
            bundle,
            prompt_embeds=pe,
            text_token_tags=tags,
            anchor_latents=btc["anchor_latents"],
            camera_c2w=btc["camera_c2w"],
            camera_K=btc["camera_K"],
            reference_latents=btc["reference_latents"],
            gate=btc["gate"],
            mode="freeze-observed",
            seed=args.seed,
            sp_size=args.sp_size,
        )
        if sp_rank == 0:
            assert stock_frames is not None and raw_frames is not None
            c = bt_cache[name]
            anchor_rgb, depth_m, K_norm, poses_c2w, warped_rgb = (
                c["anchor_rgb"],
                c["depth_m"],
                c["K_norm"],
                c["poses_c2w"],
                c["warped_rgb"],
            )
            prot_file = cdir / "protect.png"
            if not prot_file.is_file() and name == "v36_toytrain":
                alt = paths.release_root / "code/configs/toytrain_protect.png"
                if alt.is_file():
                    prot_file = alt
            prot_mask = np.asarray(Image.open(prot_file).convert("L")) if prot_file.is_file() else None
            final_frames, surf_stats = apply_visible_surface_finish(
                raw_frames, anchor_rgb, depth_m, K_norm, poses_c2w, protect_mask=prot_mask, subject_box=None
            )
            if prot_mask is None and name == "v37_kneeboard":
                cut = json.loads((cdir / "cut.json").read_text())
                sbox_fg = tuple(cut["subject_box"]) if "subject_box" in cut else None
                final_frames = apply_foreground_ray_stabilization(
                    final_frames, anchor_rgb, depth_m, K_norm, poses_c2w, case_name=name, subject_box=sbox_fg
                )
                surf_stats["foreground_stabilized"] = True
            m_rec = {
                "protocol": METRIC_PROTOCOL,
                "seed": args.seed,
                "arms": ARM_DESCRIPTIONS,
                "preview": {"file": "bullet_time.mp4", "endpoint_blend_frames": 6, "scored": False},
                "case": name,
                "stock": score_video(stock_frames, anchor_rgb, depth_m, K_norm, poses_c2w, None),
                "freeze_raw": score_video(raw_frames, anchor_rgb, depth_m, K_norm, poses_c2w, None),
                "freeze_final": score_video(final_frames, anchor_rgb, depth_m, K_norm, poses_c2w, None, postprocessed=True),
                "surface_finish": surf_stats,
            }
            final_frames = align_endpoint_return(final_frames, anchor_rgb, blend_frames=6)
            make_contact_sheet(c_out / f"{name}_comparison.jpg", name, warped_rgb, stock_frames, raw_frames, final_frames, m_rec)
            for vname, arr in (("stock.mp4", stock_frames), ("model_output.mp4", raw_frames), ("bullet_time.mp4", final_frames)):
                imageio.mimsave(c_out / vname, arr, fps=24, quality=7)
            (c_out / "metrics.json").write_text(json.dumps(m_rec, indent=2, allow_nan=False) + "\n")
            print(f"[bullet w{args.worker_rank:02d}] DONE {name}: stock={m_rec['stock']} raw={m_rec['freeze_raw']}", flush=True)

    if args.sp_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
