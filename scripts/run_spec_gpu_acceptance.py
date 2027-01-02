#!/usr/bin/env python3
"""GPU Regression Acceptance on Unified SpatialWM (`normal` stock parity + `freeze` multiview die360).

Runs under `torch.distributed.run --standalone --nproc_per_node=2` (`SP=2`) with
`H3-33B` + `asset-repair-v1` VAE + `imago_understanding_final_merged.pt`.
"""

from __future__ import annotations

import argparse
import gc
from datetime import timedelta
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialwm.bullet_time import (
    align_endpoint_return,
    apply_visible_surface_finish,
    build_multiview_bullet_time_condition,
)
from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.generation import generate_video, load_memory_generator
from spatialwm.understanding import encode_generation_conditioning, load_qwen_for_generation

ORDINARY_CAPTION = "An empty bedroom with a bed, beige carpet, two wicker chairs and tall windows with curtains."
DIE360_CAPTION = (
    "Bullet time in a miniature studio. The airborne subjects remain perfectly frozen in pose, orientation, "
    "surface markings, and silhouette. Their shadows stay fixed on the floor. Only the camera moves, pushing "
    "closer and orbiting around this single frozen instant before returning to its starting position."
)


def resolve_reference(stage_dir: Path, scene: str, explicit: Path | None = None) -> Path:
    """Use the supplied path or one unambiguous reference from the staged inputs."""
    path = explicit if explicit is not None else stage_dir / f"{scene}_reference.mp4"
    if path.is_file():
        return path
    if explicit is None:
        # Older bundles label archived video sources as <scene>_<source>_generated.mp4.
        matches = [p for p in stage_dir.glob(f"{scene}_*_generated.mp4") if p.is_file()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous reference. Select one with --{scene}-reference.")
    raise FileNotFoundError(f"Missing {scene} reference: {path}")


def reference_info(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"file": path.name, "sha256": digest.hexdigest(), "kind": "archived MP4"}


def pixel_mae(a: np.ndarray, b: np.ndarray) -> float:
    """Compare matching frames without broadcasting or allocating full float videos."""
    if a.shape != b.shape or not a.size:
        raise ValueError(f"Expected matching nonempty inputs, got {a.shape} and {b.shape}")
    return round(float(np.mean([np.abs(x.astype(np.float32) - y.astype(np.float32)).mean(dtype=np.float64)
                                for x, y in zip(a, b)])), 4)


def load_ordinary_camera_inputs(data_root: Path) -> dict[str, torch.Tensor]:
    name = "re10k__f088c85322065722__f006"
    base = data_root / "spatialwm_shared_inputs"
    vals = dict(load_file(str(base / f"{name}.safetensors")))
    packed = base / "static_sources" / name / "h3.safetensors"
    with safe_open(str(packed), framework="pt") as f:
        for k in ("anchor_latents", "camera_c2w", "camera_K"):
            vals[k] = f.get_tensor(k)
    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ordinary-reference", type=Path, help="Archived ordinary-camera MP4, default ordinary_reference.mp4 in --stage-dir")
    ap.add_argument("--die360-reference", type=Path, help="Archived orbit MP4, default die360_reference.mp4 in --stage-dir")
    ap.add_argument("--sp-size", type=int, default=2)
    args = ap.parse_args()
    ordinary_path = resolve_reference(args.stage_dir, "ordinary", args.ordinary_reference)
    die_reference_path = resolve_reference(args.stage_dir, "die360", args.die360_reference)

    os.environ.setdefault("SPATIALWM_H3_ATTENTION", "cudnn")
    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.sp_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
        sp_rank = dist.get_rank()
        from spatialwm_backbone.backends.minimax_h3.distributed import init_sequence_parallel

        init_sequence_parallel(args.sp_size, timeout=timedelta(hours=6))
    else:
        sp_rank = 0

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Step 1: Extract unified Understanding Layer-50 conditioning (`imago_understanding_final_merged.pt`)
    conds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if sp_rank == 0:
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        ord_root = paths.data_root or (args.stage_dir.parent)
        ord_img = Image.open(
            ord_root / "spatialwm_shared_inputs/static_sources/re10k__f088c85322065722__f006/first_frame.png"
        ).convert("RGB")
        die_img = Image.open(args.stage_dir / "die360/view0.png").convert("RGB")
        conds["ordinary_new"] = encode_generation_conditioning(qwen, ord_img, ORDINARY_CAPTION)
        conds["die360_new"] = encode_generation_conditioning(qwen, die_img, DIE360_CAPTION)
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[spec-gpu] Understanding Layer-50 conditioning done in {time.monotonic()-t0:.1f}s", flush=True)
    if args.sp_size > 1:
        obj = [conds]
        dist.broadcast_object_list(obj, src=0)
        conds = obj[0]
        dist.barrier()

    # Step 2: Build multiview die360 reference using asset-repair-v1 VAE
    die_inputs = args.stage_dir / "die360"
    die_cfg = json.loads((die_inputs / "config.json").read_text())
    die_K = np.load(die_inputs / "K.npy")
    die_path = np.load(die_inputs / "path.npy")
    v0_npz = np.load(die_inputs / "view0.npz")
    v0_rgb = np.asarray(Image.open(die_inputs / "view0.png").convert("RGB"))
    v0_dep = v0_npz["depth"]

    bt_tensors = None
    if sp_rank == 0:
        from diffusers import AutoencoderKLMiniMaxH3

        vae_tmp = AutoencoderKLMiniMaxH3.from_pretrained(
            str(paths.vae_dir),
            subfolder="vae" if (paths.vae_dir / "vae/config.json").is_file() else None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        vae_tmp.set_attention_backend("native")
        vae_tmp.eval().requires_grad_(False)
        views_rgb, views_dep, views_pose = [], [], []
        for j in range(die_cfg["views"]):
            pk = np.load(die_inputs / f"view{j}.npz")
            views_rgb.append(np.asarray(Image.open(die_inputs / f"view{j}.png").convert("RGB")))
            views_dep.append(pk["depth"])
            views_pose.append(pk["pose"])
        bt_die = build_multiview_bullet_time_condition(
            views_rgb,
            views_dep,
            np.asarray(views_pose),
            die_K,
            die_path,
            vae_tmp,
            device=device,
        )
        bt_tensors = (
            bt_die.anchor_latents,
            bt_die.reference_latents,
            bt_die.gate,
            bt_die.camera_c2w,
            bt_die.camera_K,
        )
        del vae_tmp, bt_die
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[spec-gpu] die360 multiview condition ready ({die_cfg['views']} views) in {time.monotonic()-t0:.1f}s", flush=True)
    if args.sp_size > 1:
        obj = [bt_tensors]
        dist.broadcast_object_list(obj, src=0)
        bt_tensors = obj[0]
        dist.barrier()
    die_anc, die_ref, die_gate, die_c2w, die_cK = bt_tensors

    # Step 3: Load single shared Stage2+Memory 33B backbone + VAE + silence
    bundle = load_memory_generator(device=device, paths=paths)
    bundle["vae"].set_attention_backend("native")

    ord_vals = load_ordinary_camera_inputs(paths.data_root or args.stage_dir.parent)

    # 3A: Ordinary camera exact historical condition parity (`normal` mode)
    ord_hist_res = generate_video(
        bundle,
        mode="normal",
        prompt_embeds=ord_vals["prompt_embeds"],
        text_token_tags=ord_vals["text_token_tags"],
        anchor_latents=ord_vals["anchor_latents"],
        camera_c2w=ord_vals["camera_c2w"],
        camera_K=ord_vals["camera_K"],
        use_source_intrinsics=False,
        seed=42,
        sp_size=args.sp_size,
    )

    # 3B: Ordinary camera with new unified Understanding (`imago_understanding_final_merged.pt`)
    ord_new_pe, ord_new_tags = conds["ordinary_new"]
    ord_new_res = generate_video(
        bundle,
        mode="normal",
        prompt_embeds=ord_new_pe,
        text_token_tags=ord_new_tags,
        anchor_latents=ord_vals["anchor_latents"],
        camera_c2w=ord_vals["camera_c2w"],
        camera_K=ord_vals["camera_K"],
        use_source_intrinsics=False,
        seed=42,
        sp_size=args.sp_size,
    )

    # 3C: die360 multiview freeze rollout (`BULLET_VISIBLE_SURFACE=0` raw vs `view0` visible-surface)
    die_pe, die_tags = conds["die360_new"]
    os.environ["BULLET_VISIBLE_SURFACE"] = "0"
    die_raw_res = generate_video(
        bundle,
        mode="freeze",
        prompt_embeds=die_pe,
        text_token_tags=die_tags,
        anchor_latents=die_anc,
        reference_latents=die_ref,
        gate=die_gate,
        camera_c2w=die_c2w,
        camera_K=die_cK,
        seed=42,
        use_source_intrinsics=True,
        sp_size=args.sp_size,
    )

    if sp_rank == 0:
        ord_hist_frames = ord_hist_res["frames"]
        ord_new_frames = ord_new_res["frames"]
        die_raw_frames = die_raw_res["raw_frames"]

        ordinary_ref = np.stack(imageio.mimread(str(ordinary_path), memtest=False), axis=0)
        mae_hist_vs_ref = pixel_mae(ord_hist_frames, ordinary_ref)
        mae_new_vs_ref = pixel_mae(ord_new_frames, ordinary_ref)
        del ordinary_ref
        mae_new_vs_hist = pixel_mae(ord_new_frames, ord_hist_frames)
        die_ref_frames = np.stack(imageio.mimread(str(die_reference_path), memtest=False), axis=0)
        mae_die_vs_ref = pixel_mae(die_raw_frames, die_ref_frames)
        del die_ref_frames
        raw_return_mae = pixel_mae(die_raw_frames[:1], die_raw_frames[-1:])

        imageio.mimsave(args.out / "ordinary_hist_cond.mp4", ord_hist_frames, fps=30, quality=8)
        imageio.mimsave(args.out / "ordinary_new_understanding.mp4", ord_new_frames, fps=30, quality=8)
        imageio.mimsave(args.out / "die360_unified_raw.mp4", die_raw_frames, fps=30, quality=8)

        # Also apply view0 visible-surface for visual comparison on fresh unified rollout
        die_rel = die_c2w.numpy().astype(np.float64)
        die_v0_finish, die_v0_stats = apply_visible_surface_finish(
            die_raw_frames, v0_rgb, v0_dep, die_K, die_rel, protect_mask=None, subject_box=None
        )
        die_v0_finish = align_endpoint_return(die_v0_finish, v0_rgb, blend_frames=6)
        imageio.mimsave(args.out / "die360_unified_v0finish.mp4", die_v0_finish, fps=30, quality=8)

        report = {
            "ordinary_camera": {
                "sample_id": "re10k__f088c85322065722__f006",
                "reference": reference_info(ordinary_path),
                "sp_size": args.sp_size,
                "hist_cond_trace": ord_hist_res["memory_trace"],
                "new_understanding_trace": ord_new_res["memory_trace"],
                "trace_identical_between_hist_and_new": ord_hist_res["memory_trace"] == ord_new_res["memory_trace"],
                "pixel_mae_hist_cond_vs_reference_mp4": mae_hist_vs_ref,
                "pixel_mae_new_understanding_vs_reference_mp4": mae_new_vs_ref,
                "pixel_mae_new_vs_hist_cond": mae_new_vs_hist,
            },
            "die360_multiview_unified": {
                "views": die_cfg["views"],
                "trace": die_raw_res["memory_trace"],
                "reference": reference_info(die_reference_path),
                "raw_return_mae": raw_return_mae,
                "pixel_mae_unified_raw_vs_reference_mp4": mae_die_vs_ref,
                "v0_finish_preview": {
                    "file": "die360_unified_v0finish.mp4",
                    "endpoint_blend_frames": 6,
                    "scored": False,
                },
                "v0_finish_stats": die_v0_stats,
            },
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        (args.out / "spec_gpu_acceptance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)

    if args.sp_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
