#!/usr/bin/env python3
"""GPU Regression Acceptance on Unified SpatialWorld-R1 (`normal` stock parity + `freeze` multiview die360).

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

from spatialworld_r1.bullet_time import (
    align_endpoint_return,
    apply_visible_surface_finish,
    build_multiview_bullet_time_condition,
    run_bullet_time_rollout,
)
from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.generation import generate_video, load_memory_generator
from spatialworld_r1.understanding import encode_generation_conditioning, load_qwen_for_generation

ORDINARY_CAPTION = "An empty bedroom with a bed, beige carpet, two wicker chairs and tall windows with curtains."
DIE360_CAPTION = (
    "Bullet time in a miniature studio. The airborne subjects remain perfectly frozen in pose, orientation, "
    "surface markings, and silhouette. Their shadows stay fixed on the floor. Only the camera moves, pushing "
    "closer and orbiting around this single frozen instant before returning to its starting position."
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_ordinary_camera_inputs(data_root: Path) -> dict[str, torch.Tensor]:
    name = "re10k__f088c85322065722__f006"
    base = data_root / "spatialworld_r1_shared_inputs"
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
    ap.add_argument("--sp-size", type=int, default=2)
    args = ap.parse_args()

    os.environ.setdefault("SPATIALWORLD_R1_H3_ATTENTION", "flash")
    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.sp_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
        sp_rank = dist.get_rank()
        from spatialworld_r1_backbone.backends.minimax_h3.distributed import init_sequence_parallel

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
            ord_root / "spatialworld_r1_shared_inputs/static_sources/re10k__f088c85322065722__f006/first_frame.png"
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
        die_raw_frames = die_raw_res["frames"]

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

        # Compare ordinary_hist vs ordinary_new vs Codex reference video
        codex_ord_path = args.stage_dir / "ordinary_codex_generated.mp4"
        codex_ord_frames = np.stack(imageio.mimread(str(codex_ord_path), memtest=False), axis=0)
        mae_hist_vs_codex = float(np.mean(np.abs(ord_hist_frames.astype(np.float32) - codex_ord_frames.astype(np.float32))))
        mae_new_vs_codex = float(np.mean(np.abs(ord_new_frames.astype(np.float32) - codex_ord_frames.astype(np.float32))))
        mae_new_vs_hist = float(np.mean(np.abs(ord_new_frames.astype(np.float32) - ord_hist_frames.astype(np.float32))))

        codex_die_path = args.stage_dir / "die360_codex_generated.mp4"
        codex_die_frames = np.stack(imageio.mimread(str(codex_die_path), memtest=False), axis=0)
        mae_die_vs_codex = float(np.mean(np.abs(die_raw_frames.astype(np.float32) - codex_die_frames.astype(np.float32))))

        report = {
            "ordinary_camera": {
                "sample_id": "re10k__f088c85322065722__f006",
                "sp_size": args.sp_size,
                "hist_cond_trace": ord_hist_res["memory_trace"],
                "new_understanding_trace": ord_new_res["memory_trace"],
                "trace_identical_between_hist_and_new": ord_hist_res["memory_trace"] == ord_new_res["memory_trace"],
                "pixel_mae_hist_cond_vs_codex_mp4": round(mae_hist_vs_codex, 4),
                "pixel_mae_new_understanding_vs_codex_mp4": round(mae_new_vs_codex, 4),
                "pixel_mae_new_vs_hist_cond": round(mae_new_vs_hist, 4),
            },
            "die360_multiview_unified": {
                "views": die_cfg["views"],
                "trace": die_raw_res["memory_trace"],
                "raw_return_mae": round(float(np.mean(np.abs(die_raw_frames[0].astype(np.float32) - die_raw_frames[-1].astype(np.float32)))), 4),
                "v0_finish_return_mae": round(float(np.mean(np.abs(die_v0_finish[0].astype(np.float32) - die_v0_finish[-1].astype(np.float32)))), 4),
                "pixel_mae_unified_raw_vs_codex_mp4": round(mae_die_vs_codex, 4),
                "v0_finish_stats": die_v0_stats,
            },
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        (args.out / "spec_gpu_acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)

    if args.sp_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
