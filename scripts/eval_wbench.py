#!/usr/bin/env python3
"""Official WBench Navigation (158 cases) Generation & Evaluation on merged Robin-World.

Uses the unified frozen `SolarWM-h3-33B-stage2-memory-merged` transformer, `asset-repair-v1`
24x VAE, and Layer-50 multimodal conditioning from `imago_understanding_final_merged.pt`
via `robin_world.generation.generate_trajectory_video` (4-step causal Memory rollout).
"""

from __future__ import annotations

import argparse
import gc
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
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from robin_world.config import ensure_runtime_paths, resolve_release_paths
from robin_world.generation import generate_trajectory_video, load_memory_generator
from robin_world.understanding import encode_generation_conditioning, load_qwen_for_generation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--wbench-root", type=Path, required=True, help="Path to WBench checkout")
    ap.add_argument("--cases-file", type=Path, required=True, help="List of relative case JSON paths under wbench-root")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional precomputed case cache (case_<id>.json + .safetensors)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--sp-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("SOLARWM_H3_ATTENTION", "flash")
    paths = resolve_release_paths(release_root=args.release_root)
    ensure_runtime_paths()

    out_dir = args.out_dir or (paths.release_root / "reports/wbench_eval/videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    case_rels = [l.strip() for l in args.cases_file.read_text().splitlines() if l.strip()]
    my_cases = case_rels[args.rank :: args.world]
    if not my_cases:
        return

    sp_rank = 0
    if args.sp_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        from solar.backends.minimax_h3.distributed import get_sp_rank, init_sequence_parallel

        init_sequence_parallel(args.sp_size)
        sp_rank = get_sp_rank()
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    t0 = time.monotonic()

    # Pass 1: Pre-encode Layer-50 conditioning for uncached cases, then release Qwen before loading 33B DiT
    uncached = [
        json.loads((args.wbench_root / rel).read_text())
        for rel in my_cases
        if args.cache_dir is None
        or not (args.cache_dir / f"case_{json.loads((args.wbench_root / rel).read_text())['id']}.safetensors").is_file()
    ]
    qwen_prefs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if uncached and sp_rank == 0:
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        for c in uncached:
            cid = str(c["id"])
            img_rel = c.get("image_path") or (c.get("settings") or {}).get("initial_image")
            img_p = args.wbench_root / img_rel
            pil = Image.open(img_p).convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS)
            cap = c.get("prompt") or c.get("caption") or " ".join(
                str(c.get(k) or "").strip() for k in ("environment_prompt", "character_prompt", "perspective_prompt") if c.get(k)
            )
            qwen_prefs[cid] = encode_generation_conditioning(qwen, pil, str(cap))
        del qwen
        gc.collect()
        torch.cuda.empty_cache()

    bundle = load_memory_generator(device=device, paths=paths)
    vae = bundle["vae"]

    from diffusers.video_processor import VideoProcessor

    vp = VideoProcessor(vae_scale_factor=8)
    try:
        for rel in my_cases:
            c = json.loads((args.wbench_root / rel).read_text())
            cid = str(c["id"])
            out_mp4 = out_dir / f"case_{cid}.mp4"
            if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
                continue

            if args.cache_dir is not None and (args.cache_dir / f"case_{cid}.safetensors").is_file():
                meta = json.loads((args.cache_dir / f"case_{cid}.json").read_text())
                st = load_file(str(args.cache_dir / f"case_{cid}.safetensors"))
                pe, tags = st["prompt_embeds"], st["text_token_tags"]
                anc_lat = st["anchor_latents"]
                viewmats = st.get("viewmats")
                K_mat = st.get("K")
                c2w = np.asarray(meta["c2w_px"], dtype=np.float64) if "c2w_px" in meta else None
                vlen = int(meta["video_length"])
            else:
                img_rel = c.get("image_path") or (c.get("settings") or {}).get("initial_image")
                img_p = args.wbench_root / img_rel
                pil = Image.open(img_p).convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS)
                pe, tags = qwen_prefs[cid]
                pix = vp.preprocess(pil, height=768, width=1344).to(device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    vae.to(device)
                    anc_lat = vae.encode(pix.unsqueeze(2)).latent_dist.sample().float().cpu()
                    vae.to("cpu")
                viewmats, K_mat = None, None
                c2w = np.asarray(c["c2w"], dtype=np.float64)
                vlen = int(c.get("video_length", len(c2w)))

            frames = generate_trajectory_video(
                bundle,
                prompt_embeds=pe,
                text_token_tags=tags,
                anchor_latents=anc_lat,
                c2w_px=c2w,
                viewmats=viewmats,
                K=K_mat,
                video_length=vlen,
                seed=args.seed,
                sp_size=args.sp_size,
            )
            if frames is not None and sp_rank == 0:
                imageio.mimsave(out_mp4, frames.numpy(), fps=24, codec="libx264")
                print(f"[wbench r{args.rank:02d}] saved {out_mp4.name} ({vlen}f) elapsed={time.monotonic()-t0:.1f}s", flush=True)
    finally:
        if args.sp_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
