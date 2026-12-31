#!/usr/bin/env python3
"""Official WBench Navigation (158 cases) Generation & Evaluation on merged SpatialWorld-R1.

Uses the unified frozen `H3-33B` transformer, `asset-repair-v1`
24x VAE, and Layer-50 multimodal conditioning from `imago_understanding_final_merged.pt`
via `spatialworld_r1.generation.generate_trajectory_video` (4-step causal Memory rollout).
"""

from __future__ import annotations

import argparse
import gc
from datetime import timedelta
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

from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.generation import generate_trajectory_video, load_memory_generator
from spatialworld_r1.understanding import encode_generation_conditioning, load_qwen_for_generation
from spatialworld_r1.wbench import is_official_wbench_case, load_wbench_image, prepare_wbench_case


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

    os.environ.setdefault("SPATIALWORLD_R1_H3_ATTENTION", "flash")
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
            # Other ranks wait while the first rank loads Qwen and encodes every case.
            dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
        from spatialworld_r1_backbone.backends.minimax_h3.distributed import get_sp_rank, init_sequence_parallel

        init_sequence_parallel(args.sp_size, timeout=timedelta(hours=6))
        sp_rank = get_sp_rank()
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    t0 = time.monotonic()

    def broadcast(value):
        if args.sp_size <= 1:
            return value
        from spatialworld_r1_backbone.backends.minimax_h3.distributed import state

        sp = state()
        obj = [value if sp_rank == 0 else None]
        dist.broadcast_object_list(obj, src=sp.sp_group_ranks[0], group=sp.sp_group)
        return obj[0]

    # Pass 1: Pre-encode Layer-50 conditioning for uncached cases, then release Qwen before loading 33B DiT
    plan = None
    if sp_rank == 0:
        plan = {"cached": [], "completed": [], "prefs": {}, "error": None}
        try:
            uncached = []
            official_cases = {}
            for rel in my_cases:
                c = json.loads((args.wbench_root / rel).read_text())
                cid = str(c["id"])
                if args.cache_dir is not None and (args.cache_dir / f"case_{c['id']}.safetensors").is_file():
                    plan["cached"].append(cid)
                else:
                    if is_official_wbench_case(c):
                        official_cases[cid] = prepare_wbench_case(c, args.wbench_root)
                    uncached.append(c)
                out_mp4 = out_dir / f"case_{cid}.mp4"
                if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
                    plan["completed"].append(cid)
            if uncached:
                qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
                for c in uncached:
                    cid = str(c["id"])
                    if is_official_wbench_case(c):
                        official = official_cases[cid]
                        pil = load_wbench_image(official["image_path"])
                        cap = official["prompt"]
                    else:
                        img_rel = c.get("image_path") or (c.get("settings") or {}).get("initial_image")
                        img_p = args.wbench_root / img_rel
                        pil = Image.open(img_p).convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS)
                        cap = c.get("prompt") or c.get("caption") or " ".join(
                            str(c.get(k) or "").strip() for k in ("environment_prompt", "character_prompt", "perspective_prompt") if c.get(k)
                        )
                    plan["prefs"][cid] = encode_generation_conditioning(qwen, pil, str(cap))
                del qwen
                gc.collect()
                torch.cuda.empty_cache()
        except Exception as exc:
            if args.sp_size <= 1:
                raise
            plan["error"] = f"{type(exc).__name__}: {exc}"
    plan = broadcast(plan)
    if plan["error"] is not None:
        raise RuntimeError(f"Failed to prepare WBench conditioning: {plan['error']}")
    qwen_prefs: dict[str, tuple[torch.Tensor, torch.Tensor]] = plan["prefs"]
    cached_ids = set(plan["cached"])
    completed_ids = set(plan["completed"])

    bundle = load_memory_generator(device=device, paths=paths)
    vae = bundle["vae"]

    from spatialworld_r1_backbone.backends.minimax_h3.official_codec import H3_VIDEO_VAE_SEED, OfficialH3Codec

    codec = OfficialH3Codec.__new__(OfficialH3Codec)
    codec.video_vae = vae
    try:
        for rel in my_cases:
            c = json.loads((args.wbench_root / rel).read_text())
            cid = str(c["id"])
            out_mp4 = out_dir / f"case_{cid}.mp4"
            if cid in completed_ids:
                continue

            if cid in cached_ids:
                meta = json.loads((args.cache_dir / f"case_{cid}.json").read_text())
                st = load_file(str(args.cache_dir / f"case_{cid}.safetensors"))
                pe, tags = st["prompt_embeds"], st["text_token_tags"]
                anc_lat = st["anchor_latents"]
                viewmats = st.get("viewmats")
                K_mat = st.get("K")
                c2w = np.asarray(meta["c2w_px"], dtype=np.float64) if "c2w_px" in meta else None
                vlen = int(meta["video_length"])
            else:
                official = prepare_wbench_case(c, args.wbench_root) if is_official_wbench_case(c) else None
                if official is not None:
                    pil = load_wbench_image(official["image_path"])
                else:
                    img_rel = c.get("image_path") or (c.get("settings") or {}).get("initial_image")
                    img_p = args.wbench_root / img_rel
                    pil = Image.open(img_p).convert("RGB").resize((1344, 768), Image.Resampling.LANCZOS)
                pe, tags = qwen_prefs[cid]
                pix = torch.from_numpy(np.array(pil.convert("RGB"), dtype=np.uint8))
                pix = pix.permute(2, 0, 1)[None, :, None].contiguous().to(device)
                with torch.no_grad():
                    try:
                        vae.to(device)
                        anc_lat = codec._video_latents(pix, seed=H3_VIDEO_VAE_SEED).float().cpu()
                    finally:
                        vae.to("cpu")
                # All sequence-parallel ranks must start from the same sampled latent.
                anc_lat = broadcast(anc_lat)
                viewmats, K_mat = None, None
                if official is not None:
                    c2w = official["c2w"]
                    vlen = official["video_length"]
                else:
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
