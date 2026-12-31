#!/usr/bin/env python3
"""Discrete world-query evaluation and closed-loop camera feedback on merged SpatialWorld-R1.

Generates discrete observations and measures PSNR and SSIM. With --closed-loop,
the understanding model reads the generated camera parameters, corrects the
camera command (default gain 0.85), and the world model regenerates the view.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.discrete import SpatialWorldR1DiscreteWorld
from spatialworld_r1.understanding import encode_layer50_prefix, load_qwen_for_generation


def psnr_ssim(pred: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    x, y = pred.float(), ref.float()
    mse = float((x - y).square().mean())
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    k = torch.arange(-5, 6, device=x.device, dtype=torch.float32)
    k = (-k.square() / (2 * 1.5 ** 2)).exp()
    k = k / k.sum()
    n = x.shape[1]

    def blur(a: torch.Tensor) -> torch.Tensor:
        a = F.conv2d(a, k[None, None, None, :].expand(n, 1, 1, 11), groups=n)
        return F.conv2d(a, k[None, None, :, None].expand(n, 1, 11, 1), groups=n)

    mx, my = blur(x), blur(y)
    vx, vy = blur(x.square()) - mx.square(), blur(y.square()) - my.square()
    cov = blur(x * y) - mx * my
    ssim = float(
        ((2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2) / ((mx.square() + my.square() + 0.01 ** 2) * (vx + vy + 0.03 ** 2))).mean()
    )
    return psnr, ssim


def _select_store_rows(store: Path, max_clips: int) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in (store / "index.jsonl").read_text().splitlines() if l.strip()]
    val = [r for r in rows if r.get("split") == "val"]
    pool = val if len(val) >= max_clips else rows
    return pool[:max_clips]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True, help="Root containing world_stores/ (re10k, puffin_traj, etc.)")
    ap.add_argument("--store-name", default="puffin_traj")
    ap.add_argument("--max-clips", type=int, default=128)
    ap.add_argument("--frames", type=str, default="51,102,153")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--closed-loop", action="store_true", help="Compare open-loop and feedback-corrected camera generation")
    ap.add_argument("--understanding-python", default=os.environ.get("SPATIALWORLD_R1_UNDERSTANDING_PYTHON"),
                    help="Python interpreter of the transformers 4.57.5 understanding environment")
    ap.add_argument("--feedback-steps", type=int, default=1)
    ap.add_argument("--feedback-gain", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.closed_loop:
        if not args.aggregate and not args.understanding_python:
            ap.error("--closed-loop requires --understanding-python or SPATIALWORLD_R1_UNDERSTANDING_PYTHON")
        if args.feedback_steps < 1 or args.feedback_gain <= 0:
            ap.error("--feedback-steps and --feedback-gain must be positive")
        if any(int(x) <= 0 for x in args.frames.split(",") if x.strip()):
            ap.error("Closed-loop query frames must be greater than zero")

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/world_controls_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.store_name}.closed_loop" if args.closed_loop else args.store_name

    if args.aggregate:
        files = [out_dir / f"{prefix}.r{r:02d}.jsonl" for r in range(args.world)]
        missing = [p.name for p in files if not p.is_file()]
        assert not missing, f"Missing shards: {missing}"
        rows = [json.loads(l) for p in files for l in p.read_text().splitlines() if l.strip()]
        summary = {
            "store": args.store_name,
            "n_clips": len(rows),
            "steps": args.steps,
            "psnr_mean": round(float(np.mean([r["psnr_mean"] for r in rows])), 3),
            "ssim_mean": round(float(np.mean([r["ssim_mean"] for r in rows])), 4),
        }
        if args.closed_loop:
            from spatialworld_r1.feedback import summarize_feedback

            summary.update(summarize_feedback(rows))
            summary["feedback_gain"] = args.feedback_gain
            summary["feedback_steps"] = args.feedback_steps
        rep = out_dir / f"{prefix}_summary.json"
        rep.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return

    stores = args.data_root / "world_stores" if (args.data_root / "world_stores").is_dir() else args.data_root
    store = stores / args.store_name
    rows = _select_store_rows(store, args.max_clips)[args.rank :: args.world]
    if not rows:
        (out_dir / f"{prefix}.r{args.rank:02d}.jsonl").write_text("")
        return
    qframes = [int(x) for x in args.frames.split(",") if x.strip()]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
    prefixes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for r in rows:
        sid = r["sample_id"]
        pil = Image.open(store / "samples" / sid / "first_frame.png").convert("RGB")
        meta = json.loads((store / r["meta"]).read_text())
        cap = meta.get("caption") or meta.get("prompt") or ""
        if isinstance(cap, dict):
            cap = cap.get("text") or ""
        prefixes[sid] = encode_layer50_prefix(qwen, pil, str(cap))
    del qwen
    gc.collect()
    torch.cuda.empty_cache()

    if args.closed_loop:
        from spatialworld_r1.feedback import run_closed_loop

        recs = run_closed_loop(args, paths, store, rows, qframes, prefixes, device, out_dir, psnr_ssim)
    else:
        dw = SpatialWorldR1DiscreteWorld.load(device=device, paths=paths, store_root=store)
        recs = []
        for r in rows:
            sid = r["sample_id"]
            pe, tags = prefixes[sid]
            res = dw.query_sample(r, frames=qframes, steps=args.steps, seed=args.seed, prompt_embeds=pe, text_token_tags=tags)
            ps_list = [psnr_ssim(p.to(device), ref.to(device)) for p, ref in zip(res.images, res.references)]
            recs.append({
                "sample_id": sid,
                "psnr_mean": round(float(np.mean([x[0] for x in ps_list])), 3),
                "ssim_mean": round(float(np.mean([x[1] for x in ps_list])), 4),
            })
    (out_dir / f"{prefix}.r{args.rank:02d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    print(f"[controls r{args.rank:02d}] {args.store_name} done n={len(recs)}", flush=True)


if __name__ == "__main__":
    main()
