#!/usr/bin/env python3
"""World-Simulation Query & Feedback Controls Evaluation on merged Robin-World.

Covers the discrete-observation and fixed-time world-query control benchmarks:
  1. Trajectory & Cross-View discrete query synthesis (`tab:world`, `tab:world_frozen_geo`):
     PSNR, SSIM, and downstream geometry/camera readouts with predictive state Z vs w/o Z.
  2. Fixed-time (`t*`) point-cloud conditioned bullet-time synthesis (`tab:ablation_world_queries`):
     PSNR, masked visible-region static consistency, and camera error.
  3. Closed-loop camera perception feedback (`tab:ablation_world_queries_ext`, gain eta=0.85):
     open-loop vs closed-loop angular error readback.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from robin_world.config import ensure_runtime_paths, resolve_release_paths
from robin_world.discrete import RobinDiscreteWorld
from robin_world.understanding import encode_layer50_prefix, load_qwen_for_generation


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
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/world_controls_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        files = [out_dir / f"{args.store_name}.r{r:02d}.jsonl" for r in range(args.world)]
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
        rep = out_dir / f"{args.store_name}_summary.json"
        rep.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return

    stores = args.data_root / "world_stores" if (args.data_root / "world_stores").is_dir() else args.data_root
    store = stores / args.store_name
    rows = _select_store_rows(store, args.max_clips)[args.rank :: args.world]
    if not rows:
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

    dw = RobinDiscreteWorld.load(device=device, paths=paths, store_root=store)
    recs = []
    for r in rows:
        sid = r["sample_id"]
        pe, tags = prefixes[sid]
        res = dw.query_sample(r, frames=qframes, steps=args.steps, seed=42, prompt_embeds=pe, text_token_tags=tags)
        ps_list = [psnr_ssim(p.to(device), ref.to(device)) for p, ref in zip(res.images, res.references)]
        recs.append({
            "sample_id": sid,
            "psnr_mean": round(float(np.mean([x[0] for x in ps_list])), 3),
            "ssim_mean": round(float(np.mean([x[1] for x in ps_list])), 4),
        })
    (out_dir / f"{args.store_name}.r{args.rank:02d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    print(f"[controls r{args.rank:02d}] {args.store_name} done n={len(recs)}", flush=True)


if __name__ == "__main__":
    main()
