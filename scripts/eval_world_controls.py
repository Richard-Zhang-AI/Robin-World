#!/usr/bin/env python3
"""Discrete world-query evaluation and closed-loop camera feedback on merged SpatialWM.

Generates discrete observations and measures PSNR and SSIM. With --closed-loop,
the understanding model reads the generated camera parameters, corrects the
camera command (default gain 0.85), and the world model regenerates the view.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.discrete import SpatialWMDiscreteWorld
from spatialwm.understanding import encode_layer50_prefix, load_qwen_for_generation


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


def _select_store_rows(store: Path, max_clips: int, *, hash_order: bool = False) -> list[dict[str, Any]]:
    """Select only explicitly held-out rows, even when the store is small."""
    if max_clips <= 0:
        raise ValueError("max_clips must be positive")
    with (store / "index.jsonl").open() as index:
        rows = (json.loads(line) for line in index if line.strip())
        val = [r for r in rows if r.get("split") in ("val", "validation")]
    if not val:
        raise ValueError(f"{store}: no validation clips (split must be val or validation)")
    if len({r["sample_id"] for r in val}) != len(val):
        raise ValueError(f"{store}: duplicate validation sample IDs")
    if len(val) < max_clips:
        warnings.warn(f"{store}: requested {max_clips} clips, using only the {len(val)} validation clips available")
    if hash_order:
        val.sort(key=lambda r: hashlib.sha256(r["sample_id"].encode()).digest())
    return val[:max_clips]


def _verify_sample_ids(records: list[dict[str, Any]], expected: list[dict[str, Any]], store: str) -> None:
    """Verify historical shards against the same validation index as new shards."""
    if any(r.get("split", "val") not in ("val", "validation") for r in records):
        raise ValueError(f"{store}: non-validation records found in result shards")
    if not records or sorted(r["sample_id"] for r in records) != sorted(r["sample_id"] for r in expected):
        raise ValueError(f"{store}: result shards do not match the selected validation sample IDs")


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
    ap.add_argument("--understanding-python", default=os.environ.get("SPATIALWM_UNDERSTANDING_PYTHON"),
                    help="Python interpreter of the transformers 4.57.5 understanding environment")
    ap.add_argument("--feedback-steps", type=int, default=1)
    ap.add_argument("--feedback-gain", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.world < 1 or not 0 <= args.rank < args.world:
        ap.error("require --world > 0 and 0 <= --rank < --world")
    qframes = [int(x) for x in args.frames.split(",") if x.strip()]
    if not qframes or args.steps < 1:
        ap.error("provide query frames and a positive number of steps")
    if args.closed_loop:
        if not args.aggregate and not args.understanding_python:
            ap.error("--closed-loop requires --understanding-python or SPATIALWM_UNDERSTANDING_PYTHON")
        if args.feedback_steps < 1 or args.feedback_gain <= 0:
            ap.error("--feedback-steps and --feedback-gain must be positive")
        if min(qframes) <= 0:
            ap.error("Closed-loop query frames must be greater than zero")

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/world_controls_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.store_name}.closed_loop" if args.closed_loop else args.store_name

    stores = args.data_root / "world_stores" if (args.data_root / "world_stores").is_dir() else args.data_root
    store = stores / args.store_name
    selected = _select_store_rows(store, args.max_clips)
    settings = {"steps": args.steps, "frames": qframes, "seed": args.seed}
    if args.closed_loop:
        settings.update(feedback_gain=args.feedback_gain, feedback_steps=args.feedback_steps)

    if args.aggregate:
        files = [out_dir / f"{prefix}.r{r:02d}.jsonl" for r in range(args.world)]
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise ValueError(f"Missing shards: {missing}")
        rows = [json.loads(l) for p in files for l in p.read_text().splitlines() if l.strip()]
        _verify_sample_ids(rows, selected, args.store_name)
        if any(r.get("settings") != settings for r in rows):
            raise ValueError("Missing or mismatched run settings. Regenerate shards with the same arguments.")
        summary = {
            "store": args.store_name,
            "split": "val",
            "requested_clips": args.max_clips,
            **settings,
            "n_clips": len(rows),
            "psnr_mean": round(float(np.mean([r["psnr_mean"] for r in rows])), 3),
            "ssim_mean": round(float(np.mean([r["ssim_mean"] for r in rows])), 4),
        }
        if args.closed_loop:
            from spatialwm.feedback import summarize_feedback

            summary.update(summarize_feedback(rows))
        rep = out_dir / f"{prefix}_summary.json"
        rep.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return

    rows = selected[args.rank :: args.world]
    if not rows:
        (out_dir / f"{prefix}.r{args.rank:02d}.jsonl").write_text("")
        return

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
        from spatialwm.feedback import run_closed_loop

        recs = run_closed_loop(args, paths, store, rows, qframes, prefixes, device, out_dir, psnr_ssim)
    else:
        dw = SpatialWMDiscreteWorld.load(device=device, paths=paths, store_root=store)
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
    for rec in recs:
        rec.update(split="val", settings=settings)
    (out_dir / f"{prefix}.r{args.rank:02d}.jsonl").write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in recs))
    print(f"[controls r{args.rank:02d}] {args.store_name} done n={len(recs)}", flush=True)


if __name__ == "__main__":
    main()
