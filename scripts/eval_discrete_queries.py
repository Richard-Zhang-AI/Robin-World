#!/usr/bin/env python3
"""Discrete Observation Queries Evaluation & Visualization on Merged SpatialWM.

Evaluates merged `H3-33B` + `imago_understanding_final_merged.pt`
+ `world/{predictor,bridges,pc_bridge}.pt` with four denoising steps per query by default.
Uses up to the indicated number of validation scenes in each store, without training data.
  - RealEstate10K (`re10k`, 24 scenes x 3 discrete frames = 72 queries)
  - Puffin-Traj (`puffin_traj`, 24 scenes x 3 discrete frames = 72 queries)
  - WorldModelBench (`worldmodelbench`, 16 cases x 4 discrete frames = 64 queries)
Generates high-res comparison contact sheets (`Anchor + GT Reference vs SpatialWM Discrete Query`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_world_controls import _select_store_rows, _verify_sample_ids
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


def to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor[0].detach().float().clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
    return Image.fromarray(arr)


QUERY_PROTOCOL = (
    ("re10k", 24, (51, 102, 153), 4),
    ("puffin_traj", 24, (51, 102, 153), 4),
    ("worldmodelbench", 16, (51, 102, 128, 153), 4),
)


def select_tasks(data_root: Path) -> list[dict[str, Any]]:
    stores = data_root / "world_stores" if (data_root / "world_stores").is_dir() else data_root
    tasks: list[dict[str, Any]] = []
    for domain, n_take, frames, steps in QUERY_PROTOCOL:
        st = stores / domain
        for r in _select_store_rows(st, n_take, hash_order=True):
            tasks.append({"domain": domain, "store": str(st), "row": r, "frames": list(frames), "steps": steps})
    return tasks


def save_sheet(
    out_path: Path,
    domain: str,
    sid: str,
    anchor_pil: Image.Image,
    frames: list[int],
    refs: list[torch.Tensor],
    preds: list[torch.Tensor],
    metrics: list[tuple[float, float]],
) -> None:
    tw, th = 320, 183
    pad = 8
    header_h = 36
    n_cols = 1 + len(frames)
    W = n_cols * (tw + pad) + pad
    H = header_h + 2 * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    mp = float(np.mean([m[0] for m in metrics]))
    ms = float(np.mean([m[1] for m in metrics]))
    draw.text((12, 10), f"SpatialWM Discrete Query | {domain} | {sid} | Mean PSNR={mp:.2f} dB, SSIM={ms:.3f}", fill=(235, 240, 248))

    anc_tile = anchor_pil.resize((tw, th), Image.Resampling.LANCZOS)
    for r_idx, row_label in enumerate(("GT Target", "SpatialWM")):
        y = header_h + r_idx * (th + pad)
        canvas.paste(anc_tile, (pad, y))
        draw.rectangle((pad, y, pad + 112, y + 18), fill=(12, 16, 22))
        draw.text((pad + 5, y + 3), f"Anchor f=0 ({row_label})"[:18], fill=(255, 220, 140))

    for c_idx, (f, ref_t, pred_t, (p, s)) in enumerate(zip(frames, refs, preds, metrics)):
        x = (c_idx + 1) * (tw + pad) + pad
        y0, y1 = header_h, header_h + th + pad
        canvas.paste(to_pil(ref_t).resize((tw, th), Image.Resampling.LANCZOS), (x, y0))
        canvas.paste(to_pil(pred_t).resize((tw, th), Image.Resampling.LANCZOS), (x, y1))
        draw.rectangle((x, y0, x + 96, y0 + 18), fill=(12, 16, 22))
        draw.text((x + 5, y0 + 3), f"GT f={f:03d}", fill=(200, 240, 200))
        draw.rectangle((x, y1, x + 190, y1 + 18), fill=(12, 16, 22))
        draw.text((x + 5, y1 + 3), f"f={f:03d} | {p:.2f}dB / {s:.3f}", fill=(160, 220, 255))
    canvas.save(out_path, quality=94)


def aggregate(out_dir: Path, world: int, report_out: Path, *, data_root: Path | None = None) -> None:
    files = [out_dir / f"r{r:02d}.jsonl" for r in range(world)]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise ValueError(f"Missing discrete shards: {missing}")
    rows = [json.loads(l) for p in files for l in p.read_text().splitlines() if l.strip()]
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_dom.setdefault(r["domain"], []).append(r)

    if set(by_dom) != {domain for domain, *_ in QUERY_PROTOCOL}:
        raise ValueError("Expected results for every validation store")
    expected = select_tasks(data_root) if data_root is not None else None
    summary = {"total_scenes": len(rows), "split": "val", "domains": {}}
    for dom, requested, frames, _ in QUERY_PROTOCOL:
        drows = by_dom[dom]
        if expected is not None:
            _verify_sample_ids(drows, [t["row"] for t in expected if t["domain"] == dom], dom)
        elif any(r.get("split") != "val" for r in drows) or len({r["sample_id"] for r in drows}) != len(drows):
            raise ValueError(f"{dom}: need unique validation results or a validation index")
        if len({r["steps"] for r in drows}) != 1 or any(tuple(q["frame"] for q in r["per_frame"]) != frames for r in drows):
            raise ValueError(f"{dom}: inconsistent steps or missing query frames")
        entry = {
            "requested_scenes": requested,
            "n_scenes": len(drows),
            "n_queries": sum(len(x["per_frame"]) for x in drows),
            "steps": drows[0]["steps"],
            "psnr_mean": round(float(np.mean([x["psnr_mean"] for x in drows])), 3),
            "ssim_mean": round(float(np.mean([x["ssim_mean"] for x in drows])), 4),
        }
        if all("query_sec" in x for x in drows):
            entry["query_sec_mean"] = round(float(np.mean([x["query_sec"] for x in drows])), 3)
        summary["domains"][dom] = entry
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"DISCRETE QUERIES REPORT -> {report_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--wmb-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps-override", type=int, default=0, help="Override inference steps for all domains when > 0")
    ap.add_argument("--prefix-cache", type=Path, default=None, help="Optional precomputed prefixes .pt dict {sample_id: (hidden, tags)}")
    ap.add_argument("--save-all-sheets", action="store_true")
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.world < 1 or not 0 <= args.rank < args.world:
        ap.error("require --world > 0 and 0 <= --rank < --world")
    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/discrete_eval")
    data_root = paths.data_root or (paths.release_root / "data")
    if args.aggregate:
        stores = data_root / "world_stores" if (data_root / "world_stores").is_dir() else data_root
        has_indices = any((stores / domain / "index.jsonl").exists() for domain, *_ in QUERY_PROTOCOL)
        aggregate(out_dir, args.world, args.report_out or (paths.release_root / "reports/discrete_queries_summary.json"),
                  data_root=data_root if has_indices or args.data_root else None)
        return

    tasks = select_tasks(data_root)[args.rank :: args.world]
    if args.steps_override > 0:
        for tk in tasks:
            tk["steps"] = int(args.steps_override)
    if not tasks:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"r{args.rank:02d}.jsonl").write_text("")
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    t0 = time.monotonic()

    # Pass 1: Extract fresh Layer-50 conditioning using merged imago_understanding_final_merged.pt (or reuse prefix cache)
    if args.prefix_cache is not None and args.prefix_cache.is_file():
        all_prefs = torch.load(str(args.prefix_cache), map_location="cpu", weights_only=True)
        prefixes = {tk["row"]["sample_id"]: all_prefs[tk["row"]["sample_id"]] for tk in tasks}
        print(f"[discrete r{args.rank:02d}] Loaded {len(prefixes)} cached prefixes from {args.prefix_cache}", flush=True)
    else:
        wmb_json = args.wmb_json or (data_root / "WorldModelBench/worldmodelbench.json")
        wmb_items = json.loads(wmb_json.read_text()) if wmb_json.is_file() else []
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        prefixes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for tk in tasks:
            row = tk["row"]
            sid = row["sample_id"]
            st = Path(tk["store"])
            pil = Image.open(st / "samples" / sid / "first_frame.png").convert("RGB")
            meta = json.loads((st / row["meta"]).read_text())
            if tk["domain"] == "worldmodelbench" and wmb_items:
                idx = int(sid.split("__")[-1])
                cap = wmb_items[idx]["text_instruction"]
            else:
                cap = meta.get("caption") or meta.get("prompt") or ""
                if isinstance(cap, dict):
                    cap = cap.get("text") or ""
            prefixes[sid] = encode_layer50_prefix(qwen, pil, str(cap))
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[discrete r{args.rank:02d}] Qwen prefixes done ({len(tasks)} scenes) in {time.monotonic()-t0:.1f}s", flush=True)

    # Pass 2: Load SpatialWMDiscreteWorld once and evaluate all assigned domains
    dw = SpatialWMDiscreteWorld.load(device=device, paths=paths)
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, tk in enumerate(tasks, start=1):
        row = tk["row"]
        sid = row["sample_id"]
        dom = tk["domain"]
        st = Path(tk["store"])
        dw.world.config.paths.store_root = str(st)
        dw.world.config.data.store_root = str(st)
        pe, tags = prefixes[sid]
        t_q = time.monotonic()
        res = dw.query_sample(row, frames=tk["frames"], steps=tk["steps"], seed=args.seed, prompt_embeds=pe, text_token_tags=tags)
        query_sec = round(time.monotonic() - t_q, 3)
        per_f = []
        for f, pred_t, ref_t in zip(res.frames, res.images, res.references):
            p, s = psnr_ssim(pred_t.to(device), ref_t.to(device))
            per_f.append({"frame": f, "psnr": round(p, 3), "ssim": round(s, 4)})
        rec = {
            "domain": dom,
            "split": "val",
            "sample_id": sid,
            "steps": tk["steps"],
            "query_sec": query_sec,
            "per_frame": per_f,
            "psnr_mean": round(float(np.mean([x["psnr"] for x in per_f])), 3),
            "ssim_mean": round(float(np.mean([x["ssim"] for x in per_f])), 4),
        }
        recs.append(rec)
        # Save visualization contact sheets
        if args.save_all_sheets or i <= 3 or args.rank == 0:
            anc = Image.open(st / "samples" / sid / "first_frame.png").convert("RGB")
            save_sheet(
                sheets_dir / f"{dom}__{sid}.jpg",
                dom,
                sid,
                anc,
                res.frames,
                res.references,
                res.images,
                [(x["psnr"], x["ssim"]) for x in per_f],
            )
        print(f"[discrete r{args.rank:02d}] {i}/{len(tasks)} {dom}/{sid}: PSNR={rec['psnr_mean']:.2f} SSIM={rec['ssim_mean']:.3f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"r{args.rank:02d}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    tmp.replace(out_dir / f"r{args.rank:02d}.jsonl")
    print(f"[discrete r{args.rank:02d}] ALL DONE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
