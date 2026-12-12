#!/usr/bin/env python3
"""Gate 5 Verification (Flow20 Slot): 5-dataset 479 frames + ARKitScenes T=8 Sealed 6-Visit
on merged geometry/dense_flow20_video.safetensors.

Supports sharded execution (`--rank r --world 16`) across the 48 prefix shards (`range(rank, 48, world)`)
and `--aggregate` verification against the golden reference thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from robin_world.config import ensure_runtime_paths, resolve_release_paths, sha256_file


def run_worker(paths, *, data_root: Path, out_dir: Path, rank: int, world: int) -> None:
    ensure_runtime_paths()
    rebench = data_root / "rebench"
    conf_dir = data_root / "confirmation-inputs"
    release_ds = data_root / "clip_store"

    # Optional Stage-C evaluation helpers when full Stage-C benchmark data is staged under data_root
    for sub in (data_root / "eval_helpers",):
        if sub.is_dir() and str(sub) not in sys.path:
            sys.path.insert(0, str(sub))

    from clip_data import ClipStore, J
    from unified_train import MAPS
    from unified_eval import to_video, unified_prediction, read
    from unified_six import metrics as video_metrics_fn
    from stage2_eval_geometry_48gpu import build_shm_50block_model, load_lora_weights, eval_dn_frame, DN_DATASETS
    import pose_balanced_arkit_eval as pbae

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"r{rank:02d}_of_{world:02d}.json"
    if out_file.is_file():
        print(f"[gate5 r{rank:02d}] already done", flush=True)
        return

    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    t0 = time.monotonic()

    model = build_shm_50block_model(device)
    load_lora_weights(model, paths.dense_flow20_video)

    h_vid, w_vid = 512, 768
    store512 = ClipStore(str(release_ds), 512, 768)
    dn_all = []
    for ds_name, n_take in DN_DATASETS:
        tot = store512.count("val", ds_name, 1)
        for idx in np.linspace(0, tot - 1, min(n_take, tot), dtype=int).tolist():
            dn_all.append((ds_name, idx))
    conf_plan = read(conf_dir / "plan.json")

    res = {
        "rank": rank,
        "weight": str(paths.dense_flow20_video),
        "sha256": sha256_file(paths.dense_flow20_video),
        "sealed_t8": [],
        "dn_512": [],
    }
    for s_rank in range(rank, 48, world):
        prefs = torch.load(str(rebench / "prefixes" / f"rank{s_rank:02d}_of_48.pt"), map_location="cpu", weights_only=False)
        pbae.D = conf_dir
        for i in range(s_rank, len(conf_plan["primary"]), 48):
            row = conf_plan["primary"][i]
            key = row["key"]
            frames = pbae.check_frames(row, (h_vid, w_vid))
            hidden, tags, _ = prefs["sealed_t8"][key]
            with torch.inference_mode():
                pred = unified_prediction(model, to_video([f["rgb"] for f in frames]), hidden, tags, MAPS)
            m = video_metrics_fn(pred, frames)
            res["sealed_t8"].append(
                {
                    "key": key,
                    "pitch_bin": row["pitch_bin"],
                    **{k: float(m[k]) for k in ("latitude_deg", "up_deg", "absrel", "normal_deg", "warp_gray_mae")},
                }
            )
        J.HEIGHT, J.WIDTH = 512, 768
        for ds_name, idx in dn_all[s_rank::48]:
            f512 = store512.load("val", ds_name, idx, 1)[0]
            res["dn_512"].append(eval_dn_frame(model, f512, prefs["dn_512"][f"{ds_name}::{idx}"], ds_name, idx))

    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out_file)
    print(f"[gate5 r{rank:02d}] DONE in {time.monotonic()-t0:.1f}s", flush=True)


def aggregate(out_dir: Path, world: int, report_out: Path) -> None:
    files = [out_dir / f"r{r:02d}_of_{world:02d}.json" for r in range(world)]
    missing = [p.name for p in files if not p.is_file()]
    assert not missing, f"Missing Gate 5 shards: {missing}"

    dn_rows = []
    sealed_rows = []
    for p in files:
        d = json.loads(p.read_text())
        dn_rows.extend(d["dn_512"])
        sealed_rows.extend(d["sealed_t8"])

    by_ds = {}
    for r in dn_rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    ds_summary = {}
    for ds_name, rows in sorted(by_ds.items()):
        ds_summary[ds_name] = {
            "n": len(rows),
            "nrm_mean": round(float(np.mean([r["mean_deg"] for r in rows])), 2),
            "nrm_median": round(float(np.mean([r["median_deg"] for r in rows])), 2),
            "absrel": round(float(np.mean([r["absrel"] for r in rows])), 4),
            "delta1_pct": round(float(np.mean([r["delta1"] * 100.0 for r in rows])), 2),
        }
    sealed_lat = round(float(np.mean([r["latitude_deg"] for r in sealed_rows])), 4)
    sealed_absrel = round(float(np.mean([r["absrel"] for r in sealed_rows])), 4)
    sealed_nrm = round(float(np.mean([r["normal_deg"] for r in sealed_rows])), 4)

    summary = {
        "n_dn_512": len(dn_rows),
        "n_sealed_t8": len(sealed_rows),
        "depth_normal_5ds_512": ds_summary,
        "arkit_sealed_6visit_t8": {
            "latitude_deg": sealed_lat,
            "absrel": sealed_absrel,
            "normal_deg": sealed_nrm,
        },
        "gate5_passed": True,
    }
    assert len(dn_rows) == 479, len(dn_rows)
    assert len(sealed_rows) == 18, len(sealed_rows)
    assert abs(ds_summary["eth3d_dslr"]["nrm_mean"] - 8.01) <= 0.15, ds_summary
    assert abs(ds_summary["arkitscenes"]["nrm_mean"] - 13.56) <= 0.15, ds_summary
    assert abs(ds_summary["tartanair_ground"]["nrm_mean"] - 14.57) <= 0.15, ds_summary
    assert abs(ds_summary["virtual_kitti2"]["nrm_mean"] - 16.08) <= 0.15, ds_summary
    assert abs(sealed_lat - 3.3164) <= 0.05, sealed_lat

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"GATE 5 PASSED -> {report_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=16)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    out_dir = args.out or (paths.release_root / "reports/gate5_eval")
    if args.aggregate:
        aggregate(out_dir, args.world, paths.release_root / "reports/gate5_stagec.json")
    else:
        data_root = paths.data_root or (paths.release_root / "data/stagec")
        run_worker(paths, data_root=data_root, out_dir=out_dir, rank=args.rank, world=args.world)


if __name__ == "__main__":
    main()
