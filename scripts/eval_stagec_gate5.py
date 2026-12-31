#!/usr/bin/env python3
"""Gate 5 Verification (Flow20 Slot): 5-dataset 479 frames + ARKitScenes T=8 Sealed 6-Visit
on merged geometry/dense_flow20_video.safetensors.

Supports sharded execution (`--rank r --world 16`) across the 48 prefix shards (`range(rank, 48, world)`)
and `--aggregate` verification of completion and metric validity.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths, sha256_file


def _generate_prefixes(paths, device, shards, store, dn_all, conf_plan, pbae):
    """Encode the middle frame of each video and each single image, matching geometry training."""
    import gc
    from PIL import Image
    from spatialworld_r1.stagec.clip_data import J
    from spatialworld_r1.understanding import encode_layer50_prefix, load_qwen_for_generation

    generated = {}
    qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)

    def encode(rgb):
        image = Image.fromarray(rgb.detach().cpu().permute(1, 2, 0).numpy())
        hidden, tags = encode_layer50_prefix(qwen, image)
        return hidden.cpu(), tags.cpu(), None

    for s_rank in shards:
        prefs = {"sealed_t8": {}, "dn_512": {}}
        for i in range(s_rank, len(conf_plan["primary"]), 48):
            row = conf_plan["primary"][i]
            frames = pbae.check_frames(row, (512, 768))
            prefs["sealed_t8"][row["key"]] = encode(frames[len(frames) // 2]["rgb"])
        J.HEIGHT, J.WIDTH = 512, 768
        for ds_name, idx in dn_all[s_rank::48]:
            frame = store.load("val", ds_name, idx, 1)[0]
            prefs["dn_512"][f"{ds_name}::{idx}"] = encode(frame["rgb"])
        generated[s_rank] = prefs
    del qwen
    gc.collect()
    torch.cuda.empty_cache()
    return generated


def run_worker(paths, *, data_root: Path, out_dir: Path, rank: int, world: int) -> None:
    ensure_runtime_paths()
    rebench = data_root / "rebench"
    conf_dir = data_root / "confirmation-inputs"
    release_ds = data_root / "clip_store"

    from spatialworld_r1.stagec.clip_data import ClipStore, J
    from spatialworld_r1.stagec.model import MAPS, load_model
    from spatialworld_r1.stagec.unified_eval import to_video, unified_prediction, read
    from spatialworld_r1.stagec.unified_six import metrics as video_metrics_fn
    from spatialworld_r1.stagec.stage2_eval_geometry_48gpu import eval_dn_frame, DN_DATASETS
    from spatialworld_r1.stagec import pose_balanced_arkit_eval as pbae

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"r{rank:02d}_of_{world:02d}.json"
    if out_file.is_file():
        print(f"[gate5 r{rank:02d}] already done", flush=True)
        return

    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    t0 = time.monotonic()

    required = [release_ds / "clip-index.json", conf_dir / "plan.json"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Stage-C evaluation inputs: {missing}")

    h_vid, w_vid = 512, 768
    store512 = ClipStore(str(release_ds), 512, 768)
    dn_all = []
    for ds_name, n_take in DN_DATASETS:
        tot = store512.count("val", ds_name, 1)
        for idx in np.linspace(0, tot - 1, min(n_take, tot), dtype=int).tolist():
            dn_all.append((ds_name, idx))
    conf_plan = read(conf_dir / "plan.json")
    pbae.D = conf_dir
    absent = [s for s in range(rank, 48, world) if not (rebench / "prefixes" / f"rank{s:02d}_of_48.pt").is_file()]
    generated = _generate_prefixes(paths, device, absent, store512, dn_all, conf_plan, pbae) if absent else {}
    model = load_model(paths, device)

    res = {
        "rank": rank,
        "weight": str(paths.dense_flow20_video),
        "sha256": sha256_file(paths.dense_flow20_video),
        "sealed_t8": [],
        "dn_512": [],
    }
    for s_rank in range(rank, 48, world):
        if s_rank in generated:
            prefs = generated.pop(s_rank)
        else:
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


def _check_metric(row: dict, key: str, minimum: float, maximum: float | None = None) -> None:
    assert key in row, f"Missing evaluation metric: {key}"
    value = row[key]
    assert isinstance(value, (int, float)) and not isinstance(value, bool), f"Invalid evaluation metric: {key}"
    assert math.isfinite(value), f"Nonfinite evaluation metric: {key}"
    assert value >= minimum and (maximum is None or value <= maximum), f"Out-of-range evaluation metric: {key}"


def aggregate(out_dir: Path, world: int, report_out: Path) -> None:
    files = [out_dir / f"r{r:02d}_of_{world:02d}.json" for r in range(world)]
    missing = [p.name for p in files if not p.is_file()]
    assert not missing, f"Missing Gate 5 shards: {missing}"

    dn_rows = []
    sealed_rows = []
    checksums = set()
    for rank, p in enumerate(files):
        d = json.loads(p.read_text())
        assert d.get("rank") == rank, f"Unexpected rank in {p.name}"
        assert isinstance(d.get("sha256"), str) and len(d["sha256"]) == 64, f"Missing checkpoint checksum in {p.name}"
        checksums.add(d["sha256"])
        dn_rows.extend(d["dn_512"])
        sealed_rows.extend(d["sealed_t8"])
    assert len(checksums) == 1, "Evaluation shards used different checkpoints"

    assert len(dn_rows) == 479, len(dn_rows)
    assert len(sealed_rows) == 18, len(sealed_rows)

    by_ds = {}
    for r in dn_rows:
        _check_metric(r, "mean_deg", 0.0, 180.0)
        _check_metric(r, "median_deg", 0.0, 180.0)
        _check_metric(r, "absrel", 0.0)
        _check_metric(r, "delta1", 0.0, 1.0)
        _check_metric(r, "depth_mae", 0.0)
        _check_metric(r, "normal_mae", 0.0)
        by_ds.setdefault(r["dataset"], []).append(r)
    for r in sealed_rows:
        _check_metric(r, "latitude_deg", 0.0, 180.0)
        _check_metric(r, "up_deg", 0.0, 180.0)
        _check_metric(r, "absrel", 0.0)
        _check_metric(r, "normal_deg", 0.0, 180.0)
        _check_metric(r, "warp_gray_mae", 0.0)

    expected = {
        "nyuv2_labeled": 101,
        "eth3d_dslr": 78,
        "arkitscenes": 100,
        "tartanair_ground": 100,
        "virtual_kitti2": 100,
    }
    actual = {name: len(rows) for name, rows in by_ds.items()}
    assert actual == expected, f"Incomplete depth/normal evaluation: {actual}"
    dn_ids = [(r["dataset"], r["index"]) for r in dn_rows]
    assert len(set(dn_ids)) == len(dn_ids), "Duplicate depth/normal evaluation samples"
    sealed_ids = [r["key"] for r in sealed_rows]
    assert len(set(sealed_ids)) == len(sealed_ids), "Duplicate video evaluation samples"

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

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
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
    if args.world < 1 or not 0 <= args.rank < args.world:
        ap.error("--world must be positive and --rank must be in [0, world)")

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    out_dir = args.out or (paths.release_root / "reports/gate5_eval")
    if args.aggregate:
        aggregate(out_dir, args.world, paths.release_root / "reports/gate5_stagec.json")
    else:
        data_root = paths.data_root or (paths.release_root / "data/stagec")
        run_worker(paths, data_root=data_root, out_dir=out_dir, rank=args.rank, world=args.world)


if __name__ == "__main__":
    main()
