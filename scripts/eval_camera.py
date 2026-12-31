#!/usr/bin/env python3
"""Official 3x2k Camera Perception Evaluation (MegaDepth-2k, TartanAir-2k, LaMAR-2k) on merged SpatialWorld-R1.

Evaluates `understanding/imago_understanding_final_merged.pt` via `load_understanding_cogt()`
under `transformers==4.57.5`, reporting all 12 GeoCalib metrics (Roll/Pitch/vFoV median error
and AUC@1/5/10) for Direct (`sq_orig`) and CoGT (`cogt`). CoGT feeds four-step DiT geometry
back into the understanding model and applies residual-gated perspective-field refinement.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1.cogt import CoGTMaps, add_cogt_arguments, default_cache_dir, prepare_missing_maps, refine_camera
from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.understanding import load_understanding_cogt


def _wrap_roll(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _avg_angles(a: list[float] | None, b: list[float] | None, wa: float = 0.5) -> list[float] | None:
    if a is None:
        return b
    if b is None:
        return a
    wb = 1.0 - wa
    dr = _wrap_roll(b[0] - a[0])
    r = _wrap_roll(a[0] + wb * dr)
    p = wa * a[1] + wb * b[1]
    f = wa * a[2] + wb * b[2]
    return [float(r), float(p), float(f)]


def _sym_flip(cam: list[float] | None) -> list[float] | None:
    if cam is None:
        return None
    return [float(_wrap_roll(-cam[0])), float(cam[1]), float(cam[2])]


def _to_full(cam, scale: float) -> list[float] | None:
    from spatialworld_r1_state.understanding.benchmarks import full_vfov

    if cam is None or len(cam) != 3 or not all(map(math.isfinite, cam)) or not (0.0 < float(cam[2]) < 180.0):
        return None
    return [float(cam[0]), float(cam[1]), float(full_vfov(float(cam[2]), scale))]


@torch.no_grad()
def _predict_batch(model, q_dir: list[int], imgs: list[Image.Image], cogt_maps=None) -> list[tuple[float, float, float] | None]:
    from cogt_v6_arch import cogt_memory_scope
    from spatialworld_r1_state.understanding.train import dense_frame

    out: list[tuple[float, float, float] | None] = [None] * len(imgs)
    if cogt_maps is not None:
        # Each image has its own geometric memory.
        model._cogt_task = "camera"
        try:
            for i, im in enumerate(imgs):
                pix, grid = model.vision_inputs([im])
                pref = model.encode_prefix(pix, grid, hidden=False)
                fr = torch.stack([dense_frame(im)]) if model.geometry is not None else None
                view = model.build_clean_direct_view(pix, grid, images=fr, force_3d=True)
                pack = cogt_maps.pack([im], camera=True)
                mem = model.encode_cogt_memory(
                    view, pack["maps"].float().to(model.device),
                    extrinsics=pack["extrinsics"], intrinsics=pack["intrinsics"], scene_stats=pack["scene_stats"],
                )
                ib = model.image_block(model.image_tokens(grid)[0])
                with cogt_memory_scope(model, mem):
                    _, ests = model.generate_with_expected_decimals(pref, [ib + q_dir], view=view, max_new_tokens=48)
                out[i] = ests[0]
        finally:
            model._cogt_task = "qa"
        return out

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, im in enumerate(imgs):
        groups.setdefault(im.size, []).append(idx)
    for idxs in groups.values():
        sub = [imgs[i] for i in idxs]
        pix, grid = model.vision_inputs(sub)
        pref = model.encode_prefix(pix, grid, hidden=False)
        fr = torch.stack([dense_frame(im) for im in sub]) if model.geometry is not None else None
        if hasattr(model, "build_clean_direct_view"):
            view = model.build_clean_direct_view(pix, grid, images=fr, force_3d=True)
        else:
            view = model.view_images(pix, grid, fr)
        ib = model.image_block(model.image_tokens(grid)[0])
        with cogt_memory_scope(model, None):
            _, ests = model.generate_with_expected_decimals(pref, [ib + q_dir] * len(sub), view=view, max_new_tokens=48)
        for i, est in zip(idxs, ests):
            out[i] = est
    return out


def summarize_12(recs: list[dict], key: str) -> dict:
    from cogt_paper_eval import json_safe, score_camera_records

    sub = [dict(camera=r["camera"], pred=r[key]) for r in recs]
    m = score_camera_records(sub)
    mean1 = 100.0 * (m["roll/geocalib_auc@1"] + m["pitch/geocalib_auc@1"] + m["vfov/geocalib_auc@1"]) / 3.0
    return dict(
        n=len(sub),
        mean_auc1_pct=round(mean1, 2),
        roll_err=round(float(m["roll/median_err"]), 2),
        roll_auc1=round(100.0 * float(m["roll/geocalib_auc@1"]), 2),
        roll_auc5=round(100.0 * float(m["roll/geocalib_auc@5"]), 2),
        roll_auc10=round(100.0 * float(m["roll/geocalib_auc@10"]), 2),
        pitch_err=round(float(m["pitch/median_err"]), 2),
        pitch_auc1=round(100.0 * float(m["pitch/geocalib_auc@1"]), 2),
        pitch_auc5=round(100.0 * float(m["pitch/geocalib_auc@5"]), 2),
        pitch_auc10=round(100.0 * float(m["pitch/geocalib_auc@10"]), 2),
        vfov_err=round(float(m["vfov/median_err"]), 2),
        vfov_auc1=round(100.0 * float(m["vfov/geocalib_auc@1"]), 2),
        vfov_auc5=round(100.0 * float(m["vfov/geocalib_auc@5"]), 2),
        vfov_auc10=round(100.0 * float(m["vfov/geocalib_auc@10"]), 2),
        raw=json_safe(m),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True, help="Directory containing megadepth2k/, tartanair/, lamar2k/")
    ap.add_argument("--benches", type=str, default="megadepth2k,tartanair,lamar2k")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--world", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N images of each benchmark")
    ap.add_argument("--direct-only", action="store_true", help="Run only the image-based camera estimates")
    add_cogt_arguments(ap)
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()

    from cogt_paper_eval import load_truth
    from spatialworld_r1_state.understanding.benchmarks import SQUARE
    from spatialworld_r1_state.understanding.camera_text import QUESTIONS
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.puffin import to_bucket

    rank = args.rank if args.rank >= 0 else int(os.environ.get("RANK", "0"))
    world = args.world if args.world > 0 else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.set_num_threads(2)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    benches = [x.strip() for x in args.benches.split(",") if x.strip()]
    bench_rows = {}
    for bench in benches:
        rows = load_truth(args.data_root, bench, False)
        if args.limit is not None:
            if args.limit < 1:
                ap.error("--limit must be positive")
            rows = rows[:args.limit]
        bench_rows[bench] = rows

    cogt_maps = None
    if not args.direct_only:
        cache_dir = default_cache_dir(paths, args.cogt_maps)

        def camera_images():
            for bench in benches:
                for row in bench_rows[bench][rank::world]:
                    with Image.open(args.data_root / bench / "images" / row["fname"]) as src:
                        rgb = src.convert("RGB")
                    yield to_bucket(rgb, SQUARE)[0]
                    yield to_bucket(rgb, None)[0]

        prepare_missing_maps(camera_images(), cache_dir, paths, args.generation_python)
        cogt_maps = CoGTMaps(cache_dir)

    model = load_understanding_cogt(device=device, paths=paths, strict_tf_version=True)
    q_dir, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
    out_path = args.out or (paths.release_root / "reports/camera_3x2k.json")

    results = dict(understanding_pt=str(paths.understanding_pt), world_size=world, benchmarks={})
    for bench in benches:
        t0 = time.monotonic()
        rows = bench_rows[bench]
        mine = rows[rank::world]
        local = []
        for start in range(0, len(mine), args.batch_size):
            blk = mine[start : start + args.batch_size]
            sq_imgs, sq_flips, sq_scales = [], [], []
            nt_imgs, nt_flips, nt_scales = [], [], []
            gts, keys = [], []
            for row in blk:
                with Image.open(args.data_root / bench / "images" / row["fname"]) as src:
                    rgb = src.convert("RGB")
                gts.append([math.degrees(float(row[c])) for c in ("roll", "pitch", "vfov")])
                keys.append(row["fname"])
                im_sq, k_sq = to_bucket(rgb, SQUARE)
                im_nt, k_nt = to_bucket(rgb, None)
                sq_imgs.append(im_sq)
                sq_flips.append(ImageOps.mirror(im_sq))
                sq_scales.append(1.0 / k_sq)
                nt_imgs.append(im_nt)
                nt_flips.append(ImageOps.mirror(im_nt))
                nt_scales.append(1.0 / k_nt)

            p_sq = _predict_batch(model, q_dir, sq_imgs)
            p_sqf = _predict_batch(model, q_dir, sq_flips)
            p_nt = _predict_batch(model, q_dir, nt_imgs)
            p_ntf = _predict_batch(model, q_dir, nt_flips)

            if cogt_maps is not None:
                c_sq_cogt = _predict_batch(model, q_dir, sq_imgs, cogt_maps)
                c_nt_cogt = _predict_batch(model, q_dir, nt_imgs, cogt_maps)

            for j, (k, gt, c_sq, c_sqf, s_sq, c_nt, c_ntf, s_nt) in enumerate(zip(
                keys, gts, p_sq, p_sqf, sq_scales, p_nt, p_ntf, nt_scales
            )):
                f_sq = _to_full(c_sq, s_sq)
                f_sqf = _sym_flip(_to_full(c_sqf, s_sq))
                f_nt = _to_full(c_nt, s_nt)
                f_ntf = _sym_flip(_to_full(c_ntf, s_nt))
                sq_sym = _avg_angles(f_sq, f_sqf, 0.5)
                nt_sym = _avg_angles(f_nt, f_ntf, 0.5)
                if nt_sym is not None and sq_sym is not None:
                    b_rp = _avg_angles(nt_sym, sq_sym, 0.75)
                    b_vf = 0.85 * nt_sym[2] + 0.15 * sq_sym[2]
                    blend_geo = [b_rp[0], b_rp[1], float(b_vf)]
                else:
                    blend_geo = nt_sym or sq_sym
                rec = dict(key=k, camera=gt, sq_orig=f_sq, sq_sym=sq_sym, nt_orig=f_nt, nt_sym=nt_sym, blend_geo=blend_geo)
                if cogt_maps is not None:
                    g_sq = _to_full(c_sq_cogt[j], s_sq)
                    g_nt = _to_full(c_nt_cogt[j], s_nt)
                    # Combine geometry-conditioned estimates with the symmetric image-based estimates.
                    base = blend_geo
                    if g_nt is not None or g_sq is not None:
                        generated = _avg_angles(g_nt, g_sq, 0.75)
                        base = _avg_angles(blend_geo, generated, 0.5)
                    sq_map = cogt_maps.load(sq_imgs[j])
                    nt_map = cogt_maps.load(nt_imgs[j])
                    candidates = []
                    for m, scale in ((sq_map, s_sq), (nt_map, s_nt)):
                        fitted = _to_full([float(x) for x in m["camera"]], scale)
                        residual = float(m["residual"])
                        if fitted is not None and math.isfinite(residual):
                            candidates.append((residual, fitted))
                    refined = base
                    if candidates:
                        residual, fitted = min(candidates, key=lambda x: x[0])
                        refined = refine_camera(base, fitted, residual)
                        rec.update(field_camera=fitted, field_residual=residual)
                    rec.update(cogt_maps=base, cogt=refined)
                local.append(rec)

        if world > 1:
            shard_dir = out_path.parent / "_cam_shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            tmp = shard_dir / f"{bench}.r{rank:02d}.tmp"
            sp = shard_dir / f"{bench}.r{rank:02d}.json"
            tmp.write_text(json.dumps(local))
            tmp.replace(sp)
            if rank == 0:
                while not all((shard_dir / f"{bench}.r{r:02d}.json").is_file() for r in range(world)):
                    time.sleep(0.5)
                gathered = [json.loads((shard_dir / f"{bench}.r{r:02d}.json").read_text()) for r in range(world)]
            else:
                gathered = None
        else:
            gathered = [local]
        if rank == 0:
            recs = sorted([r for part in gathered for r in part], key=lambda x: x["key"])
            bench_out = dict(dt_s=round(time.monotonic() - t0, 1))
            modes = ["sq_orig", "sq_sym", "nt_orig", "nt_sym", "blend_geo"]
            if cogt_maps is not None:
                modes += ["cogt_maps", "cogt"]
            for mode in modes:
                sm = summarize_12(recs, mode)
                bench_out[mode] = sm
                print(
                    f"CAM [{bench:11s}] {mode:9s} | Mean@1={sm['mean_auc1_pct']:5.2f}% | "
                    f"R {sm['roll_err']:.2f}/{sm['roll_auc1']:.2f} | P {sm['pitch_err']:.2f}/{sm['pitch_auc1']:.2f} | F {sm['vfov_err']:.2f}/{sm['vfov_auc1']:.2f}",
                    flush=True,
                )
            results["benchmarks"][bench] = bench_out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2) + "\n")

    if rank == 0:
        print(f"CAMERA_EVAL_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
