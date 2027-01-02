#!/usr/bin/env python3
"""Official 3x2k Camera Perception Evaluation (MegaDepth-2k, TartanAir-2k, LaMAR-2k) on merged SpatialWM.

Evaluates `understanding/imago_understanding_final_merged.pt` via `load_understanding_cogt()`
under `transformers==4.57.5`, reporting all 12 GeoCalib metrics (Roll/Pitch/vFoV median error
and AUC@1/5/10) for Direct (`sq_orig`), geometry-conditioned inference (`cogt_maps`) and
orientation refinement (`cogt`) on identical square crops. The optional augmented protocol
combines multiple input views and reports its results separately.
"""

from __future__ import annotations

import argparse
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

from scripts.camera_views import add_camera_protocol_argument, camera_views, iter_camera_images
from scripts.eval_workers import _gather_shards, _init_workers
from spatialwm.cogt import CoGTMaps, add_cogt_arguments, default_cache_dir, prepare_missing_maps, refine_camera
from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.understanding import load_understanding_cogt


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
    from spatialwm_state.understanding.benchmarks import full_vfov

    if cam is None or len(cam) != 3 or not all(map(math.isfinite, cam)) or not (0.0 < float(cam[2]) < 180.0):
        return None
    return [float(cam[0]), float(cam[1]), float(full_vfov(float(cam[2]), scale))]


@torch.no_grad()
def _predict_batch(model, q_dir: list[int], imgs: list[Image.Image], cogt_maps=None) -> list[tuple[float, float, float] | None]:
    from cogt_v6_arch import cogt_memory_scope
    from spatialwm_state.understanding.train import dense_frame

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


def _evaluate_batch(model, q_dir, cogt_maps, image_dir: Path, rows: list[dict], protocol: str) -> list[dict]:
    """Use the same unflipped views for Direct, geometric memory and field fitting."""
    views = [camera_views(image_dir / row["fname"], protocol) for row in rows]
    sq = [v[0][0] for v in views]
    direct_sq = _predict_batch(model, q_dir, sq)
    if protocol == "augmented":
        nt = [v[1][0] for v in views]
        flip_sq = _predict_batch(model, q_dir, [ImageOps.mirror(im) for im in sq])
        direct_nt = _predict_batch(model, q_dir, nt)
        flip_nt = _predict_batch(model, q_dir, [ImageOps.mirror(im) for im in nt])
    if cogt_maps is not None:
        cogt_sq = _predict_batch(model, q_dir, sq, cogt_maps)
        if protocol == "augmented":
            cogt_nt = _predict_batch(model, q_dir, nt, cogt_maps)

    records = []
    for i, row in enumerate(rows):
        ss = views[i][0][1]
        direct = _to_full(direct_sq[i], ss)
        rec = dict(
            key=row["fname"],
            camera=[math.degrees(float(row[c])) for c in ("roll", "pitch", "vfov")],
            sq_orig=direct,
        )
        if protocol == "augmented":
            ns = views[i][1][1]
            native = _to_full(direct_nt[i], ns)
            sq_sym = _avg_angles(direct, _sym_flip(_to_full(flip_sq[i], ss)))
            nt_sym = _avg_angles(native, _sym_flip(_to_full(flip_nt[i], ns)))
            blend = _avg_angles(nt_sym, sq_sym, 0.75)
            if nt_sym is not None and sq_sym is not None:
                blend[2] = 0.85 * nt_sym[2] + 0.15 * sq_sym[2]
            rec.update(sq_sym=sq_sym, nt_orig=native, nt_sym=nt_sym, blend_geo=blend)

        if cogt_maps is not None:
            base = _to_full(cogt_sq[i], ss)
            if protocol == "augmented":
                generated = _avg_angles(_to_full(cogt_nt[i], ns), base, 0.75)
                base = _avg_angles(blend, generated) if generated is not None else None
            # Keep a failed prediction in the denominator. The fitted field can
            # correct an orientation but cannot substitute for the model estimate.
            rec.update(cogt_maps=base, cogt=base)
            candidates = []
            for image, scale in views[i]:
                field = cogt_maps.load(image)
                fitted = _to_full([float(x) for x in field["camera"]], scale)
                residual = float(field["residual"])
                if fitted is not None and math.isfinite(residual):
                    candidates.append((residual, fitted))
            if candidates:
                residual, fitted = min(candidates, key=lambda x: x[0])
                rec.update(field_camera=fitted, field_residual=residual,
                           cogt=refine_camera(base, fitted, residual))
        records.append(rec)
    return records


def _camera_modes(protocol: str, direct_only: bool) -> list[str]:
    modes = ["sq_orig"]
    if protocol == "augmented":
        modes.extend(["sq_sym", "nt_orig", "nt_sym", "blend_geo"])
    if not direct_only:
        modes.extend(["cogt_maps", "cogt"])
    return modes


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
    add_camera_protocol_argument(ap)
    add_cogt_arguments(ap)
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()

    from cogt_paper_eval import load_truth

    rank = args.rank if args.rank >= 0 else int(os.environ.get("RANK", "0"))
    world = args.world if args.world > 0 else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    benches = [x.strip() for x in args.benches.split(",") if x.strip()]
    if not 0 <= rank < world:
        ap.error("Expected 0 <= rank < world")
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if not benches or len(set(benches)) != len(benches):
        ap.error("--benches must contain distinct, nonempty names")
    bench_rows = {bench: load_truth(args.data_root, bench, False)[:args.limit] for bench in benches}

    torch.set_num_threads(2)
    _init_workers(rank, world, task="camera")
    try:
        _run(args, paths, bench_rows, rank, world, local_rank)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _run(args, paths, bench_rows, rank, world, local_rank):
    from cogt_paper_eval import json_safe
    from spatialwm_state.understanding.camera_text import QUESTIONS
    from spatialwm_state.understanding.model import chat_segment

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    protocol = args.camera_protocol
    cogt_maps = None
    if not args.direct_only:
        cache_dir = default_cache_dir(paths, args.cogt_maps)

        def camera_images():
            for bench, rows in bench_rows.items():
                yield from iter_camera_images(args.data_root / bench / "images", rows[rank::world], protocol)

        prepare_missing_maps(camera_images(), cache_dir, paths, args.generation_python)
        cogt_maps = CoGTMaps(cache_dir)

    model = load_understanding_cogt(device=device, paths=paths, strict_tf_version=True)
    q_dir, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
    suffix = "_augmented" if protocol == "augmented" else ""
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    out_path = args.out or (paths.release_root / f"reports/camera_3x2k{suffix}.json")
    results = dict(
        understanding_pt=str(paths.understanding_pt), world_size=world, camera_protocol=protocol,
        direct_only=args.direct_only, limit=args.limit, benchmarks={},
    )
    for bench, rows in bench_rows.items():
        t0 = time.monotonic()
        mine = rows[rank::world]
        local = []
        for start in range(0, len(mine), args.batch_size):
            batch = mine[start:start + args.batch_size]
            local.extend(_evaluate_batch(model, q_dir, cogt_maps, args.data_root / bench / "images", batch, protocol))

        recs = _gather_shards(local, rank, world)
        if rank != 0:
            continue
        recs.sort(key=lambda r: r["key"])
        if [r["key"] for r in recs] != sorted(row["fname"] for row in rows):
            raise ValueError(f"{bench}: camera predictions do not cover the expected image IDs exactly")
        bench_out = dict(dt_s=round(time.monotonic() - t0, 1))
        for mode in _camera_modes(protocol, args.direct_only):
            sm = summarize_12(recs, mode)
            bench_out[mode] = sm
            print(
                f"CAM [{protocol} {bench:11s}] {mode:9s} | Mean@1={sm['mean_auc1_pct']:5.2f}% | "
                f"R {sm['roll_err']:.2f}/{sm['roll_auc1']:.2f} | P {sm['pitch_err']:.2f}/{sm['pitch_auc1']:.2f} | "
                f"F {sm['vfov_err']:.2f}/{sm['vfov_auc1']:.2f}",
                flush=True,
            )
        results["benchmarks"][bench] = bench_out

    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_safe(results), indent=2, allow_nan=False) + "\n")
        print(f"CAMERA_EVAL_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
