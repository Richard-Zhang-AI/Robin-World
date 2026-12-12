#!/usr/bin/env python3
"""Gate 4 Verification: Official NYUv2-654 FP64 evaluation (MoGe ROE + DSINE) on merged dense_e2e_640.safetensors.

Supports running a single worker shard (`--rank r --world W`) or aggregating all shards (`--aggregate`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from robin_world.backbone import RobinGeometryBackbone
from robin_world.config import ensure_runtime_paths, resolve_release_paths
from robin_world.geometry import H_HR, W_HR, crop_box, intrinsics_from_vfov, predict_geometry_ms4
from robin_world.understanding import encode_layer50_prefix, load_qwen_for_generation

GOLDEN_MS4 = {
    "d_rel": 0.0278,
    "d_d1": 0.9871,
    "p_rel": 0.0337,
    "p_d1": 0.9844,
    "n_mean": 12.32,
    "n_median": 6.22,
    "n_1125": 67.98,
    "n_30": 89.32,
    "n_gt90": 0.50,
}


def _resize_u8(im_3hw: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(im_3hw[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)


def _pil_from_u8(im_3hw: torch.Tensor) -> Image.Image:
    return Image.fromarray(im_3hw.permute(1, 2, 0).numpy())


def aggregate(out_dir: Path, world: int, ckpt_path: Path, report_out: Path) -> None:
    m_files = [out_dir / f"moge.r{r:02d}.jsonl" for r in range(world)]
    d_files = [out_dir / f"dsine.r{r:02d}.pt" for r in range(world)]
    missing_m = [p.name for p in m_files if not p.is_file()]
    missing_d = [p.name for p in d_files if not p.is_file()]
    assert not missing_m and not missing_d, f"Missing shards: moge={missing_m}, dsine={missing_d}"

    rows = [json.loads(l) for p in m_files for l in p.read_text().splitlines() if l.strip()]
    assert len(rows) == 654 and len({r["idx"] for r in rows}) == 654, f"Expected 654 unique rows, got {len(rows)}"

    summary = {"checkpoint": str(ckpt_path), "n_images": 654, "resolution": "640x864", "modes": {}}
    for m in ("base1", "flip2", "ms4"):
        dr = float(np.mean([r[m]["d_rel"] for r in rows]))
        dd = float(np.mean([r[m]["d_d1"] for r in rows]))
        pr = float(np.mean([r[m]["p_rel"] for r in rows]))
        pd = float(np.mean([r[m]["p_d1"] for r in rows]))
        errs = torch.cat([torch.load(p, map_location="cpu", weights_only=True)[m].float() for p in d_files])
        nm = float(errs.mean())
        nmed = float(errs.median())
        nrmse = float(torch.sqrt((errs ** 2).mean()))
        a11 = float((errs < 11.25).float().mean() * 100.0)
        a22 = float((errs < 22.5).float().mean() * 100.0)
        a30 = float((errs < 30.0).float().mean() * 100.0)
        gt90 = float((errs > 90.0).float().mean() * 100.0)
        summary["modes"][m] = dict(
            d_rel=dr, d_d1=dd, p_rel=pr, p_d1=pd,
            n_mean=nm, n_median=nmed, n_rmse=nrmse,
            n_1125=a11, n_225=a22, n_30=a30, n_gt90=gt90,
        )
        print(
            f"[Gate 4 {m:5s}] AbsRel={dr:.4f} d1={dd:.4f} | Rel^P={pr:.4f} d1^P={pd:.4f} | "
            f"Mean={nm:.2f} Med={nmed:.2f} a11={a11:.2f}% a30={a30:.2f}% >90={gt90:.2f}%",
            flush=True,
        )

    ms4 = summary["modes"]["ms4"]
    assert abs(ms4["d_rel"] - GOLDEN_MS4["d_rel"]) <= 5e-4, ms4
    assert abs(ms4["d_d1"] - GOLDEN_MS4["d_d1"]) <= 5e-4, ms4
    assert abs(ms4["p_rel"] - GOLDEN_MS4["p_rel"]) <= 5e-4, ms4
    assert abs(ms4["p_d1"] - GOLDEN_MS4["p_d1"]) <= 5e-4, ms4
    assert abs(ms4["n_mean"] - GOLDEN_MS4["n_mean"]) <= 0.03, ms4
    summary["gate4_passed"] = True
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"GATE 4 PASSED -> {report_out}", flush=True)


@torch.no_grad()
def run_worker(
    paths,
    *,
    data_root: Path,
    out_dir: Path,
    vfov_json: Path | None,
    rank: int,
    world: int,
    limit: int,
) -> None:
    ensure_runtime_paths()
    import dsine_utils
    import utils3d_moge as utils3d
    from moge.test.metrics import compute_metrics

    out_dir.mkdir(parents=True, exist_ok=True)
    moge_out = out_dir / f"moge.r{rank:02d}.jsonl"
    dsine_out = out_dir / f"dsine.r{rank:02d}.pt"

    moge_dir = data_root / "data_moge"
    dsine_dir = data_root / "data_dsine"
    all_idxs = list(range(654)) if limit >= 654 else np.linspace(0, 653, limit, dtype=int).tolist()
    my_idxs = all_idxs[rank::world]
    if not my_idxs:
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    t0 = time.monotonic()

    # Pass 1: Extract Layer-50 prefixes (`orig`, `flip`, `crop092`, `crop092_flip`)
    qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
    prefs: dict[tuple[str, int], dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    y0, y1, x0, x1 = crop_box(480, 640, 0.92)
    for sub, src_dir in (("moge", moge_dir), ("dsine", dsine_dir)):
        for idx in my_idxs:
            im = torch.load(src_dir / f"{idx:04d}.pt", map_location="cpu", weights_only=True)["image"]
            im_hr = _resize_u8(im, H_HR, W_HR)
            im_hr_f = torch.flip(im_hr, dims=[2]).contiguous()
            imc = _resize_u8(im[:, y0:y1, x0:x1], H_HR, W_HR)
            imc_f = torch.flip(imc, dims=[2]).contiguous()
            prefs[(sub, idx)] = {
                "orig": encode_layer50_prefix(qwen, _pil_from_u8(im_hr)),
                "flip": encode_layer50_prefix(qwen, _pil_from_u8(im_hr_f)),
                "crop092": encode_layer50_prefix(qwen, _pil_from_u8(imc)),
                "crop092_flip": encode_layer50_prefix(qwen, _pil_from_u8(imc_f)),
            }
    del qwen
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[gate4 r{rank:02d}] prefixes done ({len(my_idxs)} imgs) in {time.monotonic()-t0:.1f}s", flush=True)

    # Pass 2: 1-NFE Stage-I Evaluation (`dense_e2e_640`)
    bb = RobinGeometryBackbone(device=device, adapter_slot="dense_e2e_640", with_vae=True, paths=paths)
    vfov_map = json.loads(vfov_json.read_text()) if (vfov_json is not None and vfov_json.is_file()) else {}

    rows = []
    for idx in my_idxs:
        mb = torch.load(moge_dir / f"{idx:04d}.pt", map_location="cpu", weights_only=True)
        gt_z, mask = mb["depth"].to(device), mb["mask"].to(device)
        if str(idx) in vfov_map:
            vfov = float(vfov_map[str(idx)]["cogt_sym_blend"][2])
        else:
            fy = float(mb["intrinsics"][1, 1])
            vfov = float(2.0 * np.rad2deg(np.arctan(0.5 / max(fy, 1e-6))))
        Kp = intrinsics_from_vfov(vfov, 480, 640, device)

        rec = {"idx": idx}
        for mode in ("base1", "flip2", "ms4"):
            out_g = predict_geometry_ms4(bb, mb["image"], prefs[("moge", idx)], mode=mode)
            pz = out_g.depth_m
            pp = utils3d.pt.depth_map_to_point_map(pz, intrinsics=Kp)
            m, _ = compute_metrics(
                {"depth_affine_invariant": pz, "points_affine_invariant": pp},
                {"depth": gt_z, "depth_mask": mask, "points": mb["points"].to(device), "intrinsics": mb["intrinsics"].to(device)},
                mg=["depth_affine_invariant", "points_affine_invariant"],
            )
            rec[mode] = {
                "d_rel": float(m["depth_affine_invariant"]["rel"]),
                "d_d1": float(m["depth_affine_invariant"]["delta1"]),
                "p_rel": float(m["points_affine_invariant"]["rel"]),
                "p_d1": float(m["points_affine_invariant"]["delta1"]),
            }
        rows.append(rec)
    moge_out.with_suffix(".tmp").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    moge_out.with_suffix(".tmp").replace(moge_out)

    errs = {"base1": [], "flip2": [], "ms4": []}
    for idx in my_idxs:
        db = torch.load(dsine_dir / f"{idx:04d}.pt", map_location="cpu", weights_only=True)
        gt_n, mask = db["normal_dsine"].to(device), db["mask"].to(device)
        for mode in ("base1", "flip2", "ms4"):
            out_g = predict_geometry_ms4(bb, db["image"], prefs[("dsine", idx)], mode=mode)
            e = dsine_utils.compute_normal_error(
                out_g.normal_dsine.permute(2, 0, 1)[None],
                gt_n.permute(2, 0, 1)[None],
            )[0, 0][mask].cpu().half()
            errs[mode].append(e)
    torch.save({k: torch.cat(v) for k, v in errs.items()}, str(dsine_out.with_suffix(".tmp")))
    dsine_out.with_suffix(".tmp").replace(dsine_out)
    print(f"[gate4 r{rank:02d}] DONE ({len(my_idxs)} imgs) in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None, help="Directory containing data_moge/ and data_dsine/")
    ap.add_argument("--vfov-json", type=Path, default=None, help="Optional predicted vFoV map JSON for NYUv2-654")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default="gate4_nyu654_merged")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=16)
    ap.add_argument("--limit", type=int, default=654)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    out_root = args.out or (paths.release_root / "reports/gate4_eval")
    if args.aggregate:
        aggregate(out_root / args.tag, args.world, paths.dense_e2e_640, paths.release_root / "reports/gate4_nyu654.json")
        return

    data_root = paths.data_root or (paths.release_root / "data/nyuv2")
    run_worker(
        paths,
        data_root=data_root,
        out_dir=out_root / args.tag,
        vfov_json=args.vfov_json,
        rank=args.rank,
        world=args.world,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
