"""32-GPU High-Precision CoGT v5 Geometry Map Generator (3D Feature Extractor Joint Multi-View + 504px Camera).

Generates crisp, 3D-consistent multi-frame & multi-view CoGT maps for:
  1. VSI Native 384px (3,356 train + 93 dev + 288 official test = 3,737 scenes, 16-frame joint 3D feature extractor)
  2. MindCube / SAT / VSR (all train + dev unique media items, joint multi-view 3D feature extractor on native 320px views)
  3. Camera (3,648 train + 288 dev, hybrid gravity ray + 3D feature extractor 504px depth/vFoV-ray/normal)

Every `.pt` file is written atomically and contains:
  - `maps`: (K, 9, Hm, Wm) float16 in [0, 1]
  - `extrinsics`: (K, 3, 4) float32 (Frame-0 anchored relative c2w poses)
  - `intrinsics`: (K, 3, 3) float32 (pixel-normalized)
  - `scene_stats`: (K, 8) float32 (metric depth quantiles, vFoV, camera motion, bbox)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from spatialworld_r1_state.understanding.maps import FIELD_RANGE
from spatialworld_r1_state.understanding.teacher import (
    PIXEL_MEAN,
    PIXEL_STD,
    GeometryTeacher,
    normals_from_depth,
)

GEO3D_CONFIDENCE_FLOOR = 1.02
BASE = Path("")
RUN = BASE / "runs/spatial_qa_20261113"
OUT_ROOT = RUN / "cogt_v6_maps_geo3d"


def atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _norm_disp(depth: torch.Tensor, surface: torch.Tensor, *, shared: bool) -> torch.Tensor:
    """Return normalized disparity in [0, 1] of shape (K, H, W)."""
    disp = 1.0 / depth.float().clamp_min(1e-4)
    K = depth.shape[0]
    if shared:
        vals = disp[surface]
        if vals.numel() < 16:
            return torch.zeros_like(disp)
        lo = torch.quantile(vals, 0.02)
        hi = torch.quantile(vals, 0.98)
        span = (hi - lo).clamp_min(1e-5)
        out = ((disp - lo) / span).clamp(0.0, 1.0)
        return torch.where(surface, out, torch.zeros_like(out))
    out = torch.zeros_like(disp)
    for i in range(K):
        vals = disp[i][surface[i]]
        if vals.numel() < 16:
            continue
        lo = torch.quantile(vals, 0.02)
        hi = torch.quantile(vals, 0.98)
        span = (hi - lo).clamp_min(1e-5)
        out[i] = torch.where(surface[i], ((disp[i] - lo) / span).clamp(0.0, 1.0), torch.zeros_like(disp[i]))
    return out


def _world_rays_and_normals(
    depth: torch.Tensor,
    surface: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Frame-0-anchored 3D world-space camera rays (K,3,H,W), normals (K,3,H,W), rel_c2w (K,3,4), stats (K,8)."""
    K, H, W = depth.shape
    device = depth.device

    # Convert 3D-extractor w2c extrinsics (K, 3, 4) -> c2w (K, 4, 4), then anchor to Frame 0!
    w2c = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(K, 1, 1)
    w2c[:, :3, :4] = extrinsics.float()
    c2w = torch.linalg.inv(w2c)
    c2w0_inv = torch.linalg.inv(c2w[0:1])  # (1, 4, 4)
    rel_c2w = torch.matmul(c2w0_inv, c2w)  # Frame 0 is exact Identity!

    # Compute local pinhole rays (K, H, W, 3) and rotate into Frame-0 world coords
    ys = torch.arange(H, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(W, device=device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)

    rays_world = torch.zeros((K, 3, H, W), device=device, dtype=torch.float32)
    vfovs = torch.zeros((K,), device=device, dtype=torch.float32)
    stats = torch.zeros((K, 8), device=device, dtype=torch.float32)

    for i in range(K):
        fx = float(intrinsics[i, 0, 0].clamp_min(1.0))
        fy = float(intrinsics[i, 1, 1].clamp_min(1.0))
        cx = float(intrinsics[i, 0, 2])
        cy = float(intrinsics[i, 1, 2])
        vfov_deg = 2.0 * math.degrees(math.atan(H / (2.0 * fy)))
        vfovs[i] = vfov_deg

        rx = (xx - cx) / fx
        ry = (yy - cy) / fy
        rz = torch.ones_like(rx)
        r_cam = torch.stack((rx, ry, rz), dim=-1)
        r_cam = r_cam / r_cam.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        R_i = rel_c2w[i, :3, :3]  # (3, 3)
        r_w = torch.einsum("ij,hwj->hwi", R_i, r_cam)
        r_w = r_w / r_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rays_world[i] = (0.5 + FIELD_RANGE * r_w).permute(2, 0, 1).clamp(0.0, 1.0)

        # Stats
        dv = depth[i][surface[i]]
        if dv.numel() >= 16:
            qs = torch.quantile(dv, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=device))
            stats[i, 0:5] = qs.clamp(0.0, 30.0)
        stats[i, 5] = vfov_deg / 90.0
        stats[i, 6] = float(rel_c2w[i, :3, 3].norm())
        tr = float(torch.trace(R_i).clamp(-1.0, 3.0))
        stats[i, 7] = math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))

    # Local normals from depth + true 3D-extractor vFoV, then rotate into Frame-0 world coords
    n_cam = normals_from_depth(depth, vfovs)  # (K, H, W, 3) OpenGL (x right, y up, z toward viewer)
    # Convert OpenGL normal to OpenCV (x right, y down, z forward), rotate by R_i, convert back to OpenGL
    n_cv = torch.stack((n_cam[..., 0], -n_cam[..., 1], -n_cam[..., 2]), dim=-1)
    n_w_cv = torch.einsum("kij,khwj->khwi", rel_c2w[:, :3, :3], n_cv)
    n_w_gl = torch.stack((n_w_cv[..., 0], -n_w_cv[..., 1], -n_w_cv[..., 2]), dim=-1)
    n_w_gl = n_w_gl / n_w_gl.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    normals_world = (0.5 + FIELD_RANGE * (n_w_gl * surface[..., None])).permute(0, 3, 1, 2).clamp(0.0, 1.0)

    return rays_world, normals_world, rel_c2w[:, :3, :4], stats


@torch.no_grad()
def run_geo3d_multiview(
    net,
    imgs: list[Image.Image],
    device: torch.device,
    *,
    process_res: int = 392,
    save_max_side: int = 256,
    log_cap: float = 12.0,
) -> dict:
    """Run joint multi-view 3D feature extractor on K PIL images and pack 9-ch 3D-consistent maps + poses."""
    K = len(imgs)
    arrs = [torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0 for im in imgs]
    # Ensure identical (H, W)
    h0, w0 = arrs[0].shape[-2:]
    x = torch.stack([
        a if a.shape[-2:] == (h0, w0) else F.interpolate(a[None], size=(h0, w0), mode="bilinear", align_corners=False)[0]
        for a in arrs
    ], dim=0).to(device)

    scale = float(process_res) / max(h0, w0)
    sh = max(14, round(h0 * scale / 14) * 14)
    sw = max(14, round(w0 * scale / 14) * 14)
    xr = F.interpolate(x, size=(sh, sw), mode="bilinear", antialias=True, align_corners=False)

    mean = torch.tensor(PIXEL_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(PIXEL_STD, device=device).view(1, 3, 1, 1)
    inp = ((xr - mean) / std)[None]  # (1, K, 3, sh, sw)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = net(inp)

    depth = out["depth"][0].float().clamp_min(1e-4)           # (K, sh, sw)
    conf = out["depth_conf"][0].float()                      # (K, sh, sw)
    surface = conf > GEO3D_CONFIDENCE_FLOOR
    ext = out["extrinsics"][0].float()                       # (K, 3, 4)
    intr = out["intrinsics"][0].float()                      # (K, 3, 3)

    rays_w, norms_w, rel_c2w, stats = _world_rays_and_normals(depth, surface, ext, intr)

    d_shared = _norm_disp(depth, surface, shared=True)       # (K, sh, sw)
    d_local = _norm_disp(depth, surface, shared=False)       # (K, sh, sw)
    d_log = (torch.log1p(depth) / math.log1p(log_cap)).clamp(0.0, 1.0)
    d_log = torch.where(surface, d_log, torch.zeros_like(d_log))
    d_3ch = torch.stack((d_shared, d_local, d_log), dim=1)   # (K, 3, sh, sw)

    maps = torch.cat((rays_w, d_3ch, norms_w), dim=1)        # (K, 9, sh, sw)

    # Save at compact clean multiple-of-32 size matching aspect ratio
    s_out = float(save_max_side) / max(h0, w0)
    oh = max(64, round(h0 * s_out / 32) * 32)
    ow = max(64, round(w0 * s_out / 32) * 32)
    maps_out = F.interpolate(maps, size=(oh, ow), mode="bilinear", align_corners=False).clamp(0.0, 1.0).to(torch.float16).cpu()

    # Normalize intrinsics to [0, 1] image coords
    intr_n = intr.clone()
    intr_n[:, 0, :] /= float(sw)
    intr_n[:, 1, :] /= float(sh)

    return dict(
        maps=maps_out.contiguous(),
        extrinsics=rel_c2w.cpu().contiguous(),
        intrinsics=intr_n.cpu().contiguous(),
        scene_stats=stats.cpu().contiguous(),
    )


def build_vsi_jobs() -> list[tuple[str, str]]:
    """Return list of `(scene, frame_dir)` for ALL train (3,356) + dev (93) + official test (288) VSI scenes."""
    jobs: dict[str, str] = {}
    # 1. Train 3,356
    for mf in sorted((RUN / "vsi_native32_384_v1").glob("manifest_shards_*.jsonl")):
        for l in mf.read_text().splitlines():
            if l.strip():
                rec = json.loads(l)
                jobs[rec["scene"]] = rec["dir"]
    # 2. Dev 93
    dev_idx = RUN / "vsi_dev_native32_384_v1/videos_dev_native32.jsonl"
    if dev_idx.is_file():
        for l in dev_idx.read_text().splitlines():
            if l.strip():
                rec = json.loads(l)
                jobs[rec["scene"]] = rec["dir"]
    # 3. Official test 288
    off_root = RUN / "vsi_official_data/native32_frames_384"
    if off_root.is_dir():
        for ds in sorted(off_root.iterdir()):
            if not ds.is_dir():
                continue
            for sdir in sorted(ds.iterdir()):
                if sdir.is_dir() and (sdir / "00.jpg").is_file():
                    jobs[sdir.name] = str(sdir)
    return sorted(jobs.items())


def build_qa_jobs() -> list[tuple[str, str, dict]]:
    """Return unique `(split, key_hash, row)` for MindCube, SAT, VSR train + dev."""
    out = []
    for split, fname in (("train", "train-items.jsonl"), ("dev", "development-items.jsonl")):
        rows = [json.loads(l) for l in (RUN / "cogt_repair_data_v1" / fname).read_text().splitlines() if l.strip()]
        seen = set()
        for r in rows:
            if r.get("kind") != "qa" or r.get("source") == "vsi":
                continue
            kh = hashlib.sha256(r["key"].encode()).hexdigest()[:16]
            # Deduplicate by exact media_hashes + image path? Keep keyed by media hash to save time & space!
            mh = hashlib.sha256(json.dumps([r["source"], r.get("media_hashes", []), r.get("media_path", "")], sort_keys=True).encode()).hexdigest()[:16]
            if (split, mh) in seen:
                continue
            seen.add((split, mh))
            out.append((split, mh, r))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("all", "vsi", "qa", "camera"), default="all")
    p.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    p.add_argument("--world", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    p.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    args = p.parse_args()

    torch.cuda.set_device(args.local_rank)
    device = torch.device("cuda", args.local_rank)
    t_start = time.monotonic()

    gt = GeometryTeacher(BASE / "pretrained/geo3d_feature_extractor", device=device, src=str(BASE / "pretrained/geo3d_feature_extractor_src"))
    net = gt.net
    if args.rank == 0:
        print(f"GEO3D_EXTRACTOR_READY world={args.world} out={OUT_ROOT}", flush=True)

    # ---- 1. VSI Native 384px 16-frame multi-view ----
    if args.part in ("all", "vsi"):
        vsi_jobs = build_vsi_jobs()
        my_jobs = vsi_jobs[args.rank :: args.world]
        done_cnt = 0
        t0 = time.monotonic()
        for idx, (scene, fdir) in enumerate(my_jobs):
            dst = OUT_ROOT / "vsi" / f"{scene}.pt"
            if dst.is_file():
                done_cnt += 1
                continue
            d = Path(fdir)
            imgs = [Image.open(d / f"{i*2:02d}.jpg").convert("RGB") for i in range(16)]
            pack = run_geo3d_multiview(net, imgs, device, process_res=392, save_max_side=256, log_cap=12.0)
            pack["scene"] = scene
            atomic_torch_save(pack, dst)
            done_cnt += 1
            if args.rank == 0 and (idx + 1) % 20 == 0:
                print(f"[VSI r0] {idx+1}/{len(my_jobs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        print(f"[VSI r{args.rank}] DONE {done_cnt}/{len(my_jobs)} in {time.monotonic()-t0:.1f}s", flush=True)

    # ---- 2. MindCube / SAT / VSR ----
    if args.part in ("all", "qa"):
        import train as qa
        from direct_v3_multiframe_train import split_contact_panel

        qa_jobs = build_qa_jobs()
        my_qa = qa_jobs[args.rank :: args.world]
        done_cnt = 0
        t0 = time.monotonic()
        for idx, (split, mh, r) in enumerate(my_qa):
            dst = OUT_ROOT / "qa" / split / f"{mh}.pt"
            if dst.is_file():
                done_cnt += 1
                continue
            s = qa.safe_sample(r)
            src = r["source"]
            nv = len(r.get("media_hashes", []))
            if src in ("mindcube", "sat") and nv >= 2:
                imgs = split_contact_panel(s["image"], nv, target_side=320)
                pack = run_geo3d_multiview(net, imgs, device, process_res=392, save_max_side=320, log_cap=12.0)
            else:
                imgs = [s["image"].convert("RGB")]
                pack = run_geo3d_multiview(net, imgs, device, process_res=504, save_max_side=320, log_cap=15.0)
            pack["media_hash"] = mh
            pack["source"] = src
            pack["n_views"] = len(imgs)
            atomic_torch_save(pack, dst)
            done_cnt += 1
            if args.rank == 0 and (idx + 1) % 50 == 0:
                print(f"[QA r0] {idx+1}/{len(my_qa)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        print(f"[QA r{args.rank}] DONE {done_cnt}/{len(my_qa)} in {time.monotonic()-t0:.1f}s", flush=True)

    # ---- 3. Camera (Hybrid gravity rays + 3D feature extractor 504px depth, vFoV ray-slope, crisp normals) ----
    if args.part in ("all", "camera"):
        import train as qa
        from cogt_v2_cache_camera import build_camera_manifest, load_camera_sample
        from cogt_v2_1_data import CleanCameraMaps

        cal = qa.TonightData(qa.CAMERA_CODE / "calibration.json")
        cam_train, cam_dev = build_camera_manifest()
        cam_old = CleanCameraMaps(RUN / "cogt_v2/camera_maps_v2")
        all_cam = [("train", r) for r in cam_train] + [("dev", r) for r in cam_dev]
        my_cam = all_cam[args.rank :: args.world]
        done_cnt = 0
        t0 = time.monotonic()
        for idx, (split, row) in enumerate(my_cam):
            kh = hashlib.sha256(row["key"].encode()).hexdigest()[:16]
            dst = OUT_ROOT / "camera" / split / f"{kh}.pt"
            if dst.is_file():
                done_cnt += 1
                continue
            rgb, kept, _ = load_camera_sample(row, cal)
            old_m, _, fit, resid = cam_old.load(row["key"], rgb, device)
            # Run 3D feature extractor 504px single-image
            pack = run_geo3d_multiview(net, [rgb], device, process_res=504, save_max_side=320, log_cap=25.0)
            m = pack["maps"].float().to(device)  # (1, 9, oh, ow)
            oh, ow = m.shape[-2:]
            # Hybrid Ch 0..2: preserve gravity-aligned camera rays from camera_maps_v2
            old_rays = F.interpolate(old_m[:, 0:3].float(), size=(oh, ow), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            # Encode 3D-extractor high-precision vFoV directly into Ch 5 (vertical ray slope field)
            fy_norm = float(pack["intrinsics"][0, 1, 1].clamp_min(1e-3))
            ys = (torch.arange(oh, device=device, dtype=torch.float32) + 0.5) / float(oh) - 0.5
            v_slope = (ys / fy_norm).view(1, 1, oh, 1).expand(1, 1, oh, ow)
            ch5_vfov = (0.5 + 0.4 * torch.tanh(v_slope)).clamp(0.0, 1.0)
            # Ch 3: 3D disparity, Ch 4: 3D log-depth, Ch 5: 3D vFoV ray field, Ch 6..8: 3D 504px normals
            m[:, 0:3] = old_rays
            m[:, 4:5] = m[:, 5:6]  # shift log-depth into ch4
            m[:, 5:6] = ch5_vfov
            pack["maps"] = m.to(torch.float16).cpu().contiguous()
            # Enrich stats with fit roll/pitch/vfov/resid
            st = pack["scene_stats"].clone()
            st[0, 6] = float(fit[0]) / 45.0
            st[0, 7] = float(fit[1]) / 45.0
            pack["scene_stats"] = st
            pack["key"] = row["key"]
            pack["source"] = row["source"]
            atomic_torch_save(pack, dst)
            done_cnt += 1
            if args.rank == 0 and (idx + 1) % 30 == 0:
                print(f"[CAM r0] {idx+1}/{len(my_cam)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        print(f"[CAM r{args.rank}] DONE {done_cnt}/{len(my_cam)} in {time.monotonic()-t0:.1f}s", flush=True)

    if args.rank == 0:
        print(f"ALL_MAPS_RANK0_DONE total_s={time.monotonic()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
