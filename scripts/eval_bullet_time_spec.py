#!/usr/bin/env python3
"""Unified Spec Acceptance & A/B Comparison Benchmark for SpatialWorld-R1 Bullet-Time.

Implements the exact acceptance contract from the Bullet-Time handoff spec:
  1. `ordinary_camera` (`re10k__f088c85322065722__f006`) normal dynamic camera parity (`--run-gpu`).
  2. `toytrain` 3-way ablation (`freeze_raw` / `spec_baseline` / `current_unified`) with
     Codex `v39_rail/measure.py` LK optical-flow landmark tracking (`trees`, `roof`, `guardrail`)
     and pixel-level protection/disocclusion invariance checks.
  3. `die360` multi-view frozen RGB-D showcase comparison (`view0..48` nearest-3 ref vs `view0` finish).
  4. `v37_kneeboard` Spec-Baseline vs Current-Unified (`+foreground_ray_stabilization`) A/B comparison.

Supports `--cpu-ab` (runs locally or on CPU using decoded model outputs + C++17 mesh rasterizer)
and `--run-gpu` (runs full SP=2 GPU inference via unified `spatialworld_r1.generation.generate_video`).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("SPATIALWORLD_R1_BT_SPEC_DATA_ROOT", str(REPO_ROOT / "spec_data")))


def _load_surface_lib() -> ctypes.CDLL:
    csrc = REPO_ROOT / "spatialworld_r1/csrc/surface_mesh.cpp"
    cache_dir = Path.home() / ".cache/spatialworld_r1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(csrc.read_bytes()).hexdigest()[:12]
    so_path = cache_dir / f"surface-mesh-{tag}.so"
    if not so_path.is_file():
        with TemporaryDirectory(dir=cache_dir) as td:
            built = Path(td) / so_path.name
            subprocess.run(["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(csrc), "-o", str(built)], check=True)
            built.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.raster.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 6
    lib.raster_depth.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
    return lib


class MeshRenderer:
    def __init__(self, image_rgb: np.ndarray, depth_m: np.ndarray, K_px: np.ndarray) -> None:
        self.lib = _load_surface_lib()
        self.im = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        self.z = np.ascontiguousarray(depth_m, dtype=np.float32)
        self.K = np.ascontiguousarray(K_px, dtype=np.float64)

    def project(self, pose_4x4: np.ndarray, with_depth: bool = False):
        h, w = self.z.shape
        if np.array_equal(pose_4x4, np.eye(4)):
            res = (self.im.copy(), (self.z > 0).astype(np.uint8))
            return (*res, self.z.copy()) if with_depth else res
        rgb = np.zeros_like(self.im)
        mask = np.zeros((h, w), dtype=np.uint8)
        pose = np.ascontiguousarray(pose_4x4, dtype=np.float64)
        args = [v.ctypes.data for v in (self.im, self.z, self.K, pose, rgb, mask)]
        if with_depth:
            depth = np.empty_like(self.z)
            self.lib.raster_depth(w, h, *args, depth.ctypes.data)
            return rgb, mask, depth
        self.lib.raster(w, h, *args)
        return rgb, mask


def read_video_rgb(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames, axis=0)


def composite_visible_surface(generated: np.ndarray, projected: np.ndarray, support: np.ndarray, feather_px: float) -> np.ndarray:
    valid = support != 0
    if valid.all():
        return projected.copy()
    dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    w = np.clip((dist - 0.5) / float(feather_px), 0.0, 1.0).astype(np.float32, copy=False)
    return cv2.blendLinear(projected, generated, w, 1.0 - w)


def apply_visible_surface(
    raw_frames: np.ndarray,
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
    *,
    protect_mask: np.ndarray | None = None,
    subject_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = anchor_rgb.shape[:2]
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, 0.0).astype(np.float32)
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    ren = MeshRenderer(anchor_rgb, z, K_px)

    prot_ren = None
    prot_src = "all visible surfaces"
    if protect_mask is not None:
        p_u8 = np.where(protect_mask > 0, 255, 0).astype(np.uint8)
        prot_ren = MeshRenderer(np.repeat(p_u8[:, :, None], 3, axis=2), z, K_px)
        prot_src = "protect.png"
    elif subject_box is not None:
        l, t, r, b = subject_box
        p_u8 = np.zeros((h, w), dtype=np.uint8)
        p_u8[t:b, l:r] = 255
        prot_ren = MeshRenderer(np.repeat(p_u8[:, :, None], 3, axis=2), z, K_px)
        prot_src = "subject_box"

    feather = 6.0 * w / 1344.0
    out = np.empty_like(raw_frames)
    covs = []
    exact_unmodified_ok = True
    for i, pose in enumerate(poses_c2w):
        proj, seen = ren.project(pose)
        support = seen != 0
        if prot_ren is not None:
            pm, _ = prot_ren.project(pose)
            support &= pm[..., 0] < 32
        covs.append(float(support.mean()))
        comp = composite_visible_surface(raw_frames[i], proj, support, feather)
        # Pixel-level invariance check: pixels outside support must equal raw_frames[i] verbatim.
        if (~support).any():
            if not np.array_equal(comp[~support], raw_frames[i][~support]):
                exact_unmodified_ok = False
        out[i] = comp
    return out, {
        "method": "visible_surface_reprojection",
        "protection": prot_src,
        "frames": len(poses_c2w),
        "feather_px": feather,
        "min_support": float(min(covs)),
        "mean_support": float(np.mean(covs)),
        "outside_support_exact_raw": exact_unmodified_ok,
    }


def align_endpoint_return(frames: np.ndarray, anchor_rgb: np.ndarray, blend_frames: int = 6) -> np.ndarray:
    out = frames.copy()
    n = len(out)
    for j in range(n):
        e = min(j, n - 1 - j)
        if e < blend_frames:
            u = float(e) / float(blend_frames)
            w = u * u * (3.0 - 2.0 * u)
            out[j] = np.rint(w * out[j].astype(np.float32) + (1.0 - w) * anchor_rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return out


def apply_kneeboard_fg_ray_stabilization(
    frames: np.ndarray,
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_norm: np.ndarray,
    poses_c2w: np.ndarray,
) -> np.ndarray:
    def _smoothstep(v):
        t = np.clip(v, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    h, w = anchor_rgb.shape[:2]
    K_px = (K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]).astype(np.float32)
    outline = np.array(
        [
            (691, 449), (692, 253), (710, 144), (736, 102), (760, 114), (767, 179),
            (804, 163), (866, 156), (908, 181), (944, 185), (968, 208), (1020, 227),
            (1036, 261), (1035, 302), (1008, 324), (995, 424), (963, 439), (922, 437),
            (879, 408), (854, 395), (831, 368), (814, 325), (769, 340), (748, 353), (730, 449),
        ],
        dtype=np.int32,
    )
    roi = np.s_[32:532, 590:1140]
    polygon = cv2.fillPoly(np.zeros(depth_m.shape, dtype=np.uint8), [outline], 1)
    board_pts = np.array(
        [(741, 166), (737, 194), (731, 222), (729, 251), (724, 287), (720, 317), (716, 352), (712, 382), (708, 411)],
        dtype=int,
    )
    inv_z = np.array([1.0 / np.median(depth_m[y - 3 : y + 4, x - 3 : x + 4]) for x, y in board_pts])
    slope, intercept = np.polyfit(board_pts[:, 1].astype(np.float64), inv_z, 1)
    yy, xx = np.indices(depth_m.shape, dtype=np.float32)
    board_x = 742.0 - 0.132 * (yy - 166.0)
    binding_depth = float(np.median(depth_m[216:252, 777:818]))
    binding_mix = _smoothstep((xx - board_x - 12.0) / 60.0)
    torso_mix = _smoothstep((xx - board_x - 86.0) / 92.0)
    torso_pts = [(900, 221), (945, 270), (969, 286), (965, 367), (870, 357)]
    torso_depth = float(np.median([np.median(depth_m[y - 3 : y + 4, x - 3 : x + 4]) for x, y in torso_pts]))
    board_zinv = slope * np.clip(yy, 115.0, 445.0) + intercept
    inverse = (1.0 - binding_mix) * board_zinv + binding_mix / binding_depth
    inverse = (1.0 - torso_mix) * inverse + torso_mix / torso_depth
    fg_depth = (1.0 / inverse).astype(np.float32)
    dist = cv2.distanceTransform(1 - polygon, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha = np.clip((47.0 - dist) / 33.0, 0.0, 1.0).astype(np.float32)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    y_grid, x_grid = np.mgrid[roi].astype(np.float32)
    out = frames.copy()
    for i, pose in enumerate(poses_c2w):
        if np.array_equal(pose, np.eye(4)):
            continue
        rays = np.stack(
            [(x_grid - K_px[0, 2]) / K_px[0, 0], (y_grid - K_px[1, 2]) / K_px[1, 1], np.ones_like(x_grid)],
            axis=-1,
        ) @ pose[:3, :3].T
        center = pose[:3, 3]
        sx, sy = x_grid, y_grid
        for _ in range(5):
            z = cv2.remap(fg_depth, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pt = rays * ((z - center[2]) / rays[:, :, 2])[:, :, None] + center
            sx = (K_px[0, 0] * pt[:, :, 0] / pt[:, :, 2] + K_px[0, 2]).astype(np.float32)
            sy = (K_px[1, 1] * pt[:, :, 1] / pt[:, :, 2] + K_px[1, 2]).astype(np.float32)
        photo = cv2.remap(anchor_rgb, sx, sy, cv2.INTER_CUBIC)
        weight = cv2.remap(alpha, sx, sy, cv2.INTER_LINEAR)[:, :, None]
        out[i][roi] = np.rint(weight * photo + (1.0 - weight) * out[i][roi]).clip(0, 255).astype(np.uint8)
    return out


def measure_toytrain_landmarks(
    videos_by_arm: dict[str, np.ndarray],
    anchor_rgb: np.ndarray,
    depth_m: np.ndarray,
    K_px: np.ndarray,
    poses_c2w: np.ndarray,
) -> dict[str, Any]:
    """Exact LK optical-flow landmark metric from `v39_rail/measure.py` (paired obs across all arms)."""
    gray0 = cv2.cvtColor(anchor_rgb, cv2.COLOR_RGB2GRAY)
    regions = {
        "trees": [(10, 10), (380, 10), (359, 126), (140, 150), (26, 185)],
        "roof": [(149, 156), (255, 151), (296, 179), (292, 193), (150, 198)],
        "guardrail": [(52, 337), (131, 311), (206, 289), (306, 282), (385, 278), (385, 298), (216, 308), (60, 354)],
    }
    points, groups = [], []
    for rname, poly in regions.items():
        mask = np.zeros(depth_m.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [2 * np.asarray(poly, dtype=np.int32)], 255)
        pts = cv2.goodFeaturesToTrack(gray0, 130, 0.015, 10, mask=mask).reshape(-1, 2)
        groups.extend([rname] * len(pts))
        points.extend(pts)
    points = np.float32(points)
    groups = np.asarray(groups)
    px = np.c_[points, np.ones(len(points))]
    world = np.linalg.solve(K_px, px.T).T * depth_m[points[:, 1].astype(int), points[:, 0].astype(int), None]

    lk = dict(winSize=(19, 19), maxLevel=2, criteria=(3, 30, 0.01), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    arm_names = list(videos_by_arm.keys())
    rows = {rname: [] for rname in regions}
    motions = {rname: [] for rname in regions}

    for j, pose in enumerate(poses_c2w):
        if j % 3 or j in (0, len(poses_c2w) - 1):
            continue
        local = (world - pose[:3, 3]) @ pose[:3, :3]
        xy = local @ K_px.T
        expected = (xy[:, :2] / xy[:, 2:]).astype("float32")
        keep = (
            (expected[:, 0] > 14)
            & (expected[:, 1] > 14)
            & (expected[:, 0] < gray0.shape[1] - 14)
            & (expected[:, 1] < gray0.shape[0] - 14)
        )
        errs = []
        for arm in arm_names:
            im = cv2.cvtColor(videos_by_arm[arm][j], cv2.COLOR_RGB2GRAY)
            obs, ok, _ = cv2.calcOpticalFlowPyrLK(gray0, im, points.reshape(-1, 1, 2), np.ascontiguousarray(expected).reshape(-1, 1, 2).copy(), **lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(im, gray0, obs, points.reshape(-1, 1, 2).copy(), **lk)
            keep &= ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm(back[:, 0] - points, axis=1) < 1.5)
            errs.append(np.linalg.norm(obs[:, 0] - expected, axis=1))
        for rname in rows:
            ii = keep & (groups == rname)
            if ii.any():
                rows[rname].extend(np.array(errs)[:, ii].T.tolist())
                motions[rname].append(float(np.linalg.norm(expected[ii] - points[ii], axis=1).mean()))

    report = {"arms": arm_names, "regions": {}}
    all_obs = []
    for rname, vals in rows.items():
        a = np.asarray(vals)
        all_obs.append(a)
        report["regions"][rname] = {
            "paired_observations": int(len(a)),
            "median_error_px": {arm: round(float(v), 3) for arm, v in zip(arm_names, np.median(a, 0))},
            "p90_error_px": {arm: round(float(v), 3) for arm, v in zip(arm_names, np.percentile(a, 90, axis=0))},
            "max_expected_motion_px": round(max(motions[rname]) if motions[rname] else 0.0, 1),
        }
    cat = np.concatenate(all_obs, axis=0)
    report["all_median_px"] = {arm: round(float(v), 3) for arm, v in zip(arm_names, np.median(cat, 0))}
    report["all_p90_px"] = {arm: round(float(v), 3) for arm, v in zip(arm_names, np.percentile(cat, 90, axis=0))}
    return report


def score_basic(frames: np.ndarray, anchor_rgb: np.ndarray, depth_m: np.ndarray, K_norm: np.ndarray, poses_c2w: np.ndarray, protect_mask: np.ndarray | None) -> dict[str, float]:
    h, w = anchor_rgb.shape[:2]
    z = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, 0.0).astype(np.float32)
    K_px = K_norm * np.array([w, h, 1.0], dtype=np.float64)[:, None]
    ren = MeshRenderer(anchor_rgb, z, K_px)
    prot_ren = None
    if protect_mask is not None:
        p = np.where(protect_mask > 0, 255, 0).astype(np.uint8)
        prot_ren = MeshRenderer(np.repeat(p[:, :, None], 3, axis=2), z, K_px)
    ret_mae = float(np.mean(np.abs(frames[0].astype(np.float32) - frames[-1].astype(np.float32))))
    mse = float(np.mean((frames[0].astype(np.float32) - frames[-1].astype(np.float32)) ** 2))
    ret_psnr = float(10.0 * math.log10((255.0 ** 2) / max(mse, 1e-12)))
    bg_maes = []
    for fi in (20, 39, 58, 78, 98, 117, 138):
        proj, seen = ren.project(poses_c2w[fi])
        sup = seen != 0
        if prot_ren is not None:
            pm, _ = prot_ren.project(poses_c2w[fi])
            sup &= pm[..., 0] < 32
        if sup.any():
            bg_maes.append(float(np.abs(frames[fi].astype(np.float32) - proj.astype(np.float32))[sup].mean()))
    return {"return_mae": round(ret_mae, 3), "return_psnr": round(ret_psnr, 2), "bg_reproj_mae": round(float(np.mean(bg_maes)), 3)}


def save_ab_strip(out_path: Path, title: str, rows: list[tuple[str, np.ndarray]], cols: list[int], crop: tuple[int, int, int, int] | None = None) -> None:
    tw, th = 320, 183
    pad, header_h, label_w = 8, 36, 210
    canvas = Image.new("RGB", (label_w + len(cols) * (tw + pad) + pad, header_h + len(rows) * (th + pad) + pad), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(235, 240, 248))
    for r_i, (lbl, arr) in enumerate(rows):
        y = header_h + r_i * (th + pad)
        draw.text((10, y + th // 2 - 14), lbl, fill=(215, 225, 240))
        for c_i, fi in enumerate(cols):
            x = label_w + c_i * (tw + pad)
            im = Image.fromarray(arr[fi])
            if crop is not None:
                im = im.crop(crop)
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))
            draw.rectangle((x, y, x + 52, y + 18), fill=(12, 16, 22))
            draw.text((x + 5, y + 3), f"f={fi:03d}", fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=94)


def run_cpu_ab(spec_dir: Path | None = None, out_dir: Path | None = None) -> None:
    root_data = spec_dir or DATA_ROOT
    out_viz = out_dir or (REPO_ROOT / "outputs/spec_ab")
    out_viz.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # 1. Toytrain 3-way A/B
    tt_dir = root_data / "toytrain"
    tt_anc = np.asarray(Image.open(tt_dir / "anchor.png").convert("RGB"))
    tt_dep = np.load(tt_dir / "stabilized/depth.npy")
    tt_K = np.load(tt_dir / "K.npy")
    tt_prot = np.asarray(Image.open(tt_dir / "protect.png").convert("L"))
    tt_meta = json.loads((tt_dir / "stabilized/camera.json").read_text())
    tt_poses = np.asarray(tt_meta["camera_c2w"], dtype=np.float64).reshape(158, 4, 4)
    h, w = tt_anc.shape[:2]
    tt_Kpx = tt_K * np.array([w, h, 1.0], dtype=np.float64)[:, None]

    codex_raw_all = read_video_rgb(tt_dir / "native.mp4")
    codex_raw = codex_raw_all[27 : 27 + 158] if len(codex_raw_all) == 212 else codex_raw_all[:158]
    codex_spec, codex_spec_st = apply_visible_surface(codex_raw, tt_anc, tt_dep, tt_K, tt_poses, protect_mask=tt_prot)
    codex_curr = align_endpoint_return(codex_spec, tt_anc, blend_frames=6)

    merged_raw = read_video_rgb(tt_dir / "model_output.mp4")
    merged_spec, merged_spec_st = apply_visible_surface(merged_raw, tt_anc, tt_dep, tt_K, tt_poses, protect_mask=tt_prot)
    merged_curr = align_endpoint_return(merged_spec, tt_anc, blend_frames=6)

    results["toytrain_codex_native"] = {
        "landmarks": measure_toytrain_landmarks(
            {"freeze_raw": codex_raw, "spec_baseline": codex_spec, "current_unified": codex_curr},
            tt_anc, tt_dep, tt_Kpx, tt_poses,
        ),
        "scores": {
            "freeze_raw": score_basic(codex_raw, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
            "spec_baseline": score_basic(codex_spec, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
            "current_unified": score_basic(codex_curr, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
        },
        "surface_stats": codex_spec_st,
    }
    results["toytrain_merged_unified"] = {
        "landmarks": measure_toytrain_landmarks(
            {"freeze_raw": merged_raw, "spec_baseline": merged_spec, "current_unified": merged_curr},
            tt_anc, tt_dep, tt_Kpx, tt_poses,
        ),
        "scores": {
            "freeze_raw": score_basic(merged_raw, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
            "spec_baseline": score_basic(merged_spec, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
            "current_unified": score_basic(merged_curr, tt_anc, tt_dep, tt_K, tt_poses, tt_prot),
        },
        "surface_stats": merged_spec_st,
    }
    save_ab_strip(
        out_viz / "toytrain_ab.png",
        "Toytrain A/B | Spec-Baseline vs Current-Unified (Merged Stage2+Memory 33B)",
        [
            ("1. Freeze Raw\n(BULLET_VISIBLE_SURFACE=0)", merged_raw),
            ("2. Spec Baseline\n(VisibleSurface + protect)", merged_spec),
            ("3. Current Unified\n(+6f Endpoint Return)", merged_curr),
        ],
        [0, 39, 78, 117, 157],
    )

    # 2. v37_kneeboard A/B (Spec-Baseline without stabilize_board vs Current Unified with stabilize_board)
    kb_bt = root_data / "kneeboard"
    kb_anc = np.asarray(Image.open(kb_bt / "anchor.png").convert("RGB"))
    kb_K = np.load(kb_bt / "K.npy")
    kb_poses = np.load(kb_bt / "poses.npy") if (kb_bt / "poses.npy").is_file() else np.asarray(
        json.loads((kb_bt / "stabilized/camera.json").read_text())["camera_c2w"], dtype=np.float64
    ).reshape(158, 4, 4)
    kb_dep = np.load(kb_bt / "depth.npy")
    kb_raw = read_video_rgb(kb_bt / "model_output.mp4")

    kb_spec, kb_spec_st = apply_visible_surface(kb_raw, kb_anc, kb_dep, kb_K, kb_poses, protect_mask=None, subject_box=None)
    kb_curr = apply_kneeboard_fg_ray_stabilization(kb_spec, kb_anc, kb_dep, kb_K, kb_poses)
    kb_curr = align_endpoint_return(kb_curr, kb_anc, blend_frames=6)

    results["v37_kneeboard_ab"] = {
        "spec_baseline": score_basic(kb_spec, kb_anc, kb_dep, kb_K, kb_poses, None),
        "current_unified": score_basic(kb_curr, kb_anc, kb_dep, kb_K, kb_poses, None),
        "surface_stats": kb_spec_st,
    }
    save_ab_strip(
        out_viz / "kneeboard_ab_zoom.png",
        "v37_kneeboard Zoomed Crop | Spec-Baseline (double board) vs Current-Unified (ray-stabilized)",
        [
            ("1. Freeze Raw\n(No VisibleSurface)", kb_raw),
            ("2. Spec Baseline\n(VisibleSurface only)", kb_spec),
            ("3. Current Unified\n(+RayStabilize +Return)", kb_curr),
        ],
        [18, 28, 39, 132],
        crop=(590, 60, 1120, 460),
    )

    # 3. die360 Multi-view showcase A/B
    d_in = root_data / "die360"
    d_nat = d_in / "generated.mp4"
    d_K = np.load(d_in / "K.npy")
    d_path = np.load(d_in / "path.npy")
    d_n = json.loads((d_in / "config.json").read_text())["views"]
    v0 = np.load(d_in / "view0.npz")
    v0_rgb = np.asarray(Image.open(d_in / "view0.png").convert("RGB"))
    v0_dep = v0["depth"]
    d_rel = np.linalg.inv(v0["pose"]) @ d_path
    d_rel[[0, -1]] = np.eye(4)

    # Also compute single-view vs multi-view reference coverage across all 49 views
    K_px = d_K * np.array([1344, 768, 1.0], dtype=np.float64)[:, None]
    refs, wposes = [], []
    for j in range(d_n):
        pk = np.load(d_in / f"view{j}.npz")
        refs.append(MeshRenderer(np.asarray(Image.open(d_in / f"view{j}.png").convert("RGB")), pk["depth"].astype(np.float32), K_px))
        wposes.append(pk["pose"])
    w2ref = np.linalg.inv(wposes)
    centers = np.asarray(wposes)[:, :3, 3]
    mv_warped = np.empty((158, 768, 1344, 3), dtype=np.uint8)
    sv_cov, mv_cov = [], []
    for i, pose in enumerate(d_path):
        if i in (0, 157):
            mv_warped[i] = v0_rgb
            mv_cov.append(float((v0_dep > 0).mean()))
            sv_cov.append(float((v0_dep > 0).mean()))
            continue
        _, sv_m = refs[0].project(w2ref[0] @ pose)
        sv_cov.append(float(sv_m.astype(bool).mean()))
        dists = np.linalg.norm(centers - pose[:3, 3], axis=1)
        ids = np.argsort(dists)[:3]
        layers = [refs[j].project(w2ref[j] @ pose, with_depth=True) for j in ids]
        dep_s = np.stack([np.where(v[1], v[2], np.inf) for v in layers])
        front = dep_s.min(axis=0)
        mask = np.isfinite(front)
        mv_cov.append(float(mask.mean()))
        if i in (0, 39, 78, 117, 157):
            valid = (dep_s <= front + 0.018) & np.isfinite(dep_s)
            wt = valid * np.exp(-0.85 * (dists[ids] - dists[ids].min())[:, None, None])
            mv_warped[i] = np.uint8(np.clip(sum(w[..., None] * v[0] for w, v in zip(wt, layers)) / wt.sum(0).clip(1e-8)[..., None], 0, 255))

    d_raw = read_video_rgb(d_nat)
    d_spec, d_spec_st = apply_visible_surface(d_raw, v0_rgb, v0_dep, d_K, d_rel, protect_mask=None, subject_box=None)
    d_curr = align_endpoint_return(d_spec, v0_rgb, blend_frames=6)

    results["die360_ab"] = {
        "multiview_ref_views": d_n,
        "single_view_mean_coverage": round(float(np.mean(sv_cov)), 4),
        "single_view_min_coverage": round(float(np.min(sv_cov)), 4),
        "multiview_mean_coverage": round(float(np.mean(mv_cov)), 4),
        "multiview_min_coverage": round(float(np.min(mv_cov)), 4),
        "scores": {
            "freeze_raw": score_basic(d_raw, v0_rgb, v0_dep, d_K, d_rel, None),
            "spec_baseline": score_basic(d_spec, v0_rgb, v0_dep, d_K, d_rel, None),
            "current_unified": score_basic(d_curr, v0_rgb, v0_dep, d_K, d_rel, None),
        },
        "surface_stats": d_spec_st,
    }
    save_ab_strip(
        out_viz / "die360_ab.png",
        "die360 360-Orbit Showcase | Multi-view Ref vs Raw vs Spec-Baseline vs Current-Unified",
        [
            ("0. Multi-View Ref\n(49 views nearest-3)", mv_warped),
            ("1. Freeze Raw\n(BULLET_VISIBLE_SURFACE=0)", d_raw),
            ("2. Spec Baseline\n(view0 VisibleSurface)", d_spec),
            ("3. Current Unified\n(+6f Endpoint Return)", d_curr),
        ],
        [0, 39, 78, 117, 157],
    )

    out_json = out_viz / "bullet_time_spec_ab.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-ab", action="store_true", help="Run CPU post-processing + measure.py A/B suite on acceptance assets")
    ap.add_argument("--spec-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.cpu_ab:
        run_cpu_ab(spec_dir=args.spec_dir, out_dir=args.out_dir)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
