#!/usr/bin/env python3
"""Minimal single-image 3D geometry inference CLI for SpatialWorld-R1 (Stage-I 640x864 1-NFE / ms4).

Expects precomputed Layer-50 prefixes `(hidden, tags)` from `transformers==5.12.1`
(`spatialworld_r1.understanding.encode_layer50_prefix`) or computes them inline when running
under `transformers==5.12.1`. Saves metric depth (`.npy` meters), DSINE normals (`.npy`),
and optional 3D point map (`.npy`) if `--vfov-deg` is supplied.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1 import SpatialWorldR1GeometryBackbone
from spatialworld_r1.config import resolve_release_paths
from spatialworld_r1.geometry import H_HR, W_HR, crop_box, predict_geometry_ms4
from spatialworld_r1.understanding import encode_layer50_prefix, load_qwen_for_generation


def _resize_u8(im_3hw: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(im_3hw[None].float(), size=(h, w), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("base1", "flip2", "ms4"), default="flip2")
    ap.add_argument("--vfov-deg", type=float, default=None, help="Optional vertical FoV in degrees (from CoGT)")
    ap.add_argument("--release-root", type=Path, default=None)
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pil = Image.open(args.image).convert("RGB")
    im_raw = torch.from_numpy(np.array(pil, dtype=np.uint8)).permute(2, 0, 1)
    im_480 = _resize_u8(im_raw, 480, 640)
    im_hr = _resize_u8(im_480, H_HR, W_HR)

    # 1. Extract Layer-50 prefixes under transformers==5.12.1 (with experts_disabled)
    qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
    prefixes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prefixes["orig"] = encode_layer50_prefix(qwen, Image.fromarray(im_hr.permute(1, 2, 0).numpy()))
    if args.mode in ("flip2", "ms4"):
        im_hr_f = torch.flip(im_hr, dims=[2])
        prefixes["flip"] = encode_layer50_prefix(qwen, Image.fromarray(im_hr_f.permute(1, 2, 0).numpy()))
    if args.mode == "ms4":
        y0, y1, x0, x1 = crop_box(480, 640, 0.92)
        imc = _resize_u8(im_480[:, y0:y1, x0:x1], H_HR, W_HR)
        imcf = torch.flip(imc, dims=[2])
        prefixes["crop092"] = encode_layer50_prefix(qwen, Image.fromarray(imc.permute(1, 2, 0).numpy()))
        prefixes["crop092_flip"] = encode_layer50_prefix(qwen, Image.fromarray(imcf.permute(1, 2, 0).numpy()))
    del qwen
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Load unified DiT + dense_e2e_640 routed slot (generation_route stays bit-exact)
    backbone = SpatialWorldR1GeometryBackbone(device=device, adapter_slot="dense_e2e_640", paths=paths)
    out = predict_geometry_ms4(backbone, im_480, prefixes, vfov_deg=args.vfov_deg, mode=args.mode)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    np.save(args.out_dir / f"{stem}_depth_m.npy", out.depth_m.cpu().numpy())
    np.save(args.out_dir / f"{stem}_normal_dsine.npy", out.normal_dsine.cpu().numpy())
    if out.points_3d is not None:
        np.save(args.out_dir / f"{stem}_points_3d.npy", out.points_3d.cpu().numpy())
    print(f"Saved geometry outputs for {args.image.name} ({args.mode}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
