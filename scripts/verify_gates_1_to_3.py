#!/usr/bin/env python3
"""Gate 1, Gate 2, and Gate 3 verification for SpatialWM unified release.

Gate 1: SHA256 & schema (605 BF16 tensors / 333,311,744 params) for dense_e2e_640, dense_flow20_video, and understanding.
Gate 2: Native video generation bit-exactness (generation_route_max_abs_diff == 0.0) with both geometry slots loaded.
Gate 3: Layer-50 conditioning prefix consistency (max_abs_diff == 0.0) under transformers==5.12.1 + experts_disabled().
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialwm.backbone import SpatialWMGeometryBackbone, generation_route, understanding_route
from spatialwm.config import (
    EXPECTED_GEOMETRY_PARAMS,
    EXPECTED_GEOMETRY_TENSORS,
    EXPECTED_SHA256,
    ensure_runtime_paths,
    ensure_understanding_checkpoint,
    resolve_release_paths,
    sha256_file,
)
from spatialwm.understanding import encode_layer50_prefix, load_qwen_for_generation


def run_gate1(paths) -> dict:
    ensure_understanding_checkpoint(paths.understanding_pt)
    checks = {
        "dense_e2e_640": paths.dense_e2e_640,
        "dense_flow20_video": paths.dense_flow20_video,
        "understanding": paths.understanding_pt,
    }
    res = {}
    for key, p in checks.items():
        got = sha256_file(p)
        exp = EXPECTED_SHA256[key]
        assert got == exp, f"Gate 1 SHA256 mismatch for {key}: {got} != {exp}"
        entry = {"path": str(p), "sha256": got, "sha256_match": True}
        if p.suffix == ".safetensors":
            sd = load_file(str(p), device="cpu")
            n_t = len(sd)
            n_p = sum(int(t.numel()) for t in sd.values())
            dts = sorted({str(t.dtype) for t in sd.values()})
            assert n_t == EXPECTED_GEOMETRY_TENSORS, f"{key}: {n_t} != {EXPECTED_GEOMETRY_TENSORS}"
            assert n_p == EXPECTED_GEOMETRY_PARAMS, f"{key}: {n_p} != {EXPECTED_GEOMETRY_PARAMS}"
            assert dts == ["torch.bfloat16"], f"{key}: {dts}"
            entry.update({"num_tensors": n_t, "num_params": n_p, "dtypes": dts})
        res[key] = entry
        print(f"[Gate 1 PASS] {key}: sha256={got}", flush=True)
    return res


@torch.no_grad()
def run_gate2(paths, device: torch.device) -> dict:
    bb = SpatialWMGeometryBackbone(device=device, adapter_slot=None, with_vae=False, paths=paths)
    model = bb.dense
    g = torch.Generator(device=device).manual_seed(12345)
    kf = torch.randn((1, 24, 1, 40, 54), device=device, generator=g, dtype=torch.float32)
    h_in = torch.randn((1, 548, 5120), device=device, generator=g, dtype=torch.bfloat16)
    tags = torch.zeros((548,), device=device, dtype=torch.long)
    anc = torch.randn((1, 540, 96), device=device, generator=g, dtype=torch.float32)
    inp = model.generation_inputs(h_in, tags, kf, 0.5, noise=anc)

    with generation_route():
        out_base = model.transformer(**inp)[0].float().clone()

    res = {}
    for slot in ("dense_e2e_640", "dense_flow20_video"):
        bb.switch_slot(slot)
        with generation_route():
            out_slot = model.transformer(**inp)[0].float().clone()
        gen_diff = float((out_base - out_slot).abs().max().item())
        assert gen_diff == 0.0, f"Gate 2 FAILED for {slot}: generation_route_max_abs_diff={gen_diff}"
        with understanding_route():
            out_geo = model.transformer(**inp)[0].float().clone()
        geo_diff = float((out_base - out_geo).abs().max().item())
        assert geo_diff > 1e-2, f"Gate 2 FAILED for {slot}: experts appear inactive (diff={geo_diff})"
        res[slot] = {
            "generation_route_max_abs_diff": gen_diff,
            "geometry_route_max_abs_diff": geo_diff,
            "bit_exact": True,
        }
        print(f"[Gate 2 PASS] {slot}: generation_route_max_abs_diff={gen_diff:.10f}, geometry_diff={geo_diff:.4f}", flush=True)

    del bb, model, out_base, out_slot, out_geo
    gc.collect()
    torch.cuda.empty_cache()
    return res


def validate_reference(prefix: Path | None, image: Path | None) -> bool:
    """Never silently downgrade a requested reference comparison to a repeat test."""
    if prefix is None and image is None:
        return False
    if prefix is None or image is None:
        raise ValueError("Provide both --ref-prefix and --ref-image for Gate 3")
    for path in (prefix, image):
        if not path.is_file():
            raise FileNotFoundError(path)
    return True


@torch.no_grad()
def run_gate3(paths, device: torch.device, ref_prefix_path: Path | None = None, ref_image_path: Path | None = None) -> dict:
    reference = validate_reference(ref_prefix_path, ref_image_path)
    qwen = load_qwen_for_generation(device=device, h3_text_root=paths.h3_text_root, paths=paths, strict_tf_version=True)
    if reference:
        im = torch.load(ref_image_path, map_location="cpu", weights_only=True)["image"]
        im_hr = F.interpolate(im[None].float(), size=(640, 864), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
        pil = Image.fromarray(im_hr.permute(1, 2, 0).numpy())
        hidden_new, tags_new = encode_layer50_prefix(qwen, pil)
        ref = torch.load(ref_prefix_path, map_location="cpu", weights_only=True)
        max_diff = float((hidden_new.cpu().float() - ref["hidden"].float()).abs().max().item())
        tags_eq = bool(torch.equal(tags_new.cpu(), ref["tags"].cpu()))
        assert max_diff == 0.0 and tags_eq, f"Gate 3 FAILED: max_diff={max_diff}, tags_eq={tags_eq}"
        print(f"[Gate 3 PASS] Layer-50 conditioning max_abs_diff={max_diff:.10f}, tags_equal={tags_eq}", flush=True)
        res = {"layer50_max_abs_diff": max_diff, "tags_equal": tags_eq, "bit_exact": True, "mode": "reference"}
    else:
        # Self-contained consistency check: deterministic repeat with experts disabled
        pil = Image.new("RGB", (864, 640), (120, 140, 160))
        h1, t1 = encode_layer50_prefix(qwen, pil)
        h2, t2 = encode_layer50_prefix(qwen, pil)
        max_diff = float((h1.float() - h2.float()).abs().max().item())
        tags_eq = bool(torch.equal(t1, t2))
        assert max_diff == 0.0 and tags_eq, f"Gate 3 self-check FAILED: max_diff={max_diff}"
        print(f"[Gate 3 PASS] Layer-50 deterministic consistency max_abs_diff={max_diff:.10f}, tags_equal={tags_eq}", flush=True)
        res = {"layer50_max_abs_diff": max_diff, "tags_equal": tags_eq, "bit_exact": True, "mode": "self_consistency"}

    del qwen
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--ref-prefix", type=Path, default=None)
    ap.add_argument("--ref-image", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    validate_reference(args.ref_prefix, args.ref_image)
    paths = resolve_release_paths(release_root=args.release_root)
    ensure_runtime_paths()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    report = {
        "release_root": str(paths.release_root),
        "gate1": run_gate1(paths),
        "gate2": run_gate2(paths, device),
        "gate3": run_gate3(paths, device, ref_prefix_path=args.ref_prefix, ref_image_path=args.ref_image),
    }
    out_path = args.out_json or (paths.release_root / "reports/gates_1_to_3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL GATES 1-3 PASSED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
