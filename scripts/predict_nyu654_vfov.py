#!/usr/bin/env python3
"""Predict full-image NYUv2 vFoV from the original MoGe RGB tensors.

Run in the understanding environment (transformers 4.57.5). Pass
--generation-python /path/to/generation/python to build missing CoGT maps
before loading the understanding model. Alternatively run --prepare-only
in the generation environment (transformers 5.12.1) with the same cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_camera import _avg_angles, _predict_batch, _sym_flip, _to_full
from scripts.nyu654 import image_indices, validate_vfov
from spatialwm.cogt import CoGTMaps, add_cogt_arguments, default_cache_dir, generate_map_cache, prepare_missing_maps
from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.understanding import load_understanding_cogt


def image_views(data_root: Path, idx: int):
    from spatialwm_state.understanding.benchmarks import SQUARE
    from spatialwm_state.understanding.puffin import to_bucket

    path = data_root / "data_moge" / f"{idx:04d}.pt"
    image = torch.load(path, map_location="cpu", weights_only=True)["image"]
    if image.dtype != torch.uint8 or tuple(image.shape) != (3, 480, 640):
        raise ValueError(f"{path}: expected original uint8 RGB tensor of shape (3, 480, 640)")
    rgb = Image.fromarray(image.permute(1, 2, 0).numpy())
    return to_bucket(rgb, SQUARE), to_bucket(rgb, None)


def predict_batch(model, question, maps, data_root: Path, indices: list[int]) -> dict:
    """Match eval_camera's symmetric Direct and geometry-conditioned camera blend."""
    views = [image_views(data_root, idx) for idx in indices]
    square, native = zip(*views)
    sq, nt = [v[0] for v in square], [v[0] for v in native]
    direct_sq = _predict_batch(model, question, sq)
    flip_sq = _predict_batch(model, question, [ImageOps.mirror(im) for im in sq])
    direct_nt = _predict_batch(model, question, nt)
    flip_nt = _predict_batch(model, question, [ImageOps.mirror(im) for im in nt])
    cogt_sq = _predict_batch(model, question, sq, maps)
    cogt_nt = _predict_batch(model, question, nt, maps)

    predictions = {}
    for i, idx in enumerate(indices):
        ss, ns = 1.0 / square[i][1], 1.0 / native[i][1]
        sq_sym = _avg_angles(_to_full(direct_sq[i], ss), _sym_flip(_to_full(flip_sq[i], ss)))
        nt_sym = _avg_angles(_to_full(direct_nt[i], ns), _sym_flip(_to_full(flip_nt[i], ns)))
        direct = _avg_angles(nt_sym, sq_sym, 0.75)
        if nt_sym is not None and sq_sym is not None:
            direct[2] = 0.85 * nt_sym[2] + 0.15 * sq_sym[2]
        generated = _avg_angles(_to_full(cogt_nt[i], ns), _to_full(cogt_sq[i], ss), 0.75)
        if direct is None or generated is None:
            raise ValueError(f"Missing valid Direct or CoGT camera estimate for NYUv2 index {idx}")
        # eval_camera's subsequent field fit only updates roll and pitch.
        camera = _avg_angles(direct, generated)
        validate_vfov(camera[2], idx)
        predictions[str(idx)] = {"cogt_sym_blend": camera}
    return predictions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root", type=Path)
    ap.add_argument("--data-root", type=Path, required=True, help="NYUv2 directory containing data_moge/")
    ap.add_argument("--out", type=Path, help="Predicted cameras JSON (default: reports/nyu654_vfov.json)")
    ap.add_argument("--limit", type=int, default=654, help="Same evenly spaced subset as eval_nyu654_gate4")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true", help="Only generate maps, using the generation environment")
    add_cogt_arguments(ap)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    indices = image_indices(args.limit)
    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    cache_dir = default_cache_dir(paths, args.cogt_maps)

    def images():
        for idx in indices:
            for image, _ in image_views(args.data_root, idx):
                yield image

    if args.prepare_only:
        generate_map_cache(images(), cache_dir, paths, device=device)
        return

    prepare_missing_maps(images(), cache_dir, paths, args.generation_python)
    maps = CoGTMaps(cache_dir)
    from spatialwm_state.understanding.camera_text import QUESTIONS
    from spatialwm_state.understanding.model import chat_segment

    model = load_understanding_cogt(device=device, paths=paths, strict_tf_version=True)
    question, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
    results = {}
    for start in range(0, len(indices), args.batch_size):
        batch = indices[start:start + args.batch_size]
        results.update(predict_batch(model, question, maps, args.data_root, batch))
        print(f"[NYUv2 vFoV] {len(results)}/{len(indices)}", flush=True)

    out = args.out or (paths.release_root / "reports/nyu654_vfov.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as f:
        json.dump(results, f, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(out)
    print(f"Saved {len(results)} predicted cameras to {out}", flush=True)


if __name__ == "__main__":
    main()
