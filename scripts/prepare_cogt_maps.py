#!/usr/bin/env python3
"""Precompute four-step fields and normals plus one-step depth for CoGT (run with transformers==5.12.1)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.camera_views import add_camera_protocol_argument, iter_camera_images
from spatialwm.cogt import default_cache_dir, generate_map_cache
from spatialwm.config import ensure_runtime_paths, resolve_release_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--task", choices=("vqa", "camera"), default="vqa")
    ap.add_argument("--benches", type=str, default=None)
    ap.add_argument("--vsi-frames", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--images", type=Path, nargs="+", default=None, help="Individual input images")
    ap.add_argument("--images-json", type=Path, default=None, help="JSON list of input image paths")
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--world", type=int, default=-1)
    add_camera_protocol_argument(ap)
    args = ap.parse_args()

    import torch

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    rank = args.rank if args.rank >= 0 else int(os.environ.get("RANK", "0"))
    world = args.world if args.world > 0 else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < world:
        ap.error("Expected 0 <= rank < world")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    cache_dir = default_cache_dir(paths, args.cache_dir)

    def images():
        if args.images is not None or args.images_json is not None:
            files = list(args.images or [])
            if args.images_json is not None:
                files.extend(Path(p) for p in json.loads(args.images_json.read_text()))
            for p in files[rank::world]:
                with Image.open(p) as im:
                    yield im.convert("RGB")
            return
        if args.data_root is None:
            ap.error("--data-root is required for benchmark inputs")
        if args.limit is not None and args.limit < 1:
            ap.error("--limit must be positive")
        if args.task == "vqa":
            from eval_vqa import iter_vqa_cogt_images, limit_rows, load_benchmark_rows

            names = (args.benches or "cvbench_full,mmsi_full,blink1901,vsi_official").split(",")
            benches = {}
            for name in names:
                name = name.strip()
                if not name:
                    continue
                rows = load_benchmark_rows(name, args.data_root)
                benches[name] = limit_rows(name, rows, args.limit) if args.limit is not None else rows
            yield from iter_vqa_cogt_images(benches, args.data_root, args.vsi_frames, rank, world)
        else:
            from cogt_paper_eval import load_truth

            names = (args.benches or "megadepth2k,tartanair,lamar2k").split(",")
            for name in names:
                name = name.strip()
                if not name:
                    continue
                rows = load_truth(args.data_root, name, False)
                if args.limit is not None:
                    rows = rows[:args.limit]
                yield from iter_camera_images(
                    args.data_root / name / "images", rows[rank::world], args.camera_protocol
                )

    count = generate_map_cache(images(), cache_dir, paths, device=device)
    protocol = ""
    if args.task == "camera" and args.images is None and args.images_json is None:
        protocol = f" camera_protocol={args.camera_protocol}"
    print(f"COGT_MAPS_DONE generated={count} cache={cache_dir}{protocol}", flush=True)


if __name__ == "__main__":
    main()
