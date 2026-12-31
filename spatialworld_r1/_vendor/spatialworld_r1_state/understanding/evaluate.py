"""Evaluate trained understanding experts on camera benchmarks (full sets, one or more GPUs).

    python -m spatialworld_r1_state.understanding.evaluate --checkpoint RUN/checkpoints/step-026000[,RUN/checkpoints/step-028000] \
        [--bench puffin_und,megadepth2k:square,megadepth2k:native] [--tasks direct,cot] [--max_memory_gb 100] [--out DIR]

Benchmarks: ``puffin_und``, ``puffin_cam15m`` and GeoCalib's public sets (``stanford2d3d``, ``megadepth2k``,
``tartanair``, ``lamar2k``) with an input protocol (``square`` or ``native``, see :mod:`.benchmarks`).  Only the text
encoder and the geometry view are loaded, not the DiT; several checkpoints of one run share them.  Writes
``<out>/<checkpoint>/metrics.json`` and per-image ``<bench>-<task>.jsonl`` (``out`` defaults to ``RUN/eval_full``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .benchmarks import GEOCALIB, benchmark_metrics, geocalib_bench, to_full_image
from .camera_text import camera_metrics
from .geometry_weights import attach_checkpoint_geometry, geometry_file, read_checkpoint_experts
from .model import H3Understanding
from .puffin import puffin_cam_bench, puffin_und
from .train import UnderstandingConfig, evaluate_camera

GEOCALIB_ROOT = ""


def load_bench(spec: str, cfg: UnderstandingConfig, args: argparse.Namespace) -> list[dict]:
    name, _, protocol = spec.partition(":")
    if name == "puffin_und":
        return puffin_und(cfg.data_root)
    if name == "puffin_cam15m":
        return puffin_cam_bench(Path(cfg.data_root).parent / "Puffin-16M" / "Puffin-Cam-15M-Bench")
    if name in GEOCALIB:
        return geocalib_bench(args.geocalib_root, name, protocol or "square")
    raise SystemExit(f"unknown benchmark {spec!r}")


def build_model(cfg: UnderstandingConfig, device: torch.device, checkpoint: Path | None = None) -> H3Understanding:
    model = H3Understanding.from_h3(
        cfg.h3_root,
        device=device,
        rank=cfg.expert_rank,
        alpha=cfg.expert_alpha,
        generation_layer=cfg.generation_layer,
        free_top_layers=cfg.free_top_layers,
        understanding_view=cfg.understanding_view,
    )
    attach_checkpoint_geometry(model, checkpoint, vars(cfg))
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="one or more checkpoint directories of one run, comma-separated")
    parser.add_argument("--bench", default="puffin_und")
    parser.add_argument("--tasks", default="direct,cot")
    parser.add_argument("--batch", type=int, default=25)
    parser.add_argument("--max_new_tokens", type=int, default=320)
    parser.add_argument("--geocalib_root", default=GEOCALIB_ROOT)
    parser.add_argument("--max_memory_gb", type=float, default=0.0, help="cap on this process's GPU memory (shared GPUs); 0 = none")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if args.max_memory_gb:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_memory_gb * 2**30 / total), device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    checkpoints = [Path(c) for c in args.checkpoint.split(",")]
    saved = json.loads((checkpoints[0] / "state.json").read_text())["config"]
    cfg = UnderstandingConfig(**{k: v for k, v in saved.items() if k in UnderstandingConfig.__dataclass_fields__})
    packaged = geometry_file(checkpoints[0])
    for checkpoint in checkpoints[1:]:
        current = geometry_file(checkpoint)
        if (current is None) != (packaged is None) or current is not None and not current.samefile(packaged):
            raise ValueError("Checkpoints evaluated together must use the same geometry weights")
    model = build_model(cfg, device, checkpoints[0])
    benches = {spec: load_bench(spec, cfg, args) for spec in args.bench.split(",")}
    for checkpoint in checkpoints:
        model.load_experts(read_checkpoint_experts(checkpoint / "experts.safetensors"))
        out = Path(args.out or checkpoint.parent.parent / "eval_full") / checkpoint.name
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
        results: dict[str, dict[str, float]] = {}
        for spec, samples in benches.items():
            for task in args.tasks.split(","):
                _, records = evaluate_camera(
                    model, samples, task=task, batch_size=args.batch, max_new_tokens=args.max_new_tokens, rank=rank, world=world
                )
                to_full_image(records, samples)
                metrics = camera_metrics([r["pred"] for r in records], [r["camera"] for r in records])
                metrics.update(benchmark_metrics(records))
                tag = spec.replace(":", "-")
                results[f"{tag}/{task}"] = metrics
                if rank == 0:
                    (out / f"{tag}-{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
                    keep = {k: round(v, 3) for k, v in metrics.items() if "median_err" in k or "geocalib_auc@" in k or k.endswith("/corr")}
                    print(f"{checkpoint.name} {tag}/{task} " + json.dumps(keep), flush=True)
                    (out / "metrics.json").write_text(json.dumps({"checkpoint": str(checkpoint), "results": results}, indent=1))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
