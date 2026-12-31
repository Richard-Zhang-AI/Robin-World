"""Command line: audit / prepare / train / evaluate / create-world / observe / serve / lock."""

from __future__ import annotations

import argparse
import json
import os
import sys


def _config(args: argparse.Namespace):
    from .config import load_config

    config = load_config(args.config, args.set)
    os.environ.setdefault("SPATIALWORLD_R1_WM_SRC", config.paths.spatialworld_r1_wm_src)
    if config.paths.vjepa2_root:
        os.environ.setdefault("VJEPA2_ROOT", config.paths.vjepa2_root)
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spatialworld_r1_state")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        return p

    add("audit", "P00 load/parity/gradient/freeze audit on the real H3")
    prep = add("prepare", "raw clips -> H3 artifacts + JEPA caches")
    prep.add_argument("--stage", required=True, choices=["video", "frames", "prompt", "index"])
    prep.add_argument("--rank", type=int, default=None)
    prep.add_argument("--world", type=int, default=None)
    add("train", "P10 / P20 / P30 training (torchrun)")
    add("evaluate", "B0/O1/P1 generation, interventions and metrics (torchrun)")
    world = add("create-world", "dense_v0: fix first frame + trajectory + seed, generate once")
    world.add_argument("--sample-id", required=True)
    world.add_argument("--seed", type=int, default=0)
    world.add_argument("--state", default="predicted", choices=["predicted", "oracle", "none"])
    obs = add("observe", "read frames of an existing world (no generation)")
    obs.add_argument("--world-id", required=True)
    obs.add_argument("--frame-indices", type=int, nargs="+", required=True)
    obs.add_argument("--output", default="")
    serve = add("serve", "local job-queue HTTP service for dense_v0 worlds")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    add("lock", "write source/environment lock files")
    probe = add("probe-sparse", "P05: frozen-H3 sparse rendering + VisualVAE chunk checks (torchrun, SP=1)")
    probe.add_argument("--frames", type=int, nargs="+", default=[17, 51, 102, 153])
    probe.add_argument("--offgrid", type=int, nargs="*", default=[60, 128])
    probe.add_argument("--steps", type=int, default=20)
    probe.add_argument("--seed", type=int, default=1234)
    probe.add_argument("--max-clips", type=int, default=8)
    probe.add_argument("--shifts", type=float, nargs="+", default=[12.0])
    probe.add_argument("--no-dense", action="store_true")
    probe.add_argument("--no-chunks", action="store_true")
    probe.add_argument("--no-vae-checks", action="store_true")
    probe.add_argument(
        "--rope-starts", nargs="+", default=["true"],
        help="RoPE placement variants: 'true' (physical time) or a pixel frame to place the query at",
    )

    args = parser.parse_args(argv)
    config = _config(args)
    if args.command == "audit":
        from .training.audit import run_audit

        return run_audit(config)
    if args.command == "prepare":
        from .data.prepare import run_prepare

        rank = args.rank if args.rank is not None else int(os.environ.get("RANK", "0"))
        world_size = args.world if args.world is not None else int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        count = run_prepare(config, stage=args.stage, rank=rank, world=world_size, local_rank=local_rank)
        print(json.dumps({"stage": args.stage, "rank": rank, "processed": count}))
        return 0
    if args.command == "train":
        from .training.trainer import run_training

        return run_training(config)
    if args.command == "evaluate":
        from .evaluation.evaluate import run_evaluation

        return run_evaluation(config)
    if args.command == "create-world":
        from .inference.world import create_world_cli

        return create_world_cli(config, sample_id=args.sample_id, seed=args.seed, state_mode=args.state)
    if args.command == "observe":
        from .inference.world import observe_cli

        return observe_cli(config, world_id=args.world_id, frame_indices=args.frame_indices, output=args.output)
    if args.command == "serve":
        from .inference.service import serve

        return serve(config, host=args.host, port=args.port, config_path=args.config, overrides=args.set)
    if args.command == "probe-sparse":
        from .evaluation.sparse_probe import run_sparse_probe

        return run_sparse_probe(
            config,
            frames=args.frames,
            offgrid=args.offgrid,
            steps=args.steps,
            world_seed=args.seed,
            max_clips=args.max_clips,
            shifts=args.shifts,
            dense=not args.no_dense,
            chunks=not args.no_chunks,
            rope_starts=[None if v == "true" else float(v) for v in args.rope_starts],
            vae_checks=not args.no_vae_checks,
        )
    if args.command == "lock":
        from .upstream import upstream_lock
        from .utils import atomic_write_json, environment_report

        out = config.runtime.output_dir or "."
        atomic_write_json(os.path.join(out, "source-lock.json"), upstream_lock())
        atomic_write_json(os.path.join(out, "environment-report.json"), environment_report())
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
