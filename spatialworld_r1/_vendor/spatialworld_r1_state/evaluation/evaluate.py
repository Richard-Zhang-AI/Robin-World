"""Main-comparison evaluation: B0 baseline / O1 oracle / P1 predicted (+ interventions).

All modes of one sample share first frame, caption, camera trajectory and H3
noise seed. Oracle numbers are reported separately and never averaged with
predicted ones. Outputs (rank 0 aggregates)::

    <out>/samples/<id>/{compare.mp4, keyframes.png, states_pca.png, metrics.json, <mode>.safetensors}
    <out>/eval-report.json, <out>/summary.md
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ..config import RunConfig, save_resolved
from ..data.dataset import select_rows
from ..models.state import intervene
from ..training.objective import state_metrics
from ..utils import JsonlLogger, atomic_save_safetensors, atomic_write_json
from .metrics import frame_metrics, latent_mse
from .viz import comparison_frames, keyframe_grid, labelled_grid, save_png, state_pca_strip


def run_evaluation(config: RunConfig) -> int:
    from ..inference.runtime import GenerationRuntime, write_mp4

    ev = config.eval
    modes = list(ev.modes)
    need_predictor = "predicted" in modes or bool(ev.interventions)
    runtime = GenerationRuntime(config, need_predictor=need_predictor, allow_oracle_checkpoint="predicted" not in modes)
    topo = runtime.topo
    out = Path(config.runtime.output_dir)
    log = JsonlLogger(out / "eval-events.jsonl" if topo.is_main else None)
    if topo.is_main:
        save_resolved(config, out)
    rows = select_rows(config, config.data.val_split)[: ev.num_samples]
    per_sample: list[dict[str, Any]] = []
    # every rank must run the same number of (FSDP-collective) generations
    rounds = -(-len(rows) // topo.dp_world)
    for r in range(rounds):
        slot = r * topo.dp_world + topo.dp_rank
        counted = slot < len(rows)
        slot = slot % len(rows)
        row = rows[slot]
        item = runtime.load_item(row)
        batch = runtime.h3_batch(item)
        packets = runtime.packets(item, modes if "predicted" in modes or not ev.interventions else modes + ["predicted"])
        if ev.interventions:
            base = packets["predicted"]
            other_item = runtime.load_item(rows[(slot + 1) % len(rows)]) if "shuffled" in ev.interventions else None
            other = runtime.packets(other_item, ["predicted"])["predicted"] if other_item else None
            for kind in ev.interventions:
                packets[f"pred_{kind}"] = intervene(base, kind, other=other)
        seed = int(ev.noise_seed) + slot
        if runtime.sparse:
            record = _sparse_sample(runtime, config, row, item, batch, packets, modes, seed, out, counted, log)
            if counted:
                per_sample.append(record)
            torch.cuda.empty_cache()
            continue
        latents: dict[str, torch.Tensor] = {}
        timing: dict[str, float] = {}
        for mode, packet in packets.items():
            if mode not in modes and not mode.startswith("pred_"):
                continue
            started = time.time()
            latents[mode] = runtime.generate(batch, packet, seed=seed, steps=ev.num_inference_steps, guidance=ev.state_guidance_scale).cpu()
            timing[mode] = round(time.time() - started, 2)
            log.log("eval_generated", sample_id=row["sample_id"], mode=mode, seconds=timing[mode])
        record: dict[str, Any] = {"sample_id": row["sample_id"], "scene_id": row["scene_id"], "seed": seed, "seconds": timing}
        if "predicted" in packets and packets["predicted"] is not None:
            pred_raw = runtime.predict_raw(item)
            record["state"] = state_metrics(pred_raw, item["teacher"].to(runtime.device))
        gt_latents = batch.target_latents.float()
        record["latent"] = {mode: latent_mse(lat[0], gt_latents) for mode, lat in latents.items()}
        if not counted:
            continue
        if runtime.writer:
            sdir = out / "samples" / row["sample_id"]
            for mode, lat in latents.items():
                atomic_save_safetensors(sdir / f"{mode}.safetensors", {"latents": lat.to(torch.bfloat16)}, {"mode": mode, "seed": str(seed)})
            if ev.decode_video:
                videos = {"gt(vae)": runtime.decode(gt_latents)}
                for mode, lat in latents.items():
                    videos[mode] = runtime.decode(lat)
                record["frames"] = {mode: frame_metrics(v, videos["gt(vae)"], device=str(runtime.device)) for mode, v in videos.items() if mode != "gt(vae)"}
                write_mp4(sdir / "compare.mp4", comparison_frames(videos), fps=24.0)
                save_png(sdir / "keyframes.png", keyframe_grid(videos))
            if ev.save_states_pca:
                states = {"teacher": packets_state(runtime, item, "oracle")}
                if "predicted" in packets and packets["predicted"] is not None:
                    states["predicted"] = packets["predicted"].state[0].cpu()
                save_png(sdir / "states_pca.png", state_pca_strip(states))
            atomic_write_json(sdir / "metrics.json", record)
        per_sample.append(record)
        torch.cuda.empty_cache()
    gathered: list[Any] = [per_sample]
    if dist.is_initialized():
        gathered = [None] * topo.world
        dist.all_gather_object(gathered, per_sample if runtime.writer else [])
    if topo.is_main:
        records = [r for part in gathered for r in part]
        report = aggregate(records)
        report.update(
            model=runtime.model_identity(),
            modes=modes,
            interventions=list(ev.interventions),
            guidance=ev.state_guidance_scale,
            noise_seed=ev.noise_seed,
            samples=[r["sample_id"] for r in records],
            note="oracle uses future ground-truth teacher states: an upper bound, not a prediction",
        )
        atomic_write_json(out / "eval-report.json", report)
        (out / "summary.md").write_text(summary_markdown(report), encoding="utf-8")
        log.log("eval_done", samples=len(records))
    if dist.is_initialized():
        dist.barrier()
    return 0


def packets_state(runtime: Any, item: dict[str, Any], mode: str) -> torch.Tensor:
    return runtime.packets(item, [mode])[mode].state[0].cpu()


def _sparse_sample(
    runtime: Any,
    config: RunConfig,
    row: dict[str, Any],
    item: dict[str, Any],
    batch: Any,
    packets: dict[str, Any],
    modes: list[str],
    seed: int,
    out: Path,
    counted: bool,
    log: JsonlLogger,
) -> dict[str, Any]:
    """Each eval frame is its own query; the first frame is rendered again last (query invariance)."""

    from ..models.sparse import frame_query, load_frame_latents
    from .metrics import ssim_frames

    ev = config.eval
    frames = [int(f) for f in config.render.eval_frames]
    native = dict(zip(frames, frame_query(frames).native))
    render = dict(seed=seed, steps=ev.num_inference_steps, guidance=ev.state_guidance_scale)
    latents: dict[str, dict[int, torch.Tensor]] = {}
    timing: dict[str, float] = {}
    for mode, packet in packets.items():
        if mode not in modes and not mode.startswith("pred_"):
            continue
        started = time.time()
        latents[mode] = {f: runtime.render_frame(item, packet, f, **render).cpu() for f in frames}
        timing[mode] = round((time.time() - started) / len(frames), 2)
        log.log("eval_generated", sample_id=row["sample_id"], mode=mode, seconds_per_query=timing[mode])
    probe = "predicted" if "predicted" in latents else next(iter(latents))
    again = runtime.render_frame(item, packets[probe], frames[0], **render).cpu()
    record: dict[str, Any] = {
        "sample_id": row["sample_id"],
        "scene_id": row["scene_id"],
        "seed": seed,
        "render_mode": "sparse",
        "seconds_per_query": timing,
        "invariance": {
            "mode": probe,
            "frame": frames[0],
            "rendered_between": len(frames) * len(latents) - 1,
            "max_abs": float((again.float() - latents[probe][frames[0]].float()).abs().max()),
        },
    }
    if "predicted" in packets and packets["predicted"] is not None:
        record["state"] = state_metrics(runtime.predict_raw(item), item["teacher"].to(runtime.device))
    gt_latents = batch.target_latents.float()
    targets = {f: gt_latents[:, n] for f, n in native.items() if n >= 0}
    off = [f for f, n in native.items() if n < 0]
    if off and item.get("frames_path"):
        targets.update(zip(off, load_frame_latents(item["frames_path"], off).float().unbind(1)))
    record["latent"] = {
        mode: {f"mse_f{f}": float((lat[f][0, :, 0].float() - targets[f]).square().mean()) for f in frames if f in targets}
        for mode, lat in latents.items()
    }
    missing = [f for f in frames if f not in targets]
    if missing:
        record["latent_missing_frames"] = missing
    if not counted or not runtime.writer:
        return record
    sdir = out / "samples" / row["sample_id"]
    for mode, lat in latents.items():
        atomic_save_safetensors(
            sdir / f"{mode}.safetensors",
            {f"f{f}": t.to(torch.bfloat16) for f, t in lat.items()},
            {"mode": mode, "seed": str(seed), "render_mode": "sparse"},
        )
    if ev.decode_video:
        gt = runtime.decode(gt_latents)
        # The ground-truth latent through the same slot window: the ceiling the renders can reach.
        decoded = {"gt(slot decode)": {f: runtime.decode_slots(t[None, :, None])[0] for f, t in targets.items()}}
        decoded.update({mode: {f: runtime.decode_slots(t)[0] for f, t in lat.items()} for mode, lat in latents.items()})
        record["frames"] = {}
        for mode, by_frame in decoded.items():
            if not by_frame:
                continue
            metrics: dict[str, float] = {}
            for f, frame in by_frame.items():
                a = torch.from_numpy(frame).to(runtime.device).permute(2, 0, 1)[None].float() / 255.0
                b = torch.from_numpy(np.ascontiguousarray(gt[f])).to(runtime.device).permute(2, 0, 1)[None].float() / 255.0
                metrics[f"psnr_f{f}"] = float(10 * torch.log10(1.0 / (a - b).square().mean().clamp_min(1e-10)))
                half = [torch.nn.functional.interpolate(x, scale_factor=0.5, mode="area") for x in (a, b)]
                metrics[f"ssim_f{f}"] = float(ssim_frames(*half)[0])
            metrics["psnr"] = float(np.mean([v for k, v in metrics.items() if k.startswith("psnr_f")]))
            metrics["ssim"] = float(np.mean([v for k, v in metrics.items() if k.startswith("ssim_f")]))
            record["frames"][mode] = metrics
        rows = [("GT (VAE recon)", [gt[f] for f in frames]), ("I0", [gt[0] for _ in frames])]
        rows += [(mode, [by_frame.get(f) for f in frames]) for mode, by_frame in decoded.items()]
        labelled_grid(rows, [f"f={f}" + ("" if native[f] >= 0 else " (off-grid)") for f in frames], sdir / "keyframes.png")
    if ev.save_states_pca:
        states = {"teacher": packets_state(runtime, item, "oracle")}
        if "predicted" in packets and packets["predicted"] is not None:
            states["predicted"] = packets["predicted"].state[0].cpu()
        save_png(sdir / "states_pca.png", state_pca_strip(states))
    atomic_write_json(sdir / "metrics.json", record)
    return record


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_of(path: list[str]) -> dict[str, float]:
        buckets: dict[str, list[float]] = {}
        for r in records:
            node: Any = r
            for key in path:
                node = node.get(key, {}) if isinstance(node, dict) else {}
            if not isinstance(node, dict):
                continue
            for mode, metrics in node.items():
                if isinstance(metrics, dict):
                    for k, v in metrics.items():
                        buckets.setdefault(f"{mode}/{k}", []).append(float(v))
        return {k: float(np.mean(v)) for k, v in sorted(buckets.items())}

    report: dict[str, Any] = {"num_samples": len(records), "latent": mean_of(["latent"]), "frames": mean_of(["frames"])}
    invariance = [r["invariance"]["max_abs"] for r in records if "invariance" in r]
    if invariance:
        report["invariance"] = {"max_abs_over_samples": float(max(invariance)), "samples": len(invariance)}
        report["seconds_per_query"] = {
            m: float(np.mean([r["seconds_per_query"][m] for r in records])) for m in records[0]["seconds_per_query"]
        }
    states = [r["state"] for r in records if "state" in r]
    if states:
        report["state"] = {k: float(np.mean([s[k] for s in states])) for k in states[0]}
    deltas = {}
    for key, value in report["latent"].items():
        mode, metric = key.split("/", 1)
        base = report["latent"].get(f"baseline/{metric}")
        if base is not None and mode != "baseline":
            deltas[f"{mode}/{metric}_minus_baseline"] = value - base
    report["latent_deltas"] = deltas
    return report


def summary_markdown(report: dict[str, Any]) -> str:
    mode = "sparse" if "invariance" in report else "dense_v0"
    lines = [f"# JEPA-SpatialWorld-R1 evaluation ({mode})", "", f"samples: {report['num_samples']}", ""]
    if "invariance" in report:
        lines += [f"query invariance (re-render after other queries), max |Δlatent|: {report['invariance']['max_abs_over_samples']:.3g}", ""]
    for section in ("latent", "frames", "state", "latent_deltas", "seconds_per_query"):
        values = report.get(section) or {}
        if not values:
            continue
        lines += [f"## {section}", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v:.5f} |" for k, v in values.items()]
        lines.append("")
    lines.append("> Oracle rows use future ground-truth JEPA states (upper bound, not prediction).")
    return "\n".join(lines) + "\n"
