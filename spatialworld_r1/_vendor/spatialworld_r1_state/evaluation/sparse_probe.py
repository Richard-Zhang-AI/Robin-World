"""P05: can the frozen Stage0.5 H3 render sparse queries at all?

Frozen H3, no JEPA state. Per clip (one clip per rank, sequence parallel off):

* **VAE**: does a native chunk-start latent decode on its own, and does the
  encoder treat 17-frame chunks independently? (reference = official decode
  of the ground-truth latents, which bounds every generated frame);
* **render**: frame ``f`` from a dense 47-latent sample, from the 5-latent
  chunk containing ``f``, from a lone slot at ``f`` (chunk start = native
  latent, else an off-grid single-frame latent), and copying ``I0``.

Every rank runs the same job list, so FSDP collectives stay in lockstep.
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..config import RunConfig
from ..data.dataset import StoreDataset, collate_single, to_h3_batch
from ..data.store import SampleStore
from ..training.distributed import init_distributed
from ..utils import atomic_write_json
from .metrics import ssim_frames
from .viz import labelled_grid


def _psnr_ssim(pred: np.ndarray, target: np.ndarray, device: torch.device) -> tuple[float, float]:
    a = torch.from_numpy(np.require(pred, requirements=["C", "W"])).to(device).permute(0, 3, 1, 2).float() / 255.0
    b = torch.from_numpy(np.require(target, requirements=["C", "W"])).to(device).permute(0, 3, 1, 2).float() / 255.0
    psnr = 10 * torch.log10(1.0 / (a - b).square().mean(dim=(1, 2, 3)).clamp_min(1e-10))
    ssim = ssim_frames(F.interpolate(a, scale_factor=0.5, mode="area"), F.interpolate(b, scale_factor=0.5, mode="area"))
    return float(psnr.mean()), float(ssim.mean())


def _rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.float(), b.float()
    return {
        "max_abs": float((a - b).abs().max()),
        "rel_l2": float((a - b).norm() / b.norm().clamp_min(1e-12)),
    }


def _load_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("RGB"))


def _timed(fn: Any, label: str = "") -> tuple[Any, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if label and (not dist.is_initialized() or dist.get_rank() == 0):
        print(json.dumps({"probe_phase": label, "seconds": round(seconds, 1)}), flush=True)
    return out, seconds


@torch.no_grad()
def _probe_clip(
    *,
    core: Any,
    vae: Any,
    row: dict[str, Any],
    item: dict[str, Any],
    store: SampleStore,
    frames: list[int],
    offgrid: list[int],
    steps: int,
    world_seed: int,
    shifts: list[float],
    dense: bool,
    chunks: bool,
    rope_starts: list[float | None],
    vae_checks: bool,
    out_dir: Path,
    save: bool,
) -> dict[str, Any]:
    from ..models.sparse import (
        chunk_query,
        decode_slot_latents,
        encode_pixels_mode,
        frame_query,
        make_sparse_query,
        to_uint8_frames,
    )
    from ..upstream import ensure_spatialworld_r1_wm

    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.inference import decode_h3_latents

    device = core.device
    tensors = item["h3_tensors"]
    batch = to_h3_batch(item["sample_id"][0], tensors, item["fps"])
    gt_latents = tensors["target_latents"].float()
    gt = to_uint8_frames(decode_h3_latents(vae, gt_latents[None], device=device))
    report: dict[str, Any] = {"sample_id": row["sample_id"], "split": row.get("split"), "frames": frames, "offgrid": offgrid}
    first = _load_png(store.sample(row["sample_id"]).root / "first_frame.png")
    report["vae_frame0_psnr_vs_raw"] = _psnr_ssim(gt[:1], first[None], device)[0]

    # ---------------------------------------------------------------- VAE probes
    if vae_checks:
        vae_report: dict[str, Any] = {}
        full_mode = encode_pixels_mode(vae, gt, device=device)
        for f in frames:
            c = f // 17
            lone = to_uint8_frames(decode_slot_latents(vae, gt_latents[None, :, 5 * c : 5 * c + 1], device=device))
            chunk_lat = gt_latents[None, :, 5 * c : min(5 * c + 5, 47)]
            chunk = to_uint8_frames(decode_slot_latents(vae, chunk_lat, device=device))
            ref = gt[17 * c : 17 * c + chunk.shape[0]]
            single = encode_pixels_mode(vae, gt[17 * c : 17 * c + 1], device=device)
            vae_report[str(f)] = {
                "slot_decode_psnr": _psnr_ssim(lone, gt[f : f + 1], device)[0],
                "chunk_decode_psnr_first": _psnr_ssim(chunk[:1], ref[:1], device)[0],
                "chunk_decode_psnr_all": _psnr_ssim(chunk, ref, device)[0],
                "encode_single_vs_full": _rel(single[:, :, 0], full_mode[:, :, 5 * c]),
                "encode_full_vs_cached": _rel(full_mode[:, :, 5 * c], gt_latents[None, :, 5 * c].to(device)),
            }
        tail_c = frames[len(frames) // 2] // 17
        tail = encode_pixels_mode(vae, gt[17 * tail_c :], device=device)
        vae_report["encode_tail_vs_full"] = {"chunk": tail_c, **_rel(tail, full_mode[:, :, 5 * tail_c :])}
        report["vae"] = vae_report
        del full_mode, tail
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- renders
    renders: dict[str, dict[int, np.ndarray]] = {"I0 copy": {f: gt[0] for f in frames + offgrid}}
    timing: dict[str, float] = {}
    if dense:
        latents, seconds = _timed(
            lambda: core.sample(batch, noise_seed=world_seed, num_inference_steps=steps, state=None), "dense_47"
        )
        video = to_uint8_frames(decode_h3_latents(vae, latents, device=device))
        renders["dense 47"] = {f: video[f] for f in frames + offgrid}
        timing["dense_47_s_per_step"] = seconds / steps
        del latents, video
    chunk_rows: dict[str, float] = {}
    for rope in rope_starts:
        tag = "true" if rope is None else f"@{rope:g}"
        if chunks:
            renders[f"chunk {tag}"] = {}
            for f in frames:
                c = f // 17
                slots = chunk_query(c) if rope is None else chunk_query(c).with_rope_start(rope)
                query = make_sparse_query(tensors, slots, with_targets=False)
                latents, seconds = _timed(
                    lambda q=query: core.sample_sparse(batch, q, world_seed=world_seed, num_inference_steps=steps, state=None),
                    f"chunk_{tag}_{c}",
                )
                clip = to_uint8_frames(decode_slot_latents(vae, latents, device=device))
                renders[f"chunk {tag}"][f] = clip[0]
                chunk_rows[f"{tag}/{f}"] = _psnr_ssim(clip, gt[17 * c : 17 * c + clip.shape[0]], device)[0]
                timing.setdefault("chunk_5_s_per_step", seconds / steps)
        for shift in shifts:
            name = f"single {tag}" + ("" if len(shifts) == 1 else f" s{shift:g}")
            renders[name] = {}
            for f in frames + offgrid:
                slots = frame_query([f]) if rope is None else frame_query([f]).with_rope_start(rope)
                query = make_sparse_query(tensors, slots, with_targets=False)
                latents, seconds = _timed(
                    lambda q=query: core.sample_sparse(
                        batch, q, world_seed=world_seed, num_inference_steps=steps, state=None, video_shift=shift
                    ),
                    f"single_{tag}_f{f}_s{shift:g}",
                )
                renders[name][f] = to_uint8_frames(decode_slot_latents(vae, latents, device=device))[0]
                timing.setdefault("single_s_per_step", seconds / steps)
    report["timing"] = timing
    report["chunk_psnr_all_frames"] = chunk_rows

    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for mode, by_frame in renders.items():
        metrics[mode] = {}
        for f, frame in by_frame.items():
            psnr, ssim = _psnr_ssim(frame[None], gt[f : f + 1], device)
            metrics[mode][str(f)] = {"psnr": psnr, "ssim": ssim}
    report["metrics"] = metrics

    if save:
        columns = [f"f={f}" for f in frames] + [f"f={f} (off-grid)" for f in offgrid]
        order = frames + offgrid
        rows = [("GT (VAE recon)", [gt[f] for f in order])]
        rows += [(mode, [by_frame.get(f) for f in order]) for mode, by_frame in renders.items()]
        labelled_grid(rows, columns, out_dir / "grids" / f"{row['sample_id']}.png")
    torch.cuda.empty_cache()
    return report


def _summarise(reports: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"clips": len(reports)}
    modes = sorted({m for r in reports for m in r["metrics"]})
    table: dict[str, dict[str, dict[str, float]]] = {}
    for mode in modes:
        table[mode] = {}
        frames = sorted({f for r in reports for f in r["metrics"].get(mode, {})}, key=int)
        for f in frames:
            vals = [r["metrics"][mode][f] for r in reports if f in r["metrics"].get(mode, {})]
            table[mode][f] = {k: float(np.mean([v[k] for v in vals])) for k in ("psnr", "ssim")}
    summary["render"] = table
    if "vae" in reports[0]:
        vae_keys = [k for k in reports[0]["vae"] if k != "encode_tail_vs_full"]
        summary["vae"] = {
            f: {
                "slot_decode_psnr": float(np.mean([r["vae"][f]["slot_decode_psnr"] for r in reports])),
                "chunk_decode_psnr_first": float(np.mean([r["vae"][f]["chunk_decode_psnr_first"] for r in reports])),
                "chunk_decode_psnr_all": float(np.mean([r["vae"][f]["chunk_decode_psnr_all"] for r in reports])),
                "encode_single_vs_full_rel_l2": float(np.mean([r["vae"][f]["encode_single_vs_full"]["rel_l2"] for r in reports])),
                "encode_full_vs_cached_rel_l2": float(np.mean([r["vae"][f]["encode_full_vs_cached"]["rel_l2"] for r in reports])),
            }
            for f in vae_keys
        }
        summary["vae"]["encode_tail_vs_full_rel_l2"] = float(np.mean([r["vae"]["encode_tail_vs_full"]["rel_l2"] for r in reports]))
    summary["vae_frame0_psnr_vs_raw"] = float(np.mean([r["vae_frame0_psnr_vs_raw"] for r in reports]))
    summary["timing"] = {k: float(np.mean([r["timing"][k] for r in reports if k in r["timing"]])) for k in reports[0]["timing"]}
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    lines = [f"# P05 sparse-render probe ({summary['clips']} clips)", ""]
    render = summary["render"]
    frames = sorted({f for m in render.values() for f in m}, key=int)
    lines.append("| mode | " + " | ".join(f"f={f}" for f in frames) + " |")
    lines.append("|---|" + "---|" * len(frames))
    for mode, by_frame in render.items():
        cells = [f"{by_frame[f]['psnr']:.2f} / {by_frame[f]['ssim']:.3f}" if f in by_frame else "-" for f in frames]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    lines += ["", "PSNR / SSIM against the official decode of the ground-truth latents."]
    if "vae" in summary:
        lines += ["", "## VAE", ""]
        lines.append("| frame | slot decode PSNR | chunk decode PSNR (first / all) | encode single vs full (rel L2) |")
        lines.append("|---|---|---|---|")
        for f, v in summary["vae"].items():
            if isinstance(v, dict):
                lines.append(
                    f"| {f} | {v['slot_decode_psnr']:.2f} | {v['chunk_decode_psnr_first']:.2f} / {v['chunk_decode_psnr_all']:.2f} "
                    f"| {v['encode_single_vs_full_rel_l2']:.2e} |"
                )
        lines.append(f"\nencoder tail-vs-full rel L2: {summary['vae']['encode_tail_vs_full_rel_l2']:.2e}")
    lines.append(f"\nVAE frame-0 PSNR vs raw: {summary['vae_frame0_psnr_vs_raw']:.2f}")
    lines += ["", "## Seconds per denoising step", ""]
    lines += [f"* {k}: {v:.2f}" for k, v in summary["timing"].items()]
    return "\n".join(lines) + "\n"


def run_sparse_probe(
    config: RunConfig,
    *,
    frames: list[int],
    offgrid: list[int],
    steps: int,
    world_seed: int,
    max_clips: int,
    shifts: list[float],
    dense: bool,
    chunks: bool = True,
    rope_starts: list[float | None] | None = None,
    vae_checks: bool = True,
) -> int:
    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors.torch import load_file

    from ..models.core import JepaH3Core
    from ..models.h3_loader import load_frozen_h3

    if config.h3.sequence_parallel_size != 1:
        raise ValueError("the sparse probe runs one clip per rank (h3.sequence_parallel_size=1)")
    topo = init_distributed(1)
    device = torch.device("cuda", topo.local_rank)
    out_dir = Path(config.runtime.output_dir or ".")
    store = SampleStore(config.data.store_root or config.paths.store_root)
    rows = store.read_index(config.data.index)
    if config.data.sample_ids:
        wanted = set(config.data.sample_ids)
        rows = [r for r in rows if r["sample_id"] in wanted]
    rows = sorted(rows, key=lambda r: (r.get("split") != "val", r["sample_id"]))[: max_clips or None]
    bundle = load_frozen_h3(config, local_rank=topo.local_rank, with_bridges=False)
    silence = load_file(str(store.silence_path))["silence_158f"]
    core = JepaH3Core(
        bundle.model,
        silence,
        device,
        video_shift=config.h3.video_shift,
        audio_shift=config.h3.audio_shift,
        anchor_time=config.h3.anchor_noise_time,
        xattn_planes=config.bridge.xattn_planes,
    )
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(config.paths.h3_model_root, subfolder="vae", torch_dtype=torch.float32)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    reports: list[dict[str, Any]] = []
    rounds = math.ceil(len(rows) / topo.dp_world)
    for r in range(rounds):
        index = r * topo.dp_world + topo.dp_rank
        real = index < len(rows)
        row = rows[index % len(rows)]
        item = collate_single([StoreDataset(config, [row], kind="h3")[0]])
        start = time.perf_counter()
        report = _probe_clip(
            core=core,
            vae=vae,
            row=row,
            item=item,
            store=store,
            frames=frames,
            offgrid=offgrid,
            steps=steps,
            world_seed=world_seed,
            shifts=shifts,
            dense=dense,
            chunks=chunks,
            rope_starts=rope_starts or [None],
            vae_checks=vae_checks,
            out_dir=out_dir,
            save=real,
        )
        print(json.dumps({"rank": topo.rank, "round": r, "sample": row["sample_id"], "real": real,
                          "seconds": round(time.perf_counter() - start, 1)}), flush=True)
        if real:
            reports.append(report)
    gathered: list[Any] = [None] * topo.world
    if dist.is_initialized():
        dist.all_gather_object(gathered, reports)
    else:
        gathered = [reports]
    if topo.is_main:
        flat = [r for part in gathered for r in (part or [])]
        summary = _summarise(flat)
        atomic_write_json(out_dir / "probe.json", {"summary": summary, "clips": flat,
                                                   "config": {"frames": frames, "offgrid": offgrid, "steps": steps,
                                                              "world_seed": world_seed, "shifts": shifts,
                                                              "rope_starts": rope_starts or [None], "dense": dense}})
        (out_dir / "probe.md").write_text(_markdown(summary), encoding="utf-8")
        print(_markdown(summary), flush=True)
    if dist.is_initialized():
        dist.barrier()
    return 0


__all__ = ["run_sparse_probe"]
