"""P00 assembly audit (T01/T02/T03/T04/T06 on the real distributed H3).

* strict load receipts (base, Stage0.5 EMA adapter, bridges);
* bypass vs zero-initialised bridges: identical predictions for identical noise;
* bypass determinism (same seed twice);
* gradient path: step 1 only bridge output layers, after one SGD step also the inner layers;
* frozen audit and trainable parameter counts;
* peak memory / timing.

Uses a real store sample when ``data.sample_ids`` is set, otherwise a synthetic
batch with the exact H3 tensor contract.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from ..config import RunConfig, save_resolved
from ..geometry.time_grid import build_timeline
from ..upstream import upstream_lock
from ..utils import JsonlLogger, atomic_write_json, environment_report
from .distributed import barrier, init_distributed, sync_replicated_gradients
from .trainer import bridge_grad_report


def synthetic_h3_batch(seed: int = 0) -> Any:
    from ..data.dataset import to_h3_batch

    g = torch.Generator().manual_seed(seed)
    c2w = torch.eye(4).repeat(158, 1, 1)
    c2w[:, 2, 3] = torch.linspace(0, 2.0, 158)
    K = torch.tensor([[0.6, 0, 0.5], [0, 1.05, 0.5], [0, 0, 1]]).repeat(158, 1, 1)
    tags = torch.ones(160, dtype=torch.long)
    tags[10:130] = 0
    tensors = {
        "target_latents": torch.randn(24, 47, 48, 84, generator=g).to(torch.bfloat16),
        "anchor_latents": torch.randn(24, 1, 48, 84, generator=g).to(torch.bfloat16),
        "prompt_embeds": (0.5 * torch.randn(160, 5120, generator=g)).to(torch.bfloat16),
        "text_token_tags": tags,
        "source_frame_indices": torch.arange(158, dtype=torch.long),
        "camera_c2w": c2w,
        "camera_K": K,
    }
    return to_h3_batch("synthetic", tensors, 24.0)


def _real_batch(config: RunConfig) -> tuple[Any, torch.Tensor]:
    from ..data.dataset import StoreDataset, collate_single, select_rows, to_h3_batch

    rows = select_rows(config, config.data.train_split)[:1]
    item = collate_single([StoreDataset(config, rows, kind="h3")[0]])
    return to_h3_batch(item["sample_id"][0], item["h3_tensors"], item["fps"]), item["teacher"]


def run_audit(config: RunConfig) -> int:
    from safetensors.torch import load_file

    from ..data.store import SampleStore
    from ..models.core import JepaH3Core
    from ..models.h3_loader import load_frozen_h3
    from ..models.state import oracle_packet

    topo = init_distributed(config.h3.sequence_parallel_size)
    device = torch.device("cuda", topo.local_rank)
    out = Path(config.runtime.output_dir)
    log = JsonlLogger(out / "audit-events.jsonl" if topo.is_main else None)
    if topo.is_main:
        save_resolved(config, out)
        atomic_write_json(out / "environment-report.json", environment_report())
        atomic_write_json(out / "source-lock.json", upstream_lock())
    report: dict[str, Any] = {"topology": topo.__dict__}
    started = time.time()
    bundle = load_frozen_h3(config, local_rank=topo.local_rank, with_bridges=True)
    report["load_seconds"] = round(time.time() - started, 1)
    report["receipts"] = bundle.receipts
    report["peak_mem_after_load_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    log.log("audit_loaded", seconds=report["load_seconds"], mem=report["peak_mem_after_load_gib"])

    store_root = config.data.store_root or config.paths.store_root
    silence_path = SampleStore(store_root).silence_path if store_root else None
    if silence_path is not None and silence_path.is_file():
        silence = load_file(str(silence_path))["silence_158f"]
    elif config.paths.h3_silence_path:
        silence = load_file(config.paths.h3_silence_path)["silence_158f"]
    else:
        silence = torch.zeros(2, 32, 263, dtype=torch.bfloat16)
        report["silence"] = "zeros-synthetic (audit only)"
    core = JepaH3Core(
        bundle.model,
        silence,
        device,
        video_shift=config.h3.video_shift,
        audio_shift=config.h3.audio_shift,
        anchor_time=config.h3.anchor_noise_time,
        xattn_planes=config.bridge.xattn_planes,
    )
    if config.data.sample_ids:
        batch, teacher = _real_batch(config)
        report["batch"] = batch.sample_id
    else:
        batch = synthetic_h3_batch()
        teacher = torch.randn(1, 32, 576, 1664)
        report["batch"] = "synthetic"
    plane_times = torch.from_numpy(build_timeline(batch.source_fps).jepa_times.astype("float32"))[None].to(device)
    packet = oracle_packet(teacher.to(device), torch.ones(1, 32, 576, dtype=torch.bool, device=device), plane_times)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        t0 = time.time()
        base_a = core.flow_loss(batch, state=None, noise_seed=1234).video
        report["forward_seconds"] = round(time.time() - t0, 2)
        base_b = core.flow_loss(batch, state=None, noise_seed=1234).video
        bridged = core.flow_loss(batch, state=packet, noise_seed=1234).video
    report["parity"] = {
        "bypass_loss": float(base_a),
        "bypass_repeat_loss": float(base_b),
        "zero_bridge_loss": float(bridged),
        "bypass_deterministic": bool(torch.equal(base_a, base_b)),
        "zero_bridge_equals_bypass": bool(torch.equal(base_a, bridged)),
    }
    log.log("audit_parity", **report["parity"])
    report["peak_mem_forward_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    bridges = bundle.bridges
    bridges.requires_grad_(True)
    opt = torch.optim.SGD(bridges.parameters(), lr=1e-3)
    steps = []
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        loss = core.flow_loss(batch, state=packet, noise_seed=99 + step).video
        (loss / topo.sp_size).backward()
        for p in bridges.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        sync_replicated_gradients(tuple(bridges.parameters()))
        steps.append({"loss": float(loss), "seconds": round(time.time() - t0, 2), **bridge_grad_report(bridges, None)})
        opt.step()
    report["gradient_path"] = steps
    report["gradient_path_ok"] = bool(
        steps[0]["bridge_out"] > 0 and steps[0]["bridge_inner"] == 0 and steps[1]["bridge_inner"] > 0
    )
    report["peak_mem_train_step_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    trainable_names = {id(p) for p in bridges.parameters()}
    frozen_bad = [n for n, p in bundle.model.named_parameters() if p.requires_grad and id(p) not in trainable_names]
    report["frozen_audit"] = {"violations": frozen_bad[:8], "ok": not frozen_bad}
    report["bridge_parameters"] = sum(p.numel() for p in bridges.parameters())
    ok = report["parity"]["zero_bridge_equals_bypass"] and report["gradient_path_ok"] and report["frozen_audit"]["ok"]
    report["passed"] = bool(ok)
    gathered: list[Any] = [report]
    if torch.distributed.is_initialized():
        gathered = [None] * topo.world
        torch.distributed.all_gather_object(gathered, {k: report[k] for k in ("parity", "gradient_path_ok", "peak_mem_train_step_gib")})
    if topo.is_main:
        report["per_rank"] = gathered
        atomic_write_json(out / "audit-report.json", report)
    log.log("audit_done", passed=report["passed"], peak_mem=report["peak_mem_train_step_gib"])
    barrier()
    return 0 if ok else 3
