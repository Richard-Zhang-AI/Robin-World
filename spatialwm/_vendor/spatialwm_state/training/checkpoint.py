"""New-module checkpoints (the frozen H3/JEPA weights are referenced, never copied).

``<run>/checkpoints/step-000500/``::

    modules.pt        live state_dicts {trajectory_predictor, state_bridges}
    modules_ema.pt    same structure with EMA weights
    ema.pt            EMA internal state (for exact resume)
    optimizer.pt, scheduler.pt
    rank_state.pt     per raw rank: torch/cuda/numpy/python RNG + consumed samples
    meta.json         step, stage, oracle_only, config digest, upstream lock, counts
    COMPLETE          written last
"""

from __future__ import annotations

import json
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ..utils import atomic_write_json


def step_dir(run_dir: str | Path, step: int) -> Path:
    return Path(run_dir) / "checkpoints" / f"step-{int(step):06d}"


def rank_state(samples_consumed: int) -> dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "samples_consumed": int(samples_consumed),
    }


def restore_rank_state(state: dict[str, Any]) -> int:
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    return int(state["samples_consumed"])


def save_checkpoint(
    run_dir: str | Path,
    *,
    step: int,
    modules: dict[str, torch.nn.Module],
    modules_ema: dict[str, dict[str, torch.Tensor]] | None,
    ema_state: dict | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    local_rank_state: dict[str, Any],
    meta: dict[str, Any],
    keep_last: int = 0,
    is_main: bool = True,
) -> Path | None:
    gathered: list[Any] = [local_rank_state]
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_rank_state)
    target = step_dir(run_dir, step)
    if is_main:
        staging = target.parent / f".{target.name}.{uuid.uuid4().hex}.partial"
        staging.mkdir(parents=True, exist_ok=False)
        torch.save({name: {k: v.detach().cpu() for k, v in m.state_dict().items()} for name, m in modules.items()}, staging / "modules.pt")
        if modules_ema is not None:
            torch.save(modules_ema, staging / "modules_ema.pt")
        if ema_state is not None:
            torch.save(ema_state, staging / "ema.pt")
        torch.save(optimizer.state_dict(), staging / "optimizer.pt")
        torch.save(scheduler.state_dict(), staging / "scheduler.pt")
        torch.save(gathered, staging / "rank_state.pt")
        atomic_write_json(staging / "meta.json", {**meta, "step": int(step)})
        (staging / "COMPLETE").write_text("ok\n")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        if keep_last > 0:
            done = sorted(p for p in target.parent.glob("step-*") if (p / "COMPLETE").is_file())
            for old in done[:-keep_last]:
                shutil.rmtree(old, ignore_errors=True)
    if dist.is_initialized():
        dist.barrier()
    return target if is_main else None


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        return None
    done = sorted(p for p in root.glob("step-*") if (p / "COMPLETE").is_file())
    return done[-1] if done else None


def read_meta(path: str | Path) -> dict[str, Any]:
    return json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))


def check_predictor_variant(path: str | Path, temporal_causal: bool) -> None:
    """A predictor checkpoint must be loaded with the attention pattern it was trained with.

    The weights fit either variant, so a mismatch would run silently with the wrong
    (bidirectional vs plane-causal) attention. Checkpoints older than the option are bidirectional.
    """

    meta = read_meta(path)
    receipt = (meta.get("receipts") or {}).get("vjepa_b")
    if receipt is None:
        return
    saved = bool(receipt.get("temporal_causal", False))
    if saved != bool(temporal_causal):
        raise RuntimeError(
            f"predictor checkpoint {path} was trained with jepa.temporal_causal={saved}, "
            f"but the config sets {bool(temporal_causal)}"
        )


def load_module_weights(path: str | Path, name: str, *, weights: str = "ema") -> dict[str, torch.Tensor]:
    root = Path(path)
    if not (root / "COMPLETE").is_file():
        raise FileNotFoundError(f"incomplete or missing checkpoint: {root}")
    source = root / ("modules_ema.pt" if weights == "ema" else "modules.pt")
    if not source.is_file():
        raise FileNotFoundError(f"{source} missing")
    payload = torch.load(str(source), map_location="cpu", weights_only=True)
    if name not in payload:
        raise KeyError(f"checkpoint {root} has no module {name!r} (has {sorted(payload)})")
    return payload[name]
