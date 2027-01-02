"""Gather benchmark predictions within one evaluation job using CPU collectives."""

from datetime import timedelta
import os
from pathlib import Path

import torch


def _init_workers(rank: int, world: int, *, task: str = "vqa") -> None:
    """Use the current job's rendezvous, never prediction files from a previous run."""
    if world == 1:
        return
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("Distributed evaluation requires a PyTorch build with Gloo")
    rendezvous = "env://"
    if not (os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT")):
        root = os.environ.get("SPATIALWM_SHARD_DIR")
        if not root:
            raise ValueError("Use torchrun or set SPATIALWM_SHARD_DIR to a fresh shared directory")
        path = Path(root).resolve()
        path.mkdir(exist_ok=True, parents=True)
        rendezvous = (path / f"{task}.store").as_uri()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(hours=6))


def _gather_shards(local: list[dict], rank: int, world: int) -> list[dict] | None:
    if world == 1:
        return local
    import torch.distributed as dist

    # Gloo writes into CPU tensors, even when the model runs under inference_mode.
    with torch.inference_mode(False):
        shards = [None] * world if rank == 0 else None
        dist.gather_object(local, shards, dst=0)
    return [row for shard in shards for row in shard] if shards is not None else None
