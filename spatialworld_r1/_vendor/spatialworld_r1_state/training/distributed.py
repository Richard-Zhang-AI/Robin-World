"""Process topology and the gradient rule for replicated new modules.

H3 uses contiguous SP groups and strided logical-DP groups
(``rank = dp_rank * sp + sp_rank``). Every SP rank computes the same logical
loss; each rank back-propagates ``loss / (grad_accum * sp)``. For the new
(replicated) modules:

* bridge/FM contributions are complementary across SP ranks (each rank only
  owns its target rows) and the state loss is identical on all SP ranks but was
  divided by ``sp`` → **sum over the SP group**;
* samples differ across logical-DP ranks → **average over the DP group**.

This is exactly ``spatialworld_r1_wm...distributed.sync_lora_gradients`` (FP32 buckets),
reused unchanged. P20 (no H3) runs with ``sp=1`` and the same function.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from ..upstream import ensure_spatialworld_r1_wm


@dataclass(frozen=True)
class Topology:
    rank: int
    world: int
    local_rank: int
    sp_size: int
    sp_rank: int
    dp_rank: int
    dp_world: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(sp_size: int) -> Topology:
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.distributed import init_sequence_parallel

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(hours=2))
    if world % sp_size:
        raise RuntimeError(f"WORLD_SIZE={world} is not divisible by sequence_parallel_size={sp_size}")
    state = init_sequence_parallel(sp_size if world > 1 else 1)
    if dist.is_initialized():
        # NCCL communicators are created lazily on first use; build every group now,
        # before activations fill the GPU, so the first gradient sync cannot OOM.
        probe = torch.ones(1, device="cuda")
        dist.all_reduce(probe)
        for group in (state.sp_group, state.dp_group):
            if group is not None:
                dist.all_reduce(probe, group=group)
        torch.cuda.synchronize()
    return Topology(
        rank=rank,
        world=world,
        local_rank=local_rank,
        sp_size=int(state.sp_size),
        sp_rank=int(state.sp_rank),
        dp_rank=int(state.dp_rank),
        dp_world=int(state.dp_world_size),
    )


def sync_replicated_gradients(parameters: tuple[torch.nn.Parameter, ...]) -> None:
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.distributed import sync_lora_gradients

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    sync_lora_gradients(tuple(p for p in parameters))


def broadcast_parameters(module: torch.nn.Module) -> None:
    if not dist.is_initialized():
        return
    with torch.no_grad():
        for tensor in list(module.parameters()) + list(module.buffers()):
            dist.broadcast(tensor.data, src=0)


def all_reduce_mean(value: float, device: torch.device) -> float:
    if not dist.is_initialized():
        return float(value)
    tensor = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(tensor)
    return float(tensor.item() / dist.get_world_size())


def assert_same_across_ranks(value: Any, label: str) -> None:
    if not dist.is_initialized():
        return
    values: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    if any(v != values[0] for v in values):
        raise RuntimeError(f"ranks disagree on {label}: {values}")


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()
