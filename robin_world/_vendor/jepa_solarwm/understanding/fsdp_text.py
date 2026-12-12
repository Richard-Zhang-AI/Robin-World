"""Shard H3's Qwen3-VL text encoder across the process group.

Busy H20s on this pod only have a few GiB free on some devices, so language-model
and vision blocks are FSDP2 units with CPU offload: each GPU holds one block during
its forward, not the 62 GiB replica. Embeddings and the LM head are sharded on GPU
because the training loop calls those modules directly. Expert adapters stay on CPU
when H3U_CPU_EXPERTS=1; their hook copies the low-rank factors to the activation device.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn


class _Checkpointed(nn.Module):
    """Recompute one FSDP block in backward. The inner module's forward unshards it again."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.inner(hidden_states, *args, **kwargs)
        if not hidden_states.requires_grad:
            hidden_states = hidden_states.detach().requires_grad_(True)
        return torch.utils.checkpoint.checkpoint(
            self.inner, hidden_states, *args, use_reentrant=False, **kwargs
        )


def _fsdp_type():
    from torch.distributed.fsdp import FSDPModule

    return FSDPModule


def _is_fsdp(module: nn.Module) -> bool:
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

        if _get_module_fsdp_state(module) is not None:
            return True
    except Exception:
        pass
    try:
        return isinstance(module, _fsdp_type())
    except Exception:
        return module.__class__.__name__ == "FSDPModule"


def _move_replicated(module: nn.Module, device: torch.device) -> None:
    for child in list(module.children()):
        if isinstance(child, _Checkpointed) or _is_fsdp(child):
            continue
        if any(isinstance(mod, _Checkpointed) or _is_fsdp(mod) for mod in child.modules()):
            _move_replicated(child, device)
        else:
            child.to(device)
    for param in module.parameters(recurse=False):
        if param.device != device:
            param.data = param.data.to(device)
    for buf in module.buffers(recurse=False):
        if buf.device != device:
            buf.data = buf.data.to(device)


def _shard(module: nn.Module, offload) -> None:
    from torch.distributed.fsdp import fully_shard

    fully_shard(module, reshard_after_forward=True, offload_policy=offload)
    sync = getattr(module, "set_requires_gradient_sync", None)
    if sync is not None:
        sync(False)


def shard_language_layers(text_encoder: nn.Module) -> None:
    if not dist.is_initialized():
        raise RuntimeError("H3U_FSDP requires torch.distributed to be initialized")
    from torch.distributed.fsdp import CPUOffloadPolicy

    offload = CPUOffloadPolicy() if os.environ.get("H3U_FSDP_OFFLOAD", "") == "1" else None
    device = torch.device("cuda", torch.cuda.current_device())
    language = text_encoder.model.language_model
    layers = language.layers
    for layer in list(layers):
        _shard(layer, offload)
    # Offload these too. They are invoked as modules, so FSDP unshards them for that call only.
    _shard(language.embed_tokens, offload)
    _shard(text_encoder.lm_head, offload)
    vision_sharded = 0
    if os.environ.get("H3U_FSDP_VISION", "") == "1":
        visual = text_encoder.model.visual
        for block in list(visual.blocks):
            _shard(block, offload)
            vision_sharded += 1
        for name in ("patch_embed", "merger"):
            module = getattr(visual, name, None)
            if isinstance(module, nn.Module):
                _shard(module, offload)
                vision_sharded += 1
        mergers = getattr(visual, "deepstack_merger_list", None)
        if mergers is not None:
            for merger in mergers:
                _shard(merger, offload)
                vision_sharded += 1
    _move_replicated(text_encoder, device)
    local = next(layers[0].parameters())
    local_tensor = getattr(local, "to_local", lambda: local)()
    if offload is None and local_tensor.device.type != "cuda":
        raise RuntimeError(f"FSDP layer parameter stayed on {local_tensor.device}")
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.tensor([free, total, torch.cuda.memory_allocated(device)], device=device, dtype=torch.float64)
    gathered = [torch.empty_like(stats) for _ in range(dist.get_world_size())] if dist.get_rank() == 0 else None
    dist.gather(stats, gathered, dst=0)
    if dist.get_rank() == 0:
        report = " ".join(
            f"{i}:{item[0].item()/2**30:.1f}/{item[1].item()/2**30:.1f}GiB"
            for i, item in enumerate(gathered or [])
        )
        print(
            f"[fsdp] layers={len(layers)} vision_units={vision_sharded} offload={offload is not None} "
            f"world={dist.get_world_size()} free={report}",
            flush=True,
        )
