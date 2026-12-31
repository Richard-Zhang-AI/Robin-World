"""Bullet-time LoRA on the generation route of the H3 DiT.

The dense experts are routed to the understanding stream, so nothing trainable reaches the attention of the frames
the DiT generates. These low-rank experts sit on the same block projections but act only inside
:func:`bullet_time_route` on the generation stream; every other forward (ordinary video generation, the dense map
pass) sees the frozen DiT. ``B = 0`` at init, so enabling them changes nothing until they are trained.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

import torch.nn as nn

from .experts import ExpertSet, LowRankExpert, _Route

ATTN_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")
FF_TARGETS = ("ff.net.0.proj", "ff.net.2")


class _BulletTime:
    active = False


@contextlib.contextmanager
def bullet_time_route(active: bool = True) -> Iterator[None]:
    previous = _BulletTime.active
    _BulletTime.active = bool(active)
    try:
        yield
    finally:
        _BulletTime.active = previous


class GenerationExpert(LowRankExpert):
    def active(self) -> bool:
        return _BulletTime.active and _Route.enabled and not _Route.understanding


def lora_targets(spec: str) -> tuple[str, ...]:
    return {"attn": ATTN_TARGETS, "attn_ff": ATTN_TARGETS + FF_TARGETS}[spec]


class GenerationLoRA(ExpertSet):
    def __init__(self, transformer: nn.Module, *, rank: int = 32, alpha: float = 32.0, targets: Sequence[str] = ATTN_TARGETS) -> None:
        super().__init__()
        self.rank = int(rank)
        for index, block in enumerate(transformer.transformer_blocks):
            for target in targets:
                linear = block.get_submodule(target)
                expert = GenerationExpert(linear.in_features, linear.out_features, rank, alpha, routed=False, token_masked=False)
                expert.to(linear.weight.device)
                self.experts[f"{index}_{target.replace('.', '_')}"] = expert
                self._handles.append(linear.register_forward_hook(expert.hook))
