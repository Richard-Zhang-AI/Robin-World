"""Token-routed, zero-initialised understanding experts on H3's Qwen3-VL language model.

H3 conditions its DiT on ``hidden_states[50]`` of the prompt ``"<Picture 1>: " + image + caption``
(``official_codec._joint_prompt``), i.e. on the output of decoder layer 49.  Every linear projection of
the language model gets a low-rank expert ``ΔW = B·A`` with ``B = 0`` at init:

* *routed* layers (index < ``generation_layer``): ΔW applies only inside :func:`understanding_route`,
  i.e. to understanding tokens (question / reasoning / answer).  Generation-prompt tokens always take the
  frozen path and, preceding the understanding tokens under causal attention, keep layer-50 features that
  are bit-identical to the official encoder whatever the expert weights are;
* *free* layers (index >= ``generation_layer``): H3 never reads them, so ΔW applies to every token and the
  image tokens can re-represent themselves for understanding above the generation tap.

:func:`experts_disabled` switches every expert off and recovers the unmodified Qwen3-VL.  Experts attach
through forward hooks and live in their own module, so the text encoder's state dict is untouched.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

H3_GENERATION_LAYER = 50
EXPERT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class _Route:
    """Process-wide routing state, read by the expert hooks (also while a checkpointed layer recomputes)."""

    enabled = True
    understanding = False
    token_mask: torch.Tensor | None = None

    @classmethod
    def snapshot(cls) -> tuple[bool, bool, torch.Tensor | None]:
        return cls.enabled, cls.understanding, cls.token_mask

    @classmethod
    def restore(cls, state: tuple[bool, bool, torch.Tensor | None]) -> None:
        cls.enabled, cls.understanding, cls.token_mask = state


@contextlib.contextmanager
def _routed(state: tuple[bool, bool, torch.Tensor | None]) -> Iterator[None]:
    previous = _Route.snapshot()
    _Route.restore(state)
    try:
        yield
    finally:
        _Route.restore(previous)


def understanding_route(token_mask: torch.Tensor | None = None) -> contextlib.AbstractContextManager[None]:
    """Open the routed experts: for every token of the forward, or only where ``token_mask`` (B, T) is set."""

    return _routed((_Route.enabled, True, token_mask))


def experts_disabled() -> contextlib.AbstractContextManager[None]:
    """Run the unmodified Qwen3-VL (no expert anywhere)."""

    return _routed((False, False, None))


class LowRankExpert(nn.Module):
    """``x ↦ scale · B(A x)`` added to one frozen linear's output; fp32 parameters, compute in the input dtype.

    ``token_masked`` experts honour the per-token mask of :func:`understanding_route` (language model); the
    vision tower's experts act per stream, since one vision pass encodes either prompt or understanding images.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, routed: bool, token_masked: bool = True) -> None:
        super().__init__()
        self.routed = routed
        self.token_masked = token_masked
        self.scale = float(alpha) / rank
        self.a = nn.Parameter(torch.empty(rank, in_features))
        self.b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def active(self) -> bool:
        return _Route.enabled and (_Route.understanding or not self.routed)

    def hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor | None:
        if not self.active():
            return None
        x = inputs[0]
        weight_a = self.a.to(device=x.device, dtype=x.dtype)
        weight_b = self.b.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(x, weight_a), weight_b) * self.scale
        if self.routed and self.token_masked and _Route.token_mask is not None:
            delta = delta * _Route.token_mask.unsqueeze(-1).to(delta.dtype)
        return output + delta


def _target_linears(layer: nn.Module, targets: Sequence[str]) -> Iterator[tuple[str, nn.Linear]]:
    for parent_name in ("self_attn", "mlp"):
        parent = getattr(layer, parent_name)
        for name in targets:
            linear = getattr(parent, name, None)
            if isinstance(linear, nn.Linear):
                yield f"{parent_name}_{name}", linear


def _vision_linears(vision_model: nn.Module) -> Iterator[tuple[str, nn.Linear]]:
    for index, block in enumerate(vision_model.blocks):
        yield f"vision_{index}_attn_qkv", block.attn.qkv
        yield f"vision_{index}_attn_proj", block.attn.proj
        yield f"vision_{index}_mlp_fc1", block.mlp.linear_fc1
        yield f"vision_{index}_mlp_fc2", block.mlp.linear_fc2
    mergers = [("merger", vision_model.merger)] + [(f"deepstack{i}", m) for i, m in enumerate(vision_model.deepstack_merger_list)]
    for name, merger in mergers:
        yield f"vision_{name}_fc1", merger.linear_fc1
        yield f"vision_{name}_fc2", merger.linear_fc2


class ExpertSet(nn.Module):
    """Experts hooked onto named frozen linears; :meth:`detach` removes the hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.ModuleDict()
        self._handles: list[Any] = []

    def attach(self, name: str, linear: nn.Linear, rank: int, alpha: float, routed: bool, token_masked: bool = True) -> None:
        expert = LowRankExpert(linear.in_features, linear.out_features, rank, alpha, routed, token_masked)
        expert.to(linear.weight.device)
        self.experts[name] = expert
        self._handles.append(linear.register_forward_hook(expert.hook))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class UnderstandingExperts(ExpertSet):
    """All experts of the language model (and optionally its vision tower).

    With ``vision_model`` the vision tower gets routed experts as well, so the understanding stream can
    re-encode an image with its own adaptation of the same tower (prompt images keep the frozen one).
    """

    def __init__(
        self,
        language_model: nn.Module,
        *,
        vision_model: nn.Module | None = None,
        rank: int = 64,
        alpha: float = 64.0,
        generation_layer: int = H3_GENERATION_LAYER,
        free_top_layers: bool = True,
        targets: Sequence[str] = EXPERT_TARGETS,
    ) -> None:
        super().__init__()
        self.generation_layer = int(generation_layer)
        for index, layer in enumerate(language_model.layers):
            routed = index < self.generation_layer or not free_top_layers
            for name, linear in _target_linears(layer, targets):
                self.attach(f"{index}_{name}", linear, rank, alpha, routed)
        if vision_model is not None:
            for name, linear in _vision_linears(vision_model):
                self.attach(name, linear, rank, alpha, routed=True, token_masked=False)
        if not self.experts:
            raise ValueError("no expert targets found in the language model")

    def counts(self) -> dict[str, int]:
        def size(keep: Callable[[str, LowRankExpert], bool]) -> int:
            return sum(p.numel() for n, e in self.experts.items() if keep(n, e) for p in e.parameters())

        vision = size(lambda n, e: n.startswith("vision_"))
        geometry = size(lambda n, e: n.startswith("geometry_"))
        routed = size(lambda n, e: e.routed and not n.startswith(("vision_", "geometry_")))
        free = size(lambda n, e: not e.routed)
        merger = getattr(self, "geometry_merger", None)
        geometry += sum(p.numel() for p in merger.parameters()) if merger is not None else 0
        return {"routed": routed, "free": free, "vision": vision, "geometry": geometry, "total": routed + free + vision + geometry}


def checkpoint_decoder_layers(
    language_model: nn.Module, needs_grad: Callable[[int], bool] | None = None, stride: int = 1
) -> None:
    """Recompute decoder layers in backward (see :func:`checkpoint_layers`)."""

    checkpoint_layers(language_model.layers, needs_grad, stride)


def checkpoint_layers(layers: Sequence[nn.Module], needs_grad: Callable[[int], bool] | None = None, stride: int = 1) -> None:
    """Recompute layers in backward (non-reentrant, so K/V captured inside a layer keep their graph).

    Every ``stride``-th layer is checkpointed (1: all; larger strides keep more activations and recompute
    less).  The routing state of the original forward is replayed during recomputation.  ``needs_grad(index)``
    may skip checkpointing for layers whose forward carries no trainable path in the current route.
    """

    for index, layer in enumerate(layers):
        if stride < 1 or index % stride:
            continue
        forward = layer.forward

        def wrapped(hidden_states: torch.Tensor, *args: Any, _forward: Callable = forward, _index: int = index, **kwargs: Any) -> Any:
            if not torch.is_grad_enabled() or (
                not hidden_states.requires_grad and needs_grad is not None and not needs_grad(_index)
            ):
                return _forward(hidden_states, *args, **kwargs)
            state = _Route.snapshot()

            def run(h: torch.Tensor, *a: Any, **k: Any) -> Any:
                with _routed(state):
                    return _forward(h, *a, **k)

            return torch.utils.checkpoint.checkpoint(run, hidden_states, *args, use_reentrant=False, **kwargs)

        layer.forward = wrapped
