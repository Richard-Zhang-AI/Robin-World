"""Prefix K/V caches for the two-pass understanding forward.

Pass 1 runs the generation prompt and records every layer's K/V with :class:`CaptureLayer`; pass 2 runs the
understanding tokens against :class:`PrefixLayer` views of those K/V.  Neither layer grows on ``update``,
so an activation-checkpoint recomputation of either pass sees exactly the tensors of the original forward.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer


class CaptureLayer(DynamicLayer):
    """Keeps the first K/V it is given (the prompt's own); later calls, i.e. recomputations, pass through."""

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.dtype, self.device = key_states.dtype, key_states.device
            self.keys, self.values = key_states, value_states
            self.is_initialized = True
        return key_states, value_states


class PrefixLayer(DynamicLayer):
    """Read-only prompt K/V: returns ``prefix ⊕ new`` without storing the new states."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        super().__init__()
        self.dtype, self.device = keys.dtype, keys.device
        self.keys, self.values = keys, values
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)


def capture_cache(num_layers: int) -> Cache:
    return Cache(layers=[CaptureLayer() for _ in range(num_layers)])


def prefix_cache(captured: Cache) -> Cache:
    return Cache(layers=[PrefixLayer(layer.keys, layer.values) for layer in captured.layers])


def growing_cache(captured: Cache) -> DynamicCache:
    """A mutable copy for autoregressive decoding after the prompt."""

    return DynamicCache(ddp_cache_data=[(layer.keys.detach(), layer.values.detach()) for layer in captured.layers])
