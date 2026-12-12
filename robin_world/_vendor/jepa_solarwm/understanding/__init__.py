"""H3 understanding branch: zero-initialised, token-routed experts on H3's Qwen3-VL text encoder."""

from .experts import (
    H3_GENERATION_LAYER,
    UnderstandingExperts,
    checkpoint_decoder_layers,
    experts_disabled,
    understanding_route,
)

__all__ = [
    "H3_GENERATION_LAYER",
    "UnderstandingExperts",
    "checkpoint_decoder_layers",
    "experts_disabled",
    "understanding_route",
]
