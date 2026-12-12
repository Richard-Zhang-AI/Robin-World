"""Fixed tensor contracts shared by data, models, training and inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# SolarWM-H3 Stage0.5 geometry (asserted against upstream at runtime).
H3_PIXEL_FRAMES = 158
H3_LATENT_FRAMES = 47
H3_HEIGHT, H3_WIDTH = 768, 1344
H3_LATENT_CHANNELS = 24
H3_LATENT_H, H3_LATENT_W = 48, 84
H3_TOKEN_H, H3_TOKEN_W = 24, 42
H3_ROWS_PER_LATENT = H3_TOKEN_H * H3_TOKEN_W  # 1008
H3_TARGET_ROWS = H3_LATENT_FRAMES * H3_ROWS_PER_LATENT  # 47376
H3_HIDDEN = 5376
H3_NUM_BLOCKS = 50

# V-JEPA 2.1 grid.
JEPA_IMG = 384
JEPA_PATCH = 16
JEPA_GRID = JEPA_IMG // JEPA_PATCH  # 24
JEPA_TOKENS_PER_PLANE = JEPA_GRID * JEPA_GRID  # 576
JEPA_SAMPLED_FRAMES = 64
JEPA_TUBELET = 2
JEPA_PLANES = JEPA_SAMPLED_FRAMES // JEPA_TUBELET  # 32
JEPA_TOTAL_TOKENS = JEPA_PLANES * JEPA_TOKENS_PER_PLANE  # 18432
JEPA_B_DIM = 768
JEPA_PRED_DIM = 384
STATE_DIM = 1664  # V-JEPA 2.1 G teacher space (post-head output of the B predictor)

STATE_NORM_EPS = 1e-6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

JEPA_PREPROCESS_ID = "full_fov_resize_v1"
TEACHER_SPACE_ID = "vjepa21_G_final1664_ln_v1"
STATE_SOURCES = ("oracle", "predicted", "zero", "shuffled", "reversed", "time_shifted", "first_plane")


@dataclass
class StatePacket:
    """JEPA control state consumed by the H3 bridges.

    ``state`` is ``[B, P, g*g, 1664]``: ``P`` time planes, each a square ``g×g``
    token grid over the full field of view, with ``times`` the physical time of
    every plane.  The V-JEPA predictor/teacher state is the dense ``P=32, g=24``
    case; a compressed state (fewer planes and/or a coarser grid) is read by
    the same bridges because they only use these shapes and times.  ``state``
    is already normalised with a parameter-free LayerNorm over the last
    dimension; bridges refuse un-normalised packets.
    """

    state: Any  # [B, P, N=g*g, 1664]
    valid: Any  # [B, P, N] bool
    times: Any  # [B, P] seconds (physical time, never diffusion time), strictly increasing
    source: str
    normalized: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in STATE_SOURCES:
            raise ValueError(f"unknown state source {self.source!r}")
        if not self.normalized:
            raise ValueError("StatePacket.state must be LayerNorm-normalised")
        shape = tuple(self.state.shape)
        if len(shape) != 4 or shape[-1] != STATE_DIM or shape[1] < 1:
            raise ValueError(f"state must be [B,P,N,{STATE_DIM}], got {shape}")
        if math.isqrt(shape[2]) ** 2 != shape[2]:
            raise ValueError(f"state planes must be square token grids, got N={shape[2]}")
        if tuple(self.valid.shape) != shape[:3]:
            raise ValueError("state valid mask must be [B,P,N]")
        if tuple(self.times.shape) != shape[:2]:
            raise ValueError("state times must be [B,P]")

    @property
    def planes(self) -> int:
        return int(self.state.shape[1])

    @property
    def grid(self) -> int:
        return math.isqrt(int(self.state.shape[2]))

    @property
    def dense(self) -> bool:
        return self.planes == JEPA_PLANES and int(self.state.shape[2]) == JEPA_TOKENS_PER_PLANE

    @property
    def oracle(self) -> bool:
        return self.source == "oracle"
