"""Source-agnostic raw clip contract consumed by ``prepare``."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...config import PrepareConfig
from ...contracts import H3_HEIGHT, H3_PIXEL_FRAMES, H3_WIDTH
from ...geometry.camera import validate_c2w, validate_normalized_K


@dataclass
class RawClip:
    """158 contiguous RGB frames on the H3 768×1344 canvas with authoritative cameras."""

    sample_id: str
    scene_id: str
    episode_id: str
    source: str
    frames: np.ndarray  # [158,768,1344,3] uint8 (SpatialWorld-R1 Lanczos cover-crop)
    c2w: np.ndarray  # [158,4,4] float32 absolute OpenCV camera-to-world
    K: np.ndarray  # [158,3,3] float32 normalised intrinsics on the canvas
    caption: str
    fps: float
    source_frame_indices: np.ndarray  # [158] int64 contiguous
    translation_unit: str = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty")
        if self.frames.dtype != np.uint8 or self.frames.shape != (H3_PIXEL_FRAMES, H3_HEIGHT, H3_WIDTH, 3):
            raise ValueError(f"{self.sample_id}: frames must be uint8 [158,768,1344,3], got {self.frames.shape}")
        validate_c2w(self.c2w)
        validate_normalized_K(self.K)
        if self.c2w.shape[0] != H3_PIXEL_FRAMES or self.K.shape[0] != H3_PIXEL_FRAMES:
            raise ValueError(f"{self.sample_id}: cameras must have 158 rows")
        idx = np.asarray(self.source_frame_indices)
        if idx.shape != (H3_PIXEL_FRAMES,) or not np.all(np.diff(idx) == 1):
            raise ValueError(f"{self.sample_id}: source frames must be 158 contiguous indices")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"{self.sample_id}: fps must be positive")


def iter_source(
    cfg: PrepareConfig, *, rank: int = 0, world: int = 1, skip: Callable[[str], bool] | None = None
) -> Iterator[RawClip]:
    """Deterministically enumerate clips, keeping every ``world``-th one for ``rank``.

    ``skip(sample_id)`` lets a source avoid decoding clips that are already prepared
    (the enumeration order and the rank assignment do not change).
    """

    if cfg.source == "raw_source":
        from .raw_source import iter_raw_source

        yield from iter_raw_source(cfg, rank=rank, world=world)
    elif cfg.source == "omniworld_game":
        from .omniworld import iter_omniworld_game

        yield from iter_omniworld_game(cfg, rank=rank, world=world, skip=skip)
    else:  # pragma: no cover - guarded by config schema
        raise ValueError(f"unknown source {cfg.source!r}")
