"""Shared NYUv2 image selection and full-frame camera prediction format."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def image_indices(limit: int = 654, rank: int = 0, world: int = 1) -> list[int]:
    """Use the same evenly spaced zero-based MoGe indices for both passes."""
    if not 1 <= limit <= 654:
        raise ValueError("--limit must be in [1, 654]")
    if not 0 <= rank < world:
        raise ValueError("Expected 0 <= --rank < --world")
    return np.linspace(0, 653, limit, dtype=int).tolist()[rank::world]


def validate_vfov(value, idx: int) -> float:
    if type(value) not in (float, int) or not 0 < value < 180 or not math.isfinite(value):
        raise ValueError(f"Invalid vFoV for NYUv2 index {idx}: expected degrees in (0, 180), got {value!r}")
    return float(value)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key in NYUv2 prediction file: {key!r}")
        obj[key] = value
    return obj


def load_vfov_predictions(path: Path | None, indices: list[int]) -> dict[int, float]:
    """Reject missing and ambiguous estimates before allocating GPU memory."""
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"Missing NYUv2 --vfov-json ({path}). Run scripts/predict_nyu654_vfov.py "
            "in the understanding environment and pass its output to --vfov-json."
        )
    rows = json.loads(path.read_text(), object_pairs_hook=_unique_object)
    if not isinstance(rows, dict):
        raise ValueError(f"{path}: expected predictions keyed by zero-based image index")
    result = {}
    for idx in indices:
        row = rows.get(str(idx))
        camera = row.get("cogt_sym_blend") if isinstance(row, dict) else None
        if not isinstance(camera, list) or len(camera) != 3:
            raise ValueError(f"{path}: missing or invalid cogt_sym_blend for NYUv2 index {idx}")
        result[idx] = validate_vfov(camera[2], idx)
    return result
