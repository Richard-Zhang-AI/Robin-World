"""Unified 33B DiT + Dual-Slot Routed Geometry Backbone.

Enforces the hard isolation invariants:
1. Geometry LoRAs (605 BF16 tensors, 333.31M params, rank=64, alpha=64.0) are NEVER merged into the
   frozen 33B Stage2+Memory DiT backbone; they run solely inside `understanding_route()` / `geometry_route()`.
2. `generation_route()` remains bit-identical (`max_abs_diff == 0.0`) to the bare Stage2+Memory backbone.
3. Separate adapter slots (`dense_e2e_640` vs `dense_flow20_video`) are switched explicitly and NEVER averaged.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors.torch import load_file

from .config import (
    ADAPTER_SLOTS,
    EXPECTED_GEOMETRY_PARAMS,
    EXPECTED_GEOMETRY_TENSORS,
    ReleasePaths,
    ensure_runtime_paths,
    resolve_release_paths,
)


def generation_route() -> contextlib.AbstractContextManager[None]:
    from spatialworld_r1_state.understanding.dense import generation_route as _gen_route

    return _gen_route()


def understanding_route() -> contextlib.AbstractContextManager[None]:
    from spatialworld_r1_state.understanding.experts import understanding_route as _und_route

    return _und_route()


def load_geometry_slot(
    model: Any,
    slot: str = "dense_e2e_640",
    *,
    weights_path: str | Path | None = None,
    paths: ReleasePaths | None = None,
) -> Path:
    """Explicitly load a single routed geometry adapter slot into `DenseStream`.

    Never averages multiple checkpoints; switches `model.active_geometry_slot` explicitly.
    """
    if slot not in ADAPTER_SLOTS:
        raise ValueError(f"Unsupported adapter_slot={slot!r}; expected one of {ADAPTER_SLOTS}")
    rel = paths or resolve_release_paths()
    ckpt = Path(weights_path) if weights_path is not None else rel.geometry_slot_path(slot)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Geometry adapter checkpoint not found: {ckpt}")

    state = load_file(str(ckpt), device="cpu")
    n_tensors = len(state)
    n_params = sum(int(t.numel()) for t in state.values())
    if n_tensors != EXPECTED_GEOMETRY_TENSORS or n_params != EXPECTED_GEOMETRY_PARAMS:
        raise RuntimeError(
            f"Unexpected geometry schema in {ckpt}: tensors={n_tensors} (expected {EXPECTED_GEOMETRY_TENSORS}), "
            f"params={n_params} (expected {EXPECTED_GEOMETRY_PARAMS})"
        )
    model.load_trainable_state(state)
    model._active_geometry_slot = slot
    model._active_geometry_checkpoint = str(ckpt)
    return ckpt


class SpatialWorldR1GeometryBackbone:
    """Clean unified wrapper around the frozen 33B Stage2+Memory DiT + explicit geometry adapter slot."""

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda:0",
        adapter_slot: str | None = "dense_e2e_640",
        attention_backend: str = "_native_cudnn",
        with_vae: bool = True,
        paths: ReleasePaths | None = None,
    ) -> None:
        self.paths = paths or resolve_release_paths()
        ensure_runtime_paths()
        from spatialworld_r1_state.understanding.dense import DenseStream

        self.device = torch.device(device)
        self.dense = DenseStream.from_h3(
            str(self.paths.backbone_dir),
            str(self.paths.vae_dir),
            device=self.device,
            attention_backend=attention_backend,
            with_vae=with_vae,
            rank=64,
            alpha=64.0,
            checkpointing=False,
        )
        self.dense.eval()
        self.dense._active_geometry_slot = None
        if adapter_slot is not None:
            self.switch_slot(adapter_slot)

    @property
    def active_slot(self) -> str | None:
        return getattr(self.dense, "_active_geometry_slot", None)

    def switch_slot(self, slot: str, weights_path: str | Path | None = None) -> Path:
        return load_geometry_slot(self.dense, slot, weights_path=weights_path, paths=self.paths)

    @contextlib.contextmanager
    def generation_mode(self) -> Iterator[Any]:
        with generation_route():
            yield self.dense.transformer

    @contextlib.contextmanager
    def geometry_mode(self, slot: str | None = None) -> Iterator[Any]:
        if slot is not None and slot != self.active_slot:
            self.switch_slot(slot)
        with understanding_route():
            yield self.dense
