"""Discrete Observation Queries for SpatialWorld-R1.

Combines the shared frozen `H3-33B` backbone,
Layer-50 conditioning from `imago_understanding_final_merged.pt` (`transformers==5.12.1`,
`experts_disabled()`), and the external discrete-state modules:
  - V-JEPA 2.1 `TrajectoryPredictor` (`world/predictor.pt`)
  - `StateBridges` (`world/bridges.pt`)
  - `PointCloudConditionBridge` (`world/pc_bridge.pt`)
  - `JepaH3Core.sample_sparse(...)`
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from .config import ReleasePaths, ensure_runtime_paths, resolve_release_paths


@dataclass
class DiscreteQueryResult:
    frames: list[int]
    latents: list[torch.Tensor]
    images: list[torch.Tensor]       # each (1, 3, H, W) in [0, 1]
    references: list[torch.Tensor]   # each (1, 3, H, W) in [0, 1]


class SpatialWorldR1DiscreteWorld:
    """Wrapper over `WorldGeometry` wired strictly to the unified `spatialworld_r1_v1_20261206` release."""

    def __init__(self, world_geometry: Any, paths: ReleasePaths) -> None:
        self.world = world_geometry
        self.paths = paths
        self.device = world_geometry.device

    @classmethod
    def load(
        cls,
        *,
        device: str | torch.device = "cuda:0",
        paths: ReleasePaths | None = None,
        config_path: str | Path | None = None,
        store_root: str | Path | None = None,
    ) -> "SpatialWorldR1DiscreteWorld":
        rel = paths or resolve_release_paths()
        ensure_runtime_paths()
        os.environ["VJEPA2_ROOT"] = str(rel.repo_root / "spatialworld_r1/_vendor/vjepa2")
        if "JEPA_ASSETS" not in os.environ and rel.data_root is not None:
            os.environ["JEPA_ASSETS"] = str(rel.data_root)
        os.environ["JEPA_TORCH_LOAD_MMAP"] = "1"
        os.environ.setdefault("JEPA_RUNS", str(rel.release_root / "reports"))
        os.environ["H3_USE_LEGACY_STAGE0P5"] = "0"
        os.environ["H3_MERGED_BACKBONE_ROOT"] = str(rel.backbone_dir)
        os.environ["H3_MODEL_ROOT"] = str(rel.vae_dir)
        os.environ["STAGE0P5_CKPT"] = str(rel.vae_dir)
        os.environ["VJEPA_B_CKPT"] = str(rel.vjepa_pt)
        os.environ["VJEPA_G_CKPT"] = str(rel.vjepa_pt)
        os.environ["H3_SILENCE_PATH"] = str(rel.silence_path)
        for k in ("P30S_CKPT", "P20_CKPT", "P10S_CKPT", "P10_CKPT"):
            os.environ[k] = str(rel.world_dir)

        cfg_p = Path(config_path) if config_path is not None else rel.world_config
        from spatialworld_r1_state.understanding.world import WorldGeometry

        dev = torch.device(device)
        wg = WorldGeometry.load(
            str(cfg_p),
            str(rel.world_dir),
            str(rel.world_dir),
            device=dev,
            load_teacher=False,
            release_only=True,
        )
        if store_root is not None:
            wg.config.paths.store_root = str(store_root)
            wg.config.data.store_root = str(store_root)
        return cls(wg, rel)

    @torch.no_grad()
    def query_sample(
        self,
        row: dict[str, Any],
        frames: Sequence[int] = (51, 102, 153),
        *,
        steps: int = 4,
        seed: int = 42,
        prompt_embeds: torch.Tensor | None = None,
        text_token_tags: torch.Tensor | None = None,
    ) -> DiscreteQueryResult:
        """Predict discrete target viewpoints at arbitrary `frames` from anchor + camera trajectory."""
        item = self.world.item(row)
        if prompt_embeds is not None and text_token_tags is not None:
            item["h3_tensors"]["prompt_embeds"] = prompt_embeds
            item["h3_tensors"]["text_token_tags"] = text_token_tags

        h3_batch = self.world.h3_batch(item)
        packet = self.world.packet(item, self.world.predict(item))
        latents: list[torch.Tensor] = []
        images: list[torch.Tensor] = []
        references: list[torch.Tensor] = []
        shift = float(self.world.config.render.sparse_video_shift)
        for f in frames:
            q = self.world.query(item, int(f))
            ref = self.world.decode(q.targets.unsqueeze(0).to(self.device, torch.float32))
            lat = self.world.core.sample_sparse(
                h3_batch,
                q,
                world_seed=int(seed),
                num_inference_steps=int(steps),
                state=packet,
                video_shift=shift,
            )
            pred = self.world.decode(lat[:, :, 0:1])
            latents.append(lat.cpu())
            images.append(pred.cpu())
            references.append(ref.cpu())
        return DiscreteQueryResult(frames=[int(f) for f in frames], latents=latents, images=images, references=references)
