"""Training datasets over the sample store.

* ``kind="jepa"`` (P20): frozen first-frame context, teacher targets and the
  camera/time conditioning — no H3 tensors are read.
* ``kind="h3"``  (P10/P30): additionally an upstream ``H3ArtifactBatch``
  (``align_h3_camera`` produces H3's first-frame-relative w2c rows).

The predictor inputs are computed from the stored absolute ``c2w``/``K`` and
the clip fps only; future RGB never reaches them (see ``tests/test_leakage``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..config import RunConfig
from ..contracts import JEPA_PLANES, JEPA_TOKENS_PER_PLANE, STATE_DIM
from ..geometry.camera import camera_features
from ..geometry.time_grid import build_timeline
from .store import SampleStore


def frames_available(config: RunConfig, rows: Sequence[dict[str, Any]]) -> bool:
    """Whether every row has single-frame latents (needed for queries off the chunk starts)."""

    root = Path(config.data.store_root or config.paths.store_root)
    return all((root / row["h3"]).parent.joinpath("frames.safetensors").is_file() for row in rows)


def select_rows(config: RunConfig, split: str) -> list[dict[str, Any]]:
    data = config.data
    store = SampleStore(data.store_root or config.paths.store_root)
    rows = store.read_index(data.index)
    if data.sample_ids:
        wanted = set(data.sample_ids)
        rows = [r for r in rows if r["sample_id"] in wanted]
        missing = wanted - {r["sample_id"] for r in rows}
        if missing:
            raise KeyError(f"requested sample ids not in the index: {sorted(missing)[:5]}")
    else:
        rows = [r for r in rows if r["split"] == split]
    if data.require_target_kind:
        bad = [r["sample_id"] for r in rows if r.get("target_kind") != data.require_target_kind]
        if bad:
            raise ValueError(f"samples with target_kind != {data.require_target_kind}: {bad[:5]}")
    if data.max_samples:
        rows = rows[: data.max_samples]
    if not rows:
        raise ValueError(f"no samples selected for split {split!r}")
    return rows


class StoreDataset(Dataset):
    def __init__(self, config: RunConfig, rows: Sequence[dict[str, Any]], *, kind: str) -> None:
        if kind not in ("jepa", "h3"):
            raise ValueError("kind must be jepa or h3")
        self.config = config
        self.rows = list(rows)
        self.kind = kind
        self.root = Path(config.data.store_root or config.paths.store_root)
        self.periods = tuple(float(p) for p in config.jepa.time_periods)

    def __len__(self) -> int:
        return len(self.rows)

    def _jepa_part(self, row: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
        from safetensors.torch import load_file

        jepa = load_file(str(self.root / row["jepa"]))
        teacher = jepa["teacher"]
        if tuple(teacher.shape) != (JEPA_PLANES, JEPA_TOKENS_PER_PLANE, STATE_DIM):
            raise ValueError(f"{row['sample_id']}: teacher shape {tuple(teacher.shape)}")
        timeline = build_timeline(float(row["fps"]), xattn_planes=self.config.bridge.xattn_planes)
        feats = camera_features(
            tensors["camera_c2w"].double().numpy(),
            tensors["camera_K"].double().numpy(),
            timeline.jepa_plane_frames,
            timeline.jepa_times,
            self.periods,
        )
        return {
            "sample_id": row["sample_id"],
            "teacher": teacher,
            "teacher_valid": jepa["teacher_valid"].bool(),
            "context_b": jepa["context_b"],
            "first_384": jepa["first_384"],
            "plane_vectors": torch.from_numpy(feats.plane_vectors),
            "plucker": torch.from_numpy(feats.plucker),
            "time_feats": torch.from_numpy(feats.time_features),
            "jepa_times": torch.from_numpy(timeline.jepa_times.astype(np.float32)),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        from safetensors import safe_open

        row = self.rows[index]
        h3_path = self.root / row["h3"]
        if self.kind == "jepa":
            with safe_open(str(h3_path), framework="pt") as handle:
                tensors = {k: handle.get_tensor(k) for k in ("camera_c2w", "camera_K")}
            return self._jepa_part(row, tensors)
        from safetensors import safe_open
        from ..upstream import ensure_spatialworld_r1_wm

        ensure_spatialworld_r1_wm()
        from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import validate_identity

        with safe_open(str(h3_path), framework="pt") as handle:
            validate_identity(handle.metadata() or {}, sample=row["sample_id"])
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        item = self._jepa_part(row, tensors)
        item["h3_tensors"] = tensors
        item["fps"] = float(row["fps"])
        frames = h3_path.parent / "frames.safetensors"
        item["frames_path"] = str(frames) if frames.is_file() else ""
        return item


def collate_jepa(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"sample_id": [i["sample_id"] for i in items]}
    for key in ("teacher", "teacher_valid", "context_b", "first_384", "plane_vectors", "plucker", "time_feats", "jepa_times"):
        out[key] = torch.stack([i[key] for i in items])
    return out


def collate_single(items: list[dict[str, Any]]) -> dict[str, Any]:
    if len(items) != 1:
        raise ValueError("H3 stages use micro-batch 1")
    item = dict(items[0])
    batch = collate_jepa([items[0]])
    batch["h3_tensors"] = item["h3_tensors"]
    batch["fps"] = item["fps"]
    batch["frames_path"] = item.get("frames_path", "")
    return batch



def _align_text_tags(prompt: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
    """Overfit stores tagged the caption-length integer, so caption rows are short.

    Image rows are already modality 0 and caption rows are modality 1. Extend the
    caption run so the tags match the stored prompt length.
    """

    tags = tags.contiguous()
    n_prompt = int(prompt.shape[0])
    n_tags = int(tags.shape[0])
    if n_tags == n_prompt:
        return tags
    if n_tags < n_prompt:
        pad = torch.ones(n_prompt - n_tags, dtype=tags.dtype)
        return torch.cat([tags, pad], dim=0)
    return tags[:n_prompt].contiguous()


def to_h3_batch(sample_id: str, tensors: dict[str, torch.Tensor], fps: float) -> Any:
    from ..upstream import ensure_spatialworld_r1_wm

    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.artifacts import H3ArtifactBatch, align_h3_camera

    views, K = align_h3_camera(tensors)
    return H3ArtifactBatch(
        sample_id=sample_id,
        start_frame=int(tensors["source_frame_indices"][0]),
        plan_fingerprint="spatialworld_r1_state",
        target_latents=tensors["target_latents"].contiguous(),
        anchor_latents=tensors["anchor_latents"].contiguous(),
        prompt_embeds=tensors["prompt_embeds"].contiguous(),
        text_token_tags=_align_text_tags(tensors["prompt_embeds"], tensors["text_token_tags"]),
        source_frame_indices=tensors["source_frame_indices"].contiguous(),
        camera_viewmats=views,
        camera_K=K,
        source_fps=float(fps),
    )


class ResumableShardSampler(Sampler[int]):
    """Deterministic per-epoch permutation; logical-DP rank ``r`` takes ``perm[r::world]``.

    SP peers pass the same logical-DP rank and therefore read the same sample.
    DataLoader workers prefetch indices ahead of training, so the trainer counts
    samples it actually consumed and restores the stream with ``seek``.
    """

    def __init__(self, size: int, *, dp_rank: int, dp_world: int, seed: int, shuffle: bool = True) -> None:
        if size <= 0:
            raise ValueError("empty dataset")
        self.size = size
        self.dp_rank = dp_rank
        self.dp_world = dp_world
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.consumed = 0

    def per_rank(self) -> int:
        return max(1, math.ceil(self.size / self.dp_world))

    def _order(self, epoch: int) -> list[int]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + 1000003 * epoch)
            perm = torch.randperm(self.size, generator=generator).tolist()
        else:
            perm = list(range(self.size))
        total = self.per_rank() * self.dp_world
        perm = (perm * math.ceil(total / self.size))[:total]
        return perm[self.dp_rank :: self.dp_world]

    def __iter__(self) -> Iterator[int]:
        while True:
            order = self._order(self.epoch)
            while self.consumed < len(order):
                index = order[self.consumed]
                self.consumed += 1
                yield index
            self.epoch += 1
            self.consumed = 0

    def __len__(self) -> int:  # pragma: no cover - infinite stream
        return 2**31

    def seek(self, samples_consumed: int) -> None:
        per_rank = self.per_rank()
        self.epoch, self.consumed = divmod(int(samples_consumed), per_rank)
