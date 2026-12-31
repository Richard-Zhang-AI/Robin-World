"""SpatialWorld-R1 raw-WDS / standalone test set (video.mp4 + camera.npz + intrinsics + manifest).

Decoding, the Lanczos cover-crop and the intrinsics transform are the exact
upstream functions used by SpatialWorld-R1's H3 preencoder, so our H3 artifacts are
byte-compatible with ``h3.158f.v1``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ...config import PrepareConfig
from ...upstream import ensure_spatialworld_r1_wm
from .base import RawClip


def _safe_id(value: str) -> str:
    return value.replace("/", "__").replace(" ", "_")


def _scene_key(index_values: dict, manifest: dict, fallback: str) -> str:
    """Physical scene/video identity: never the dataset name (that would merge whole datasets)."""

    metadata = manifest.get("metadata", {}) if isinstance(manifest.get("metadata"), dict) else {}
    dataset = str(index_values.get("dataset") or "")
    for source in (metadata, manifest, index_values):
        for key in ("scene_id", "scene", "source_video_id", "video_id", "source_sample_id", "clip_id"):
            value = source.get(key)
            if value and str(value) != dataset:
                return str(value)
    return fallback


def iter_raw_source(cfg: PrepareConfig, *, rank: int, world: int) -> Iterator[RawClip]:
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.raw_data import (
        decode_camera,
        decode_resize_video,
        normalize_raw_source_windows,
    )
    from spatialworld_r1_wm.data import (
        CanonicalSampler,
        RawSampleReader,
        ReaderIdentity,
        SamplingConfig,
        TarShardReader,
        read_index,
        resolver_from_config,
    )

    root = Path(cfg.source_root)
    index = Path(cfg.source_index) if cfg.source_index else root / "indexes" / "all.jsonl.gz"
    if not index.is_absolute():
        index = root / index
    rows = normalize_raw_source_windows(read_index(index))
    sampler = CanonicalSampler(
        rows,
        SamplingConfig(
            seed=int(cfg.seed),
            pixel_frames=158,
            random_start=False,
            fixed_start_from_index=True,
            shuffle_buffer=1,
            partition_mode="global_occurrence",
        ),
        ReaderIdentity(rank=0, world_size=1),
    )
    resolver = resolver_from_config(str(root), cache_dir=None)
    emitted = 0
    per_scene: dict[str, int] = {}
    with TarShardReader(resolver, max_open=2) as shards:
        reader = RawSampleReader(rows, shards, member_fields=("video_member", "camera_member"))
        for ordinal, plan in enumerate(sampler.iter_epoch(0)):
            if cfg.max_clips and emitted >= cfg.max_clips:
                return
            raw = reader.materialize(plan)
            scene = _scene_key(dict(raw.index_values), dict(raw.manifest), plan.key)
            if per_scene.get(scene, 0) >= max(1, cfg.clips_per_scene):
                continue
            per_scene[scene] = per_scene.get(scene, 0) + 1
            emitted += 1
            if ordinal % world != rank:
                continue
            frames, transform = decode_resize_video(raw.members["video_member"], plan.source_frame_indices)
            intrinsics_bytes = None
            member = str(raw.index_values.get("intrinsics_member") or "")
            if member:
                intrinsics_bytes = shards.read(rows[plan.row_ordinal], member)
            c2w, K = decode_camera(
                raw.members["camera_member"], plan.source_frame_indices, transform, intrinsics_bytes=intrinsics_bytes
            )
            video = raw.manifest.get("video", {}) if isinstance(raw.manifest.get("video"), dict) else {}
            fps = float(raw.index_values.get("fps") or video.get("fps") or 24.0)
            dataset = str(raw.index_values.get("dataset") or raw.manifest.get("dataset") or plan.sample_id.split("/")[0])
            camera_meta = raw.manifest.get("camera", {}) if isinstance(raw.manifest.get("camera"), dict) else {}
            yield RawClip(
                sample_id=_safe_id(f"spatialworld_r1_wm__{plan.sample_id}__s{plan.start_frame}"),
                scene_id=_safe_id(f"{dataset}__{scene}"),
                episode_id=_safe_id(plan.key),
                source=f"raw_source:{dataset}",
                frames=frames,
                c2w=c2w.astype(np.float32),
                K=K.astype(np.float32),
                caption=raw.caption,
                fps=fps,
                source_frame_indices=np.asarray(plan.source_frame_indices, dtype=np.int64),
                translation_unit=str(camera_meta.get("translation_unit") or camera_meta.get("scale") or "unknown"),
                meta={"transform": transform, "shard": plan.shard, "start_frame": plan.start_frame},
            )
