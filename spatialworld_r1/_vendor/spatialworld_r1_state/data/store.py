"""On-disk sample store joining H3 artifacts and JEPA caches by ``sample_id``.

Layout (every file written atomically, index only lists complete samples)::

    <root>/store.json                         store identity (codec, teacher, preprocess)
    <root>/support/encoder_contract.json      h3.158f.v1 contract (+ silence profile)
    <root>/support/h3_silence_158f.safetensors
    <root>/samples/<id>/video.safetensors     VAE target/anchor latents + cameras (stage video)
    <root>/samples/<id>/frames.safetensors    single-frame VAE latents of all 158 frames (stage video/frames)
    <root>/samples/<id>/jepa.safetensors      G teacher [32,576,1664], B context, I0@384 (stage video)
    <root>/samples/<id>/first_frame.png       I0 on the H3 canvas (Qwen input)
    <root>/samples/<id>/prompt.safetensors    Qwen L50 prompt + tags (stage prompt)
    <root>/samples/<id>/h3.safetensors        assembled h3.158f.v1 tensors (stage index)
    <root>/samples/<id>/meta.json             spatialworld_r1_state.sample.v1 sidecar
    <root>/index.jsonl                        complete samples with split / scene / digests
    <root>/quarantine.jsonl                   failures (never silently dropped)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils import atomic_write_json, file_lock

SAMPLE_SCHEMA = "spatialworld_r1_state.sample.v1"
INDEX_SCHEMA = "spatialworld_r1_state.index.v1"


@dataclass(frozen=True)
class SamplePaths:
    root: Path

    @property
    def video(self) -> Path:
        return self.root / "video.safetensors"

    @property
    def jepa(self) -> Path:
        return self.root / "jepa.safetensors"

    @property
    def frames(self) -> Path:
        return self.root / "frames.safetensors"

    @property
    def first_frame(self) -> Path:
        return self.root / "first_frame.png"

    @property
    def prompt(self) -> Path:
        return self.root / "prompt.safetensors"

    @property
    def h3(self) -> Path:
        return self.root / "h3.safetensors"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"


class SampleStore:
    def __init__(self, root: str | Path) -> None:
        if not str(root):
            raise ValueError("sample store root is empty")
        self.root = Path(root)

    def sample(self, sample_id: str) -> SamplePaths:
        if "/" in sample_id or sample_id.startswith("."):
            raise ValueError(f"unsafe sample id {sample_id!r}")
        return SamplePaths(self.root / "samples" / sample_id)

    @property
    def support(self) -> Path:
        return self.root / "support"

    @property
    def silence_path(self) -> Path:
        return self.support / "h3_silence_158f.safetensors"

    @property
    def contract_path(self) -> Path:
        return self.support / "encoder_contract.json"

    @property
    def index_path(self) -> Path:
        return self.root / "index.jsonl"

    def read_meta(self, sample_id: str) -> dict[str, Any]:
        path = self.sample(sample_id).meta
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def update_meta(self, sample_id: str, **fields: Any) -> dict[str, Any]:
        paths = self.sample(sample_id)
        with file_lock(paths.root / ".meta.lock"):
            meta = self.read_meta(sample_id)
            stages = dict(meta.get("stages", {}))
            stages.update(fields.pop("stages", {}))
            meta.update(fields)
            meta["stages"] = stages
            meta.setdefault("schema", SAMPLE_SCHEMA)
            meta["sample_id"] = sample_id
            atomic_write_json(paths.meta, meta)
        return meta

    def sample_ids(self) -> list[str]:
        base = self.root / "samples"
        if not base.is_dir():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "meta.json").is_file())

    def quarantine(self, sample_id: str, stage: str, error: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.root / ".quarantine.lock"):
            with open(self.root / "quarantine.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"sample_id": sample_id, "stage": stage, "error": error}) + "\n")

    def write_index(self, rows: Iterable[dict[str, Any]]) -> Path:
        rows = sorted(rows, key=lambda r: r["sample_id"])
        payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        tmp = self.index_path.with_suffix(".jsonl.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.index_path)
        return self.index_path

    def read_index(self, path: str | Path | None = None) -> list[dict[str, Any]]:
        source = Path(path) if path else self.index_path
        if not source.is_absolute():
            source = self.root / source
        if not source.is_file():
            raise FileNotFoundError(f"sample index missing: {source}")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [r["sample_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate sample ids in {source}")
        return rows


def scene_split(scene_id: str, val_fraction: float, seed: int) -> str:
    """Deterministic scene-level split (clips of one scene never straddle splits)."""

    digest = hashlib.sha256(f"{seed}:{scene_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "little") / 2**64
    return "val" if value < val_fraction else "train"
