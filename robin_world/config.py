"""Canonical paths, checksums, and dual-environment contracts for Robin-World."""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
REPO_ROOT = Path(__file__).resolve().parent.parent

ADAPTER_SLOTS = ("dense_e2e_640", "dense_flow20_video")

EXPECTED_SHA256 = {
    "dense_e2e_640": "c7279dc8be5a0c8bea2fa30b32e5327328ad1d71677999ef6be790789ce74c0f",
    "dense_flow20_video": "6ec92aa8c28799bfb8eca9fffbfd8515cd995f6ff1d13a3d6e3d31332872bfcd",
    "understanding": "dc0613b7bc9a816c989ba97b3f45ff1f4225825062ff9a20941ad38d1891c4e5",
    "predictor": "d5fee836b6ecaeaf5197fc2d8b86e6d3e24d0a0ea66242026ae95eaaf8a6cbb6",
    "bridges": "71a43ca5b6001efea030329c30c59c5f1225cb4dfa805520259a1a5112690d3a",
    "pc_bridge": "548f018572db8a2f477462b13be97480de53a8af658bc12f545ebe65bde07f6c",
}

EXPECTED_GEOMETRY_TENSORS = 605
EXPECTED_GEOMETRY_PARAMS = 333_311_744


@dataclass(frozen=True)
class ReleasePaths:
    release_root: Path
    repo_root: Path
    data_root: Path | None
    backbone_dir: Path
    vae_dir: Path
    understanding_pt: Path
    understanding_loader: Path
    dense_e2e_640: Path
    dense_flow20_video: Path
    world_dir: Path
    world_config: Path
    predictor_pt: Path
    bridges_pt: Path
    pc_bridge_pt: Path
    vjepa_pt: Path
    silence_path: Path
    h3_text_root: Path

    def geometry_slot_path(self, slot: str) -> Path:
        if slot == "dense_e2e_640":
            return self.dense_e2e_640
        if slot == "dense_flow20_video":
            return self.dense_flow20_video
        raise ValueError(f"Unknown geometry adapter slot {slot!r}; expected one of {ADAPTER_SLOTS}")


def _first_existing(candidates: list[Path | None], fallback: Path) -> Path:
    for c in candidates:
        if c is not None and c.exists():
            return c
    return fallback


def resolve_release_paths(
    release_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> ReleasePaths:
    """Resolve weights, configs, and optional benchmark data directories portably."""
    if release_root is not None:
        rel_root = Path(release_root)
    elif "ROBIN_RELEASE_ROOT" in os.environ:
        rel_root = Path(os.environ["ROBIN_RELEASE_ROOT"])
    else:
        pkg_parent = REPO_ROOT.parent
        if (pkg_parent / "geometry/dense_e2e_640.safetensors").is_file() or (pkg_parent / "backbone").is_dir():
            rel_root = pkg_parent
        elif (REPO_ROOT / "weights").is_dir():
            rel_root = REPO_ROOT / "weights"
        else:
            rel_root = REPO_ROOT

    d_root = Path(data_root) if data_root is not None else (
        Path(os.environ["ROBIN_DATA_ROOT"]) if "ROBIN_DATA_ROOT" in os.environ else None
    )

    rel_backbone = rel_root / "backbone/SolarWM-h3-33B-stage2-memory-merged"
    shm_env = Path(os.environ["ROBIN_SHM_BACKBONE_DIR"]) if "ROBIN_SHM_BACKBONE_DIR" in os.environ else None
    backbone_dir = (
        shm_env
        if (shm_env is not None and (shm_env / "transformer/config.json").is_file())
        else rel_backbone
    )

    h3_text_root = (
        Path(os.environ["ROBIN_H3_TEXT_ROOT"])
        if "ROBIN_H3_TEXT_ROOT" in os.environ
        else (rel_backbone if (rel_backbone / "text_encoder/config.json").is_file() else rel_backbone)
    )
    vae_dir = _first_existing(
        [
            rel_backbone if (rel_backbone / "vae/config.json").is_file() else None,
            rel_root / "backbone/vae",
        ],
        rel_backbone,
    )
    silence_path = rel_root / "backbone/support/h3_silence_153_158_170.safetensors"
    world_dir = rel_root / "world"
    world_config = REPO_ROOT / "configs/world/p30s_edit_unified_imago.yaml"

    und_loader_rel = rel_root / "understanding/loader.py"
    und_loader = und_loader_rel if und_loader_rel.is_file() else (REPO_ROOT / "robin_world/understanding_loader.py")

    return ReleasePaths(
        release_root=rel_root,
        repo_root=REPO_ROOT,
        data_root=d_root,
        backbone_dir=backbone_dir,
        vae_dir=vae_dir,
        understanding_pt=rel_root / "understanding/imago_understanding_final_merged.pt",
        understanding_loader=und_loader,
        dense_e2e_640=rel_root / "geometry/dense_e2e_640.safetensors",
        dense_flow20_video=rel_root / "geometry/dense_flow20_video.safetensors",
        world_dir=world_dir,
        world_config=world_config,
        predictor_pt=world_dir / "predictor.pt",
        bridges_pt=world_dir / "bridges.pt",
        pc_bridge_pt=world_dir / "pc_bridge.pt",
        vjepa_pt=world_dir / "vjepa2_1_vitb_dist_vitG_384.pt",
        silence_path=silence_path,
        h3_text_root=h3_text_root,
    )


def ensure_runtime_paths(
    extra_roots: list[str | Path] | None = None,
    *,
    solar_root: str | Path | None = None,
) -> None:
    """Attach bundled clean vendor modules to sys.path without mutating system site-packages."""
    os.environ.setdefault("H3_USE_LEGACY_STAGE0P5", "0")
    os.environ.setdefault("H3_STREAM_KV_ON_GPU", "1")
    os.environ.setdefault("H3_DENSE_ATTN_BACKEND", "_native_cudnn")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("SOLARWM_SRC", str(VENDOR_DIR))

    candidates: list[str] = [
        str(VENDOR_DIR),
        str(VENDOR_DIR / "cogt"),
        str(VENDOR_DIR / "vjepa2"),
    ]
    if solar_root is not None:
        candidates.insert(0, str(solar_root))
    if extra_roots:
        for p in extra_roots:
            candidates.insert(0, str(p))
    for p in reversed(candidates):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.resolve().open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_understanding_checkpoint(pt_path: str | Path) -> Path:
    """Return ``pt_path``; if missing, reassemble from ``.part*`` chunks (for >50GB Hub split)."""
    target = Path(pt_path)
    if target.is_file():
        return target
    parts = sorted(target.parent.glob(f"{target.name}.part*"))
    if not parts:
        raise FileNotFoundError(
            f"Missing understanding checkpoint {target} (and no {target.name}.part* chunks found)."
        )
    tmp_path = target.with_name(f".{target.name}.assembling")
    print(f"[Robin-World] Reassembling {len(parts)} chunks into {target} ...", flush=True)
    with tmp_path.open("wb") as out_f:
        for part in parts:
            with part.open("rb") as in_f:
                while True:
                    buf = in_f.read(32 << 20)
                    if not buf:
                        break
                    out_f.write(buf)
    tmp_path.replace(target)
    return target
