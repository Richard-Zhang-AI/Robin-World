"""Canonical paths, checksums, and dual-environment contracts for SpatialWorld-R1."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from contextlib import contextmanager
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
    elif "SPATIALWORLD_R1_RELEASE_ROOT" in os.environ:
        rel_root = Path(os.environ["SPATIALWORLD_R1_RELEASE_ROOT"])
    else:
        pkg_parent = REPO_ROOT.parent
        if (pkg_parent / "geometry/dense_e2e_640.safetensors").is_file() or (pkg_parent / "backbone").is_dir():
            rel_root = pkg_parent
        elif (REPO_ROOT / "weights").is_dir():
            rel_root = REPO_ROOT / "weights"
        else:
            rel_root = REPO_ROOT

    d_root = Path(data_root) if data_root is not None else (
        Path(os.environ["SPATIALWORLD_R1_DATA_ROOT"]) if "SPATIALWORLD_R1_DATA_ROOT" in os.environ else None
    )

    rel_backbone = rel_root / "backbone/H3-33B"
    shm_env = Path(os.environ["SPATIALWORLD_R1_SHM_BACKBONE_DIR"]) if "SPATIALWORLD_R1_SHM_BACKBONE_DIR" in os.environ else None
    backbone_dir = (
        shm_env
        if (shm_env is not None and (shm_env / "transformer/config.json").is_file())
        else rel_backbone
    )

    h3_text_root = (
        Path(os.environ["SPATIALWORLD_R1_H3_TEXT_ROOT"])
        if "SPATIALWORLD_R1_H3_TEXT_ROOT" in os.environ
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
    und_loader = und_loader_rel if und_loader_rel.is_file() else (REPO_ROOT / "spatialworld_r1/understanding_loader.py")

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
    backbone_root: str | Path | None = None,
) -> None:
    """Attach bundled clean vendor modules to sys.path without mutating system site-packages."""
    os.environ.setdefault("H3_USE_LEGACY_STAGE0P5", "0")
    os.environ.setdefault("H3_STREAM_KV_ON_GPU", "1")
    os.environ.setdefault("H3_DENSE_ATTN_BACKEND", "_native_cudnn")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("SPATIALWORLD_R1_WM_SRC", str(VENDOR_DIR))

    candidates: list[str] = [
        str(VENDOR_DIR),
        str(VENDOR_DIR / "cogt"),
        str(VENDOR_DIR / "vjepa2"),
    ]
    if backbone_root is not None:
        candidates.insert(0, str(backbone_root))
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


UNDERSTANDING_PART_SHA256 = (
    "474e094f67f29f2a60c211f31d3fb99e2edbd371023c134baece899c06014990",
    "a6afc30a01b138937d4c05cf62e6d3654077077350528e801939b94d3d3ae206",
    "d22ac83b18a794f7e8bcc865e6938c9a40f6eb4dbf3884fe47cd499c2e79436c",
    "4aeee001649eb82217027a3437b12259a17d717f101817adf4254404416ecc62",
)


@contextmanager
def _checkpoint_lock(lock_path: Path):
    """Exclusive inter-process lock; the OS releases it if the process exits."""
    with lock_path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            import time

            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.5)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _signature(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}:{st.st_ino}"


def _record_verified(marker: Path, target: Path) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".verified.tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(f"{EXPECTED_SHA256['understanding']} {_signature(target)}\n")
        os.replace(name, marker)
    finally:
        Path(name).unlink(missing_ok=True)


def ensure_understanding_checkpoint(pt_path: str | Path) -> Path:
    """Return a verified understanding checkpoint, reassembling split Hub files if needed."""
    target = Path(pt_path)
    official = target.name == "imago_understanding_final_merged.pt"
    marker = target.with_name(f".{target.name}.verified")
    lock_path = target.with_name(f".{target.name}.lock")

    if target.is_file():
        if not official:
            return target
        try:
            if marker.read_text() == f"{EXPECTED_SHA256['understanding']} {_signature(target)}\n":
                return target
        except FileNotFoundError:
            pass
        # A read-only release can still be verified without creating a lock file.
        if not os.access(target.parent, os.W_OK):
            actual = sha256_file(target)
            if actual != EXPECTED_SHA256["understanding"]:
                raise ValueError(
                    f"Checksum mismatch for {target}: expected {EXPECTED_SHA256['understanding']}, got {actual}."
                )
            return target
    elif not target.parent.is_dir():
        raise FileNotFoundError(f"Missing understanding checkpoint {target}.")

    with _checkpoint_lock(lock_path):
        if target.is_file():
            if official:
                expected_marker = f"{EXPECTED_SHA256['understanding']} {_signature(target)}\n"
                if not marker.is_file() or marker.read_text() != expected_marker:
                    print(f"[SpatialWorld-R1] Verifying {target} ...", flush=True)
                    actual = sha256_file(target)
                    if actual != EXPECTED_SHA256["understanding"]:
                        raise ValueError(
                            f"Checksum mismatch for {target}: expected {EXPECTED_SHA256['understanding']}, "
                            f"got {actual}. Remove this assembled file and retry to rebuild it from the split parts."
                        )
                    _record_verified(marker, target)
            return target

        prefix = f"{target.name}.part"
        parts = sorted(p for p in target.parent.iterdir() if p.name.startswith(prefix))
        if not parts:
            raise FileNotFoundError(
                f"Missing understanding checkpoint {target} (and no {target.name}.part* chunks found)."
            )
        if official:
            expected_names = [f"{prefix}{i:02d}" for i in range(len(UNDERSTANDING_PART_SHA256))]
        else:
            count = len(parts)
            expected_names = [f"{prefix}{i:02d}" for i in range(count)]
        actual_names = [p.name for p in parts]
        missing = [name for name in expected_names if not (target.parent / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Incomplete understanding checkpoint {target}; missing parts: {', '.join(missing)}."
            )
        if actual_names != expected_names or any(re.fullmatch(re.escape(prefix) + r"\d{2}", n) is None for n in actual_names):
            raise ValueError(
                f"Unexpected checkpoint parts for {target}: {actual_names}; expected {expected_names}."
            )

        print(f"[SpatialWorld-R1] Reassembling {len(parts)} chunks into {target} ...", flush=True)
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".assembling", dir=target.parent)
        tmp_path = Path(name)
        try:
            full_hash = hashlib.sha256()
            with os.fdopen(fd, "wb") as out_f:
                for i, part in enumerate(parts):
                    part_hash = hashlib.sha256()
                    with part.open("rb") as in_f:
                        for buf in iter(lambda: in_f.read(32 << 20), b""):
                            out_f.write(buf)
                            full_hash.update(buf)
                            part_hash.update(buf)
                    if official and part_hash.hexdigest() != UNDERSTANDING_PART_SHA256[i]:
                        raise ValueError(
                            f"Checksum mismatch for {part}: expected {UNDERSTANDING_PART_SHA256[i]}, "
                            f"got {part_hash.hexdigest()}. Download this part again."
                        )
                if official and full_hash.hexdigest() != EXPECTED_SHA256["understanding"]:
                    raise ValueError(
                        f"Checksum mismatch for assembled {target}: expected {EXPECTED_SHA256['understanding']}, "
                        f"got {full_hash.hexdigest()}."
                    )
                out_f.flush()
                os.fsync(out_f.fileno())
            # mkstemp creates a private file; use the permissions of the downloaded parts.
            os.chmod(tmp_path, parts[0].stat().st_mode & 0o666)
            tmp_path.replace(target)
            if official:
                _record_verified(marker, target)
        finally:
            tmp_path.unlink(missing_ok=True)
    return target
