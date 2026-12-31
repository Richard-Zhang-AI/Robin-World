"""Locked access to the two upstream source trees (SpatialWorld-R1 and V-JEPA 2).

Both trees are used unmodified. SpatialWorld-R1 is an ordinary package (``spatialworld_r1_wm``);
V-JEPA 2 ships namespace packages called ``src`` and ``app``, so its import is
guarded: the resolved modules must live inside the configured checkout.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

_VENDOR_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPATIALWORLD_R1_WM_SRC = str(_VENDOR_ROOT)
DEFAULT_VJEPA2_ROOT = str(_VENDOR_ROOT / "vjepa2")


def spatialworld_r1_wm_src() -> Path:
    return Path(os.environ.get("SPATIALWORLD_R1_WM_SRC", DEFAULT_SPATIALWORLD_R1_WM_SRC)).resolve()


def vjepa2_root() -> Path:
    return Path(os.environ.get("VJEPA2_ROOT", DEFAULT_VJEPA2_ROOT)).resolve()


def ensure_spatialworld_r1_wm() -> None:
    """Make ``import spatialworld_r1_wm`` resolve to the configured SpatialWorld-R1 checkout."""

    root = spatialworld_r1_wm_src()
    if not (root / "spatialworld_r1_wm" / "__init__.py").is_file():
        raise RuntimeError(f"SpatialWorld-R1 source tree not found at {root} (set SPATIALWORLD_R1_WM_SRC)")
    loaded = sys.modules.get("spatialworld_r1_wm")
    if loaded is not None:
        origin = Path(getattr(loaded, "__file__", "") or "").resolve()
        if root not in origin.parents:
            raise RuntimeError(f"spatialworld_r1_wm already imported from {origin}, expected under {root}")
        return
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import spatialworld_r1_wm  # noqa: F401


def ensure_vjepa2() -> None:
    """Make V-JEPA 2's ``src.*``/``app.*`` namespace packages importable."""

    root = vjepa2_root()
    if not (root / "app" / "vjepa_2_1" / "models" / "predictor.py").is_file():
        raise RuntimeError(f"V-JEPA 2 checkout not found at {root} (set VJEPA2_ROOT)")
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    for name in ("src", "app"):
        module = sys.modules.get(name)
        if module is None:
            continue
        portions = [Path(p).resolve() for p in getattr(module, "__path__", [])]
        if (root / name) not in portions:
            raise RuntimeError(
                f"module {name!r} is already bound to {portions}; V-JEPA 2 requires {root / name}"
            )


def import_vjepa21() -> tuple[Any, Any]:
    """Return ``(vision_transformer, predictor)`` modules of V-JEPA 2.1."""

    ensure_vjepa2()
    vit = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
    predictor = importlib.import_module("app.vjepa_2_1.models.predictor")
    root = vjepa2_root()
    for module in (vit, predictor, importlib.import_module("src.masks.utils")):
        origin = Path(module.__file__).resolve()
        if root not in origin.parents:
            raise RuntimeError(f"{module.__name__} resolved outside {root}: {origin}")
    return vit, predictor


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def source_identity(root: Path) -> dict[str, Any]:
    """Commit, dirty-diff digest and remote of one source tree."""

    top = _git(root, "rev-parse", "--show-toplevel")
    if not top:
        return {"path": str(root), "commit": None, "dirty_diff_sha256": None}
    diff = _git(Path(top), "diff", "HEAD")
    return {
        "path": str(root),
        "toplevel": top,
        "commit": _git(Path(top), "rev-parse", "HEAD") or None,
        "remote": _git(Path(top), "config", "--get", "remote.origin.url") or None,
        "dirty_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }


def upstream_lock() -> dict[str, Any]:
    return {
        "spatialworld_r1_wm": source_identity(spatialworld_r1_wm_src()),
        "vjepa2": source_identity(vjepa2_root()),
        "spatialworld_r1_state": source_identity(_REPO_ROOT),
    }
