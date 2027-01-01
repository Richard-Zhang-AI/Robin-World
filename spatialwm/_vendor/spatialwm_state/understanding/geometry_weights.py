"""Load the geometry feature encoder from a single weight file."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file


FILENAME = "geometry.safetensors"
FORMAT = "imago-geometry-v1"
BACKBONE_PREFIXES = ("backbones.0.", "backbones.1.")
ADAPTER_PREFIXES = ("adapters.0.", "adapters.1.")
FUSION_PREFIX = "fusion."
LEGACY_ORDER = ("dinov3", "da3")
LEGACY_ADAPTERS = tuple(f"experts.geometry_{name}_" for name in LEGACY_ORDER)


def geometry_file(checkpoint: Path) -> Path | None:
    """Find packaged geometry, including in exports that inherit it."""
    path = checkpoint / FILENAME
    manifest = checkpoint / "manifest.json"
    declaration = json.loads(manifest.read_text()).get("geometry") if manifest.is_file() else None
    if declaration is None:
        if path.exists():
            raise ValueError(f"Undeclared geometry weights: {path}")
        return None
    if declaration["file"] != FILENAME or not path.is_file():
        raise ValueError(f"Missing or invalid geometry weights in {checkpoint}")
    return path


def _group(reader, prefix):
    values = {name[len(prefix):]: reader.get_tensor(name) for name in reader.keys() if name.startswith(prefix)}
    if not values:
        raise ValueError(f"Geometry weight group {prefix!r} is empty")
    return values


def _check_format(reader):
    metadata = reader.metadata() or {}
    if (metadata.get("format") != FORMAT or "backbone_0_config" not in metadata
            or any(not key.startswith((*BACKBONE_PREFIXES, *ADAPTER_PREFIXES, FUSION_PREFIX))
                   for key in reader.keys())):
        raise ValueError("Unrecognized geometry weight format")
    return metadata


def attach_checkpoint_geometry(model, checkpoint: Path | None, config):
    """Attach the checkpoint's geometry encoder with support for older releases."""
    if not config["geometry_view"]:
        return
    from .geometry import DinoV3Geometry
    from .teacher import GeometryTeacher

    path = geometry_file(checkpoint) if checkpoint is not None else None
    if path is None:
        builders = {
            LEGACY_ORDER[0]: lambda: DinoV3Geometry(config["geometry_dinov3_root"], device=model.device),
            LEGACY_ORDER[1]: lambda: GeometryTeacher(config["teacher_root"], device=model.device),
        }
        encoders = [builders[name]() for name in config["geometry_encoders"]]
    else:
        if tuple(config["geometry_encoders"]) != LEGACY_ORDER:
            raise ValueError("Checkpoint geometry order does not match the packaged feature encoder")
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            metadata = _check_format(reader)
            encoders = [
                DinoV3Geometry(device=model.device, config=json.loads(metadata["backbone_0_config"]),
                               state=_group(reader, BACKBONE_PREFIXES[0])),
                GeometryTeacher(device=model.device, state=_group(reader, BACKBONE_PREFIXES[1])),
            ]
    model.attach_geometry(encoders, rank=config["geometry_rank"], alpha=config["geometry_alpha"])


def read_checkpoint_experts(expert_file: Path):
    """Reassemble the expert state dict with its historical runtime key names."""
    state = load_file(str(expert_file))
    path = geometry_file(expert_file.parent)
    if path is None:
        return state
    if any(key.startswith(("experts.geometry_", "geometry_merger.")) for key in state):
        raise ValueError("Geometry tensors also appear in the expert partition")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        _check_format(reader)
        for prefix, legacy in zip(ADAPTER_PREFIXES, LEGACY_ADAPTERS):
            state.update({legacy + name: value for name, value in _group(reader, prefix).items()})
        state.update({"geometry_merger." + name: value for name, value in _group(reader, FUSION_PREFIX).items()})
    return state


def load_checkpoint_experts(model, expert_file: Path):
    state = read_checkpoint_experts(expert_file)
    if geometry_file(expert_file.parent) is not None:
        model.experts.load_state_dict(state, strict=True)
    else:
        model.load_experts(state)
