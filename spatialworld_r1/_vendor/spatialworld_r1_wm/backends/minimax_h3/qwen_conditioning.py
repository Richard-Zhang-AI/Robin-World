"""Single-weight Qwen3-VL + understanding LoRA contract shared across understanding, geometry, and generation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from spatialworld_r1_wm.errors import DataContractError

# Canonical unified single-weight Qwen releases (default: cogt_final_20261115).
RELEASES = {
    "cogt_final_20261115": {
        "qwen_prompt_protocol": "imago_understanding_qwen_layer50_v2",
        "qwen_hidden_state": "50",
        "qwen_experts_sha256": "72a6a1f45eced1f04898c0c55e3ce7a38916300e146a0983f1a65fcdbc94e2b1",
        "qwen_state_sha256": "5ae376f4823ec8cab3f0e0306d535da4ff7de410ed3cb83f1eba3461ceebf5a9",
        "step": 800,
    },
    "h3_hexagon_v2": {
        "qwen_prompt_protocol": "imago_understanding_qwen_layer50_v1",
        "qwen_hidden_state": "50",
        "qwen_experts_sha256": "3b5ad4562feb63b440ebd38be43e08f1f6d5eac58568a69c8885fee3fd9026cb",
        "qwen_state_sha256": "8bdc1a140e6153f208a5a2eed8012bae8a84f9d730c9992ff835efe2798ab76c",
        "step": 4000,
    },
}

DEFAULT_RELEASE_NAME = "cogt_final_20261115"
UNIFIED = {
    k: v for k, v in RELEASES[DEFAULT_RELEASE_NAME].items() if k != "step"
}
FORENSIC = {"qwen_prompt_protocol": "frozen_base_qwen_forensics_v1", "qwen_hidden_state": "50"}


def forensics() -> bool:
    value = os.environ.get("H3_FROZEN_QWEN_FORENSICS", "0")
    if value not in {"0", "1"}:
        raise DataContractError("H3_FROZEN_QWEN_FORENSICS must be 0 or 1")
    return value == "1"


def identity(spec: dict[str, str] | None = None) -> dict[str, str]:
    if forensics():
        return dict(FORENSIC)
    return dict(spec if spec is not None else UNIFIED)


def validate_identity(metadata, *, sample="H3 prompt", strict: bool = False):
    if not isinstance(metadata, dict):
        raise DataContractError(f"{sample}: Qwen prompt cache metadata must be a JSON object")
    if forensics() and not metadata.get("qwen_prompt_protocol"):
        return
    proto = metadata.get("qwen_prompt_protocol")
    if not proto:
        if strict:
            raise DataContractError(f"{sample}: missing qwen_prompt_protocol in prompt metadata")
        return
    valid_specs = [
        {k: v for k, v in spec.items() if k != "step"}
        for spec in RELEASES.values()
    ]
    if forensics():
        valid_specs.append(FORENSIC)
    if not any(all(metadata.get(key) == value for key, value in spec.items()) for spec in valid_specs):
        raise DataContractError(f"{sample}: Qwen prompt cache is stale or from another route; regenerate the prompt cache")


def artifact_metadata(raw: bytes) -> dict:
    if len(raw) < 8:
        raise DataContractError("H3 prompt tensor artifact is truncated")
    header_size = int.from_bytes(raw[:8], "little")
    if not 0 < header_size <= 100_000_000 or header_size > len(raw) - 8:
        raise DataContractError("H3 prompt tensor artifact header is invalid")
    try:
        metadata = json.loads(raw[8:8 + header_size]).get("__metadata__", {})
        if not isinstance(metadata, dict):
            raise ValueError("safetensors metadata is not a JSON object")
        return metadata
    except (UnicodeDecodeError, ValueError, AttributeError) as exc:
        raise DataContractError("H3 prompt tensor artifact metadata is invalid") from exc


def digest(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def checkpoint_path(path=None) -> Path:
    selected = path or os.environ.get("H3_UNIFIED_QWEN_CHECKPOINT")
    if selected is None:
        candidates = (
            "runs/spatial_qa_20261113/cogt_final_20261115",
            "releases/imago_v1_unified",
            "releases/h3_hexagon_v2",
        )
        for parent in Path(__file__).resolve().parents:
            for rel in candidates:
                cand = parent / rel
                if (cand / "state.json").is_file() and (cand / "experts.safetensors").is_file():
                    selected = cand
                    break
            if selected is not None:
                break
    if selected is None:
        raise DataContractError("Set H3_UNIFIED_QWEN_CHECKPOINT to a verified unified Qwen release directory")
    return Path(selected).resolve(strict=True)


def verified_checkpoint(path=None) -> tuple[Path, dict, dict[str, str]]:
    checkpoint = checkpoint_path(path)
    state = checkpoint / "state.json"
    experts = checkpoint / "experts.safetensors"
    if not state.is_file() or not experts.is_file():
        raise DataContractError(f"Unified Qwen checkpoint is missing state.json or experts.safetensors: {checkpoint}")
    state_sha = hashlib.sha256(state.read_bytes()).hexdigest()
    experts_sha = digest(experts)
    matched = None
    for spec in RELEASES.values():
        if state_sha == spec["qwen_state_sha256"] and experts_sha == spec["qwen_experts_sha256"]:
            matched = spec
            break
    if matched is None:
        raise DataContractError(f"Unverified unified Qwen checkpoint (checksum mismatch): {checkpoint}")
    data = json.loads(state.read_text())
    if data["step"] != matched["step"] or data["config"]["generation_layer"] != 50:
        raise DataContractError(f"Expected verified Qwen layer-50 release at step {matched['step']}: {checkpoint}")
    ident = {k: v for k, v in matched.items() if k != "step"}
    return experts, data["config"], ident
