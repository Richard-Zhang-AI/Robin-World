"""Offline-safe construction and strict loading of V-JEPA 2.1 modules.

Models are built with the exact hub constructor arguments
(``src/hub/backbones.py::_make_vjepa2_1_model``) and loaded from local,
checksummed files; nothing is downloaded at build time.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..contracts import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    JEPA_B_DIM,
    JEPA_IMG,
    JEPA_PLANES,
    JEPA_PRED_DIM,
    JEPA_SAMPLED_FRAMES,
    JEPA_TOKENS_PER_PLANE,
    STATE_DIM,
    STATE_NORM_EPS,
)
from ..upstream import import_vjepa21

_ENCODER_KWARGS = dict(
    patch_size=16,
    img_size=(JEPA_IMG, JEPA_IMG),
    num_frames=JEPA_SAMPLED_FRAMES,
    tubelet_size=2,
    use_sdpa=True,
    use_SiLU=False,
    wide_SiLU=True,
    uniform_power=False,
    use_rope=True,
    img_temporal_dim_size=1,
    interpolate_rope=True,
)

_ALLOWED_PREFIXES = ("module.", "backbone.")


def clean_checkpoint_keys(state: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Strip only *leading* ``module.``/``backbone.`` prefixes and report counts."""

    cleaned: dict[str, Any] = {}
    stripped = {p: 0 for p in _ALLOWED_PREFIXES}
    for key, value in state.items():
        new = key
        changed = True
        while changed:
            changed = False
            for prefix in _ALLOWED_PREFIXES:
                if new.startswith(prefix):
                    new = new[len(prefix):]
                    stripped[prefix] += 1
                    changed = True
        if new in cleaned:
            raise RuntimeError(f"checkpoint key collision after prefix stripping: {key!r} -> {new!r}")
        cleaned[new] = value
    return cleaned, stripped


def _strict_load(module: torch.nn.Module, state: Mapping[str, Any], label: str) -> dict[str, Any]:
    cleaned, stripped = clean_checkpoint_keys(state)
    result = module.load_state_dict(cleaned, strict=True)
    if result.missing_keys or result.unexpected_keys:  # pragma: no cover - strict raises first
        raise RuntimeError(f"{label} did not strict-load: {result}")
    return {"label": label, "tensors": len(cleaned), "stripped_prefixes": stripped}


def _load_checkpoint(path: str) -> Mapping[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"V-JEPA checkpoint missing: {source}")
    # Sequential reads are fast on network/FUSE storage; mmap page faults are not.
    use_mmap = os.environ.get("JEPA_TORCH_LOAD_MMAP", "0") == "1"
    return torch.load(str(source), map_location="cpu", mmap=use_mmap, weights_only=True)


def build_b_encoder() -> torch.nn.Module:
    vit, _ = import_vjepa21()
    return vit.vit_base(**_ENCODER_KWARGS)


def build_g_teacher() -> torch.nn.Module:
    vit, _ = import_vjepa21()
    return vit.vit_gigantic_xformers(**_ENCODER_KWARGS)


def build_b_predictor() -> torch.nn.Module:
    _, pred = import_vjepa21()
    return pred.vit_predictor(
        img_size=(JEPA_IMG, JEPA_IMG),
        patch_size=16,
        use_mask_tokens=True,
        embed_dim=JEPA_B_DIM,
        predictor_embed_dim=JEPA_PRED_DIM,
        teacher_embed_dim=STATE_DIM,
        num_frames=JEPA_SAMPLED_FRAMES,
        tubelet_size=2,
        depth=12,
        num_heads=12,
        num_mask_tokens=8,
        use_rope=True,
        uniform_power=False,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
        n_output_distillation=1,
        return_all_tokens=True,
        img_temporal_dim_size=1,
    )


def load_b_models(
    checkpoint: str, *, load_predictor_weights: bool = True
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    """ViT-B/16-384 (distilled from G) encoder (key ``ema_encoder``) and predictor."""

    state = _load_checkpoint(checkpoint)
    for key in ("ema_encoder", "predictor"):
        if key not in state:
            raise RuntimeError(f"{checkpoint} lacks {key!r}; keys={sorted(state)}")
    encoder = build_b_encoder()
    receipt = {"checkpoint": str(checkpoint), "encoder": _strict_load(encoder, state["ema_encoder"], "B encoder")}
    predictor = build_b_predictor()
    if load_predictor_weights:
        receipt["predictor"] = _strict_load(predictor, state["predictor"], "B predictor")
    else:
        receipt["predictor"] = {"label": "B predictor", "init": "random"}
    if predictor.predictor_proj.out_features != STATE_DIM or predictor.predictor_embed.in_features != JEPA_B_DIM:
        raise RuntimeError("B predictor head does not map 768 -> 1664")
    encoder.eval().requires_grad_(False)
    return encoder, predictor, receipt


def load_g_teacher(checkpoint: str, key: str = "target_encoder") -> tuple[torch.nn.Module, dict[str, Any]]:
    state = _load_checkpoint(checkpoint)
    if key not in state:
        raise RuntimeError(f"{checkpoint} lacks {key!r}; keys={sorted(state)}")
    teacher = build_g_teacher()
    receipt = {"checkpoint": str(checkpoint), "teacher": _strict_load(teacher, state[key], f"G {key}")}
    if teacher.embed_dim != STATE_DIM:
        raise RuntimeError("G teacher embed dim is not 1664")
    teacher.eval().requires_grad_(False)
    return teacher, receipt


# ----------------------------------------------------------------------------- preprocessing


def to_jepa_pixels(frames_uint8: torch.Tensor) -> torch.Tensor:
    """``[T,H,W,3]`` uint8 → ``[3,T,384,384]`` ImageNet-normalised float (full-FoV resize).

    The anisotropic resize keeps the complete field of view of the H3 canvas;
    normalised intrinsics are unchanged by it (``full_fov_resize_v1``).
    """

    if frames_uint8.dtype != torch.uint8 or frames_uint8.ndim != 4 or frames_uint8.shape[-1] != 3:
        raise ValueError("frames must be uint8 [T,H,W,3]")
    x = frames_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(JEPA_IMG, JEPA_IMG), mode="bicubic", antialias=True, align_corners=False)
    x = x.clamp_(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).permute(1, 0, 2, 3).contiguous()


def resize_uint8_384(frame_uint8: torch.Tensor) -> torch.Tensor:
    """``[H,W,3]`` uint8 → ``[3,384,384]`` uint8 (cached first-frame image)."""

    x = frame_uint8.permute(2, 0, 1)[None].float().div_(255.0)
    x = F.interpolate(x, size=(JEPA_IMG, JEPA_IMG), mode="bicubic", antialias=True, align_corners=False)
    return x.clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)[0]


def normalize_uint8_384(image_uint8: torch.Tensor) -> torch.Tensor:
    """``[B,3,384,384]`` uint8 → ImageNet-normalised float."""

    x = image_uint8.float().div(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def first_frame_clip(image: torch.Tensor, mode: str) -> torch.Tensor:
    """``[B,3,384,384]`` normalised → encoder input (tubelet duplicate or image path)."""

    if image.ndim != 4:
        raise ValueError("first-frame image must be [B,3,384,384]")
    if mode == "video_dup":
        return image[:, :, None].repeat(1, 1, 2, 1, 1)
    if mode == "image":
        return image[:, :, None]
    raise ValueError(f"unknown context mode {mode!r}")


@torch.inference_mode()
def encode_context(encoder: torch.nn.Module, image: torch.Tensor, mode: str) -> torch.Tensor:
    """Frozen first-frame features ``[B,576,768]`` (final normalised layer)."""

    out = encoder(first_frame_clip(image, mode))
    if tuple(out.shape[1:]) != (JEPA_TOKENS_PER_PLANE, JEPA_B_DIM):
        raise RuntimeError(f"B encoder returned {tuple(out.shape)}")
    return out


@torch.inference_mode()
def encode_teacher(
    teacher: torch.nn.Module, clip: torch.Tensor, first_image: torch.Tensor, mode: str
) -> torch.Tensor:
    """Teacher targets ``[B,32,576,1664]``; plane 0 is an independent encoding of I0."""

    if tuple(clip.shape[1:]) != (3, JEPA_SAMPLED_FRAMES, JEPA_IMG, JEPA_IMG):
        raise ValueError(f"teacher clip must be [B,3,64,384,384], got {tuple(clip.shape)}")
    video = teacher(clip)
    if tuple(video.shape[1:]) != (JEPA_PLANES * JEPA_TOKENS_PER_PLANE, STATE_DIM):
        raise RuntimeError(f"G teacher returned {tuple(video.shape)}")
    video = video.view(clip.shape[0], JEPA_PLANES, JEPA_TOKENS_PER_PLANE, STATE_DIM)
    first = teacher(first_frame_clip(first_image, mode))
    if tuple(first.shape[1:]) != (JEPA_TOKENS_PER_PLANE, STATE_DIM):
        raise RuntimeError(f"G teacher first-frame output {tuple(first.shape)}")
    return torch.cat((first[:, None], video[:, 1:]), dim=1)


def state_layer_norm(values: torch.Tensor) -> torch.Tensor:
    """Parameter-free LayerNorm over the 1664 state channels, computed in FP32."""

    return F.layer_norm(values.float(), (values.shape[-1],), eps=STATE_NORM_EPS)
