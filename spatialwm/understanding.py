"""Dual-environment Understanding Branch loaders for SpatialWM.

Environment isolation rule (strictly enforced):
1. Layer-50 conditioning prefix extraction (for both 4-step video generation and dense geometry)
   MUST run under `transformers==5.12.1` with `with experts_disabled():` (see `load_qwen_for_generation`).
   Running under `transformers==4.57.5` introduces 14k-22k numerical drift in Layer-50 hidden states.
2. CoGT vFoV / camera prediction & spatial QA MUST run under `transformers==4.57.5` via
   `releases/understanding_final_20261203/loader.py::load_merged_understanding`.
"""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .config import ReleasePaths, ensure_runtime_paths, ensure_understanding_checkpoint, resolve_release_paths


def assert_transformers_version(expected_prefix: str, context: str) -> str:
    import transformers

    ver = str(getattr(transformers, "__version__", "unknown"))
    if not ver.startswith(expected_prefix):
        raise RuntimeError(
            f"[{context}] Expected transformers=={expected_prefix}*, got {ver!r}. "
            "Check the dual-environment isolation contract in README.md."
        )
    return ver


def load_qwen_for_generation(
    *,
    device: str | torch.device = "cuda:0",
    h3_text_root: str | Path | None = None,
    paths: ReleasePaths | None = None,
    strict_tf_version: bool = True,
) -> Any:
    """Load Qwen3-VL + routed experts (0..49 + vision) under transformers==5.12.1 for Layer-50 conditioning."""
    if strict_tf_version:
        assert_transformers_version("5.12.", "load_qwen_for_generation")
    rel = paths or resolve_release_paths()
    ensure_runtime_paths()

    from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding
    from spatialwm_state.understanding.experts import EXPERT_TARGETS, _target_linears, _vision_linears
    from spatialwm_state.understanding.model import H3Understanding

    h3_dir = Path(h3_text_root) if h3_text_root is not None else rel.h3_text_root
    und_pt = ensure_understanding_checkpoint(rel.understanding_pt)
    pkg = torch.load(str(und_pt), map_location="cpu", weights_only=False, mmap=True)
    cfg = pkg["config"]

    qwen_cfg = Qwen3VLConfig.from_pretrained(str(h3_dir / "text_encoder"))
    with torch.device("meta"):
        te = Qwen3VLForConditionalGeneration(qwen_cfg)
    # Assign the mapped tensors directly. An empty CPU model would allocate
    # another full copy before the strict state-dict assignment.
    te = te.to(torch.bfloat16)
    te.load_state_dict(pkg["text_encoder"], strict=True, assign=True)
    te.model.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(config=qwen_cfg.text_config)
    vis_head_dim = qwen_cfg.vision_config.hidden_size // qwen_cfg.vision_config.num_heads
    te.model.visual.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(vis_head_dim // 2)
    te = te.to(device).eval().requires_grad_(False)

    tok = Qwen2TokenizerFast.from_pretrained(str(h3_dir / "tokenizer"))
    proc = Qwen3VLProcessor.from_pretrained(str(h3_dir / "processor"))
    model = H3Understanding(
        te,
        tok,
        proc,
        rank=cfg["expert_rank"],
        alpha=cfg["expert_alpha"],
        generation_layer=cfg["generation_layer"],
        free_top_layers=cfg["free_top_layers"],
        understanding_view=cfg["understanding_view"],
        checkpointing=False,
    )
    to_drop = [
        n
        for n in list(model.experts.experts.keys())
        if not n.startswith("vision_") and int(n.split("_")[0]) >= int(cfg["generation_layer"])
    ]
    model.experts.detach()
    for k in to_drop:
        del model.experts.experts[k]
    for index in range(int(cfg["generation_layer"])):
        for lname, linear in _target_linears(model.language_model.layers[index], EXPERT_TARGETS):
            model.experts._handles.append(
                linear.register_forward_hook(model.experts.experts[f"{index}_{lname}"].hook)
            )
    for vname, linear in _vision_linears(model.text_encoder.model.visual):
        model.experts._handles.append(linear.register_forward_hook(model.experts.experts[vname].hook))

    routed_sd = {k.removeprefix("experts."): v.to(device) for k, v in pkg["routed_experts"].items()}
    model.experts.experts.load_state_dict(routed_sd, strict=True)
    model._generation_qwen_identity = dict(pkg.get("generation_qwen_identity", {}))
    model.eval().requires_grad_(False)
    del pkg
    gc.collect()
    return model


@torch.no_grad()
def encode_layer50_prefix(qwen: Any, image: Image.Image, caption: str = "") -> tuple[torch.Tensor, torch.Tensor]:
    """Extract Layer-50 conditioning prefix `(hidden, tags)` with routed experts disabled (Dense Geometry & Discrete Queries)."""
    from spatialwm_state.understanding.experts import experts_disabled

    rgb = image.convert("RGB")
    if not caption:
        pix, grid = qwen.vision_inputs([rgb])
        with experts_disabled():
            hidden = qwen.encode_prefix(pix, grid, hidden=True).hidden[0].to(torch.bfloat16).cpu()
        tok = int(qwen.image_tokens(grid)[0])
        tags = torch.zeros(hidden.shape[0], dtype=torch.long)
        tags[: hidden.shape[0] - tok - 2] = 1
        return hidden, tags

    from spatialwm_state.understanding.model import _accepts_kw, _mm_types

    vis = qwen.processor.image_processor(images=[rgb], return_tensors="pt")
    grid = vis["image_grid_thw"]
    tok = int(qwen.image_tokens(grid)[0])
    ids = qwen.prompt_ids(tok, caption)
    inp = torch.tensor([ids], dtype=torch.long, device=qwen.device)
    token_types = torch.tensor(_mm_types(qwen.processor, [ids]), dtype=torch.long, device=qwen.device)
    mm_kw = {"mm_token_type_ids": token_types} if _accepts_kw(qwen.text_encoder.model.forward, "mm_token_type_ids") else {}
    with experts_disabled():
        out = qwen.text_encoder.model(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            use_cache=False,
            output_hidden_states=True,
            pixel_values=vis["pixel_values"].to(qwen.device, qwen.text_encoder.dtype),
            image_grid_thw=grid.to(qwen.device),
            **mm_kw,
        )
    hidden = out.hidden_states[qwen.generation_layer][0].to(torch.bfloat16).cpu().contiguous()
    tags = qwen.prompt_tags(tok, caption).cpu().contiguous()
    return hidden, tags


@torch.no_grad()
def encode_generation_conditioning(qwen: Any, image: Image.Image, caption: str = "") -> tuple[torch.Tensor, torch.Tensor]:
    """Extract unified Layer-50 conditioning `(hidden, tags)` for generation / bullet-time / discrete queries."""
    hidden, tags = qwen.generation_conditioning(image.convert("RGB"), caption)
    return hidden.to(torch.bfloat16).cpu().contiguous(), tags.cpu().contiguous()


def load_understanding_cogt(
    *,
    device: str | torch.device = "cuda:0",
    h3_text_root: str | Path | None = None,
    paths: ReleasePaths | None = None,
    strict_tf_version: bool = True,
) -> Any:
    """Load unified Qwen3-VL + Routed Experts + CoGT vFoV under transformers==4.57.5."""
    if strict_tf_version:
        assert_transformers_version("4.57.", "load_understanding_cogt")
    rel = paths or resolve_release_paths()
    from .understanding_loader import load_merged_understanding

    return load_merged_understanding(
        str(rel.understanding_pt),
        device=device,
        h3_root=str(h3_text_root or rel.h3_text_root),
        release_root=str(rel.release_root),
    )
