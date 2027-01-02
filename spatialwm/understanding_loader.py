"""Self-contained loader for the merged SpatialWM understanding checkpoint (`imago_understanding_final_merged.pt`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import ensure_runtime_paths, ensure_understanding_checkpoint, resolve_release_paths


def load_merged_understanding(
    pt_path: str | Path,
    *,
    device: torch.device | str = "cuda:0",
    h3_root: str | Path | None = None,
    release_root: str | Path | None = None,
) -> Any:
    """Load the unified understanding branch from a single merged `.pt` checkpoint.

    Base weights already include fused LLM layers 50..63, DINOv3, and DA3 LoRAs.
    Only the routed LoRA hooks (LLM layers 0..49 and vision tower) are attached so that
    H3 Layer-50 conditioning (`diff == 0.0`) and Pass-1/Pass-2 routing remain lossless.
    """
    ensure_runtime_paths()
    from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding
    from cogt_v6_arch import attach_cogt_v6
    from spatialwm_state.understanding.experts import EXPERT_TARGETS, _target_linears, _vision_linears
    from spatialwm_state.understanding.geometry import DinoV3Geometry
    from spatialwm_state.understanding.model import GeometryFeatureEncoder, GeometryMerger, H3Understanding
    from spatialwm_state.understanding.teacher import GeometryTeacher

    pt_file = ensure_understanding_checkpoint(pt_path)
    pkg = torch.load(str(pt_file), map_location="cpu", weights_only=False, mmap=True)
    cfg = pkg["config"]
    rel = resolve_release_paths(release_root=release_root)
    h3_dir = Path(h3_root or os.environ.get("SPATIALWM_H3_TEXT_ROOT") or rel.h3_text_root)

    qwen_cfg = Qwen3VLConfig.from_pretrained(str(h3_dir / "text_encoder"))
    with torch.device("meta"):
        text_encoder = Qwen3VLForConditionalGeneration(qwen_cfg)
    # Assign the mapped tensors directly. An empty CPU model would allocate
    # another full copy before the strict state-dict assignment.
    text_encoder = text_encoder.to(torch.bfloat16)
    text_encoder.load_state_dict(pkg["text_encoder"], strict=True, assign=True)
    text_encoder.model.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(config=qwen_cfg.text_config)
    vis_head_dim = qwen_cfg.vision_config.hidden_size // qwen_cfg.vision_config.num_heads
    text_encoder.model.visual.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(vis_head_dim // 2)
    text_encoder = text_encoder.to(device).eval().requires_grad_(False)

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(h3_dir / "tokenizer"))
    processor = Qwen3VLProcessor.from_pretrained(str(h3_dir / "processor"))

    model = H3Understanding(
        text_encoder,
        tokenizer,
        processor,
        rank=cfg["expert_rank"],
        alpha=cfg["expert_alpha"],
        generation_layer=cfg["generation_layer"],
        free_top_layers=cfg["free_top_layers"],
        understanding_view=cfg["understanding_view"],
        checkpointing=False,
    )
    to_drop = [
        name
        for name in list(model.experts.experts.keys())
        if not name.startswith("vision_") and int(name.split("_")[0]) >= int(cfg["generation_layer"])
    ]
    if to_drop:
        model.experts.detach()
        for k in to_drop:
            del model.experts.experts[k]
        for index in range(int(cfg["generation_layer"])):
            layer = model.language_model.layers[index]
            for lname, linear in _target_linears(layer, EXPERT_TARGETS):
                ex = model.experts.experts[f"{index}_{lname}"]
                model.experts._handles.append(linear.register_forward_hook(ex.hook))
        for vname, linear in _vision_linears(model.text_encoder.model.visual):
            ex = model.experts.experts[vname]
            model.experts._handles.append(linear.register_forward_hook(ex.hook))

    routed_sd = {k.removeprefix("experts."): v.to(device) for k, v in pkg["routed_experts"].items()}
    model.experts.experts.load_state_dict(routed_sd, strict=True)

    dinov3 = DinoV3Geometry(device=device, config=pkg["dinov3_config"], state=pkg["geometry_dinov3"])
    da3 = GeometryTeacher(device=device, state=pkg["geometry_da3"])
    model.geometry = GeometryFeatureEncoder([dinov3, da3])

    gm = GeometryMerger([dinov3.width, da3.width], model.text_encoder.model.visual.merger.linear_fc2.out_features)
    gm.load_state_dict(pkg["geometry_merger"], strict=True)
    model.experts.geometry_merger = gm.to(device).eval().requires_grad_(False)

    model.attach_sgf()
    model.experts.sgf_merger.load_state_dict(pkg["sgf_merger"], strict=True)
    model.experts.sgf_merger.to(device).eval().requires_grad_(False)

    attach_cogt_v6(model, direct_2d_mode=True, unfreeze_3d_geo=False)
    model.experts.cogt_v6_memory.load_state_dict(pkg["cogt_v6_memory"], strict=True)
    model.experts.cogt_v6_readouts.load_state_dict(pkg["cogt_v6_readouts"], strict=True)
    model._generation_qwen_identity = dict(pkg.get("generation_qwen_identity", {}))
    model.eval().requires_grad_(False)
    return model
