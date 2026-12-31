"""H3's Qwen3-VL text encoder with understanding experts; the generation prompt is a shared prefix.

One forward serves both branches.  Pass 1 encodes ``"<Picture 1>: " + image + caption`` exactly as
``official_codec._joint_prompt`` does (its ``hidden_states[50]`` is H3's conditioning) and keeps the K/V;
pass 2 runs the understanding tokens ``[image | question | reasoning | answer]`` through the routed experts
against that K/V.  Teacher-forced training and greedy decoding both go through pass 2.

Images exist in two streams.  The generation stream is the prompt's image, encoded by the frozen vision tower
and language model.  With ``understanding_view`` the understanding segment opens with the same image encoded
again by the same vision tower with its routed experts open, so the understanding stream adapts its visual
features in every layer (vision tower, DeepStack, language model) while the generation stream stays frozen.
The Geometry Feature Encoder supplies one fused feature per 32 px window to the understanding view.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .experts import (
    H3_GENERATION_LAYER,
    UnderstandingExperts,
    _Route,
    checkpoint_layers,
    understanding_route,
)
from .prefix import capture_cache, growing_cache, prefix_cache

IGNORE_INDEX = -100


def _mm_types(processor, rows):
    """1 on image/video pad tokens. This transformers build has no create_mm_token_type_ids."""

    create = getattr(processor, "create_mm_token_type_ids", None)
    if create is not None:
        return create(rows)
    special = {int(processor.image_token_id), int(processor.video_token_id)}
    return [[1 if int(token) in special else 0 for token in row] for row in rows]


def _accepts_kw(fn, name: str) -> bool:
    import inspect

    param = inspect.signature(fn).parameters.get(name)
    return param is not None and param.kind is not inspect.Parameter.VAR_KEYWORD




@dataclass
class Prefix:
    cache: Any
    next_position: torch.Tensor  # (B,) first M-RoPE text position after the prompt
    length: int
    hidden: torch.Tensor | None = None  # (B, P, D) = hidden_states[generation_layer], when requested


@dataclass
class ImageView:
    """The understanding stream's encoding of one image per row: merged tokens, Qwen grid and DeepStack features."""

    embeds: torch.Tensor  # (sum of per-image tokens, D), images in row order
    grid_thw: torch.Tensor  # (B, 3) vision patch grid, as produced by the processor
    deepstack: list[torch.Tensor]  # one (sum of tokens, D) tensor per DeepStack layer


class GeometryMerger(nn.Module):
    """Geometric patch features -> the geometric part of each view token (zero at init).

    Each encoder's features get their own LayerNorm (their scales differ by an order of magnitude), then the
    ``merge x merge`` window under one view token is flattened into it.
    """

    def __init__(self, widths: Sequence[int], hidden: int, merge: int = 2) -> None:
        super().__init__()
        self.merge = int(merge)
        self.norms = nn.ModuleList(nn.LayerNorm(int(w)) for w in widths)
        self.fc1 = nn.Linear(self.merge * self.merge * sum(int(w) for w in widths), hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        """Per encoder (B, rows, cols, C_k) on one patch grid -> (B * rows/merge * cols/merge, hidden), raster order."""

        x = torch.cat([norm(part) for norm, part in zip(self.norms, parts)], dim=-1)
        batch, rows, cols, channels = x.shape
        m = self.merge
        windows = x.reshape(batch, rows // m, m, cols // m, m, channels).permute(0, 1, 3, 2, 4, 5)
        return self.fc2(F.gelu(self.fc1(windows.reshape(batch * (rows // m) * (cols // m), m * m * channels))))


class GeometryFeatureEncoder(nn.ModuleList):
    """Encode an image as one stream of geometric tokens on the understanding grid.

    The ordered backbones keep the original module indices. The caller supplies
    the fusion weights from the understanding experts so each tensor is registered once.
    """

    def __repr__(self) -> str:
        return f"{type(self).__name__}(backbones={len(self)})"

    def forward(self, images: torch.Tensor, grid: torch.Tensor, merger: GeometryMerger) -> torch.Tensor:
        if len({tuple(row) for row in grid.tolist()}) != 1:
            raise ValueError("geometry view images must share one grid; group samples by image size")
        _, rows, cols = (int(value) for value in grid[0].tolist())
        pixels = images.to(grid.device).float() / 255.0
        parts = [backbone.tokens(pixels, (rows, cols)).float() for backbone in self]
        with torch.autocast(device_type=pixels.device.type, dtype=torch.bfloat16):
            return merger(parts)


class H3Understanding(nn.Module):
    def __init__(
        self,
        text_encoder: nn.Module,
        tokenizer: Any,
        processor: Any,
        *,
        rank: int = 64,
        alpha: float = 64.0,
        generation_layer: int = H3_GENERATION_LAYER,
        free_top_layers: bool = True,
        checkpointing: bool = False,
        checkpoint_stride: int = 1,
        understanding_view: bool = False,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor
        self.generation_layer = int(generation_layer)
        self.understanding_view = bool(understanding_view)
        visual = self.text_encoder.model.visual
        self.experts = UnderstandingExperts(
            self.language_model,
            vision_model=visual if self.understanding_view else None,
            rank=rank,
            alpha=alpha,
            generation_layer=generation_layer,
            free_top_layers=free_top_layers,
        )
        if checkpointing:
            top = self.generation_layer if free_top_layers else len(self.language_model.layers)
            checkpoint_layers(
                self.language_model.layers,
                needs_grad=lambda index: _Route.enabled and (_Route.understanding or index >= top),
                stride=checkpoint_stride,
            )
            if self.understanding_view:
                checkpoint_layers(visual.blocks, needs_grad=lambda index: _Route.enabled and _Route.understanding)
        convert = tokenizer.convert_tokens_to_ids
        self.vision_start, self.image_pad, self.vision_end = (
            convert("<|vision_start|>"),
            convert("<|image_pad|>"),
            convert("<|vision_end|>"),
        )
        self.label_ids = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        self.pad_id = convert("<|endoftext|>")
        self.eos_ids = [convert("<|im_end|>"), convert("<|endoftext|>")]
        self.geometry: GeometryFeatureEncoder | None = None
        self.cogt_enabled: bool = False
        self.sgf_enabled: bool = False

    def attach_geometry(self, encoders: Sequence[nn.Module], *, rank: int, alpha: float) -> None:
        """Attach the Geometry Feature Encoder and register its routed fusion weights."""

        if not self.understanding_view:
            raise ValueError("the geometry view adds to the understanding view; enable understanding_view")
        self.geometry = GeometryFeatureEncoder(encoders)
        for encoder in encoders:
            for name, linear in encoder.linears():
                self.experts.attach(f"geometry_{encoder.geometry_name}_{name}", linear, rank, alpha, routed=True, token_masked=False)
            checkpoint_layers(encoder.blocks, needs_grad=lambda index: _Route.enabled and _Route.understanding)
        hidden = self.text_encoder.model.visual.merger.linear_fc2.out_features
        merge = self.processor.image_processor.merge_size
        self.experts.geometry_merger = GeometryMerger([e.width for e in encoders], hidden, merge).to(self.device)

    def attach_cogt_maps(self, num_maps: int = 3) -> None:
        """Attach zero-initialised CoGTMapMerger so the understanding view consumes pixel-aligned geometric maps."""

        from .cogt import CoGTMapMerger

        if not self.understanding_view:
            raise ValueError("CoGT map view requires understanding_view=True")
        hidden = self.text_encoder.model.visual.merger.linear_fc2.out_features
        merge = self.processor.image_processor.merge_size
        self.experts.cogt_merger = CoGTMapMerger(num_maps=num_maps, hidden=hidden, patch_size=16, merge=merge).to(self.device)
        self.cogt_enabled = True

    def attach_sgf(self, num_heads: int = 16, head_dim: int = 128) -> None:
        """Attach zero-initialised Active Spatial-Grounded Fusion (SGF, arXiv:2602.06037) on view tokens."""

        from .spatial_vqa import SpatialGroundedFusion

        if not self.understanding_view:
            raise ValueError("SGF requires understanding_view=True")
        hidden = self.text_encoder.model.visual.merger.linear_fc2.out_features
        self.experts.sgf_merger = SpatialGroundedFusion(hidden_size=hidden, geo_dim=hidden, num_heads=num_heads, head_dim=head_dim).to(self.device)
        self.sgf_enabled = True

    @classmethod
    def from_h3(
        cls,
        h3_root: str | Path,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        experts_path: str | Path | None = None,
        **kwargs: Any,
    ) -> "H3Understanding":
        """Load the text encoder, tokenizer, processor, and optional unified experts."""

        from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        root = Path(h3_root)
        import os as _os
        load_kwargs = {"dtype": dtype, "low_cpu_mem_usage": True}
        attn_impl = _os.environ.get("H3_QWEN_ATTN_IMPL", "").strip()
        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl
        if str(device) not in {"cpu", "meta"}:
            load_kwargs["device_map"] = {"": str(device)}
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            str(root), subfolder="text_encoder", **load_kwargs
        )
        text_encoder.eval().requires_grad_(False)
        tokenizer = Qwen2TokenizerFast.from_pretrained(str(root / "tokenizer"))
        processor = Qwen3VLProcessor.from_pretrained(str(root / "processor"))
        instance = cls(text_encoder, tokenizer, processor, **kwargs)
        if experts_path is not None:
            from safetensors.torch import load_file

            missing = instance.load_experts(load_file(str(experts_path), device="cpu"))
            if missing:
                raise ValueError(f"Experts checkpoint {experts_path} is missing tensors: {missing[:8]}")
        return instance

    @classmethod
    def from_verified_generation_checkpoint(
        cls,
        h3_root: str | Path,
        *,
        device: torch.device | str,
        checkpoint: str | Path | None = None,
        configure: Any = None,
    ) -> "H3Understanding":
        """Load the single verified Qwen + understanding LoRA model shared across all tasks."""
        from safetensors.torch import load_file
        from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import verified_checkpoint

        experts, cfg, ident = verified_checkpoint(checkpoint)
        model = cls.from_h3(
            h3_root,
            device=device,
            rank=cfg["expert_rank"],
            alpha=cfg["expert_alpha"],
            generation_layer=cfg["generation_layer"],
            free_top_layers=cfg["free_top_layers"],
            understanding_view=cfg["understanding_view"],
            checkpointing=False,
        )
        if configure is not None:
            configure(model, cfg)
        missing = model.load_experts(load_file(str(experts), device="cpu"))
        if missing or not model.understanding_view:
            raise ValueError(f"Unified Qwen is missing LoRA experts: {missing[:8]}")
        model._generation_qwen_identity = dict(ident)
        return model.eval().requires_grad_(False)

    @property
    def generation_qwen_identity(self) -> dict[str, str]:
        return dict(getattr(self, "_generation_qwen_identity", {}))

    def generation_conditioning(self, image: Any, caption: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """Encode H3 Layer-50 conditioning using the single verified Qwen + understanding LoRA model."""
        from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import RELEASES

        valid_ids = [{k: v for k, v in spec.items() if k != "step"} for spec in RELEASES.values()]
        if self.generation_qwen_identity not in valid_ids or self.training:
            raise ValueError("Generation conditioning requires a verified frozen H3Understanding instance with experts loaded")
        vision = self.processor.image_processor(images=[image], return_tensors="pt")
        count, = self.image_tokens(vision["image_grid_thw"])
        tags = self.prompt_tags(count, caption)
        if not _Route.enabled:
            raise ValueError("Unified Qwen conditioning requires LoRA experts enabled (cannot run under experts_disabled)")
        with understanding_route():
            hidden = self.h3_conditioning(image, caption)
        if hidden.shape != (tags.numel(), 5120) or not torch.isfinite(hidden).all():
            raise ValueError("Unified Qwen produced invalid Layer-50 conditioning")
        return hidden, tags

    @property
    def language_model(self) -> nn.Module:
        return self.text_encoder.model.language_model

    @property
    def device(self) -> torch.device:
        weight = self.text_encoder.lm_head.weight
        local = getattr(weight, "to_local", lambda: weight)()
        if getattr(local, "device", None) is not None and local.device.type == "cuda":
            return local.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return weight.device

    def train(self, mode: bool = True) -> "H3Understanding":
        super().train(mode)
        self.text_encoder.eval()
        if self.geometry is not None:
            self.geometry.eval()
        return self

    def load_experts(self, state: dict[str, torch.Tensor]) -> list[str]:
        """Load expert weights; experts or mergers absent from ``state`` stay at their zero-init values."""

        self._generation_qwen_identity = {}
        missing = [name for name, expert in self.experts.experts.items() if f"experts.{name}.a" not in state]
        has_cogt = any(k.startswith("cogt_merger.") for k in state)
        has_sgf = any(k.startswith("sgf_merger.") for k in state)
        geometry_on = self.geometry is not None

        def keep(key: str) -> bool:
            if not self.cogt_enabled and key.startswith("cogt_merger."):
                return False
            if not self.sgf_enabled and key.startswith("sgf_merger."):
                return False
            if not geometry_on and (key.startswith("geometry_merger.") or key.startswith("experts.geometry_")):
                return False
            return True

        filtered = {k: v.to(self.device) for k, v in state.items() if keep(k)}
        has_geometry = any(k.startswith("geometry_merger.") or k.startswith("experts.geometry_") for k in state)
        strict_ok = bool(
            not missing
            and (has_cogt or not self.cogt_enabled)
            and (has_sgf or not self.sgf_enabled)
            and (has_geometry or not geometry_on)
        )
        self.experts.load_state_dict(filtered, strict=strict_ok)
        with torch.no_grad():
            for name in missing:
                self.experts.experts[name].b.zero_()
        return missing

    def vision_inputs(self, images: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        vision = self.processor.image_processor(images=list(images), return_tensors="pt")
        return vision["pixel_values"], vision["image_grid_thw"]

    def image_tokens(self, image_grid_thw: torch.Tensor) -> list[int]:
        return (image_grid_thw.prod(-1) // self.processor.image_processor.merge_size**2).tolist()

    def image_block(self, tokens: int) -> list[int]:
        return [self.vision_start] + [self.image_pad] * int(tokens) + [self.vision_end]

    def prompt_ids(self, image_tokens: int, caption: str = "") -> list[int]:
        caption_ids = self.tokenizer(str(caption), add_special_tokens=False)["input_ids"] if caption else []
        return self.label_ids + self.image_block(image_tokens) + caption_ids

    def prompt_tags(self, image_tokens: int, caption: str = "") -> torch.Tensor:
        """H3 modality tags of the prompt's rows (``_joint_prompt``): text 1, the image block 0."""

        caption_rows = len(self.prompt_ids(image_tokens, caption)) - len(self.label_ids) - int(image_tokens) - 2
        return torch.tensor([1] * len(self.label_ids) + [0] * (int(image_tokens) + 2) + [1] * caption_rows, dtype=torch.long)

    def encode_prefix(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        captions: Sequence[str] | None = None,
        *,
        hidden: bool = False,
    ) -> Prefix:
        """Pass 1 over generation prompts of equal length (one image each); keeps every layer's K/V."""

        counts = self.image_tokens(image_grid_thw)
        captions = list(captions) if captions is not None else [""] * len(counts)
        rows = [self.prompt_ids(n, c) for n, c in zip(counts, captions)]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("prompts of one prefix batch must have equal length; group samples by image grid")
        device = self.device
        input_ids = torch.tensor(rows, dtype=torch.long, device=device)
        token_types = torch.tensor(_mm_types(self.processor, rows), dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        grid = image_grid_thw.to(device)
        cache = capture_cache(len(self.language_model.layers))
        mm_kw = {"mm_token_type_ids": token_types} if _accepts_kw(self.text_encoder.model.forward, "mm_token_type_ids") else {}
        # Understanding Pass-1 prefix keeps routed layers (< generation_layer) on the frozen path
        # matching cogt_final_20261115 training; h3_conditioning/generation_conditioning explicitly
        # enter understanding_route() for unified world-generation conditioning.
        outputs = self.text_encoder.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values.to(device, self.text_encoder.dtype),
            image_grid_thw=grid,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=hidden,
            **mm_kw,
        )
        rope_kw = {"mm_token_type_ids": token_types} if _accepts_kw(self.text_encoder.model.get_rope_index, "mm_token_type_ids") else {}
        positions, _ = self.text_encoder.model.get_rope_index(
            input_ids, image_grid_thw=grid, attention_mask=attention_mask, **rope_kw
        )
        return Prefix(
            cache=cache,
            next_position=positions.amax(dim=(0, 2)) + 1,
            length=input_ids.shape[1],
            hidden=outputs.hidden_states[self.generation_layer] if hidden else None,
        )

    def view_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        images: torch.Tensor | None = None,
        cogt_maps: torch.Tensor | None = None,
    ) -> ImageView:
        """The understanding stream's own encoding of the images: the same vision tower with its routed experts open.

        With a geometry view, ``images`` (B, 3, H, W) uint8 of the same images supply fused geometry features.
        """

        device = self.device
        grid = image_grid_thw.to(device)
        with understanding_route():
            features = self.text_encoder.model.get_image_features(pixel_values.to(device, self.text_encoder.dtype), grid)
            if isinstance(features, tuple):
                image_embeds, deepstack = features
            else:
                image_embeds, deepstack = features.pooler_output, features.deepstack_features
            embeds = torch.cat(list(image_embeds))
            geo_part = None
            if self.geometry is not None and _Route.enabled:
                if images is None:
                    raise ValueError("the geometry view needs the images")
                geo_part = self.geometry_tokens(images, grid).to(embeds.dtype)
                embeds = embeds + geo_part
            if self.cogt_enabled and cogt_maps is not None and _Route.enabled:
                with torch.autocast(device_type=embeds.device.type, dtype=torch.bfloat16):
                    cogt_part = self.experts.cogt_merger(cogt_maps.to(self.device), grid).to(embeds.dtype)
                    embeds = embeds + cogt_part
                    geo_part = cogt_part if geo_part is None else (geo_part + cogt_part)
            if self.sgf_enabled and geo_part is not None and _Route.enabled:
                with torch.autocast(device_type=embeds.device.type, dtype=torch.bfloat16):
                    embeds = self.experts.sgf_merger(embeds, geo_part, grid).to(embeds.dtype)
        return ImageView(embeds, grid, list(deepstack))

    def geometry_tokens(self, images: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Return fused geometry tokens of shape (B * h * w, D)."""
        if self.geometry is None:
            raise ValueError("the Geometry Feature Encoder is not attached")
        return self.geometry(images, grid.to(self.device), self.experts.geometry_merger)

    @torch.no_grad()
    def h3_conditioning(self, image: Any, caption: str = "") -> torch.Tensor:
        """``official_codec._joint_prompt``'s call, verbatim: H3's (P, 5120) BF16 conditioning for one keyframe."""

        vision = self.processor.image_processor(images=[image], return_tensors="pt")
        grid = vision["image_grid_thw"]
        token_ids = self.prompt_ids(self.image_tokens(grid)[0], caption)
        device = self.device
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        token_types = torch.tensor(_mm_types(self.processor, [token_ids]), dtype=torch.long, device=device)
        mm_kw = {"mm_token_type_ids": token_types} if _accepts_kw(self.text_encoder.model.forward, "mm_token_type_ids") else {}
        with understanding_route():
            outputs = self.text_encoder.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
                output_hidden_states=True,
                pixel_values=vision["pixel_values"].to(device, self.text_encoder.dtype),
                image_grid_thw=grid.to(device),
                **mm_kw,
            )
        return outputs.hidden_states[self.generation_layer][0].to(torch.bfloat16).contiguous().cpu()

    def segment_inputs(
        self, prefix: Prefix, ids: torch.Tensor, view: ImageView | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embeddings, M-RoPE positions (3, B, T) and image slots of understanding tokens placed after the prompt.

        With ``view`` each row holds one image block whose ``<|image_pad|>`` slots take the view's tokens and
        whose positions follow Qwen3-VL's rule for an image of that grid.
        """

        lm = self.language_model
        ids = ids.to(self.device)
        embeds = lm.embed_tokens(ids)
        start = prefix.next_position.to(ids.device)
        if view is None:
            steps = torch.arange(ids.shape[1], device=ids.device)
            return embeds, (start[:, None] + steps[None]).unsqueeze(0).expand(3, -1, -1), None
        slots = ids == self.image_pad
        embeds = embeds.masked_scatter(slots.unsqueeze(-1), view.embeds.to(embeds.dtype))
        rope_kw = {"mm_token_type_ids": slots.long()} if _accepts_kw(self.text_encoder.model.get_rope_index, "mm_token_type_ids") else {}
        positions, _ = self.text_encoder.model.get_rope_index(ids, image_grid_thw=view.grid_thw, **rope_kw)
        return embeds, positions + start[None, :, None], slots

    def _language(self, embeds: torch.Tensor, positions: torch.Tensor, cache: Any, slots: torch.Tensor | None, view: ImageView | None) -> torch.Tensor:
        visual = {"visual_pos_masks": slots, "deepstack_visual_embeds": view.deepstack} if view is not None else {}
        with understanding_route():
            return self.language_model(
                inputs_embeds=embeds, position_ids=positions, past_key_values=cache, use_cache=True, **visual
            ).last_hidden_state

    def understanding_hidden(self, prefix: Prefix, ids: torch.Tensor, view: ImageView | None = None) -> torch.Tensor:
        """Pass 2: final-norm hidden states (B, T, D) of understanding tokens that follow the prompt."""

        embeds, positions, slots = self.segment_inputs(prefix, ids, view)
        return self._language(embeds, positions, prefix_cache(prefix.cache), slots, view)

    def loss(self, prefix: Prefix, ids: torch.Tensor, labels: torch.Tensor, view: ImageView | None = None) -> tuple[torch.Tensor, int]:
        """Mean next-token cross-entropy over supervised understanding tokens, and their count."""

        hidden = self.understanding_hidden(prefix, ids, view)
        target = labels.to(hidden.device)[:, 1:]
        keep = target != IGNORE_INDEX
        logits = self.text_encoder.lm_head(hidden[:, :-1][keep])
        return F.cross_entropy(logits.float(), target[keep]), int(keep.sum())

    @torch.no_grad()
    def generate(
        self,
        prefix: Prefix,
        prompt_ids: Sequence[Sequence[int]],
        *,
        view: ImageView | None = None,
        max_new_tokens: int = 256,
    ) -> list[str]:
        """Greedy decoding of understanding tokens after equal-length prompts (one per prefix row)."""

        lm = self.language_model
        device = self.device
        step = torch.as_tensor([list(p) for p in prompt_ids], dtype=torch.long, device=device)
        embeds, positions, slots = self.segment_inputs(prefix, step, view)
        next_position = positions[0, :, -1] + 1
        cache = growing_cache(prefix.cache)
        eos = torch.tensor(self.eos_ids, device=device)
        done = torch.zeros(step.shape[0], dtype=torch.bool, device=device)
        produced: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            hidden = self._language(embeds, positions, cache, slots, view)
            token = self.text_encoder.lm_head(hidden[:, -1]).argmax(-1)
            token = torch.where(done, torch.full_like(token, self.pad_id), token)
            produced.append(token)
            done |= torch.isin(token, eos)
            if bool(done.all()):
                break
            embeds = lm.embed_tokens(token[:, None])
            positions = next_position[None, :, None].expand(3, -1, 1)
            next_position = next_position + 1
            slots, view = None, None
        texts = []
        for row in torch.stack(produced, 1).tolist():
            cut = next((i for i, t in enumerate(row) if t in self.eos_ids), len(row))
            texts.append(self.tokenizer.decode(row[:cut], skip_special_tokens=False))
        return texts


    @torch.no_grad()
    def generate_with_expected_decimals(
        self,
        prefix: Prefix,
        prompt_ids: Sequence[Sequence[int]],
        *,
        view: ImageView | None = None,
        max_new_tokens: int = 256,
    ) -> tuple[list[str], list[tuple[float, float, float] | None]]:
        """Greedy decoding + probability-weighted expected-value refinement on the fractional digits after . (sub-0.01° precision)."""

        from .camera_text import parse_camera

        lm = self.language_model
        device = self.device
        step = torch.as_tensor([list(p) for p in prompt_ids], dtype=torch.long, device=device)
        embeds, positions, slots = self.segment_inputs(prefix, step, view)
        next_position = positions[0, :, -1] + 1
        cache = growing_cache(prefix.cache)
        eos = torch.tensor(self.eos_ids, device=device)
        done = torch.zeros(step.shape[0], dtype=torch.bool, device=device)
        produced: list[torch.Tensor] = []
        frac_expectations: list[torch.Tensor] = []
        digit_ids = torch.arange(15, 25, device=device, dtype=torch.long)  # tokens 0..9
        digit_vals = torch.arange(0, 10, device=device, dtype=torch.float32)

        for _ in range(max_new_tokens):
            hidden = self._language(embeds, positions, cache, slots, view)
            logits = self.text_encoder.lm_head(hidden[:, -1])
            token = logits.argmax(-1)
            token = torch.where(done, torch.full_like(token, self.pad_id), token)
            # Compute expected digit E[d] = sum_{d=0}^9 d * P(d) over tokens 15..24
            d_probs = torch.softmax(logits[:, digit_ids].float(), dim=-1)
            exp_d = (d_probs * digit_vals[None, :]).sum(-1)
            produced.append(token)
            frac_expectations.append(exp_d)
            done |= torch.isin(token, eos)
            if bool(done.all()):
                break
            embeds = lm.embed_tokens(token[:, None])
            positions = next_position[None, :, None].expand(3, -1, 1)
            next_position = next_position + 1
            slots, view = None, None

        import re
        texts: list[str] = []
        refined_cams: list[tuple[float, float, float] | None] = []
        prod_t = torch.stack(produced, 1).tolist()
        exp_t = torch.stack(frac_expectations, 1).tolist()
        for row, erow in zip(prod_t, exp_t):
            cut = next((i for i, t in enumerate(row) if t in self.eos_ids), len(row))
            row_cut = row[:cut]
            erow_cut = erow[:cut]
            txt = self.tokenizer.decode(row_cut, skip_special_tokens=False)
            texts.append(txt)
            base_cam = parse_camera(txt)
            if base_cam is None:
                refined_cams.append(None)
                continue
            ans_start = 0
            for idx in range(len(row_cut) - 2):
                if row_cut[idx] == 27 and row_cut[idx + 1] == 9217 and row_cut[idx + 2] == 29:
                    ans_start = idx + 3
            dot_positions = [
                idx for idx in range(ans_start, len(row_cut) - 1)
                if row_cut[idx] == 13 and 15 <= row_cut[idx + 1] <= 24
            ]
            if len(dot_positions) >= 3:
                vals = list(base_cam)
                ans_text = txt.rsplit("<answer>", 1)[-1]
                num_strs = re.findall(r"[-+]?\d+(?:\.\d+)?", ans_text)
                for k in range(3):
                    dot_idx = dot_positions[k]
                    frac_tokens = []
                    p_idx = dot_idx + 1
                    while p_idx < len(row_cut) and 15 <= row_cut[p_idx] <= 24:
                        frac_tokens.append((row_cut[p_idx] - 15, erow_cut[p_idx]))
                        p_idx += 1
                    if not frac_tokens:
                        continue
                    s_num = num_strs[k] if k < len(num_strs) else str(vals[k])
                    sign = -1.0 if s_num.strip().startswith("-") or vals[k] < 0 else 1.0
                    int_part = int(abs(float(s_num.split(".")[0])))
                    if len(frac_tokens) == 1:
                        gd1, ed1 = frac_tokens[0]
                        # Blend greedy digit and expected digit (avoids 0.0 uniform-tail pull)
                        eff_d1 = 0.65 * gd1 + 0.35 * ed1 if abs(ed1 - gd1) <= 1.5 else float(gd1)
                        vals[k] = sign * (int_part + 0.1 * eff_d1)
                    else:
                        gd1, _ = frac_tokens[0]
                        gd2, ed2 = frac_tokens[1]
                        eff_d2 = 0.50 * gd2 + 0.50 * ed2
                        vals[k] = sign * (int_part + 0.1 * gd1 + 0.01 * eff_d2)
                refined_cams.append((float(vals[0]), float(vals[1]), float(vals[2])))
            else:
                refined_cams.append(base_cam)
        return texts, refined_cams


def chat_segment(tokenizer: Any, question: str, answer: str | None = None) -> tuple[list[int], list[int]]:
    """Understanding tokens after the prompt: a user turn with ``question``; ``answer`` is the supervised part."""

    head = tokenizer(f"\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    if answer is None:
        return head, [IGNORE_INDEX] * len(head)
    body = tokenizer(f"{answer}<|im_end|>", add_special_tokens=False)["input_ids"]
    return head + body, [IGNORE_INDEX] * len(head) + body
