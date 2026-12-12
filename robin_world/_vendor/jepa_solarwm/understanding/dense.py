"""Dense understanding inside H3's diffusion transformer: maps are a second stream of the generator.

The generator draws a map of an image (camera field, depth, normals) the way it draws a frame, as a flow from noise
to a VAE latent.  The task switch has four parts, all of them structural:

* **stream** — pass 1 is the unmodified SolarWM-H3 forward over the generation context ``[text | keyframe]`` (the
  keyframe noised to 0.999, the text rows at the map's timestep, exactly how H3 conditions a target frame) and records
  every block's post-PRoPE K/V.  Pass 2 runs the map rows against those K/V plus their own, with the routed experts
  open.  Attention is one-way, so the generation stream is bit-identical to SolarWM-H3 whatever the experts learn;
* **map type** — a zero-initialised embedding per map type is added to each map row after ``proj_in``.  Several map
  types of one image run in the same pass and attend to each other;
* **place** — map rows reuse the keyframe's (t, h, w) rotary positions and its camera, so a map token is pixel-aligned
  with the image token it describes;
* **time** — map rows carry their own flow timestep; the keyframe stays clean.

With zero-initialised experts and embeddings a map row is a target frame co-located with the keyframe, i.e. the model
starts by redrawing the image and learns to draw its geometry instead.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

from .experts import ExpertSet, _Route, _routed, understanding_route
from .maps import MAP_TYPES

VIDEO_TAG = 0
ANCHOR_TIMESTEP = 0.999
PATCH = (1, 2, 2)
ROPE_SPATIAL_SCALE = 32
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
DIT_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


class _Stream:
    """Which pass the attention processors are in, and the generation stream's per-block K/V."""

    mode = "off"
    cache: list[Any] | None = None


@contextlib.contextmanager
def _streaming(mode: str, cache: list[Any] | None) -> Iterator[None]:
    previous = (_Stream.mode, _Stream.cache)
    _Stream.mode, _Stream.cache = mode, cache
    try:
        yield
    finally:
        _Stream.mode, _Stream.cache = previous


def generation_route() -> contextlib.AbstractContextManager[None]:
    return _routed((_Route.enabled, False, None))


def _solar_model() -> Any:
    from ..upstream import ensure_solarwm

    ensure_solarwm()
    from solarwm.backends.minimax_h3 import model

    return model


@functools.cache
def _processor_class() -> type:
    solar = _solar_model()

    class StreamAttnProcessor(solar.SolarMiniMaxH3AttnProcessor):
        """SolarWM's processor; in ``capture`` / ``dense`` mode it records / extends its block's K/V."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

        def __call__(self, attn: Any, hidden_states: torch.Tensor, rotary_emb: Any = None, attention_mask: Any = None) -> torch.Tensor:
            if _Stream.mode == "off" or not isinstance(attention_mask, solar.H3AttentionControl):
                return super().__call__(attn, hidden_states, rotary_emb, attention_mask)
            return stream_attention(attn, hidden_states, rotary_emb, attention_mask, self.index)

    return StreamAttnProcessor


def stream_processor(index: int) -> Any:
    return _processor_class()(index)


def stream_attention(attn: Any, hidden_states: torch.Tensor, rotary_emb: Any, control: Any, index: int) -> torch.Tensor:
    """``SolarMiniMaxH3Transformer3DModel._attention_forward`` (no sequence parallelism) with K/V capture / extension."""

    solar = _solar_model()
    if control.attention_mask is not None:
        raise RuntimeError("the dense stream runs unmasked attention only")
    if attn.fused_projections:
        query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    else:
        query, key, value = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
    query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
    key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
    value = value.unflatten(-1, (attn.heads, -1))
    query = solar._apply_rotary_emb(query, *rotary_emb)
    key = solar._apply_rotary_emb(key, *rotary_emb)
    query, key, value, apply_output, camera_indices = solar.SolarMiniMaxH3Transformer3DModel._prepare_prope(
        query=query,
        key=key,
        value=value,
        fused_prope=control.fused_prope,
        prope_token_indices=control.prope_token_indices,
        prope_frame_ids=control.prope_frame_ids,
        cam_viewmats=control.cam_viewmats,
        cam_K=control.cam_K,
        prope_kwargs=control.prope_kwargs,
    )
    if _Stream.mode == "capture":
        if not torch.is_grad_enabled() and __import__("os").environ.get("H3_STREAM_KV_ON_GPU", "1") != "1":
            _Stream.cache[index] = (key.cpu(), value.cpu())
        else:
            _Stream.cache[index] = (key, value)
    else:
        prefix_key, prefix_value = _Stream.cache[index]
        if prefix_key.device != key.device:
            prefix_key = prefix_key.to(key.device, non_blocking=True)
            prefix_value = prefix_value.to(value.device, non_blocking=True)
        key, value = torch.cat((prefix_key, key), dim=1), torch.cat((prefix_value, value), dim=1)
    attended = solar.dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        backend=getattr(attn.processor, "_attention_backend", None),
        parallel_config=getattr(attn.processor, "_parallel_config", None),
    )
    if apply_output is not None:
        if camera_indices is None:
            attended = apply_output(attended.transpose(1, 2)).transpose(1, 2)
        elif camera_indices.numel():
            selected = attended.index_select(1, camera_indices).transpose(1, 2)
            attended = attended.index_copy(1, camera_indices, apply_output(selected).transpose(1, 2))
    attended = attended.flatten(2, 3).type_as(query)
    return attn.to_out[1](attn.to_out[0](attended))


def frame_positions(latent_height: int, latent_width: int, time: float) -> torch.Tensor:
    """(rows, 3) float64 rotary (t, h, w) of one keyframe at rotary time ``time``, as H3's pipeline builds it."""

    sqrt_area = math.sqrt(latent_height * latent_width)

    def axis(dim: int, patch: int) -> torch.Tensor:
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        return torch.from_numpy(np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE)

    h, w = torch.meshgrid(axis(latent_height, PATCH[1]), axis(latent_width, PATCH[2]), indexing="ij")
    return torch.stack((torch.full_like(h, float(time)).reshape(-1), h.reshape(-1), w.reshape(-1)), dim=-1).to(torch.float64)


def patchify(latents: torch.Tensor) -> torch.Tensor:
    """(B, C, 1, h, w) latents -> (B, h/2 * w/2, 4C) rows, H3's packing."""

    b, c, t, h, w = latents.shape
    rows = latents.reshape(b, c, t, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return rows.reshape(b, t * (h // 2) * (w // 2), c * 4)


def unpatchify(rows: torch.Tensor, latent_height: int, latent_width: int) -> torch.Tensor:
    b, _, d = rows.shape
    c = d // 4
    latents = rows.reshape(b, 1, latent_height // 2, latent_width // 2, c, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return latents.reshape(b, c, 1, latent_height, latent_width)


def shifted_sigma(u: torch.Tensor | float, shift: float) -> torch.Tensor | float:
    return shift * u / (1.0 + (shift - 1.0) * u)


@dataclass
class Context:
    """The generation stream of one micro-batch: per-block K/V and where the keyframe sits."""

    cache: list[Any]
    positions: torch.Tensor  # (R, 3) keyframe rotary positions
    viewmats: torch.Tensor  # (B, 1, 4, 4)
    intrinsics: torch.Tensor  # (B, 1, 3, 3)
    timestep: float


class DenseExperts(ExpertSet):
    """Routed, token-masked experts on every block's attention and feed-forward projections and on the row heads."""

    def __init__(self, transformer: nn.Module, *, rank: int = 64, alpha: float = 64.0, targets: Sequence[str] = DIT_TARGETS) -> None:
        super().__init__()
        for index, block in enumerate(transformer.transformer_blocks):
            for target in targets:
                linear = block.get_submodule(target)
                self.attach(f"{index}_{target.replace('.', '_')}", linear, rank, alpha, routed=True)
        self.attach("proj_in", transformer.proj_in, rank, alpha, routed=True)
        self.attach("proj_out", transformer.proj_out, rank, alpha, routed=True)



def enable_fast_vae(vae):
    import os as _os, types as _types
    if _os.environ.get("H3_FAST_VAE", "1") == "0":
        return vae
    if getattr(vae, "_fast_vae_patched", False):
        return vae
    try:
        vae.set_attention_backend("_native_cudnn")
    except Exception:
        pass
    orig_decode_clip = type(vae)._decode_clip
    def _batched_decode_clip(self, z):
        if not self.use_tiling:
            return self.decoder(self.post_quant_conv(z))
        height = z.shape[-2] * self.spatial_compression_ratio
        width = z.shape[-1] * self.spatial_compression_ratio
        y_indices, y_lengths, y_overlaps = self._split_tiles(height, self.tile_sample_min_height, self.tile_sample_min_overlap_height)
        x_indices, x_lengths, x_overlaps = self._split_tiles(width, self.tile_sample_min_width, self.tile_sample_min_overlap_width)
        ratio = self.spatial_compression_ratio
        if len(set(y_lengths)) == 1 and len(set(x_lengths)) == 1 and len(y_indices) * len(x_indices) > 1:
            tiles = [
                z[..., ip // ratio : (ip + il) // ratio, jp // ratio : (jp + jl) // ratio]
                for ip, il in zip(y_indices, y_lengths)
                for jp, jl in zip(x_indices, x_lengths)
            ]
            bsz = z.shape[0]
            t_all = torch.cat(tiles, dim=0)
            max_b = max(bsz, 8)
            if t_all.shape[0] <= max_b:
                dec_all = self.decoder(self.post_quant_conv(t_all))
            else:
                dec_all = torch.cat([self.decoder(self.post_quant_conv(t_all[k : k + max_b])) for k in range(0, t_all.shape[0], max_b)], dim=0)
            ny, nx = len(y_indices), len(x_indices)
            rows = [[dec_all[(iy * nx + ix) * bsz : (iy * nx + ix + 1) * bsz] for ix in range(nx)] for iy in range(ny)]
            return self._stitch_tiles(rows, y_overlaps, x_overlaps)
        return orig_decode_clip(self, z)
    vae._decode_clip = _types.MethodType(_batched_decode_clip, vae)
    vae._fast_vae_patched = True
    return vae


class DenseStream(nn.Module):
    """Map prediction with a frozen SolarWM-H3 and its VAE; trainable state is ``experts`` and ``map_embed``."""

    def __init__(
        self,
        transformer: nn.Module,
        vae: nn.Module | None = None,
        *,
        map_types: Sequence[str] = MAP_TYPES,
        rank: int = 64,
        alpha: float = 64.0,
        checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.vae = vae
        self.map_types = tuple(map_types)
        self.checkpointing = bool(checkpointing)
        for index, block in enumerate(transformer.transformer_blocks):
            backend = getattr(block.attn.processor, "_attention_backend", None)
            block.attn.set_processor(stream_processor(index))
            block.attn.processor._attention_backend = backend
        dev = transformer.proj_in.weight.device
        self.experts = DenseExperts(transformer, rank=rank, alpha=alpha)
        self.experts.to(dev)
        if any(p.device.type == "cpu" for p in transformer.transformer_blocks[0].parameters()):
            for _blk in transformer.transformer_blocks:
                def _pre_blk(mod, args, _d=dev):
                    mod.to(_d, non_blocking=True)
                def _post_blk(mod, args, out):
                    for _n, _sub in mod.named_modules():
                        for _pn, _p in _sub.named_parameters(recurse=False):
                            if _p.requires_grad:
                                continue
                            _p.data = _p.data.to("cpu", non_blocking=True)
                _blk.register_forward_pre_hook(_pre_blk)
                _blk.register_forward_hook(_post_blk)
        hidden = int(transformer.config.hidden_size)
        self.map_embed = nn.Parameter(torch.zeros(len(self.map_types), hidden, device=dev))
        self.camera_cond = nn.Sequential(
            nn.Linear(6, hidden // 4),
            nn.SiLU(),
            nn.Linear(hidden // 4, hidden),
        ).to(dev)
        nn.init.zeros_(self.camera_cond[-1].weight)
        nn.init.zeros_(self.camera_cond[-1].bias)

    @classmethod
    def from_h3(
        cls,
        h3_root: str | Path,
        stage0p5_checkpoint: str | Path,
        *,
        device: torch.device | str,
        attention_backend: str = "native",
        with_vae: bool = True,
        transformer_cls: type | None = None,
        **kwargs: Any,
    ) -> "DenseStream":
        """SolarWM-H3 = official H3 + Stage0.5 EMA LoRA merged on ``device``, and H3's VAE in BF16.

        ``transformer_cls`` may be a subclass of SolarWM's transformer, e.g. the JEPA one that accepts state bridges.
        """

        from ..models.h3_loader import H3_ADAPTER_CFG, _load_lora, read_stage0p5_adapter

        solar = _solar_model()
        from solarwm.backends.minimax_h3.lora import inject_h3_lora

        import gc, os
        def _has_xf(p: Path) -> bool:
            return (p / "transformer" / "diffusion_pytorch_model.safetensors.index.json").is_file()

        use_merged = None
        if os.environ.get("H3_USE_LEGACY_STAGE0P5", "0") != "1":
            candidates = [
                os.environ.get("H3_MERGED_BACKBONE_ROOT", ""),
                str(Path(str(h3_root))),
                str(Path(str(h3_root)).parent / "SolarWM-h3-33B-stage2-memory-merged"),
            ]
            for cand in candidates:
                if cand and _has_xf(Path(cand)):
                    use_merged = Path(cand)
                    break
        eff_attn = os.environ.get("H3_DENSE_ATTN_BACKEND", "").strip()
        if not eff_attn:
            eff_attn = "_native_cudnn" if (attention_backend == "native" and torch.cuda.is_available()) else attention_backend
        if use_merged is not None:
            transformer = (transformer_cls or solar.SolarMiniMaxH3Transformer3DModel).strict_from_pretrained(
                str(use_merged), subfolder="transformer", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
            )
            transformer.set_attention_backend(eff_attn)
            transformer.eval().requires_grad_(False)
        else:
            transformer = (transformer_cls or solar.SolarMiniMaxH3Transformer3DModel).strict_from_pretrained(
                str(h3_root), subfolder="transformer", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
            )
            transformer.set_attention_backend(eff_attn)
            transformer.eval().requires_grad_(False)
            transformer.to(device)
            wrapped, lora = inject_h3_lora(transformer, H3_ADAPTER_CFG, base_identity={"path": str(h3_root)})
            values, _ = read_stage0p5_adapter(str(stage0p5_checkpoint), "ema")
            _load_lora(lora, values)
            del values
            transformer = wrapped.merge_and_unload()
            del wrapped, lora
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            transformer.eval().requires_grad_(False)
        offload_blocks = os.environ.get("H3_DIT_BLOCK_OFFLOAD", "0") == "1"
        if not offload_blocks:
            transformer.to(device)
        else:
            for name, child in transformer.named_children():
                if name != "transformer_blocks":
                    child.to(device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vae = None
        if with_vae:
            from diffusers import AutoencoderKLMiniMaxH3

            vae = AutoencoderKLMiniMaxH3.from_pretrained(str(h3_root), subfolder="vae", torch_dtype=torch.bfloat16)
            vae.set_attention_backend(os.environ.get("H3_VAE_ATTN_BACKEND", "_native_cudnn"))
            vae.eval().requires_grad_(False).to(device)
            enable_fast_vae(vae)
        return cls(transformer, vae, **kwargs)

    @property
    def device(self) -> torch.device:
        return self.transformer.proj_in.weight.device

    def trainable_state(self) -> dict[str, torch.Tensor]:
        state = {f"experts.{k}": v for k, v in self.experts.state_dict().items()}
        state["map_embed"] = self.map_embed.detach()
        for k, v in self.camera_cond.state_dict().items():
            state[f"camera_cond.{k}"] = v.detach()
        return state

    def load_trainable_state(self, state: dict[str, torch.Tensor]) -> None:
        self.experts.load_state_dict({k[len("experts.") :]: v.to(self.device) for k, v in state.items() if k.startswith("experts.")})
        saved = state["map_embed"].to(self.device)
        with torch.no_grad():
            self.map_embed[: saved.shape[0]].copy_(saved)
        cond_state = {k[len("camera_cond.") :]: v.to(self.device) for k, v in state.items() if k.startswith("camera_cond.")}
        if cond_state:
            self.camera_cond.load_state_dict(cond_state)

    def map_ids(self, names: Sequence[str]) -> list[int]:
        return [self.map_types.index(name) for name in names]

    @torch.no_grad()
    def encode(self, images: torch.Tensor, seed: int | None = 42) -> torch.Tensor:
        """(B, 3, H, W) images in [0, 1] -> normalised (B, 24, 1, H/16, W/16) BF16 latents.

        With ``seed`` this is the official codec's keyframe encoding (posterior sample); ``None`` takes the posterior
        mode, the deterministic encoding used for map targets.
        """

        vae = self.vae
        mean = torch.tensor(vae.config.latents_mean, device=images.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=images.device).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor(PIXEL_MEAN, device=images.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device=images.device).view(1, -1, 1, 1, 1)
        normalized = (images.float()[:, :, None] - pixel_mean) / pixel_std
        posterior = vae.encode(normalized, return_dict=False)[0]
        if seed is None:
            latent = posterior.mode()
        else:
            latent = posterior.sample(generator=torch.Generator().manual_seed(int(seed)))
        latent = latent.to(torch.float16).float()
        return ((latent - mean) / std).to(torch.bfloat16)

    def _norm_stats(self, device: torch.device):
        cache = getattr(self, "_stats_cache", None)
        if cache is None:
            cache = {}
            self._stats_cache = cache
        key = str(device)
        if key not in cache:
            vae = self.vae
            cache[key] = (
                torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1),
            )
        return cache[key]

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalised (B, 24, 1, h, w) latents -> (B, 3, 16h, 16w) images in [0, 1]."""
        vae = self.vae
        device = latents.device
        mean, std, pixel_mean, pixel_std = self._norm_stats(device)
        z = (latents.float() * std + mean).to(vae.dtype).repeat(1, 1, vae.tokens_chunk_size, 1, 1)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            decoded = vae.decode(z, return_dict=False)[0][:, :, :1]
        return (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)[:, :, 0]

    @torch.no_grad()
    def decode_batch(self, latents: torch.Tensor) -> torch.Tensor:
        """Batched decode for `(B, M, 24, 1, h, w)` -> `(B, 3*M, 16h, 16w)` in a single VAE call."""
        b, m, c, t, h, w = latents.shape
        imgs = self.decode(latents.reshape(b * m, c, t, h, w))
        return imgs.reshape(b, 3 * m, imgs.shape[-2], imgs.shape[-1])

    @torch.no_grad()
    def roundtrip(self, images: torch.Tensor) -> torch.Tensor:
        """Map images through the VAE (deterministic encoding, then decoding)."""

        return self.decode(self.encode(images, seed=None))

    def generation_inputs(
        self,
        text: torch.Tensor,
        text_tags: torch.Tensor,
        keyframe: torch.Tensor,
        timestep: float,
        *,
        noise: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """SolarWM-H3 forward arguments for ``[text (B, P, D) | keyframe latents (B, C, 1, h, w) noised to 0.999]``."""

        transformer = self.transformer
        device = self.device
        batch, text_rows = text.shape[:2]
        latent_h, latent_w = keyframe.shape[-2:]
        rows = patchify(keyframe.float().to(device))
        noise = torch.randn_like(rows) if noise is None else noise.to(rows)
        rows = ANCHOR_TIMESTEP * rows + (1.0 - ANCHOR_TIMESTEP) * noise
        positions = frame_positions(latent_h, latent_w, float(text_rows))
        frame_rows = positions.shape[0]
        sequence = text_rows + frame_rows
        position_ids = torch.cat((torch.zeros(text_rows, 3, dtype=torch.float64), positions)).to(device)
        position_ids[:text_rows, 0] = torch.arange(text_rows, dtype=torch.float64, device=device)
        timestep_indices = torch.cat((torch.zeros(text_rows, dtype=torch.long), torch.ones(frame_rows, dtype=torch.long)))
        token_tags = torch.cat((text_tags.to(torch.long).cpu(), torch.full((frame_rows,), VIDEO_TAG, dtype=torch.long)))
        intrinsics = torch.eye(3, device=device).expand(batch, 1, 3, 3) if intrinsics is None else intrinsics.to(device)
        return dict(
            hidden_states=rows,
            audio_hidden_states=torch.zeros(batch, 0, transformer.audio_proj_in.in_features, device=device),
            encoder_hidden_states=text.to(device),
            timestep=torch.tensor([float(timestep), ANCHOR_TIMESTEP], device=device),
            timestep_indices=timestep_indices.to(device),
            token_tags=token_tags.to(device),
            position_ids=position_ids,
            video_indices=torch.arange(text_rows, sequence, device=device),
            audio_indices=torch.zeros(0, dtype=torch.long, device=device),
            text_indices=torch.arange(text_rows, device=device),
            return_dict=False,
            fused_prope=True,
            prope_token_indices=torch.arange(text_rows, sequence, device=device),
            prope_frame_ids=torch.zeros(frame_rows, dtype=torch.long, device=device),
            cam_viewmats=torch.eye(4, device=device).expand(batch, 1, 4, 4),
            cam_K=intrinsics,
        )

    @torch.no_grad()
    def context(self, text: torch.Tensor, text_tags: torch.Tensor, keyframe: torch.Tensor, timestep: float, **kwargs: Any) -> Context:
        """Pass 1: SolarWM-H3 over the generation context; returns every block's K/V."""

        inputs = self.generation_inputs(text, text_tags, keyframe, timestep, **kwargs)
        cache: list[Any] = [None] * len(self.transformer.transformer_blocks)
        with generation_route(), _streaming("capture", cache):
            self.transformer(**inputs)
        positions = inputs["position_ids"][text.shape[1] :]
        return Context(cache, positions, inputs["cam_viewmats"], inputs["cam_K"], float(timestep))

    def _encode_camera_deg(self, camera_deg: torch.Tensor) -> torch.Tensor:
        """(B, 3) [roll, pitch, vfov] in degrees -> (B, 1, D) conditioning vector."""
        r = torch.deg2rad(camera_deg[:, 0:1].float())
        p = torch.deg2rad(camera_deg[:, 1:2].float())
        f = torch.deg2rad(camera_deg[:, 2:3].float().clamp(5.0, 150.0))
        feats = torch.cat([torch.sin(r), torch.cos(r), torch.sin(p), torch.cos(p), torch.tan(0.5 * f), f / math.pi], dim=-1)
        return self.camera_cond(feats.to(self.device))[:, None, :]

    def velocity(self, context: Context, map_ids: Sequence[int], rows: torch.Tensor, camera_deg: torch.Tensor | None = None, *, _static: dict[str, Any] | None = None) -> torch.Tensor:
        """Pass 2: flow velocity (B, M, R, 4C) of noisy map rows (B, M, R, 4C) at ``context.timestep``."""

        solar = _solar_model()
        transformer = self.transformer
        device = self.device
        batch, maps, frame_rows, channels = rows.shape
        count = maps * frame_rows
        if _static is None:
            ids = torch.as_tensor(list(map_ids), device=device).repeat_interleave(frame_rows)
            map_emb = self.map_embed[ids].to(transformer.proj_in.weight.dtype)
            adaln = torch.full((count,), VIDEO_TAG, dtype=torch.long, device=device)
            rotary = transformer.rope(context.positions.repeat(maps, 1))
            control = solar.H3AttentionControl(
                attention_mask=None,
                fused_prope=True,
                prope_token_indices=torch.arange(count, device=device),
                prope_frame_ids=torch.zeros(count, dtype=torch.long, device=device),
                cam_viewmats=context.viewmats,
                cam_K=context.intrinsics,
                prope_kwargs=None,
            )
            adaln_out = torch.zeros(count, dtype=torch.long, device=device)
            cam_emb = self._encode_camera_deg(camera_deg).to(transformer.proj_in.weight.dtype) if camera_deg is not None else None
        else:
            map_emb = _static["map_emb"]
            adaln = _static["adaln"]
            rotary = _static["rotary"]
            control = _static["control"]
            adaln_out = _static["adaln_out"]
            cam_emb = _static["cam_emb"]
        with understanding_route():
            hidden = transformer.proj_in(rows.reshape(batch, count, channels).to(device, transformer.proj_in.weight.dtype))
            hidden = hidden + map_emb
            if cam_emb is not None:
                hidden = hidden + cam_emb
            hidden = hidden.to(transformer.context_embedder.weight.dtype)
            timestep = torch.tensor([context.timestep], device=device)
            temb = transformer.time_embedder(transformer.time_proj(timestep).to(transformer.time_embedder.linear_1.weight.dtype))
            route = _Route.snapshot()
            for index, block in enumerate(transformer.transformer_blocks):

                def run(states: torch.Tensor, _block: nn.Module = block) -> torch.Tensor:
                    with _routed(route), _streaming("dense", context.cache):
                        return _block(states, temb, adaln, rotary, control)

                if self.checkpointing and torch.is_grad_enabled():
                    hidden = torch.utils.checkpoint.checkpoint(run, hidden, use_reentrant=False)
                else:
                    hidden = run(hidden)
            hidden = transformer.norm_out(hidden, temb, adaln_out)
            out = transformer.proj_out(hidden.to(transformer.proj_out.weight.dtype))
        return out.reshape(batch, maps, frame_rows, -1)

    def loss(
        self,
        context: Context,
        map_ids: Sequence[int],
        targets: torch.Tensor,
        noise: torch.Tensor | None = None,
        *,
        per_map: bool = False,
        image_weight: torch.Tensor | None = None,
        clip_mult: float = 0.0,
        camera_deg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flow-matching MSE of map rows ``targets`` (B, M, R, 4C) at ``context.timestep`` (t = 1 is clean).

        ``per_map`` returns the (M,) MSE of each map; their mean is the overall MSE.
        ``image_weight`` is (B,) in {0, 1}: drop teacher-empty images without changing the typical scale.
        ``clip_mult`` > 0 caps each image's map MSE at ``clip_mult`` times that map's in-batch median; a capped
        image keeps its own gradient, scaled down by the same factor (the cap itself carries no gradient).
        """

        t = context.timestep
        targets = targets.float().to(self.device)
        noise = torch.randn_like(targets) if noise is None else noise.to(targets)
        velocity = self.velocity(context, map_ids, t * targets + (1.0 - t) * noise, camera_deg=camera_deg)
        per = (velocity.float() - (targets - noise)).pow(2).mean(dim=(2, 3))
        if image_weight is None:
            weight = torch.ones(per.shape[0], device=per.device, dtype=per.dtype)
        else:
            weight = image_weight.float().to(per.device).clamp(0, 1)
        keep = weight > 0
        if clip_mult and int(keep.sum()) > 1:
            cap = per.detach()[keep].median(dim=0).values.clamp_min(1e-6) * float(clip_mult)
            per = per * (cap / per.detach().clamp_min(1e-12)).clamp(max=1.0)
        denom = weight.sum().clamp_min(1.0)
        error = (per * weight[:, None]).sum(0) / denom
        return error if per_map else error.mean()

    @torch.no_grad()
    def sample(
        self,
        text: torch.Tensor,
        text_tags: torch.Tensor,
        keyframe: torch.Tensor,
        map_ids: Sequence[int],
        *,
        steps: int = 20,
        shift: float = 3.0,
        seed: int = 0,
        camera_deg: torch.Tensor | None = None,
        k0_context: Context | None = None,
        return_k0_context: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Context | None]:
        """Euler flow sampling of maps for keyframes; returns normalised latents (B, M, 24, 1, h, w)."""

        device = self.device
        latent_h, latent_w = keyframe.shape[-2:]
        generator = torch.Generator(device=device).manual_seed(int(seed))
        frame_rows = (latent_h // 2) * (latent_w // 2)
        channels = keyframe.shape[1] * 4
        batch = keyframe.shape[0]
        anchor_noise = torch.randn((batch, frame_rows, channels), generator=generator, device=device)
        x = torch.randn((batch, len(map_ids), frame_rows, channels), generator=generator, device=device)
        sigmas = [float(shifted_sigma(1.0 - k / steps, shift)) for k in range(steps + 1)]
        if k0_context is not None and steps == 1:
            base_inputs = None
            positions = k0_context.positions
            cam_viewmats = k0_context.viewmats
            cam_K = k0_context.intrinsics
        else:
            base_inputs = self.generation_inputs(text, text_tags, keyframe, 1.0 - sigmas[0], noise=anchor_noise)
            positions = base_inputs["position_ids"][text.shape[1] :]
            cam_viewmats = base_inputs["cam_viewmats"]
            cam_K = base_inputs["cam_K"]
        maps = len(map_ids)
        count = maps * frame_rows
        solar = _solar_model()
        ids = torch.as_tensor(list(map_ids), device=device).repeat_interleave(frame_rows)
        static = {
            "map_emb": self.map_embed[ids].to(self.transformer.proj_in.weight.dtype),
            "adaln": torch.full((count,), VIDEO_TAG, dtype=torch.long, device=device),
            "adaln_out": torch.zeros(count, dtype=torch.long, device=device),
            "rotary": self.transformer.rope(positions.repeat(maps, 1)),
            "control": solar.H3AttentionControl(
                attention_mask=None,
                fused_prope=True,
                prope_token_indices=torch.arange(count, device=device),
                prope_frame_ids=torch.zeros(count, dtype=torch.long, device=device),
                cam_viewmats=cam_viewmats,
                cam_K=cam_K,
                prope_kwargs=None,
            ),
            "cam_emb": self._encode_camera_deg(camera_deg).to(self.transformer.proj_in.weight.dtype) if camera_deg is not None else None,
        }
        saved_k0 = None
        for k in range(steps):
            sigma, following = sigmas[k], sigmas[k + 1]
            t_cur = 1.0 - sigma
            if k == 0 and k0_context is not None:
                context = k0_context
            else:
                base_inputs["timestep"] = torch.tensor([float(t_cur), ANCHOR_TIMESTEP], device=device)
                cache = [None] * len(self.transformer.transformer_blocks)
                with generation_route(), _streaming("capture", cache):
                    self.transformer(**base_inputs)
                context = Context(cache, positions, cam_viewmats, cam_K, float(t_cur))
                if k == 0 and return_k0_context:
                    saved_k0 = context
            x0 = x + sigma * self.velocity(context, map_ids, x, camera_deg=camera_deg, _static=static).float()
            x = (following / sigma) * x + (1.0 - following / sigma) * x0
        latents = [unpatchify(x[:, m], latent_h, latent_w) for m in range(maps)]
        stacked = torch.stack(latents, dim=1)
        return (stacked, saved_k0) if return_k0_context else stacked
