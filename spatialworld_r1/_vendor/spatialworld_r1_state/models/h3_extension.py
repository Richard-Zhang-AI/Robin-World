"""H3 transformer with explicit JEPA-state bridges.

The subclass keeps every upstream module, block type and weight key (it adds
no parameters at construction, so ``strict_from_pretrained`` still applies).
Bridges are attached afterwards as ``state_bridges`` and are *only* invoked
when ``forward`` receives an explicit ``state_packet``; there is no global or
cached per-batch state. The forward body mirrors
``SolarMiniMaxH3Transformer3DModel.forward`` line for line, with the bridge
call inserted after the configured blocks (outside each block's activation
checkpoint, so recomputation can never read another micro-batch's state).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.utils.checkpoint

from ..upstream import ensure_spatialworld_r1_wm

ensure_spatialworld_r1_wm()

from diffusers.models.transformers.transformer_minimax_h3 import (  # noqa: E402
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3TransformerOutput,
)
from diffusers.utils import apply_lora_scale  # noqa: E402
from spatialworld_r1_wm.backends.minimax_h3.distributed import (  # noqa: E402
    is_sequence_parallel_enabled,
    sequence_all_gather,
    shard_stage0p5_packed_sequence,
)
from spatialworld_r1_wm.backends.minimax_h3.model import (  # noqa: E402
    H3AttentionControl,
    SolarMiniMaxH3Transformer3DModel,
    get_parameter_dtype,
)

from ..contracts import StatePacket  # noqa: E402


class JepaSolarH3Transformer(SolarMiniMaxH3Transformer3DModel):
    """Official H3 weights + SpatialWorld-R1 camera PRoPE/SP + JEPA state bridges."""

    @property
    def bridges(self) -> Any:
        return self._modules.get("state_bridges")

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        *,
        attention_mask: Any = None,
        fused_prope: Any = None,
        prope_token_indices: torch.Tensor | None = None,
        prope_frame_ids: torch.Tensor | None = None,
        cam_viewmats: torch.Tensor | None = None,
        cam_K: torch.Tensor | None = None,
        prope_kwargs: dict[str, Any] | None = None,
        stage0p5_sequence_parallel: bool = False,
        state_packet: StatePacket | None = None,
        bridge_timestep: torch.Tensor | None = None,
        target_video_indices: torch.Tensor | None = None,
        bridge_time_map: tuple[torch.Tensor, torch.Tensor] | None = None,
        bridge_descriptors: torch.Tensor | None = None,
    ) -> Any:
        del attention_kwargs
        if attention_mask is not None:
            raise RuntimeError("MiniMax-H3 Stage0.5 requires attention_mask=None")
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError("position_ids must be [sequence,3]")
        sequence_length = int(position_ids.shape[0])
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError("token tags/timestep indices must match packed rows")
        if is_sequence_parallel_enabled() != bool(stage0p5_sequence_parallel):
            raise RuntimeError("H3 forward and initialized SP topology disagree")
        bridges = self.bridges
        use_bridges = state_packet is not None
        if use_bridges and (bridges is None or bridge_timestep is None or target_video_indices is None):
            raise RuntimeError("a state packet requires attached bridges, bridge_timestep and target_video_indices")

        video = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
        audio = self.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(self.audio_proj_in)))
        text = self.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))
        text = self.token_refiner(text)
        packed = text.new_zeros((text.shape[0], sequence_length, text.shape[-1]))
        packed = packed.index_copy(1, text_indices, text)
        packed = packed.index_copy(1, video_indices, video.to(text.dtype))
        packed = packed.index_copy(1, audio_indices, audio.to(text.dtype))
        if use_bridges and bridge_descriptors is not None:
            # each query's tokens learn which discrete observation (time, pose, distance) they are
            packed = bridges.embed_observations(packed, bridge_descriptors, target_video_indices)
        temb = self.time_embedder(self.time_proj(timestep).to(get_parameter_dtype(self.time_embedder)))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        shard_start, shard_stop = 0, sequence_length
        if is_sequence_parallel_enabled():
            shard = shard_stage0p5_packed_sequence(
                hidden_states=packed,
                position_ids=position_ids,
                token_tags=token_tags,
                timestep_indices=timestep_indices,
                prope_token_indices=prope_token_indices,
                prope_frame_ids=prope_frame_ids,
                camera_viewmats=cam_viewmats,
                camera_K=cam_K,
            )
            packed = shard.hidden_states
            position_ids = shard.position_ids
            token_tags = shard.token_tags
            timestep_indices = shard.timestep_indices
            adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
            prope_token_indices = shard.prope_token_indices
            prope_frame_ids = shard.prope_frame_ids
            cam_viewmats = shard.camera_viewmats
            cam_K = shard.camera_K
            shard_start, shard_stop = int(shard.start), int(shard.stop)
        rotary_emb = self.rope(position_ids)
        control = H3AttentionControl(
            attention_mask=None,
            fused_prope=fused_prope,
            prope_token_indices=prope_token_indices,
            prope_frame_ids=prope_frame_ids,
            cam_viewmats=cam_viewmats,
            cam_K=cam_K,
            prope_kwargs=prope_kwargs,
        )
        bridge_ctx = None
        if use_bridges:
            bridge_ctx = bridges.prepare(
                state_packet,
                video_timestep=bridge_timestep,
                target_global_rows=target_video_indices,
                shard_start=shard_start,
                shard_stop=shard_stop,
                compute_dtype=packed.dtype,
                time_map=bridge_time_map,
                descriptors=bridge_descriptors,
            )
        for layer, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:

                def block_forward(states: torch.Tensor, current_block: Any = block) -> torch.Tensor:
                    return current_block(states, temb, adaln_indices, rotary_emb, control)

                packed = torch.utils.checkpoint.checkpoint(block_forward, packed, use_reentrant=False)
            else:
                packed = block(packed, temb, adaln_indices, rotary_emb, control)
            if bridge_ctx is not None and bridges.injects_at(layer):
                packed = bridges.apply(layer, packed, bridge_ctx)
        packed = self.norm_out(packed, temb, timestep_indices).to(get_parameter_dtype(self.proj_out))
        video_output = self.proj_out(packed)
        audio_output = self.audio_proj_out(packed)
        if is_sequence_parallel_enabled():
            video_output = sequence_all_gather(video_output, dim=1)
            audio_output = sequence_all_gather(audio_output, dim=1)
            if video_output.shape[1] != sequence_length:
                raise RuntimeError("H3 SP output gather did not restore the packed sequence")
        video_output = video_output.index_select(1, video_indices)
        audio_output = audio_output.index_select(1, audio_indices)
        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)


__all__ = ["JepaSolarH3Transformer"]
