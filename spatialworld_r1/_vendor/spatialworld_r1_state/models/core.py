"""Stage0.5 flow-matching loss and Euler sampler with an explicit JEPA state.

Numerics follow ``spatialworld_r1_wm.backends.minimax_h3.stage0p5.H3Stage0p5Core``:
data-ward time ``u`` (1 = clean), ``z_u = u*z + (1-u)*eps``, target
``v = z - eps``, video shift 12 / audio shift 3, anchor time 0.999, the same
random-draw order (anchor noise, audio noise, audio t, video noise, video t),
so a bypassed forward reproduces the upstream baseline for the same seed.

Two target layouts share one forward:

* **dense** — the native 47 latents (Stage0.5's own document);
* **sparse** — only the query slots of a :class:`~.sparse.SparseQuery`
  (sequence parallelism is not used; a slot document is ~2.5k video rows).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..contracts import H3_LATENT_CHANNELS, H3_LATENT_H, H3_LATENT_W, StatePacket
from ..geometry.time_grid import h3_latent_center_frames, jepa_plane_center_frames, state_time_map
from ..upstream import ensure_spatialworld_r1_wm
from .sparse import SparseQuery, build_sparse_layout, slot_seed, world_seed_for

ensure_spatialworld_r1_wm()

from spatialworld_r1_wm.backends.minimax_h3.artifacts import H3ArtifactBatch  # noqa: E402
from spatialworld_r1_wm.backends.minimax_h3.distributed import (  # noqa: E402
    broadcast_sp_tensor,
    is_sequence_parallel_enabled,
)
from spatialworld_r1_wm.backends.minimax_h3.flow import make_shifted_schedule  # noqa: E402
from spatialworld_r1_wm.backends.minimax_h3.layout import build_row_timesteps, patchify_video, unpatchify_video  # noqa: E402
from spatialworld_r1_wm.backends.minimax_h3.stage0p5 import H3Stage0p5Core, H3TorchLayout  # noqa: E402


@dataclass
class FlowLoss:
    video: torch.Tensor
    video_t: float
    noise_seed: int | None


class JepaH3Core(H3Stage0p5Core):
    """H3 Stage0.5 core whose forward optionally reads a JEPA state packet."""

    def __init__(
        self,
        model: Any,
        silence_latents: Any,
        device: Any,
        *,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        anchor_time: float = 0.999,
        xattn_planes: int = 4,
    ) -> None:
        super().__init__(model, silence_latents, device)
        self.video_shift = float(video_shift)
        self.audio_shift = float(audio_shift)
        self.anchor_time = float(anchor_time)
        self.xattn_planes = int(xattn_planes)

    def _state_forward(
        self,
        *,
        video_rows: Any,
        audio_rows: Any,
        prompt: Any,
        layout: H3TorchLayout,
        video_t: Any,
        audio_t: Any,
        viewmats: Any,
        K: Any,
        frame_ids: Any,
        state: StatePacket | None,
        time_map: tuple[Any, Any] | None = None,
        descriptors: Any | None = None,
        known_rows: Any | None = None,
        known_time: Any | None = None,
    ) -> tuple[Any, Any]:
        times, inverse = self._row_times(layout, video_t, audio_t, self.device)
        if known_rows is not None and len(known_rows):
            # target rows holding context frames read their own timestep (anchor_time or Diffusion-Forcing t_ctx)
            row_times = times[inverse]
            if known_time is None:
                row_times[known_rows] = self.anchor_time
            elif torch.is_tensor(known_time):
                row_times[known_rows] = known_time.to(device=row_times.device, dtype=row_times.dtype)
            else:
                row_times[known_rows] = float(known_time)
            times, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
        target_rows = torch.from_numpy(layout.source.target_video_indices).to(self.device)
        video, audio = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=inverse,
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            attention_mask=None,
            fused_prope=True,
            prope_token_indices=layout.camera_video_indices,
            prope_frame_ids=frame_ids,
            cam_viewmats=viewmats,
            cam_K=K,
            stage0p5_sequence_parallel=is_sequence_parallel_enabled(),
            return_dict=False,
            state_packet=state,
            bridge_timestep=video_t.reshape(()).float() if state is not None else None,
            target_video_indices=target_rows if state is not None else None,
            bridge_time_map=time_map if state is not None else None,
            bridge_descriptors=descriptors if state is not None else None,
        )
        return video[:, layout.target_video_output_slice], audio

    # ------------------------------------------------------------------ inputs

    def _inputs(self, batch: H3ArtifactBatch) -> dict[str, Any]:
        anchor = batch.anchor_latents.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        prompt = batch.prompt_embeds.to(self.device, dtype=torch.bfloat16, non_blocking=True).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        self._broadcast_logical_sample(tags)
        layout = self.layout(tags)
        viewmats, K, frame_ids = self._camera(batch, layout)
        return {
            "anchor": anchor,
            "prompt": prompt,
            "layout": layout,
            "viewmats": viewmats,
            "K": K,
            "frame_ids": frame_ids,
            "centers": None,
            "fps": float(batch.source_fps),
            "descriptors": None,
            "latents": 47,
        }

    def sparse_layout(self, tags: Any, query: SparseQuery) -> H3TorchLayout:
        tags_cpu = tags.detach().cpu().long().numpy()
        key = "sparse:" + hashlib.blake2s(tags_cpu.tobytes() + query.slots.key().encode()).hexdigest()
        cached = self._layouts.get(key)
        if cached is not None:
            return cached
        source = build_sparse_layout(tags_cpu, query.slots)
        layout = H3TorchLayout(
            source=source,
            position_ids=torch.from_numpy(source.position_ids).to(self.device),
            token_tags=torch.from_numpy(source.token_tags).long().to(self.device),
            video_indices=torch.from_numpy(source.video_indices).long().to(self.device),
            audio_indices=torch.from_numpy(source.audio_indices).long().to(self.device),
            text_indices=torch.from_numpy(source.text_indices).long().to(self.device),
            camera_video_indices=torch.from_numpy(source.camera_video_indices).long().to(self.device),
            camera_frame_ids=torch.from_numpy(source.camera_frame_ids).long().to(self.device),
        )
        self._layouts[key] = layout
        while len(self._layouts) > 16:
            self._layouts.pop(next(iter(self._layouts)))
        return layout

    def _sparse_inputs(self, batch: H3ArtifactBatch, query: SparseQuery) -> dict[str, Any]:
        if is_sequence_parallel_enabled():
            raise RuntimeError("sparse queries run without sequence parallelism (sequence_parallel_size=1)")
        anchor = batch.anchor_latents.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        prompt = batch.prompt_embeds.to(self.device, dtype=torch.bfloat16, non_blocking=True).unsqueeze(0)
        tags = batch.text_token_tags.to(self.device, dtype=torch.long)
        layout = self.sparse_layout(tags, query)
        return {
            "anchor": anchor,
            "prompt": prompt,
            "layout": layout,
            "viewmats": query.viewmats.to(self.device, dtype=torch.float32).unsqueeze(0),
            "K": query.intrinsics.to(self.device, dtype=torch.float32).unsqueeze(0),
            "frame_ids": layout.camera_frame_ids,
            "centers": query.slots.center_frames(),
            "fps": float(batch.source_fps),
            "descriptors": None if query.descriptors is None else query.descriptors.to(self.device, dtype=torch.float32),
            "latents": query.slots.size,
        }

    def _row_times(self, layout: H3TorchLayout, video_t: Any, audio_t: Any, device: Any) -> tuple[Any, Any]:
        """Per-row timesteps; anchor rows carry the same time the anchor latents were noised with."""

        times, inverse = build_row_timesteps(
            layout.source, float(video_t.item()), float(audio_t.item()), condition_video_timestep=self.anchor_time
        )
        return (
            torch.from_numpy(times).to(device=device, dtype=torch.float32),
            torch.from_numpy(inverse).to(device=device, dtype=torch.long),
        )

    def _time_map(self, inputs: dict[str, Any], state: StatePacket | None) -> tuple[Any, Any] | None:
        """Where each target latent sits among the state's planes, from the planes' physical times.

        Computed in frame units (plane times × fps, rounded to 1e-3 frame): plane and latent
        times are half-frame multiples, so exact ties are common and must fall to the earlier
        plane as in the dense table, not to float32 rounding of the stored seconds.  ``None``
        (the bridges' constant 47×32 map) only for the dense document with a canonical dense state.
        """

        if state is None:
            return None
        plane_frames = np.round(state.times[0].detach().double().cpu().numpy() * inputs["fps"], 3)
        centers = inputs["centers"]
        if centers is None:
            if state.dense and np.allclose(plane_frames, jepa_plane_center_frames(), atol=1e-3):
                return None
            centers = h3_latent_center_frames()
        weights, planes = state_time_map(plane_frames, np.asarray(centers, dtype=np.float64), self.xattn_planes)
        return (
            torch.from_numpy(weights.astype(np.float32)).to(self.device),
            torch.from_numpy(planes.astype(np.int64)).to(self.device),
        )

    # ------------------------------------------------------------------ training

    def _flow(
        self,
        clean: Any,
        inputs: dict[str, Any],
        *,
        state: StatePacket | None,
        generator: Any,
        noise_seed: int | None,
    ) -> FlowLoss:
        anchor, prompt = inputs["anchor"], inputs["prompt"]
        audio_clean = self.audio_rows()
        self._broadcast_logical_sample(clean, anchor, prompt, inputs["viewmats"], inputs["K"], audio_clean)
        anchor_noise = torch.randn(anchor.shape, generator=generator, device=self.device, dtype=torch.float32)
        audio_noise = torch.randn(audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32)
        audio_t = self.shifted_timestep(generator, shift=self.audio_shift, device=self.device)
        video_noise = torch.randn(clean.shape, generator=generator, device=self.device, dtype=torch.float32)
        video_t = self.shifted_timestep(generator, shift=self.video_shift, device=self.device)
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, video_noise, video_t, audio_t):
                broadcast_sp_tensor(value)
        anchor_t = torch.tensor(self.anchor_time, device=self.device, dtype=anchor.dtype)
        anchor_noisy = anchor_t * anchor + (1.0 - anchor_t) * anchor_noise
        audio_noisy = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
        video_noisy = video_t * clean + (1.0 - video_t) * video_noise
        video_rows = torch.cat((patchify_video(anchor_noisy), patchify_video(video_noisy)), dim=1)
        target = patchify_video(clean - video_noise)
        prediction, _ = self._state_forward(
            video_rows=video_rows,
            audio_rows=audio_noisy,
            prompt=prompt,
            layout=inputs["layout"],
            video_t=video_t,
            audio_t=audio_t,
            viewmats=inputs["viewmats"],
            K=inputs["K"],
            frame_ids=inputs["frame_ids"],
            state=state,
            time_map=self._time_map(inputs, state),
            descriptors=inputs["descriptors"],
        )
        if tuple(prediction.shape) != tuple(target.shape):
            raise RuntimeError(f"H3 predicted rows {tuple(prediction.shape)} != {tuple(target.shape)}")
        loss = F.mse_loss(prediction.float(), target.float())
        return FlowLoss(video=loss, video_t=float(video_t.item()), noise_seed=noise_seed)

    def flow_loss(
        self,
        batch: H3ArtifactBatch,
        *,
        state: StatePacket | None,
        noise_seed: int | None = None,
        query: SparseQuery | None = None,
    ) -> FlowLoss:
        """Dense loss over all 47 latents, or over ``query``'s slots when given."""

        generator = None if noise_seed is None else torch.Generator(device=self.device).manual_seed(int(noise_seed))
        if query is None:
            clean = batch.target_latents.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
            inputs = self._inputs(batch)
        else:
            if query.targets is None:
                raise ValueError("a sparse training query needs cached target latents")
            clean = query.targets.to(self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
            inputs = self._sparse_inputs(batch, query)
        return self._flow(clean, inputs, state=state, generator=generator, noise_seed=noise_seed)

    # ------------------------------------------------------------------ sampling

    def _euler(
        self,
        inputs: dict[str, Any],
        *,
        anchor_noise: Any,
        audio_noise: Any,
        current: Any,
        num_inference_steps: int,
        state: StatePacket | None,
        guidance_scale: float,
        video_shift: float,
        return_trajectory: bool,
    ) -> Any:
        anchor, prompt = inputs["anchor"], inputs["prompt"]
        audio_clean = self.audio_rows()
        anchor_rows = patchify_video(self.anchor_time * anchor + (1.0 - self.anchor_time) * anchor_noise)
        video_schedule = make_shifted_schedule(num_inference_steps, shift=video_shift)
        audio_schedule = make_shifted_schedule(num_inference_steps, shift=self.audio_shift)
        latents = int(inputs["latents"])
        time_map = self._time_map(inputs, state)
        trajectory = []
        use_guidance = state is not None and float(guidance_scale) != 1.0
        for index, (video_time, audio_time) in enumerate(
            zip(video_schedule.timesteps, audio_schedule.timesteps, strict=True)
        ):
            video_t = torch.tensor(float(video_time), device=self.device)
            audio_t = torch.tensor(float(audio_time), device=self.device)
            audio_rows = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
            common = dict(
                video_rows=torch.cat((anchor_rows, patchify_video(current)), dim=1),
                audio_rows=audio_rows,
                prompt=prompt,
                layout=inputs["layout"],
                video_t=video_t,
                audio_t=audio_t,
                viewmats=inputs["viewmats"],
                K=inputs["K"],
                frame_ids=inputs["frame_ids"],
                time_map=time_map,
                descriptors=inputs["descriptors"],
            )
            rows, _ = self._state_forward(**common, state=state)
            if use_guidance:
                base_rows, _ = self._state_forward(**common, state=None)
                rows = base_rows.float() + float(guidance_scale) * (rows.float() - base_rows.float())
            velocity = unpatchify_video(rows, latents, H3_LATENT_H, H3_LATENT_W, channels=H3_LATENT_CHANNELS).float()
            if __import__("os").environ.get("SPATIALWORLD_R1_WM_H3_DEFER_FINITE", "1") != "1":
                if not bool(torch.isfinite(velocity).all()):
                    raise FloatingPointError("H3 inference predicted non-finite velocity")
            sigma = float(video_schedule.sigmas[index])
            sigma_next = float(video_schedule.sigmas[index + 1])
            denoised = current + sigma * velocity
            ratio = sigma_next / sigma
            current = ratio * current + (1.0 - ratio) * denoised
            if return_trajectory:
                trajectory.append(denoised.detach().to("cpu", torch.bfloat16))
        if not bool(torch.isfinite(current).all()):
            raise FloatingPointError("H3 inference generated non-finite latents")
        return (current.contiguous(), trajectory) if return_trajectory else current.contiguous()

    @torch.no_grad()
    def sample(
        self,
        batch: H3ArtifactBatch,
        *,
        noise_seed: int,
        num_inference_steps: int,
        state: StatePacket | None,
        guidance_scale: float = 1.0,
        return_trajectory: bool = False,
    ) -> Any:
        """Dense Euler sampler; ``guidance_scale != 1`` mixes bypassed and bridged velocities."""

        generator = torch.Generator(device=self.device).manual_seed(int(noise_seed))
        inputs = self._inputs(batch)
        anchor = inputs["anchor"]
        self._broadcast_logical_sample(anchor, inputs["prompt"], inputs["viewmats"], inputs["K"])
        anchor_noise = torch.randn(anchor.shape, generator=generator, device=self.device, dtype=torch.float32)
        audio_clean = self.audio_rows()
        audio_noise = torch.randn(audio_clean.shape, generator=generator, device=self.device, dtype=torch.float32)
        current = torch.randn((1, 24, 47, 48, 84), generator=generator, device=self.device, dtype=torch.float32)
        if is_sequence_parallel_enabled():
            for value in (anchor_noise, audio_noise, current):
                broadcast_sp_tensor(value)
        return self._euler(
            inputs,
            anchor_noise=anchor_noise,
            audio_noise=audio_noise,
            current=current,
            num_inference_steps=num_inference_steps,
            state=state,
            guidance_scale=guidance_scale,
            video_shift=self.video_shift,
            return_trajectory=return_trajectory,
        )

    def _normal(self, shape: tuple[int, ...], seed: int) -> Any:
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        return torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def sample_sparse(
        self,
        batch: H3ArtifactBatch,
        query: SparseQuery,
        *,
        world_seed: int,
        num_inference_steps: int,
        state: StatePacket | None,
        guidance_scale: float = 1.0,
        video_shift: float | None = None,
        return_trajectory: bool = False,
    ) -> Any:
        """Render only ``query``'s slots → ``[1,24,K,48,84]``.

        Anchor/audio noise depend on the world seed only and each slot's noise
        on ``(world_seed, frame, native)``, so a slot's result does not depend
        on which other slots are requested in separate calls.
        """

        inputs = self._sparse_inputs(batch, query)
        anchor_noise = self._normal(tuple(inputs["anchor"].shape), world_seed_for(world_seed, "anchor"))
        audio_noise = self._normal(tuple(self.audio_rows().shape), world_seed_for(world_seed, "audio"))
        current = torch.cat(
            [
                self._normal((1, H3_LATENT_CHANNELS, 1, H3_LATENT_H, H3_LATENT_W), slot_seed(world_seed, f, n))
                for f, n in zip(query.slots.frames, query.slots.native)
            ],
            dim=2,
        )
        return self._euler(
            inputs,
            anchor_noise=anchor_noise,
            audio_noise=audio_noise,
            current=current,
            num_inference_steps=num_inference_steps,
            state=state,
            guidance_scale=guidance_scale,
            video_shift=self.video_shift if video_shift is None else float(video_shift),
            return_trajectory=return_trajectory,
        )


__all__ = ["FlowLoss", "JepaH3Core"]
