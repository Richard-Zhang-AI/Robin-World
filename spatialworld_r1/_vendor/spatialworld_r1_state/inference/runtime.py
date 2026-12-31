"""Distributed generation runtime shared by evaluation, dense_v0 worlds and the service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import RunConfig, config_digest
from ..contracts import JEPA_PLANES, StatePacket
from ..data.dataset import StoreDataset, collate_single, to_h3_batch
from ..models.state import oracle_packet, predicted_packet
from ..training import checkpoint as ckpt
from ..training.distributed import Topology, init_distributed


class GenerationRuntime:
    def __init__(self, config: RunConfig, *, need_predictor: bool, allow_oracle_checkpoint: bool) -> None:
        from safetensors.torch import load_file

        from ..data.store import SampleStore
        from ..models.core import JepaH3Core
        from ..models.h3_loader import load_frozen_h3
        from ..training.trainer import build_predictor

        self.config = config
        self.sparse = config.render.mode == "sparse"
        self.topo: Topology = init_distributed(config.h3.sequence_parallel_size)
        self.device = torch.device("cuda", self.topo.local_rank)
        self.bundle = load_frozen_h3(config, local_rank=self.topo.local_rank, with_bridges=True)
        self.checkpoint = config.eval.checkpoint
        self.checkpoint_meta: dict[str, Any] = {}
        self.fresh_bridge_modules: list[str] = []
        weights = config.eval.weights
        if self.checkpoint:
            self.checkpoint_meta = ckpt.read_meta(self.checkpoint)
            if self.checkpoint_meta.get("oracle_only") and not allow_oracle_checkpoint:
                raise PermissionError("an oracle_only (P10) checkpoint cannot serve predicted-state generation")
            state = ckpt.load_module_weights(self.checkpoint, "state_bridges", weights=weights)
            self.fresh_bridge_modules = sorted({k.split(".")[0] for k in self.bundle.bridges.load_compatible(state)})
        self.bundle.bridges.eval()
        self.predictor = None
        if need_predictor:
            self.predictor, _, _ = build_predictor(config, self.device)
            if self.checkpoint and self.checkpoint_meta.get("stage") in ("p20", "p30"):
                source = self.checkpoint
            elif config.train.init_predictor_from:
                source = config.train.init_predictor_from
            else:
                raise RuntimeError("predicted-state generation needs a P20/P30 predictor checkpoint")
            ckpt.check_predictor_variant(source, config.jepa.temporal_causal)
            self.predictor.load_state_dict(ckpt.load_module_weights(source, "trajectory_predictor", weights=weights))
            self.predictor.eval()
        store = SampleStore(config.data.store_root or config.paths.store_root)
        self.store = store
        silence = load_file(str(store.silence_path))["silence_158f"]
        self.core = JepaH3Core(
            self.bundle.model,
            silence,
            self.device,
            video_shift=config.h3.video_shift,
            audio_shift=config.h3.audio_shift,
            anchor_time=config.h3.anchor_noise_time,
            xattn_planes=config.bridge.xattn_planes,
        )
        self._vae = None

    @property
    def writer(self) -> bool:
        return self.topo.sp_rank == 0

    def model_identity(self) -> dict[str, Any]:
        c = self.config
        return {
            "h3": self.bundle.receipts.get("base", {}).get("profile") or self.bundle.receipts.get("base"),
            "stage0p5": {k: v for k, v in (self.bundle.receipts.get("stage0p5_adapter") or {}).items() if k != "dtype_casts"},
            "bridge": c.to_dict()["bridge"],
            "jepa": c.to_dict()["jepa"],
            "checkpoint": str(self.checkpoint),
            "checkpoint_step": self.checkpoint_meta.get("step"),
            "fresh_bridge_modules": self.fresh_bridge_modules,
            "weights": c.eval.weights,
        }

    def model_digest(self) -> str:
        return config_digest(self.model_identity())

    def load_item(self, row: dict[str, Any]) -> dict[str, Any]:
        return collate_single([StoreDataset(self.config, [row], kind="h3")[0]])

    def h3_batch(self, item: dict[str, Any]) -> Any:
        return to_h3_batch(item["sample_id"][0], item["h3_tensors"], item["fps"])

    @property
    def prefix_states(self) -> bool:
        """States may be computed / read as plane prefixes (plane-causal predictor, local bridge reads)."""

        return self.config.jepa.temporal_causal and self.config.bridge.read_scope == "local"

    def required_planes(self, frames: list[int]) -> int:
        """Leading JEPA planes that renders of ``frames`` read (32 unless prefixes are exact)."""

        from ..geometry.time_grid import planes_needed
        from ..models.sparse import render_query

        if not self.prefix_states or not frames:
            return JEPA_PLANES
        centers = np.concatenate([render_query(f).center_frames() for f in frames])
        return planes_needed(centers, self.config.bridge.xattn_planes)

    @torch.no_grad()
    def predict_raw(self, item: dict[str, Any], num_planes: int | None = None) -> torch.Tensor:
        """Predicted state; a plane-causal predictor runs streaming (plane ``t`` independent of ``num_planes``)."""

        if self.config.jepa.context_source == "online":
            raise RuntimeError("online context encoding is not loaded in the generation runtime")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.predictor(
                item["context_b"].to(self.device).float(),
                item["plane_vectors"].to(self.device),
                item["plucker"].to(self.device),
                item["time_feats"].to(self.device),
                num_planes=num_planes,
                streaming=self.config.jepa.temporal_causal,
            ).float()

    def packets(self, item: dict[str, Any], modes: list[str], *, num_planes: int | None = None) -> dict[str, StatePacket | None]:
        teacher = item["teacher"].to(self.device)
        valid = item["teacher_valid"].to(self.device)
        times = item["jepa_times"].to(self.device)
        out: dict[str, StatePacket | None] = {}
        for mode in modes:
            if mode == "baseline":
                out[mode] = None
            elif mode == "oracle":
                out[mode] = oracle_packet(teacher, valid, times)
            elif mode == "predicted":
                raw = self.predict_raw(item, num_planes)
                planes = raw.shape[1]
                out[mode] = predicted_packet(raw, valid[:, :planes], times[:, :planes])
            else:
                raise ValueError(f"unknown generation mode {mode!r}")
        return out

    def generate(self, h3_batch: Any, packet: StatePacket | None, *, seed: int, steps: int, guidance: float = 1.0) -> torch.Tensor:
        return self.core.sample(h3_batch, noise_seed=seed, num_inference_steps=steps, state=packet, guidance_scale=guidance)

    def render_frame(
        self,
        item: dict[str, Any],
        packet: StatePacket | None,
        frame: int,
        *,
        seed: int,
        steps: int,
        guidance: float = 1.0,
        video_shift: float | None = None,
        rope_start: float | None = None,
    ) -> torch.Tensor:
        """One sparse query: frame ``frame`` alone → ``[1,24,1,48,84]`` (independent of any other query).

        ``video_shift`` / ``rope_start`` default to the config; worlds pass their own frozen values.
        With prefix states the render reads exactly the planes this frame needs, so its result does
        not depend on how many planes the caller's state holds.
        """

        from ..models.sparse import make_sparse_query, render_query
        from ..models.state import state_prefix

        if packet is not None and self.prefix_states:
            needed = self.required_planes([frame])
            if packet.planes < needed:
                raise ValueError(f"frame {frame} needs {needed} state planes, the state has {packet.planes}")
            packet = state_prefix(packet, needed)
        rope = self.config.render.rope_start if rope_start is None else float(rope_start)
        shift = self.config.render.sparse_video_shift if video_shift is None else float(video_shift)
        bridges = self.bundle.bridges
        descriptor = (float(item["fps"]), tuple(self.config.jepa.time_periods)) if bridges is not None and bridges.descriptor_dim else None
        query = make_sparse_query(item["h3_tensors"], render_query(frame, rope), with_targets=False, descriptor=descriptor)
        return self.core.sample_sparse(
            self.h3_batch(item),
            query,
            world_seed=seed,
            num_inference_steps=steps,
            state=packet,
            guidance_scale=guidance,
            video_shift=shift,
        )

    @torch.no_grad()
    def decode_slots(self, latents: torch.Tensor) -> np.ndarray:
        """One VisualVAE window of slot latents → uint8 ``[4T-3,768,1344,3]``."""

        from ..models.sparse import decode_slot_latents, to_uint8_frames

        frames = to_uint8_frames(decode_slot_latents(self.vae(), latents, device=self.device))
        torch.cuda.empty_cache()
        return frames

    def vae(self) -> Any:
        if self._vae is None:
            from diffusers import AutoencoderKLMiniMaxH3

            self._vae = (
                AutoencoderKLMiniMaxH3.from_pretrained(self.config.paths.h3_model_root, subfolder="vae", torch_dtype=torch.float32)
                .eval()
                .requires_grad_(False)
                .to(self.device)
            )
        return self._vae

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        """Official de-normalisation + VisualVAE decode → ``[158,768,1344,3]`` uint8."""

        from ..upstream import ensure_spatialworld_r1_wm

        ensure_spatialworld_r1_wm()
        from spatialworld_r1_wm.backends.minimax_h3.inference import decode_h3_latents

        if latents.ndim == 4:
            latents = latents.unsqueeze(0)
        video = decode_h3_latents(self.vae(), latents, device=self.device)
        frames = video[0].permute(1, 2, 3, 0).mul(255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        torch.cuda.empty_cache()
        return frames


def write_mp4(path: str | Path, frames: np.ndarray, fps: float = 24.0) -> None:
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp.mp4")
    imageio.mimwrite(str(tmp), list(frames), fps=float(fps), quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])
    tmp.replace(path)
