"""Stage state machine for P10 (oracle bridges), P20 (predictor) and P30 (joint).

Only whitelisted new modules are optimised; H3 base, SpatialWorld-R1 LoRA, VAE, Qwen
and the JEPA encoder stay frozen (audited at start, periodically and at end).
"""

from __future__ import annotations

import dataclasses
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import RunConfig, save_resolved
from ..contracts import (
    H3_PIXEL_FRAMES,
    H3_ROWS_PER_LATENT,
    H3_TARGET_ROWS,
    JEPA_PLANES,
    JEPA_TOKENS_PER_PLANE,
    STATE_DIM,
)
from ..data.dataset import (
    ResumableShardSampler,
    StoreDataset,
    collate_jepa,
    collate_single,
    frames_available,
    select_rows,
    to_h3_batch,
)
from ..models.h3_loader import bridge_descriptor_dim
from ..geometry.time_grid import jepa_plane_center_frames, planes_needed
from ..models.predictor import TrajectoryPredictor
from ..models.sparse import chunk_start_frames, draw_observation_frames, make_sparse_query, render_query, stable_seed
from ..models.state import oracle_packet, predicted_packet
from ..models.vjepa import encode_context, load_b_models, normalize_uint8_384
from ..upstream import upstream_lock
from ..utils import JsonlLogger, atomic_write_json, environment_report, tensor_digest
from . import checkpoint as ckpt
from .distributed import Topology, all_reduce_mean, barrier, broadcast_parameters, init_distributed, sync_replicated_gradients
from .objective import state_loss, state_metrics
from .tracking import Tracker
from .visual import VisualSampler
from .optim import (
    ModuleEMA,
    TrainableSet,
    build_optimizer,
    build_trainable,
    clip_by_module,
    clip_grad_norm_,
    group_grad_norms,
    lr_lambda,
)


def trajectory_horizon(step: int, max_steps: int, start_frame: int, ramp_fraction: float) -> int:
    """Farthest frame at ``step``: ``start_frame`` growing linearly to 157 over ``ramp_fraction * max_steps``."""

    last = H3_PIXEL_FRAMES - 1
    if start_frame >= last or ramp_fraction <= 0.0:
        return last
    progress = min(1.0, step / (ramp_fraction * max_steps))
    return int(round(start_frame + progress * (last - start_frame)))


def build_predictor(config: RunConfig, device: torch.device) -> tuple[TrajectoryPredictor, torch.nn.Module | None, dict[str, Any]]:
    j = config.jepa
    encoder, core, receipt = load_b_models(
        config.paths.vjepa_b_checkpoint, load_predictor_weights=j.predictor_init == "pretrained"
    )
    predictor = TrajectoryPredictor(
        core,
        camera_hidden=j.camera_hidden,
        time_hidden=j.time_hidden,
        time_periods=j.time_periods,
        use_plucker=j.use_plucker,
        mask_index=j.mask_index,
        checkpoint_blocks=j.predictor_checkpointing,
        modality="image" if j.context_mode == "image" else "video",
        temporal_causal=j.temporal_causal,
    ).to(device=device, dtype=torch.float32)
    receipt["temporal_causal"] = j.temporal_causal
    keep_encoder = j.context_source == "online"
    encoder = encoder.to(device=device) if keep_encoder else None
    receipt["predictor_init"] = j.predictor_init
    return predictor, encoder, receipt


class FrozenHashAudit:
    def __init__(self, modules: list[torch.nn.Module], limit: int = 8) -> None:
        self.params: list[tuple[str, torch.nn.Parameter]] = []
        for module in modules:
            if module is None:
                continue
            for name, p in module.named_parameters():
                if not p.requires_grad and p.numel() > 0:
                    self.params.append((name, p))
        stride = max(1, len(self.params) // limit)
        self.params = self.params[::stride][:limit]
        self.reference = {name: tensor_digest(p) for name, p in self.params}

    def check(self) -> None:
        for name, p in self.params:
            if p.requires_grad or tensor_digest(p) != self.reference[name]:
                raise RuntimeError(f"frozen parameter {name} changed or became trainable")


class Trainer:
    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.stage = config.train.stage
        uses_h3 = self.stage in ("p10", "p30")
        self.sparse = uses_h3 and config.render.mode == "sparse"
        self.use_descriptors = self.sparse and bridge_descriptor_dim(config) > 0
        self.topo: Topology = init_distributed(config.h3.sequence_parallel_size if uses_h3 else 1)
        self.device = torch.device("cuda", self.topo.local_rank)
        self.run_dir = Path(config.runtime.output_dir)
        if not str(config.runtime.output_dir):
            raise ValueError("runtime.output_dir is required")
        self.log = JsonlLogger(self.run_dir / "train-events.jsonl" if self.topo.is_main else None)
        if self.topo.is_main:
            save_resolved(config, self.run_dir)
            atomic_write_json(self.run_dir / "environment-report.json", environment_report())
            atomic_write_json(self.run_dir / "source-lock.json", upstream_lock())
        barrier()
        self.tracker = Tracker(config, self.run_dir, is_main=self.topo.is_main)
        torch.manual_seed(config.train.seed)
        np.random.seed(config.train.seed)
        random.seed(config.train.seed)

        rows = select_rows(config, config.data.train_split)
        self.dataset = StoreDataset(config, rows, kind="h3" if uses_h3 else "jepa")
        self.sampler = ResumableShardSampler(
            len(self.dataset), dp_rank=self.topo.dp_rank, dp_world=self.topo.dp_world, seed=config.data.seed
        )
        workers = int(config.data.num_workers)
        self.loader = DataLoader(
            self.dataset,
            batch_size=config.train.micro_batch_size,
            sampler=self.sampler,
            num_workers=workers,
            collate_fn=collate_single if uses_h3 else collate_jepa,
            pin_memory=True,
            persistent_workers=workers > 0,
            prefetch_factor=2 if workers > 0 else None,
        )
        self.val_rows = []
        if config.train.eval_every:
            try:
                self.val_rows = select_rows(config, config.data.val_split)[: max(1, config.train.eval_samples)]
            except ValueError:
                self.val_rows = []
        self.query_candidates: list[int] = []
        self.eval_query_frames: list[int] = []
        if self.sparse:
            self._setup_queries(rows)

        self.receipts: dict[str, Any] = {}
        self.predictor = self.encoder = None
        if self.stage in ("p20", "p30"):
            self.predictor, self.encoder, self.receipts["vjepa_b"] = build_predictor(config, self.device)
            if config.train.init_predictor_from:
                ckpt.check_predictor_variant(config.train.init_predictor_from, config.jepa.temporal_causal)
                state = ckpt.load_module_weights(config.train.init_predictor_from, "trajectory_predictor")
                self.predictor.load_state_dict(state, strict=True)
                self.receipts["init_predictor_from"] = config.train.init_predictor_from
            broadcast_parameters(self.predictor)
        self.bundle = self.core = None
        if uses_h3:
            from safetensors.torch import load_file

            from ..data.store import SampleStore
            from ..models.core import JepaH3Core
            from ..models.h3_loader import load_frozen_h3

            self.bundle = load_frozen_h3(config, local_rank=self.topo.local_rank, with_bridges=True)
            self.receipts["h3"] = self.bundle.receipts
            if config.train.init_bridges_from:
                state = ckpt.load_module_weights(config.train.init_bridges_from, "state_bridges")
                fresh = self.bundle.bridges.load_compatible(state)
                self.receipts["init_bridges_from"] = config.train.init_bridges_from
                self.receipts["init_bridges_fresh_modules"] = sorted({k.split(".")[0] for k in fresh})
            silence_path = SampleStore(config.data.store_root or config.paths.store_root).silence_path
            silence = load_file(str(silence_path))["silence_158f"]
            self.core = JepaH3Core(
                self.bundle.model,
                silence,
                self.device,
                video_shift=config.h3.video_shift,
                audio_shift=config.h3.audio_shift,
                anchor_time=config.h3.anchor_noise_time,
                xattn_planes=config.bridge.xattn_planes,
            )
        bridges = self.bundle.bridges if self.bundle is not None else None
        self.trainable: TrainableSet = build_trainable(self.stage, predictor=self.predictor, bridges=bridges)
        if self.stage == "p10" and self.predictor is not None:
            self.predictor.requires_grad_(False)
        counts = self.trainable.counts()
        total = sum(counts.values())
        if total > config.train.max_trainable_parameters:
            raise RuntimeError(f"{total:,} trainable parameters exceed the review limit {config.train.max_trainable_parameters:,}")
        self._audit_trainable()
        self.frozen_audit = FrozenHashAudit([self.bundle.model if self.bundle else None, self.encoder])
        self.optimizer = build_optimizer(self.trainable, config.train)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda(config.train))
        self.ema = ModuleEMA(self.trainable, config.train.ema_decay)
        self.global_step = 0
        self.samples_consumed = 0
        torch.cuda.manual_seed(config.train.seed + 7777 * self.topo.dp_rank)
        self._maybe_resume()
        self.sampler.seek(self.samples_consumed)
        sample_rows: list[dict[str, Any]] = []
        if config.train.sample_every or config.train.sample_steps:
            try:
                sample_rows = select_rows(config, config.data.val_split)
            except ValueError:
                sample_rows = []
        self.visual = VisualSampler(self, sample_rows)
        if (config.train.sample_every or config.train.sample_steps) and not self.visual.enabled:
            self.log.log("visual_samples_disabled", reason="no val rows" if not sample_rows else "render.mode must be sparse for H3 stages")
        if self.topo.is_main:
            atomic_write_json(
                self.run_dir / "trainable-parameters.json",
                {"stage": self.stage, "groups": counts, "total": total, "receipts": self.receipts},
            )
            atomic_write_json(
                self.run_dir / "tensor-contract.json",
                {
                    "state_pred": [config.train.micro_batch_size, JEPA_PLANES, JEPA_TOKENS_PER_PLANE, STATE_DIM],
                    "render_mode": config.render.mode,
                    "h3_target_rows": H3_ROWS_PER_LATENT if self.sparse else H3_TARGET_ROWS,
                    "queries_per_sample": config.render.queries_per_sample if self.sparse else None,
                    "query_frames": self.query_candidates if self.sparse else None,
                    "bridge_aligned_layers": list(config.bridge.aligned_layers),
                    "bridge_xattn_layers": list(config.bridge.xattn_layers),
                    "topology": self.topo.__dict__,
                    "logical_global_batch": self.topo.dp_world * config.train.micro_batch_size * config.train.gradient_accumulation_steps,
                },
            )
        self.log.log(
            "train_start",
            stage=self.stage,
            topology=self.topo.__dict__,
            trainable=counts,
            samples=len(self.dataset),
            resume_step=self.global_step,
        )
        self.tracker.summary(
            {
                "trainable_parameters": total,
                "train_samples": len(self.dataset),
                "logical_global_batch": self.topo.dp_world * config.train.micro_batch_size * config.train.gradient_accumulation_steps,
                "sample_clips": [r["sample_id"] for r in self.visual.rows] if self.visual.enabled else [],
            }
        )

    # ------------------------------------------------------------------ setup helpers

    def _audit_trainable(self) -> None:
        allowed = {id(p) for p in self.trainable.parameters}
        modules = [m for m in (self.bundle.model if self.bundle else None, self.encoder) if m is not None]
        for module in modules:
            for name, p in module.named_parameters():
                if p.requires_grad and id(p) not in allowed:
                    raise RuntimeError(f"non-whitelisted parameter requires grad: {name}")
        if self.stage == "p10" and self.predictor is not None:
            if any(p.requires_grad for p in self.predictor.parameters()):
                raise RuntimeError("P10 must not train the predictor")

    def _modules(self) -> dict[str, torch.nn.Module]:
        out: dict[str, torch.nn.Module] = {}
        if self.predictor is not None:
            out["trajectory_predictor"] = self.predictor
        if self.bundle is not None and self.bundle.bridges is not None:
            out["state_bridges"] = self.bundle.bridges
        return out

    def _maybe_resume(self) -> None:
        source = self.config.train.resume_from
        if not source:
            return
        path = ckpt.latest_checkpoint(self.run_dir) if source == "auto" else Path(source)
        if path is None:
            return
        meta = ckpt.read_meta(path)
        if meta.get("stage") != self.stage:
            raise RuntimeError(f"cannot resume stage {self.stage} from a {meta.get('stage')} checkpoint")
        if self.predictor is not None:
            ckpt.check_predictor_variant(path, self.config.jepa.temporal_causal)
        modules = torch.load(str(path / "modules.pt"), map_location="cpu", weights_only=True)
        for name, module in self._modules().items():
            module.load_state_dict(modules[name], strict=True)
        self.optimizer.load_state_dict(torch.load(str(path / "optimizer.pt"), map_location="cpu", weights_only=True))
        self.scheduler.load_state_dict(torch.load(str(path / "scheduler.pt"), map_location="cpu", weights_only=True))
        self.ema.load_state_dict(torch.load(str(path / "ema.pt"), map_location="cpu", weights_only=True), self.device)
        states = torch.load(str(path / "rank_state.pt"), map_location="cpu", weights_only=False)
        if len(states) != self.topo.world:
            self.log.log("resume_topology_changed", saved=len(states), now=self.topo.world, exact=False)
            self.samples_consumed = int(states[0]["samples_consumed"])
        else:
            self.samples_consumed = ckpt.restore_rank_state(states[self.topo.rank])
        self.global_step = int(meta["step"])
        self.log.log("resumed", path=str(path), step=self.global_step)

    # ------------------------------------------------------------------ forward pieces

    def _context(self, batch: dict[str, Any]) -> torch.Tensor:
        if self.config.jepa.context_source == "online":
            image = normalize_uint8_384(batch["first_384"].to(self.device))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                context = encode_context(self.encoder, image, self.config.jepa.context_mode)
            return context.float().clone()
        return batch["context_b"].to(self.device, non_blocking=True).float()

    def _predict(self, batch: dict[str, Any], num_planes: int | None = None) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.predictor(
                self._context(batch),
                batch["plane_vectors"].to(self.device, non_blocking=True),
                batch["plucker"].to(self.device, non_blocking=True),
                batch["time_feats"].to(self.device, non_blocking=True),
                num_planes=num_planes,
            )

    def oracle_probability(self) -> float:
        cfg = self.config.train
        horizon = cfg.oracle_decay_fraction * cfg.max_steps
        if horizon <= 0:
            return 0.0
        return cfg.oracle_prob_start * max(0.0, 1.0 - self.global_step / horizon)

    def _use_oracle(self, micro: int) -> bool:
        p = self.oracle_probability()
        if p <= 0:
            return False
        rng = random.Random(hash((self.config.train.seed, self.global_step, micro, self.topo.dp_rank)) & 0xFFFFFFFF)
        return rng.random() < p

    def _noise_seed(self, micro: int) -> int | None:
        fixed = self.config.train.fixed_noise_seed
        if fixed < 0:
            return None
        return int(fixed + 1_000_003 * self.topo.dp_rank + micro)

    def _setup_queries(self, rows: list[dict[str, Any]]) -> None:
        """Candidate observation frames; frames off the chunk starts need every sample's frame latents."""

        r = self.config.render
        self.query_candidates = list(range(1, H3_PIXEL_FRAMES)) if r.all_frames else [int(f) for f in r.query_frames]
        starts = set(chunk_start_frames().tolist())
        needs_frames = any(f not in starts for f in self.query_candidates)
        local = (
            frames_available(self.config, rows) if needs_frames else True,
            frames_available(self.config, self.val_rows) if self.val_rows else False,
        )
        # Every rank must run the same queries (FSDP collectives): combine the per-rank file checks.
        parts = [local]
        if torch.distributed.is_initialized():
            parts = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(parts, local)
        train_frames, val_frames = all(p[0] for p in parts), all(p[1] for p in parts)
        if not train_frames:
            raise RuntimeError("query frames off the chunk starts need frames.safetensors for every sample (prepare --stage frames)")
        self.eval_query_frames = [int(f) for f in r.eval_frames if f in starts or val_frames]
        dropped = [int(f) for f in r.eval_frames if int(f) not in self.eval_query_frames]
        if dropped:
            self.log.log("eval_frames_without_targets", frames=dropped, hint="prepare --stage frames for the val samples")

    def observation_horizon(self) -> int:
        """Farthest observed / supervised frame at this step (trajectory-horizon curriculum, resumable)."""

        cfg = self.config.train
        return trajectory_horizon(self.global_step, cfg.max_steps, cfg.horizon_start_frame, cfg.horizon_ramp_fraction)

    def _horizon_valid(self, valid: torch.Tensor) -> torch.Tensor:
        """State-loss mask limited to the JEPA planes within the current horizon."""

        horizon = self.observation_horizon()
        if horizon >= H3_PIXEL_FRAMES - 1:
            return valid
        planes = torch.from_numpy(jepa_plane_center_frames()[: valid.shape[1]] <= horizon + 1e-6).to(valid.device)
        return valid & planes[None, :, None]

    def _state_planes(self, frames: list[int] | None = None) -> int:
        """Leading planes the predictor must compute this step.

        Only a plane-causal predictor may stop early (its first planes do not read the later ones,
        so they and their gradients equal the full prediction's); it computes the planes in the
        horizon plus those the step's observations read. A bidirectional predictor computes all 32.
        """

        if self.predictor is None or not self.config.jepa.temporal_causal:
            return JEPA_PLANES
        planes = int((jepa_plane_center_frames() <= self.observation_horizon() + 1e-6).sum())
        if frames:
            if self.config.bridge.read_scope != "local":
                return JEPA_PLANES
            centers = np.concatenate([render_query(f).center_frames() for f in frames])
            planes = max(planes, planes_needed(centers, self.config.bridge.xattn_planes))
        return min(planes, JEPA_PLANES)

    def _query_frames(self, micro: int) -> list[int]:
        """Deterministic (resumable) observation frames of one micro-step on this rank.

        Only frames within the current horizon are drawn. Stratified: the candidates are cut into
        ``queries_per_sample`` consecutive segments and one frame is drawn from each.
        """

        r = self.config.render
        horizon = self.observation_horizon()
        candidates = [f for f in self.query_candidates if f <= horizon] or [min(self.query_candidates)]
        rng = random.Random(stable_seed("query", self.config.train.seed, self.global_step, micro, self.topo.dp_rank))
        return draw_observation_frames(candidates, r.queries_per_sample, rng, stratified=r.stratified)

    def _descriptor(self, fps: float) -> tuple[float, Any] | None:
        return (float(fps), tuple(self.config.jepa.time_periods)) if self.use_descriptors else None

    def _sparse_flow_backward(
        self,
        batch: dict[str, Any],
        h3_batch: Any,
        packet: Any,
        micro: int,
        stats: dict[str, float],
        scale: float,
        frames: list[int],
    ) -> float:
        """Mean flow loss over independent single-frame queries sharing one state, back-propagated per query.

        ``packet.state`` must be a leaf or carry no gradient: each query's H3 graph is freed by its own
        backward, and the gradient w.r.t. the shared state accumulates in ``packet.state.grad``.
        A non-finite loss is not raised here: it makes the all-reduced gradients non-finite on every
        rank, so all ranks stop together at the gradient check.
        """

        values, video_t = [], 0.0
        for q, frame in enumerate(frames):
            slots = render_query(frame, self.config.render.rope_start)
            query = make_sparse_query(
                batch["h3_tensors"], slots, with_targets=True, frames_path=batch["frames_path"], descriptor=self._descriptor(batch["fps"])
            )
            fm = self.core.flow_loss(h3_batch, state=packet, noise_seed=self._noise_seed(micro * len(frames) + q), query=query)
            (fm.video * (scale / len(frames))).backward()
            values.append(float(fm.video))
            video_t = fm.video_t
        stats.update(video_t=video_t, query_frame=float(np.mean(frames)))
        return float(np.mean(values))

    def micro_step(self, batch: dict[str, Any], micro: int, grad_accum: int) -> dict[str, float]:
        cfg = self.config.train
        stats: dict[str, float] = {}
        teacher = batch["teacher"].to(self.device, non_blocking=True)
        valid = batch["teacher_valid"].to(self.device, non_blocking=True)
        times = batch["jepa_times"].to(self.device, non_blocking=True)
        scale = 1.0 / (grad_accum * self.topo.sp_size)
        stats["horizon"] = float(self.observation_horizon())
        if self.stage == "p20":
            planes = self._state_planes()
            pred = self._predict(batch, planes)
            sl = state_loss(pred, teacher[:, :planes], self._horizon_valid(valid[:, :planes]),
                            context_weight=cfg.context_loss_weight, beta=cfg.smooth_l1_beta)
            (sl.total * scale).backward()
            stats.update(state_loss=float(sl.total), state_future=float(sl.future), state_context=float(sl.context))
            return stats
        h3_batch = to_h3_batch(batch["sample_id"][0], batch["h3_tensors"], batch["fps"])
        frames = self._query_frames(micro) if self.sparse else []
        total = None
        if self.stage == "p10":
            packet = oracle_packet(teacher, valid, times)
            stats["oracle"] = 1.0
        else:
            planes = self._state_planes(frames) if self.sparse else JEPA_PLANES
            teacher, valid, times = teacher[:, :planes], valid[:, :planes], times[:, :planes]
            pred = self._predict(batch, planes)
            sl = state_loss(pred, teacher, self._horizon_valid(valid), context_weight=cfg.context_loss_weight, beta=cfg.smooth_l1_beta)
            use_oracle = self._use_oracle(micro)
            packet = oracle_packet(teacher, valid, times) if use_oracle else predicted_packet(pred, valid, times)
            total = cfg.lambda_state * sl.total
            stats.update(state_loss=float(sl.total), state_future=float(sl.future), oracle=float(use_oracle))
        if self.sparse:
            # Queries read a detached leaf of the state; their accumulated gradient is pushed through
            # the predictor once, together with the state loss.
            leaf = packet.state.detach().requires_grad_(True) if packet.state.requires_grad else None
            render_packet = packet if leaf is None else dataclasses.replace(packet, state=leaf)
            stats.update(fm_loss=self._sparse_flow_backward(batch, h3_batch, render_packet, micro, stats, scale, frames))
            outputs, grads = [], []
            if total is not None:
                outputs.append(total * scale)
                grads.append(None)
            if leaf is not None and leaf.grad is not None:
                outputs.append(packet.state)
                grads.append(leaf.grad)
            if outputs:
                torch.autograd.backward(outputs, grads)
            return stats
        fm = self.core.flow_loss(h3_batch, state=packet, noise_seed=self._noise_seed(micro))
        total = fm.video if total is None else fm.video + total
        (total * scale).backward()
        stats.update(fm_loss=float(fm.video), video_t=fm.video_t)
        return stats

    # ------------------------------------------------------------------ evaluation during training

    @torch.no_grad()
    def quick_eval(self) -> dict[str, float]:
        if not self.val_rows:
            return {}
        was = [m.training for m in self._modules().values()]
        for m in self._modules().values():
            m.eval()
        dataset = StoreDataset(self.config, self.val_rows, kind=self.dataset.kind)
        results: dict[str, list[float]] = {}
        # FSDP shards the frozen base over all ranks: every rank must run the same
        # number of forwards, so the per-rank loop is padded and padding is not counted.
        rounds = -(-len(dataset) // self.topo.dp_world)
        for r in range(rounds):
            slot = r * self.topo.dp_world + self.topo.dp_rank
            counted = slot < len(dataset)
            index = slot % len(dataset)
            item = (collate_single if self.dataset.kind == "h3" else collate_jepa)([dataset[index]])
            teacher = item["teacher"].to(self.device)
            valid = item["teacher_valid"].to(self.device)
            times = item["jepa_times"].to(self.device)
            record: dict[str, float] = {}
            if self.predictor is not None:
                pred = self._predict(item)
                record.update(state_metrics(pred, teacher))
            if self.core is not None:
                h3_batch = to_h3_batch(item["sample_id"][0], item["h3_tensors"], item["fps"])
                seed = 424242 + index
                packet = oracle_packet(teacher, valid, times) if self.stage == "p10" else predicted_packet(pred, valid, times)
                if not self.sparse:
                    base = float(self.core.flow_loss(h3_batch, state=None, noise_seed=seed).video)
                    bridged = float(self.core.flow_loss(h3_batch, state=packet, noise_seed=seed).video)
                    record.update(val_fm_bypass=base, val_fm_bridged=bridged, val_fm_gain=base - bridged)
                elif self.eval_query_frames:
                    gains = []
                    for frame in self.eval_query_frames:
                        slots = render_query(frame, self.config.render.rope_start)
                        query = make_sparse_query(
                            item["h3_tensors"], slots, with_targets=True, frames_path=item["frames_path"], descriptor=self._descriptor(item["fps"])
                        )
                        base = float(self.core.flow_loss(h3_batch, state=None, noise_seed=seed + frame, query=query).video)
                        bridged = float(self.core.flow_loss(h3_batch, state=packet, noise_seed=seed + frame, query=query).video)
                        record[f"val_fm_gain_f{frame}"] = base - bridged
                        gains.append((base, bridged))
                    record.update(
                        val_fm_bypass=float(np.mean([g[0] for g in gains])),
                        val_fm_bridged=float(np.mean([g[1] for g in gains])),
                        val_fm_gain=float(np.mean([g[0] - g[1] for g in gains])),
                    )
            if counted:
                for k, v in record.items():
                    results.setdefault(k, []).append(v)
            keys = sorted(record)
        for m, flag in zip(self._modules().values(), was):
            m.train(flag)
        return {k: self._reduce_mean(results.get(k, [])) for k in keys}

    def _reduce_mean(self, values: list[float]) -> float:
        stats = torch.tensor([float(sum(values)), float(len(values))], device=self.device, dtype=torch.float64)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats)
        return float(stats[0] / stats[1].clamp_min(1.0))

    def visual_samples(self) -> None:
        """Render the fixed sample clips (EMA weights by default) and log grids + metrics."""

        started = time.time()
        modules = list(self._modules().values())
        was = [m.training for m in modules]
        for m in modules:
            m.eval()
        backup = self.ema.copy_to(self.trainable) if self.config.train.sample_weights == "ema" else None
        try:
            local, images = self.visual.run(self.global_step, self.run_dir / "samples" / f"step-{self.global_step:06d}")
        finally:
            if backup is not None:
                self.ema.restore(self.trainable, backup)
            for m, flag in zip(modules, was):
                m.train(flag)
        metrics: dict[str, float] = {}
        for key in self.visual.metric_keys():
            values = local.get(key, [])
            stats = torch.tensor([float(sum(values)), float(len(values))], device=self.device, dtype=torch.float64)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(stats)
            if stats[1] > 0:
                metrics[key] = float(stats[0] / stats[1])
        gathered: list[Any] = [images]
        if torch.distributed.is_initialized():
            gathered = [None] * self.topo.world
            torch.distributed.all_gather_object(gathered, images)
        images = [x for part in gathered for x in part]
        self.log.log(
            "visual_samples",
            step=self.global_step,
            seconds=round(time.time() - started, 1),
            weights=self.config.train.sample_weights,
            images=[path for _, path, _ in images],
            **metrics,
        )
        self.tracker.log(metrics, step=self.global_step, prefix="sample")
        self.tracker.images({key: (path, caption) for key, path, caption in images}, step=self.global_step)

    # ------------------------------------------------------------------ main loop

    def save(self) -> None:
        backup = self.ema.copy_to(self.trainable)
        modules_ema = {name: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for name, m in self._modules().items()}
        self.ema.restore(self.trainable, backup)
        meta = {
            "stage": self.stage,
            "oracle_only": self.stage == "p10",
            "render_mode": self.config.render.mode if self.stage in ("p10", "p30") else None,
            "config_digest": self.config.digest(),
            "trainable": self.trainable.counts(),
            "receipts": self.receipts,
            "topology": self.topo.__dict__,
            "upstream": upstream_lock() if self.topo.is_main else None,
        }
        path = ckpt.save_checkpoint(
            self.run_dir,
            step=self.global_step,
            modules=self._modules(),
            modules_ema=modules_ema,
            ema_state=self.ema.state_dict(),
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            local_rank_state=ckpt.rank_state(self.samples_consumed),
            meta=meta,
            keep_last=self.config.train.keep_last,
            is_main=self.topo.is_main,
        )
        self.log.log("checkpoint", step=self.global_step, path=str(path) if path else None)

    def train(self) -> None:
        cfg = self.config.train
        grad_accum = int(cfg.gradient_accumulation_steps)
        iterator = iter(self.loader)
        for m in self._modules().values():
            m.train()
        if self.global_step == 0 and self.visual.due(0):
            self.visual_samples()
        while self.global_step < cfg.max_steps:
            started = time.time()
            torch.cuda.reset_peak_memory_stats(self.device)
            stats_acc: dict[str, list[float]] = {}
            sample_ids: list[str] = []
            for micro in range(grad_accum):
                batch = next(iterator)
                self.samples_consumed += len(batch["sample_id"])
                sample_ids.extend(batch["sample_id"])
                for k, v in self.micro_step(batch, micro, grad_accum).items():
                    stats_acc.setdefault(k, []).append(v)
            for p in self.trainable.parameters:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            sync_replicated_gradients(self.trainable.parameters)
            gnorms = group_grad_norms(self.trainable)
            first_step_grads = None
            if self.global_step < 2 and self.stage in ("p10", "p30"):
                first_step_grads = bridge_grad_report(
                    self.bundle.bridges if self.bundle else None,
                    self.predictor if self.stage == "p30" else None,
                )
            if cfg.grad_clip_scope == "module":
                finite, norm = clip_by_module(self.trainable, cfg.grad_clip)
            else:
                finite, norm = clip_grad_norm_(self.trainable.parameters, cfg.grad_clip)
            if not finite:
                raise FloatingPointError(f"non-finite gradient norm at step {self.global_step}")
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.ema.update(self.trainable)
            self.global_step += 1
            if cfg.empty_cache_every and self.global_step % cfg.empty_cache_every == 0:
                torch.cuda.empty_cache()
            if cfg.audit_frozen_every and self.global_step % cfg.audit_frozen_every == 0:
                self.frozen_audit.check()
            if self.global_step % cfg.log_every == 0 or self.global_step == 1:
                record = {k: all_reduce_mean(float(np.mean(v)), self.device) for k, v in stats_acc.items()}
                extra: dict[str, Any] = {}
                if self.bundle is not None and self.bundle.bridges is not None:
                    extra["bridge_out_norms"] = self.bundle.bridges.output_weight_norms()
                if first_step_grads is not None:
                    extra["gradient_path"] = first_step_grads
                lrs = [g["lr"] for g in self.optimizer.param_groups][:4]
                step_seconds = round(time.time() - started, 3)
                peak_mem = round(torch.cuda.max_memory_allocated(self.device) / 2**30, 2)
                self.log.log(
                    "train_step",
                    step=self.global_step,
                    lr=lrs,
                    grad_norm=norm,
                    group_grad_norms=gnorms,
                    oracle_prob=self.oracle_probability() if self.stage == "p30" else None,
                    sample_ids=sample_ids[:4],
                    step_seconds=step_seconds,
                    peak_mem_gib=peak_mem,
                    **record,
                    **extra,
                )
                self.tracker.log(
                    {
                        **record,
                        "grad_norm": norm,
                        "lr": lrs,
                        "oracle_prob": self.oracle_probability() if self.stage == "p30" else None,
                        "step_seconds": step_seconds,
                        "peak_mem_gib": peak_mem,
                        "samples_consumed": self.samples_consumed,
                    },
                    step=self.global_step,
                    prefix="train",
                )
                self.tracker.log({"group_grad_norm": gnorms, **extra}, step=self.global_step, prefix="diag")
            if cfg.eval_every and self.global_step % cfg.eval_every == 0:
                metrics = self.quick_eval()
                self.log.log("eval", step=self.global_step, **metrics)
                self.tracker.log(metrics, step=self.global_step, prefix="val")
            if self.visual.due(self.global_step):
                self.visual_samples()
            if cfg.save_every and self.global_step % cfg.save_every == 0:
                self.save()
        if not (cfg.save_every and self.global_step % cfg.save_every == 0):
            self.save()
        self.frozen_audit.check()
        self.log.log("train_done", step=self.global_step)


def bridge_grad_report(bridges: torch.nn.Module | None, predictor: torch.nn.Module | None) -> dict[str, float]:
    """Gradient norms by functional part (T03: step 1 only output layers, step 2 everything)."""

    def norm(params: list[torch.nn.Parameter]) -> float:
        grads = [p.grad.float().norm() for p in params if p.grad is not None]
        return float(torch.linalg.vector_norm(torch.stack(grads))) if grads else 0.0

    report: dict[str, float] = {}
    if bridges is not None:
        named = dict(bridges.named_parameters())
        # zero-initialised output layers: every ``*.out`` plus the descriptor modulation head
        is_out = {n: ".out." in n or n.startswith("desc_mlp.2.") for n in named}
        report["bridge_out"] = norm([p for n, p in named.items() if is_out[n]])
        report["bridge_inner"] = norm([p for n, p in named.items() if not is_out[n]])
    if predictor is not None:
        report["predictor_core"] = norm(list(predictor.state_predictor.parameters()))
        report["predictor_adapters"] = norm(list(predictor.camera_adapter.parameters()) + list(predictor.time_adapter.parameters()))
    return report


def run_training(config: RunConfig) -> int:
    trainer = Trainer(config)
    try:
        trainer.train()
    except BaseException:
        trainer.tracker.finish(exit_code=1)
        raise
    trainer.tracker.finish()
    barrier()
    return 0
