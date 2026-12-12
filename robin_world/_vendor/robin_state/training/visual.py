"""Visual samples during training: fixed held-out clips rendered at chosen steps.

H3 stages (sparse): each sample frame is its own query, rendered without a state (frozen H3
baseline, rendered once and cached) and with the stage's state (oracle for P10, predicted for
P30). Every clip gets a grid ``GT (VAE) / baseline / state`` × ``I0 + frames``, written to
``<run>/samples/step-XXXXXX/<sample_id>.png``, plus latent-MSE / PSNR against the ground-truth
latent decoded through the same VAE window. P20 (no H3): PCA strips of teacher vs predicted
states. All ranks render in lockstep (the frozen H3 is FSDP-sharded); only real slots are decoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ..data.dataset import StoreDataset, collate_jepa, collate_single, to_h3_batch
from ..contracts import H3_PIXEL_FRAMES
from ..data.store import SampleStore
from ..models.sparse import decode_slot_latents, frame_query, load_frame_latents, make_sparse_query, render_query, to_uint8_frames
from ..models.state import oracle_packet, predicted_packet
from ..evaluation.viz import labelled_grid, save_png, state_pca_strip

if TYPE_CHECKING:
    from .trainer import Trainer

SAMPLE_SEED = 424242


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) / 255.0 - b.astype(np.float32) / 255.0) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-10)))


class VisualSampler:
    def __init__(self, trainer: "Trainer", rows: list[dict[str, Any]]) -> None:
        cfg = trainer.config.train
        self.t = trainer
        self.rows = rows[: cfg.sample_count]
        self.steps = {int(s) for s in cfg.sample_steps}
        self.every = int(cfg.sample_every)
        self.frames = [int(f) for f in (cfg.sample_frames or trainer.config.render.eval_frames)]
        self.native = dict(zip(self.frames, frame_query(self.frames).native))
        self.store = SampleStore(trainer.config.data.store_root or trainer.config.paths.store_root)
        self.renders = trainer.core is not None
        self.supported = (not self.renders) or trainer.sparse
        self._vae = None
        # per dataset index: GT / baseline images and baseline metrics (H3 frozen, fixed seed → reusable)
        self._cache: dict[int, dict[str, Any]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.rows) and self.supported and (self.every > 0 or bool(self.steps))

    def due(self, step: int) -> bool:
        return self.enabled and (step in self.steps or (self.every > 0 and step > 0 and step % self.every == 0))

    def metric_keys(self) -> list[str]:
        if not self.renders:
            return []
        keys = []
        for f in self.frames:
            keys += [f"psnr_f{f}/baseline", f"psnr_f{f}/state", f"latent_mse_f{f}/baseline", f"latent_mse_f{f}/state"]
        return keys + ["psnr/baseline", "psnr/state", "psnr/gain", "latent_mse/baseline", "latent_mse/state"]

    # ------------------------------------------------------------------ helpers

    def vae(self) -> Any:
        if self._vae is None:
            from diffusers import AutoencoderKLMiniMaxH3

            self._vae = AutoencoderKLMiniMaxH3.from_pretrained(
                self.t.config.paths.h3_model_root, subfolder="vae", torch_dtype=torch.float32
            ).eval().requires_grad_(False)
        return self._vae.to(self.t.device)

    def _decode(self, latent: torch.Tensor) -> np.ndarray:
        """``[24,48,84]`` slot latent → uint8 ``[768,1344,3]`` (one VAE window, as served)."""

        return to_uint8_frames(decode_slot_latents(self.vae(), latent[None, :, None].float(), device=self.t.device))[0]

    def _targets(self, item: dict[str, Any]) -> dict[int, torch.Tensor]:
        gt = item["h3_tensors"]["target_latents"]
        gt = gt[0] if gt.ndim == 5 else gt
        targets = {f: gt[:, n].float() for f, n in self.native.items() if n >= 0}
        off = [f for f, n in self.native.items() if n < 0]
        if off and item.get("frames_path"):
            targets.update(zip(off, load_frame_latents(item["frames_path"], off).float().unbind(1)))
        return targets

    def _render(self, item: dict[str, Any], packet: Any, frame: int, seed: int) -> torch.Tensor:
        t = self.t
        query = make_sparse_query(
            item["h3_tensors"], render_query(frame, t.config.render.rope_start), with_targets=False, descriptor=t._descriptor(item["fps"])
        )
        out = t.core.sample_sparse(
            to_h3_batch(item["sample_id"][0], item["h3_tensors"], item["fps"]),
            query,
            world_seed=seed,
            num_inference_steps=t.config.train.sample_inference_steps,
            state=packet,
            video_shift=t.config.render.sparse_video_shift,
        )
        return out[0, :, 0].float().cpu()

    def _state(self, item: dict[str, Any]) -> tuple[Any, str]:
        t = self.t
        teacher = item["teacher"].to(t.device)
        valid = item["teacher_valid"].to(t.device)
        times = item["jepa_times"].to(t.device)
        if t.stage == "p10":
            return oracle_packet(teacher, valid, times), "oracle state"
        return predicted_packet(t._predict(item).float(), valid, times), "predicted state"

    def _first_frame(self, sample_id: str) -> np.ndarray | None:
        from PIL import Image

        path = self.store.sample(sample_id).first_frame
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) if path.is_file() else None

    def _camera_distances(self, item: dict[str, Any], frames: list[int]) -> dict[int, float]:
        """Camera translation of each activation frame relative to I0 (first-frame coordinates)."""

        from ..geometry.camera import relative_c2w

        c2w = item["h3_tensors"].get("camera_c2w")
        if c2w is None:
            return {}
        try:
            rel = relative_c2w(np.asarray(c2w.detach().cpu().double().numpy()))
        except Exception:
            return {}
        return {int(f): float(np.linalg.norm(rel[int(f), :3, 3])) for f in frames if int(f) < rel.shape[0]}

    # ------------------------------------------------------------------ main entry

    @torch.no_grad()
    def run(self, step: int, out_dir: Path) -> tuple[dict[str, list[float]], list[tuple[str, str, str]]]:
        """Render this rank's share of the sample clips → (per-key metric lists, [(key, png, caption)])."""

        t = self.t
        kind = "h3" if self.renders else "jepa"
        dataset = StoreDataset(t.config, self.rows, kind=kind)
        metrics: dict[str, list[float]] = {}
        images: list[tuple[str, str, str]] = []
        rounds = -(-len(dataset) // t.topo.dp_world)
        horizon = t.observation_horizon()
        for r in range(rounds):
            slot = r * t.topo.dp_world + t.topo.dp_rank
            counted = slot < len(dataset)
            index = slot % len(dataset)
            item = (collate_single if kind == "h3" else collate_jepa)([dataset[index]])
            sample_id = str(item["sample_id"][0])
            path = out_dir / f"{sample_id}.png"
            if not self.renders:
                if counted and t.topo.sp_rank == 0:
                    pred = t._predict(item).float()[0].cpu()
                    save_png(path, state_pca_strip({"teacher": item["teacher"][0].float(), "predicted": pred}))
                    images.append((f"samples/{sample_id}", str(path), f"{sample_id} | step {step} | rows: teacher, predicted"))
                continue
            seed = SAMPLE_SEED + index
            packet, label = self._state(item)
            # Every rank renders the baseline on the first event only (same decision on all ranks:
            # the slot assignment is fixed), so the FSDP forwards stay in lockstep.
            cache = self._cache.get(index)
            fresh = cache is None
            baseline = {f: self._render(item, None, f, seed) for f in self.frames} if fresh else None
            state = {f: self._render(item, packet, f, seed) for f in self.frames}
            if not counted or t.topo.sp_rank != 0:
                self._cache.setdefault(index, {})
                continue
            targets = self._targets(item)
            if fresh:
                cache = {
                    "gt": {f: self._decode(z) for f, z in targets.items()},
                    "baseline": {f: self._decode(z) for f, z in baseline.items()},
                    "baseline_mse": {f: float((baseline[f] - targets[f]).square().mean()) for f in targets},
                    "first": self._first_frame(sample_id),
                }
                self._cache[index] = cache
            images_state = {f: self._decode(z) for f, z in state.items()}
            record: dict[str, float] = {}
            for f in self.frames:
                if f not in targets:
                    continue
                record[f"psnr_f{f}/baseline"] = _psnr(cache["baseline"][f], cache["gt"][f])
                record[f"psnr_f{f}/state"] = _psnr(images_state[f], cache["gt"][f])
                record[f"latent_mse_f{f}/baseline"] = cache["baseline_mse"][f]
                record[f"latent_mse_f{f}/state"] = float((state[f] - targets[f]).square().mean())
            for name in ("psnr", "latent_mse"):
                for mode in ("baseline", "state"):
                    values = [v for k, v in record.items() if k.startswith(f"{name}_f") and k.endswith(f"/{mode}")]
                    if values:
                        record[f"{name}/{mode}"] = float(np.mean(values))
            if "psnr/state" in record:
                record["psnr/gain"] = record["psnr/state"] - record["psnr/baseline"]
            for k, v in record.items():
                metrics.setdefault(k, []).append(v)
            fps = float(item["fps"])
            cam_dist = self._camera_distances(item, self.frames)
            columns = ["I0\n(input frame)"]
            for f in self.frames:
                head = f"frame {f}/{H3_PIXEL_FRAMES - 1}\nt={f / fps:.2f}s  ({100 * f / (H3_PIXEL_FRAMES - 1):.0f}%)"
                if f in cam_dist:
                    head += f"\ncam {cam_dist[f]:.2f}"
                if f in record and f"psnr_f{f}/state" in record:
                    head += f"\nPSNR {record[f'psnr_f{f}/state']:.1f}/{record[f'psnr_f{f}/baseline']:.1f}dB"
                if f > horizon:
                    head += "\n(beyond horizon)"
                columns.append(head)
            rows = [
                ("GT\n(real frame)", [cache["first"]] + [cache["gt"].get(f) for f in self.frames]),
                ("Baseline\n(frozen H3,\nno state)", [None] + [cache["baseline"][f] for f in self.frames]),
                (f"Ours\n({label})", [None] + [images_state[f] for f in self.frames]),
            ]
            title = (
                f"{sample_id}  |  step {step}  |  P10-S single-frame activations on the camera trajectory"
                f"  |  horizon f{horizon}  |  mean PSNR ours {record.get('psnr/state', float('nan')):.2f} dB"
                f" vs baseline {record.get('psnr/baseline', float('nan')):.2f} dB (+{record.get('psnr/gain', float('nan')):.2f})"
            )
            labelled_grid(rows, columns, path, cell_w=384, title=title)
            caption = (
                f"{sample_id} | step {step} | horizon f{horizon} | each column is one independent single-frame query"
                f" | PSNR {label} {record.get('psnr/state', float('nan')):.2f} dB vs baseline {record.get('psnr/baseline', float('nan')):.2f} dB"
            )
            images.append((f"samples/{sample_id}", str(path), caption))
        if self._vae is not None:
            self._vae.to("cpu")
        torch.cuda.empty_cache()
        return metrics, images
