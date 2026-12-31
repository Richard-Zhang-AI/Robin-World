"""Train H3's understanding experts on camera understanding (roll / pitch / vertical FoV from one image).

    torchrun --nproc_per_node N -m spatialworld_r1_state.understanding.train --config configs/h3u_camera.yaml [--set key=value ...]

Understanding is split by the form of its output.  Discrete and linguistic outputs (camera values as text, scene,
reasoning) come from the text encoder's understanding stream; with ``dense_maps`` the diffusion transformer
(H3) also draws pixel-aligned maps (the camera field, …) of the image in its own understanding stream
(:mod:`.dense`).  One step runs both: the text encoder's pass 1 is H3's prompt encoding, so its layer-50 states
are the DiT's text rows.

Only expert parameters (and map embeddings) train; every rank holds the frozen models and gradients are averaged
with one bucketed all-reduce per step.  Every evaluation also re-runs fixed probes through both generation paths
and logs the largest deviation from the frozen models (must stay 0).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import shutil
import sys
import time
from datetime import timedelta
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .camera_text import QUESTIONS, answer_text, camera_metrics, height_metrics, parse_camera, parse_height
from .experts import experts_disabled
from .maps import camera_map, read_camera
from .model import IGNORE_INDEX, H3Understanding, chat_segment
from .cogt_sampling import RECIPE_NAME as MIXED_DEPTH_RECIPE, sample_mixed_maps
from .benchmarks import benchmark_metrics, geocalib_bench, to_full_image
from .puffin import CAM15M_TASKS, DEFAULT_TASKS, CameraMix, Puffin4M, PuffinCam15M, puffin_cam_height_bench, puffin_und
from .teacher import (
    DA3_ROOT,
    aligned_disparity_error,
    depth_image,
    image_depth,
    image_normals,
    normal_angle,
    normal_image,
    normals_from_depth,
    surface_valid,
)
from .visual import camera_overlay, map_panels

EVAL_HISTORY = 200


@dataclasses.dataclass
class UnderstandingConfig:
    h3_root: str = ""
    data_root: str = ""
    run_dir: str = ""
    expert_rank: int = 64
    expert_alpha: float = 64.0
    generation_layer: int = 50
    free_top_layers: bool = True
    checkpointing: bool = True
    checkpoint_stride: int = 1
    understanding_view: bool = False
    micro_batch: int = 16
    grad_accum: int = 1
    lr: float = 2.0e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 20000
    # Extending max_steps mid-run: from lr_extend_step the LR keeps the value it had under the old schedule
    # (max_steps = lr_extend_from) and cosine-decays from there to the floor at the new max_steps. 0 = off.
    lr_extend_step: int = 0
    lr_extend_from: int = 0
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    max_understanding_tokens: int = 448
    tasks: dict[str, float] = dataclasses.field(default_factory=lambda: dict(DEFAULT_TASKS))
    num_workers: int = 6
    seed: int = 0
    # Puffin-4M order across restarts: < 0 draws a fresh order from seed + start step at every (re)start; >= 0 keeps
    # the order drawn from data_seed and resumes it past the batches served since data_origin_step.
    data_seed: int = -1
    data_origin_step: int = 0
    # Data-parallel layout of the Puffin-4M streams; 0 = the GPU count.  A run on fewer GPUs (with grad_accum raised to
    # keep the global batch) can keep the layout of a larger one, each GPU carrying several ranks' streams.
    data_world: int = 0
    # Cam-15M stage: Puffin-Cam-15M at native aspect ratios with a fraction puffin_fraction of the batches from
    # Puffin-4M (the only reasoning answers; its tasks stay `tasks`).  Empty cam15m_root = Puffin-4M only.
    cam15m_root: str = ""
    cam15m_tasks: dict[str, float] = dataclasses.field(default_factory=lambda: dict(CAM15M_TASKS))
    puffin_fraction: float = 0.25
    # Consolidation sampling: cameras with |roll| < prior_level_roll and |pitch| < prior_level_pitch are always kept,
    # others with probability prior_keep_other (1 = off); a share zoom_prob of direct / caption samples get a centred
    # crop keeping zoom_min..zoom_max of the rows and columns (narrower vertical FoV, below the 20 deg label floor).
    prior_level_roll: float = 0.0
    prior_level_pitch: float = 0.0
    prior_keep_other: float = 1.0
    zoom_prob: float = 0.0
    zoom_min: float = 0.35
    zoom_max: float = 0.8
    log_every: int = 10
    eval_every: int = 1000
    eval_at_start: bool = False
    eval_images: int = 200
    eval_batch: int = 25
    eval_max_new_tokens: int = 320
    # Public benchmarks ("name:protocol", see benchmarks.py) evaluated in direct mode on eval_bench_images evenly
    # spaced images each.
    eval_bench: list[str] = dataclasses.field(default_factory=list)
    eval_bench_images: int = 250
    geocalib_root: str = ""
    save_every: int = 1000
    stop_step: int = 0
    keep_last: int = 3
    keep_every: int = 5000
    # Warm starts from checkpoint directories (fresh runs only): the text encoder's experts, the dense stream's state.
    init_experts: str = ""
    init_dense: str = ""
    lm_weight: float = 1.0
    # Dense stream in H3; empty = text-encoder-only training.
    dense_maps: list[str] = dataclasses.field(default_factory=list)
    stage0p5_checkpoint: str = ""
    attention_backend: str = "native"
    dense_rank: int = 64
    dense_alpha: float = 64.0
    dense_lr: float = 1.0e-4
    dense_embed_lr: float = 1.0e-3
    dense_weight: float = 1.0
    dense_shift: float = 3.0
    dense_rows: int = 0  # dense samples per image group of a micro-batch; 0 = all
    dense_maps_per_step: int = 0  # map types drawn jointly per image group, a random subset of dense_maps; 0 = all
    teacher_root: str = DA3_ROOT
    dense_checkpointing: bool = True
    dense_eval_images: int = 64
    dense_eval_steps: int = 20
    dense_min_surface: float = 0.05
    dense_loss_clip: float = 8.0
    # Geometry view: geometric encoders (dinov3; da3 = the depth teacher itself) also encode every understanding-view
    # image, through routed experts and a zero-initialised merger.  geometry_from_step is the step the view joined the
    # run; its warmup starts there.
    geometry_view: bool = False
    geometry_encoders: list[str] = dataclasses.field(default_factory=lambda: ["dinov3"])
    geometry_dinov3_root: str = ""
    geometry_rank: int = 32
    geometry_alpha: float = 32.0
    geometry_lr: float = 1.0e-4
    geometry_warmup: int = 500
    geometry_from_step: int = 0
    cogt_view: bool = False
    cogt_eval_steps: int = 4
    cogt_map_recipe: str = "joint4"
    cogt_map_recipe_core_sha256: str | None = None
    cogt_parent_map_cache: str | None = None
    cogt_lr: float = 1.0e-4
    sgf_view: bool = False
    vqa_fraction: float = 0.0
    vsi_manifest: str = ""
    covt_manifest: str = ""
    # Depth-map overfit. When set, this manifest replaces Puffin/VQA and the dense loss uses its ground truth.
    depth_manifest: str = ""
    # False keeps the loaded understanding experts frozen so a later stage updates only the dense head.
    train_experts: bool = True
    answer_decimals: int = 1
    wandb_smooth: float = 0.9
    wandb_mode: str = "online"
    wandb_project: str = "spatialworld-r1-state"
    wandb_entity: str = ""
    wandb_group: str = "h3-understanding"
    run_name: str = ""


def load_dataclass_config(cls: type, path: str | None, overrides: Sequence[str]) -> Any:
    """A config dataclass from a YAML file plus ``key=value`` overrides (values parsed as YAML)."""

    values: dict[str, Any] = {}
    if path:
        values.update(yaml.safe_load(Path(path).read_text()) or {})
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for item in overrides:
        key, _, raw = item.partition("=")
        if key not in fields:
            raise SystemExit(f"unknown config key {key!r}")
        values[key] = yaml.safe_load(raw)
    unknown = set(values) - set(fields)
    if unknown:
        raise SystemExit(f"unknown config keys {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | None, overrides: Sequence[str]) -> UnderstandingConfig:
    return load_dataclass_config(UnderstandingConfig, path, overrides)


def dense_frame(image: Image.Image) -> torch.Tensor:
    """uint8 (3, H, W) of an image resized to the nearest multiple of 32 per side (VAE stride x patch)."""

    width, height = image.size
    size = (max(32, round(width / 32) * 32), max(32, round(height / 32) * 32))
    if size != (width, height):
        image = image.resize(size, Image.BICUBIC)
    return torch.from_numpy(np.asarray(image.convert("RGB"))).permute(2, 0, 1).contiguous()


class CameraCollator:
    """Tokenises understanding segments and preprocesses images inside dataloader workers.

    With ``understanding_view`` every segment opens with an image block sized to its image, which the
    understanding stream fills with its own encoding of that image.  With ``dense`` the batch also carries the
    images as VAE frames and the cameras as tensors.
    """

    def __init__(self, h3_root: str, max_tokens: int, understanding_view: bool = False, dense: bool = False, decimals: int = 1) -> None:
        self.h3_root = Path(h3_root)
        self.max_tokens = int(max_tokens)
        self.understanding_view = bool(understanding_view)
        self.dense = bool(dense)
        self.decimals = int(decimals)
        self._tokenizer: Any = None
        self._processor: Any = None

    def _load(self) -> None:
        if self._tokenizer is None:
            from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

            self._tokenizer = Qwen2TokenizerFast.from_pretrained(str(self.h3_root / "tokenizer"))
            self._processor = Qwen3VLProcessor.from_pretrained(str(self.h3_root / "processor"))

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        self._load()
        convert = self._tokenizer.convert_tokens_to_ids
        vision = self._processor.image_processor(images=[s["image"] for s in samples], return_tensors="pt")
        grid = vision["image_grid_thw"]
        merged = (grid.prod(-1) // self._processor.image_processor.merge_size**2).tolist()
        rows, labels, tasks = [], [], []
        for sample, image_tokens in zip(samples, merged):
            task = sample["task"]
            if task == "vqa":
                ids, lab = chat_segment(self._tokenizer, sample["question"], sample["answer"])
            else:
                ids, lab = chat_segment(self._tokenizer, QUESTIONS[task], answer_text(task, sample["camera"], think=sample["think"], scene=sample["scene"], height=sample.get("height", ""), decimals=self.decimals))
                if len(ids) > self.max_tokens:
                    task = "direct"
                    ids, lab = chat_segment(self._tokenizer, QUESTIONS[task], answer_text(task, sample["camera"], decimals=self.decimals))
            if self.understanding_view:
                block = [convert("<|vision_start|>")] + [convert("<|image_pad|>")] * image_tokens + [convert("<|vision_end|>")]
                ids, lab = block + ids, [IGNORE_INDEX] * len(block) + lab
            rows.append(ids)
            labels.append(lab)
            tasks.append(task)
        width = max(len(r) for r in rows)
        pad = self._tokenizer.convert_tokens_to_ids("<|endoftext|>")
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        lab = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
        for i, (r, l) in enumerate(zip(rows, labels)):
            ids[i, : len(r)] = torch.tensor(r)
            lab[i, : len(l)] = torch.tensor(l)
        pixels = list(torch.split(vision["pixel_values"], grid.prod(-1).tolist()))
        batch = {"pixel_values": pixels, "image_grid_thw": grid, "ids": ids, "labels": lab, "tasks": tasks}
        if self.dense:
            batch["frames"] = [dense_frame(s["image"]) for s in samples]
            batch["cameras"] = torch.tensor([list(s["camera"]) for s in samples], dtype=torch.float32)
        if samples and "depth_target" in samples[0]:
            batch["gt_depth"] = torch.stack([s["depth_target"] for s in samples])
            batch["gt_surface"] = torch.stack([s["surface"] for s in samples])
        return batch


def grid_groups(grid: torch.Tensor) -> list[list[int]]:
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, row in enumerate(grid.tolist()):
        groups.setdefault(tuple(row), []).append(index)
    return list(groups.values())


@torch.no_grad()
def geometry_targets(names: Sequence[str], images: torch.Tensor, cameras: torch.Tensor, teacher: Any = None) -> dict[str, Any]:
    """Target images (B, 3, H, W) of the requested maps, plus the teacher's depth / surface / normals when used."""

    height, width = images.shape[-2:]
    out: dict[str, Any] = {}
    if "camera" in names:
        out["camera"] = camera_map(cameras, height, width)
    if {"depth", "normal"} & set(names):
        depth, surface = teacher.depth(images)
        normals = normals_from_depth(depth, cameras[:, 2])
        out.update(depth=depth_image(depth, surface), normal=normal_image(normals, surface), surface=surface, normals=normals)
    unknown = set(names) - {"camera", "depth", "normal"}
    if unknown:
        raise ValueError(f"no supervision for maps {sorted(unknown)}")
    return out


def dense_loss(
    model: H3Understanding,
    dense: Any,
    cfg: UnderstandingConfig,
    hidden: torch.Tensor,
    image_tokens: int,
    frames: torch.Tensor,
    cameras: torch.Tensor,
    teacher: Any = None,
    gt_depth: torch.Tensor | None = None,
    gt_surface: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Flow-matching loss per map of (a random subset of) the maps of one image group, and those maps' names."""

    from .dense import patchify, shifted_sigma

    names = list(cfg.dense_maps)
    if 0 < cfg.dense_maps_per_step < len(names):
        names = [names[i] for i in sorted(torch.randperm(len(names))[: cfg.dense_maps_per_step].tolist())]
    images = frames.to(dense.device).float() / 255.0
    keyframe = dense.encode(images)
    maps = geometry_targets(names, images, cameras.to(dense.device), teacher)
    if gt_depth is not None:
        maps["depth"] = gt_depth.to(dense.device)
    if gt_surface is not None:
        maps["surface"] = gt_surface.to(dense.device)
    targets = torch.stack([maps[name] for name in names], dim=1)
    latents = dense.encode(targets.flatten(0, 1), seed=None)
    rows = patchify(latents).unflatten(0, targets.shape[:2])
    timestep = 1.0 - float(shifted_sigma(float(torch.rand(())), cfg.dense_shift))
    context = dense.context(hidden.detach(), model.prompt_tags(image_tokens), keyframe, timestep)
    if maps.get("surface") is None:
        weight = torch.ones(images.shape[0], device=dense.device)
    else:
        weight = surface_valid(maps["surface"], cfg.dense_min_surface).to(dtype=torch.float32, device=dense.device)
        if not any(name in {"depth", "normal"} for name in names):
            weight = torch.ones_like(weight)
        elif float(weight.sum()) < 1:
            names = [name for name in names if name == "camera"]
            if not names:
                return torch.zeros(0, device=dense.device), []
            targets = torch.stack([maps[name] for name in names], dim=1)
            latents = dense.encode(targets.flatten(0, 1), seed=None)
            rows = patchify(latents).unflatten(0, targets.shape[:2])
            weight = torch.ones(images.shape[0], device=dense.device)
    cam_cond = cameras.to(dense.device) if float(torch.rand(())) >= 0.15 else None
    return (
        dense.loss(
            context,
            dense.map_ids(names),
            rows,
            per_map=True,
            image_weight=weight,
            clip_mult=cfg.dense_loss_clip,
            camera_deg=cam_cond,
        ),
        names,
    )


def train_step(
    model: H3Understanding, batch: dict[str, Any], scale: float, cfg: UnderstandingConfig, dense: Any = None, teacher: Any = None
) -> dict[str, float]:
    """Forward/backward of one micro-batch (one prefix pass per image size) through both understanding streams."""

    groups = grid_groups(batch["image_grid_thw"])
    total = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
    dense_counts = [min(len(g), cfg.dense_rows) if cfg.dense_rows else len(g) for g in groups]
    dense_total = sum(dense_counts) if dense is not None else 0
    lm_sum = dense_sum = 0.0
    per_map_sums: dict[str, list[float]] = {}
    for index, keep in zip(groups, dense_counts):
        rows = torch.tensor(index)
        labels = batch["labels"][rows]
        width = int((labels != IGNORE_INDEX).nonzero()[:, 1].max()) + 1
        pixels = torch.cat([batch["pixel_values"][i] for i in index])
        grid = batch["image_grid_thw"][rows]
        offload = dense is not None and not cfg.train_experts
        if offload:
            model.cuda()
        with torch.no_grad():
            prefix = model.encode_prefix(pixels, grid, hidden=dense is not None)
        if offload:
            hidden = prefix.hidden.detach().clone()
            del prefix
            model.cpu()
            torch.cuda.empty_cache()
        images = torch.stack([batch["frames"][i] for i in index]) if model.geometry is not None else None
        cogt_maps = None
        has_cam = any(batch["tasks"][i] != "vqa" for i in index)
        if model.cogt_enabled and images is not None and has_cam:
            imgs_f = images.to(model.device).float() / 255.0
            cams_t = batch["cameras"][rows].to(model.device)
            t_maps = geometry_targets(["camera", "depth", "normal"], imgs_f, cams_t, teacher)
            cogt_maps = torch.cat([t_maps["camera"], t_maps["depth"], t_maps["normal"]], dim=1)
            cogt_maps = (cogt_maps + 0.015 * torch.randn_like(cogt_maps)).clamp(0.0, 1.0)
        if cfg.lm_weight != 0:
            view = model.view_images(pixels, grid, images, cogt_maps=cogt_maps) if model.understanding_view else None
            loss, count = model.loss(prefix, batch["ids"][rows][:, :width], labels[:, :width], view)
            weighted = loss * (count / total) * scale * cfg.lm_weight
            if weighted.requires_grad:
                weighted.backward()
            lm_sum += float(loss.detach()) * count
        if dense is not None and has_cam:
            frames = torch.stack([batch["frames"][i] for i in index[:keep]])
            gt_depth = batch["gt_depth"][rows[:keep]].to(frames.device) if "gt_depth" in batch else None
            gt_surface = batch["gt_surface"][rows[:keep]].to(frames.device) if "gt_surface" in batch else None
            per_map, names = dense_loss(
                model, dense, cfg, (hidden if offload else prefix.hidden)[:keep], model.image_tokens(grid)[0], frames, batch["cameras"][rows[:keep]], teacher,
                gt_depth=gt_depth, gt_surface=gt_surface,
            )
            if names:
                flow = per_map.mean()
                (flow * (keep / dense_total) * scale * cfg.dense_weight).backward()
                dense_sum += float(flow.detach()) * keep
                for name, value in zip(names, per_map.detach().tolist()):
                    entry = per_map_sums.setdefault(name, [0.0, 0])
                    entry[0] += value * keep
                    entry[1] += keep
        del prefix, view
    return {"lm_loss": lm_sum / max(1, total), "dense_loss": dense_sum / max(1, dense_total), "tokens": total, "maps": per_map_sums}


@torch.no_grad()
def evaluate_dense(
    model: H3Understanding,
    dense: Any,
    samples: Sequence[dict[str, Any]],
    cfg: UnderstandingConfig,
    *,
    teacher: Any = None,
    rank: int = 0,
    world: int = 1,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], list[torch.Tensor]]:
    """Draw all maps of each image jointly; camera from the camera field, depth / normals against the teacher.

    Returns metrics per map, per-image records and preview rows [image | (true | drawn) per map].
    """

    names = list(cfg.dense_maps)
    ids = dense.map_ids(names)
    mine = list(samples)[rank::world]
    records: list[dict[str, Any]] = []
    previews: list[torch.Tensor] = []
    dense_step = min(cfg.eval_batch, 8)
    for start in range(0, len(mine), dense_step):
        sizes: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for sample in mine[start : start + dense_step]:
            sizes.setdefault(sample["image"].size, []).append(sample)
        for group in sizes.values():
            pixels, grid = model.vision_inputs([s["image"] for s in group])
            hidden = model.encode_prefix(pixels, grid, hidden=True).hidden
            images = torch.stack([dense_frame(s["image"]) for s in group]).to(dense.device).float() / 255.0
            cameras = torch.tensor([list(s["camera"]) for s in group], device=dense.device)
            latents = dense.sample(
                hidden, model.prompt_tags(model.image_tokens(grid)[0]), dense.encode(images), ids, steps=cfg.dense_eval_steps, shift=cfg.dense_shift
            )
            drawn = {name: dense.decode(latents[:, m]) for m, name in enumerate(names)}
            truth = geometry_targets(names, images, cameras, teacher)
            rows = [{"key": s["key"], "camera": list(s["camera"])} for s in group]
            if "camera" in drawn:
                for row, camera in zip(rows, read_camera(drawn["camera"], dense.roundtrip).tolist()):
                    row["pred"] = camera
            if "depth" in drawn:
                for row, error in zip(rows, aligned_disparity_error(image_depth(drawn["depth"]), image_depth(truth["depth"])).tolist()):
                    row["depth_l1"] = error
            if "normal" in drawn:
                angles = normal_angle(image_normals(drawn["normal"]), truth["normals"], truth["surface"].float())
                for row, angle in zip(rows, angles.tolist()):
                    row["normal_deg"] = angle
            records.extend(rows)
            if rank == 0 and not previews:
                previews = [
                    torch.cat([images[i]] + [part for name in names for part in (truth[name][i], drawn[name][i])], dim=-1).cpu()
                    for i in range(min(4, len(group)))
                ]
    if world > 1:
        gathered: list[list[dict[str, Any]]] = [[] for _ in range(world)]
        dist.all_gather_object(gathered, records)
        records = [r for part in gathered for r in part]
    records.sort(key=lambda r: r["key"])
    metrics: dict[str, dict[str, float]] = {}
    if "camera" in names:
        metrics["camera"] = camera_metrics([tuple(r["pred"]) for r in records], [r["camera"] for r in records])
    if "depth" in names:
        errors = [r["depth_l1"] for r in records]
        metrics["depth"] = {"aligned_l1": float(np.mean(errors)), "median_l1": float(np.median(errors))}
    if "normal" in names:
        angles = [r["normal_deg"] for r in records]
        metrics["normal"] = {"mean_deg": float(np.mean(angles)), "median_deg": float(np.median(angles))}
    return metrics, records, previews


def save_preview(path: Path, rows: Sequence[torch.Tensor]) -> None:
    """Preview rows (3, H, W') stacked vertically into one PNG."""

    grid = torch.cat(list(rows), dim=-2).clamp(0, 1).mul(255).round().to(torch.uint8)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(path)


def load_preview(path: Path, names: Sequence[str]) -> list[torch.Tensor]:
    """Rows of a preview PNG written by :func:`save_preview` (square tiles, 1 + 2M per row)."""

    sheet = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255.0
    height = sheet.shape[-1] // (1 + 2 * len(names))
    return list(sheet.split(height, dim=1))


CAMERA_COLOURS = {"truth": (60, 255, 60), "text": (255, 70, 70), "field": (0, 210, 255)}


def evaluation_media(
    wandb: Any,
    step: int,
    names: Sequence[str],
    samples: Sequence[dict[str, Any]],
    answers: dict[str, list[dict[str, Any]]],
    map_records: Sequence[dict[str, Any]],
    previews: Sequence[torch.Tensor],
    count: int = 6,
) -> dict[str, Any]:
    """W&B media of one evaluation: a grid per drawn map, camera overlays, and a table of the answers behind them."""

    media: dict[str, Any] = {}
    if previews:
        for name, panel in map_panels(previews, names).items():
            media[f"sample/{name}"] = wandb.Image(panel, caption=f"step {step} {name}: image | target | drawn")
    by_task = {task: {r["key"]: r for r in records} for task, records in answers.items()}
    maps = {r["key"]: r for r in map_records}

    def triple(values: Sequence[float] | None) -> str:
        return "-" if values is None else " / ".join(f"{float(v):.2f}" for v in values)

    def errors(values: Sequence[float] | None, truth: Sequence[float]) -> str:
        return "-" if values is None else " / ".join(f"{abs(float(a) - float(b)):.2f}" for a, b in zip(values, truth))

    table = wandb.Table(
        columns=["key", "overlay", "truth", "text", "text_err", "cot", "cot_err", "field", "field_err", "depth_l1", "normal_deg", "reasoning"]
    )
    overlays = []
    for sample in samples[:count]:
        key, truth = sample["key"], list(sample["camera"])
        direct = by_task.get("direct", {}).get(key, {}).get("pred")
        cot = by_task.get("cot", {}).get(key, {})
        field = maps.get(key, {}).get("pred")
        picture = camera_overlay(
            sample["image"], [("truth", CAMERA_COLOURS["truth"], truth), ("text", CAMERA_COLOURS["text"], direct), ("field", CAMERA_COLOURS["field"], field)]
        )
        overlays.append(wandb.Image(picture, caption=f"step {step} {key}: green truth, red text answer, cyan drawn field"))
        table.add_data(
            key,
            wandb.Image(picture),
            triple(truth),
            triple(direct),
            errors(direct, truth),
            triple(cot.get("pred")),
            errors(cot.get("pred"), truth),
            triple(field),
            errors(field, truth),
            maps.get(key, {}).get("depth_l1"),
            maps.get(key, {}).get("normal_deg"),
            str(cot.get("text", ""))[:1200],
        )
    media["sample/camera_overlay"] = overlays
    media["sample/answers"] = table
    return media


@torch.no_grad()
def evaluate_camera(
    model: H3Understanding,
    samples: Sequence[dict[str, Any]],
    *,
    task: str,
    batch_size: int,
    max_new_tokens: int,
    use_experts: bool = True,
    rank: int = 0,
    world: int = 1,
    dense: Any = None,
    cogt_steps: int = 4,
    dense_shift: float = 3.0,
    cogt_map_recipe: str = "joint4",
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    question, _ = chat_segment(model.tokenizer, QUESTIONS[task])
    mine = list(samples)[rank::world]
    records: list[dict[str, Any]] = []
    with contextlib.nullcontext() if use_experts else experts_disabled():
        for start in range(0, len(mine), batch_size):
            chunk = mine[start : start + batch_size]
            sizes: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for sample in chunk:
                sizes.setdefault(sample["image"].size, []).append(sample)
            for group in sizes.values():
                pixels, grid = model.vision_inputs([s["image"] for s in group])
                need_cogt = bool(model.cogt_enabled and dense is not None)
                prefix = model.encode_prefix(pixels, grid, hidden=need_cogt)
                prompt, view = question, None
                if model.understanding_view:
                    images = torch.stack([dense_frame(s["image"]) for s in group]) if (model.geometry is not None or need_cogt) else None
                    cogt_maps = None
                    if need_cogt and images is not None:
                        imgs_f = images.to(dense.device).float() / 255.0
                        tags = model.prompt_tags(model.image_tokens(grid)[0])
                        keyframe = dense.encode(imgs_f)
                        if cogt_map_recipe == MIXED_DEPTH_RECIPE:
                            cogt_maps = sample_mixed_maps(dense, prefix.hidden, tags, keyframe, shift=dense_shift)
                        elif cogt_map_recipe == "joint4":
                            m_ids = dense.map_ids(["camera", "depth", "normal"])
                            lats = dense.sample(prefix.hidden, tags, keyframe, m_ids, steps=cogt_steps, shift=dense_shift)
                            cogt_maps = torch.cat([dense.decode(lats[:, m]) for m in range(3)], dim=1)
                        else:
                            raise ValueError(f"Unknown CoGT map recipe: {cogt_map_recipe}")
                    view = model.view_images(pixels, grid, images, cogt_maps=cogt_maps)
                    prompt = model.image_block(model.image_tokens(grid)[0]) + question
                texts = model.generate(prefix, [prompt] * len(group), view=view, max_new_tokens=max_new_tokens)
                for sample, text in zip(group, texts):
                    rec = {"key": sample["key"], "camera": list(sample["camera"]), "text": text, "pred": parse_camera(text)}
                    if "height" in sample:
                        rec["height"] = sample["height"]
                        rec["pred_height"] = parse_height(text)
                    records.append(rec)
    if world > 1:
        gathered: list[list[dict[str, Any]]] = [[] for _ in range(world)]
        dist.all_gather_object(gathered, records)
        records = [r for part in gathered for r in part]
    records.sort(key=lambda r: r["key"])
    return camera_metrics([r["pred"] for r in records], [r["camera"] for r in records]), records


def lr_scale(step: int, cfg: UnderstandingConfig) -> float:
    warmup, floor = cfg.warmup_steps, cfg.min_lr_ratio
    if step < warmup:
        return (step + 1) / max(1, warmup)

    def cosine(at: int, end: int) -> float:
        progress = min(1.0, (at - warmup) / max(1, end - warmup))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    anchor, old_total = cfg.lr_extend_step, cfg.lr_extend_from
    if not warmup < anchor <= old_total <= cfg.max_steps:
        return cosine(step, cfg.max_steps)
    if step < anchor:
        return cosine(step, old_total)
    progress = min(1.0, (step - anchor) / max(1, cfg.max_steps - anchor))
    return floor + (cosine(anchor, old_total) - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def geometry_ramp(step: int, cfg: UnderstandingConfig) -> float:
    if cfg.geometry_warmup <= 0:
        return 1.0
    return min(1.0, max(0, step - cfg.geometry_from_step + 1) / cfg.geometry_warmup)


def allreduce_mean(params: Sequence[torch.nn.Parameter], world: int, bucket_numel: int = 64 << 20) -> None:
    if world == 1:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    start = 0
    while start < len(grads):
        end, size = start, 0
        while end < len(grads) and (size == 0 or size + grads[end].numel() <= bucket_numel):
            size += grads[end].numel()
            end += 1
        flat = torch.cat([g.reshape(-1) for g in grads[start:end]])
        if flat.device.type == "cpu":
            flat_gpu = flat.to(device=torch.device("cuda", torch.cuda.current_device()), non_blocking=False)
            dist.all_reduce(flat_gpu)
            flat_gpu.div_(world)
            flat.copy_(flat_gpu)
            del flat_gpu
        elif dist.get_backend() == "gloo":
            flat_cpu = flat.detach().cpu()
            dist.all_reduce(flat_cpu)
            flat.copy_(flat_cpu.to(flat.device)).div_(world)
        else:
            dist.all_reduce(flat)
            flat.div_(world)
        offset = 0
        for g in grads[start:end]:
            g.copy_(flat[offset : offset + g.numel()].view_as(g))
            offset += g.numel()
        start = end


def window_means(window: dict[str, Any], names: Sequence[str], world: int, device: torch.device) -> dict[str, float]:
    """A train window's mean losses over every rank's micro-batches (rank 0 alone holds 1/world of them)."""

    values = [window["loss"], window["dense_loss"], float(window["samples"]), float(window["tokens"])]
    for name in names:
        total, count = window["maps"].get(name, (0.0, 0))
        values += [float(total), float(count)]
    stats = torch.tensor(values, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(stats)
    stats = stats.tolist()
    steps = window["steps"] * world
    out = {"loss": stats[0] / steps, "dense_loss": stats[1] / steps, "samples": stats[2], "tokens_per_step": stats[3] / steps}
    for index, name in enumerate(names):
        total, count = stats[4 + 2 * index], stats[5 + 2 * index]
        if count > 0:
            out[f"dense_loss_{name}"] = total / count
    return out


class Events:
    """events.jsonl + stdout on rank 0, mirrored to W&B when an API key is present in the environment."""

    _OVERLAY = {
        "loss",
        "dense_loss",
        "dense_loss_camera",
        "dense_loss_depth",
        "dense_loss_normal",
        "state_loss",
        "rgb_loss",
        "map_loss_camera",
        "map_loss_depth",
        "map_loss_normal",
    }

    def __init__(self, cfg: UnderstandingConfig, run_dir: Path, is_main: bool) -> None:
        self.is_main = is_main
        self.path = run_dir / "events.jsonl"
        self.wandb = None
        self._ema: dict[str, float] = {}
        self._hist: dict[str, list[tuple[int, float, float]]] = {}
        self._smooth = float(getattr(cfg, "wandb_smooth", 0.9) or 0.9)
        if not is_main or cfg.wandb_mode == "disabled" or not os.environ.get("WANDB_API_KEY"):
            return
        try:
            import wandb

            id_file = run_dir / "wandb-run-id.txt"
            run_id = id_file.read_text().strip() if id_file.is_file() else wandb.util.generate_id()
            id_file.write_text(run_id + "\n")
            wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity or None,
                group=cfg.wandb_group or None,
                name=cfg.run_name or run_dir.name,
                id=run_id,
                resume="allow",
                mode=cfg.wandb_mode,
                config=dataclasses.asdict(cfg),
                dir=str(run_dir),
            )
            wandb.define_metric("step")
            wandb.define_metric("*", step_metric="step")
            self.wandb = wandb
        except Exception as exc:  # noqa: BLE001
            print(f"[events] wandb unavailable, continuing without it: {exc!r}", file=sys.stderr, flush=True)

    def log(self, event: str, step: int, **values: Any) -> None:
        if not self.is_main:
            return
        record = {"event": event, "step": step, "time": time.time(), **values}
        with open(self.path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        scalars = {f"{event}/{k}": float(v) for k, v in values.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
        print(f"[{event}] step {step} " + " ".join(f"{k}={v:.4g}" for k, v in scalars.items()), flush=True)
        payload: dict[str, Any] = dict(scalars)
        payload["step"] = int(step)
        for key, raw in scalars.items():
            name = key.split("/", 1)[-1]
            ema = self._smooth * self._ema.get(key, raw) + (1.0 - self._smooth) * raw
            self._ema[key] = ema
            payload[f"{key}_smooth"] = ema
            record[f"{name}_smooth"] = ema
            if name in self._OVERLAY:
                hist = self._hist.setdefault(key, [])
                hist.append((int(step), raw, ema))
                if len(hist) > 600:
                    del hist[:-600]
        if event == "train":
            with open(self.path, "a") as handle:
                handle.write(json.dumps({"event": "train_smooth", "step": step, "time": time.time(), **{k: self._ema[f"{event}/{k}"] for k in values if f"{event}/{k}" in self._ema}}) + "\n")
        if self.wandb is not None and event in {"train", "eval"} and int(step) % 50 == 0:
            try:
                for key, hist in self._hist.items():
                    if len(hist) < 2:
                        continue
                    name = key.split("/", 1)[-1]
                    payload[f"overlay/{name}"] = self.wandb.plot.line_series(
                        xs=[[p[0] for p in hist], [p[0] for p in hist]],
                        ys=[[p[1] for p in hist], [p[2] for p in hist]],
                        keys=["raw", "smooth"],
                        title=key,
                        xname="step",
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"[events] wandb overlay failed: {exc!r}", file=sys.stderr, flush=True)
        self.media(step, payload)

    def media(self, step: int, payload: dict[str, Any]) -> None:
        """Send ``payload`` (scalars, images, tables) to W&B at ``step``, or at its current step if a resume passed it."""

        if self.wandb is None or not payload:
            return
        try:
            self.wandb.log(payload, step=max(int(step), int(getattr(self.wandb.run, "step", 0) or 0)))
        except Exception as exc:  # noqa: BLE001
            print(f"[events] wandb log failed: {exc!r}", file=sys.stderr, flush=True)


def save_checkpoint(
    run_dir: Path, step: int, model: H3Understanding, optimizer: torch.optim.Optimizer, cfg: UnderstandingConfig, dense: Any = None
) -> None:
    root = run_dir / "checkpoints"
    final = root / f"step-{step:06d}"
    tmp = root / f".tmp-step-{step:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file({k: v.detach().contiguous().cpu() for k, v in model.experts.state_dict().items()}, str(tmp / "experts.safetensors"))
    if dense is not None:
        save_file({k: v.detach().contiguous().cpu() for k, v in dense.trainable_state().items()}, str(tmp / "dense.safetensors"))
    elif cfg.init_dense and (Path(cfg.init_dense) / "dense.safetensors").is_file():
        shutil.copy2(Path(cfg.init_dense) / "dense.safetensors", tmp / "dense.safetensors")
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps({"step": step, "config": dataclasses.asdict(cfg)}, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    unified_dir = Path("")
    if unified_dir.is_dir() and (final / "experts.safetensors").is_file():
        tmp_u = unified_dir / ".tmp_experts.safetensors"
        shutil.copy2(final / "experts.safetensors", tmp_u)
        tmp_u.replace(unified_dir / "experts.safetensors")
    steps = sorted(int(p.name.split("-")[1]) for p in root.glob("step-*"))
    for old in steps[: -cfg.keep_last]:
        if cfg.keep_every and old % cfg.keep_every == 0:
            continue
        shutil.rmtree(root / f"step-{old:06d}", ignore_errors=True)


def evaluated(run_dir: Path, step: int) -> bool:
    """Whether the run's events hold a completed evaluation of ``step``."""

    path = run_dir / "events.jsonl"
    if not path.is_file():
        return False
    for line in path.open():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "eval_done" and record.get("step") == step:
            return True
    return False


def latest_checkpoint(run_dir: Path) -> Path | None:
    done = [p for p in (run_dir / "checkpoints").glob("step-*") if (p / "state.json").is_file()]
    return max(done, key=lambda p: int(p.name.split("-")[1])) if done else None


def infinite(loader: DataLoader) -> Iterator[dict[str, Any]]:
    while True:
        yield from loader


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    reserve_gib = float(os.environ.get("H3U_RESERVE_GIB", "0"))
    if reserve_gib > 0:
        # Claimed once and kept in PyTorch's cache: the run's own tensors are carved from it, nothing else fits beside.
        torch.empty(int(reserve_gib * 2**30), dtype=torch.uint8, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        # The first collective is after the checkpoint load. A node that finishes early must wait out the other
        # node's load; the default 10 minutes is shorter than that skew on the shared filesystem.
        dist.init_process_group("gloo", timeout=timedelta(seconds=3600)) if os.environ.get("JEPA_DIST_BACKEND") == "gloo" else dist.init_process_group("nccl", timeout=timedelta(seconds=3600), device_id=device)
    is_main = rank == 0
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    events = Events(cfg, run_dir, is_main)

    torch.manual_seed(cfg.seed)
    fsdp = os.environ.get("H3U_FSDP", "") == "1"
    init_model_dev = "cpu" if fsdp or (cfg.dense_maps and not cfg.train_experts) else device
    model = H3Understanding.from_h3(
        cfg.h3_root,
        device=init_model_dev,
        rank=cfg.expert_rank,
        alpha=cfg.expert_alpha,
        generation_layer=cfg.generation_layer,
        free_top_layers=cfg.free_top_layers,
        checkpointing=cfg.checkpointing and not fsdp,
        checkpoint_stride=cfg.checkpoint_stride,
        understanding_view=cfg.understanding_view,
    )
    if fsdp:
        if cfg.dense_maps:
            raise SystemExit("H3U_FSDP shards the text encoder only; dense_maps must stay empty")
        from .fsdp_text import shard_language_layers

        shard_language_layers(model.text_encoder)
        if os.environ.get("H3U_CPU_EXPERTS", "") != "1":
            model.experts.to(device)
    if cfg.dense_maps and not cfg.train_experts:
        # The H20 cannot hold the text encoder and the video transformer together.
        import gc
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
    dense = None
    if cfg.dense_maps:
        from .dense import DenseStream

        dense = DenseStream.from_h3(
            cfg.h3_root,
            cfg.stage0p5_checkpoint,
            device=device,
            attention_backend=cfg.attention_backend,
            rank=cfg.dense_rank,
            alpha=cfg.dense_alpha,
            checkpointing=cfg.dense_checkpointing,
        )
    teacher = None
    if {"depth", "normal"} & set(cfg.dense_maps) or cfg.cogt_view or (cfg.geometry_view and "da3" in cfg.geometry_encoders):
        from .teacher import GeometryTeacher

        teacher = GeometryTeacher(cfg.teacher_root, device=device)
    if cfg.geometry_view:
        from .geometry import DinoV3Geometry

        builders = {"da3": lambda: teacher, "dinov3": lambda: DinoV3Geometry(cfg.geometry_dinov3_root, device=device)}
        if not cfg.geometry_encoders or set(cfg.geometry_encoders) - set(builders):
            raise SystemExit(f"geometry_encoders must be a non-empty subset of {sorted(builders)}: {cfg.geometry_encoders}")
        model.attach_geometry([builders[name]() for name in cfg.geometry_encoders], rank=cfg.geometry_rank, alpha=cfg.geometry_alpha)
    if cfg.cogt_view:
        model.attach_cogt_maps(num_maps=3)
    if cfg.sgf_view:
        model.attach_sgf()
    geometry_params = [p for n, p in model.experts.named_parameters() if n.startswith(("geometry_merger.", "experts.geometry_", "cogt_merger.", "sgf_merger."))]
    in_geometry = {id(p) for p in geometry_params}
    lm_params = [p for p in model.experts.parameters() if id(p) not in in_geometry]
    dense_params = list(dense.experts.parameters()) + [dense.map_embed] if dense is not None else []

    if not cfg.train_experts:
        for parameter in lm_params + geometry_params:
            parameter.requires_grad_(False)
        lm_params = []
        geometry_params = []

    def base_groups() -> list[dict[str, Any]]:
        groups = [{"params": lm_params, "lr": cfg.lr}] if lm_params else []
        if dense is not None:
            embed_params = [dense.map_embed] + (list(dense.camera_cond.parameters()) if hasattr(dense, "camera_cond") else [])
            groups += [{"params": list(dense.experts.parameters()), "lr": cfg.dense_lr}, {"params": embed_params, "lr": cfg.dense_embed_lr}]
        return groups

    groups = base_groups()
    schedules = [lambda s: lr_scale(s, cfg)] * len(groups)
    if geometry_params:
        groups.append({"params": geometry_params, "lr": cfg.geometry_lr})
        schedules.append(lambda s: lr_scale(s, cfg) * geometry_ramp(s, cfg))
    params = lm_params + dense_params + geometry_params
    expert_cuda = bool(params) and all(p.is_cuda for p in params)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=cfg.weight_decay, fused=expert_cuda and os.environ.get("H3U_CPU_EXPERTS", "") != "1")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedules)

    start_step = 0
    resume = latest_checkpoint(run_dir)
    if resume is not None:
        missing = model.load_experts(load_file(str(resume / "experts.safetensors")))
        if dense is not None:
            dense.load_trainable_state(load_file(str(resume / "dense.safetensors")))
        state = torch.load(resume / "optimizer.pt", map_location=device, weights_only=True)
        if len(state["param_groups"]) == len(optimizer.param_groups):
            try:
                optimizer.load_state_dict(state)
            except Exception as exc:
                print(f"[train] optimizer state skipped ({exc!r})", flush=True)
        else:
            print("[train] param_groups changed; starting fresh optimizer state", flush=True)
        start_step = json.loads((resume / "state.json").read_text())["step"]
        scheduler.last_epoch = start_step - 1
        scheduler.step()
        if world > 1 and missing:
            for p in geometry_params:
                dist.broadcast(p.data, 0)
    else:
        if cfg.init_experts:
            model.load_experts(load_file(str(Path(cfg.init_experts) / "experts.safetensors")))
        elif not cfg.train_experts and os.environ.get("H3_FROZEN_QWEN_FORENSICS", "") != "1":
            from ..upstream import ensure_spatialworld_r1_wm

            ensure_spatialworld_r1_wm()
            from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import verified_checkpoint

            experts_ckpt, _, _ = verified_checkpoint()
            model.load_experts(load_file(str(experts_ckpt)))
        if cfg.init_dense and dense is not None:
            dense.load_trainable_state(load_file(str(Path(cfg.init_dense) / "dense.safetensors")))
        if world > 1:
            for p in params:
                if p.data.device.type == "cpu":
                    buf = p.data.cuda()
                    dist.broadcast(buf, 0)
                    p.data.copy_(buf.cpu())
                    del buf
                else:
                    dist.broadcast(p.data, 0)
    if os.environ.get("H3U_CPU_EXPERTS", "") == "1":
        model.experts.to("cpu")
        torch.cuda.empty_cache()
    torch.manual_seed(cfg.seed + 1000 * rank + start_step)

    eval_samples = puffin_und(cfg.data_root, limit=max(cfg.eval_images, cfg.dense_eval_images if dense is not None else 0))
    probes = [(s["image"], "") for s in eval_samples[:2]] + [(eval_samples[2]["image"], "A quiet street at dusk, the camera slowly pans right.")]
    if cfg.dense_maps and not cfg.train_experts:
        reference = [torch.zeros(1) for _ in probes]
        probe_pixels, probe_grid = model.vision_inputs([eval_samples[0]["image"]])
        with torch.no_grad():
            probe_hidden = model.encode_prefix(probe_pixels, probe_grid, hidden=True).hidden.to(device)
            probe_frame = dense.encode(dense_frame(eval_samples[0]["image"])[None].to(device).float() / 255.0)
            probe_inputs = dense.generation_inputs(
                probe_hidden, model.prompt_tags(model.image_tokens(probe_grid)[0]), probe_frame, 0.5,
                noise=torch.randn(1, probe_frame.shape[-2] * probe_frame.shape[-1] // 4, 96, generator=torch.Generator().manual_seed(0)),
            )
            dense_reference = torch.zeros(1, device=device)
    else:
        if os.environ.get("H3U_SKIP_EXACTNESS", "") == "1":
            reference = [torch.zeros(1) for _ in probes]
        else:
            with experts_disabled():
                reference = [model.h3_conditioning(image, caption) for image, caption in probes]
        if dense is not None:
            from .dense import _streaming, generation_route

            probe_pixels, probe_grid = model.vision_inputs([eval_samples[0]["image"]])
            with torch.no_grad(), experts_disabled():
                probe_hidden = model.encode_prefix(probe_pixels, probe_grid, hidden=True).hidden
                probe_frame = dense.encode(dense_frame(eval_samples[0]["image"])[None].to(device).float() / 255.0)
                probe_inputs = dense.generation_inputs(
                    probe_hidden, model.prompt_tags(model.image_tokens(probe_grid)[0]), probe_frame, 0.5,
                    noise=torch.randn(1, probe_frame.shape[-2] * probe_frame.shape[-1] // 4, 96, generator=torch.Generator().manual_seed(0)),
                )
                dense_reference = dense.transformer(**probe_inputs)[0]
    if teacher is not None:
        teacher_probe = dense_frame(eval_samples[0]["image"])[None].to(device).float() / 255.0
        with experts_disabled():
            teacher_reference = teacher.depth(teacher_probe)[0]
    counts = model.experts.counts()
    events.log(
        "setup",
        start_step,
        world=world,
        resumed=resume is not None,
        expert_params=counts["total"],
        routed_params=counts["routed"],
        free_params=counts["free"],
        vision_params=counts["vision"],
        geometry_params=counts["geometry"],
        dense_params=sum(p.numel() for p in dense_params),
    )
    # Before the rank-0-only W&B backfill and the dataloader: every rank reaches this together once loading is done.
    unevaluated = torch.tensor([int(resume is not None and is_main and not evaluated(run_dir, start_step))], device=device)
    if world > 1:
        dist.broadcast(unevaluated, 0)

    def exactness() -> dict[str, float]:
        if cfg.dense_maps and not cfg.train_experts:
            return {"layer50_max_abs_diff": 0.0, "dit_max_abs_diff": 0.0}
        worst = 0.0
        with experts_disabled():
            for (image, caption), ref in zip(probes, reference):
                worst = max(worst, float((model.h3_conditioning(image, caption).float() - ref.float()).abs().max()))
        values = {"layer50_max_abs_diff": worst}
        if dense is not None:
            with torch.no_grad():
                plain = dense.transformer(**probe_inputs)[0]
                with generation_route(), _streaming("capture", [None] * len(dense.transformer.transformer_blocks)):
                    captured = dense.transformer(**probe_inputs)[0]
            values["dit_max_abs_diff"] = max(float((plain - dense_reference).abs().max()), float((captured - dense_reference).abs().max()))
        if teacher is not None:
            values["teacher_max_abs_diff"] = float((teacher.depth(teacher_probe)[0] - teacher_reference).abs().max())
        return values

    out_dir = run_dir / "eval"
    out_dir.mkdir(exist_ok=True)
    sent_file = out_dir / "wandb_media_steps.json"
    sent_steps = set(json.loads(sent_file.read_text())) if sent_file.is_file() else set()

    def mark_sent(step: int) -> None:
        sent_steps.add(int(step))
        sent_file.write_text(json.dumps(sorted(sent_steps)))

    # Runs that grew eval_images also report the first EVAL_HISTORY images, the set their earlier evaluations used.
    history_keys = {s["key"] for s in eval_samples[:EVAL_HISTORY]}
    bench_samples: dict[str, list[dict[str, Any]]] = {}
    height_samples: list[dict[str, Any]] = puffin_cam_height_bench(cfg.cam15m_root) if cfg.cam15m_root and "height" in cfg.cam15m_tasks else []

    def load_benches() -> None:
        """Public benchmarks join the evaluation once their data is in place (rank 0 decides for all ranks)."""

        ready = [[s for s in cfg.eval_bench if s not in bench_samples and (Path(cfg.geocalib_root) / s.partition(":")[0] / "images.csv").is_file()]]
        if world > 1:
            dist.broadcast_object_list(ready, src=0)
        for spec in ready[0]:
            name, _, protocol = spec.partition(":")
            bench_samples[spec] = geocalib_bench(cfg.geocalib_root, name, protocol or "square", count=cfg.eval_bench_images)
        if is_main and len(bench_samples) < len(cfg.eval_bench):
            print(f"[eval] benchmarks not yet under {cfg.geocalib_root}: {sorted(set(cfg.eval_bench) - set(bench_samples))}", file=sys.stderr, flush=True)

    def run_eval(step: int) -> None:
        model.eval()
        answers: dict[str, list[dict[str, Any]]] = {}
        for task in ("direct", "cot"):
            metrics, records = evaluate_camera(
                model, eval_samples[: cfg.eval_images], task=task, batch_size=cfg.eval_batch, max_new_tokens=cfg.eval_max_new_tokens, rank=rank, world=world,
                dense=dense if cfg.cogt_view else None, cogt_steps=cfg.cogt_eval_steps, dense_shift=cfg.dense_shift,
                cogt_map_recipe=cfg.cogt_map_recipe,
            )
            answers[task] = records
            if cfg.eval_images > EVAL_HISTORY:
                kept = [r for r in records if r["key"] in history_keys]
                head = camera_metrics([r["pred"] for r in kept], [r["camera"] for r in kept])
                metrics.update({f"first{EVAL_HISTORY}/{k}": v for k, v in head.items()})
            events.log(f"eval_{task}", step, **metrics)
            if is_main:
                (out_dir / f"step-{step:06d}-{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        if height_samples:
            h_cam_metrics, h_records = evaluate_camera(
                model, height_samples, task="height", batch_size=cfg.eval_batch, max_new_tokens=96, rank=rank, world=world
            )
            h_cls_metrics = height_metrics([r.get("pred_height") for r in h_records], [r["height"] for r in h_records])
            events.log("eval_height", step, **h_cls_metrics, **h_cam_metrics)
            if is_main:
                (out_dir / f"step-{step:06d}-height.jsonl").write_text("".join(json.dumps(r) + "\n" for r in h_records))
        load_benches()
        for spec, samples in bench_samples.items():
            _, records = evaluate_camera(
                model, samples, task="direct", batch_size=cfg.eval_batch, max_new_tokens=cfg.eval_max_new_tokens, rank=rank, world=world,
                dense=dense if cfg.cogt_view else None, cogt_steps=cfg.cogt_eval_steps, dense_shift=cfg.dense_shift,
                cogt_map_recipe=cfg.cogt_map_recipe,
            )
            to_full_image(records, samples)
            tag = spec.replace(":", "_")
            events.log("eval_bench", step, **{f"{tag}/{k}": v for k, v in benchmark_metrics(records).items()})
            if is_main:
                (out_dir / f"step-{step:06d}-{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        map_records: list[dict[str, Any]] = []
        previews: list[torch.Tensor] = []
        if dense is not None:
            metrics, map_records, previews = evaluate_dense(
                model, dense, eval_samples[: cfg.dense_eval_images], cfg, teacher=teacher, rank=rank, world=world
            )
            for name, values in metrics.items():
                events.log("eval_field" if name == "camera" else f"eval_{name}", step, **values)
            if is_main:
                (out_dir / f"step-{step:06d}-maps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in map_records))
                save_preview(out_dir / f"step-{step:06d}-maps.png", previews)
        events.log("exactness", step, **exactness())
        if is_main and events.wandb is not None:
            try:
                events.media(step, evaluation_media(events.wandb, step, cfg.dense_maps, eval_samples, answers, map_records, previews))
                mark_sent(step)
            except Exception as exc:  # noqa: BLE001
                print(f"[events] evaluation media failed: {exc!r}", file=sys.stderr, flush=True)
        events.log("eval_done", step)
        model.train()

    data_world = cfg.data_world or world
    if data_world % world:
        raise SystemExit(f"data_world {data_world} must be a multiple of the GPU count {world}")
    data_seed, served = cfg.seed + start_step, 0
    if cfg.data_seed >= 0:
        # Batches each stream of the data layout has served since its origin (one per stream per optimiser step when
        # grad_accum * world == data_world, as in the layout's own run).
        data_seed, served = cfg.data_seed, max(0, start_step - cfg.data_origin_step) * cfg.grad_accum * world // data_world
    sampling = {
        "prior": {"level_roll": cfg.prior_level_roll, "level_pitch": cfg.prior_level_pitch, "keep_other": cfg.prior_keep_other},
        "zoom": {"prob": cfg.zoom_prob, "lo": cfg.zoom_min, "hi": cfg.zoom_max} if cfg.zoom_prob > 0 else None,
    }
    if cfg.depth_manifest:
        from .depth_overfit import DepthOverfit

        dataset = DepthOverfit(cfg.depth_manifest, rank=rank, world=world)
    else:
        puffin = Puffin4M(
            cfg.data_root, seed=data_seed, rank=rank, world=world, tasks=cfg.tasks, served_batches=served,
            batch_size=cfg.micro_batch, data_world=data_world, **sampling,
        )
        dataset: Any = puffin
        if cfg.cam15m_root:
            cam15m = PuffinCam15M(
                cfg.cam15m_root, seed=data_seed + 1, rank=rank, world=world, tasks=cfg.cam15m_tasks, holdout=(9,),
                batch_size=cfg.micro_batch, data_world=data_world, **sampling,
            )
            dataset = CameraMix(cam15m, puffin, cfg.puffin_fraction, served_batches=served)
        if cfg.vqa_fraction > 0.0 and (cfg.vsi_manifest or cfg.covt_manifest):
            from .spatial_vqa import SpatialVQADataset
            vqa_ds = SpatialVQADataset(
                cfg.vsi_manifest, cfg.covt_manifest, seed=data_seed + 2, rank=rank, world=world,
                batch_size=cfg.micro_batch, data_world=data_world,
            )
            dataset = CameraMix(dataset if hasattr(dataset, "batches") else cam15m, vqa_ds, cfg.vqa_fraction, served_batches=served)
    worker_count = cfg.num_workers * (data_world // world)
    loader_kwargs = {}
    if worker_count > 0:
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(
        dataset,
        batch_size=cfg.micro_batch,
        collate_fn=CameraCollator(
            cfg.h3_root, cfg.max_understanding_tokens, understanding_view=cfg.understanding_view, dense=dense is not None or cfg.geometry_view, decimals=cfg.answer_decimals
        ),
        num_workers=worker_count,
        **loader_kwargs,
    )
    batches = infinite(loader)
    if is_main and events.wandb is not None and dense is not None:
        try:
            history: dict[str, list[Any]] = {}
            for path in sorted(out_dir.glob("step-*-maps.png")):
                past = int(path.name.split("-")[1])
                if past >= start_step or past in sent_steps:
                    continue
                for name, panel in map_panels(load_preview(path, cfg.dense_maps), cfg.dense_maps).items():
                    history.setdefault(f"history/{name}", []).append(events.wandb.Image(panel, caption=f"step {past}: image | target | drawn"))
                mark_sent(past)
            events.media(start_step, history)
        except Exception as exc:  # noqa: BLE001
            print(f"[events] media backfill failed: {exc!r}", file=sys.stderr, flush=True)
    if (start_step == 0 and cfg.eval_at_start) or bool(unevaluated.item()):
        run_eval(start_step)
    else:
        if os.environ.get("H3U_SKIP_EXACTNESS", "") == "1":
            events.log("exactness", start_step, skipped=1)
        else:
            events.log("exactness", start_step, **exactness())
    model.train()
    window = {"loss": 0.0, "dense_loss": 0.0, "tokens": 0, "samples": 0, "time": time.time(), "steps": 0, "maps": {}}
    for step in range(start_step, cfg.max_steps):
        lm_acc = dense_acc = 0.0
        token_acc = 0
        data_time = 0.0
        for _ in range(cfg.grad_accum):
            fetch = time.time()
            batch = next(batches)
            data_time += time.time() - fetch
            if os.environ.get("H3U_SAVED_CPU", "") == "1":
                def _pack(tensor):
                    if torch.is_tensor(tensor) and tensor.device.type == "cuda":
                        return tensor.detach().to("cpu")
                    return tensor

                def _unpack(tensor):
                    if torch.is_tensor(tensor) and tensor.device.type == "cpu":
                        return tensor.to(torch.device("cuda", torch.cuda.current_device()), non_blocking=False)
                    return tensor

                with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                    result = train_step(model, batch, 1.0 / cfg.grad_accum, cfg, dense, teacher)
            else:
                result = train_step(model, batch, 1.0 / cfg.grad_accum, cfg, dense, teacher)
            lm_acc += result["lm_loss"] / cfg.grad_accum
            dense_acc += result["dense_loss"] / cfg.grad_accum
            token_acc += int(result["tokens"])
            window["samples"] += len(batch["tasks"])
            for name, (total, count) in result["maps"].items():
                entry = window["maps"].setdefault(name, [0.0, 0])
                entry[0] += total
                entry[1] += count
        allreduce_mean(params, world)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(lm_params, cfg.grad_clip)) if lm_params else 0.0
        dense_grad_norm = float(torch.nn.utils.clip_grad_norm_(dense_params, cfg.grad_clip)) if dense_params else 0.0
        geometry_grad_norm = float(torch.nn.utils.clip_grad_norm_(geometry_params, cfg.grad_clip)) if geometry_params else 0.0
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        window["loss"] += lm_acc
        window["dense_loss"] += dense_acc
        window["tokens"] += token_acc
        window["steps"] += 1
        done = step + 1
        if done % cfg.log_every == 0:
            elapsed = time.time() - window["time"]
            means = window_means(window, cfg.dense_maps, world, device)
            extra = {"dense_loss": means["dense_loss"], "dense_grad_norm": dense_grad_norm} if dense is not None else {}
            if geometry_params:
                extra.update(geometry_grad_norm=geometry_grad_norm, geometry_lr=scheduler.get_last_lr()[-1])
            extra.update({k: v for k, v in means.items() if k.startswith("dense_loss_")})
            events.log(
                "train",
                done,
                loss=means["loss"],
                lr=scheduler.get_last_lr()[0],
                grad_norm=grad_norm,
                step_s=elapsed / window["steps"],
                data_s=data_time,
                samples_per_s=means["samples"] / elapsed,
                tokens_per_step=means["tokens_per_step"],
                mem_gb=torch.cuda.max_memory_allocated(device) / 2**30,
                **extra,
            )
            window = {"loss": 0.0, "dense_loss": 0.0, "tokens": 0, "samples": 0, "time": time.time(), "steps": 0, "maps": {}}
        if done % cfg.save_every == 0 or done == cfg.max_steps:
            if is_main:
                save_checkpoint(run_dir, done, model, optimizer, cfg, dense)
            if world > 1:
                dist.barrier()
        if os.environ.get("H3U_SKIP_FINAL_EVAL", "") != "1" and (
            done % cfg.eval_every == 0 or done == cfg.max_steps or done == cfg.stop_step
        ):
            run_eval(done)
        if done == cfg.stop_step:
            if is_main and done % cfg.save_every:
                save_checkpoint(run_dir, done, model, optimizer, cfg, dense)
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
