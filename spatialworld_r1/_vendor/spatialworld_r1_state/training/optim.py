"""Optimizer whitelist, LR schedule and EMA for the new modules only."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

from ..config import TrainConfig

ALLOWED_GROUPS = ("state_predictor", "camera_adapter", "time_adapter", "state_bridges")


@dataclass
class TrainableSet:
    groups: dict[str, list[torch.nn.Parameter]]

    @property
    def parameters(self) -> tuple[torch.nn.Parameter, ...]:
        seen: dict[int, torch.nn.Parameter] = {}
        for name in ALLOWED_GROUPS:
            for p in self.groups.get(name, []):
                seen.setdefault(id(p), p)
        return tuple(seen.values())

    def counts(self) -> dict[str, int]:
        return {name: sum(p.numel() for p in params) for name, params in self.groups.items()}


def build_trainable(stage: str, *, predictor: torch.nn.Module | None, bridges: torch.nn.Module | None) -> TrainableSet:
    groups: dict[str, list[torch.nn.Parameter]] = {}
    if stage in ("p20", "p30"):
        if predictor is None:
            raise RuntimeError(f"stage {stage} needs the trajectory predictor")
        groups.update(predictor.parameter_groups())
    if stage in ("p10", "p30"):
        if bridges is None:
            raise RuntimeError(f"stage {stage} needs the H3 bridges")
        groups["state_bridges"] = list(bridges.parameters())
    unknown = set(groups) - set(ALLOWED_GROUPS)
    if unknown:
        raise RuntimeError(f"parameter groups outside the whitelist: {unknown}")
    for params in groups.values():
        for p in params:
            p.requires_grad_(True)
    return TrainableSet(groups)


def freeze_all(module: torch.nn.Module | None) -> None:
    if module is not None:
        module.requires_grad_(False)


def build_optimizer(trainable: TrainableSet, cfg: TrainConfig) -> torch.optim.Optimizer:
    lr = {"state_predictor": cfg.lr_predictor, "camera_adapter": cfg.lr_adapters, "time_adapter": cfg.lr_adapters, "state_bridges": cfg.lr_bridges}
    param_groups = []
    for name in ALLOWED_GROUPS:
        params = trainable.groups.get(name, [])
        if not params:
            continue
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        for subset, wd in ((decay, cfg.weight_decay), (no_decay, 0.0)):
            if subset:
                if any(p.dtype != torch.float32 for p in subset):
                    raise RuntimeError(f"{name}: new-module master weights must be FP32")
                param_groups.append({"params": subset, "lr": lr[name], "weight_decay": wd, "name": f"{name}/{'wd' if wd else 'nowd'}"})
    return torch.optim.AdamW(param_groups, betas=tuple(cfg.betas), eps=cfg.eps)


def lr_lambda(cfg: TrainConfig):
    warmup = max(0, int(cfg.warmup_steps))
    total = max(1, int(cfg.max_steps))
    floor = float(cfg.min_lr_ratio)
    anchor = int(cfg.lr_extend_step)
    old_total = int(cfg.lr_extend_from)
    extended = warmup < anchor < old_total <= total

    def cosine(step: int, end: int) -> float:
        progress = min(1.0, (step - warmup) / max(1, end - warmup))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    anchor_scale = cosine(anchor, old_total) if extended else 1.0

    def scale(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / warmup
        if not extended:
            return cosine(step, total)
        if step < anchor:
            return cosine(step, old_total)
        progress = min(1.0, (step - anchor) / max(1, total - anchor))
        return floor + (anchor_scale - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return scale


@torch.no_grad()
def clip_grad_norm_(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> tuple[bool, float]:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise RuntimeError("no gradients on trainable parameters")
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))
    finite = bool(torch.isfinite(norm))
    if finite and float(norm) > max_norm:
        coef = max_norm / (float(norm) + 1e-6)
        for g in grads:
            g.mul_(coef)
    return finite, float(norm)


CLIP_MODULES = {"predictor": ("state_predictor", "camera_adapter", "time_adapter"), "bridges": ("state_bridges",)}


def clip_by_module(trainable: TrainableSet, max_norm: float) -> tuple[bool, float]:
    """Clip the predictor and the bridges separately; returns (finite, pre-clip global norm).

    In P30 the flow-matching gradient reaching the predictor through the bridges can be an
    order of magnitude larger than the bridges' own; one global clip would then shrink the
    bridge update with it.
    """

    finite, squares = True, 0.0
    for names in CLIP_MODULES.values():
        params = [p for name in names for p in trainable.groups.get(name, []) if p.grad is not None]
        if not params:
            continue
        ok, norm = clip_grad_norm_(params, max_norm)
        finite = finite and ok
        squares += norm * norm
    if squares == 0.0 and finite:
        raise RuntimeError("no gradients on trainable parameters")
    return finite, squares**0.5


@torch.no_grad()
def group_grad_norms(trainable: TrainableSet) -> dict[str, float]:
    out = {}
    for name, params in trainable.groups.items():
        grads = [p.grad.float().norm() for p in params if p.grad is not None]
        out[name] = float(torch.linalg.vector_norm(torch.stack(grads))) if grads else 0.0
    return out


class ModuleEMA:
    """FP32 EMA over the trainable new-module parameters (keyed by group/index)."""

    def __init__(self, trainable: TrainableSet, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = {
            f"{name}/{i}": p.detach().float().clone() for name, params in trainable.groups.items() for i, p in enumerate(params)
        }
        self.num_updates = 0

    def _pairs(self, trainable: TrainableSet):
        for name, params in trainable.groups.items():
            for i, p in enumerate(params):
                yield f"{name}/{i}", p

    @torch.no_grad()
    def update(self, trainable: TrainableSet) -> None:
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for key, p in self._pairs(trainable):
            self.shadow[key].mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)
        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, trainable: TrainableSet) -> dict[str, torch.Tensor]:
        backup = {}
        for key, p in self._pairs(trainable):
            backup[key] = p.detach().clone()
            p.copy_(self.shadow[key].to(p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, trainable: TrainableSet, backup: Mapping[str, torch.Tensor]) -> None:
        for key, p in self._pairs(trainable):
            p.copy_(backup[key])

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: Mapping, device: torch.device) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise RuntimeError("EMA keys differ from the trainable set")
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: v.to(device=device, dtype=torch.float32) for k, v in state["shadow"].items()}
