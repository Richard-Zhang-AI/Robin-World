"""State-prediction objective and diagnostics (all reductions in FP32)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..models.vjepa import state_layer_norm


@dataclass
class StateLoss:
    total: torch.Tensor
    future: torch.Tensor
    context: torch.Tensor


def _valid_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weight = valid.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1.0)


def state_loss(
    pred_raw: torch.Tensor,
    teacher_raw: torch.Tensor,
    valid: torch.Tensor,
    *,
    context_weight: float,
    beta: float = 1.0,
) -> StateLoss:
    """``valid_mean(smooth_l1(LN(pred), stopgrad(LN(teacher))))`` per token, averaged over channels.

    Future planes (1..31) are the main term; plane 0 (a near copy of the
    context) has a separate, smaller weight so it cannot mask future failure.
    """

    pred = state_layer_norm(pred_raw)
    target = state_layer_norm(teacher_raw).detach()
    per_token = F.smooth_l1_loss(pred, target, reduction="none", beta=beta).mean(dim=-1)  # [B,32,576]
    future = _valid_mean(per_token[:, 1:], valid[:, 1:])
    context = _valid_mean(per_token[:, :1], valid[:, :1])
    return StateLoss(total=future + float(context_weight) * context, future=future, context=context)


@torch.no_grad()
def state_metrics(pred_raw: torch.Tensor, teacher_raw: torch.Tensor) -> dict[str, float]:
    """Cosine / smooth-L1 per horizon bucket plus persistence baseline and collapse diagnostics."""

    pred = state_layer_norm(pred_raw)
    target = state_layer_norm(teacher_raw)
    cos = F.cosine_similarity(pred, target, dim=-1)  # [B,32,576]
    persist = state_layer_norm(teacher_raw[:, :1].expand_as(teacher_raw))
    cos_persist = F.cosine_similarity(persist, target, dim=-1)
    l1 = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
    out: dict[str, float] = {}
    buckets = {"p1_7": slice(1, 8), "p8_15": slice(8, 16), "p16_31": slice(16, 32), "future": slice(1, 32)}
    for name, sl in buckets.items():
        out[f"cos_{name}"] = float(cos[:, sl].mean())
        out[f"cos_persist_{name}"] = float(cos_persist[:, sl].mean())
        out[f"sl1_{name}"] = float(l1[:, sl].mean())
    out["cos_plane0"] = float(cos[:, 0].mean())
    token_std = pred[:, 1:].float().std(dim=(1, 2)).mean()
    out["pred_token_std"] = float(token_std)
    flat = pred[0, 1:].reshape(-1, pred.shape[-1]).float()
    if flat.shape[0] > 4096:
        flat = flat[torch.randperm(flat.shape[0], device=flat.device)[:4096]]
    sv = torch.linalg.svdvals(flat - flat.mean(0, keepdim=True))
    p = sv / sv.sum().clamp_min(1e-12)
    out["pred_effective_rank"] = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
    return out
