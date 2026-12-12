"""Construction of ``StatePacket``s (oracle, predicted, and causal interventions)."""

from __future__ import annotations

import torch

from ..contracts import StatePacket
from .vjepa import state_layer_norm


def oracle_packet(teacher_raw: torch.Tensor, valid: torch.Tensor, times: torch.Tensor) -> StatePacket:
    """Future ground-truth teacher state: an *upper bound*, never a prediction."""

    return StatePacket(
        state=state_layer_norm(teacher_raw).detach(),
        valid=valid.bool(),
        times=times.float(),
        source="oracle",
        metadata={"oracle_only": True},
    )


def predicted_packet(pred_raw: torch.Tensor, valid: torch.Tensor, times: torch.Tensor) -> StatePacket:
    """Predictor output (gradients kept: in P30 the FM loss trains the predictor)."""

    return StatePacket(state=state_layer_norm(pred_raw), valid=valid.bool(), times=times.float(), source="predicted")


def state_prefix(packet: StatePacket, planes: int) -> StatePacket:
    """The first ``planes`` planes of a state (what a set of queries reads; see ``planes_needed``)."""

    if planes >= packet.planes:
        return packet
    return StatePacket(
        state=packet.state[:, :planes],
        valid=packet.valid[:, :planes],
        times=packet.times[:, :planes],
        source=packet.source,
        metadata=dict(packet.metadata),
    )


def intervene(packet: StatePacket, kind: str, *, other: StatePacket | None = None, shift: int = 4) -> StatePacket:
    """Controlled corruptions used to test whether H3 actually reads the state."""

    state = packet.state
    if kind == "zero":
        new = torch.zeros_like(state)
    elif kind == "reversed":
        new = torch.cat((state[:, :1], state[:, 1:].flip(1)), dim=1)
    elif kind == "time_shifted":
        idx = torch.clamp(torch.arange(state.shape[1], device=state.device) + int(shift), max=state.shape[1] - 1)
        new = state.index_select(1, idx)
    elif kind == "first_plane":
        new = state[:, :1].expand_as(state).contiguous()
    elif kind == "shuffled":
        if other is None:
            raise ValueError("shuffled intervention needs the state of another sample")
        new = other.state.to(state.device)
    else:
        raise ValueError(f"unknown intervention {kind!r}")
    return StatePacket(
        state=new,
        valid=packet.valid,
        times=packet.times,
        source=kind if kind != "zero" else "zero",
        metadata={**packet.metadata, "intervention": kind, "base_source": packet.source},
    )
