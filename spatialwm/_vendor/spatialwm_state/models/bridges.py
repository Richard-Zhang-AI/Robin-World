"""JEPA state → frozen H3 bridges (see docs/DESIGN.md §2.2).

Two complementary, zero-initialised residual paths write only into the H3
*target video* rows owned by the local sequence-parallel shard:

* **aligned** (primary): the JEPA grid and the H3 token grid cover the same
  field of view at the same instants, so a shared hint encoder runs on the
  state tokens, each plane's ``g×g`` hint is resampled to H3's 24×42 grid and
  interpolated in physical time onto the target latents' times, and each
  injection layer adds ``Linear_l((1+γ_l(u))·LN(hint)+β_l(u))`` (γ, β from the
  diffusion time u; output layer zero-initialised).
* **xattn** (secondary): per-layer low-rank cross-attention from H3 rows to
  the ``k`` state planes nearest in time (2D Fourier position on Q and K),
  grouped by latent frame so no 47k×18k score matrix is ever formed.

Only the state's shape and plane times are used, so the dense 32×576 V-JEPA
state and a compressed state (fewer planes, coarser grid) share these weights'
code path.  With all output layers at zero the bridged forward is bit-identical
to the bypassed one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ..contracts import (
    H3_LATENT_FRAMES,
    H3_ROWS_PER_LATENT,
    H3_TARGET_ROWS,
    H3_TOKEN_H,
    H3_TOKEN_W,
    JEPA_GRID,
    JEPA_PLANES,
    STATE_DIM,
    StatePacket,
)


def _fourier_uv(height: int, width: int, frequencies: int) -> torch.Tensor:
    ys = (torch.arange(height, dtype=torch.float64) + 0.5) / height
    xs = (torch.arange(width, dtype=torch.float64) + 0.5) / width
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    uv = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=-1)
    bands = (2.0 ** torch.arange(frequencies, dtype=torch.float64)) * math.pi
    angles = uv[:, :, None] * bands[None, None, :]
    return torch.cat((uv, angles.sin().flatten(1), angles.cos().flatten(1)), dim=-1).float()


def _timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float().reshape(-1, 1) * 1000.0) * freqs[None]
    return torch.cat((args.cos(), args.sin()), dim=-1)


class AlignedInjection(nn.Module):
    def __init__(self, hint_dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hint_dim, elementwise_affine=False, eps=1e-6)
        self.out = nn.Linear(hint_dim, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hints: torch.Tensor, gamma: torch.Tensor | None, beta: torch.Tensor | None) -> torch.Tensor:
        h = self.norm(hints)
        if gamma is not None:
            h = h * (1.0 + gamma) + beta
        return self.out(h)


class ObservationEmbedding(nn.Module):
    """Observation descriptor → additive embedding of that observation's H3 tokens (output zero-initialised)."""

    def __init__(self, in_dim: int, hidden: int, width: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.act = nn.SiLU()
        self.out = nn.Linear(width, hidden)
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.fc1(descriptors)))


class LocalStateCrossAttention(nn.Module):
    def __init__(self, hidden: int, state_dim: int, dim: int, heads: int, uv_dim: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_h = nn.LayerNorm(hidden, eps=1e-6)
        self.norm_s = nn.LayerNorm(state_dim, eps=1e-6)
        self.to_q = nn.Linear(hidden, dim)
        self.to_k = nn.Linear(state_dim, dim)
        self.to_v = nn.Linear(state_dim, dim)
        self.pos_q = nn.Linear(uv_dim, dim, bias=False)
        self.pos_k = nn.Linear(uv_dim, dim, bias=False)
        self.out = nn.Linear(dim, hidden)
        for layer in (self.to_q, self.to_k, self.to_v):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.pos_q.weight, std=0.02)
        nn.init.normal_(self.pos_k.weight, std=0.02)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def keys_values(self, state: torch.Tensor, jepa_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.norm_s(state)  # [P,N,S]
        k = self.to_k(s) + self.pos_k(jepa_uv)[None]
        v = self.to_v(s)
        shape = (state.shape[0], state.shape[1], self.heads, self.head_dim)
        return k.view(shape), v.view(shape)

    def forward(
        self,
        rows: torch.Tensor,  # [n, hidden] local target rows
        row_uv: torch.Tensor,  # [n, uv_dim]
        state: torch.Tensor,
        jepa_uv: torch.Tensor,
        frame_slot: torch.Tensor,  # [n] index into the local frame list
        row_in_frame: torch.Tensor,  # [n]
        planes: torch.Tensor,  # [F, k] JEPA planes per local frame
        key_valid: torch.Tensor | None,  # [F, k*N] bool or None (all valid)
    ) -> torch.Tensor:
        q = self.to_q(self.norm_h(rows)) + self.pos_q(row_uv)
        k_all, v_all = self.keys_values(state, jepa_uv)
        frames = planes.shape[0]
        q_pad = q.new_zeros(frames, H3_ROWS_PER_LATENT, self.heads, self.head_dim)
        q_pad[frame_slot, row_in_frame] = q.view(-1, self.heads, self.head_dim)
        k = k_all[planes].flatten(1, 2)  # [F, k*N, H, D]
        v = v_all[planes].flatten(1, 2)
        mask = empty = None
        if key_valid is not None:
            # a frame without any valid key would make the masked softmax NaN; it reads nothing instead
            empty = ~key_valid.any(dim=1)
            mask = (key_valid | empty[:, None])[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q_pad.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        ).transpose(1, 2)  # [F,1008,H,D]
        picked = attended[frame_slot, row_in_frame].reshape(rows.shape[0], -1)
        if empty is not None:
            picked = picked * (~empty[frame_slot]).unsqueeze(-1).to(picked.dtype)
        return self.out(picked)


@dataclass
class BridgeContext:
    local_rows: torch.Tensor  # [n] rows in the local packed shard
    hints: torch.Tensor | None  # [n, hint_dim]
    gammas: torch.Tensor | None  # [L_aligned, hint_dim]
    betas: torch.Tensor | None
    desc_gammas: torch.Tensor | None  # [F, L_aligned, hint_dim] per-observation modulation
    desc_betas: torch.Tensor | None
    row_frame: torch.Tensor | None  # [n] target latent of each local row
    state: torch.Tensor | None  # [P,N,1664]
    jepa_uv: torch.Tensor | None  # [N, uv_dim] positions of the state grid
    row_uv: torch.Tensor | None
    frame_slot: torch.Tensor | None
    row_in_frame: torch.Tensor | None
    planes: torch.Tensor | None
    key_valid: torch.Tensor | None


class StateBridges(nn.Module):
    def __init__(
        self,
        *,
        num_blocks: int,
        hidden: int,
        aligned_layers: Sequence[int],
        xattn_layers: Sequence[int],
        h3_from_jepa: Any,  # [47,32] weights
        nearest_planes: Any,  # [47,k]
        hint_dim: int = 768,
        xattn_dim: int = 256,
        xattn_heads: int = 4,
        read_scope: str = "local",
        timestep_modulation: bool = True,
        xattn_checkpoint: bool = True,
        uv_frequencies: int = 8,
        state_dim: int = STATE_DIM,
        descriptor_dim: int = 0,
    ) -> None:
        super().__init__()
        self.aligned_layers = tuple(sorted(int(i) for i in aligned_layers))
        self.xattn_layers = tuple(sorted(int(i) for i in xattn_layers))
        for layer in self.aligned_layers + self.xattn_layers:
            if not 0 <= layer < num_blocks:
                raise ValueError(f"bridge layer {layer} outside the {num_blocks}-block H3 stack")
        if read_scope not in ("local", "all"):
            raise ValueError("read_scope must be local or all")
        self.num_blocks = num_blocks
        self.hidden = hidden
        self.read_scope = read_scope
        self.uv_frequencies = int(uv_frequencies)
        self.xattn_checkpoint = bool(xattn_checkpoint)
        self.timestep_modulation = bool(timestep_modulation) and bool(self.aligned_layers)
        self.hint_dim = hint_dim

        if self.aligned_layers:
            self.hint_in = nn.Linear(state_dim, hint_dim)
            self.hint_out = nn.Linear(hint_dim, hint_dim)
            nn.init.trunc_normal_(self.hint_in.weight, std=0.02)
            nn.init.zeros_(self.hint_in.bias)
            nn.init.trunc_normal_(self.hint_out.weight, std=0.02)
            nn.init.zeros_(self.hint_out.bias)
            self.aligned = nn.ModuleList(AlignedInjection(hint_dim, hidden) for _ in self.aligned_layers)
            if self.timestep_modulation:
                self.time_mlp = nn.Sequential(
                    nn.Linear(256, 256),
                    nn.SiLU(),
                    nn.Linear(256, 2 * hint_dim * len(self.aligned_layers)),
                )
                nn.init.zeros_(self.time_mlp[2].weight)
                nn.init.zeros_(self.time_mlp[2].bias)
        self.descriptor_dim = int(descriptor_dim)
        if self.descriptor_dim:
            self.obs_embed = ObservationEmbedding(self.descriptor_dim, hidden)
            if self.timestep_modulation:
                self.desc_mlp = nn.Sequential(
                    nn.Linear(self.descriptor_dim, 256),
                    nn.SiLU(),
                    nn.Linear(256, 2 * hint_dim * len(self.aligned_layers)),
                )
                nn.init.trunc_normal_(self.desc_mlp[0].weight, std=0.02)
                nn.init.zeros_(self.desc_mlp[0].bias)
                nn.init.zeros_(self.desc_mlp[2].weight)
                nn.init.zeros_(self.desc_mlp[2].bias)
        uv_dim = 2 + 4 * uv_frequencies
        if self.xattn_layers:
            self.xattn = nn.ModuleList(
                LocalStateCrossAttention(hidden, state_dim, xattn_dim, xattn_heads, uv_dim) for _ in self.xattn_layers
            )
        weights = torch.as_tensor(h3_from_jepa, dtype=torch.float32)
        nearest = torch.as_tensor(nearest_planes, dtype=torch.long)
        if tuple(weights.shape) != (H3_LATENT_FRAMES, JEPA_PLANES):
            raise ValueError("h3_from_jepa must be [47,32]")
        if not torch.allclose(weights.sum(dim=1), torch.ones(H3_LATENT_FRAMES)):
            raise ValueError("h3_from_jepa rows must sum to one")
        if nearest.ndim != 2 or nearest.shape[0] != H3_LATENT_FRAMES:
            raise ValueError("nearest_planes must be [47,k]")
        self.register_buffer("h3_from_jepa", weights, persistent=False)
        self.register_buffer("nearest_planes", nearest, persistent=False)
        self.register_buffer("h3_uv", _fourier_uv(H3_TOKEN_H, H3_TOKEN_W, uv_frequencies), persistent=False)
        self.register_buffer("jepa_uv", _fourier_uv(JEPA_GRID, JEPA_GRID, uv_frequencies), persistent=False)
        self._layer_slots = {layer: ("aligned", i) for i, layer in enumerate(self.aligned_layers)}
        for i, layer in enumerate(self.xattn_layers):
            if layer in self._layer_slots:
                self._layer_slots[layer] = ("both", (self._layer_slots[layer][1], i))
            else:
                self._layer_slots[layer] = ("xattn", i)

    # ------------------------------------------------------------------ helpers

    def injects_at(self, layer: int) -> bool:
        return layer in self._layer_slots

    def embed_observations(
        self, packed: torch.Tensor, descriptors: torch.Tensor, target_global_rows: torch.Tensor
    ) -> torch.Tensor:
        """Add each observation's descriptor embedding to its 1008 target rows (before the first block)."""

        if not self.descriptor_dim:
            raise RuntimeError("these bridges were built without observation descriptors")
        descriptors = descriptors.to(device=packed.device, dtype=torch.float32)
        if descriptors.ndim != 2 or descriptors.shape[1] != self.descriptor_dim:
            raise ValueError(f"observation descriptors must be [F,{self.descriptor_dim}], got {tuple(descriptors.shape)}")
        if target_global_rows.numel() != descriptors.shape[0] * H3_ROWS_PER_LATENT:
            raise ValueError("one observation descriptor per target latent is required")
        delta = self.obs_embed(descriptors).repeat_interleave(H3_ROWS_PER_LATENT, dim=0)
        rows = target_global_rows.to(device=packed.device, dtype=torch.long)
        return packed.index_add(1, rows, delta.to(packed.dtype)[None])

    def state_uv(self, grid: int, device: torch.device) -> torch.Tensor:
        """Fourier positions of a ``grid×grid`` state plane (the dense 24×24 grid is a buffer)."""

        if grid == JEPA_GRID:
            return self.jepa_uv
        return _fourier_uv(grid, grid, self.uv_frequencies).to(device)

    def aligned_hint_grid(
        self, state: torch.Tensor, valid: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[P,g*g,S]`` normalised state → ``[F*1008, hint_dim]`` hints at the target latents' times."""

        weights = self.h3_from_jepa if weights is None else weights
        planes, tokens = int(state.shape[0]), int(state.shape[1])
        grid = math.isqrt(tokens)
        h = self.hint_out(F.gelu(self.hint_in(state), approximate="tanh"))
        h = h * valid[..., None].to(h.dtype)
        h = h.view(planes, grid, grid, -1).permute(0, 3, 1, 2)
        h = F.interpolate(h.float(), size=(H3_TOKEN_H, H3_TOKEN_W), mode="bilinear", align_corners=False)
        h = h.permute(0, 2, 3, 1).reshape(planes, H3_ROWS_PER_LATENT, -1)
        h = torch.einsum("tm,mnd->tnd", weights.to(device=h.device, dtype=h.dtype), h)
        return h.reshape(weights.shape[0] * H3_ROWS_PER_LATENT, -1)

    def prepare(
        self,
        packet: StatePacket,
        *,
        video_timestep: torch.Tensor,
        target_global_rows: torch.Tensor,
        shard_start: int,
        shard_stop: int,
        compute_dtype: torch.dtype,
        time_map: tuple[torch.Tensor, torch.Tensor] | None = None,
        descriptors: torch.Tensor | None = None,
    ) -> BridgeContext:
        """Read ``packet`` into the target latents.

        ``time_map=(weights [F,P], planes [F,k<=xattn_planes])`` places ``F`` target
        latents in the state's ``P`` planes (sparse queries, compressed states).
        Without it the target must be the dense 47 latents and the state the dense 32×576 grid.
        ``descriptors [F, D]`` (required iff the bridges were built with them) additionally
        modulate the aligned injections per observation.
        """

        if bool(self.descriptor_dim) != (descriptors is not None):
            raise ValueError("observation descriptors must be given exactly when the bridges were built with them")

        state = packet.state
        if state.shape[0] != 1:
            raise ValueError("H3 bridges consume one packed sample (batch 1)")
        device = self.h3_uv.device
        num_planes = packet.planes
        if time_map is None:
            if not packet.dense or target_global_rows.numel() != H3_TARGET_ROWS:
                raise ValueError("without a time map the bridges need the dense 32×576 state and all 47,376 target rows")
            weights, frame_planes = self.h3_from_jepa, self.nearest_planes
        else:
            weights = torch.as_tensor(time_map[0], dtype=torch.float32, device=device)
            frame_planes = torch.as_tensor(time_map[1], dtype=torch.long, device=device)
            if weights.ndim != 2 or weights.shape[1] != num_planes or frame_planes.shape[0] != weights.shape[0]:
                raise ValueError(f"time map must be ([F,{num_planes}] weights, [F,k] planes)")
            if not 1 <= frame_planes.shape[1] <= self.nearest_planes.shape[1] or int(frame_planes.max()) >= num_planes:
                raise ValueError("time map planes exceed the configured xattn_planes or the state's planes")
            if target_global_rows.numel() != weights.shape[0] * H3_ROWS_PER_LATENT:
                raise ValueError("target rows do not match the time map")
        state = state[0].to(device=device)
        valid = packet.valid[0].to(device=device)
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("non-finite JEPA state reached the H3 bridges")
        rows = target_global_rows.to(device=device, dtype=torch.long)
        selected = (rows >= shard_start) & (rows < shard_stop)
        token_ids = torch.nonzero(selected, as_tuple=False).flatten()
        local_rows = rows[token_ids] - shard_start
        autocast = torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=device.type == "cuda")
        hints = gammas = betas = desc_gammas = desc_betas = row_frame = None
        with autocast:
            if self.aligned_layers:
                hints = self.aligned_hint_grid(state, valid, weights).index_select(0, token_ids)
                if self.timestep_modulation:
                    emb = _timestep_embedding(video_timestep.to(device).reshape(1))
                    mod = self.time_mlp(emb).view(len(self.aligned_layers), 2, self.hint_dim)
                    gammas, betas = mod[:, 0], mod[:, 1]
                    if descriptors is not None:
                        if descriptors.shape[0] != weights.shape[0]:
                            raise ValueError("one observation descriptor per target latent is required")
                        dmod = self.desc_mlp(descriptors.to(device=device, dtype=torch.float32))
                        dmod = dmod.view(descriptors.shape[0], len(self.aligned_layers), 2, self.hint_dim)
                        desc_gammas, desc_betas = dmod[:, :, 0], dmod[:, :, 1]
                        row_frame = token_ids // H3_ROWS_PER_LATENT
        row_uv = frame_slot = row_in_frame = planes = key_valid = None
        if self.xattn_layers and token_ids.numel():
            frame_ids = token_ids // H3_ROWS_PER_LATENT
            first = int(frame_ids.min())
            frame_slot = frame_ids - first
            row_in_frame = token_ids % H3_ROWS_PER_LATENT
            local_frames = torch.arange(first, int(frame_ids.max()) + 1, device=device)
            if self.read_scope == "all":
                planes = torch.arange(num_planes, device=device).expand(local_frames.numel(), -1)
            else:
                planes = frame_planes.index_select(0, local_frames)
            row_uv = self.h3_uv.index_select(0, row_in_frame)
            if not bool(valid.all()):
                key_valid = valid[planes].flatten(1)
        return BridgeContext(
            local_rows=local_rows,
            hints=hints,
            gammas=gammas,
            betas=betas,
            desc_gammas=desc_gammas,
            desc_betas=desc_betas,
            row_frame=row_frame,
            state=state if self.xattn_layers else None,
            jepa_uv=self.state_uv(packet.grid, device) if self.xattn_layers else None,
            row_uv=row_uv,
            frame_slot=frame_slot,
            row_in_frame=row_in_frame,
            planes=planes,
            key_valid=key_valid,
        )

    def apply(self, layer: int, packed: torch.Tensor, ctx: BridgeContext) -> torch.Tensor:
        slot = self._layer_slots.get(layer)
        if slot is None or ctx.local_rows.numel() == 0:
            return packed
        kind, index = slot
        device = packed.device
        autocast = torch.autocast(device_type=device.type, dtype=packed.dtype, enabled=device.type == "cuda")
        delta = None
        with autocast:
            if kind in ("aligned", "both"):
                a = index if kind == "aligned" else index[0]
                gamma = None if ctx.gammas is None else ctx.gammas[a]
                beta = None if ctx.betas is None else ctx.betas[a]
                if ctx.desc_gammas is not None:
                    gamma = gamma + ctx.desc_gammas[ctx.row_frame, a]
                    beta = beta + ctx.desc_betas[ctx.row_frame, a]
                delta = self.aligned[a](ctx.hints, gamma, beta)
            if kind in ("xattn", "both"):
                x = index if kind == "xattn" else index[1]
                rows = packed[0].index_select(0, ctx.local_rows)
                module = self.xattn[x]
                args = (
                    rows,
                    ctx.row_uv,
                    ctx.state,
                    ctx.jepa_uv,
                    ctx.frame_slot,
                    ctx.row_in_frame,
                    ctx.planes,
                    ctx.key_valid,
                )
                if self.xattn_checkpoint and torch.is_grad_enabled():
                    read = torch.utils.checkpoint.checkpoint(module, *args, use_reentrant=False)
                else:
                    read = module(*args)
                delta = read if delta is None else delta + read
        return packed.index_add(1, ctx.local_rows, delta.to(packed.dtype)[None])

    def load_compatible(self, state: dict[str, torch.Tensor]) -> list[str]:
        """Load weights saved before the observation-descriptor modules existed.

        Only the zero-initialised descriptor modules may be missing (they then start at zero,
        i.e. the older checkpoint's function); anything else must match exactly.  Bridges built without
        descriptors (dense layout) ignore the descriptor modules of a sparse checkpoint.
        """

        if not self.descriptor_dim:
            state = {k: v for k, v in state.items() if not k.startswith(("obs_embed.", "desc_mlp."))}
        result = self.load_state_dict(state, strict=False)
        bad = [k for k in result.missing_keys if not k.startswith(("obs_embed.", "desc_mlp."))]
        if result.unexpected_keys or bad:
            raise RuntimeError(f"bridge weights mismatch: missing {bad}, unexpected {list(result.unexpected_keys)}")
        return list(result.missing_keys)

    def output_weight_norms(self) -> dict[str, float]:
        norms: dict[str, float] = {}
        if self.aligned_layers:
            for layer, module in zip(self.aligned_layers, self.aligned):
                norms[f"aligned_{layer}"] = float(module.out.weight.detach().float().norm())
        if self.xattn_layers:
            for layer, module in zip(self.xattn_layers, self.xattn):
                norms[f"xattn_{layer}"] = float(module.out.weight.detach().float().norm())
        if self.descriptor_dim:
            norms["obs_embed"] = float(self.obs_embed.out.weight.detach().float().norm())
            if hasattr(self, "desc_mlp"):
                norms["desc_mlp"] = float(self.desc_mlp[2].weight.detach().float().norm())
        return norms
