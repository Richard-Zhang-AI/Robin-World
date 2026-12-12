"""Trajectory-conditioned V-JEPA 2.1 predictor.

The upstream ``VisionTransformerPredictor`` (weights strictly loaded) is kept
intact as ``state_predictor``; this wrapper re-implements its forward so that
camera/time conditioning can be added per grid position *after* the mask
tokens are created and *before* sorting, exactly as the spec requires:

    context  = predictor_embed(E(I0))                  positions 0..575
    targets  = mask_token                              positions 576..18431
    tokens  += camera_adapter([plane_vec | plucker]) + time_adapter(time_feats)
    tokens   = sort(tokens by position) + video modality embedding
    tokens   = predictor_blocks(tokens, RoPE(position))  -> norm -> unsort
    plane 0  = predictor_proj_context(context tokens)  (1664, teacher space)
    planes≥1 = predictor_proj(target tokens)           (1664, teacher space)

Adapter output layers are zero-initialised, so at initialisation the module
computes exactly the pretrained predictor function.

With ``temporal_causal=True`` every token attends only to planes at or before
its own, so the state at plane ``t`` depends on ``I0`` and the trajectory up
to ``t``: two trajectories sharing a prefix share that prefix's state.  The
pretrained predictor is bidirectional, so this variant starts away from the
pretrained function and relies on P20 post-training.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ..contracts import (
    JEPA_B_DIM,
    JEPA_PLANES,
    JEPA_PRED_DIM,
    JEPA_TOKENS_PER_PLANE,
    JEPA_TOTAL_TOKENS,
    STATE_DIM,
)

PLANE_VECTOR_DIM = 32
PLUCKER_DIM = 6


def _rotate(x: torch.Tensor, pos: torch.Tensor, attn: nn.Module) -> torch.Tensor:
    from ..upstream import import_vjepa21

    import_vjepa21()
    from app.vjepa_2_1.models.utils.modules import rotate_queries_or_keys

    return rotate_queries_or_keys(x, pos=pos, n_registers=attn.n_registers, has_cls_first=attn.has_cls_first)


def rope_qkv(attn: nn.Module, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotated ``q, k`` and ``v`` ``[B,H,n,D]`` of V-JEPA 2.1 ``RoPEAttention`` for tokens at ``positions``."""

    if attn.n_registers or attn.has_cls_first:
        raise ValueError("the state predictor has no register/cls tokens")
    qkv = attn.qkv(x).unflatten(-1, (3, attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    mask = positions.unsqueeze(1).repeat(1, attn.num_heads, 1)
    d_mask, h_mask, w_mask = attn.separate_positions(mask, None, None)
    if attn.interpolate_rope:
        grid = int(attn.grid_size)
        h_mask = h_mask * (attn.pretrained_grid_size - 1) / (grid - 1)
        w_mask = w_mask * (attn.pretrained_grid_size - 1) / (grid - 1)
    parts_q, parts_k, s = [], [], 0
    for size, pos in ((attn.d_dim, d_mask), (attn.h_dim, h_mask), (attn.w_dim, w_mask)):
        parts_q.append(_rotate(q[..., s : s + size], pos, attn))
        parts_k.append(_rotate(k[..., s : s + size], pos, attn))
        s += size
    if s < attn.head_dim:
        parts_q.append(q[..., s:])
        parts_k.append(k[..., s:])
    return torch.cat(parts_q, dim=-1), torch.cat(parts_k, dim=-1), v


def rope_attention(attn: nn.Module, x: torch.Tensor, positions: torch.Tensor, *, plane_causal: bool) -> torch.Tensor:
    """V-JEPA 2.1 ``RoPEAttention.forward`` for plane-sorted tokens, optionally plane-causal.

    Plane-causal attention runs one SDPA per plane (queries of plane ``t``
    against keys of planes ``0..t``) instead of materialising an
    ``18432×18432`` mask; any whole number of leading planes may be given.
    """

    batch, n, channels = x.shape
    q, k, v = rope_qkv(attn, x, positions)
    if not plane_causal:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn.proj_drop_prob, is_causal=attn.is_causal)
    else:
        if n % JEPA_TOKENS_PER_PLANE:
            raise ValueError("plane-causal attention expects whole planes of 576 tokens")
        chunks = []
        dropout = attn.proj_drop_prob if attn.training else 0.0
        for t in range(n // JEPA_TOKENS_PER_PLANE):
            rows = slice(t * JEPA_TOKENS_PER_PLANE, (t + 1) * JEPA_TOKENS_PER_PLANE)
            keys = (t + 1) * JEPA_TOKENS_PER_PLANE
            chunks.append(F.scaled_dot_product_attention(q[:, :, rows], k[:, :, :keys], v[:, :, :keys], dropout_p=dropout))
        out = torch.cat(chunks, dim=2)
    out = out.transpose(1, 2).reshape(batch, n, channels)
    return attn.proj_drop(attn.proj(out))


def plane_causal_block(block: nn.Module, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``Block.forward`` of the V-JEPA 2.1 predictor with plane-causal attention."""

    y = rope_attention(block.attn, block.norm1(x), positions, plane_causal=True)
    x = x + block.drop_path(y)
    return x + block.drop_path(block.mlp(block.norm2(x)))


def streaming_block(
    block: nn.Module, x: torch.Tensor, positions: torch.Tensor, keys: list[torch.Tensor], values: list[torch.Tensor]
) -> torch.Tensor:
    """One plane through one plane-causal block, reading the cached keys/values of the earlier planes.

    Same function as :func:`plane_causal_block` on that plane's rows, but every tensor has a
    fixed per-plane shape, so plane ``t`` is computed bit-identically however many planes follow.
    """

    attn = block.attn
    q, k, v = rope_qkv(attn, block.norm1(x), positions)
    keys.append(k)
    values.append(v)
    dropout = attn.proj_drop_prob if attn.training else 0.0
    out = F.scaled_dot_product_attention(q, torch.cat(keys, dim=2), torch.cat(values, dim=2), dropout_p=dropout)
    x = x + block.drop_path(attn.proj_drop(attn.proj(out.transpose(1, 2).reshape(x.shape))))
    return x + block.drop_path(block.mlp(block.norm2(x)))


class ConditionMLP(nn.Module):
    """``Linear → SiLU → Linear`` with a zero-initialised output layer."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TrajectoryPredictor(nn.Module):
    def __init__(
        self,
        core: nn.Module,
        *,
        camera_hidden: int = 256,
        time_hidden: int = 128,
        time_periods: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
        use_plucker: bool = True,
        mask_index: int = 0,
        checkpoint_blocks: bool = False,
        modality: str = "video",
        temporal_causal: bool = False,
    ) -> None:
        super().__init__()
        if getattr(core, "use_rope", False) is not True or core.num_patches != JEPA_TOTAL_TOKENS:
            raise ValueError("predictor must be the 64-frame 384px RoPE V-JEPA 2.1 predictor")
        if core.predictor_embed.in_features != JEPA_B_DIM or core.predictor_proj.out_features != STATE_DIM:
            raise ValueError("predictor must map 768-d context to 1664-d teacher space")
        if not core.return_all_tokens:
            raise ValueError("predictor must return context tokens (return_all_tokens=True)")
        self.state_predictor = core
        self.use_plucker = bool(use_plucker)
        cam_in = PLANE_VECTOR_DIM + (PLUCKER_DIM if self.use_plucker else 0)
        self.camera_adapter = ConditionMLP(cam_in, camera_hidden, JEPA_PRED_DIM)
        self.time_adapter = ConditionMLP(1 + 2 * len(time_periods), time_hidden, JEPA_PRED_DIM)
        self.gravity_adapter = ConditionMLP(6, time_hidden, JEPA_PRED_DIM)
        self.time_periods = tuple(float(p) for p in time_periods)
        self.mask_index = int(mask_index) % core.num_mask_tokens
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.temporal_causal = bool(temporal_causal)
        if self.temporal_causal and not all(getattr(b, "use_rope", False) for b in core.predictor_blocks):
            raise ValueError("plane-causal attention needs the RoPE predictor blocks")
        if modality not in ("video", "image"):
            raise ValueError("modality must be video or image")
        self.modality = modality
        self.register_buffer("masks_x", torch.arange(JEPA_TOKENS_PER_PLANE), persistent=False)
        self.register_buffer(
            "masks_y", torch.arange(JEPA_TOKENS_PER_PLANE, JEPA_TOTAL_TOKENS), persistent=False
        )

    def conditioning(
        self,
        plane_vectors: torch.Tensor,
        plucker: torch.Tensor,
        time_feats: torch.Tensor,
        gravity_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-position conditioning ``[B, P*576, 384]`` in flattened (t,h,w) order (P = given planes)."""

        batch, planes = plane_vectors.shape[:2]
        per_token = plane_vectors[:, :, None, :].expand(batch, planes, JEPA_TOKENS_PER_PLANE, PLANE_VECTOR_DIM)
        if self.use_plucker:
            per_token = torch.cat((per_token, plucker), dim=-1)
        cam = self.camera_adapter(per_token.reshape(batch, planes * JEPA_TOKENS_PER_PLANE, -1))
        tim = self.time_adapter(time_feats)  # [B,P,384]
        if gravity_feats is not None:
            tim = tim + self.gravity_adapter(gravity_feats)
        tim = tim[:, :, None, :].expand(batch, planes, JEPA_TOKENS_PER_PLANE, JEPA_PRED_DIM)
        return cam + tim.reshape(batch, planes * JEPA_TOKENS_PER_PLANE, JEPA_PRED_DIM)

    def forward(
        self,
        context: torch.Tensor,
        plane_vectors: torch.Tensor,
        plucker: torch.Tensor,
        time_feats: torch.Tensor,
        *,
        num_planes: int | None = None,
        streaming: bool = False,
        gravity_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw (pre-LN) teacher-space predictions ``[B,P,576,1664]`` (P = ``num_planes`` or 32).

        A prefix (``num_planes < 32``) and ``streaming`` need ``temporal_causal``: only then do the
        first planes not depend on the later ones, so the prefix equals the full prediction's first
        planes. ``streaming`` computes plane by plane with cached keys/values — the same function,
        with plane ``t`` bit-identical whatever ``num_planes`` is (used for world states).
        """

        core = self.state_predictor
        batch = context.shape[0]
        if tuple(context.shape[1:]) != (JEPA_TOKENS_PER_PLANE, JEPA_B_DIM):
            raise ValueError(f"context must be [B,576,768], got {tuple(context.shape)}")
        planes = JEPA_PLANES if num_planes is None else int(num_planes)
        if not 1 <= planes <= JEPA_PLANES:
            raise ValueError(f"num_planes must be in [1,{JEPA_PLANES}], got {planes}")
        if (planes != JEPA_PLANES or streaming) and not self.temporal_causal:
            raise ValueError("a plane prefix / streaming needs jepa.temporal_causal: a bidirectional predictor's early planes read the later ones")
        plane_vectors, plucker, time_feats = plane_vectors[:, :planes], plucker[:, :planes], time_feats[:, :planes]
        if gravity_feats is not None:
            gravity_feats = gravity_feats[:, :planes]
        if streaming:
            return self._forward_streaming(context, plane_vectors, plucker, time_feats, gravity_feats=gravity_feats)
        x = core.predictor_embed(context)
        masks_y = self.masks_y[: (planes - 1) * JEPA_TOKENS_PER_PLANE]
        pred = core.mask_tokens[self.mask_index].expand(batch, masks_y.numel(), JEPA_PRED_DIM)
        cond = self.conditioning(plane_vectors, plucker, time_feats, gravity_feats=gravity_feats).to(x.dtype)
        x = x + cond.index_select(1, self.masks_x)
        pred = pred + cond.index_select(1, masks_y)

        tokens = torch.cat((x, pred), dim=1)
        masks = torch.cat((self.masks_x, masks_y)).unsqueeze(0).expand(batch, -1)
        argsort = torch.argsort(masks, dim=1)
        masks = torch.gather(masks, 1, argsort)
        tokens = torch.gather(tokens, 1, argsort[..., None].expand_as(tokens))
        if core.modality_embedding:
            embed = core.img_mod_embed if self.modality == "image" else core.video_mod_embed
            tokens = tokens + embed
        for block in core.predictor_blocks:
            if self.temporal_causal:
                step = functools.partial(plane_causal_block, block)
                if self.checkpoint_blocks and torch.is_grad_enabled():
                    tokens = torch.utils.checkpoint.checkpoint(step, tokens, masks, use_reentrant=False)
                else:
                    tokens = step(tokens, masks)
            elif self.checkpoint_blocks and torch.is_grad_enabled():
                tokens, _ = torch.utils.checkpoint.checkpoint(block, tokens, masks, use_reentrant=False)
            else:
                tokens, _ = block(tokens, mask=masks)
        tokens = core.predictor_norm(tokens)
        reverse = torch.argsort(argsort, dim=1)
        tokens = torch.gather(tokens, 1, reverse[..., None].expand_as(tokens))
        n_ctx = self.masks_x.numel()
        plane0 = core.predictor_proj_context(tokens[:, :n_ctx])
        future = core.predictor_proj(tokens[:, n_ctx:])
        out = torch.cat((plane0, future), dim=1)
        return out.view(batch, planes, JEPA_TOKENS_PER_PLANE, STATE_DIM)

    def _forward_streaming(
        self, context: torch.Tensor, plane_vectors: torch.Tensor, plucker: torch.Tensor, time_feats: torch.Tensor, gravity_feats: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Plane-by-plane plane-causal forward with per-layer key/value caches."""

        core = self.state_predictor
        batch, planes = plane_vectors.shape[:2]
        embedded = core.predictor_embed(context)
        embed = None
        if core.modality_embedding:
            embed = core.img_mod_embed if self.modality == "image" else core.video_mod_embed
        caches: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = [([], []) for _ in core.predictor_blocks]
        outputs = []
        for p in range(planes):
            per_token = plane_vectors[:, p, None, :].expand(batch, JEPA_TOKENS_PER_PLANE, PLANE_VECTOR_DIM)
            if self.use_plucker:
                per_token = torch.cat((per_token, plucker[:, p]), dim=-1)
            t_cond = self.time_adapter(time_feats[:, p])
            if gravity_feats is not None:
                t_cond = t_cond + self.gravity_adapter(gravity_feats[:, p])
            cond = (self.camera_adapter(per_token) + t_cond[:, None, :]).to(embedded.dtype)
            if p == 0:
                x = embedded + cond
            else:
                x = core.mask_tokens[self.mask_index].expand(batch, JEPA_TOKENS_PER_PLANE, JEPA_PRED_DIM) + cond
            if embed is not None:
                x = x + embed
            positions = torch.arange(p * JEPA_TOKENS_PER_PLANE, (p + 1) * JEPA_TOKENS_PER_PLANE, device=x.device)
            positions = positions.unsqueeze(0).expand(batch, -1)
            for block, (keys, values) in zip(core.predictor_blocks, caches):
                x = streaming_block(block, x, positions, keys, values)
            x = core.predictor_norm(x)
            outputs.append(core.predictor_proj_context(x) if p == 0 else core.predictor_proj(x))
        return torch.stack(outputs, dim=1)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "state_predictor": list(self.state_predictor.parameters()),
            "camera_adapter": list(self.camera_adapter.parameters()) + list(self.gravity_adapter.parameters()),
            "time_adapter": list(self.time_adapter.parameters()),
        }
