"""Variable-duration RGB-conditioned geometry on the released SpatialWorld-R1 backbone.

Temporal layout follows the Apache-2.0 licensed MiniMax and Hugging Face H3
implementation (Copyright 2026 The MiniMax and HuggingFace Teams).
"""
import math

import torch

from spatialworld_r1.backbone import SpatialWorldR1GeometryBackbone
from spatialworld_r1_state.understanding import dense as ds

MAPS = ('camera', 'depth', 'normal')


_ROPE_FRAME_RESCALE = 5.0 / 3.0


_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    r"""The rotary time of every latent frame, starting at `origin`. Spacing is non-uniform: `5/3 * (1, 4, 4, 4, 4)`."""
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _channels(values, like):
    return torch.as_tensor(values, device=like.device, dtype=torch.float32).view(1, -1, 1, 1, 1)


def _pad_tail(x, extra):
    if extra <= 0:
        return x
    return torch.cat((x, x[:, :, -1:].expand(-1, -1, extra, -1, -1)), dim=2)


class StageCGeometry:
    """Temporal geometry inference on the public DenseStream backbone."""

    def __init__(self, core):
        self.core = core
        self.core.checkpointing = False

    @property
    def transformer(self):
        return self.core.transformer

    @property
    def pack(self):
        return ds.patchify

    @property
    def device(self):
        return self.core.device

    @property
    def vae(self):
        return self.core.vae

    def map_ids(self, names):
        return self.core.map_ids(names)

    def _frame_groups(self, t):
        if t < 1:
            raise ValueError('A clip must contain a real frame')
        vae = self.vae
        ratio = vae.temporal_compression_ratio
        spans = [ratio - vae.frame_pre_padding] + [ratio] * (vae.tokens_chunk_size - 1)
        groups = []
        start = 0
        while start < t:
            span = spans[len(groups) % len(spans)]
            stop = min(start + span, t)
            groups.append((start, stop, span))
            start = stop
        return groups

    @torch.no_grad()
    def encode_frames(self, x, seed=42):
        if x.ndim != 5 or x.shape[1] != 3:
            raise ValueError('Expected RGB or map values [B,3,T,H,W]')
        t = x.shape[2]
        count = len(self._frame_groups(t))
        vae = self.vae
        # The released VAE removes token_drop latents from a temporal encode.
        # Supply a guard chunk only when the last real token would be dropped.
        # H3's native one-frame codec has zero trailing token drop.
        drop = int(t > 1) * vae.config.token_drop
        chunks = math.ceil((count + drop) / vae.tokens_chunk_size)
        minimum = (chunks - 1) * vae.config.clip_length + 1
        x = _pad_tail(x.to(self.device, dtype=torch.float32), minimum - t)
        normalized = (x - _channels(ds.PIXEL_MEAN, x)) / _channels(ds.PIXEL_STD, x)
        posterior = vae.encode(normalized, return_dict=False)[0]
        generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        z = posterior.mode() if generator is None else posterior.sample(generator=generator)
        if z.shape[2] < count:
            raise ValueError(f'H3 omitted a real latent: {z.shape[2]} < {count}')
        z = z[:, :, :count].to(torch.float16).float()
        return ((z - _channels(vae.config.latents_mean, z)) / _channels(vae.config.latents_std, z)).to(torch.bfloat16)

    @torch.no_grad()
    def decode_frames(self, z, t):
        vae = self.vae
        if z.ndim != 5 or z.shape[2] != len(self._frame_groups(t)):
            raise ValueError('Requested output duration differs from the encoded time grid')
        z = (z.float() * _channels(vae.config.latents_std, z) + _channels(vae.config.latents_mean, z)).to(vae.dtype)
        # The official single-frame decoder also repeats its one latent up to
        # tokens_chunk_size. A partial final video chunk uses the identical rule.
        z = _pad_tail(z, (-z.shape[2]) % vae.tokens_chunk_size)
        with torch.autocast(device_type=z.device.type, dtype=torch.float16, enabled=z.is_cuda):
            pixels = vae.decode(z, return_dict=False)[0][:, :, :t]
        if pixels.shape[2] != t:
            raise ValueError(f'H3 returned {pixels.shape[2]} of {t} requested frames')
        return (pixels.float() * _channels(ds.PIXEL_STD, pixels) + _channels(ds.PIXEL_MEAN, pixels)).clamp(0, 1)

    @torch.no_grad()
    def context(self, text, tags, z, t, noise):
        batch, _, length, height, width = z.shape
        if text.ndim != 3 or text.shape[0] != batch or tags.ndim != 1 or len(tags) != text.shape[1]:
            raise ValueError('Invalid semantic prefix shape')
        device = self.device
        prefix = text.shape[1]
        rows = self.pack(z.float().to(device))
        if rows.shape != noise.shape:
            raise ValueError('Anchor noise and encoded RGB must have the same shape')
        rows = ds.ANCHOR_TIMESTEP * rows + (1.0 - ds.ANCHOR_TIMESTEP) * noise.to(rows)
        times = _temporal_position_grid(length, float(prefix))
        spatial = ds.frame_positions(height, width, float(prefix))
        positions = spatial.repeat(length, 1)
        positions[:, 0] = times.repeat_interleave(len(spatial))
        scene_rows = positions.shape[0]
        text_positions = torch.zeros(prefix, 3, dtype=torch.float64)
        text_positions[:, 0] = torch.arange(prefix, dtype=torch.float64)
        index = torch.arange(prefix + scene_rows, device=device)
        # Observation camera poses are not provided at inference. H3 uses
        # identity calibration for the RGB condition and all geometry rows.
        view = torch.eye(4, device=device).expand(batch, 1, 4, 4)
        intrinsics = torch.eye(3, device=device).expand(batch, 1, 3, 3)
        cache = [None] * len(self.transformer.transformer_blocks)
        with ds.generation_route(), ds._streaming('capture', cache), torch.enable_grad():
            # The generation branch is frozen, including its projections. The
            # existing stream processor keeps K/V on-device when grad mode is on.
            self.transformer(
                hidden_states=rows, encoder_hidden_states=text.detach().to(device),
                audio_hidden_states=torch.zeros(batch, 0, self.transformer.audio_proj_in.in_features, device=device),
                timestep=torch.tensor([float(t), ds.ANCHOR_TIMESTEP], device=device),
                timestep_indices=(index >= prefix).long(),
                token_tags=torch.cat((tags.to(device=device, dtype=torch.long), index[prefix:].new_full((scene_rows,), ds.VIDEO_TAG))),
                position_ids=torch.cat((text_positions, positions)).to(device),
                video_indices=index[prefix:], audio_indices=index[:0], text_indices=index[:prefix],
                return_dict=False, fused_prope=True, prope_token_indices=index[prefix:],
                prope_frame_ids=index.new_zeros(scene_rows), cam_viewmats=view, cam_K=intrinsics,
            )
        if cache[0][0].requires_grad:
            raise RuntimeError('Unexpected trainable weights in frozen RGB conditioning stream')
        return ds.Context(cache, positions.to(device), view, intrinsics, float(t))

    def velocity(self, context, map_ids, x):
        # The released dense attention natively sees all rows (all times and
        # selected maps) plus the RGB condition. There is no framewise loop.
        return self.core.velocity(context, map_ids, x)

    def forward(self, text, tags, z, t, noise, map_ids, rows):
        return self.velocity(self.context(text, tags, z, t, noise), map_ids, rows)

    __call__ = forward

    @torch.no_grad()
    def sample(self, text, tags, z, map_ids, *, steps=20, shift=3.0, seed=42):
        if steps < 1 or shift <= 0 or not map_ids:
            raise ValueError('Expected positive solver settings and at least one map')
        batch, channels, length, height, width = z.shape
        count = length * (height // 2) * (width // 2)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        anchor = torch.randn((batch, count, channels * 4), device=self.device, generator=gen)
        x = torch.randn((batch, len(map_ids), count, channels * 4), device=self.device, generator=gen)
        sigmas = [float(ds.shifted_sigma(1.0 - k / steps, shift)) for k in range(steps + 1)]
        for sigma, following in zip(sigmas, sigmas[1:]):
            v = self(text, tags, z, 1.0 - sigma, anchor, map_ids, x)
            clean = x + sigma * v.float()
            x = (following / sigma) * x + (1.0 - following / sigma) * clean
        rows = x.reshape(batch, len(map_ids), length, height // 2, width // 2, channels, 2, 2)
        return rows.permute(0, 1, 5, 2, 3, 6, 4, 7).reshape(batch, len(map_ids), channels, length, height, width)


def load_model(paths, device):
    backbone = SpatialWorldR1GeometryBackbone(
        device=device,
        adapter_slot="dense_flow20_video",
        with_vae=True,
        paths=paths,
    )
    dense = backbone.dense
    if len(dense.transformer.transformer_blocks) != 50:
        raise ValueError("Stage-C evaluation requires the 50-block H3 backbone")
    if tuple(dense.map_types[:3]) != MAPS:
        raise ValueError(f"Unexpected geometry map ordering: {dense.map_types}")
    dense.eval().requires_grad_(False)
    return StageCGeometry(dense)
