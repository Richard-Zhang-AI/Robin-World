"""Geometry of world-model observations: the dense stream inside JEPA-SpatialWorld-R1's sparse renders,
plus Bullet-Time Route A (Latent & RoPE Time-Freeze `tau = t*`), Route B (`PointCloudConditionBridge`),
and Progressive Generate-and-Reconstruct 3D Point-Cloud Accumulation (`P^{(1:k)} = U_{j=1}^k P_j`).

The P30 world model predicts a JEPA state from the first frame and the camera trajectory, and renders an observation
(one latent frame at a queried time) from it: StateBridges inject the state into the observation slot of an H3
document ``[text | first frame | audio | slot]``.  That forward is the generation stream of the dense stream: map rows
co-located with the slot (same rotary positions, same camera) read its per-block K/V, so an observation is drawn as RGB
and as camera field / depth / normals.  The slot rows never see the map rows, so the RGB render is unchanged; trained
jointly, the map losses reach the JEPA predictor through the K/V of the slot rows, i.e. through the bridges.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .dense import Context, DenseStream, _streaming, generation_route, patchify, shifted_sigma, unpatchify
from .experts import _Route
from .gen_lora import GenerationLoRA, bullet_time_route, lora_targets
from .maps import camera_map
from .multiview import FeedForward3DGSHead, SpatialContextPool
from .pointcloud_bridge import (
    PointCloudConditionBridge,
    PointCloudProjection,
    complete_pointcloud_geometry_and_rgb,
    fuse_multiview_pointclouds,
    splat_pointcloud_to_camera,
    unproject_rgbd_to_pointcloud,
    unproject_rgbd_with_normals,
)
from .teacher import GeometryTeacher, depth_image, image_depth, image_normals, normal_image, normals_from_depth

MAPS = ("camera", "depth", "normal")
ANCHOR = 0.999
WORLD_UP = (0.0, -1.0, 0.0)  # OmniWorld-Game worlds: the cameras' up direction is world -Y

SlotProjections = Union[PointCloudProjection, Sequence[PointCloudProjection], None]


def tubelet_slots(query: Any) -> list[int]:
    """Indices of query slots that are multi-frame native 3D-VAE tubelet latents."""
    return [i for i, n in enumerate(query.slots.support_lengths().tolist()) if int(n) > 1]


def slot_projections(pc_proj: SlotProjections) -> list[PointCloudProjection]:
    """One point-cloud projection per query slot; [] when there is no usable condition."""
    if pc_proj is None:
        return []
    projs = list(pc_proj) if isinstance(pc_proj, (list, tuple)) else [pc_proj]
    return projs if all(p.warped_latent is not None for p in projs) else []


def pc_loss_weight(proj: PointCloudProjection, device: torch.device) -> torch.Tensor:
    """(1, 1, H, W) RGB loss weights of one slot from its point-cloud projection."""
    vis_map = proj.visibility_mask.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    inv_d_map = proj.warped_inv_depth.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    # Foreground subject emphasis (2.5x on near/central orbiting object) +
    # disocclusion/out-of-frustum hole emphasis (2.5x) + boundary seam transition emphasis (4.5x)
    d_med = inv_d_map.median()
    fg_mask = (inv_d_map >= d_med).float() * vis_map
    hole_mask = 1.0 - vis_map
    seam_mask = (F.max_pool2d(hole_mask, kernel_size=9, stride=1, padding=4) > 0.5).float() * (
        F.max_pool2d(vis_map, kernel_size=9, stride=1, padding=4) > 0.5
    ).float()
    return 1.0 + 1.5 * fg_mask + 1.5 * hole_mask + 2.0 * seam_mask


def camera_angles(c2w: torch.Tensor, K: torch.Tensor, world_up: tuple[float, float, float] = WORLD_UP) -> torch.Tensor:
    """(F, 3) roll / pitch / vertical FoV in degrees (Puffin's convention) of OpenCV cameras ``c2w`` (F, 4, 4).

    ``K`` is the normalised intrinsic matrix (fy in image heights), (3, 3) or (F, 3, 3).
    """

    up = torch.einsum("fji,j->fi", c2w[:, :3, :3].double(), torch.tensor(world_up, dtype=torch.float64))
    up = up / up.norm(dim=-1, keepdim=True)
    pitch = torch.rad2deg(torch.asin(up[:, 2].clamp(-1.0, 1.0)))
    roll = torch.rad2deg(torch.atan2(-up[:, 0], -up[:, 1]))
    fy = (K if K.ndim == 3 else K.unsqueeze(0).expand(c2w.shape[0], -1, -1))[:, 1, 1].double()
    return torch.stack((roll, pitch, torch.rad2deg(2.0 * torch.atan(0.5 / fy))), dim=-1).float()


@dataclasses.dataclass
class Observation:
    """One queried frame: its sparse query, true RGB and map targets (images and latent rows)."""

    query: Any
    rgb: torch.Tensor  # (1, 3, H, W) decoded true frame
    images: torch.Tensor  # (1, M, 3, H, W) target maps
    rows: torch.Tensor  # (1, M, R, 4C) target map latent rows
    camera: torch.Tensor  # (1, 3) roll / pitch / vertical FoV
    surface: torch.Tensor  # (1, H, W)
    normals: torch.Tensor  # (1, H, W, 3)


class WorldGeometry:
    """P30 world model (predictor + bridges + optional PointCloudConditionBridge) and the dense stream sharing one H3."""

    def __init__(
        self,
        config: Any,
        dense: DenseStream,
        bridges: Any,
        predictor: Any,
        core: Any,
        teacher: GeometryTeacher,
        pc_bridge: PointCloudConditionBridge | None = None,
    ) -> None:
        self.config = config
        self.dense = dense
        self.bridges = bridges
        self.predictor = predictor
        self.core = core
        self.teacher = teacher
        self.device = core.device
        hidden = int(dense.transformer.config.hidden_size)
        self.pc_bridge = pc_bridge if pc_bridge is not None else PointCloudConditionBridge(hidden=hidden).to(self.device)
        self.spatial_pool: SpatialContextPool | None = None
        self.gs_head: FeedForward3DGSHead | None = None
        self.gen_lora: GenerationLoRA | None = None
        self.pc_hidden = False

    def enable_gen_lora(self, rank: int, alpha: float, targets: str = "attn") -> GenerationLoRA:
        """Attach the bullet-time generation LoRA (B = 0: the DiT is unchanged until it is trained)."""

        if self.gen_lora is None:
            self.gen_lora = GenerationLoRA(self.dense.transformer, rank=rank, alpha=alpha, targets=lora_targets(targets))
        return self.gen_lora

    def load_bullet_time_weights(self, ckpt_dir: str | Path) -> None:
        """Generation LoRA (rank/targets read from the file) and the hidden point-cloud path, if the run trained them."""

        path = Path(ckpt_dir) / "gen_lora.pt"
        if path.is_file():
            state = torch.load(path, map_location=self.device, weights_only=True)
            names = {k.split(".")[1] for k in state if k.startswith("experts.")}
            rank = int(next(v for k, v in state.items() if k.endswith(".a")).shape[0])
            targets = "attn_ff" if any("ff_net" in n for n in names) else "attn"
            meta = json.loads((Path(ckpt_dir) / "state.json").read_text()).get("config", {}) if (Path(ckpt_dir) / "state.json").is_file() else {}
            self.enable_gen_lora(rank, float(meta.get("gen_lora_alpha", rank)), targets).load_state_dict(state)
        self.pc_hidden = bool(float(self.pc_bridge.fc_hidden.weight.detach().abs().max()) > 0.0)

    @contextlib.contextmanager
    def _slot_hidden_residual(self, residual: torch.Tensor | None) -> Iterator[None]:
        """Add ``residual`` (B, R, hidden) to the last R video rows right after ``proj_in`` (the query slot)."""

        if residual is None:
            yield
            return

        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor | None:
            n = int(residual.shape[1])
            if _Route.understanding or output.shape[1] < n:
                return None
            return torch.cat((output[:, :-n], output[:, -n:] + residual.to(output.dtype)), dim=1)

        handle = self.dense.transformer.proj_in.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def _pc_hidden_residual(self, pc_proj: SlotProjections, video_t: torch.Tensor, skip: Sequence[int] = ()) -> torch.Tensor | None:
        """Hidden-state point-cloud residual per slot; slots in ``skip`` (clean context frames) get none."""
        projs = slot_projections(pc_proj)
        if not self.pc_hidden or not projs:
            return None
        parts = [
            None if i in skip else self.pc_bridge.hidden_residual(p.warped_latent, p.visibility_mask, p.warped_inv_depth, video_t, normal_incidence=p.normal_incidence)
            for i, p in enumerate(projs)
        ]
        ref = next(r for r in parts if r is not None)
        return torch.cat([torch.zeros_like(ref) if r is None else r for r in parts], dim=1)

    def _pc_rows(
        self, video_rows: torch.Tensor, pc_proj: SlotProjections, video_t: torch.Tensor, skip: Sequence[int] = (), tubelet: Sequence[int] = ()
    ) -> torch.Tensor:
        """Point-cloud condition on the query slots, each slot reading its own projection (slots are the last rows).

        ``tubelet`` slots (native 3D-VAE latents covering 4 frames) keep only the learned residual: their latent format
        differs from the single-frame ``warped_latent`` (cos ~0.73), so it is never blended into their rows.
        """
        projs = slot_projections(pc_proj)
        if not projs:
            return video_rows
        lh, lw = projs[0].warped_latent.shape[-2:]
        n = len(projs) * (lh // 2) * (lw // 2)
        slots = video_rows[:, -n:].chunk(len(projs), dim=1)
        injected = [
            s if i in skip else self.pc_bridge.inject_video_rows(
                s, p.warped_latent, p.visibility_mask, p.warped_inv_depth, video_t, normal_incidence=p.normal_incidence,
                latent_blend=(i not in tubelet) or bool(getattr(p, "tubelet_latent", False)),
            )
            for i, (s, p) in enumerate(zip(slots, projs))
        ]
        return torch.cat((video_rows[:, :-n], *injected), dim=1)

    def _pc_guidance(
        self, denoised: torch.Tensor, pc_proj: SlotProjections, step_index: int, num_steps: int, max_blend: float, skip: Sequence[int] = (),
        tubelet: Sequence[int] = (),
    ) -> torch.Tensor:
        projs = slot_projections(pc_proj)
        if not projs or max_blend <= 0.0:
            return denoised
        return torch.cat(
            [
                denoised[:, :, i : i + 1] if (i in skip or (i in tubelet and not getattr(p, "tubelet_latent", False))) else self.pc_bridge.guided_denoised_latent(
                    denoised[:, :, i : i + 1], p.warped_latent, p.visibility_mask,
                    step_index=step_index, num_steps=num_steps, max_blend=max_blend, normal_incidence=p.normal_incidence,
                )
                for i, p in enumerate(projs)
            ],
            dim=2,
        )

    def _context_rows(self, layout: Any, n_slots: int, context: Sequence[int]) -> torch.Tensor | None:
        """Sequence positions of the rows of the slots given as clean context frames."""
        if not context:
            return None
        rows = torch.from_numpy(layout.source.target_video_indices).to(self.device).reshape(n_slots, -1)
        return rows[list(context)].reshape(-1)

    @torch.no_grad()
    def _self_context(
        self, h3_batch: Any, inputs: dict[str, Any], packet: Any, clean: torch.Tensor, context: Sequence[int],
        projs: list[PointCloudProjection], tube: Sequence[int], anchor: torch.Tensor, audio_clean: torch.Tensor,
        generator: torch.Generator, bullet_time: bool,
    ) -> torch.Tensor:
        """``clean`` with its context slots replaced by the model's one-step x0 estimate at a random noise level.

        All slots are noised to one level t ~ U[0.60, 0.95] (a softened history, like a sampled previous chunk) and denoised once with the same anchor and point-cloud
        condition the loss forward uses; the anchor and the point cloud stay exact, so the loss forward learns to
        trust the 3D condition over a drifting history (the bullet-time counterpart of SpatialWorld-R1's Stage-2 exit-step
        rollout, without the multi-step chunk pass).
        """
        core, device = self.core, self.device
        t_sc = 0.6 + 0.35 * float(torch.rand((), generator=generator, device=device))
        video_t = torch.tensor(t_sc, device=device)
        x_t = t_sc * clean + (1.0 - t_sc) * torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
        anchor_noise = torch.randn(anchor.shape, generator=generator, device=device, dtype=torch.float32)
        video_rows = torch.cat((patchify(ANCHOR * anchor + (1.0 - ANCHOR) * anchor_noise), patchify(x_t)), dim=1)
        video_rows = self._pc_rows(video_rows, projs, video_t, tubelet=tube)
        residual = self._pc_hidden_residual(projs, video_t)
        with generation_route(), bullet_time_route(bool(bullet_time and self.gen_lora is not None)), self._slot_hidden_residual(residual):
            prediction, _ = core._state_forward(
                video_rows=video_rows,
                audio_rows=audio_clean,
                prompt=inputs["prompt"],
                layout=inputs["layout"],
                video_t=video_t,
                audio_t=torch.tensor(ANCHOR, device=device),
                viewmats=inputs["viewmats"],
                K=inputs["K"],
                frame_ids=inputs["frame_ids"],
                state=packet,
                time_map=core._time_map(inputs, packet),
                descriptors=inputs["descriptors"],
            )
        n_slots, (lh, lw) = int(clean.shape[2]), clean.shape[-2:]
        x0_rows = (patchify(x_t) + (1.0 - t_sc) * prediction.float()).reshape(1, n_slots, -1, prediction.shape[-1])
        out = clean.clone()
        for i in context:
            out[:, :, i : i + 1] = unpatchify(x0_rows[:, i], lh, lw)
        return out

    def enable_spatial_context(self) -> SpatialContextPool:
        """Attach the bidirectional multi-anchor pool (N=2..6), initialized from DA3-LARGE camera pose weights."""

        if self.spatial_pool is None:
            width = self.predictor.state_predictor.predictor_embed.in_features
            self.spatial_pool = SpatialContextPool(context_dim=width).to(self.device)
            self.spatial_pool.init_from_pretrained_da3()
        return self.spatial_pool

    def enable_gs_head(self) -> FeedForward3DGSHead:
        """Attach the feed-forward 3D Gaussian Splatting head (`D4 / GS-Head`), initialized from DA3-LARGE trunk weights."""

        if self.gs_head is None:
            self.gs_head = FeedForward3DGSHead().to(self.device)
            self.gs_head.init_from_pretrained_da3()
        return self.gs_head

    def attach_spatial_context(self, item: dict[str, Any], anchor_frames: list[int]) -> dict[str, Any]:
        """Condition `context_b` on N stored frame latents and their 6-DoF camera poses."""

        from ..models.sparse import load_frame_latents

        if self.spatial_pool is None or len(anchor_frames) <= 1:
            return item
        tensors = item["h3_tensors"]
        c2w = tensors["camera_c2w"]
        K = tensors["camera_K"]
        latents = []
        anc_c2ws = []
        anc_Ks = []
        for frame in anchor_frames:
            f_idx = int(frame)
            z = load_frame_latents(item["frames_path"], [f_idx])  # (24, 1, H, W)
            latents.append(z)
            anc_c2ws.append(c2w[f_idx])
            anc_Ks.append(K[f_idx] if K.ndim == 3 else K)
        stacked = torch.stack(latents, dim=0).to(self.device).float()
        c2w_stack = torch.stack(anc_c2ws, dim=0).to(self.device).float()
        K_stack = torch.stack(anc_Ks, dim=0).to(self.device).float()
        updated = dict(item)
        context = item["context_b"].to(self.device).float()
        updated["context_b"] = self.spatial_pool(
            context, stacked, anchor_c2ws=c2w_stack, anchor_Ks=K_stack
        ).to(item["context_b"].dtype)
        updated["spatial_anchor_frames"] = [int(f) for f in anchor_frames]
        return updated

    @torch.no_grad()
    def anchor_rgbd(self, item: dict[str, Any], frame: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode anchor frame `rgb (1, 3, H, W)` and teacher `inv_depth (1, H, W)` without encoding dense maps."""
        from ..models.sparse import load_frame_latents

        if int(frame) == 0 and "anchor_latents" in item["h3_tensors"]:
            z = item["h3_tensors"]["anchor_latents"].unsqueeze(0).to(self.device, torch.float32)
        else:
            z = load_frame_latents(item["frames_path"], [int(frame)]).unsqueeze(0).to(self.device, torch.float32)
        rgb = self.decode(z)
        depth, surface = self.teacher.depth(rgb)
        inv_d = image_depth(depth_image(depth, surface))
        return rgb, inv_d

    @torch.no_grad()
    def splat_cached_pointcloud_condition(
        self,
        pts_w: torch.Tensor,
        cols: torch.Tensor,
        norms_w: torch.Tensor | None,
        height: int,
        width: int,
        target_K: torch.Tensor,
        target_c2w: torch.Tensor,
        *,
        target_inv_depth: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        coarse_rgb: torch.Tensor | None = None,
        erode_silhouette: bool = False,
        encode_latent: bool = True,
    ) -> PointCloudProjection:
        """Splat a precomputed 3D point cloud `(pts_w, cols, norms_w)` into `target_c2w` and complete holes."""
        proj = splat_pointcloud_to_camera(
            pts_w,
            cols,
            target_K,
            target_c2w,
            height,
            width,
            normals_world=norms_w,
            min_normal_cos=0.20,
            splat_radius=2,
        )
        # Close narrow internal sub-pixel cracks inside visible surfaces while keeping true frustum/disocclusion holes open
        w_rgb, w_inv_d, w_vis = proj.warped_rgb, proj.warped_inv_depth, proj.visibility_mask
        w_inc = proj.normal_incidence if proj.normal_incidence is not None else w_vis
        for k_c in (5, 7):
            pad_c = k_c // 2
            dil = F.max_pool2d(w_vis, kernel_size=k_c, stride=1, padding=pad_c)
            ero = -F.max_pool2d(-dil, kernel_size=k_c, stride=1, padding=pad_c)
            crack = (ero > 0.5) & (w_vis < 0.5)
            if bool(crack.any()):
                w_s = F.avg_pool2d(w_vis, kernel_size=k_c, stride=1, padding=pad_c) + 1e-6
                w_rgb = torch.where(crack.expand_as(w_rgb), F.avg_pool2d(w_rgb * w_vis, kernel_size=k_c, stride=1, padding=pad_c) / w_s, w_rgb)
                w_inv_d = torch.where(crack, F.avg_pool2d(w_inv_d * w_vis, kernel_size=k_c, stride=1, padding=pad_c) / w_s, w_inv_d)
                w_inc = torch.where(crack, F.avg_pool2d(w_inc * w_vis, kernel_size=k_c, stride=1, padding=pad_c) / w_s, w_inc)
                w_vis = torch.where(crack, torch.ones_like(w_vis), w_vis)
        proj = dataclasses.replace(proj, warped_rgb=w_rgb, warped_inv_depth=w_inv_d, visibility_mask=w_vis, normal_incidence=w_inc)
        proj = complete_pointcloud_geometry_and_rgb(
            proj,
            target_inv_depth=target_inv_depth,
            target_normals=target_normals,
            coarse_rgb=coarse_rgb,
            encode_fn=(lambda rgb: self.dense.encode(rgb, seed=None).float()) if encode_latent else None,
            erode_silhouette=erode_silhouette,
        )
        return dataclasses.replace(proj, geometry_completed=bool(target_inv_depth is not None))

    @torch.no_grad()
    def encode_clip_mode(self, rgb: torch.Tensor) -> torch.Tensor:
        """(17, 3, H, W) frames in [0, 1] -> normalised (24, 5, h, w) posterior-mode latents of one VisualVAE clip.

        Calls the per-clip encoder directly: the public encode drops ``token_drop`` trailing latents of the whole
        sequence, which for a lone 17-frame clip would leave 2 of its 5 latents.
        """
        from .dense import PIXEL_MEAN, PIXEL_STD

        vae, dev = self.dense.vae, rgb.device
        if int(rgb.shape[0]) != int(vae.config.clip_length):
            raise ValueError(f"encode_clip_mode needs {vae.config.clip_length} frames, got {rgb.shape[0]}")
        pm = torch.tensor(PIXEL_MEAN, device=dev).view(1, -1, 1, 1, 1)
        ps = torch.tensor(PIXEL_STD, device=dev).view(1, -1, 1, 1, 1)
        x = (rgb.float().permute(1, 0, 2, 3)[None] - pm) / ps
        enc_dtype = next(vae.encoder.parameters()).dtype
        moments = vae._encode_clip(x.to(enc_dtype))
        latent = moments[:, : moments.shape[1] // 2].to(torch.float16).float()
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
        return ((latent - mean) / std)[0]

    @torch.no_grad()
    def tubelet_pc_condition(
        self,
        pts_w: torch.Tensor,
        cols: torch.Tensor,
        norms_w: torch.Tensor | None,
        height: int,
        width: int,
        K: torch.Tensor,
        c2w: torch.Tensor,
        native_latents: Sequence[int],
        projs: Sequence[PointCloudProjection],
        *,
        last_frame: int = 157,
    ) -> list[PointCloudProjection]:
        """Give the tubelet slots of a native query a point-cloud latent in their own format.

        For every 17-frame chunk the query touches, the cloud is rendered into all 17 cameras (same splat + hole
        completion as the per-slot condition) and the clip is encoded by the VisualVAE; latent k of the chunk then
        replaces the single-frame ``warped_latent`` of the slot holding native latent ``5c + k`` (marked
        ``tubelet_latent`` so it may be blended into the rows and used for guidance). Visibility / depth stay the
        representative frame's. Chunk-start slots keep their single-frame latent (same format as their target).
        """
        from ..geometry.time_grid import h3_latent_supports

        _, lengths = h3_latent_supports(158)
        lat = [int(n) for n in native_latents]
        out = list(projs)
        for c in sorted({n // 5 for n in lat}):
            frames = [min(int(last_frame), 17 * c + i) for i in range(17)]
            rgbs = []
            for f in frames:
                p = self.splat_cached_pointcloud_condition(
                    pts_w, cols, norms_w, height, width, K[f] if K.ndim == 3 else K, c2w[f], erode_silhouette=True, encode_latent=False
                )
                rgbs.append(p.warped_rgb.float())
            z = self.encode_clip_mode(torch.cat(rgbs, dim=0))
            for k in range(5):
                n = 5 * c + k
                if n in lat and int(lengths[n]) > 1:
                    i = lat.index(n)
                    ref = out[i].warped_latent
                    out[i] = dataclasses.replace(
                        out[i], warped_latent=z[:, k : k + 1][None].to(ref.dtype if ref is not None else torch.float32), tubelet_latent=True
                    )
        return out

    @torch.no_grad()
    def build_scene_group_multiview_condition(
        self,
        item: dict[str, Any],
        sibling_rows: list[dict[str, Any]],
        target_frame: int,
        *,
        target_inv_depth: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        coarse_rgb: torch.Tensor | None = None,
        erode_silhouette: bool = False,
    ) -> tuple[dict[str, Any], PointCloudProjection]:
        """Accumulate 3D surfel clouds `P^{(1:k)} = U_{j=1}^k P_j` across sibling cross-view viewpoints with normal culling."""
        from ..models.sparse import load_frame_latents

        tensors = item["h3_tensors"]
        K = tensors["camera_K"]
        c2w = tensors["camera_c2w"]
        tgt_K = K[target_frame] if K.ndim == 3 else K
        cache_key = ("sib",) + tuple(str(r.get("sample_id", "")) for r in sibling_rows)
        cloud_cache = item.get("_anchor_cloud_cache")
        if isinstance(cloud_cache, dict) and cloud_cache.get("key") == cache_key:
            pts_f, cols_f, norms_f, height, width = cloud_cache["data"]
            updated_item = item
        else:
            clouds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            z0 = (
                tensors["anchor_latents"]
                if "anchor_latents" in tensors
                else load_frame_latents(item["frames_path"], [0])
            )
            anchor_latents_list: list[torch.Tensor] = [z0]

            rgb0, inv_d0 = self.anchor_rgbd(item, 0)
            height, width = rgb0.shape[-2:]
            ref_K0 = K[0] if K.ndim == 3 else K
            pts0, cols0, norms0, _ = unproject_rgbd_with_normals(
                rgb0, inv_d0, ref_K0, c2w[0], include_bg_layer=False
            )
            clouds.append((pts0, cols0, norms0))
            views_rgbs: list[torch.Tensor] = [rgb0]
            views_inv_ds: list[torch.Tensor] = [inv_d0]
            views_Ks: list[torch.Tensor] = [ref_K0]
            views_c2ws: list[torch.Tensor] = [c2w[0]]

            for sib_row in sibling_rows:
                sib_item = self.item(sib_row)
                sib_tensors = sib_item["h3_tensors"]
                sib_K = sib_tensors["camera_K"]
                sib_c2w = sib_tensors["camera_c2w"]
                sib_f = 51
                sib_rgb, s_inv_d = self.anchor_rgbd(sib_item, sib_f)
                s_K = sib_K[sib_f] if sib_K.ndim == 3 else sib_K
                pts_s, cols_s, norms_s, _ = unproject_rgbd_with_normals(
                    sib_rgb, s_inv_d, s_K, sib_c2w[sib_f], include_bg_layer=False
                )
                clouds.append((pts_s, cols_s, norms_s))
                views_rgbs.append(sib_rgb)
                views_inv_ds.append(s_inv_d)
                views_Ks.append(s_K)
                views_c2ws.append(sib_c2w[sib_f])
                anchor_latents_list.append(load_frame_latents(sib_item["frames_path"], [sib_f]))

            updated_item = dict(item)
            if self.spatial_pool is not None and len(anchor_latents_list) > 1:
                stacked = torch.stack(anchor_latents_list, dim=0).to(self.device).float()
                c2w_stack = torch.stack(views_c2ws, dim=0).to(self.device).float()
                K_stack = torch.stack(views_Ks, dim=0).to(self.device).float()
                ctx = item["context_b"].to(self.device).float()
                updated_item["context_b"] = self.spatial_pool(
                    ctx, stacked, anchor_c2ws=c2w_stack, anchor_Ks=K_stack
                ).to(item["context_b"].dtype)

            pts_f, cols_f, norms_f = fuse_multiview_pointclouds(clouds)
            updated_item["_anchor_cloud_cache"] = {
                "key": cache_key,
                "data": (pts_f, cols_f, norms_f, height, width),
                "views": (views_rgbs, views_inv_ds, views_Ks, views_c2ws),
                "z_rgbs": [z.unsqueeze(0).to(self.device, torch.float32) for z in anchor_latents_list],
                "frame_indices": [0] + [51 for _ in sibling_rows],
            }

        proj = self.splat_cached_pointcloud_condition(
            pts_f,
            cols_f,
            norms_f,
            height,
            width,
            tgt_K,
            c2w[target_frame],
            target_inv_depth=target_inv_depth,
            target_normals=target_normals,
            coarse_rgb=coarse_rgb,
            erode_silhouette=erode_silhouette,
        )
        return updated_item, proj

    @torch.no_grad()
    def build_multiview_pointcloud_condition(
        self,
        item: dict[str, Any],
        anchor_frames: list[int],
        target_frame: int,
        *,
        target_inv_depth: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        coarse_rgb: torch.Tensor | None = None,
        erode_silhouette: bool = False,
    ) -> PointCloudProjection:
        """Progressively unproject and accumulate N anchor RGB-D-Normal views `P^{(1:k)}` and splat with normal culling."""

        tensors = item["h3_tensors"]
        K = tensors["camera_K"]
        c2w = tensors["camera_c2w"]
        tgt_K = K[target_frame] if K.ndim == 3 else K
        cache_key = tuple(sorted(int(f) for f in anchor_frames))
        cloud_cache = item.get("_anchor_cloud_cache")
        if isinstance(cloud_cache, dict) and cloud_cache.get("key") == cache_key:
            pts_f, cols_f, norms_f, height, width = cloud_cache["data"]
        else:
            clouds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            anchor_rgbs_c: list[torch.Tensor] = []
            anchor_inv_ds_c: list[torch.Tensor] = []
            anchor_Ks_c: list[torch.Tensor] = []
            anchor_c2ws_c: list[torch.Tensor] = []
            anchor_z_rgbs_c: list[torch.Tensor] = []
            height = width = 0
            from ..models.sparse import load_frame_latents

            for frame in cache_key:
                f_i = int(frame)
                rgb_a, inv_d = self.anchor_rgbd(item, f_i)
                height, width = rgb_a.shape[-2:]
                ref_K = K[f_i] if K.ndim == 3 else K
                pts, cols, norms, _ = unproject_rgbd_with_normals(
                    rgb_a, inv_d, ref_K, c2w[f_i], include_bg_layer=False
                )
                clouds.append((pts, cols, norms))
                anchor_rgbs_c.append(rgb_a)
                anchor_inv_ds_c.append(inv_d)
                anchor_Ks_c.append(ref_K)
                anchor_c2ws_c.append(c2w[f_i])
                if f_i == 0 and "anchor_latents" in tensors:
                    z_a = tensors["anchor_latents"].unsqueeze(0).to(self.device, torch.float32)
                else:
                    z_a = load_frame_latents(item["frames_path"], [f_i]).unsqueeze(0).to(self.device, torch.float32)
                anchor_z_rgbs_c.append(z_a)
            pts_f, cols_f, norms_f = fuse_multiview_pointclouds(clouds)
            item["_anchor_cloud_cache"] = {
                "key": cache_key,
                "data": (pts_f, cols_f, norms_f, height, width),
                "views": (anchor_rgbs_c, anchor_inv_ds_c, anchor_Ks_c, anchor_c2ws_c),
                "z_rgbs": anchor_z_rgbs_c,
                "frame_indices": list(cache_key),
            }
        return self.splat_cached_pointcloud_condition(
            pts_f,
            cols_f,
            norms_f,
            height,
            width,
            tgt_K,
            c2w[target_frame],
            target_inv_depth=target_inv_depth,
            target_normals=target_normals,
            coarse_rgb=coarse_rgb,
            erode_silhouette=erode_silhouette,
        )

    @classmethod
    def load(
        cls,
        p30_config: str,
        p30_checkpoint: str,
        dense_checkpoint: str,
        *,
        device: torch.device,
        load_teacher: bool = True,
        release_only: bool = False,
    ) -> "WorldGeometry":
        from ..config import load_config
        from ..data.store import SampleStore
        from ..models.core import JepaH3Core
        from ..models.h3_extension import JepaSolarH3Transformer
        from ..models.h3_loader import build_bridges
        from ..training import checkpoint as ckpt
        from ..training.trainer import build_predictor

        config = load_config(p30_config)
        dense_cfg = json.loads((Path(dense_checkpoint) / "state.json").read_text())["config"]
        dense = DenseStream.from_h3(
            config.paths.h3_model_root,
            config.paths.stage0p5_checkpoint,
            device=device,
            transformer_cls=JepaSolarH3Transformer,
            rank=dense_cfg["dense_rank"],
            alpha=dense_cfg["dense_alpha"],
            checkpointing=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dense.load_trainable_state(load_file(str(Path(dense_checkpoint) / "dense.safetensors")))
        transformer = dense.transformer
        bridges = build_bridges(config, num_blocks=len(transformer.transformer_blocks), hidden=int(transformer.config.hidden_size))
        bridges = bridges.float().to(device)
        if release_only:
            if Path(p30_checkpoint) != Path(dense_checkpoint):
                raise ValueError("release-only loading cannot mix checkpoints")
            bridges.load_state_dict(torch.load(Path(dense_checkpoint) / "bridges.pt", map_location=device, weights_only=True), strict=True)
        else:
            bridges.load_compatible(ckpt.load_module_weights(p30_checkpoint, "state_bridges", weights="ema"))
        transformer.add_module("state_bridges", bridges)
        predictor, _, _ = build_predictor(config, device)
        if release_only:
            predictor.load_state_dict(torch.load(Path(dense_checkpoint) / "predictor.pt", map_location=device, weights_only=True), strict=True)
        else:
            ckpt.check_predictor_variant(p30_checkpoint, config.jepa.temporal_causal)
            predictor.load_state_dict(ckpt.load_module_weights(p30_checkpoint, "trajectory_predictor", weights="ema"), strict=False)
        store = SampleStore(config.data.store_root or config.paths.store_root)
        env_silence = os.environ.get("H3_SILENCE_PATH")
        silence_file = Path(env_silence) if (env_silence and Path(env_silence).is_file()) else Path(store.silence_path)
        core = JepaH3Core(
            transformer,
            load_file(str(silence_file))["silence_158f"],
            device,
            video_shift=config.h3.video_shift,
            audio_shift=config.h3.audio_shift,
            anchor_time=config.h3.anchor_noise_time,
            xattn_planes=config.bridge.xattn_planes,
        )
        pc_bridge = PointCloudConditionBridge(hidden=int(transformer.config.hidden_size)).to(device)
        for cand_pc in (Path(dense_checkpoint) / "pc_bridge.pt", Path(p30_checkpoint) / "pc_bridge.pt"):
            if cand_pc.is_file():
                pc_bridge.load_state_dict(torch.load(cand_pc, map_location=device, weights_only=True), strict=False)
                break
        teacher = GeometryTeacher(device=device) if load_teacher else None
        inst = cls(config, dense, bridges, predictor, core, teacher, pc_bridge=pc_bridge)
        for cand_gs in (() if release_only else (Path(dense_checkpoint) / "gs_head.pt", Path(p30_checkpoint) / "gs_head.pt")):
            if cand_gs.is_file():
                inst.enable_gs_head().load_state_dict(torch.load(cand_gs, map_location=device, weights_only=True), strict=False)
                break
        return inst

    def item(self, row: dict[str, Any]) -> dict[str, Any]:
        from ..data.dataset import StoreDataset, collate_single

        return collate_single([StoreDataset(self.config, [row], kind="h3")[0]])

    def h3_batch(self, item: dict[str, Any]) -> Any:
        from ..data.dataset import to_h3_batch

        return to_h3_batch(item["sample_id"][0], item["h3_tensors"], item["fps"])

    def _gravity_plane_feats(self, item: dict[str, Any], c2w_override: torch.Tensor | None = None) -> torch.Tensor:
        """Physics Propagation (Puffin-World Eq. 7): propagate absolute gravity + vFoV across the 32 JEPA planes."""
        tensors = item["h3_tensors"]
        c2w = c2w_override if c2w_override is not None else tensors["camera_c2w"]  # (158, 4, 4)
        K = tensors["camera_K"]
        idx = torch.linspace(0, c2w.shape[0] - 1, 32).round().long()
        cams = camera_angles(c2w[idx], K[idx] if K.ndim == 3 else K).to(self.device)  # (32, 3)
        r = torch.deg2rad(cams[:, 0:1])
        p = torch.deg2rad(cams[:, 1:2])
        f = torch.deg2rad(cams[:, 2:3].clamp(5.0, 150.0))
        feats = torch.cat([torch.sin(r), torch.cos(r), torch.sin(p), torch.cos(p), torch.tan(0.5 * f), f / 3.14159265], dim=-1)
        return feats.unsqueeze(0)  # (1, 32, 6)

    def predict(self, item: dict[str, Any], *, streaming: bool = False) -> torch.Tensor:
        """Raw predicted state (1, 32, 576, 1664); keeps the graph when gradients are enabled."""

        g_feats = self._gravity_plane_feats(item)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.predictor(
                item["context_b"].to(self.device).float(),
                item["plane_vectors"].to(self.device),
                item["plucker"].to(self.device),
                item["time_feats"].to(self.device),
                num_planes=None,
                streaming=streaming,
                gravity_feats=g_feats,
            ).float()

    def predict_frozen(self, item: dict[str, Any], freeze_frame: int, *, streaming: bool = False) -> torch.Tensor:
        """Bullet-Time Route A/B State Prediction: lock physical time `tau = t*` across all 32 JEPA planes."""
        from ..geometry.camera import time_features

        fps = float(item["fps"])
        t_star = float(freeze_frame) / max(fps, 1e-3)
        periods = tuple(float(p) for p in self.config.jepa.time_periods)
        t_locked = torch.from_numpy(
            time_features(np.full(32, t_star, dtype=np.float64), periods).astype(np.float32)
        ).unsqueeze(0).to(self.device)

        p_vecs = item["plane_vectors"].clone().to(self.device)
        p_vecs[:, :, 28] = 0.0
        p_vecs[:, :, 29] = t_star

        g_feats = self._gravity_plane_feats(item)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.predictor(
                item["context_b"].to(self.device).float(),
                p_vecs,
                item["plucker"].to(self.device),
                t_locked,
                num_planes=None,
                streaming=streaming,
                gravity_feats=g_feats,
            ).float()
        p_star = min(31, max(0, int(round(float(freeze_frame) / 157.0 * 31.0))))
        base_plane = pred[:, p_star : p_star + 1].expand_as(pred)
        return 0.75 * base_plane + 0.25 * pred

    def predict_orbit(self, item: dict[str, Any], *, streaming: bool = False) -> torch.Tensor:
        """Bullet-time state for a frozen moment: every plane at the anchor's instant, each at its own camera.

        Unlike ``predict_frozen`` the planes are not pinned to one plane's state, so a slot far around the
        orbit reads the state predicted for its own camera instead of the anchor view's.
        """
        from ..geometry.camera import time_features

        periods = tuple(float(p) for p in self.config.jepa.time_periods)
        n_planes = int(item["plane_vectors"].shape[1])
        t_zero = torch.from_numpy(time_features(np.zeros(n_planes, dtype=np.float64), periods).astype(np.float32)).unsqueeze(0).to(self.device)
        p_vecs = item["plane_vectors"].clone().to(self.device)
        p_vecs[:, :, 28] = 0.0
        p_vecs[:, :, 29] = 0.0
        g_feats = self._gravity_plane_feats(item)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.predictor(
                item["context_b"].to(self.device).float(),
                p_vecs,
                item["plucker"].to(self.device),
                t_zero,
                num_planes=None,
                streaming=streaming,
                gravity_feats=g_feats,
            ).float()

    def packet(self, item: dict[str, Any], raw: torch.Tensor) -> Any:
        from ..models.state import predicted_packet

        return predicted_packet(raw, item["teacher_valid"].to(self.device), item["jepa_times"].to(self.device))

    def query(self, item: dict[str, Any], frame: int) -> Any:
        from ..models.sparse import make_sparse_query, render_query

        descriptor = (float(item["fps"]), tuple(self.config.jepa.time_periods)) if self.bridges.descriptor_dim else None
        return make_sparse_query(
            item["h3_tensors"], render_query(frame, self.config.render.rope_start), with_targets=True,
            frames_path=item["frames_path"], descriptor=descriptor,
        )

    def reanchor_item_at_frame(self, item: dict[str, Any], anchor_frame: int) -> tuple[dict[str, Any], Any]:
        """Re-anchor an item's H3 batch and JEPA camera/context features relative to `camera_c2w[anchor_frame]`."""
        from ..geometry.camera import camera_features
        from ..geometry.time_grid import build_timeline
        from ..models.sparse import _invert_se3, load_frame_latents

        if anchor_frame == 0:
            return item, self.h3_batch(item)
        new_item = dict(item)
        new_tensors = dict(item["h3_tensors"])
        z_anchor = load_frame_latents(item["frames_path"], [int(anchor_frame)])  # (24, 1, 48, 84)
        new_tensors["anchor_latents"] = z_anchor.to(item["h3_tensors"]["anchor_latents"].dtype)

        c2w = item["h3_tensors"]["camera_c2w"].clone().float()
        ref_w2c = _invert_se3(c2w[anchor_frame : anchor_frame + 1])[0]
        rel_c2w = torch.matmul(ref_w2c.unsqueeze(0), c2w)
        rel_c2w[: anchor_frame + 1] = torch.eye(4, dtype=torch.float32)
        t_norm = torch.linalg.vector_norm(rel_c2w[:, :3, 3], dim=-1, keepdim=True)
        scale = torch.clamp(18.0 / t_norm.clamp(min=1e-6), max=1.0)
        rel_c2w[:, :3, 3] = rel_c2w[:, :3, 3] * scale
        new_tensors["camera_c2w"] = rel_c2w
        new_item["h3_tensors"] = new_tensors

        periods = tuple(float(p) for p in self.config.jepa.time_periods)
        timeline = build_timeline(float(item["fps"]), xattn_planes=self.config.bridge.xattn_planes)
        feats = camera_features(
            rel_c2w.double().numpy(),
            new_tensors["camera_K"].double().numpy(),
            timeline.jepa_plane_frames,
            timeline.jepa_times,
            periods,
        )
        new_item["plane_vectors"] = torch.from_numpy(feats.plane_vectors).unsqueeze(0)
        new_item["plucker"] = torch.from_numpy(feats.plucker).unsqueeze(0)
        new_item["time_feats"] = torch.from_numpy(feats.time_features).unsqueeze(0)

        if "teacher" in item and item["teacher"] is not None:
            p_star = min(31, max(0, int(round(float(anchor_frame) / 157.0 * 31.0))))
            t_plane = item["teacher"][:, p_star : p_star + 1]  # (1, 1, 576, 1664)
            ctx = item["context_b"]
            if ctx.shape[-2:] == t_plane.shape[-2:]:
                new_item["context_b"] = t_plane.expand_as(ctx).clone().to(ctx.dtype)

        return new_item, self.h3_batch(new_item)

    def query_bullet_time(
        self,
        item: dict[str, Any],
        freeze_frame: int,
        target_frame: int | Sequence[int],
        *,
        freeze_time: bool = True,
        rope_frozen_frame: float | None = 1.0,
        pc_projection: PointCloudProjection | None = None,
        with_targets: bool = True,
    ) -> Any:
        """Construct a `SparseQuery` for camera pose at `target_frame` relative to `freeze_frame`.

        ``rope_frozen_frame=None`` keeps the slot at its native RoPE time, so the DiT sees the camera path
        unfold over time like an ordinary camera move while the frozen state holds the scene still.
        A sequence of target frames gives one slot per frame, generated jointly.
        """
        from ..geometry.camera import time_features
        from ..models.sparse import frame_query, make_sparse_query

        targets = [int(f) for f in target_frame] if isinstance(target_frame, (list, tuple)) else [int(target_frame)]
        dt_frames = max(1, targets[0] - int(freeze_frame))
        if freeze_time and rope_frozen_frame is None:
            slots = frame_query(targets)
        elif freeze_time:
            slots = frame_query(targets).with_rope_start(float(rope_frozen_frame))
        else:
            slots = frame_query(targets).with_rope_start(float(dt_frames))

        descriptor = (float(item["fps"]), tuple(self.config.jepa.time_periods)) if self.bridges.descriptor_dim else None
        q = make_sparse_query(
            item["h3_tensors"],
            slots,
            with_targets=with_targets,
            frames_path=item["frames_path"],
            descriptor=descriptor,
        )
        if freeze_time and q.descriptors is not None:
            periods = tuple(float(p) for p in self.config.jepa.time_periods)
            t_dim = 1 + 2 * len(periods)
            t_zero = torch.from_numpy(time_features(np.asarray([0.0], dtype=np.float64), periods).astype(np.float32))
            desc = q.descriptors.clone()
            desc[:, :t_dim] = t_zero
            desc[:, -1] = 0.0
            q = dataclasses.replace(q, descriptors=desc)
        if pc_projection is not None:
            object.__setattr__(q, "pc_projection", pc_projection)
        return q

    def query_bullet_time_native(
        self,
        item: dict[str, Any],
        native_latents: Sequence[int],
        *,
        with_targets: bool = True,
    ) -> Any:
        """Construct a `SparseQuery` over H3's native 3D-VAE tubelet latents (`0..46`) with frozen physical time."""
        from ..geometry.camera import time_features
        from ..models.sparse import latent_query, make_sparse_query

        slots = latent_query([int(n) for n in native_latents])
        descriptor = (float(item["fps"]), tuple(self.config.jepa.time_periods)) if self.bridges.descriptor_dim else None
        q = make_sparse_query(
            item["h3_tensors"],
            slots,
            with_targets=with_targets,
            frames_path=item["frames_path"],
            descriptor=descriptor,
        )
        if q.descriptors is not None:
            periods = tuple(float(p) for p in self.config.jepa.time_periods)
            t_dim = 1 + 2 * len(periods)
            t_zero = torch.from_numpy(time_features(np.asarray([0.0], dtype=np.float64), periods).astype(np.float32))
            desc = q.descriptors.clone()
            desc[:, :t_dim] = t_zero
            desc[:, -1] = 0.0
            q = dataclasses.replace(q, descriptors=desc)
        return q

    @torch.no_grad()
    def decode_native_full(self, latents: torch.Tensor) -> torch.Tensor:
        """Official VisualVAE decode of `(1, 24, 5*C, h, w)` native latents (chunk boundaries cross-faded like H3) -> `(17*C, 3, H, W)`."""
        vae, device = self.dense.vae, self.device
        n_frames = 17 * (int(latents.shape[2]) // 5)
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        z = latents.to(device=device, dtype=torch.float32) * std + mean
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            clip = vae._decode(z)
        if int(clip.shape[2]) < n_frames:
            return self.decode_native_chunks(latents)
        clip = clip[:, :, :n_frames].float()
        pm = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
        ps = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
        return (clip * ps + pm).clamp(0, 1)[0].permute(1, 0, 2, 3)

    @torch.no_grad()
    def decode_native_chunks(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode `(1, 24, 5*C, h, w)` native 3D-VAE latents chunk-by-chunk into `(17*C, 3, H, W)` in [0, 1]."""
        from ..models.sparse import decode_slot_latents

        n_lat = int(latents.shape[2])
        clips = []
        for s in range(0, n_lat, 5):
            chunk_lat = latents[:, :, s : min(n_lat, s + 5)].to(self.device, torch.float32)
            dec = decode_slot_latents(self.dense.vae, chunk_lat, device=self.device)  # (1, 3, F_c, H, W)
            clips.append(dec[0].permute(1, 0, 2, 3))
        return torch.cat(clips, dim=0)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """(1, 24, 1, h, w) slot latent -> (1, 3, 16h, 16w) image, as the world model decodes observations."""

        from ..models.sparse import decode_slot_latents

        return decode_slot_latents(self.dense.vae, latent, device=self.device)[:, :, 0]

    @torch.no_grad()
    def observation(self, item: dict[str, Any], frame: int) -> Observation:
        query = self.query(item, frame)
        rgb = self.decode(query.targets.unsqueeze(0).to(self.device, torch.float32))
        tensors = item["h3_tensors"]
        K = tensors["camera_K"]
        camera = camera_angles(tensors["camera_c2w"][frame : frame + 1], K[frame] if K.ndim == 3 else K).to(self.device)
        depth, surface = self.teacher.depth(rgb)
        normals = normals_from_depth(depth, camera[:, 2])
        height, width = rgb.shape[-2:]
        images = torch.stack((camera_map(camera, height, width), depth_image(depth, surface), normal_image(normals, surface)), dim=1)
        latents = self.dense.encode(images.flatten(0, 1), seed=None)
        return Observation(query, rgb, images, patchify(latents).unsqueeze(0), camera, surface, normals)

    @torch.no_grad()
    def build_pointcloud_condition(
        self,
        ref_rgb: torch.Tensor,
        ref_inv_depth: torch.Tensor,
        ref_K: torch.Tensor,
        ref_c2w: torch.Tensor,
        target_K: torch.Tensor,
        target_c2w: torch.Tensor,
        *,
        target_inv_depth: torch.Tensor | None = None,
        target_normals: torch.Tensor | None = None,
        coarse_rgb: torch.Tensor | None = None,
        erode_silhouette: bool = False,
    ) -> tuple[PointCloudProjection, torch.Tensor, torch.Tensor]:
        """Unproject `ref_rgb` at `t*` into 3D point cloud `P_{t*}` with normals, splat into `target_c2w`, and encode latent."""
        height, width = ref_rgb.shape[-2:]
        pts_w, cols, norms_w, _ = unproject_rgbd_with_normals(
            ref_rgb, ref_inv_depth, ref_K, ref_c2w, include_bg_layer=False
        )
        proj = self.splat_cached_pointcloud_condition(
            pts_w,
            cols,
            norms_w,
            height,
            width,
            target_K,
            target_c2w,
            target_inv_depth=target_inv_depth,
            target_normals=target_normals,
            coarse_rgb=coarse_rgb,
            erode_silhouette=erode_silhouette,
        )
        return proj, pts_w, cols

    @torch.no_grad()
    def couple_pointcloud_with_geometry_branch(
        self,
        h3_batch: Any,
        query: Any,
        packet: Any,
        pc_proj: PointCloudProjection,
        *,
        world_seed: int = 42,
        coarse_steps: int = 10,
        video_shift: float | None = None,
        map_shift: float = 3.0,
    ) -> PointCloudProjection:
        """Couple Route-B PointCloudProjection with W3 Geometry Branch (`DenseGeometryHead`) and Coarse Route-A RGB in holes."""
        v_shift = self.core.video_shift if video_shift is None else float(video_shift)
        z_coarse = self.core.sample_sparse(
            h3_batch,
            query,
            world_seed=world_seed,
            num_inference_steps=coarse_steps,
            state=packet,
            video_shift=v_shift,
        )
        coarse_rgb = self.decode(z_coarse)
        maps = self.readout(
            h3_batch,
            query,
            packet,
            z_coarse[:, :, :1],
            steps=coarse_steps,
            shift=map_shift,
            seed=world_seed,
        )
        pred_depth_img = self.dense.decode(maps[1:2])
        pred_normal_img = self.dense.decode(maps[2:3])
        pred_inv_d = image_depth(pred_depth_img)
        pred_norms = image_normals(pred_normal_img)

        raw_proj = dataclasses.replace(
            pc_proj,
            warped_rgb=pc_proj.warped_rgb * pc_proj.visibility_mask,
        )
        return complete_pointcloud_geometry_and_rgb(
            raw_proj,
            target_inv_depth=pred_inv_d,
            target_normals=pred_norms,
            coarse_rgb=coarse_rgb,
            encode_fn=lambda rgb: self.dense.encode(rgb, seed=None).float(),
            erode_silhouette=False,
        )

    @torch.no_grad()
    def sample_bullet_time_route_b(
        self,
        h3_batch: Any,
        query: Any,
        packet: Any,
        pc_proj: SlotProjections,
        *,
        world_seed: int = 42,
        num_inference_steps: int = 20,
        video_shift: float | None = None,
        max_blend: float = 0.25,
        couple_geometry_branch: bool = True,
        coarse_steps: int = 10,
        known: dict[int, torch.Tensor] | None = None,
        known_clean: bool = False,
        context_time: float = 0.90,
        tail_joint_steps: int = 3,
    ) -> torch.Tensor:
        """Render the query slots using Bullet-Time Route B (`PointCloudConditionBridge` + W3 Geometry Coupling + Visibility-Guided Flow).

        ``pc_proj`` is one projection, or one per slot for a multi-frame query. ``known`` maps slot index -> clean
        latent (1, 24, 1, h, w) of frames already generated (the overlap with the previous chunk). With
        ``known_clean`` they are clean context frames read at the condition timestep like the anchor; otherwise
        they are re-noised to the current level at every step (replacement).
        """
        from ..contracts import H3_LATENT_CHANNELS, H3_LATENT_H, H3_LATENT_W
        from ..models.sparse import world_seed_for
        from spatialworld_r1_wm.backends.minimax_h3.flow import make_shifted_schedule
        from spatialworld_r1_wm.backends.minimax_h3.layout import patchify_video, unpatchify_video

        known = known or {}
        if (
            couple_geometry_branch
            and isinstance(pc_proj, PointCloudProjection)
            and not getattr(pc_proj, "geometry_completed", False)
            and float((pc_proj.visibility_mask < 0.5).float().mean().item()) > 0.005
        ):
            pc_proj = self.couple_pointcloud_with_geometry_branch(
                h3_batch,
                query,
                packet,
                pc_proj,
                world_seed=world_seed,
                coarse_steps=min(coarse_steps, num_inference_steps),
                video_shift=video_shift,
            )

        core = self.core
        inputs = core._sparse_inputs(h3_batch, query)
        anchor, prompt = inputs["anchor"], inputs["prompt"]
        audio_clean = core.audio_rows()
        anchor_noise = core._normal(tuple(anchor.shape), world_seed_for(world_seed, "anchor"))
        audio_noise = core._normal(tuple(audio_clean.shape), world_seed_for(world_seed, "audio"))
        shared_slot_seed = world_seed_for(world_seed, "bt_shared_slot")
        current = torch.cat(
            [
                core._normal((1, H3_LATENT_CHANNELS, 1, H3_LATENT_H, H3_LATENT_W), shared_slot_seed + i)
                for i in range(len(query.slots.frames))
            ],
            dim=2,
        )
        anchor_rows = patchify_video(core.anchor_time * anchor + (1.0 - core.anchor_time) * anchor_noise)
        v_shift = core.video_shift if video_shift is None else float(video_shift)
        video_schedule = make_shifted_schedule(num_inference_steps, shift=v_shift)
        audio_schedule = make_shifted_schedule(num_inference_steps, shift=core.audio_shift)
        latents = int(inputs["latents"])
        time_map = core._time_map(inputs, packet)
        start_noise = current.clone()
        context = sorted(known) if known_clean else []
        context_rows = self._context_rows(inputs["layout"], int(current.shape[2]), context)
        t_ctx = float(max(0.5, min(core.anchor_time, context_time)))
        tube = tubelet_slots(query)

        for index, (video_time, audio_time) in enumerate(
            zip(video_schedule.timesteps, audio_schedule.timesteps, strict=True)
        ):
            video_t = torch.tensor(float(video_time), device=self.device)
            audio_t = torch.tensor(float(audio_time), device=self.device)
            audio_rows = audio_t * audio_clean + (1.0 - audio_t) * audio_noise
            sigma = float(video_schedule.sigmas[index])
            in_tail = tail_joint_steps > 0 and index >= max(1, num_inference_steps - tail_joint_steps)
            if not in_tail:
                for i, clean in known.items():
                    level = (1.0 - max(t_ctx, float(video_time))) if known_clean else sigma
                    current[:, :, i : i + 1] = level * start_noise[:, :, i : i + 1] + (1.0 - level) * clean.to(current)
            active_ctx = [] if in_tail else context
            active_rows = None if in_tail else context_rows
            active_time = max(t_ctx, float(video_time)) if active_rows is not None else None
            video_rows = self._pc_rows(torch.cat((anchor_rows, patchify_video(current)), dim=1), pc_proj, video_t, skip=active_ctx, tubelet=tube)
            residual = self._pc_hidden_residual(pc_proj, video_t, skip=active_ctx)
            with generation_route(), bullet_time_route(self.gen_lora is not None), self._slot_hidden_residual(residual):
                rows, _ = core._state_forward(
                    video_rows=video_rows,
                    audio_rows=audio_rows,
                    prompt=prompt,
                    layout=inputs["layout"],
                    video_t=video_t,
                    audio_t=audio_t,
                    viewmats=inputs["viewmats"],
                    K=inputs["K"],
                    frame_ids=inputs["frame_ids"],
                    state=packet,
                    time_map=time_map,
                    descriptors=inputs["descriptors"],
                    known_rows=active_rows,
                    known_time=active_time,
                )
            velocity = unpatchify_video(rows, latents, H3_LATENT_H, H3_LATENT_W, channels=H3_LATENT_CHANNELS).float()
            sigma_next = float(video_schedule.sigmas[index + 1])
            denoised = self._pc_guidance(current + sigma * velocity, pc_proj, index, num_inference_steps, max_blend, skip=active_ctx, tubelet=tube)
            ratio = sigma_next / sigma
            current = ratio * current + (1.0 - ratio) * denoised
        if tail_joint_steps <= 0:
            for i, clean in known.items():
                current[:, :, i : i + 1] = clean.to(current)
        return current.contiguous()

    def losses(
        self,
        h3_batch: Any,
        observation: Observation,
        packet: Any,
        *,
        generator: torch.Generator,
        map_shift: float,
        pc_proj: SlotProjections = None,
        loss_mask: torch.Tensor | None = None,
        with_maps: bool = True,
        bullet_time: bool = False,
        backward_scale: float | None = None,
        context_slots: Sequence[int] = (),
        context_min_time: float = ANCHOR,
        temporal_weight: float = 0.0,
        self_context: bool = False,
        context_override: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Flow losses of one observation: the slot's RGB (P30's objective) and its maps, from one shared forward.

        ``loss_mask`` (S, 1, h, w) at latent resolution restricts the RGB loss to the cells it marks (frozen-time
        supervision from dynamic clips: only the static part of the real target frame is a valid target).
        ``bullet_time`` opens the generation LoRA for this forward.
        A query with S > 1 slots is denoised jointly; ``pc_proj`` then holds one projection per slot, and the maps
        loss (which reads the first slot's camera) must be off.
        ``context_slots`` are given clean, at the condition timestep like the anchor (frames the sampler already has),
        and carry no loss: the other slots learn to continue them.
        ``self_context`` (SpatialWorld-R1 Stage-2 style, without the full rollout) replaces the context latents with the model's
        own one-step x0 estimate from a no-grad forward at a random noise level, so the slots learn to continue
        imperfect generated context (what the chunked sampler hands over) rather than ground truth only.
        ``backward_scale`` (RGB-only queries) backpropagates ``rgb * backward_scale`` here; the returned "rgb" is detached.
        """
        if backward_scale is not None and with_maps:
            raise ValueError("backward_scale covers the RGB loss only; pass with_maps=False")

        core, dense, device = self.core, self.dense, self.device
        query = observation.query
        inputs = core._sparse_inputs(h3_batch, query)
        layout = inputs["layout"]
        clean = query.targets.unsqueeze(0).to(device, torch.float32)
        anchor, audio_clean = inputs["anchor"], core.audio_rows()

        def noise(shape: torch.Size) -> torch.Tensor:
            return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

        anchor_noise, audio_noise, video_noise = noise(anchor.shape), noise(audio_clean.shape), noise(clean.shape)
        audio_t = core.shifted_timestep(generator, shift=core.audio_shift, device=device)
        video_t = core.shifted_timestep(generator, shift=core.video_shift, device=device)
        n_slots = int(clean.shape[2])
        context = sorted({int(i) for i in context_slots})
        known_time = None
        projs = slot_projections(pc_proj)
        if projs and len(projs) != n_slots:
            raise ValueError(f"{len(projs)} point-cloud projections for {n_slots} slots")
        tube = tubelet_slots(query)
        if context and context_override is not None:
            # self-forcing: the context slots hold the model's own multi-step rollout instead of ground truth
            clean = clean.clone()
            clean[:, :, context] = context_override.to(device=device, dtype=clean.dtype)
        elif context and self_context:
            clean = self._self_context(
                h3_batch, inputs, packet, clean, context, projs, tube, anchor, audio_clean, generator, bullet_time
            )
        if context:
            t_slot = torch.full((1, 1, n_slots, 1, 1), float(video_t), device=device)
            lo_t = float(min(ANCHOR, max(0.50, context_min_time)))
            if lo_t < ANCHOR - 1e-4:
                u_ctx = torch.rand((len(context),), generator=generator, device=device, dtype=torch.float32)
                ctx_t = lo_t + (ANCHOR - lo_t) * u_ctx
            else:
                ctx_t = torch.full((len(context),), ANCHOR, device=device, dtype=torch.float32)
            t_slot[0, 0, context, 0, 0] = ctx_t
            slots_in = t_slot * clean + (1.0 - t_slot) * video_noise
            rows_per_slot = int(clean.shape[-2] // 2) * int(clean.shape[-1] // 2)
            known_time = ctx_t.repeat_interleave(rows_per_slot)
        else:
            slots_in = video_t * clean + (1.0 - video_t) * video_noise
        video_rows = torch.cat((patchify(ANCHOR * anchor + (1.0 - ANCHOR) * anchor_noise), patchify(slots_in)), dim=1)
        if with_maps and n_slots > 1:
            raise ValueError("the maps loss reads one slot; multi-frame queries need with_maps=False")
        video_rows = self._pc_rows(video_rows, projs, video_t, skip=context, tubelet=tube)
        residual = self._pc_hidden_residual(projs, video_t, skip=context)
        cache: list[Any] = [None] * len(dense.transformer.transformer_blocks)
        lora_on = bool(bullet_time and self.gen_lora is not None)
        from .pointcloud_bridge import _expand_spatial_mask_to_rows, _patchify_scalar_map

        # The RGB loss (and its backward, when ``backward_scale`` is given) stays inside the routing contexts: under
        # gradient checkpointing the blocks are re-run during backward and must see the same LoRA / residual routing.
        capture = _streaming("capture", cache) if backward_scale is None else contextlib.nullcontext()
        with generation_route(), capture, bullet_time_route(lora_on), self._slot_hidden_residual(residual):
            prediction, _ = core._state_forward(
                video_rows=video_rows,
                audio_rows=audio_t * audio_clean + (1.0 - audio_t) * audio_noise,
                prompt=inputs["prompt"],
                layout=layout,
                video_t=video_t,
                audio_t=audio_t,
                viewmats=inputs["viewmats"],
                K=inputs["K"],
                frame_ids=inputs["frame_ids"],
                state=packet,
                time_map=core._time_map(inputs, packet),
                descriptors=inputs["descriptors"],
                known_rows=self._context_rows(layout, n_slots, context),
                known_time=known_time,
            )
            target_vel = patchify(clean - video_noise).float()
            pred_vel = prediction.float()
            lh, lw = clean.shape[-2:]
            mask_rows = None
            if loss_mask is not None:
                mask_rows = _patchify_scalar_map(loss_mask.to(device=device, dtype=torch.float32), lh, lw).reshape(1, -1, 4)
            raw = (pred_vel - target_vel).pow(2)
            err = raw
            w_spatial = None
            if projs:
                w_rows = torch.cat([_patchify_scalar_map(pc_loss_weight(p, device), lh, lw) for p in projs], dim=1)
                if mask_rows is not None:
                    w_rows = w_rows * mask_rows
                w_spatial = _expand_spatial_mask_to_rows(w_rows, pred_vel.shape[-1], latent_channels=int(clean.shape[1]))
                w_spatial = w_spatial / w_spatial.mean().clamp(min=1e-5)
                err = err * w_spatial
                rgb = err.mean()
            elif mask_rows is not None:
                w_spatial = _expand_spatial_mask_to_rows(mask_rows, pred_vel.shape[-1], latent_channels=int(clean.shape[1]))
                err = err * w_spatial
                rgb = err.sum() / (w_spatial.sum() * 1.0).clamp(min=1.0)
            else:
                rgb = err.mean()
            if context:
                keep = torch.ones(n_slots, device=device)
                keep[context] = 0.0
                w_eff = (w_spatial if w_spatial is not None else torch.ones_like(raw)) * keep.repeat_interleave(raw.shape[1] // n_slots)[None, :, None]
                rgb = (raw * w_eff).sum() / w_eff.sum().clamp(min=1.0)
            temp_loss = torch.zeros((), device=device)
            if temporal_weight > 0.0 and n_slots > 1:
                slot_frames = query.slots.frames
                ctx_set = set(context)
                pairs = [
                    s for s in range(n_slots - 1)
                    if 1 <= abs(int(slot_frames[s + 1]) - int(slot_frames[s])) <= 4 and (s not in ctx_set or (s + 1) not in ctx_set)
                ]
                if pairs:
                    dv = (pred_vel - target_vel).reshape(1, n_slots, -1, pred_vel.shape[-1])
                    if context:
                        keep_s = torch.ones((1, n_slots, 1, 1), device=device)
                        keep_s[:, context] = 0.0
                        dv = dv * keep_s
                    td = torch.stack([(dv[:, s + 1] - dv[:, s]).pow(2) for s in pairs], dim=1)
                    if mask_rows is not None:
                        ms = _expand_spatial_mask_to_rows(mask_rows, pred_vel.shape[-1], latent_channels=int(clean.shape[1])).reshape(1, n_slots, -1, pred_vel.shape[-1])
                        mp = torch.stack([ms[:, s] * ms[:, s + 1] for s in pairs], dim=1)
                        temp_loss = (td * mp).sum() / mp.sum().clamp(min=1.0)
                    else:
                        temp_loss = td.mean()
            total_rgb = rgb + float(temporal_weight) * temp_loss
            if backward_scale is not None:
                (total_rgb * backward_scale).backward()
                rgb = rgb.detach()
            else:
                rgb = total_rgb
        flat = err.detach().reshape(n_slots, -1)
        denom = w_spatial.detach().reshape(n_slots, -1).sum(-1).clamp(min=1.0) if w_spatial is not None else flat.shape[1]
        rgb_slots = [None if i in context else v for i, v in enumerate((flat.sum(-1) / denom).tolist())]
        if not with_maps:
            return {"rgb": rgb, "temp": float(temp_loss.detach()), "rgb_slots": rgb_slots, "maps": torch.zeros(len(MAPS), device=device), "video_t": float(video_t), "map_t": 0.0}
        target_rows = torch.from_numpy(layout.source.target_video_indices).to(device)
        map_t = 1.0 - float(shifted_sigma(float(torch.rand((), generator=generator, device=device)), map_shift))
        context = Context(cache, layout.position_ids.index_select(0, target_rows), inputs["viewmats"][:, 1:2], inputs["K"][:, 1:2], map_t)
        per_map = dense.loss(context, dense.map_ids(MAPS), observation.rows, noise(observation.rows.shape), per_map=True)
        return {"rgb": rgb, "temp": float(temp_loss.detach()), "rgb_slots": rgb_slots, "maps": per_map, "video_t": float(video_t), "map_t": map_t}

    @torch.no_grad()
    def readout(self, h3_batch: Any, query: Any, packet: Any, slot: torch.Tensor, *, steps: int, shift: float, seed: int) -> torch.Tensor:
        """Maps (M, 24, 1, h, w) of the observation whose clean latent ``slot`` (1, 24, 1, h, w) fills the query slot."""

        core, dense, device = self.core, self.dense, self.device
        inputs = core._sparse_inputs(h3_batch, query)
        layout = inputs["layout"]
        generator = torch.Generator(device=device).manual_seed(int(seed))

        def nearly_clean(x: torch.Tensor) -> torch.Tensor:
            return ANCHOR * x + (1.0 - ANCHOR) * torch.randn(x.shape, generator=generator, device=device)

        video_rows = torch.cat((patchify(nearly_clean(inputs["anchor"])), patchify(nearly_clean(slot.to(device).float()))), dim=1)
        audio_rows = nearly_clean(core.audio_rows())
        target_rows = torch.from_numpy(layout.source.target_video_indices).to(device)
        positions = layout.position_ids.index_select(0, target_rows)
        time_map = core._time_map(inputs, packet)
        inverse = torch.ones(layout.position_ids.shape[0], dtype=torch.long, device=device)
        inverse[layout.text_indices] = 0
        ids = dense.map_ids(MAPS)
        x = torch.randn((1, len(ids), int(target_rows.numel()), video_rows.shape[-1]), generator=generator, device=device)
        sigmas = [float(shifted_sigma(1.0 - k / steps, shift)) for k in range(steps + 1)]
        for k in range(steps):
            sigma, following = sigmas[k], sigmas[k + 1]
            timestep = 1.0 - sigma
            cache: list[Any] = [None] * len(dense.transformer.transformer_blocks)
            with generation_route(), _streaming("capture", cache):
                dense.transformer(
                    hidden_states=video_rows,
                    audio_hidden_states=audio_rows,
                    encoder_hidden_states=inputs["prompt"],
                    timestep=torch.tensor([timestep, ANCHOR], device=device),
                    timestep_indices=inverse,
                    token_tags=layout.token_tags,
                    position_ids=layout.position_ids,
                    video_indices=layout.video_indices,
                    audio_indices=layout.audio_indices,
                    text_indices=layout.text_indices,
                    attention_mask=None,
                    fused_prope=True,
                    prope_token_indices=layout.camera_video_indices,
                    prope_frame_ids=inputs["frame_ids"],
                    cam_viewmats=inputs["viewmats"],
                    cam_K=inputs["K"],
                    stage0p5_sequence_parallel=False,
                    return_dict=False,
                    state_packet=packet,
                    bridge_timestep=torch.tensor(ANCHOR, device=device),
                    target_video_indices=target_rows,
                    bridge_time_map=time_map,
                    bridge_descriptors=inputs["descriptors"],
                )
            context = Context(cache, positions, inputs["viewmats"][:, 1:2], inputs["K"][:, 1:2], timestep)
            x0 = x + sigma * dense.velocity(context, ids, x).float()
            x = (following / sigma) * x + (1.0 - following / sigma) * x0
            del cache, context
        latent_h, latent_w = slot.shape[-2:]
        return torch.stack([unpatchify(x[:, m], latent_h, latent_w)[0] for m in range(len(ids))])
