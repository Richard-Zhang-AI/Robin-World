"""Depth and surface-normal targets of the generator's geometry maps, from Depth Anything 3 (DA3-LARGE).

The same DA3 can also be one of the understanding view's geometric encoders (:meth:`GeometryTeacher.tokens`, with
routed experts that only act on the understanding path, so the targets below never change).

DA3 predicts per-image depth up to scale.  ``depth`` maps are inverse depth normalised per image between its 2nd and
98th percentiles (affine-invariant disparity, grey).  ``normal`` maps are computed from that depth and the image's true
focal length, so they agree with its camera field; they use the OpenGL convention (x right, y up, z towards the viewer).
Both are centred like the camera field (0.5 +- FIELD_RANGE).  Where DA3 has no confidence (its floor, e.g. sky) there is
no surface: disparity 0 and a zero normal (grey).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maps import FIELD_RANGE

DA3_SRC = str(Path(__file__).resolve().parents[2])
DA3_ROOT = os.environ.get("SPATIALWORLD_R1_DA3_ROOT", "")
DA3_RESOLUTION = 504
DA3_PATCH = 14
DA3_CONFIDENCE_FLOOR = 1.02  # DA3's confidence is >= 1; it sits at 1 where there is no surface
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


class GeometryTeacher(nn.Module):
    """DA3-LARGE monocular depth, run the way its input processor prepares images (longest side 504, multiple of 14)."""

    geometry_name = "da3"

    def __init__(self, root: str | Path = DA3_ROOT, *, device: torch.device | str, src: str | None = None,
                 state: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        source = src or os.environ.get("DA3_SRC", DA3_SRC)
        if source not in sys.path:
            sys.path.insert(0, source)
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from safetensors.torch import load_file

        net = create_object(load_config(MODEL_REGISTRY["da3-large"]))
        if state is None:
            raw = load_file(str(Path(root) / "model.safetensors"))
            missing, unexpected = net.load_state_dict(
                {key.removeprefix("model."): value for key, value in raw.items()}, strict=False
            )
            if unexpected or any("_aux" not in key for key in missing):
                raise RuntimeError(f"Depth checkpoint mismatch: missing={missing[:6]} unexpected={unexpected[:6]}")
        else:
            net.load_state_dict(state, strict=True)
        self.net = net.eval().requires_grad_(False).to(device)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.net.backbone.pretrained.blocks

    @property
    def width(self) -> int:
        """Channels of :meth:`tokens` (DA3 concatenates its local- and global-attention features)."""

        vit = self.net.backbone.pretrained
        return vit.embed_dim * (2 if vit.cat_token else 1)

    def linears(self) -> list[tuple[str, nn.Linear]]:
        out = []
        for index, block in enumerate(self.blocks):
            out += [(f"{index}_attn_qkv", block.attn.qkv), (f"{index}_attn_proj", block.attn.proj)]
            out += [(f"{index}_mlp_fc1", block.mlp.fc1), (f"{index}_mlp_fc2", block.mlp.fc2)]
        return out

    def tokens(self, images: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """(B, 3, H, W) images in [0, 1] -> (B, gh, gw, C) last-layer patch features on a gh x gw grid of 14 px patches.

        Unlike :meth:`depth` this keeps the graph, so routed experts on :meth:`linears` can train through it.
        """

        rows, cols = grid
        x = F.interpolate(images.float(), size=(rows * DA3_PATCH, cols * DA3_PATCH), mode="bilinear", antialias=True, align_corners=False)
        mean = torch.tensor(PIXEL_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(PIXEL_STD, device=x.device).view(1, 3, 1, 1)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            feats, _ = self.net.backbone(((x - mean) / std)[:, None], cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
        last = feats[-1][0]
        return last.reshape(images.shape[0], rows, cols, last.shape[-1])

    @torch.no_grad()
    def depth(self, images: torch.Tensor, chunk: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, H, W) images in [0, 1] -> (B, H, W) depth up to scale and (B, H, W) surface mask."""

        if images.shape[0] > chunk:
            parts = [self.depth(part, chunk) for part in images.split(chunk)]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        batch, _, height, width = images.shape
        scale = DA3_RESOLUTION / max(height, width)
        size = (max(DA3_PATCH, round(height * scale / DA3_PATCH) * DA3_PATCH), max(DA3_PATCH, round(width * scale / DA3_PATCH) * DA3_PATCH))
        x = F.interpolate(images.float(), size=size, mode="bilinear", antialias=True, align_corners=False)
        mean = torch.tensor(PIXEL_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(PIXEL_STD, device=x.device).view(1, 3, 1, 1)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            out = self.net(((x - mean) / std)[:, None])
        depth = out["depth"].float().reshape(batch, 1, *size)
        confidence = out["depth_conf"].float().reshape(batch, 1, *size)
        depth = F.interpolate(depth, size=(height, width), mode="bilinear", align_corners=False)[:, 0].clamp_min(1e-6)
        surface = F.interpolate(confidence, size=(height, width), mode="nearest")[:, 0] > DA3_CONFIDENCE_FLOOR
        return depth, surface


def depth_image(depth: torch.Tensor, surface: torch.Tensor, *,
                low: torch.Tensor | float | None = None, high: torch.Tensor | float | None = None) -> torch.Tensor:
    """(B, 3, H, W) grey inverse-depth image over surface pixels; optional clip-shared low/high, unchanged per-image default."""

    disparity = 1.0 / depth.float()
    flat = torch.where(surface, disparity, torch.nan).flatten(1)
    count = surface.flatten(1).float().sum(1)
    if low is None and high is None:
        low, high = torch.nanquantile(flat, 0.02, dim=1), torch.nanquantile(flat, 0.98, dim=1)
    elif low is not None and high is not None:
        low = torch.as_tensor(low, device=depth.device, dtype=torch.float32).reshape(-1).expand(depth.shape[0])
        high = torch.as_tensor(high, device=depth.device, dtype=torch.float32).reshape(-1).expand(depth.shape[0])
    else:
        raise ValueError("depth_image requires both low and high, or neither")
    span = (high - low).clamp_min(1e-6)
    usable = (count >= 16) & torch.isfinite(low) & torch.isfinite(high) & ((high - low) > 1e-4)
    normalised = ((disparity - low[:, None, None]) / span[:, None, None]).clamp(0.0, 1.0)
    normalised = torch.where(surface & usable[:, None, None], normalised.nan_to_num(0.0), torch.zeros_like(normalised))
    return (0.5 + FIELD_RANGE * (2.0 * normalised - 1.0))[:, None].expand(-1, 3, -1, -1).contiguous()


def image_depth(image: torch.Tensor) -> torch.Tensor:
    """Normalised disparity in [0, 1] (B, H, W) of a depth image (channel mean)."""

    return (((image.float().mean(1) - 0.5) / FIELD_RANGE + 1.0) / 2.0).clamp(0.0, 1.0)


def normals_from_depth(depth: torch.Tensor, vfov_deg: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) unit normals, OpenGL convention, of the surface seen with depth (B, H, W) by a centred pinhole."""

    batch, height, width = depth.shape
    focal = ((height / 2.0) / torch.tan(torch.deg2rad(vfov_deg.float()) / 2.0))[:, None, None]
    z = F.avg_pool2d(F.pad(depth.float()[:, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[:, 0]
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=torch.float32) + 0.5 - height / 2.0,
        torch.arange(width, device=depth.device, dtype=torch.float32) + 0.5 - width / 2.0,
        indexing="ij",
    )
    points = torch.stack((u * z / focal, v * z / focal, z), dim=-1)
    du = F.pad((points[:, :, 2:] - points[:, :, :-2]).permute(0, 3, 1, 2), (1, 1, 0, 0), mode="replicate").permute(0, 2, 3, 1)
    dv = F.pad((points[:, 2:] - points[:, :-2]).permute(0, 3, 1, 2), (0, 0, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    normal = -torch.cross(du, dv, dim=-1)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.stack((normal[..., 0], -normal[..., 1], -normal[..., 2]), dim=-1)


def normal_image(normals: torch.Tensor, surface: torch.Tensor) -> torch.Tensor:
    return 0.5 + FIELD_RANGE * (normals * surface[..., None]).permute(0, 3, 1, 2)


def image_normals(image: torch.Tensor) -> torch.Tensor:
    normals = ((image.float() - 0.5) / FIELD_RANGE).permute(0, 2, 3, 1)
    return normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def normal_angle(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean angle in degrees per image between unit normal fields (B, H, W, 3), over ``mask`` pixels if given."""

    angle = torch.rad2deg(torch.acos((a * b).sum(-1).clamp(-1.0, 1.0)))
    if mask is None:
        return angle.mean((1, 2))
    return (angle * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)


def surface_valid(surface: torch.Tensor, min_frac: float = 0.05) -> torch.Tensor:
    """(B,) mask: DA3 found enough surface pixels for a stable depth / normal target."""

    frac = surface.float().flatten(1).mean(1)
    return (frac >= float(min_frac)) & (surface.flatten(1).sum(1) >= 16)


def aligned_disparity_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean |a * p + b - t| per image after the least-squares affine alignment of disparity p to t (both (B, H, W))."""

    p, t = prediction.flatten(1).float(), target.flatten(1).float()
    pm, tm = p.mean(1, keepdim=True), t.mean(1, keepdim=True)
    scale = ((p - pm) * (t - tm)).sum(1, keepdim=True) / ((p - pm) ** 2).sum(1, keepdim=True).clamp_min(1e-8)
    return ((scale * (p - pm) + tm) - t).abs().mean(1)


__all__ = [
    "GeometryTeacher",
    "aligned_disparity_error",
    "surface_valid",
    "depth_image",
    "image_depth",
    "image_normals",
    "normal_angle",
    "normal_image",
    "normals_from_depth",
]
