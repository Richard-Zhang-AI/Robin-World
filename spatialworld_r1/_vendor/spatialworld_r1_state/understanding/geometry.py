"""Geometric encoders of the understanding view (see :meth:`model.H3Understanding.attach_geometry`).

Each encoder is frozen and exposes the same small interface as :class:`teacher.GeometryTeacher` (DA3): ``tokens`` gives
last-layer patch features on the understanding view's patch grid, ``linears`` the projections that get routed experts,
``blocks`` the layers to recompute in backward, ``width`` the feature channels.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_ROOT = os.environ.get("SPATIALWORLD_R1_DINOV3_ROOT", "")
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


class DinoV3Geometry(nn.Module):
    """DINOv3 ViT (H+/16 by default).  Its 16 px patches are Qwen3-VL's, so the view's patch grid maps one to one."""

    geometry_name = "dinov3"

    def __init__(self, root: str | Path = DINOV3_ROOT, *, device: torch.device | str,
                 config: dict[str, Any] | None = None, state: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        from transformers import AutoModel, DINOv3ViTConfig

        if (config is None) != (state is None):
            raise ValueError("Geometry backbone config and weights must be supplied together")
        if config is None:
            net = AutoModel.from_pretrained(str(root), dtype=torch.bfloat16)
        else:
            net = AutoModel.from_config(DINOv3ViTConfig.from_dict(config), dtype=torch.bfloat16)
            net.load_state_dict(state, strict=True)
        self.net = net.to(device).eval().requires_grad_(False)
        self.skip = 1 + int(getattr(self.net.config, "num_register_tokens", 0))
        self.patch = int(self.net.config.patch_size)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.net.layer if hasattr(self.net, "layer") else self.net.model.layer

    @property
    def width(self) -> int:
        return int(self.net.config.hidden_size)

    def linears(self) -> list[tuple[str, nn.Linear]]:
        out = []
        for index, layer in enumerate(self.blocks):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out.append((f"{index}_attn_{name}", getattr(layer.attention, name)))
            for name in ("gate_proj", "up_proj", "down_proj"):
                linear = getattr(layer.mlp, name, None)
                if isinstance(linear, nn.Linear):
                    out.append((f"{index}_mlp_{name}", linear))
        return out

    def tokens(self, images: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """(B, 3, H, W) images in [0, 1] -> (B, gh, gw, C) last-layer patch features on a gh x gw grid of its patches."""

        rows, cols = grid
        x = images.float()
        if x.shape[-2:] != (rows * self.patch, cols * self.patch):
            x = F.interpolate(x, size=(rows * self.patch, cols * self.patch), mode="bilinear", antialias=True, align_corners=False)
        mean = torch.tensor(PIXEL_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(PIXEL_STD, device=x.device).view(1, 3, 1, 1)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            hidden = self.net(pixel_values=((x - mean) / std).to(torch.bfloat16)).last_hidden_state[:, self.skip :]
        return hidden.reshape(images.shape[0], rows, cols, hidden.shape[-1])
