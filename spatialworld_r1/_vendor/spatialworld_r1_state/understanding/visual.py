"""Pictures of what the two understanding streams make of an image, for logging.

``map_panels`` turns evaluation preview rows ``[image | (target | drawn) per map]`` into one grid per map;
``camera_overlay`` draws each camera estimate's horizon (latitude 0) and the up direction at the image centre.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from .maps import camera_field

TILE = 256


def _image(value: torch.Tensor | Image.Image, size: int = TILE) -> Image.Image:
    if isinstance(value, torch.Tensor):
        array = value.detach().float().clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        value = Image.fromarray(array)
    return value.convert("RGB").resize((size, size), Image.BILINEAR)


def grid(rows: Sequence[Sequence[torch.Tensor | Image.Image]], size: int = TILE) -> Image.Image:
    sheet = Image.new("RGB", (size * max(len(r) for r in rows), size * len(rows)))
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            sheet.paste(_image(cell, size), (j * size, i * size))
    return sheet


def map_panels(rows: Sequence[torch.Tensor], names: Sequence[str]) -> dict[str, Image.Image]:
    """One grid per map with columns image | target | drawn, from preview rows (3, H, (1 + 2M) W)."""

    tiles = [list(row.chunk(1 + 2 * len(names), dim=-1)) for row in rows]
    return {name: grid([[t[0], t[1 + 2 * m], t[2 + 2 * m]] for t in tiles]) for m, name in enumerate(names)}


def camera_overlay(
    image: Image.Image, cameras: Sequence[tuple[str, tuple[int, int, int], Sequence[float] | None]], size: int = 384
) -> Image.Image:
    """``image`` with, per (label, colour, roll / pitch / vertical FoV) estimate, its horizon and its up direction."""

    canvas = image.convert("RGB").resize((size, size), Image.BILINEAR)
    pixels = np.asarray(canvas).copy()
    arrows = []
    for _, colour, camera in cameras:
        if camera is None or not all(math.isfinite(float(v)) for v in camera):
            continue
        roll, pitch, vfov = (torch.tensor([float(v)]) for v in camera)
        up, latitude = camera_field(roll, pitch, vfov.clamp(1.0, 179.0), size, size)
        pixels[(latitude[0].abs() < math.radians(0.4)).numpy()] = colour
        arrows.append((colour, up[0, size // 2, size // 2].tolist()))
    canvas = Image.fromarray(pixels)
    draw = ImageDraw.Draw(canvas)
    centre = size / 2
    for colour, (dx, dy) in arrows:
        draw.line((centre, centre, centre + 0.18 * size * dx, centre + 0.18 * size * dy), fill=colour, width=4)
    draw.ellipse((centre - 4, centre - 4, centre + 4, centre + 4), fill=(255, 255, 255))
    draw.rectangle((0, 0, size, 14 * len(cameras) + 4), fill=(0, 0, 0))
    for i, (label, colour, camera) in enumerate(cameras):
        text = "-" if camera is None else " ".join(f"{float(v):6.1f}" for v in camera)
        draw.text((4, 2 + 14 * i), f"{label:6s} {text}", fill=colour)
    return canvas
