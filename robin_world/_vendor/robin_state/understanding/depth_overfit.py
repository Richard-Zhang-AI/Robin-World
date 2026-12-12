"""Test-set depth samples for the dense-head overfit.

Each row of the manifest is a JSON object with ``image``, ``depth`` (float32
metres, ``.npy``) and ``camera`` as roll, pitch, vertical FoV in degrees.
The dense loss then matches these ground-truth depths instead of the teacher.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .teacher import depth_image


def _multiple_of_32(width: int, height: int) -> tuple[int, int]:
    return max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)


class DepthOverfit(Dataset):
    def __init__(self, manifest: str | Path, rank: int = 0, world: int = 1) -> None:
        rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
        if not rows:
            raise FileNotFoundError(f"no rows in {manifest}")
        self.rows = [row for index, row in enumerate(rows) if index % world == rank] or rows[:1]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index % len(self.rows)]
        image = Image.open(row["image"]).convert("RGB")
        width, height = _multiple_of_32(*image.size)
        if image.size != (width, height):
            image = image.resize((width, height), Image.BICUBIC)
        depth = torch.from_numpy(np.load(row["depth"]).astype(np.float32))
        surface = depth > 1e-6
        depth_r = F.interpolate(depth[None, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        surface_r = F.interpolate(surface[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0.5
        target = depth_image(depth_r[None], surface_r[None])[0]
        camera = tuple(float(v) for v in row.get("camera", (0.0, 0.0, 45.0)))
        return {
            "image": image,
            "camera": camera,
            "task": "direct",
            "think": False,
            "scene": "",
            "depth_target": target,
            "surface": surface_r,
        }
