"""Visualisations: JEPA state PCA strips and labelled comparison videos/grids."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def state_pca_strip(states: dict[str, torch.Tensor], num_planes: int = 9, tile: int = 96) -> np.ndarray:
    """Shared 3-component PCA of several ``[P,g*g,D]`` states → RGB strip image (rows = states).

    States may differ in plane count and grid (dense vs compressed); each row shows the same
    number of evenly spaced planes, every plane resized to ``tile`` pixels.
    """

    stacked = torch.cat([s.float().reshape(-1, s.shape[-1]) for s in states.values()])
    sample = stacked[torch.randperm(stacked.shape[0])[: min(20000, stacked.shape[0])]]
    mean = sample.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(sample - mean, q=3, center=False)
    count = min(num_planes, *(int(s.shape[0]) for s in states.values()))
    rows = []
    for s in states.values():
        s = s.float().reshape(s.shape[0], -1, s.shape[-1])
        rows.append((s - mean) @ v)  # [P,N,3]
    allp = torch.cat([p.reshape(-1, 3) for p in rows])
    lo = allp.quantile(0.01, dim=0)
    hi = allp.quantile(0.99, dim=0)
    tiles = []
    for proj in rows:
        grid = math.isqrt(proj.shape[1])
        picks = np.linspace(0, proj.shape[0] - 1, count).round().astype(int).tolist()
        img = ((proj - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
        img = img.reshape(proj.shape[0], grid, grid, 3)[picks]
        img = torch.nn.functional.interpolate(img.permute(0, 3, 1, 2), size=(tile, tile), mode="nearest").permute(0, 2, 3, 1)
        pad = torch.ones(img.shape[0], img.shape[1], 4, 3)
        row = torch.cat([torch.cat((tile, p), dim=1) for tile, p in zip(img.cpu(), pad)], dim=1)
        tiles.append(row)
        tiles.append(torch.ones(4, row.shape[1], 3))
    return (torch.cat(tiles[:-1]).numpy() * 255).astype(np.uint8)


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 12 + 11 * len(text), 30), fill=(0, 0, 0))
    draw.text((6, 6), text, fill=(255, 255, 255))
    return np.asarray(image)


def comparison_frames(videos: dict[str, np.ndarray], scale: float = 0.5) -> np.ndarray:
    """Tile labelled videos in a 2-column grid at reduced resolution."""

    from PIL import Image

    names = list(videos)
    t = min(v.shape[0] for v in videos.values())
    h, w = videos[names[0]].shape[1:3]
    sh, sw = int(h * scale) // 2 * 2, int(w * scale) // 2 * 2
    cols = 2
    rows = (len(names) + cols - 1) // cols
    out = np.zeros((t, rows * sh, cols * sw, 3), dtype=np.uint8)
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        for f in range(t):
            tile = np.asarray(Image.fromarray(videos[name][f]).resize((sw, sh), Image.BILINEAR))
            out[f, r * sh : (r + 1) * sh, c * sw : (c + 1) * sw] = _label(tile, name)
    return out


def keyframe_grid(videos: dict[str, np.ndarray], frames: tuple[int, ...] = (0, 39, 79, 119, 157), scale: float = 0.25) -> np.ndarray:
    from PIL import Image

    rows = []
    for name, video in videos.items():
        tiles = []
        for f in frames:
            f = min(f, video.shape[0] - 1)
            img = Image.fromarray(video[f])
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
            tiles.append(_label(np.asarray(img), f"{name} t={f}"))
        rows.append(np.concatenate(tiles, axis=1))
    return np.concatenate(rows, axis=0)


def save_png(path: str | Path, image: np.ndarray) -> None:
    from PIL import Image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def labelled_grid(
    rows: list[tuple[str, list[np.ndarray | None]]],
    columns: list[str],
    path: str | Path,
    cell_w: int = 336,
    *,
    title: str | None = None,
) -> None:
    """Row-labelled, column-titled thumbnail grid.

    ``columns`` may contain ``\\n`` for multi-line headers; ``None`` leaves a cell blank.
    An optional ``title`` banner is drawn across the top. Row labels may also be multi-line.
    """

    from PIL import Image, ImageDraw

    line_h = 15
    head_lines = max((str(c).count("\n") + 1 for c in columns), default=1)
    label_w = 170
    title_h = 22 if title else 0
    head_h = title_h + line_h * head_lines + 8
    cell_h = round(cell_w * 768 / 1344)
    canvas = Image.new("RGB", (label_w + cell_w * len(columns), head_h + cell_h * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.rectangle((0, 0, canvas.width, title_h), fill=(25, 25, 30))
        draw.text((8, 5), title, fill="white")
    for j, name in enumerate(columns):
        for k, line in enumerate(str(name).split("\n")):
            draw.text((label_w + j * cell_w + 6, title_h + 4 + k * line_h), line, fill="black")
    for i, (label, frames) in enumerate(rows):
        for k, line in enumerate(str(label).split("\n")):
            draw.text((6, head_h + i * cell_h + cell_h // 2 - 6 + k * line_h), line, fill="black")
        for j, frame in enumerate(frames):
            if frame is not None:
                thumb = Image.fromarray(frame).resize((cell_w, cell_h), Image.BILINEAR)
                canvas.paste(thumb, (label_w + j * cell_w, head_h + i * cell_h))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
