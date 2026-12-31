"""Public single-image calibration benchmarks: GeoCalib's test sets, on which Puffin and Puffin-World report.

Each set is ``<root>/<name>/images/*`` plus ``images.csv`` (fname, height, width, vfov, roll, pitch; radians), about
2k images: Stanford2D3D, MegaDepth-2k, TartanAir, LaMAR-2k (https://cvg-data.inf.ethz.ch/GeoCalib_ECCV2024/).

Two input protocols, both a centred crop resized without distortion:

* ``square`` (Puffin's): the centred square crop, resized to 512 x 512;
* ``native``: the crop to the nearest Cam-15M training bucket (:data:`.puffin.BUCKETS`, aspect 1:2.1 .. 2.1:1).

A centred crop keeps roll and pitch; the predicted vertical FoV of the crop is mapped back to the full image through
the focal length (``vfov_scale`` = full height / crop height).  Errors are absolute degrees.  ``geocalib_auc`` is
GeoCalib's recall AUC, in which errors up to 1 degree count as exact; :func:`.camera_text.recall_auc` integrates from 0.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .puffin import to_bucket

GEOCALIB = ("stanford2d3d", "megadepth2k", "tartanair", "lamar2k")
SQUARE = (512, 512)


def geocalib_bench(root: str | Path, name: str, protocol: str = "square", count: int | None = None) -> list[dict[str, Any]]:
    """Images of a benchmark prepared by ``protocol``: all of them, or ``count`` evenly spaced over the list."""

    from PIL import Image

    if protocol not in ("square", "native"):
        raise ValueError(f"unknown protocol {protocol!r}")
    base = Path(root) / name
    with open(base / "images.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if count and count < len(rows):
        rows = [rows[i * len(rows) // count] for i in range(count)]
    out = []
    for row in rows:
        image, kept = to_bucket(Image.open(base / "images" / row["fname"]).convert("RGB"), SQUARE if protocol == "square" else None)
        camera = tuple(math.degrees(float(row[k])) for k in ("roll", "pitch", "vfov"))
        out.append({"key": row["fname"], "image": image, "camera": camera, "vfov_scale": 1.0 / kept})
    return out


def full_vfov(vfov: float, scale: float) -> float:
    """Vertical FoV (degrees) of the full image whose centred crop, ``1 / scale`` of its height, has ``vfov``."""

    return math.degrees(2.0 * math.atan(math.tan(math.radians(vfov) / 2.0) * scale))


def to_full_image(records: Sequence[dict[str, Any]], samples: Sequence[dict[str, Any]]) -> None:
    """Map predicted vertical FoVs of cropped inputs back to their full images, in place (crop value in ``pred_crop``)."""

    scale = {s["key"]: s.get("vfov_scale", 1.0) for s in samples}
    for record in records:
        if record.get("pred") is not None and scale[record["key"]] != 1.0:
            record["pred_crop"] = list(record["pred"])
            roll, pitch, vfov = record["pred"]
            record["pred"] = (roll, pitch, full_vfov(vfov, scale[record["key"]]))


def geocalib_auc(errors: Sequence[float], thresholds: Sequence[float] = (1.0, 5.0, 10.0), min_error: float = 1.0) -> list[float]:
    values = np.sort(np.asarray(errors, dtype=np.float64))
    values[np.isnan(values)] = np.inf
    recall = (np.arange(len(values)) + 1) / max(1, len(values))
    first = int(np.searchsorted(values, min_error, side="right"))
    floor = first / max(1, len(values))
    recall = np.r_[floor, floor, recall[first:]]
    values = np.r_[0.0, min_error, values[first:]]
    out = []
    for t in thresholds:
        last = int(np.searchsorted(values, t, side="right"))
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[values[:last], t]
        area = np.trapezoid(r, x=e) if hasattr(np, "trapezoid") else np.trapz(r, x=e)
        out.append(float(area / t))
    return out


def benchmark_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Median error, GeoCalib AUC and the pred-vs-truth correlation (a sign convention check) per parameter."""

    out: dict[str, float] = {"n": float(len(records)), "parsed": float(np.mean([r.get("pred") is not None for r in records]))}
    for i, name in enumerate(("roll", "pitch", "vfov")):
        truth = np.array([r["camera"][i] for r in records], dtype=np.float64)
        pred = np.array([r["pred"][i] if r.get("pred") is not None else np.nan for r in records], dtype=np.float64)
        errors = np.where(np.isfinite(pred), np.abs(pred - truth), np.inf)
        out[f"{name}/median_err"] = float(np.median(errors))
        for t, auc in zip((1, 5, 10), geocalib_auc(errors)):
            out[f"{name}/geocalib_auc@{t}"] = auc
        ok = np.isfinite(pred)
        out[f"{name}/corr"] = float(np.corrcoef(pred[ok], truth[ok])[0, 1]) if ok.sum() > 2 and truth[ok].std() > 0 else float("nan")
    return out
