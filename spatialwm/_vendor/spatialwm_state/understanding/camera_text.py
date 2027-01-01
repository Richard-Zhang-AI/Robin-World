"""Camera-understanding prompts, answers, parsing and metrics (roll, pitch, vertical FoV in degrees).

Answers end in ``<answer>roll R°, pitch P°, vertical FoV F°</answer>``; the reasoning variant puts Puffin's
spatial reasoning in ``<think>…</think>`` before it.  Metrics follow GeoCalib / Puffin: median absolute
error and the area under the recall–error curve up to 1°, 5° and 10° (unparsed answers count as misses).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

HEIGHT_CLASSES = (
    "Eye-level shot",
    "Low-position shot",
    "High-position shot",
    "Aerial shot",
    "Underwater shot",
)

QUESTIONS = {
    "cot": (
        "Estimate the roll, pitch and vertical field of view of the camera that took this picture. "
        "Reason about the geometric cues first, then give the values in degrees."
    ),
    "direct": "What are the roll, pitch and vertical field of view of the camera that took this picture? Answer in degrees.",
    "caption": "Describe the scene, then give the roll, pitch and vertical field of view of the camera in degrees.",
    "height": (
        "What are the camera height (Eye-level shot, Low-position shot, High-position shot, Aerial shot, "
        "or Underwater shot) and the roll, pitch and vertical field of view of the camera that took this picture? "
        "Answer in degrees."
    ),
}
PARAMETERS = ("roll", "pitch", "vfov")
AUC_THRESHOLDS = (1.0, 5.0, 10.0)

_NUMBER = r"([-+]?\d+(?:\.\d+)?)"
_LABELLED = re.compile(
    rf"roll\D{{0,12}}?{_NUMBER}.*?pitch\D{{0,12}}?{_NUMBER}.*?(?:fov|field[\s-]*of[\s-]*view)\D{{0,12}}?{_NUMBER}",
    re.IGNORECASE | re.DOTALL,
)


def format_camera(roll: float, pitch: float, vfov: float, decimals: int = 1) -> str:
    return f"roll {roll:.{decimals}f}°, pitch {pitch:.{decimals}f}°, vertical FoV {vfov:.{decimals}f}°"


def answer_text(task: str, camera: Sequence[float], *, think: str = "", scene: str = "", height: str = "", decimals: int = 1) -> str:
    values = f"<answer>{format_camera(*camera, decimals=decimals)}</answer>"
    if task == "cot":
        return f"<think>{think.strip()}</think>{values}"
    if task == "caption":
        return f"{scene.strip()} {values}"
    if task == "height":
        return f"<height>{height.strip()}</height>{values}"
    if task == "direct":
        return values
    raise ValueError(f"unknown camera task {task!r}")


_HEIGHT_SPAN = re.compile(r"<height>\s*(.*?)\s*</height>", re.IGNORECASE | re.DOTALL)


def parse_height(text: str) -> str | None:
    """Parse one of the 5 canonical camera height classes from `<height>...</height>` or the raw text."""

    m = _HEIGHT_SPAN.search(text)
    probe = m.group(1) if m else text
    low = probe.lower()
    for cls in HEIGHT_CLASSES:
        prefix = cls.split()[0].lower()  # eye-level, low-position, high-position, aerial, underwater
        if cls.lower() in low or prefix in low:
            return cls
    return None


def height_metrics(predictions: Sequence[str | None], targets: Sequence[str]) -> dict[str, float]:
    """Accuracy and 5-class macro-F1 for camera height classification (U5)."""

    if not targets:
        return {"height/n": 0.0, "height/acc": 0.0, "height/macro_f1": 0.0}
    correct = sum(1 for p, y in zip(predictions, targets) if p == y)
    f1s: list[float] = []
    out: dict[str, float] = {
        "height/n": float(len(targets)),
        "height/parsed": float(np.mean([p is not None for p in predictions])),
        "height/acc": float(correct / len(targets)),
    }
    for cls in HEIGHT_CLASSES:
        tp = sum(1 for p, y in zip(predictions, targets) if p == cls and y == cls)
        fp = sum(1 for p, y in zip(predictions, targets) if p == cls and y != cls)
        fn = sum(1 for p, y in zip(predictions, targets) if p != cls and y == cls)
        denom = 2 * tp + fp + fn
        f1 = float(2 * tp / denom) if denom > 0 else 0.0
        if (tp + fn) > 0:
            f1s.append(f1)
            tag = cls.split("-")[0].split()[0].lower()
            out[f"height/f1_{tag}"] = f1
    out["height/macro_f1"] = float(np.mean(f1s)) if f1s else 0.0
    return out


def parse_camera(text: str) -> tuple[float, float, float] | None:
    """(roll, pitch, vfov) in degrees from a generated answer, preferring the ``<answer>`` span."""

    spans = [text.rsplit("<answer>", 1)[-1]] if "<answer>" in text else []
    for span in spans + [text]:
        match = _LABELLED.search(span)
        if match:
            return tuple(float(g) for g in match.groups())  # type: ignore[return-value]
    for span in spans:
        numbers = re.findall(_NUMBER, span)
        if len(numbers) >= 3:
            return tuple(float(n) for n in numbers[:3])  # type: ignore[return-value]
    return None


def recall_auc(errors: Sequence[float], threshold: float) -> float:
    """Area under recall(error) on [0, threshold], normalised to [0, 1] (SuperGlue / GeoCalib convention)."""

    values = np.sort(np.asarray(errors, dtype=np.float64))
    if values.size == 0:
        return 0.0
    recall = np.arange(1, values.size + 1) / values.size
    values, recall = np.r_[0.0, values], np.r_[0.0, recall]
    last = int(np.searchsorted(values, threshold))
    r = np.r_[recall[:last], recall[last - 1]]
    e = np.r_[values[:last], threshold]
    return float(np.trapezoid(r, x=e) / threshold) if hasattr(np, "trapezoid") else float(np.trapz(r, x=e) / threshold)


def camera_metrics(predictions: Sequence[tuple[float, float, float] | None], targets: Sequence[Sequence[float]]) -> dict[str, float]:
    out: dict[str, float] = {"n": float(len(targets)), "parsed": float(np.mean([p is not None for p in predictions])) if targets else 0.0}
    for i, name in enumerate(PARAMETERS):
        errors = [abs(p[i] - t[i]) if p is not None and math.isfinite(p[i]) else math.inf for p, t in zip(predictions, targets)]
        out[f"{name}/median_err"] = float(np.median(errors)) if errors else math.inf
        for threshold in AUC_THRESHOLDS:
            out[f"{name}/auc@{threshold:g}"] = recall_auc(errors, threshold)
    return out
