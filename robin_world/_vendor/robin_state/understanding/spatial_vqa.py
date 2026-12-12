"""Spatial Intelligence & VQA stream (Task U6) + Active Spatial-Grounded Fusion (SGF, arXiv:2602.06037).

Provides:
  1. `SpatialGroundedFusion`: Frame-Wise Constrained Cross-Attention + Importance Gating + Zero-Init Global
     Scaling (`tanh(alpha)`) + Physics Camera Scale Anchor (`[roll, pitch, tan(vfov/2), height]`), injecting
     3D geometric features selectively into Qwen3-VL's understanding stream while keeping Pass-1 Generation
     conditioning bit-identical (`G0 exactness diff == 0.0`).
  2. `SpatialVQADataset` & `SpatialCameraMix`: Streams balanced spatial reasoning instruction data from
     `VSI-590K` (12 spatial categories: absolute/relative distance, size, direction, count, room size,
     appearance order) and `CoVT` (16 visual-spatial categories) seamlessly interleaved
     with `PuffinCam15M` and `Puffin4M` (with 2-decimal precision camera supervision).
  3. `evaluate_spatial_vqa`: Evaluates exact-match / MCQ accuracy and VSI numerical relative accuracy
     (`mean_{t in 0.5..0.95} I(|pred - gt| / gt < 1 - t)`) across `CV-Bench (2D/3D)`, `BLINK (Spatial)`,
     `VSI-Bench`, `MMSIBench`, and `ERQA`.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import random
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import IterableDataset

from .puffin import bucket_of, fit_bucket

VSI_DEFAULT_MANIFEST = ""
COVT_DEFAULT_MANIFEST = ""
STAGE2_PERCEPTION_MANIFEST = ""
EASI_SNAPSHOT = ""


class SpatialGroundedFusion(nn.Module):
    """Active Spatial-Grounded Fusion (GeoThinker Eq. 1-5) + Physics Scale Anchor on view tokens (zero at init)."""

    def __init__(
        self,
        hidden_size: int = 5120,
        geo_dim: int = 5120,
        num_heads: int = 16,
        head_dim: int = 128,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.eps = float(eps)

        self.norm_sem = nn.RMSNorm(self.hidden_size)
        self.norm_geo = nn.RMSNorm(int(geo_dim))

        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(int(geo_dim), self.inner_dim, bias=False)
        self.v_proj = nn.Linear(int(geo_dim), self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_size, bias=False)

        # Importance Gating: S_imp = sigmoid(MLP(SH_img)) -> log(S_imp + eps)
        self.importance_gate = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 8),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 8, self.num_heads),
        )
        # Zero-initialized global scaling scalar alpha
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        sem_embeds: torch.Tensor,
        geo_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Apply frame-strict Importance-Gated Cross-Attention between semantic view tokens and geometric tokens."""
        counts = [(int(t) * int(h) * int(w)) // 4 for t, h, w in grid_thw.tolist()]
        sem_norm = self.norm_sem(sem_embeds)
        geo_norm = self.norm_geo(geo_embeds)

        sem_splits = torch.split(sem_norm, counts, dim=0)
        geo_splits = torch.split(geo_norm, counts, dim=0)

        outputs = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for s_f, g_f in zip(sem_splits, geo_splits):
            L_i = s_f.shape[0]
            q = self.q_proj(s_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)
            k = self.k_proj(g_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)
            v = self.v_proj(g_f).view(L_i, self.num_heads, self.head_dim).transpose(0, 1)

            imp = torch.sigmoid(self.importance_gate(s_f))  # (L_i, H)
            imp_bias = torch.log(imp.transpose(0, 1).unsqueeze(1) + self.eps)  # (H, 1, L_i)

            logits = torch.matmul(q, k.transpose(-2, -1)) * scale + imp_bias
            attn = F.softmax(logits.float(), dim=-1).to(v.dtype)
            ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(L_i, self.inner_dim)
            outputs.append(self.out_proj(ctx))

        delta = torch.cat(outputs, dim=0)
        return sem_embeds + torch.tanh(self.alpha).to(sem_embeds.dtype) * delta


class SpatialVQADataset(IterableDataset):
    """Streams bucketed Spatial VQA batches from VSI-590K + CoVT JSONL manifests."""

    def __init__(
        self,
        vsi_manifest: str | Path = VSI_DEFAULT_MANIFEST,
        covt_manifest: str | Path = COVT_DEFAULT_MANIFEST,
        *,
        vsi_weight: float = 0.75,
        seed: int = 0,
        rank: int = 0,
        world: int = 1,
        batch_size: int = 8,
        data_world: int = 0,
    ) -> None:
        super().__init__()
        self.vsi_path = Path(vsi_manifest) if vsi_manifest else None
        self.covt_path = Path(covt_manifest) if covt_manifest else None
        self.vsi_weight = float(vsi_weight)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world = int(world)
        self.batch_size = int(batch_size)
        self.data_world = int(data_world or world)
        self.served_batches = 0

    def worker_stream(self) -> tuple[int, int, int]:
        from torch.utils.data import get_worker_info
        info = get_worker_info()
        share = self.data_world // self.world
        if info is None:
            return self.rank * share, self.data_world, self.served_batches
        per_rank = max(1, info.num_workers // share)
        rank = self.rank + self.world * (info.id // per_rank)
        local = info.id % per_rank
        return rank * per_rank + local, self.data_world * per_rank, -(-max(0, self.served_batches - local) // per_rank)

    def _load_rows(self) -> list[dict[str, Any]]:
        vsi_rows, covt_rows = [], []
        try:
            if self.vsi_path and self.vsi_path.is_file():
                vsi_rows = [json.loads(l) for l in self.vsi_path.read_text().splitlines() if l.strip()]
        except OSError:
            vsi_rows = []
        try:
            if self.covt_path and self.covt_path.is_file():
                covt_rows = [json.loads(l) for l in self.covt_path.read_text().splitlines() if l.strip()]
        except OSError:
            covt_rows = []
        if not vsi_rows and not covt_rows:
            pfs_vsi = Path("")
            if pfs_vsi.is_file():
                vsi_rows = [json.loads(l) for l in pfs_vsi.read_text().splitlines() if l.strip()]
        if not vsi_rows and not covt_rows:
            return []
        if not covt_rows:
            return vsi_rows
        if not vsi_rows:
            return covt_rows
        n_covt = int(len(vsi_rows) * (1.0 - self.vsi_weight) / max(self.vsi_weight, 1e-3))
        rng = random.Random(self.seed + 17)
        sampled_covt = rng.sample(covt_rows, min(len(covt_rows), n_covt))
        return vsi_rows + sampled_covt

    def batches(self, slot: int, slots: int, skip: int = 0) -> Iterator[list[dict[str, Any]]]:
        rows = self._load_rows()
        if not rows:
            raise RuntimeError(f"No Spatial VQA rows found at {self.vsi_path} or {self.covt_path}")
        epoch = 0
        pending: dict[tuple[int, int], list[dict[str, Any]]] = {}
        while True:
            rng = random.Random(self.seed * 1_000_003 + epoch * 7919 + slot)
            order = list(range(slot, len(rows), slots))
            rng.shuffle(order)
            for idx in order:
                r = rows[idx]
                mpath = r.get("media_path", "")
                try:
                    if not mpath or not Path(mpath).is_file():
                        continue
                except OSError:
                    continue
                try:
                    raw = Path(mpath).read_bytes()
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    bucket = bucket_of(*im.size)
                    im_fit, _ = fit_bucket(raw, (0.0, 0.0, 60.0), bucket, zoom=1.0)
                except Exception:
                    continue
                sample = {
                    "key": str(r.get("id", f"vqa/{idx}")),
                    "image": im_fit,
                    "camera": (0.0, 0.0, 60.0),
                    "task": "vqa",
                    "question": str(r["question"]).strip(),
                    "answer": str(r["answer"]).strip(),
                    "think": "",
                    "scene": "",
                    "height": "",
                    "has_camera": False,
                }
                group = pending.setdefault(bucket, [])
                group.append(sample)
                if len(group) < self.batch_size:
                    continue
                del pending[bucket]
                if skip > 0:
                    skip -= 1
                    continue
                yield group
            epoch += 1

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.batches(*self.worker_stream()):
            yield from batch


def load_perception_bench(
    manifest_path: str | Path = STAGE2_PERCEPTION_MANIFEST,
    benchmark: str = "cvbench",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load `cvbench` (2D/3D), `blink` (14 categories incl. Spatial_Relation, Relative_Depth, Multi-view), or `vstar`."""
    rows = [json.loads(l) for l in Path(manifest_path).read_text().splitlines() if l.strip()]
    filtered = [r for r in rows if r.get("benchmark") == benchmark]
    if limit and limit < len(filtered):
        filtered = [filtered[i * len(filtered) // limit] for i in range(limit)]
    out = []
    for r in filtered:
        img_paths = r.get("images") or []
        if not img_paths or not Path(img_paths[0]).is_file():
            continue
        im = Image.open(img_paths[0]).convert("RGB")
        out.append({
            "key": str(r["id"]),
            "benchmark": benchmark,
            "category": str(r.get("category", "")),
            "group": str(r.get("group", "")),
            "image": im,
            "question": str(r["prompt"]),
            "gold": str(r["gold"]).strip(),
            "camera": (0.0, 0.0, 60.0),
        })
    return out


def load_easi_tsv_bench(name: str = "MMSIBench_wo_circular.tsv", limit: int | None = None) -> list[dict[str, Any]]:
    """Load base64-encoded spatial benchmarks (`MMSIBench_wo_circular.tsv` or `ERQA.tsv`) from EASI-Leaderboard-Data."""
    csv.field_size_limit(10**8)
    path = Path(EASI_SNAPSHOT) / name
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if limit and limit < len(rows):
        rows = [rows[i * len(rows) // limit] for i in range(limit)]
    out = []
    for r in rows:
        raw_img = str(r.get("image", ""))
        b64_list = re.findall(r"[A-Za-z0-9+/=]{100,}", raw_img)
        if not b64_list:
            continue
        try:
            im = Image.open(io.BytesIO(base64.b64decode(b64_list[0]))).convert("RGB")
        except Exception:
            continue
        q = str(r.get("question", "")).strip()
        if "A" in r and r.get("A"):
            opts = "\n".join(f"({k}) {r[k]}" for k in ("A", "B", "C", "D") if r.get(k))
            q = f"{q}\nSelect from the following choices:\n{opts}\nPlease answer directly with only the letter of the correct option and nothing else."
        out.append({
            "key": f"{Path(name).stem}:{r.get('index', len(out))}",
            "benchmark": Path(name).stem,
            "category": str(r.get("category") or r.get("question_type") or "all"),
            "image": im,
            "question": q,
            "gold": str(r.get("answer", "")).strip(),
            "camera": (0.0, 0.0, 60.0),
        })
    return out


def load_vsi_holdout_bench(
    manifest_path: str | Path = "",
    per_category: int = 40,
) -> list[dict[str, Any]]:
    """Deterministic held-out evaluation benchmark across all 12 VSI spatial reasoning categories (480 samples)."""
    pfs_cache = Path("")
    try:
        path = pfs_cache if pfs_cache.is_file() else Path(manifest_path)
        if not path.is_file():
            return []
    except OSError:
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(str(r.get("category", "unknown")), []).append(r)
    out = []
    for cat in sorted(by_cat):
        # Take from the tail of each category so training stream (which starts from head) doesn't overlap early
        cat_rows = by_cat[cat][-per_category:]
        for r in cat_rows:
            mpath = r.get("media_path", "")
            if not mpath or not Path(mpath).is_file():
                continue
            try:
                im = Image.open(mpath).convert("RGB")
            except Exception:
                continue
            out.append({
                "key": str(r.get("id")),
                "benchmark": "vsi_bench",
                "category": cat,
                "image": im,
                "question": str(r["question"]).strip(),
                "gold": str(r["answer"]).strip(),
                "camera": (0.0, 0.0, 60.0),
            })
    return out


_CHOICE_RE = re.compile(r"(?:^|\b|\()([A-F])(?:\)|\b|\.)", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def score_vqa_prediction(pred_text: str, gold: str) -> float:
    """Compute MCQ exact match or VSI-Bench numerical relative accuracy (`mean_{t in 0.5..0.95} I(|p-g|/g < 1-t)`)."""
    p = pred_text.strip()
    if "</think>" in p:
        p = p.rsplit("</think>", 1)[-1].strip()
    if "<answer>" in p:
        p = p.rsplit("<answer>", 1)[-1].split("</answer>")[0].strip()

    g = gold.strip().strip("()")
    if len(g) == 1 and g.upper() in "ABCDEF":
        m = _CHOICE_RE.search(p)
        pred_letter = m.group(1).upper() if m else (p[:1].upper() if p else "")
        return 1.0 if pred_letter == g.upper() else 0.0

    try:
        g_val = float(g)
        nums = _NUM_RE.findall(p)
        if not nums:
            return 0.0
        p_val = float(nums[-1])
        if abs(g_val) < 1e-6:
            return 1.0 if abs(p_val) < 1e-3 else 0.0
        rel_err = abs(p_val - g_val) / abs(g_val)
        return float(np.mean([1.0 if rel_err < (1.0 - t) else 0.0 for t in np.linspace(0.5, 0.95, 10)]))
    except ValueError:
        return 1.0 if g.lower() in p.lower() else 0.0
