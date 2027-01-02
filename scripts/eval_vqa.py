#!/usr/bin/env python3
"""Evaluate Direct and CoGT on CV-Bench, VSI-Bench, MMSI-Bench and BLINK.

CV-Bench and BLINK combine option log probabilities from both passes.
VSI-Bench and MMSI-Bench decode a separate answer from each pass.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialwm.cogt import CoGTMaps, add_cogt_arguments, default_cache_dir, prepare_missing_maps
from spatialwm.config import ensure_runtime_paths, resolve_release_paths
from spatialwm.understanding import load_understanding_cogt

from scripts.blink_val import load_blink, score_blink
from scripts.prepare_cvbench import validate_cvbench
from scripts.eval_workers import _gather_shards, _init_workers


def clean_prompt(raw_q: str, *, mode: str) -> str:
    q = raw_q.strip()
    if q.startswith("<image>"):
        q = q[len("<image>"):].lstrip("\n ")
    if mode == "vsi_native":
        prefixes = (
            "These numbered panels are frames sampled uniformly through a video in chronological order.",
            "The numbered panels are video frames in chronological order.",
            "These are frames of a video.",
        )
        changed = True
        while changed:
            changed = False
            for pref in prefixes:
                if q.startswith(pref):
                    q = q[len(pref):].lstrip("\n ")
                    changed = True
        return "These are frames of a video.\n" + q
    if mode == "multi_image":
        for pref in (
            "Panels are numbered in the original image order.",
            "The numbered panels show all input images in their original order, from left to right and top to bottom.",
        ):
            if q.startswith(pref):
                q = q[len(pref):].lstrip("\n ")
        return q
    return q


def normalize_multi_images(imgs: list[Image.Image], max_side: int = 384) -> list[Image.Image]:
    if not imgs:
        raise ValueError("empty image list")
    ws = [im.width for im in imgs]
    hs = [im.height for im in imgs]
    med_ar = sorted(w / max(1, h) for w, h in zip(ws, hs))[len(ws) // 2]
    if med_ar >= 1.0:
        tw = max(64, (max_side // 32) * 32)
        th = max(64, int(round((tw / med_ar) / 32.0)) * 32)
    else:
        th = max(64, (max_side // 32) * 32)
        tw = max(64, int(round((th * med_ar) / 32.0)) * 32)
    tw = min(tw, (max_side // 32) * 32)
    th = min(th, (max_side // 32) * 32)
    out = []
    for im in imgs:
        rgb = im.convert("RGB")
        if rgb.size != (tw, th):
            ar = rgb.width / max(1, rgb.height)
            if abs(ar - (tw / th)) > 0.25:
                rgb = ImageOps.pad(rgb, (tw, th), method=Image.BICUBIC, color=(0, 0, 0))
            else:
                rgb = rgb.resize((tw, th), Image.BICUBIC)
        out.append(rgb)
    return out


def load_native_video_frames(frame_dir: str, n_frames: int = 16, jitter: int = 0, max_side: int = 256) -> list[Image.Image]:
    d = Path(frame_dir)
    if n_frames == 32:
        idxs = list(range(32))
    elif n_frames == 16:
        idxs = [min(31, i * 2 + (jitter & 1)) for i in range(16)]
    else:
        idxs = [min(31, int(round(i * 31.0 / max(1, n_frames - 1)))) for i in range(n_frames)]
    imgs = []
    for idx in idxs:
        with Image.open(d / f"{idx:02d}.jpg") as im:
            imgs.append(im.convert("RGB"))
    return normalize_multi_images(imgs, max_side=max_side)


@lru_cache(maxsize=2)
def _load_scorer(bench: str, data_root: Path):
    if bench == "cvbench_full":
        from cogt_cvbench_score import load_official
        folder = data_root / "cvbench_full_data/official_evaluator"
    elif bench == "vsi_official":
        from cogt_vsi_score import load_official
        folder = data_root / "vsi_official_data/official_evaluator"
    else:
        raise ValueError(f"No external scorer for {bench}")
    missing = [name for name in ("source.json", "utils.py", "mcq_extract.py") if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{bench} requires a pinned scoring bundle in {folder}. Missing {', '.join(missing)}")
    return load_official(folder)


def score_official(bench: str, rows: list[dict], data_root: Path, *, smoke: bool = False) -> dict:
    if bench == "blink1901":
        return score_blink(rows, smoke=smoke)

    if bench == "cvbench_full":
        from cogt_cvbench_score import score as cv_score, summarize as cv_sum

        # Recheck the gathered IDs, even if all workers returned the expected count.
        validate_cvbench([x["row"] for x in rows], smoke=smoke)
        scorer = _load_scorer(bench, data_root)
        offs = [cv_score(scorer, x["row"], x["pred"])[1] for x in rows]
        if smoke:
            correct = sum(int(r["is_correct"]) for r in offs)
            return dict(n=len(rows), smoke_test=True, official_pct=None, complete_sources=False,
                        micro_pct=round(100 * correct / len(rows), 2))
        s_cv = cv_sum(scorer, offs)
        return dict(
            n=len(rows),
            official_pct=round(float(s_cv["official_source_balanced_pct"]), 2) if s_cv["complete_sources"] else None,
            complete_sources=s_cv["complete_sources"],
            micro_pct=round(float(s_cv["micro_pct"]), 2),
        )
    if bench == "mmsi_full":
        from spatialwm_state.understanding.spatial_vqa import score_vqa_prediction

        scs = [float(score_vqa_prediction(x["pred"], x["row"]["gold"])) for x in rows]
        by_cat = defaultdict(list)
        for x, sc in zip(rows, scs):
            by_cat[x["row"].get("category", "unknown")].append(sc)
        return dict(
            n=len(rows),
            micro_pct=round(100.0 * sum(scs) / max(1, len(scs)), 2),
            by_cat={k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_cat.items())},
        )
    if bench == "vsi_official":
        from cogt_vsi_score import score as vsi_score, summarize as vsi_sum

        scorer = _load_scorer(bench, data_root)
        offs = [vsi_score(scorer, x["row"]["original"], x["pred"])[1] for x in rows]
        s_vsi = vsi_sum(scorer, offs)
        return dict(
            n=len(rows),
            macro_pct=round(float(s_vsi["official_macro_pct"]), 2) if s_vsi["complete_question_types"] else None,
            complete_question_types=s_vsi["complete_question_types"],
            micro_pct=round(float(s_vsi["micro_pct"]), 2),
            subscores_pct={k: round(float(v), 2) for k, v in s_vsi.get("subscores_pct", {}).items()},
        )
    return {}


def _maybe_upscale(im: Image.Image, min_side: int = 448, max_side: int = 1536) -> Image.Image:
    w, h = im.size
    short = min(w, h)
    if short >= min_side:
        return im
    scale = min(float(min_side) / max(1, short), float(max_side) / max(1, max(w, h)))
    nw = max(16, int(round((w * scale) / 16.0)) * 16)
    nh = max(16, int(round((h * scale) / 16.0)) * 16)
    return im if (nw == w and nh == h) else im.resize((nw, nh), Image.BICUBIC)


def vqa_images(bench: str, row: dict, *, logp: bool) -> list[Image.Image]:
    """Load and preprocess the images used by the non-VSI evaluation paths."""
    if logp and bench == "blink1901":
        raw_imgs = [Image.open(p).convert("RGB") for p in row["images"]]
        if len(raw_imgs) >= 2:
            imgs = normalize_multi_images(raw_imgs, max_side=640 if len(raw_imgs) == 2 else 512)
        else:
            imgs = [_maybe_upscale(raw_imgs[0], min_side=512, max_side=896)]
    elif logp and bench == "mmsi_full":
        raw_paths = row.get("original_images") or []
        raw_imgs = [Image.open(p).convert("RGB") for p in (raw_paths if len(raw_paths) >= 2 else [row["image"]])]
        imgs = normalize_multi_images(raw_imgs, max_side=448) if len(raw_imgs) >= 2 else [_maybe_upscale(raw_imgs[0], min_side=448, max_side=896)]
    elif logp:
        with Image.open(row["image"]) as im:
            imgs = [_maybe_upscale(im.convert("RGB"), min_side=448, max_side=896)]
    elif bench == "mmsi_full" and len(row.get("original_images") or []) >= 2:
        return normalize_multi_images([Image.open(p).convert("RGB") for p in row["original_images"]], max_side=448)
    else:
        with Image.open(row["image"]) as im:
            return [im.convert("RGB")]

    if len(imgs) == 1 and max(imgs[0].size) > 896:
        w, h = imgs[0].size
        s = 896.0 / max(w, h)
        nw = max(16, int(round((w * s) / 16.0)) * 16)
        nh = max(16, int(round((h * s) / 16.0)) * 16)
        imgs = [imgs[0].resize((nw, nh), Image.BICUBIC)]
    return imgs


def iter_vqa_cogt_images(benches: dict[str, list[dict]], data_root: Path, vsi_frames: int, rank: int, world: int):
    for bench, rows in benches.items():
        if bench == "vsi_official":
            vid_keys = sorted({(r["original"]["dataset"], r["original"]["scene_name"]) for r in rows})
            for ds, sc in vid_keys[rank::world]:
                yield from load_native_video_frames(
                    str(data_root / "vsi_official_data/native32_frames_384" / ds / sc),
                    n_frames=vsi_frames, jitter=0, max_side=384,
                )
        else:
            for row in rows[rank::world]:
                yield from vqa_images(bench, row, logp=bench in ("blink1901", "cvbench_full"))


_OPTION_LETTERS = "ABCDEF"  # CV-Bench counting questions can have six options.


def _infer_valid_letters(question: str, choices=None) -> list[str]:
    if choices:
        if not 2 <= len(choices) <= len(_OPTION_LETTERS):
            raise ValueError(f"Unsupported number of answer choices: {len(choices)}")
        return list(_OPTION_LETTERS[:len(choices)])
    found = [
        ch for ch in _OPTION_LETTERS
        if f"({ch})" in question or f"\n{ch}." in question or f" {ch}." in question or question.startswith(f"{ch}.")
    ]
    return found if len(found) >= 2 else ["A", "B", "C", "D"]


def _build_option_token_groups(tokenizer) -> dict[str, list[int]]:
    groups = {}
    for ch in _OPTION_LETTERS:
        tids = set()
        for s in (ch, f"({ch}", f" {ch}", ch.lower()):
            ids = tokenizer(s, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                tids.add(int(ids[0]))
        if not tids:
            raise ValueError(f"Tokenizer has no single-token representation for option {ch}")
        groups[ch] = sorted(tids)
    return groups


@torch.inference_mode()
def _next_token_option_scores(model, prefix, prompt_ids: list[int], view, option_tok_groups: dict[str, list[int]]) -> dict[str, float]:
    import torch.nn.functional as F
    from spatialwm_state.understanding.model import growing_cache

    step = torch.as_tensor([prompt_ids], dtype=torch.long, device=model.device)
    embeds, positions, slots = model.segment_inputs(prefix, step, view)
    hidden = model._language(embeds, positions, growing_cache(prefix.cache), slots, view)
    logp = F.log_softmax(model.text_encoder.lm_head(hidden[:, -1])[0].float(), dim=-1)
    return {
        letter: (float(logp[tids[0]].item()) if len(tids) == 1 else float(torch.logsumexp(logp[tids], dim=0).item()))
        for letter, tids in option_tok_groups.items()
    }


def _build_labeled_multi_prompt(model, grid, q_text: str) -> list[int]:
    from spatialwm_state.understanding.model import chat_segment

    prefix_tokens: list[int] = []
    for i, ntok in enumerate(model.image_tokens(grid), start=1):
        prefix_tokens.extend(model.tokenizer(f"Image {i}:\n", add_special_tokens=False)["input_ids"])
        prefix_tokens.extend(model.image_block(ntok))
        prefix_tokens.extend(model.tokenizer("\n", add_special_tokens=False)["input_ids"])
    q_ids, _ = chat_segment(model.tokenizer, q_text)
    return prefix_tokens + q_ids


@torch.inference_mode()
def eval_mcq_logp_fusion(model, bench: str, rows: list[dict], *, rank: int, world: int) -> dict[str, list[dict]] | None:
    """High-accuracy MCQ evaluation (separate multi-image panels >=448px + 2D/3D log-prob fusion)."""
    from cogt_v6_arch import cogt_memory_scope
    from spatialwm_state.understanding.model import chat_segment
    from spatialwm_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialwm_cogt_maps
    opt_groups = _build_option_token_groups(model.tokenizer)
    mine = rows[rank::world]
    t0 = time.monotonic()

    local_dir, local_cogt = [], []
    for idx, row in enumerate(mine):
        imgs = vqa_images(bench, row, logp=True)
        if bench == "mmsi_full" and len(imgs) >= 2:
            q_raw = clean_prompt(row["question"], mode="multi_image").rstrip()
        else:
            q_raw = row["question"]

        valid = _infer_valid_letters(q_raw, row.get("choices"))

        pix0, grid0 = model.vision_inputs([imgs[0]])
        pref = model.encode_prefix(pix0, grid0, hidden=False)
        pix, grid = model.vision_inputs(imgs)
        frames = torch.stack([dense_frame(im) for im in imgs], dim=0)
        if len(imgs) >= 2:
            prompt_ids = _build_labeled_multi_prompt(model, grid, q_raw)
        else:
            q_ids, _ = chat_segment(model.tokenizer, q_raw)
            prompt_ids = model.image_block(model.image_tokens(grid)[0]) + q_ids

        v_2d = model.build_clean_direct_view(pix, grid, images=frames, force_3d=False)
        with cogt_memory_scope(model, None):
            sc_2d = _next_token_option_scores(model, pref, prompt_ids, v_2d, opt_groups)
            pred_2d = max(valid, key=lambda c: sc_2d[c])

        if cogt_maps is None:
            local_dir.append(dict(row=row, pred=pred_2d, option_logp={c: sc_2d[c] for c in valid}))
            continue
        v_3d = model.build_clean_direct_view(pix, grid, images=frames, force_3d=True)
        pack = cogt_maps.pack(imgs, save_max_side=320)
        mem = model.encode_cogt_memory(
            v_3d, pack["maps"].float().to(device),
            extrinsics=pack["extrinsics"], intrinsics=pack["intrinsics"], scene_stats=pack["scene_stats"],
        )
        with cogt_memory_scope(model, mem):
            sc_3d = _next_token_option_scores(model, pref, prompt_ids, v_3d, opt_groups)
        pred_cogt = max(valid, key=lambda c: 0.5 * (sc_2d[c] + sc_3d[c]))

        local_dir.append(dict(row=row, pred=pred_2d, option_logp={c: sc_2d[c] for c in valid}))
        local_cogt.append(dict(row=row, pred=pred_cogt,
                               option_logp={c: 0.5 * (sc_2d[c] + sc_3d[c]) for c in valid}))
        if rank == 0 and ((idx + 1) % 20 == 0 or (idx + 1) == len(mine)):
            print(f"[{bench}] r0 {idx+1}/{len(mine)} dt={time.monotonic()-t0:.1f}s", flush=True)

    g_dir = _gather_shards(local_dir, rank, world)
    g_cogt = _gather_shards(local_cogt, rank, world)
    if rank == 0 and g_dir is not None and g_cogt is not None:
        return {"direct": g_dir, "cogt": g_cogt}
    return None


@torch.inference_mode()
def eval_non_vsi(
    model, bench: str, rows: list[dict], *, arm_name: str, is_3d: bool, use_3d_hint: bool, rank: int, world: int
) -> list[dict] | None:
    from cogt_v6_arch import cogt_memory_scope, format_cogt_3d_hint
    from spatialwm_state.understanding.model import chat_segment
    from spatialwm_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialwm_cogt_maps if is_3d else None
    max_tok = 32
    t0 = time.monotonic()

    local = []
    mine = rows[rank::world]
    for idx, row in enumerate(mine):
        imgs = vqa_images(bench, row, logp=False)
        if bench == "mmsi_full":
            if len(row.get("original_images") or []) >= 2:
                q = clean_prompt(row["question"], mode="multi_image").rstrip() + "\nAnswer with the option's letter from the given choices directly."
            else:
                q = row["question"].rstrip() + "\nAnswer with the option's letter from the given choices directly."
        else:
            q = row["question"]

        pix0, grid0 = model.vision_inputs([imgs[0]])
        pref = model.encode_prefix(pix0, grid0, hidden=False)
        pix, grid = model.vision_inputs(imgs)
        frames = torch.stack([dense_frame(im) for im in imgs], dim=0)
        blocks = []
        for ntok in model.image_tokens(grid):
            blocks.extend(model.image_block(ntok))

        pack = None
        if is_3d:
            v = model.build_clean_direct_view(pix, grid, images=frames, force_3d=True)
            pack = cogt_maps.pack(imgs, save_max_side=320)
            mem = model.encode_cogt_memory(
                v, pack["maps"].float().to(device),
                extrinsics=pack["extrinsics"], intrinsics=pack["intrinsics"], scene_stats=pack["scene_stats"],
            )
        else:
            v = model.build_clean_direct_view(pix, grid, images=frames, force_3d=False)
            mem = None

        q_use = (format_cogt_3d_hint(pack, source="mindcube", n_views=len(imgs)) + q) if (use_3d_hint and pack is not None and bench == "mmsi_full" and len(imgs) >= 2) else q
        q_ids, _ = chat_segment(model.tokenizer, q_use)
        with cogt_memory_scope(model, mem):
            pred = model.generate(pref, [blocks + q_ids], view=v, max_new_tokens=max_tok)[0]
        local.append(dict(row=row, pred=pred))
        if rank == 0 and ((idx + 1) % 40 == 0 or (idx + 1) == len(mine)):
            print(f"[{bench} {arm_name}] r0 {idx+1}/{len(mine)} dt={time.monotonic()-t0:.1f}s", flush=True)

    return _gather_shards(local, rank, world)


@torch.inference_mode()
def eval_vsi(
    model, rows: list[dict], data_root: Path, *, arm_name: str, is_3d: bool, vsi_frames: int, use_3d_hint: bool, rank: int, world: int
) -> list[dict] | None:
    from cogt_v6_arch import cogt_memory_scope, format_cogt_3d_hint
    from spatialwm_state.understanding.model import chat_segment
    from spatialwm_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialwm_cogt_maps if is_3d else None
    vsi_nat_root = data_root / "vsi_official_data/native32_frames_384"
    by_vid = defaultdict(list)
    for r in rows:
        orig = r["original"]
        by_vid[(orig["dataset"], orig["scene_name"])].append(r)

    vid_keys = sorted(by_vid.keys())
    my_vids = vid_keys[rank::world]
    t0 = time.monotonic()
    local = []

    for v_idx, (ds, sc) in enumerate(my_vids):
        imgs = load_native_video_frames(str(vsi_nat_root / ds / sc), n_frames=vsi_frames, jitter=0, max_side=384)
        pix0, grid0 = model.vision_inputs([imgs[0]])
        pref = model.encode_prefix(pix0, grid0, hidden=False)
        pix, grid = model.vision_inputs(imgs)
        frames = torch.stack([dense_frame(im) for im in imgs], dim=0)
        blocks = []
        for ntok in model.image_tokens(grid):
            blocks.extend(model.image_block(ntok))

        pack = None
        if is_3d:
            v = model.build_clean_direct_view(pix, grid, images=frames, force_3d=True)
            pack = cogt_maps.pack(imgs, save_max_side=320)
            mem = model.encode_cogt_memory(
                v, pack["maps"].float().to(device),
                extrinsics=pack["extrinsics"], intrinsics=pack["intrinsics"], scene_stats=pack["scene_stats"],
            )
        else:
            v = model.build_clean_direct_view(pix, grid, images=frames, force_3d=False)
            mem = None

        hint = format_cogt_3d_hint(pack, source="vsi", n_views=len(imgs)) if (use_3d_hint and pack is not None) else ""
        with cogt_memory_scope(model, mem):
            for row in by_vid[(ds, sc)]:
                q = hint + clean_prompt(row["question"], mode="vsi_native")
                q_ids, _ = chat_segment(model.tokenizer, q)
                pred = model.generate(pref, [blocks + q_ids], view=v, max_new_tokens=32)[0]
                local.append(dict(row=row, pred=pred))
        if rank == 0 and ((v_idx + 1) % 3 == 0 or (v_idx + 1) == len(my_vids)):
            print(f"[vsi_official {arm_name}] r0 vid {v_idx+1}/{len(my_vids)} ({len(local)} qs) dt={time.monotonic()-t0:.1f}s", flush=True)

    return _gather_shards(local, rank, world)


def _manifest_image(root: Path, value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    local = root / path
    return str((local if local.is_file() or not path.is_file() else path).resolve())


def load_benchmark_rows(bench: str, data_root: Path) -> list[dict]:
    """Load VQA benchmark manifests cleanly from `data_root` without internal paths."""
    if bench == "vsi_official":
        vsi_dir = data_root / "vsi_official_data"
        return [json.loads(l) for l in (vsi_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if bench == "cvbench_full":
        cv_dir = data_root / "cvbench_full_data"
        rows = [json.loads(l) for l in (cv_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
        for r in rows:
            r["image"] = _manifest_image(cv_dir, r["image"])
        return rows
    if bench == "mmsi_full":
        m_dir = data_root / "easi_all_images/mmsi_bench"
        rows = [json.loads(l) for l in (m_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
        for r in rows:
            if r.get("image"):
                r["image"] = _manifest_image(m_dir, r["image"])
            if r.get("original_images"):
                r["original_images"] = [_manifest_image(m_dir, img) for img in r["original_images"]]
                if not r.get("image") and len(r["original_images"]) == 1:
                    r["image"] = r["original_images"][0]
        return rows
    if bench == "blink1901":
        return load_blink(data_root / "blink")
    raise ValueError(f"Unsupported benchmark {bench!r}")


def limit_rows(bench: str, rows: list[dict], limit: int) -> list[dict]:
    if bench != "vsi_official":
        return rows[:limit]
    videos = sorted({(r["original"]["dataset"], r["original"]["scene_name"]) for r in rows})[:limit]
    selected = set(videos)
    return [r for r in rows if (r["original"]["dataset"], r["original"]["scene_name"]) in selected]


def scoring_protocol(bench: str, arm: str, hint: bool) -> dict:
    if bench in ("cvbench_full", "blink1901"):
        return {
            "decoder": "option_log_probability",
            "direct_weight": 1.0 if arm == "direct" else 0.5,
            "geometry_weight": 0.0 if arm == "direct" else 0.5,
            "geometric_prompt": False,
        }
    return {
        "decoder": "generate",
        "geometry_conditioned": arm == "cogt",
        "geometric_prompt": bool(hint and arm == "cogt" and bench in ("vsi_official", "mmsi_full")),
    }


def prediction_record(item: dict) -> dict:
    row = item["row"]
    fields = ("key", "id", "uid", "question_id", "idx", "category")
    data = {k: row[k] for k in fields if k in row}
    if not any(k in data for k in fields[:-1]):
        import hashlib
        canonical = json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
        data["row_sha256"] = hashlib.sha256(canonical).hexdigest()
    data["answer"] = item["pred"]
    if "option_logp" in item:
        data["option_logp"] = item["option_logp"]
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--benches", type=str, default="cvbench_full,mmsi_full,blink1901,vsi_official")
    ap.add_argument("--arms", type=str, default="direct,cogt")
    ap.add_argument("--vsi-frames", type=int, default=32)
    ap.add_argument("--use-3d-hint", action="store_true")
    ap.add_argument("--rank", type=int, default=-1)
    ap.add_argument("--world", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save-predictions", action="store_true",
                    help="Include per-question predictions and option log probabilities in the report")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions (or VSI videos) for a smoke test")
    add_cogt_arguments(ap)
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()

    rank = args.rank if args.rank >= 0 else int(os.environ.get("RANK", "0"))
    world = args.world if args.world > 0 else int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    bench_list = [x.strip() for x in args.benches.split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not bench_list or len(set(bench_list)) != len(bench_list):
        ap.error("Select each benchmark exactly once")
    if not arm_list or len(set(arm_list)) != len(arm_list) or set(arm_list) - {"direct", "cogt"}:
        ap.error("--arms must be direct, cogt, or direct,cogt")
    if not 0 <= rank < world:
        ap.error("Expected 0 <= rank < world")
    if args.vsi_frames < 1:
        ap.error("--vsi-frames must be positive")
    stem = "vqa_eval" if args.limit is None else f"vqa_eval_limit{args.limit}"
    out_path = args.out or (paths.release_root / "reports" / f"{stem}.json")
    benches = {b: load_benchmark_rows(b, args.data_root) for b in bench_list}
    if args.limit is not None:
        if args.limit < 1:
            ap.error("--limit must be positive")
        benches = {b: limit_rows(b, rows, args.limit) for b, rows in benches.items()}

    if any(not rows for rows in benches.values()):
        ap.error("A selected benchmark has no examples")
    if "cvbench_full" in benches:
        validate_cvbench(benches["cvbench_full"], smoke=args.limit is not None)
    for bench in bench_list:
        if bench in ("cvbench_full", "vsi_official"):
            _load_scorer(bench, args.data_root)
    _init_workers(rank, world)
    try:
        _run(args, paths, benches, bench_list, arm_list, out_path, rank, world, local_rank)
    finally:
        if world > 1:
            torch.distributed.destroy_process_group()


def _run(args, paths, benches, bench_list, arm_list, out_path, rank, world, local_rank):
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    cogt_maps = None
    if "cogt" in arm_list:
        cache_dir = default_cache_dir(paths, args.cogt_maps)
        prepare_missing_maps(
            iter_vqa_cogt_images(benches, args.data_root, args.vsi_frames, rank, world),
            cache_dir, paths, args.generation_python,
        )
        cogt_maps = CoGTMaps(cache_dir)
    model = load_understanding_cogt(device=device, paths=paths, strict_tf_version=True)
    model._spatialwm_cogt_maps = cogt_maps
    results = {"understanding_pt": str(paths.understanding_pt), "vsi_frames": args.vsi_frames, "arms": {}}
    if args.limit is not None:
        results["smoke_test"] = True
        results["limit"] = args.limit

    def record(arm, benchmark, rows):
        if len(rows) != len(benches[benchmark]):
            raise ValueError(f"{benchmark}: expected {len(benches[benchmark])} predictions, received {len(rows)}")
        score = score_official(benchmark, rows, args.data_root, smoke=args.limit is not None)
        results["arms"].setdefault(arm, {})[benchmark] = score
        results.setdefault("protocols", {}).setdefault(arm, {})[benchmark] = scoring_protocol(
            benchmark, arm, args.use_3d_hint)
        if args.save_predictions:
            results.setdefault("predictions", {}).setdefault(arm, {})[benchmark] = [
                prediction_record(item) for item in rows
            ]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"VQA_DONE {arm} {benchmark}: {json.dumps(score)}", flush=True)

    logp_benches = [b for b in ("blink1901", "cvbench_full") if b in bench_list]
    for lb in logp_benches:
        res_lb = eval_mcq_logp_fusion(model, lb, benches[lb], rank=rank, world=world)
        if rank == 0 and res_lb is not None:
            for arm_k in arm_list:
                record(arm_k, lb, res_lb[arm_k])
    for arm in arm_list:
        is_3d = arm == "cogt"
        for b in bench_list:
            if b in logp_benches:
                continue
            if b == "vsi_official":
                out_rows = eval_vsi(model, benches[b], args.data_root, arm_name=arm, is_3d=is_3d, vsi_frames=args.vsi_frames, use_3d_hint=(args.use_3d_hint and is_3d), rank=rank, world=world)
            else:
                out_rows = eval_non_vsi(model, b, benches[b], arm_name=arm, is_3d=is_3d, use_3d_hint=(args.use_3d_hint and is_3d), rank=rank, world=world)
            if rank == 0 and out_rows is not None:
                record(arm, b, out_rows)


if __name__ == "__main__":
    main()
