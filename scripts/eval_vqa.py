#!/usr/bin/env python3
"""Official Spatial Reasoning Evaluation (CV-Bench, VSI-Bench, MMSI-Bench, BLINK) on merged SpatialWorld-R1.

Evaluates `understanding/imago_understanding_final_merged.pt` via `load_understanding_cogt()`
under `transformers==4.57.5` for both Direct (2D DINOv3 SGF) and CoGT (four-step geometry from the shared H3 DiT).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1.cogt import CoGTMaps, add_cogt_arguments, default_cache_dir, prepare_missing_maps
from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.understanding import load_understanding_cogt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blink_val import load_blink, score_blink


def _gather_shards(local: list[dict], shard_dir: Path, tag: str, rank: int, world: int) -> list[dict] | None:
    if world <= 1:
        return local
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp = shard_dir / f"{tag}.r{rank:02d}.tmp"
    sp = shard_dir / f"{tag}.r{rank:02d}.json"
    tmp.write_text(json.dumps(local))
    tmp.replace(sp)
    if rank != 0:
        return None
    while not all((shard_dir / f"{tag}.r{r:02d}.json").is_file() for r in range(world)):
        time.sleep(0.5)
    out = []
    for r in range(world):
        out.extend(json.loads((shard_dir / f"{tag}.r{r:02d}.json").read_text()))
    return out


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


def score_official(bench: str, rows: list[dict], data_root: Path) -> dict:
    if bench == "blink1901":
        return score_blink(rows)

    from spatialworld_r1_state.understanding.spatial_vqa import score_vqa_prediction
    from cogt_cvbench_score import load_official as load_cv, score as cv_score, summarize as cv_sum
    from cogt_vsi_score import load_official as load_vsi, score as vsi_score, summarize as vsi_sum

    if bench == "cvbench_full":
        scorer = load_cv(data_root / "cvbench_full_data/official_evaluator")
        offs = [cv_score(scorer, x["row"], x["pred"])[1] for x in rows]
        s_cv = cv_sum(scorer, offs)
        return dict(
            n=len(rows),
            official_pct=round(float(s_cv["official_source_balanced_pct"] or s_cv["micro_pct"]), 2),
            micro_pct=round(float(s_cv["micro_pct"]), 2),
        )
    if bench == "mmsi_full":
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
        scorer = load_vsi(data_root / "vsi_official_data/official_evaluator")
        offs = [vsi_score(scorer, x["row"]["original"], x["pred"])[1] for x in rows]
        s_vsi = vsi_sum(scorer, offs)
        return dict(
            n=len(rows),
            macro_pct=round(float(s_vsi["official_macro_pct"] or s_vsi["micro_pct"]), 2),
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


def _infer_valid_letters(question: str) -> list[str]:
    found = [ch for ch in ("A", "B", "C", "D", "E") if f"({ch})" in question or f"\n{ch}." in question or f" {ch}." in question]
    return found if len(found) >= 2 else ["A", "B", "C", "D"]


def _build_option_token_groups(tokenizer) -> dict[str, list[int]]:
    groups = {}
    for ch in ("A", "B", "C", "D", "E"):
        tids = set()
        for s in (ch, f"({ch}", f" {ch}", ch.lower()):
            ids = tokenizer(s, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                tids.add(int(ids[0]))
        groups[ch] = sorted(tids)
    return groups


@torch.inference_mode()
def _next_token_option_scores(model, prefix, prompt_ids: list[int], view, option_tok_groups: dict[str, list[int]]) -> dict[str, float]:
    import torch.nn.functional as F
    from spatialworld_r1_state.understanding.model import growing_cache

    step = torch.as_tensor([prompt_ids], dtype=torch.long, device=model.device)
    embeds, positions, slots = model.segment_inputs(prefix, step, view)
    hidden = model._language(embeds, positions, growing_cache(prefix.cache), slots, view)
    logp = F.log_softmax(model.text_encoder.lm_head(hidden[:, -1])[0].float(), dim=-1)
    return {
        letter: (float(logp[tids[0]].item()) if len(tids) == 1 else float(torch.logsumexp(logp[tids], dim=0).item()))
        for letter, tids in option_tok_groups.items()
    }


def _build_labeled_multi_prompt(model, grid, q_text: str) -> list[int]:
    from spatialworld_r1_state.understanding.model import chat_segment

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
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialworld_r1_cogt_maps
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

        if bench == "blink1901" and row.get("choices"):
            valid = list("ABCD"[:len(row["choices"])])
        else:
            valid = _infer_valid_letters(q_raw)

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
            local_dir.append(dict(row=row, pred=pred_2d))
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

        local_dir.append(dict(row=row, pred=pred_2d))
        local_cogt.append(dict(row=row, pred=pred_cogt))
        if rank == 0 and ((idx + 1) % 20 == 0 or (idx + 1) == len(mine)):
            print(f"[{bench}] r0 {idx+1}/{len(mine)} dt={time.monotonic()-t0:.1f}s", flush=True)

    shard_dir = Path(os.environ.get("SPATIALWORLD_R1_SHARD_DIR", "/tmp/spatialworld_r1_vqa_shards"))
    g_dir = _gather_shards(local_dir, shard_dir, f"{bench}_direct", rank, world)
    g_cogt = _gather_shards(local_cogt, shard_dir, f"{bench}_cogt", rank, world)
    if rank == 0 and g_dir is not None and g_cogt is not None:
        return {"direct": g_dir, "cogt": g_cogt}
    return None


@torch.inference_mode()
def eval_non_vsi(
    model, bench: str, rows: list[dict], *, arm_name: str, is_3d: bool, use_3d_hint: bool, rank: int, world: int
) -> list[dict] | None:
    from cogt_v6_arch import cogt_memory_scope, format_cogt_3d_hint
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialworld_r1_cogt_maps if is_3d else None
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
            proc_res = 392 if len(imgs) > 1 else 504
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

    return _gather_shards(local, Path(os.environ.get("SPATIALWORLD_R1_SHARD_DIR", "/tmp/spatialworld_r1_vqa_shards")), f"{bench}_{arm_name}", rank, world)


@torch.inference_mode()
def eval_vsi(
    model, rows: list[dict], data_root: Path, *, arm_name: str, is_3d: bool, vsi_frames: int, use_3d_hint: bool, rank: int, world: int
) -> list[dict] | None:
    from cogt_v6_arch import cogt_memory_scope, format_cogt_3d_hint
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.train import dense_frame

    device = model.device
    model._cogt_task = "qa"
    cogt_maps = model._spatialworld_r1_cogt_maps if is_3d else None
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

    return _gather_shards(local, Path(os.environ.get("SPATIALWORLD_R1_SHARD_DIR", "/tmp/spatialworld_r1_vqa_shards")), f"vsi_{arm_name}", rank, world)


def load_benchmark_rows(bench: str, data_root: Path) -> list[dict]:
    """Load VQA benchmark manifests cleanly from `data_root` without internal paths."""
    if bench == "vsi_official":
        vsi_dir = data_root / "vsi_official_data"
        return [json.loads(l) for l in (vsi_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if bench == "cvbench_full":
        cv_dir = data_root / "cvbench_full_data"
        rows = [json.loads(l) for l in (cv_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
        for r in rows:
            if not Path(r["image"]).is_file() and (cv_dir / r["image"]).is_file():
                r["image"] = str((cv_dir / r["image"]).resolve())
        return rows
    if bench == "mmsi_full":
        m_dir = data_root / "easi_all_images/mmsi_bench"
        rows = [json.loads(l) for l in (m_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
        for r in rows:
            if not Path(r["image"]).is_file() and (m_dir / r["image"]).is_file():
                r["image"] = str((m_dir / r["image"]).resolve())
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
    out_path = args.out or (paths.release_root / "reports/vqa_eval.json")
    benches = {b: load_benchmark_rows(b, args.data_root) for b in bench_list}
    if args.limit is not None:
        if args.limit < 1:
            ap.error("--limit must be positive")
        benches = {b: limit_rows(b, rows, args.limit) for b, rows in benches.items()}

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
    model._spatialworld_r1_cogt_maps = cogt_maps
    results = {"understanding_pt": str(paths.understanding_pt), "vsi_frames": args.vsi_frames, "arms": {}}
    logp_benches = [b for b in ("blink1901", "cvbench_full") if b in bench_list]
    for lb in logp_benches:
        res_lb = eval_mcq_logp_fusion(model, lb, benches[lb], rank=rank, world=world)
        if rank == 0 and res_lb is not None:
            for arm_k in arm_list:
                if arm_k in res_lb:
                    sc = score_official(lb, res_lb[arm_k], args.data_root)
                    results["arms"].setdefault(arm_k, {})[lb] = sc
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(results, indent=2) + "\n")
                    print(f"VQA_DONE {arm_k} {lb}: {json.dumps(sc)}", flush=True)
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
                sc = score_official(b, out_rows, args.data_root)
                results["arms"].setdefault(arm, {})[b] = sc
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(results, indent=2) + "\n")
                print(f"VQA_DONE {arm} {b}: {json.dumps(sc)}", flush=True)


if __name__ == "__main__":
    main()
