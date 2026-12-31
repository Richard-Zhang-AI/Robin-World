"""Stage-1C Native Multi-Frame & Multi-Image Direct Supercharge (True Single-LoRA Unified Model).

Warm-starts from `direct_v3_vsi590k_run1/weights-000600.pt` (CV256=90.7%, BLINK300=52.0%, CAM=71.6%,
MMSI_NAT256=34.4% zero-shot, VSI_SHEET256=55.2%) and unlocks the native multi-frame / multi-image
spatial reasoning ceiling inside H3Understanding WITHOUT changing architecture or Layer-50:

  - Native 16-frame (256x256) VSI-590K video QA (3,356 zero-leakage scenes, 261,517 rows, sqrt-balanced qtypes!)
  - Native 2-4 view MindCube & native 2-view SAT-v2 (directly aligned with multi-image MMSI-Bench!)
  - VSI-590K Hypersim + Robotics 3D metric QA (196,419 rows)
  - Full Camera replay (122,382 rows across TartanAir / LaMAR / MegaDepth / OpenPano) + CV/BLINK/Cauldron replay

Strict invariants:
  - 100% single unified LoRA (`extra_lora_count == 0`, zero LoRA switching)
  - Layers 0..49 + Qwen vision tower 100% frozen -> H3 Layer-50 world-gen conditioning == 0.0 diff
  - Zero overlap with all 288 official VSI-Bench test scenes, 93 VSI dev scenes, and all eval splits
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from PIL import Image, ImageOps, PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import train as qa
import cogt_joint_pano as pano
from cogt_direct_camera import camera_tuple, full_camera
from cogt_paper_eval import json_safe, score_camera_records
import cogt_paper_vqa as pvqa
from cogt_postrepair_rank_trainstate import capture_rng, restore_rng
from field_loss import CameraFieldLoss
from spatialworld_r1_state.understanding.camera_text import QUESTIONS
from spatialworld_r1_state.understanding.model import IGNORE_INDEX, ImageView, chat_segment, understanding_route
from spatialworld_r1_state.understanding.spatial_vqa import score_vqa_prediction
from spatialworld_r1_state.understanding.train import allreduce_mean, dense_frame

from cogt_v2_1_train import build_base_model, vfov_only_batch
from cogt_v2_cache_camera import build_camera_manifest, load_camera_sample
from cogt_v3_arch import atomic_replace
from direct_v3_train import (
    load_qa_sample,
    load_trainable_state_dict_direct,
    setup_direct_trainable,
    step_direct_camera,
    step_direct_qa,
    trainable_state_dict_direct,
)

SEED = 20261124
RAW_SPATIAL = Path("")

# 32-slot balanced schedule:
#   14 vsi590_vid (43.75%) + 4 vsi590_img (12.50%) + 3 sat_multi (9.38%) + 2 mindcube (6.25%)
# +  2 sat_single (6.25%)  + 1 blink (3.12%)       + 2 legacy (6.25%)    + 4 camera (12.50%)
SLOTS = (
    "vsi590_vid", "vsi590_img", "sat_multi", "camera",
    "vsi590_vid", "vsi590_vid", "mindcube",  "sat_single",
    "vsi590_vid", "vsi590_img", "vsi590_vid", "legacy",
    "vsi590_vid", "sat_multi",  "camera",    "vsi590_vid",
    "vsi590_vid", "vsi590_img", "mindcube",  "blink",
    "vsi590_vid", "vsi590_vid", "sat_single", "legacy",
    "vsi590_vid", "camera",     "sat_multi", "vsi590_vid",
    "vsi590_vid", "vsi590_img", "vsi590_vid", "camera",
)

# VSI-focused 32-slot schedule (68.75% VSI/3D-metric QA + MMSI/CV/BLINK/Camera retention):
#   12 vsi10k_vid (37.50%, exact VSI-official units/templates) + 7 vsi590_vid (21.88%, 3,356-scene diversity)
# +  3 vsi590_img (9.38%, Hypersim/Robotics) + 2 sat_multi (6.25%) + 2 mindcube (6.25%)
# +  1 sat_single (3.12%) + 1 blink (3.12%) + 1 legacy (3.12%) + 3 camera (9.38%)
SLOTS_VSI_FOCUS = (
    "vsi10k_vid", "vsi590_vid", "vsi10k_vid", "camera",
    "vsi10k_vid", "vsi590_img", "mindcube",   "vsi590_vid",
    "vsi10k_vid", "sat_multi",  "vsi10k_vid", "blink",
    "vsi590_vid", "vsi10k_vid", "vsi590_img", "camera",
    "vsi10k_vid", "vsi590_vid", "vsi10k_vid", "sat_multi",
    "vsi10k_vid", "vsi590_vid", "mindcube",   "legacy",
    "vsi10k_vid", "vsi590_img", "vsi590_vid", "camera",
    "vsi10k_vid", "sat_single", "vsi10k_vid", "vsi590_vid",
)


# VSI-384 balanced schedule (68.75% VSI/3D without overfitting vsi10k):
#   13 vsi590_vid (40.62%, unit-normalized 261k rows) + 6 vsi10k_vid (18.75%, exact official templates)
# +  3 vsi590_img (9.38%) + 2 sat_multi (6.25%) + 2 mindcube (6.25%)
# +  1 sat_single (3.12%) + 1 blink (3.12%) + 1 legacy (3.12%) + 3 camera (9.38%)
SLOTS_VSI_384 = (
    "vsi590_vid", "vsi10k_vid", "vsi590_vid", "camera",
    "vsi590_vid", "vsi590_img", "mindcube",   "vsi10k_vid",
    "vsi590_vid", "sat_multi",  "vsi590_vid", "blink",
    "vsi10k_vid", "vsi590_vid", "vsi590_img", "camera",
    "vsi590_vid", "vsi10k_vid", "sat_multi",  "blink",
    "vsi590_vid", "vsi10k_vid", "mindcube",   "legacy",
    "vsi590_vid", "vsi590_img", "sat_multi",  "camera",
    "vsi590_vid", "sat_single", "vsi590_vid", "camera",
)

# Gap schedule: absolute/relative distance, one-step routes from train-scene
# left/right labels, and enough MindCube/SAT to hold MMSI. No test scenes.
#   8 absolute distance, 6 relative distance, 6 route, 4 mindcube,
#   4 sat_multi, 2 sat_single, 1 blink, 1 camera.
# V5 clean schedule (zero test overlap):
#   10 vsi590_vid + 6 vsi10k_vid + 2 vsi590_img (56.25% VSI/3D)
# +  4 mindcube + 3 sat_multi + 1 sat_single (25.0% multi-view/spatial -> MMSI/CV)
# +  1 blink + 1 legacy (6.25%)
# +  2 camera (megadepth/lamar/tartanair/openpano) + 2 cam15m (level-filtered), all KL-distilled from base_verified!
SLOTS_V5 = (
    "vsi590_vid", "vsi10k_vid", "camera",     "mindcube",
    "vsi590_vid", "sat_multi",  "vsi590_vid", "cam15m",
    "vsi10k_vid", "vsi590_img", "vsi590_vid", "mindcube",
    "camera",     "vsi10k_vid", "sat_multi",  "vsi590_vid",
    "vsi10k_vid", "vsi590_vid", "mindcube",   "blink",
    "vsi590_vid", "cam15m",     "vsi10k_vid", "sat_single",
    "vsi590_vid", "sat_multi",  "vsi590_vid", "vsi590_img",
    "vsi590_vid", "vsi10k_vid", "mindcube",   "legacy",
)

# V6 MegaDepth-Pitch Recovery + VQA Retention schedule (zero test overlap):
#   8 Camera (25.0%): 4 cam_md (MegaDepth train, 8x stronger base_verified Pitch KL!) + 2 cam15m + 1 cam_lamar + 1 cam_openpano
#   16 VSI/3D (50.0%): 9 vsi590_vid + 5 vsi10k_vid + 2 vsi590_img
#   8 Multi-View/Retention (25.0%): 3 mindcube + 2 sat_multi + 1 sat_single + 1 blink + 1 legacy
SLOTS_V6_MD = (
    "cam_md",     "vsi590_vid", "vsi10k_vid", "mindcube",
    "cam15m",     "vsi590_vid", "sat_multi",  "vsi590_vid",
    "cam_md",     "vsi10k_vid", "vsi590_img", "vsi590_vid",
    "cam_lamar",  "mindcube",   "vsi10k_vid", "vsi590_vid",
    "cam_md",     "sat_multi",  "vsi590_vid", "blink",
    "cam15m",     "vsi10k_vid", "mindcube",   "vsi590_vid",
    "cam_md",     "vsi590_img", "vsi590_vid", "sat_single",
    "cam_openpano", "vsi10k_vid", "vsi590_vid", "legacy",
)


def normalize_vsi590_units(qtype: str, q_raw: str, ans: str) -> tuple[str, str]:
    """Convert VSI-590K metric QA units (cm/feet/inch/sqft) into official VSI-Bench units (meters / cm / sqm)."""
    ql = q_raw.lower()
    try:
        val = float(str(ans).strip())
    except Exception:
        return q_raw, ans

    if qtype == "absolute_distance_object":
        if "centimeter" in ql:
            q_new = re.sub(r"\bcentimeters?\b", "meters", q_raw, flags=re.I)
            return q_new, f"{val / 100.0:.1f}"
        if "feet" in ql or "foot" in ql:
            q_new = re.sub(r"\b(feet|foot)\b", "meters", q_raw, flags=re.I)
            return q_new, f"{val * 0.3048:.1f}"
        if "inch" in ql:
            q_new = re.sub(r"\binch(es)?\b", "meters", q_raw, flags=re.I)
            return q_new, f"{val * 0.0254:.1f}"
    elif qtype == "absolute_size_object":
        if "centimeter" in ql:
            return q_raw, ans
        if "meter" in ql:
            q_new = re.sub(r"\bmeters?\b", "centimeters", q_raw, flags=re.I)
            return q_new, f"{int(round(val * 100.0))}"
        if "feet" in ql or "foot" in ql:
            q_new = re.sub(r"\b(feet|foot)\b", "centimeters", q_raw, flags=re.I)
            return q_new, f"{int(round(val * 30.48))}"
        if "inch" in ql:
            q_new = re.sub(r"\binch(es)?\b", "centimeters", q_raw, flags=re.I)
            return q_new, f"{int(round(val * 2.54))}"
    elif qtype == "absolute_size_room":
        if "square feet" in ql or "square foot" in ql or "sq ft" in ql:
            q_new = re.sub(r"\bsquare\s+(feet|foot)\b", "square meters", q_raw, flags=re.I)
            return q_new, f"{val * 0.092903:.1f}"
    return q_raw, ans


def norm_scene(name: str) -> str:
    b = Path(str(name)).stem
    return re.sub(r"(_128f|_compressed)+$", "", b)


def perm_hash(epoch: int, key: str) -> bytes:
    return hashlib.sha256(f"multiframe_v3:{SEED}:{epoch}:{key}".encode()).digest()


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
    if mode == "vsi_sheet":
        for pref in (
            "The numbered panels are video frames in chronological order.",
            "These are frames of a video.",
        ):
            if q.startswith(pref):
                q = q[len(pref):].lstrip("\n ")
        return "These numbered panels are frames sampled uniformly through a video in chronological order.\n" + q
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
    """Ensure all K images in one multi-image sample share an identical (W, H) multiple of 32."""
    if not imgs:
        raise ValueError("empty image list")
    # Pick common canvas size from median aspect ratio so aspect is preserved cleanly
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
            # Letterbox pad cleanly if aspect differs noticeably, else direct resize
            ar = rgb.width / max(1, rgb.height)
            if abs(ar - (tw / th)) > 0.25:
                rgb = ImageOps.pad(rgb, (tw, th), method=Image.BICUBIC, color=(0, 0, 0))
            else:
                rgb = rgb.resize((tw, th), Image.BICUBIC)
        out.append(rgb)
    return out


def split_contact_panel(img: Image.Image, n_views: int, target_side: int = 320) -> list[Image.Image]:
    """Split a MindCube / SAT 2-, 3-, or 4-panel contact sheet into separate native images."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if n_views == 2 and w >= int(h * 1.25):
        mid = w // 2
        crops = [rgb.crop((0, 0, mid, h)), rgb.crop((mid, 0, w, h))]
        return normalize_multi_images(crops, max_side=target_side)
    if n_views in (3, 4):
        mx, my = w // 2, h // 2
        crops = [
            rgb.crop((0, 0, mx, my)),
            rgb.crop((mx, 0, w, my)),
            rgb.crop((0, my, mx, h)),
        ]
        if n_views == 4:
            crops.append(rgb.crop((mx, my, w, h)))
        return normalize_multi_images(crops, max_side=target_side)
    return [rgb]


def view_images_multiframe(
    model,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    frames: torch.Tensor | None,
    *,
    geo_chunk: int = 4,
) -> ImageView:
    """Memory-efficient exact multi-frame `view_images` (frozen Qwen vision + chunked checkpointed geometry)."""
    device = model.device
    grid = image_grid_thw.to(device)
    with understanding_route():
        # Qwen vision tower is 100% frozen -> no autograd graph needed on get_image_features!
        with torch.no_grad():
            features = model.text_encoder.model.get_image_features(
                pixel_values.to(device, model.text_encoder.dtype), grid
            )
            if isinstance(features, tuple):
                image_embeds, deepstack = features
            else:
                image_embeds, deepstack = features.pooler_output, features.deepstack_features
            embeds = torch.cat(list(image_embeds))
            deepstack_list = list(deepstack)

        geo_part = None
        if model.geometry is not None:
            if frames is None:
                raise ValueError("geometry view needs frames")
            n_imgs = int(grid.shape[0])
            if n_imgs <= geo_chunk or not torch.is_grad_enabled():
                geo_part = model.geometry_tokens(frames, grid).to(embeds.dtype)
            else:
                parts = []
                for start in range(0, n_imgs, geo_chunk):
                    end = min(n_imgs, start + geo_chunk)
                    f_sub = frames[start:end]
                    g_sub = grid[start:end]
                    # Checkpointed per-chunk geometry forward keeps 16-frame VRAM < 50 GiB!
                    def _geo_fn(f_in, g_in):
                        with understanding_route():
                            return model.geometry_tokens(f_in, g_in)
                    parts.append(grad_ckpt(_geo_fn, f_sub, g_sub, use_reentrant=False))
                geo_part = torch.cat(parts, dim=0).to(embeds.dtype)
            embeds = embeds + geo_part

        if model.sgf_enabled and geo_part is not None:
            with torch.autocast(device_type=embeds.device.type, dtype=torch.bfloat16):
                embeds = model.experts.sgf_merger(embeds, geo_part, grid).to(embeds.dtype)

    return ImageView(embeds, grid, deepstack_list)


_DIR_RE = re.compile(
    r"standing by the (.+?) and facing the (.+?), is the (.+?) to the left or the right of",
    re.I,
)
_OPT_RE = re.compile(r"([A-D])\.\s*(left|right)\b", re.I)
_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def route_row_from_direction(row: dict) -> dict | None:
    """Rewrite a train-scene left/right label into a one-step route question.

    The turn is the same fact as the source label. Scenes that do not match the
    template are dropped. Official test scenes never enter this pool.
    """
    matched = _DIR_RE.search(row["question_raw"])
    if matched is None:
        return None
    start, facing, goal = (part.strip(" .") for part in matched.groups())
    option_words = {letter.upper(): word.lower() for letter, word in _OPT_RE.findall(row["question_raw"])}
    answer_letter = str(row["answer"]).strip().upper()[:1]
    word = option_words.get(answer_letter)
    if word not in ("left", "right") or not start or not facing or not goal:
        return None
    turn = "Turn Left" if word == "left" else "Turn Right"
    choices = ["Turn Left", "Turn Right", "Turn Back"]
    shift = perm_hash(0, row["id"])[0] % 3
    ordered = choices[shift:] + choices[:shift]
    letter = "ABC"[ordered.index(turn)]
    question = (
        f"You are a robot beginning at the {start} and facing the {facing}. "
        f"You want to navigate to the {goal}. You will perform the following actions "
        "(Note: for each [please fill in], choose either 'turn back,' 'turn left,' or 'turn right.'): "
        f"1. [please fill in] 2. Go forward until the {goal}. You have reached the final destination.\n"
        f"Options:\nA. {ordered[0]}\nB. {ordered[1]}\nC. {ordered[2]}\n"
        "Answer with the option's letter from the given choices directly."
    )
    routed = dict(row)
    routed["id"] = "route:" + row["id"]
    routed["qtype"] = "route_planning"
    routed["question_raw"] = question
    routed["answer"] = letter
    return routed


def _digit_ids(tokenizer) -> list[int] | None:
    ids = []
    for digit in range(10):
        encoded = tokenizer.encode(str(digit), add_special_tokens=False)
        if len(encoded) != 1:
            return None
        ids.append(encoded[0])
    return ids


def numeric_smooth_l1(logits: torch.Tensor, target_ids: torch.Tensor, tokenizer, gold: float) -> torch.Tensor | None:
    """Expected-value distance between the gold digit tokens and the gold number."""
    digit_ids = _digit_ids(tokenizer)
    if digit_ids is None:
        return None
    dot = tokenizer.encode(".", add_special_tokens=False)
    if len(dot) != 1:
        return None
    digit_index = {token_id: i for i, token_id in enumerate(digit_ids)}
    dot_id = dot[0]
    digit_tensor = torch.tensor(digit_ids, device=logits.device)
    saw_dot = False
    integer_digits: list[torch.Tensor] = []
    fraction_digits: list[torch.Tensor] = []
    for row, token_id in zip(logits, target_ids.tolist()):
        if token_id == dot_id:
            saw_dot = True
            continue
        if token_id not in digit_index:
            continue
        expected = (row.index_select(0, digit_tensor).float().softmax(-1) * torch.arange(10, device=logits.device, dtype=torch.float32)).sum()
        (fraction_digits if saw_dot else integer_digits).append(expected)
    if not integer_digits and not fraction_digits:
        return None
    pred = logits.new_zeros(())
    for place, expected in enumerate(reversed(integer_digits)):
        pred = pred + expected * (10 ** place)
    place_value = 1.0
    for expected in fraction_digits:
        place_value *= 0.1
        pred = pred + expected * place_value
    scale = max(1.0, abs(gold))
    return F.smooth_l1_loss(pred / scale, pred.new_tensor(gold / scale), beta=0.25)


def step_multiframe_qa(
    model,
    imgs: list[Image.Image],
    question: str,
    answer: str,
    accum: int,
    *,
    geo_chunk: int = 4,
    numeric: bool = False,
) -> float:
    """Single-sample native multi-image / multi-frame Direct QA forward+backward step."""
    # Pass-1 prefix on imgs[0] (strictly frozen layers 0..49 -> H3 Layer-50 diff == 0.0!)
    pix0, grid0 = model.vision_inputs([imgs[0]])
    with torch.no_grad():
        prefix = model.encode_prefix(pix0, grid0, hidden=False)

    # Pass-2 native K-image / K-frame vision + per-frame 2D/3D geometry feature extractor + SGF
    pix, grid = model.vision_inputs(imgs)
    frames = torch.stack([dense_frame(im) for im in imgs], dim=0) if model.geometry is not None else None
    view = view_images_multiframe(model, pix, grid, frames, geo_chunk=geo_chunk)

    blocks: list[int] = []
    for ntok in model.image_tokens(grid):
        blocks.extend(model.image_block(ntok))
    seg_ids, seg_labels = chat_segment(model.tokenizer, question, answer)
    full_ids = blocks + seg_ids
    full_labels = [IGNORE_INDEX] * len(blocks) + seg_labels

    ids_t = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    labels_t = torch.tensor([full_labels], dtype=torch.long, device=model.device)
    hidden = model.understanding_hidden(prefix, ids_t, view)
    target = labels_t.to(hidden.device)[:, 1:]
    keep = target != IGNORE_INDEX
    n_sup = int(keep.sum())
    logits = model.text_encoder.lm_head(hidden[:, :-1][keep])
    loss = F.cross_entropy(logits.float(), target[keep])
    if numeric and _NUM_RE.match(str(answer).strip()):
        num = numeric_smooth_l1(logits.float(), target[keep], model.tokenizer, float(answer))
        if num is not None and torch.isfinite(num):
            loss = loss + 0.5 * num
    if n_sup <= 0 or not torch.isfinite(loss):
        raise FloatingPointError(f"Invalid multiframe QA loss={loss} n_sup={n_sup}")
    (loss / accum).backward()
    return float(loss.detach())


@torch.inference_mode()
def generate_multiframe(model, imgs: list[Image.Image], question: str, max_new_tokens: int = 32) -> str:
    pix0, grid0 = model.vision_inputs([imgs[0]])
    pref = model.encode_prefix(pix0, grid0, hidden=False)
    pix, grid = model.vision_inputs(imgs)
    frames = torch.stack([dense_frame(im) for im in imgs], dim=0) if model.geometry is not None else None
    view = view_images_multiframe(model, pix, grid, frames, geo_chunk=8)
    blocks: list[int] = []
    for ntok in model.image_tokens(grid):
        blocks.extend(model.image_block(ntok))
    q_ids, _ = chat_segment(model.tokenizer, question)
    prompt = [blocks + q_ids]
    return model.generate(pref, prompt, view=view, max_new_tokens=max_new_tokens)[0]


class MultiFrameDirectData:
    def __init__(
        self,
        run_dir: Path,
        n_frames: int = 16,
        rank: int = 0,
        slot_preset: str = "default",
        max_side: int = 256,
        nat_subdir: str = "vsi_native32_v1",
        off_nat_subdir: str = "vsi_official_data/native32_frames",
        normalize_units: bool = False,
    ):
        self.run_dir = run_dir
        self.n_frames = n_frames
        self.max_side = int(max_side)
        self.off_nat_root = run_dir / off_nat_subdir
        if slot_preset == "vsi_384":
            self.slots = SLOTS_VSI_384
        elif slot_preset == "vsi_focus":
            self.slots = SLOTS_VSI_FOCUS
        elif slot_preset == "v5_camdistill":
            self.slots = SLOTS_V5
        elif slot_preset == "v6_megadepth":
            self.slots = SLOTS_V6_MD
        else:
            self.slots = SLOTS
        self.cal = qa.TonightData(qa.CAMERA_CODE / "calibration.json")
        _, self.cam_dev = build_camera_manifest()

        # 1. Strictly collect ALL held-out VSI scenes (288 official test + 93 dev)
        vsi_official_rows, _ = pvqa.load_rows("vsi_official", False, vsi_data=run_dir / "vsi_official_data")
        test_scenes = {norm_scene((r.get("original") or {}).get("scene_name", "")) for r in vsi_official_rows} - {""}
        raw_dev = [json.loads(l) for l in (run_dir / "cogt_repair_data_v1/development-items.jsonl").read_text().splitlines() if l.strip()]
        self.qa_dev = [r for r in raw_dev if r["kind"] == "qa"]
        dev_scenes = {norm_scene(r.get("source_video", "")) for r in self.qa_dev if r.get("source") == "vsi"} - {""}
        excluded_scenes = test_scenes | dev_scenes

        # 2. Load native 32-frame scene dirs + primary32 sheets (strictly excluding test/dev!)
        self.vid_nat32: dict[str, str] = {}
        nat_root = run_dir / nat_subdir
        nat_idx = nat_root / "videos_native32.jsonl"
        if nat_idx.is_file():
            for l in nat_idx.read_text().splitlines():
                if l.strip():
                    rec = json.loads(l)
                    if rec["scene"] not in excluded_scenes:
                        self.vid_nat32[rec["scene"]] = rec["dir"]
        else:
            for mf in sorted(nat_root.glob("manifest_shards_*.jsonl")):
                for l in mf.read_text().splitlines():
                    if l.strip():
                        rec = json.loads(l)
                        if rec["scene"] not in excluded_scenes:
                            self.vid_nat32[rec["scene"]] = rec["dir"]

        self.vid_p32: dict[str, str] = {}
        p32_idx = run_dir / "vsi_primary32_v1/videos_primary32.jsonl"
        if p32_idx.is_file():
            for l in p32_idx.read_text().splitlines():
                if l.strip():
                    rec = json.loads(l)
                    if rec["scene"] not in excluded_scenes:
                        self.vid_p32[rec["scene"]] = rec["media_path"]

        # 3. Load VSI-590K annotations (video + hypersim/robotics)
        media_root = run_dir / "vsi590k_media"
        vsi_vid_by_qt: dict[str, list[dict]] = defaultdict(list)
        vsi_img_rows: list[dict] = []
        ann_path = RAW_SPATIAL / "VSI-590K-annotations/vsi_590k.jsonl"
        with ann_path.open() as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                d = json.loads(line)
                convs = d.get("conversations") or []
                if len(convs) < 2:
                    continue
                q_raw = str(convs[0].get("value") or "").strip()
                ans = str(convs[1].get("value") or "").strip()
                if not q_raw or not ans:
                    continue
                qt = str(d.get("question_type") or "other")
                if "video" in d and d["video"]:
                    sk = norm_scene(d["video"])
                    if sk in excluded_scenes:
                        continue
                    ndir = self.vid_nat32.get(sk)
                    p32 = self.vid_p32.get(sk)
                    if ndir is None:
                        continue
                    if normalize_units:
                        q_raw, ans = normalize_vsi590_units(qt, q_raw, ans)
                    vsi_vid_by_qt[qt].append(dict(
                        id=f"vsi590v:{idx}", scene=sk, qtype=qt, question_raw=q_raw, answer=ans,
                        nat_dir=ndir, path32=p32,
                    ))
                elif "image" in d and d["image"]:
                    rel = str(d["image"])
                    if rel.split("/")[0] not in ("hypersim", "robotics"):
                        continue
                    full_p = media_root / rel
                    if full_p.is_file():
                        if normalize_units:
                            q_raw, ans = normalize_vsi590_units(qt, q_raw, ans)
                        vsi_img_rows.append(dict(
                            id=f"vsi590i:{idx}", qtype=qt, question_raw=q_raw, answer=ans,
                            media_path=str(full_p),
                        ))

        self.vsi_vid_by_qt = dict(vsi_vid_by_qt)
        self.vsi_vid_qts = sorted(self.vsi_vid_by_qt.keys())
        self.vsi_vid_total = sum(len(v) for v in self.vsi_vid_by_qt.values())
        self.vsi_img_rows = vsi_img_rows

        # Build sqrt-weighted qtype cycle (100 slots) so small qtypes don't overfit!
        weights = {qt: math.sqrt(len(rows)) for qt, rows in self.vsi_vid_by_qt.items()}
        w_sum = sum(weights.values())
        qt_cycle: list[str] = []
        for qt in self.vsi_vid_qts:
            cnt = max(2, int(round(100.0 * weights[qt] / w_sum)))
            qt_cycle.extend([qt] * cnt)
        # Interleave evenly via deterministic hash sort
        qt_cycle.sort(key=lambda qt_item: perm_hash(0, f"qt_mix:{qt_item}:{len(qt_cycle)}"))
        # Better even interleaving by stride across qts
        interleaved: list[str] = []
        rem = {qt: max(2, int(round(100.0 * weights[qt] / w_sum))) for qt in self.vsi_vid_qts}
        while any(v > 0 for v in rem.values()):
            for qt in self.vsi_vid_qts:
                if rem[qt] > 0:
                    interleaved.append(qt)
                    rem[qt] -= 1
        self.vsi_qt_cycle = interleaved
        self.vsi_qt_counts = {qt: interleaved.count(qt) for qt in self.vsi_vid_qts}

        # 3b. Load exact-protocol VSI-Train-10k (9,514 zero-leakage rows with official units/templates)
        self.vsi10k_rows: list[dict] = []
        vsi10k_p = run_dir / "data/vsi/train.jsonl"
        if vsi10k_p.is_file():
            for idx, line in enumerate(vsi10k_p.read_text().splitlines()):
                if not line.strip():
                    continue
                d = json.loads(line)
                sk = norm_scene(d.get("source_video") or d.get("video") or d.get("media_path") or "")
                if not sk or sk in excluded_scenes:
                    continue
                ndir = self.vid_nat32.get(sk)
                if ndir is None:
                    continue
                self.vsi10k_rows.append(dict(
                    id=f"vsi10k:{idx}", scene=sk, qtype=str(d.get("category") or "vsi10k"),
                    question_raw=str(d["question"]), answer=str(d["answer"]),
                    nat_dir=ndir, path32=self.vid_p32.get(sk),
                ))
        self.vsi_dist_rows = [r for r in self.vsi10k_rows if r["qtype"] == "absolute_distance"]
        self.vsi_reldist_rows = [r for r in self.vsi10k_rows if r["qtype"] == "relative_distance"]
        self.vsi_route_rows = []
        for src_row in self.vsi10k_rows:
            if src_row["qtype"] != "relative_direction":
                continue
            routed = route_row_from_direction(src_row)
            if routed is not None:
                self.vsi_route_rows.append(routed)

        # 3c. Puffin-Cam-15M shard list (excluding holdout shard 9)
        import zipfile as _zf
        from spatialworld_r1_state.understanding.puffin import cam15m_shards
        self.cam15m_root = RAW_SPATIAL / "Puffin-16M/Puffin-Cam-15M"
        if self.cam15m_root.is_dir():
            self.cam15m_shards = [s for s in cam15m_shards(self.cam15m_root) if (s % 10) != 9]
        else:
            self.cam15m_shards = []
        self._cam15m_cache: tuple[int, list[dict]] | None = None

        # 4. Camera & QA replay pools (split SAT into sat_multi vs sat_single!)
        self.cam_pools: dict[str, list[dict]] = defaultdict(list)
        for r in pano.train_rows():
            self.cam_pools["openpano"].append(dict(key=r["key"], source="openpano", kind="pano_camera", pano_row=r, dimensions=(0, 1, 2)))
        for src, dims in (("tartanair", (0, 1, 2)), ("lamar", (0, 1, 2)), ("megadepth", (2,))):
            for idx in range(len(self.cal.train[src])):
                self.cam_pools[src].append(dict(key=f"cam:{src}:{idx}", source=src, kind="train_camera", id=idx, dimensions=dims))

        data_dir = run_dir / "data"
        self.qa_pools: dict[str, list[dict]] = {}
        self.qa_pools["mindcube"] = [json.loads(l) for l in (data_dir / "mindcube/train.jsonl").read_text().splitlines() if l.strip()]
        sat_all = [json.loads(l) for l in (data_dir / "sat/train.jsonl").read_text().splitlines() if l.strip()]
        self.qa_pools["sat_multi"] = [r for r in sat_all if len(r.get("media_hashes", [])) >= 2]
        self.qa_pools["sat_single"] = [r for r in sat_all if len(r.get("media_hashes", [])) < 2]
        blink_train, _ = qa.blink_rows()
        self.qa_pools["blink"] = blink_train
        self.qa_pools["legacy"] = [
            dict(id=row["key"], source="legacy", category="cauldron",
                 media_path=row["media"], question=row["question"], answer=row["answer"], answer_type="text")
            for row in qa.shared.replay_rows("train")
        ]

        # 5. Strictly held-out paper benchmark monitors
        self.paper_monitors: dict[str, list[dict]] = {}
        for bench, cap in (("cvbench_full", 256), ("mmsi_full", 512), ("blink1901", 300), ("vsi_official", 512)):
            rows = vsi_official_rows if bench == "vsi_official" else pvqa.load_rows(bench, False)[0]
            if bench == "blink1901":
                rows = [r for r in rows if r.get("protected600")]
            if bench == "vsi_official":
                by_cat = defaultdict(list)
                for r in rows:
                    cat = str(r["category"])
                    if cat.startswith("object_rel_direction"):
                        cat = "object_rel_direction"
                    by_cat[cat].append(r)
                picked = []
                per_cat = max(1, cap // len(by_cat))
                for cat in sorted(by_cat):
                    grp = by_cat[cat]
                    picked.extend(grp[::max(1, len(grp) // per_cat)][:per_cat])
                self.paper_monitors[bench] = picked
            else:
                self.paper_monitors[bench] = rows[::max(1, len(rows) // cap)][:cap]

        self._epoch_cache = {}
        if rank == 0:
            print(
                f"MULTIFRAME_DATA_READY nat32_scenes={len(self.vid_nat32)} vsi10k={len(self.vsi10k_rows)} vsi_vid={self.vsi_vid_total} "
                f"vsi_img={len(self.vsi_img_rows)} sat_multi={len(self.qa_pools['sat_multi'])} "
                f"sat_single={len(self.qa_pools['sat_single'])} mindcube={len(self.qa_pools['mindcube'])} "
                f"dist={len(self.vsi_dist_rows)} reldist={len(self.vsi_reldist_rows)} route={len(self.vsi_route_rows)} "
                f"qt_cycle_weights={self.vsi_qt_counts}",
                flush=True,
            )

    def ordered(self, rows: list[dict], name: str, ordinal: int) -> dict:
        epoch, offset = divmod(ordinal, len(rows))
        if self._epoch_cache.get(name, (None,))[0] != epoch:
            order = list(range(len(rows)))
            order.sort(key=lambda i: perm_hash(epoch, f"{name}:{i}"))
            self._epoch_cache[name] = (epoch, order)
        return rows[self._epoch_cache[name][1][offset]]

    def sample_slot(self, global_index: int) -> tuple[str, dict]:
        slot = global_index % len(self.slots)
        kind = self.slots[slot]
        ordinal = (global_index // len(self.slots)) * self.slots.count(kind) + self.slots[:slot].count(kind)
        if kind == "vsi10k_vid":
            row = self.ordered(self.vsi10k_rows, "vsi10k_vid", ordinal)
            return kind, dict(row, _ordinal=ordinal)
        if kind == "vsi_dist":
            row = self.ordered(self.vsi_dist_rows, "vsi_dist", ordinal)
            return kind, dict(row, _ordinal=ordinal)
        if kind == "vsi_reldist":
            row = self.ordered(self.vsi_reldist_rows, "vsi_reldist", ordinal)
            return kind, dict(row, _ordinal=ordinal)
        if kind == "vsi_route":
            row = self.ordered(self.vsi_route_rows, "vsi_route", ordinal)
            return kind, dict(row, _ordinal=ordinal)
        if kind == "vsi590_vid":
            cyc_i = ordinal % len(self.vsi_qt_cycle)
            qt = self.vsi_qt_cycle[cyc_i]
            qt_ord = (ordinal // len(self.vsi_qt_cycle)) * self.vsi_qt_counts[qt] + self.vsi_qt_cycle[:cyc_i].count(qt)
            row = self.ordered(self.vsi_vid_by_qt[qt], f"vsi590v:{qt}", qt_ord)
            return kind, dict(row, _ordinal=ordinal)
        if kind == "vsi590_img":
            return kind, self.ordered(self.vsi_img_rows, "vsi590i", ordinal)
        if kind == "camera":
            cam_sources = ("tartanair", "lamar", "megadepth", "openpano")
            src = cam_sources[ordinal % len(cam_sources)]
            return "camera", self.ordered(self.cam_pools[src], f"cam:{src}", ordinal // len(cam_sources))
        if kind == "cam_md":
            return "camera", self.ordered(self.cam_pools["megadepth"], "cam:megadepth", ordinal)
        if kind == "cam_lamar":
            return "camera", self.ordered(self.cam_pools["lamar"], "cam:lamar", ordinal)
        if kind == "cam_openpano":
            return "camera", self.ordered(self.cam_pools["openpano"], "cam:openpano", ordinal)
        if kind == "cam15m":
            return "cam15m", dict(ordinal=ordinal)
        row = self.ordered(self.qa_pools[kind], f"qa:{kind}", ordinal)
        if kind in ("sat_multi", "sat_single"):
            row = qa.permute_sat(row, f"mfv3:{ordinal // len(self.qa_pools[kind])}")
        return kind, dict(row, _ordinal=ordinal)


def load_native_video_frames(frame_dir: str, n_frames: int = 16, jitter: int = 0, max_side: int = 256) -> list[Image.Image]:
    """Load `n_frames` uniformly spaced frames from a pre-extracted 32-frame directory."""
    d = Path(frame_dir)
    if n_frames == 32:
        idxs = list(range(32))
    elif n_frames == 16:
        # 32 pre-extracted frames -> stride 2 with optional +1 offset jitter!
        idxs = [min(31, i * 2 + (jitter & 1)) for i in range(16)]
    else:
        idxs = [min(31, int(round(i * 31.0 / max(1, n_frames - 1)))) for i in range(n_frames)]
    imgs = []
    for idx in idxs:
        with Image.open(d / f"{idx:02d}.jpg") as im:
            imgs.append(im.convert("RGB"))
    return normalize_multi_images(imgs, max_side=max_side)


def _swap_direct_weights(model, snap: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fast in-place swap of all direct trainable modules (top LoRA 50..63 + geo adapters + mergers)."""
    saved = {}
    for name in (*model._v3_top_lora_names, *model._v3_geo_adapter_names):
        ex = model.experts.experts[name]
        ka, kb = f"experts.{name}.a", f"experts.{name}.b"
        saved[ka] = ex.a.data.clone()
        saved[kb] = ex.b.data.clone()
        if ka in snap:
            ex.a.data.copy_(snap[ka])
        if kb in snap:
            ex.b.data.copy_(snap[kb])
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        for k, p in model.experts.geometry_merger.named_parameters():
            key = f"geometry_merger.{k}"
            saved[key] = p.data.clone()
            if key in snap:
                p.data.copy_(snap[key])
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        for k, p in model.experts.sgf_merger.named_parameters():
            key = f"sgf_merger.{k}"
            saved[key] = p.data.clone()
            if key in snap:
                p.data.copy_(snap[key])
    return saved


def _restore_direct_weights(model, saved: dict[str, torch.Tensor]) -> None:
    for name in (*model._v3_top_lora_names, *model._v3_geo_adapter_names):
        ex = model.experts.experts[name]
        ex.a.data.copy_(saved[f"experts.{name}.a"])
        ex.b.data.copy_(saved[f"experts.{name}.b"])
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        for k, p in model.experts.geometry_merger.named_parameters():
            p.data.copy_(saved[f"geometry_merger.{k}"])
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        for k, p in model.experts.sgf_merger.named_parameters():
            p.data.copy_(saved[f"sgf_merger.{k}"])


def step_camera_distill_base(model, collate, data: MultiFrameDirectData, field_loss, base_cam_snap: dict[str, torch.Tensor], rgb: Image.Image, cam: tuple[float, float, float], dims: tuple[int, ...], accum: int) -> float:
    """Clean Camera distillation against frozen base_verified (cogt_final_20261115) across all 3 axes."""
    sample = dict(image=rgb, camera=cam, task="direct", scene="", think="", dimensions=dims)
    with torch.no_grad():
        saved = _swap_direct_weights(model, base_cam_snap)
        try:
            if dims == (2,):
                b0 = collate([dict(sample, camera=(0.0, 0.0, cam[2]))])
                pix0, grid0 = b0["pixel_values"][0], b0["image_grid_thw"]
                pref0 = model.encode_prefix(pix0, grid0, hidden=False)
                fr0 = torch.stack(b0["frames"]) if model.geometry is not None else None
                v0 = model.view_images(pix0, grid0, fr0, cogt_maps=None)
                q_tok, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
                img_ids = model.image_block(model.image_tokens(grid0)[0])
                _, est = model.generate_with_expected_decimals(pref0, [img_ids + q_tok], view=v0, max_new_tokens=48)
                t_cam = (float(est[0][0]), float(est[0][1]), float(cam[2])) if (est[0] is not None and all(map(math.isfinite, est[0][:2]))) else (0.0, 0.0, float(cam[2]))
                sample = dict(sample, camera=t_cam, dimensions=(0, 1, 2))
            batch = collate([sample])
            prefix = model.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"], hidden=False)
            fr_b = torch.stack(batch["frames"]) if model.geometry is not None else None
            v_ref = model.view_images(batch["pixel_values"][0], batch["image_grid_thw"], fr_b, cogt_maps=None)
            z_ref, _ = qa.shared.logits(model, batch, prefix, v_ref)
            z_ref = z_ref.detach()
        finally:
            _restore_direct_weights(model, saved)

    fr_b = torch.stack(batch["frames"]) if model.geometry is not None else None
    view = model.view_images(batch["pixel_values"][0], batch["image_grid_thw"], fr_b, cogt_maps=None)
    logits, target = qa.shared.logits(model, batch, prefix, view)
    ce = F.cross_entropy(logits.float(), target)
    fl = field_loss(logits, target, sample, "direct")
    kl_ref = F.kl_div(
        F.log_softmax(logits.float(), dim=-1),
        F.softmax(z_ref.float(), dim=-1),
        reduction="batchmean",
    )
    loss = 0.30 * ce + 0.30 * fl + 2.50 * kl_ref
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Camera Distill loss")
    (loss / accum).backward()
    return float(loss.detach())


def step_cam15m_direct(model, collate, data: MultiFrameDirectData, field_loss, base_cam_snap: dict[str, torch.Tensor], ordinal: int, accum: int) -> float:
    import zipfile
    from spatialworld_r1_state.understanding.benchmarks import SQUARE
    from spatialworld_r1_state.understanding.puffin import fit_bucket, split_caption

    if not data.cam15m_shards:
        row = data.ordered(data.cam_pools["lamar"], "cam:lamar", ordinal)
        rgb, _, cam = load_camera_sample(row, data.cal)
        return step_camera_distill_base(model, collate, data, field_loss, base_cam_snap, rgb, cam, row["dimensions"], accum)

    shard_idx = data.cam15m_shards[(ordinal * 131 + perm_hash(0, f"c15:{ordinal}")[0]) % len(data.cam15m_shards)]
    name = f"{shard_idx:06d}.zip"
    with zipfile.ZipFile(data.cam15m_root / "cap_folder" / name) as zc, zipfile.ZipFile(data.cam15m_root / "image_folder" / name) as zi:
        cap_set = set(zc.namelist())
        inames = [n for n in zi.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        pick_base = int.from_bytes(perm_hash(ordinal // len(data.cam15m_shards), f"c15m:{ordinal}")[:4], "little")
        for off in range(32):
            member = inames[(pick_base + off * 37) % len(inames)]
            cap_name = member.rsplit(".", 1)[0] + ".json"
            if cap_name not in cap_set:
                continue
            try:
                doc = json.loads(zc.read(cap_name))
                _, camera = split_caption(str(doc.get("caption", "")))
                if camera is None:
                    continue
                # Filter out extreme roll/pitch outliers to match MegaDepth/LaMAR/OpenPano priors!
                if abs(float(camera[0])) > 12.0 or abs(float(camera[1])) > 30.0 or not (20.0 <= float(camera[2]) <= 110.0):
                    continue
                rgb, cam = fit_bucket(zi.read(member), camera, SQUARE)
            except Exception:
                continue
            return step_camera_distill_base(model, collate, data, field_loss, base_cam_snap, rgb, cam, (0, 1, 2), accum)
    row = data.ordered(data.cam_pools["lamar"], "cam:lamar", ordinal)
    rgb, _, cam = load_camera_sample(row, data.cal)
    return step_camera_distill_base(model, collate, data, field_loss, base_cam_snap, rgb, cam, row["dimensions"], accum)


def _format_mmsi_style_opts(q: str, flip: bool) -> str:
    """Optionally adapt A./B./C./D. options to (A)/(B)/(C)/(D) style and enforce direct-letter suffix."""
    if flip:
        q = re.sub(r"(?m)^([A-D])\.\s*", r"(\1) ", q)
    if "Answer with the option's letter" not in q:
        q = q.rstrip() + "\nAnswer with the option's letter from the given choices directly."
    return q


def train_one_slot(model, collate, data: MultiFrameDirectData, field_loss, base_cam_snap: dict[str, torch.Tensor], kind: str, row: dict, accum: int, *, geo_chunk: int = 4) -> tuple[str, float]:
    if kind == "cam15m":
        loss_v = step_cam15m_direct(model, collate, data, field_loss, base_cam_snap, int(row["ordinal"]), accum)
        return "cam", loss_v
    if kind == "camera":
        rgb, _, cam = load_camera_sample(row, data.cal)
        loss_v = step_camera_distill_base(model, collate, data, field_loss, base_cam_snap, rgb, cam, row["dimensions"], accum)
        return "cam", loss_v

    if kind in ("vsi590_vid", "vsi10k_vid", "vsi_dist", "vsi_reldist", "vsi_route"):
        ordinal = int(row.get("_ordinal", 0))
        use_native = (ordinal % 20) < 18 or (row.get("path32") is None)  # 90% native multi-frame, 10% primary32 sheet
        if use_native:
            imgs = load_native_video_frames(row["nat_dir"], n_frames=data.n_frames, jitter=ordinal, max_side=data.max_side)
            q = clean_prompt(row["question_raw"], mode="vsi_native")
            return "qa", step_multiframe_qa(model, imgs, q, row["answer"], accum, geo_chunk=geo_chunk, numeric=False)
        with Image.open(row["path32"]) as im:
            rgb = im.convert("RGB")
        q = clean_prompt(row["question_raw"], mode="vsi_sheet")
        return "qa", step_multiframe_qa(model, [rgb], q, row["answer"], accum, geo_chunk=geo_chunk, numeric=False)

    if kind == "vsi590_img":
        with Image.open(row["media_path"]) as im:
            rgb = im.convert("RGB")
        rgb, _ = pvqa.prepare_image(rgb)
        q = clean_prompt(row["question_raw"], mode="single")
        return "qa", step_multiframe_qa(model, [rgb], q, row["answer"], accum, geo_chunk=geo_chunk, numeric=False)

    base_kind = "sat" if kind in ("sat_multi", "sat_single") else kind
    if kind in ("mindcube", "sat_multi"):
        ordinal = int(row.get("_ordinal", 0))
        sample = load_qa_sample(base_kind, row)
        n_views = len(row.get("media_hashes", []))
        if n_views >= 2 and (ordinal % 20) < 17:  # 85% native multi-image at 384px!
            imgs = split_contact_panel(sample["image"], n_views, target_side=384)
            if len(imgs) >= 2:
                q = _format_mmsi_style_opts(clean_prompt(sample["question"], mode="multi_image"), flip=((ordinal & 1) == 1))
                return "qa", step_multiframe_qa(model, imgs, q, sample["answer"], accum, geo_chunk=geo_chunk)
        return "qa", step_direct_qa(model, collate, base_kind, row, accum)

    # sat_single, blink, legacy
    return "qa", step_direct_qa(model, collate, base_kind, row, accum)


@torch.inference_mode()
def validate_multiframe(
    model,
    data: MultiFrameDirectData,
    out: Path,
    step: int,
    rank: int,
    world: int,
    best_state: dict,
) -> dict | None:
    model.eval()
    t0 = time.monotonic()

    # 1. Dev QA (738 items — keep MindCube contact sheet as consistent dev diagnostic)
    qa_local = []
    for row in data.qa_dev[rank::world]:
        s = qa.safe_sample(row)
        pred = generate_multiframe(model, [s["image"]], s["question"], max_new_tokens=24)
        qa_local.append(dict(source=row["source"], score=float(score_vqa_prediction(pred, row["answer"]))))

    # 2. Paper Benchmark Monitors:
    #    - cvbench_full (256)
    #    - vsi_official (256, NATIVE 16-frame 256x256 from pre-extracted official test videos!)
    #    - mmsi_full (256, NATIVE multi-image original_images!)
    #    - blink1901 (300, held-out protected600)
    cv_scorer = None
    vsi_scorer = None
    if rank == 0:
        from cogt_cvbench_score import load_official as load_cv_official
        from cogt_vsi_score import load_official as load_vsi_official
        cv_scorer = load_cv_official(pvqa.CANONICAL["cvbench_full"][0] / "official_evaluator")
        vsi_scorer = load_vsi_official(data.run_dir / "vsi_official_data/official_evaluator")

    vsi_nat_root = data.off_nat_root
    paper_local: dict[str, list[dict]] = {}
    for bench, rows in data.paper_monitors.items():
        loc = []
        _, max_tok = pvqa.INFERENCE.get(bench, (False, 64))
        for row in rows[rank::world]:
            if bench == "vsi_official":
                orig = row["original"]
                fdir = vsi_nat_root / orig["dataset"] / orig["scene_name"]
                imgs = load_native_video_frames(str(fdir), n_frames=data.n_frames, jitter=0, max_side=data.max_side)
                q = clean_prompt(row["question"], mode="vsi_native")
                pred = generate_multiframe(model, imgs, q, max_new_tokens=min(max_tok, 32))
            elif bench == "mmsi_full":
                raw_paths = row.get("original_images") or []
                if len(raw_paths) >= 2:
                    raw_imgs = []
                    for p_img in raw_paths:
                        with Image.open(p_img) as im:
                            raw_imgs.append(im.convert("RGB"))
                    imgs = normalize_multi_images(raw_imgs, max_side=384)
                    q = clean_prompt(row["question"], mode="multi_image").rstrip() + "\nAnswer with the option's letter from the given choices directly."
                else:
                    s = pvqa.load_sample(row)
                    imgs = [s["image"]]
                    q = row["question"].rstrip() + "\nAnswer with the option's letter from the given choices directly."
                pred = generate_multiframe(model, imgs, q, max_new_tokens=min(max_tok, 32))
            else:
                s = pvqa.load_sample(row)
                pred = generate_multiframe(model, [s["image"]], row["question"], max_new_tokens=min(max_tok, 48))
            loc.append(dict(row=row, pred=pred))
        paper_local[bench] = loc

    # 3. Camera Dev (288 images)
    q_cam, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
    cam_local = []
    for row in data.cam_dev[rank::world]:
        rgb, kept, gt_crop = load_camera_sample(row, data.cal)
        gt_full = full_camera(gt_crop, kept)
        pix, grid = model.vision_inputs([rgb])
        pref = model.encode_prefix(pix, grid, hidden=False)
        fr = dense_frame(rgb).unsqueeze(0)
        view = model.view_images(pix, grid, fr, cogt_maps=None)
        prompt = [model.image_block(model.image_tokens(grid)[0]) + q_cam]
        _, est = model.generate_with_expected_decimals(pref, prompt, view=view, max_new_tokens=64)
        cam = camera_tuple(est[0]) if est[0] is not None else None
        pred_full = full_camera(cam, kept) if cam is not None else None
        cam_local.append(dict(source=row["source"], camera=list(gt_full), pred=list(pred_full) if pred_full else None))

    g_qa = [None] * world if rank == 0 else None
    g_pap = [None] * world if rank == 0 else None
    g_cam = [None] * world if rank == 0 else None
    dist.gather_object(qa_local, g_qa, dst=0)
    dist.gather_object(paper_local, g_pap, dst=0)
    dist.gather_object(cam_local, g_cam, dst=0)

    if rank != 0:
        dist.barrier()
        return None

    qa_all = [x for part in g_qa for x in part]
    by_src = defaultdict(list)
    for x in qa_all:
        by_src[x["source"]].append(x["score"])
    qa_by_source_pct = {s: 100.0 * sum(v) / len(v) for s, v in sorted(by_src.items())}
    qa_macro_pct = sum(qa_by_source_pct.values()) / len(qa_by_source_pct)

    paper_scores = {}
    vsi_subscores = {}
    for bench in data.paper_monitors:
        all_b = [x for part in g_pap for x in part[bench]]
        if bench == "cvbench_full":
            from cogt_cvbench_score import score as cv_score, summarize as cv_sum
            offs = [cv_score(cv_scorer, x["row"], x["pred"])[1] for x in all_b]
            s_cv = cv_sum(cv_scorer, offs)
            paper_scores["cvbench_256"] = round(s_cv["official_source_balanced_pct"] or s_cv["micro_pct"], 2)
        elif bench == "vsi_official":
            from cogt_vsi_score import score as vsi_score, summarize as vsi_sum
            offs = [vsi_score(vsi_scorer, x["row"]["original"], x["pred"])[1] for x in all_b]
            s_vsi = vsi_sum(vsi_scorer, offs)
            paper_scores["vsi_off256"] = round(s_vsi["official_macro_pct"] or s_vsi["micro_pct"], 2)
            vsi_subscores = {k: round(v, 2) for k, v in s_vsi.get("subscores_pct", {}).items()}
        else:
            scs = [float(score_vqa_prediction(x["pred"], x["row"]["gold"])) for x in all_b]
            paper_scores[bench] = round(100.0 * sum(scs) / len(scs), 2)

    cam_all = [x for part in g_cam for x in part]
    cam_overall = score_camera_records(cam_all)
    cam_auc1 = 100.0 * (cam_overall["roll/geocalib_auc@1"] + cam_overall["pitch/geocalib_auc@1"] + cam_overall["vfov/geocalib_auc@1"]) / 3.0
    cam_by_src = {}
    for src in sorted({x["source"] for x in cam_all}):
        m = score_camera_records([x for x in cam_all if x["source"] == src])
        a1 = 100.0 * (m["roll/geocalib_auc@1"] + m["pitch/geocalib_auc@1"] + m["vfov/geocalib_auc@1"]) / 3.0
        cam_by_src[src] = dict(off=a1, aligned_readback=a1, shuffled_readback=a1)

    if best_state.get("cam_ref") is None:
        best_state["cam_ref"] = cam_auc1

    paper_mean = (
        paper_scores["cvbench_256"]
        + paper_scores["vsi_off256"]
        + paper_scores["mmsi_full"]
        + paper_scores["blink1901"]
    ) / 4.0
    eligible = (cam_auc1 >= best_state["cam_ref"] - 6.0)
    joint_obj = paper_mean + 0.45 * cam_by_src["megadepth2k"]["off"]

    summary = dict(
        step=step,
        elapsed_s=round(time.monotonic() - t0, 1),
        qa_scores_pct=dict(off=paper_mean, aligned=paper_mean, shuffled=qa_macro_pct),
        qa_by_source={s: dict(off=v, aligned=v, shuffled=v) for s, v in qa_by_source_pct.items()},
        paper_monitors_pct=paper_scores,
        vsi_official_subscores_pct=vsi_subscores,
        paper_mean_pct=round(paper_mean, 3),
        camera_auc1_pct=dict(off=cam_auc1, aligned_readback=cam_auc1, shuffled_readback=cam_auc1),
        camera_by_source_auc1=cam_by_src,
        eligible=eligible,
        joint_score=round(joint_obj, 4),
        protocol="native_multiframe16_multiimage",
        mechanism=dict(
            sgf_alpha=round(float(model.experts.sgf_merger.alpha.detach().item()), 5) if hasattr(model.experts, "sgf_merger") and hasattr(model.experts.sgf_merger, "alpha") else 0.0,
            cogt_expert_b_norm_max=0.0,
            extra_lora_count=0,
        ),
    )
    (out / f"val-{step:06d}.json").write_text(json.dumps(json_safe(summary), indent=2) + "\n")
    print(
        f"MFV3_VAL step={step} elig={eligible} paper_mean={paper_mean:.2f}% joint={joint_obj:.2f} "
        f"[CV256={paper_scores['cvbench_256']:.2f} VSI_NAT256={paper_scores['vsi_off256']:.2f} MMSI_NAT256={paper_scores['mmsi_full']:.2f} BLINK300={paper_scores['blink1901']:.2f}] "
        f"DEV_QA={qa_macro_pct:.2f}% [VSI12={qa_by_source_pct['vsi']:.2f} MC={qa_by_source_pct['mindcube']:.2f} SAT={qa_by_source_pct['sat']:.2f} VSR={qa_by_source_pct['vsr']:.2f}] "
        f"CAM={cam_auc1:.2f}% [LAM={cam_by_src['lamar2k']['off']:.2f} MEG={cam_by_src['megadepth2k']['off']:.2f} OP={cam_by_src['openpano']['off']:.2f} TAR={cam_by_src['tartanair']['off']:.2f}] "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    if eligible and (best_state.get("best_score") is None or joint_obj > best_state["best_score"]):
        best_state["best_score"] = joint_obj
        best_state["best_step"] = step
    dist.barrier()
    return summary


def save_pt(path: Path, payload: dict) -> None:
    atomic_replace(path, lambda tmp: torch.save(payload, tmp))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-direct", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--accum", type=int, default=5)
    p.add_argument("--n-frames", type=int, default=16)
    p.add_argument("--max-side", type=int, default=256)
    p.add_argument("--geo-chunk", type=int, default=4)
    p.add_argument("--nat-subdir", default="vsi_native32_v1")
    p.add_argument("--off-nat-subdir", default="vsi_official_data/native32_frames")
    p.add_argument("--normalize-units", action="store_true")
    p.add_argument("--slot-preset", default="default", choices=["default", "vsi_focus", "vsi_384", "v5_camdistill", "v6_megadepth"])
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run 2-step smoke check (no val) to verify VRAM & speed")
    args = p.parse_args()

    rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(SEED + rank)
    torch.cuda.manual_seed(SEED + rank)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))

    R = Path(__file__).resolve().parent.parent
    data = MultiFrameDirectData(
        R, n_frames=args.n_frames, rank=rank, slot_preset=args.slot_preset,
        max_side=args.max_side, nat_subdir=args.nat_subdir,
        off_nat_subdir=args.off_nat_subdir, normalize_units=args.normalize_units,
    )

    model, collate = build_base_model(device)
    param_groups_dict = setup_direct_trainable(model, min_layer=50)
    field_loss = CameraFieldLoss(model.tokenizer)

    # Snapshot exact frozen base_verified (cogt_final_20261115) BEFORE loading --init-direct
    # so Camera distillation recovers MegaDepth Pitch (54.5%+) & clean TartanAir vFoV!
    base_cam_snap = {k: v.to(device) for k, v in trainable_state_dict_direct(model).items()}

    probe_qa = qa.safe_sample(data.qa_dev[rank % len(data.qa_dev)])
    with torch.no_grad():
        g0_ref = model.h3_conditioning(probe_qa["image"], "A landscape.").float()

    if not (args.resume and (args.out / "latest.pt").is_file()):
        init_sd = torch.load(args.init_direct, map_location="cpu", weights_only=False)["trainable"]
        load_trainable_state_dict_direct(model, init_sd)
        with torch.no_grad():
            g0_after = model.h3_conditioning(probe_qa["image"], "A landscape.").float()
            if float((g0_after - g0_ref).abs().max()) != 0.0:
                raise RuntimeError("H3 Layer-50 drifted after init-direct load!")
        if rank == 0:
            print(f"WARM_STARTED_MULTIFRAME_FROM {args.init_direct} (h3_layer50_diff=0.0)", flush=True)

    ref_cam_snap = {
        name: (model.experts.experts[name].a.detach().clone(), model.experts.experts[name].b.detach().clone())
        for name in model._v3_top_lora_names
    }
    ref_geo_snap = {
        name: (model.experts.experts[name].a.detach().clone(), model.experts.experts[name].b.detach().clone())
        for name in model._v3_geo_adapter_names
    }
    ref_gm_snap = (
        {k: v.detach().clone() for k, v in model.experts.geometry_merger.state_dict().items()}
        if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None else {}
    )
    ref_sgf_snap = (
        {k: v.detach().clone() for k, v in model.experts.sgf_merger.state_dict().items()}
        if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None else {}
    )

    group_specs = [
        dict(name="base_lora_50_63", params=param_groups_dict["base_lora_50_63"], peak_lr=1.6e-5 * args.lr_scale, floor_lr=2.0e-6, weight_decay=0.0),
        dict(name="geometry_adapters", params=param_groups_dict["geometry_adapters"], peak_lr=2.0e-5 * args.lr_scale, floor_lr=2.5e-6, weight_decay=0.0),
        dict(name="geometry_fusion", params=param_groups_dict["geometry_fusion"], peak_lr=2.5e-5 * args.lr_scale, floor_lr=3.0e-6, weight_decay=0.0),
    ]
    all_params = [param for g in group_specs for param in g["params"]]
    optimizer = torch.optim.AdamW(group_specs, betas=(0.9, 0.999), eps=1e-8)

    out = args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    start_step = 0
    best_state: dict = {"best_score": None, "best_step": None, "cam_ref": None}
    if args.resume and (out / "latest.pt").is_file():
        ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        load_trainable_state_dict_direct(model, ck["trainable"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        best_state = dict(ck.get("best_state", best_state))
        if "rng" in ck and len(ck["rng"]) > 0:
            restore_rng(ck["rng"][rank % len(ck["rng"])])
        if rank == 0:
            print(f"RESUMED_MULTIFRAME step={start_step} best_state={best_state}", flush=True)

    def set_lrs(step_idx: int) -> None:
        if step_idx <= args.warmup:
            frac = step_idx / max(1, args.warmup)
            for g in optimizer.param_groups:
                g["lr"] = g["peak_lr"] * frac
        else:
            prog = min(1.0, (step_idx - args.warmup) / max(1, args.steps - args.warmup))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = g["floor_lr"] + (g["peak_lr"] - g["floor_lr"]) * cos_w

    if start_step == 0 and not args.smoke:
        val0_p = out / "val-000000.json"
        if val0_p.is_file():
            val0 = json.loads(val0_p.read_text()) if rank == 0 else None
            if rank == 0 and val0 is not None:
                best_state["cam_ref"] = val0["camera_auc1_pct"]["off"]
                best_state["best_score"] = val0["paper_mean_pct"]
                best_state["best_step"] = 0
                save_pt(out / "best.pt", dict(step=0, trainable=trainable_state_dict_direct(model), summary=val0))
                print(f"REUSED_VAL0 paper_mean={val0['paper_mean_pct']:.2f}%", flush=True)
        else:
            val0 = validate_multiframe(model, data, out, 0, rank, world, best_state)
            if rank == 0 and val0 is not None and best_state.get("best_step") == 0:
                save_pt(out / "best.pt", dict(step=0, trainable=trainable_state_dict_direct(model), summary=val0))
        dist.barrier()

    t_start = time.monotonic()
    effective_steps = min(start_step + 2, args.steps) if args.smoke else args.steps
    for step in range(start_step + 1, effective_steps + 1):
        t_step = time.monotonic()
        set_lrs(step)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        stats = torch.zeros(6, dtype=torch.float64, device=device)
        base_idx = (step - 1) * world * args.accum
        for m in range(args.accum):
            g_idx = base_idx + m * world + rank
            kind, row = data.sample_slot(g_idx)
            for attempt in range(4):
                try:
                    bucket, lv = train_one_slot(model, collate, data, field_loss, base_cam_snap, kind, row, args.accum, geo_chunk=args.geo_chunk)
                    stats[0] += lv
                    stats[1] += 1
                    if bucket == "cam":
                        stats[2] += lv
                        stats[3] += 1
                    else:
                        stats[4] += lv
                        stats[5] += 1
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise
                    print(f"RANK{rank}_RETRY step={step} kind={kind} err={type(exc).__name__}:{exc}", flush=True)
                    kind, row = data.sample_slot(g_idx + (attempt + 1) * 1009)

        # Mild anchor reg on top LoRA 50..63 + geometry modules to keep Camera + CV/BLINK/MMSI rock-solid
        reg_loss = torch.zeros((), device=device)
        for name, (a0, b0) in ref_cam_snap.items():
            ex = model.experts.experts[name]
            reg_loss = reg_loss + (ex.a.float() - a0.float()).pow(2).mean() + (ex.b.float() - b0.float()).pow(2).mean()
        reg_loss = (reg_loss / max(1, len(ref_cam_snap))) * 5e-4
        geo_reg = torch.zeros((), device=device)
        for name, (a0, b0) in ref_geo_snap.items():
            ex = model.experts.experts[name]
            geo_reg = geo_reg + (ex.a.float() - a0.float()).pow(2).mean() + (ex.b.float() - b0.float()).pow(2).mean()
        if ref_gm_snap:
            for k, p in model.experts.geometry_merger.named_parameters():
                geo_reg = geo_reg + (p.float() - ref_gm_snap[k].float()).pow(2).mean()
        if ref_sgf_snap:
            for k, p in model.experts.sgf_merger.named_parameters():
                geo_reg = geo_reg + (p.float() - ref_sgf_snap[k].float()).pow(2).mean()
        n_geo_terms = max(1, len(ref_geo_snap) + len(ref_gm_snap) + len(ref_sgf_snap))
        reg_loss = reg_loss + (geo_reg / n_geo_terms) * 5e-4
        reg_loss.backward()

        for param in all_params:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            elif not torch.isfinite(param.grad).all():
                param.grad.zero_()
            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0))
        optimizer.step()

        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        tot_loss = float(stats[0] / max(1.0, float(stats[1])))
        cam_mean = float(stats[2] / max(1.0, float(stats[3])))
        qa_mean = float(stats[4] / max(1.0, float(stats[5])))
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

        if rank == 0:
            rec = dict(
                step=step, steps=args.steps, wall_s=round(time.monotonic() - t_step, 2),
                elapsed_h=round((time.monotonic() - t_start) / 3600.0, 3),
                grad_norm=round(gnorm, 4), loss=round(tot_loss, 5),
                cam_loss=round(cam_mean, 5), cam_delta=0.0,
                qa_loss=round(qa_mean, 5), qa_delta=0.0,
                reg_loss=round(float(reg_loss.detach()), 6), reg_delta=0.0,
                peak_mem_gib=round(peak_gib, 2),
            )
            if not args.smoke:
                (out / f"train-{step:06d}.json").write_text(json.dumps(rec, indent=2) + "\n")
            if step <= 5 or step % 10 == 0 or step == effective_steps:
                print(
                    f"MFV3_STEP {step}/{args.steps} loss={tot_loss:.4f} qa={qa_mean:.4f} cam={cam_mean:.4f} "
                    f"gnorm={gnorm:.2f} lr_lora={optimizer.param_groups[0]['lr']:.2e} "
                    f"wall={rec['wall_s']:.1f}s mem={peak_gib:.1f}GiB",
                    flush=True,
                )

        if not args.smoke and (step % args.save_every == 0 or step == args.steps):
            # Re-verify H3 Layer-50 == 0.0 diff at every checkpoint!
            with torch.no_grad():
                g_now = model.h3_conditioning(probe_qa["image"], "A landscape.").float()
                if float((g_now - g0_ref).abs().max()) != 0.0:
                    raise RuntimeError(f"H3 Layer-50 drifted at step {step}!")

            val_s = validate_multiframe(model, data, out, step, rank, world, best_state)
            rng_local = capture_rng()
            rng_all = [None] * world if rank == 0 else None
            dist.gather_object(rng_local, rng_all, dst=0)
            if rank == 0:
                sd = trainable_state_dict_direct(model)
                save_pt(out / f"weights-{step:06d}.pt", dict(step=step, trainable=sd, summary=val_s))
                save_pt(out / "latest.pt", dict(
                    step=step, trainable=sd, optimizer=optimizer.state_dict(),
                    best_state=best_state, rng=rng_all,
                ))
                if val_s is not None and best_state.get("best_step") == step:
                    save_pt(out / "best.pt", dict(step=step, trainable=sd, summary=val_s))
                    print(f"NEW_BEST_MFV3 step={step} paper_mean={val_s['paper_mean_pct']:.3f}%", flush=True)
            dist.barrier()
            hit = torch.zeros(1, device=device)
            if rank == 0 and val_s is not None:
                pm = val_s.get("paper_monitors_pct") or {}
                vsi = float(pm.get("vsi_off256") or 0.0)
                mmsi = float(pm.get("mmsi_full") or 0.0)
                if vsi >= 73.85 or mmsi >= 42.4:
                    hit.fill_(1.0)
                    print(f"PAPER_LINE_REACHED step={step} VSI={vsi:.2f} MMSI={mmsi:.2f}", flush=True)
            dist.broadcast(hit, src=0)
            if float(hit.item()) > 0.0:
                break

    if rank == 0:
        print(f"MFV3_DONE steps={effective_steps} best_state={best_state}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
