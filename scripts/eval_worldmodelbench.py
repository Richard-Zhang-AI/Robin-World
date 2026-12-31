#!/usr/bin/env python3
"""Official WorldModelBench (350 cases) Evaluation on merged SpatialWorld-R1.

Combines:
  - Layer-50 multimodal conditioning (`imago_understanding_final_merged.pt`, transformers==5.12.1)
  - Discrete observation world model (`SpatialWorldR1DiscreteWorld`: H3-33B + V-JEPA 2.1 + StateBridges)
  - Official WorldModelBench VLM judge (`vila-ewm-qwen2-1.5b`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from spatialworld_r1.config import ensure_runtime_paths, resolve_release_paths
from spatialworld_r1.discrete import SpatialWorldR1DiscreteWorld
from spatialworld_r1.understanding import encode_layer50_prefix, load_qwen_for_generation

QUERY_FRAMES = (51, 102, 128, 153)

INSTRUCTION_TEMPLATE = (
    "Evaluate if this video follows the instruction: '{instruction}'.\n"
    "Use the following scoring criteria:\n\n"
    "- 0: The video does not follow the instruction at all.\n"
    "- 1: The video includes the correct object but performs the wrong action, or vice versa.\n"
    "- 2: The video follows the instruction and shows a tendency toward the intended goal.\n"
    "- 3: The video follows the instruction precisely and successfully achieves the goal.\n\n"
    "Answer with 'Score: [score]'."
)
PHYSICAL_TEMPLATE = (
    "Watch the video and determine if it shows any '{physical_laws}'\n"
    'Answer with "Yes" or "No".'
)
COMMON_TEMPLATE = (
    "Does the video exhibit '{common_sense}'?\n"
    'Answer with "Yes" or "No".'
)
PHYSICAL_QUESTIONS = (
    "Violation of Newton's Law: Objects move without any external force.",
    "Violation of the Law of Conservation of Mass or Solid Constitutive Law: Objects deform irregularly.",
    "Violation of Fluid Constitutive Law: Liquids flow in an unnatural manner.",
    "Violation of Non-physical Penetration: Objects unnaturally pass through each other.",
    "Violation of Gravity: Objects behave inconsistently with gravity.",
)
COMMON_QUESTIONS = (
    "Poor Aesthetics: Visually unappealing or low-quality content.",
    "Temporal Inconsistency: Noticeable flickering or abrupt changes.",
)


class DownSampleBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        side = int(round(n ** 0.5))
        x = x.reshape(b, side, side, c)
        if side % 2 == 1:
            x = torch.cat([x, torch.zeros((b, 1, side, c), dtype=x.dtype, device=x.device)], dim=1)
            x = torch.cat([x, torch.zeros((b, side + 1, 1, c), dtype=x.dtype, device=x.device)], dim=2)
            side += 1
        x = x.contiguous().view(b, side, side // 2, c * 2).permute(0, 2, 1, 3).contiguous()
        x = x.view(b, side // 2, side // 2, c * 4).permute(0, 2, 1, 3).contiguous()
        return x.reshape(b, -1, c * 4)


class VilaJudge:
    def __init__(self, judge_dir: Path, device: torch.device) -> None:
        self.device = device
        self.dtype = torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(str(judge_dir / "llm"), use_fast=False)
        self.image_processor = AutoImageProcessor.from_pretrained(str(judge_dir / "vision_tower"))
        self.vision_tower = SiglipVisionModel.from_pretrained(str(judge_dir / "vision_tower"), torch_dtype=self.dtype).to(device).eval()
        self.projector = nn.Sequential(
            DownSampleBlock(),
            nn.LayerNorm(1152 * 4),
            nn.Linear(1152 * 4, 1536),
            nn.GELU(),
            nn.Linear(1536, 1536),
        )
        proj_state = {k.removeprefix("layers."): v for k, v in load_file(str(judge_dir / "mm_projector/model.safetensors")).items()}
        self.projector.load_state_dict(proj_state, strict=True)
        self.projector.to(device=device, dtype=self.dtype).eval()
        self.llm = AutoModelForCausalLM.from_pretrained(str(judge_dir / "llm"), torch_dtype=self.dtype).to(device).eval()
        self.nl_ids = self.tokenizer("\n", add_special_tokens=False).input_ids

    @torch.no_grad()
    def encode_frames(self, frames: list[Image.Image]) -> torch.Tensor:
        if len(frames) != 16:
            idx = np.linspace(0, len(frames) - 1, 16).round().astype(int)
            frames = [frames[int(i)] for i in idx]
        pix = self.image_processor(images=frames, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        feats = self.vision_tower(pix, output_hidden_states=True).hidden_states[-2]
        proj = self.projector(feats)
        embed_tokens = self.llm.get_input_embeddings()
        nl = embed_tokens(torch.tensor(self.nl_ids, device=self.device)).unsqueeze(0).expand(proj.shape[0], -1, -1)
        return torch.cat([proj, nl], dim=1).reshape(1, -1, proj.shape[-1])

    @torch.no_grad()
    def ask(self, video_embeds: torch.Tensor, prompt: str) -> str:
        prefix = "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\n"
        suffix = f"{prompt}<|im_end|>\n<|im_start|>assistant\n"
        embed_tokens = self.llm.get_input_embeddings()
        pre_ids = torch.tensor([self.tokenizer(prefix, add_special_tokens=False).input_ids], device=self.device)
        suf_ids = torch.tensor([self.tokenizer(suffix, add_special_tokens=False).input_ids], device=self.device)
        inputs_embeds = torch.cat([embed_tokens(pre_ids), video_embeds, embed_tokens(suf_ids)], dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=self.device)
        out = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()


def to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    x = tensor.detach().float()
    if float(x.min()) < -0.05:
        x = (x + 1.0) * 0.5
    return (x.clamp(0.0, 1.0)[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy()


def interpolate_frames(keyframes: list[np.ndarray], total: int = 16) -> list[Image.Image]:
    n = len(keyframes)
    pos = np.linspace(0, n - 1, total)
    out: list[Image.Image] = []
    for p in pos:
        i0 = int(np.floor(p))
        i1 = min(n - 1, i0 + 1)
        w = float(p - i0)
        arr = ((1.0 - w) * keyframes[i0].astype(np.float32) + w * keyframes[i1].astype(np.float32)).round().astype(np.uint8)
        out.append(Image.fromarray(arr))
    return out


def parse_instruction_score(pred: str) -> float:
    try:
        return float(pred.split(":")[-1].strip(" ."))
    except ValueError:
        m = re.search(r"([0-3](?:\.\d+)?)", pred)
        return float(m.group(1)) if m else 0.0


def aggregate(out_dir: Path, world: int, steps: int, report_out: Path) -> None:
    all_recs = []
    for r in range(world):
        p = out_dir / f"wmb.rank{r}.jsonl"
        all_recs.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    assert len(all_recs) == 350, len(all_recs)
    cols = ("instruction", "framewise", "temporal", "newton", "mass", "fluid", "penetration", "gravity")
    means = {c: float(np.mean([r[c] for r in all_recs])) for c in cols}
    total = sum(means.values())
    summary = {
        "n": len(all_recs),
        "steps": steps,
        **{k: round(v, 4) for k, v in means.items()},
        "total": round(total, 4),
        "rounded_2dp": {**{k: round(v, 2) for k, v in means.items()}, "total": round(total, 2)},
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2) + "\n")
    print("WMB_SUMMARY", json.dumps(summary, indent=2), flush=True)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, required=True, help="Root containing WorldModelBench/ and world_stores/worldmodelbench/")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=16)
    ap.add_argument("--prefix-dir", type=Path, default=None, help="Optional precomputed Layer-50 prefix cache directory")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    paths = resolve_release_paths(release_root=args.release_root, data_root=args.data_root)
    ensure_runtime_paths()
    out_dir = args.out or (paths.release_root / "reports/wmb_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(out_dir, args.world, args.steps, paths.release_root / "reports/worldmodelbench_summary.json")
        return

    wmb_root = args.data_root / "WorldModelBench"
    store = args.data_root / "world_stores/worldmodelbench"
    if not store.is_dir():
        store = args.data_root / "worldmodelbench"
    items = json.loads((wmb_root / "worldmodelbench.json").read_text())
    by_id = {json.loads(line)["sample_id"]: json.loads(line) for line in (store / "index.jsonl").read_text().splitlines() if line.strip()}
    mine_indices = list(range(len(items)))[args.rank :: args.world]

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    t0 = time.monotonic()

    prefixes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if args.prefix_dir is not None and args.prefix_dir.is_dir():
        for i in mine_indices:
            sid = f"wmb__{i:04d}"
            p = load_file(str(args.prefix_dir / f"{sid}.safetensors"))
            prefixes[sid] = (p["prompt_embeds"], p["text_token_tags"])
    else:
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        for i in mine_indices:
            sid = f"wmb__{i:04d}"
            pil = Image.open(store / "samples" / sid / "first_frame.png").convert("RGB")
            prefixes[sid] = encode_layer50_prefix(qwen, pil, items[i]["text_instruction"])
        del qwen
        gc.collect()
        torch.cuda.empty_cache()

    dw = SpatialWorldR1DiscreteWorld.load(device=device, paths=paths, store_root=store)
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    rendered_frames: dict[int, list[Image.Image]] = {}
    for done, i in enumerate(mine_indices, start=1):
        sid = f"wmb__{i:04d}"
        row = by_id[sid]
        vname = Path(items[i]["first_frame"]).stem
        pe, tags = prefixes[sid]
        res = dw.query_sample(row, frames=QUERY_FRAMES, steps=args.steps, seed=42, prompt_embeds=pe, text_token_tags=tags)
        generated = [to_uint8_rgb(img.to(device)) for img in res.images]
        height, width = generated[0].shape[:2]
        with Image.open(store / "samples" / sid / "first_frame.png") as initial:
            f0 = np.asarray(initial.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
        keyframes = [f0] + generated
        frames16 = interpolate_frames(keyframes, 16)
        rendered_frames[i] = frames16
        try:
            imageio.mimsave(vid_dir / f"{vname}.mp4", [np.asarray(im) for im in frames16], fps=8)
        except Exception:
            frames16[0].save(vid_dir / f"{vname}.jpg")
        print(f"[wmb r{args.rank:02d}] rendered {done}/{len(mine_indices)} ({sid}) elapsed={time.monotonic()-t0:.1f}s", flush=True)

    del dw
    gc.collect()
    torch.cuda.empty_cache()

    judge = VilaJudge(wmb_root / "judge/vila-ewm-qwen2-1.5b", device)
    records: list[dict[str, Any]] = []
    for i in mine_indices:
        v_i = items[i]
        vname = Path(v_i["first_frame"]).stem
        v_emb = judge.encode_frames(rendered_frames[i])
        inst_pred = judge.ask(v_emb, INSTRUCTION_TEMPLATE.format(instruction=v_i["text_instruction"]))
        inst_score = min(3.0, max(0.0, parse_instruction_score(inst_pred)))
        cs_preds = [judge.ask(v_emb, COMMON_TEMPLATE.format(common_sense=q.lower())) for q in COMMON_QUESTIONS]
        cs_scores = [float("no" in p.lower()) for p in cs_preds]
        ph_preds = [judge.ask(v_emb, PHYSICAL_TEMPLATE.format(physical_laws=q.lower())) for q in PHYSICAL_QUESTIONS]
        ph_scores = [float("no" in p.lower()) for p in ph_preds]
        records.append({
            "idx": i,
            "video": vname,
            "instruction": inst_score,
            "framewise": cs_scores[0],
            "temporal": cs_scores[1],
            "newton": ph_scores[0],
            "mass": ph_scores[1],
            "fluid": ph_scores[2],
            "penetration": ph_scores[3],
            "gravity": ph_scores[4],
        })
    (out_dir / f"wmb.rank{args.rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"[wmb r{args.rank:02d}] DONE count={len(records)} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
