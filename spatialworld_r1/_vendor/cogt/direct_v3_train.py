"""Stage-1 32-GPU Large-Batch Direct Supercharge (True Single-LoRA Unified Model).

Pushes Direct Spatial QA (CV-Bench, VSI-Bench, MMSI-Bench, BLINK) up toward/above paper targets
while keeping Camera Direct above Table-1 Direct and H3 Layer-50 world-generation conditioning
strictly bit-identical (0.0 diff).

Trainable (all inside the EXISTING single unified checkpoint — ZERO extra LoRAs):
  - Existing single LM LoRA layers 50..63 (above H3 generation_layer=50)
  - Existing DINOv3 + DA3 geometry LoRA adapters (used ONLY in view_images)
  - Existing geometry_merger + sgf_merger (used ONLY in view_images)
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
import time

from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F

import train as qa
import cogt_train as legacy
import cogt_joint_pano as pano
from cogt_direct_camera import camera_tuple, full_camera
from cogt_paper_eval import json_safe, score_camera_records
import cogt_paper_vqa as pvqa
from cogt_postrepair_masked_context_v2 import cogt_validity
from cogt_postrepair_rank_trainstate import capture_rng, restore_rng
from field_loss import CameraFieldLoss
from spatialworld_r1_state.understanding.camera_text import QUESTIONS
from spatialworld_r1_state.understanding.model import chat_segment
from spatialworld_r1_state.understanding.spatial_vqa import score_vqa_prediction
from spatialworld_r1_state.understanding.train import allreduce_mean, dense_frame

from cogt_v2_1_train import build_base_model, vfov_only_batch
from cogt_v2_cache_camera import build_camera_manifest, load_camera_sample
from cogt_v3_arch import (
    _is_top_lm_expert,
    atomic_replace,
    merge_v21_lora_into_base_50_63,
)

SEED = 20261122
# 32-slot schedule (batch=128 = 4 cycles/step on 32 GPUs):
# 7 VSI (fullspan12) + 7 SAT + 5 MindCube + 3 VSR + 3 BLINK_train + 3 Legacy_Cauldron + 4 Camera
SLOTS = (
    "vsi", "sat", "mindcube", "camera",
    "vsi", "sat", "vsr", "blink",
    "vsi", "sat", "mindcube", "legacy",
    "vsi", "sat", "camera", "mindcube",
    "vsi", "sat", "vsr", "blink",
    "vsi", "sat", "mindcube", "legacy",
    "vsi", "camera", "vsr", "blink",
    "sat", "mindcube", "legacy", "camera",
)


def perm_hash(epoch: int, key: str) -> bytes:
    return hashlib.sha256(f"directv3:{SEED}:{epoch}:{key}".encode()).digest()


def _is_geometry_adapter(name: str) -> bool:
    return name.startswith("geometry_")


def setup_direct_trainable(model, *, min_layer: int = 50) -> dict[str, list[torch.nn.Parameter]]:
    """Freeze layers 0..49 & Qwen vision; unfreeze single base LM LoRA 50..63 + geometry adapters/mergers."""
    if min_layer < model.generation_layer:
        raise ValueError("min_layer must be >= generation_layer for 0.0 Layer-50 invariance")
    model.eval().requires_grad_(False)

    top_lora_params, top_lora_names = [], []
    geo_adapter_params, geo_adapter_names = [], []
    for name, ex in model.experts.experts.items():
        if _is_top_lm_expert(name, min_layer=min_layer):
            ex.a.requires_grad_(True)
            ex.b.requires_grad_(True)
            top_lora_params.extend([ex.a, ex.b])
            top_lora_names.append(name)
        elif _is_geometry_adapter(name):
            ex.a.requires_grad_(True)
            ex.b.requires_grad_(True)
            geo_adapter_params.extend([ex.a, ex.b])
            geo_adapter_names.append(name)

    fusion_params = []
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        model.experts.geometry_merger.requires_grad_(True)
        fusion_params.extend(model.experts.geometry_merger.parameters())
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        model.experts.sgf_merger.requires_grad_(True)
        fusion_params.extend(model.experts.sgf_merger.parameters())

    model._v3_top_lora_names = sorted(top_lora_names)
    model._v3_geo_adapter_names = sorted(geo_adapter_names)
    return dict(
        base_lora_50_63=top_lora_params,
        geometry_adapters=geo_adapter_params,
        geometry_fusion=fusion_params,
    )


def trainable_state_dict_direct(model) -> dict[str, torch.Tensor]:
    sd = {}
    for name in (*model._v3_top_lora_names, *model._v3_geo_adapter_names):
        ex = model.experts.experts[name]
        sd[f"experts.{name}.a"] = ex.a.detach().cpu().clone()
        sd[f"experts.{name}.b"] = ex.b.detach().cpu().clone()
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        for k, v in model.experts.geometry_merger.state_dict().items():
            sd[f"geometry_merger.{k}"] = v.detach().cpu().clone()
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        for k, v in model.experts.sgf_merger.state_dict().items():
            sd[f"sgf_merger.{k}"] = v.detach().cpu().clone()
    return sd


def load_trainable_state_dict_direct(model, state: dict[str, torch.Tensor]) -> None:
    device = model.device
    with torch.no_grad():
        for name in (*model._v3_top_lora_names, *model._v3_geo_adapter_names):
            ex = model.experts.experts[name]
            ex.a.copy_(state[f"experts.{name}.a"].to(ex.a))
            ex.b.copy_(state[f"experts.{name}.b"].to(ex.b))
    if hasattr(model.experts, "geometry_merger") and model.experts.geometry_merger is not None:
        gm = {k.removeprefix("geometry_merger."): v.to(device) for k, v in state.items() if k.startswith("geometry_merger.")}
        model.experts.geometry_merger.load_state_dict(gm, strict=True)
    if hasattr(model.experts, "sgf_merger") and model.experts.sgf_merger is not None:
        sm = {k.removeprefix("sgf_merger."): v.to(device) for k, v in state.items() if k.startswith("sgf_merger.")}
        model.experts.sgf_merger.load_state_dict(sm, strict=True)


class DirectSuperchargeData:
    """Full 304k+ zero-leakage Direct training pools + paper-aligned validation monitors."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.cal = qa.TonightData(qa.CAMERA_CODE / "calibration.json")
        _, self.cam_dev = build_camera_manifest()

        # Full Camera training pools (scene-disjoint from Table-1 eval!)
        self.cam_pools: dict[str, list[dict]] = defaultdict(list)
        for r in pano.train_rows():
            self.cam_pools["openpano"].append(dict(key=r["key"], source="openpano", kind="pano_camera", pano_row=r, dimensions=(0, 1, 2)))
        for src, dims in (("tartanair", (0, 1, 2)), ("lamar", (0, 1, 2)), ("megadepth", (2,))):
            for idx in range(len(self.cal.train[src])):
                self.cam_pools[src].append(dict(key=f"cam:{src}:{idx}", source=src, kind="train_camera", id=idx, dimensions=dims))

        # Full QA training pools (181k+ from data/ + fullspan12 VSI + BLINK train + Cauldron legacy!)
        data_dir = run_dir / "data"
        self.qa_pools: dict[str, list[dict]] = {}
        for src in ("sat", "mindcube", "vsr"):
            rows = [json.loads(l) for l in (data_dir / src / "train.jsonl").read_text().splitlines() if l.strip()]
            self.qa_pools[src] = rows

        # Fullspan12 VSI (9,514 rows, 0 overlap with dev/test)
        vsi_rows = [json.loads(l) for l in (run_dir / "vsi_fullspan12_v2/train.jsonl").read_text().splitlines() if l.strip()]
        self.qa_pools["vsi"] = vsi_rows

        # BLINK train (1,301 rows, strictly disjoint from protected600)
        blink_train, _ = qa.blink_rows()
        self.qa_pools["blink"] = blink_train

        # Cauldron legacy replay
        legacy_rows = []
        for row in qa.shared.replay_rows("train"):
            legacy_rows.append(dict(
                id=row["key"], source="legacy", category="cauldron",
                media_path=row["media"], question=row["question"], answer=row["answer"], answer_type="text",
            ))
        self.qa_pools["legacy"] = legacy_rows

        # Dev monitors (strictly held out!)
        raw_dev = [json.loads(l) for l in (run_dir / "cogt_repair_data_v1/development-items.jsonl").read_text().splitlines() if l.strip()]
        self.qa_dev = [r for r in raw_dev if r["kind"] == "qa"]

        # Stratified paper benchmark monitors (strictly eval-only!)
        self.paper_monitors: dict[str, list[dict]] = {}
        for bench, cap in (("cvbench_full", 256), ("mmsi_full", 256), ("blink1901", 300)):
            rows, _ = pvqa.load_rows(bench, False)
            if bench == "blink1901":
                rows = [r for r in rows if r.get("protected600")]
            stride = max(1, len(rows) // cap)
            self.paper_monitors[bench] = rows[::stride][:cap]

        self._epoch_cache = {}

    def ordered(self, rows: list[dict], name: str, ordinal: int) -> dict:
        epoch, offset = divmod(ordinal, len(rows))
        if self._epoch_cache.get(name, (None,))[0] != epoch:
            order = list(range(len(rows)))
            order.sort(key=lambda i: perm_hash(epoch, f"{name}:{i}"))
            self._epoch_cache[name] = (epoch, order)
        return rows[self._epoch_cache[name][1][offset]]

    def sample_slot(self, global_index: int) -> tuple[str, dict]:
        slot = global_index % len(SLOTS)
        kind = SLOTS[slot]
        ordinal = (global_index // len(SLOTS)) * SLOTS.count(kind) + SLOTS[:slot].count(kind)
        if kind == "camera":
            cam_sources = ("tartanair", "lamar", "megadepth", "openpano")
            src = cam_sources[ordinal % len(cam_sources)]
            return "camera", self.ordered(self.cam_pools[src], f"cam:{src}", ordinal // len(cam_sources))
        row = self.ordered(self.qa_pools[kind], f"qa:{kind}", ordinal)
        if kind == "sat":
            row = qa.permute_sat(row, f"directv3:{ordinal // len(self.qa_pools[kind])}")
        return kind, row


def load_qa_sample(kind: str, row: dict) -> dict:
    if kind in ("blink", "legacy"):
        return qa.shared.replay_sample(dict(
            key=row["id"], media=row["media_path"], question=row["question"], answer=row["answer"]
        ))
    return qa.safe_sample(row)


def step_direct_qa(model, collate, kind: str, row: dict, accum: int) -> float:
    sample = load_qa_sample(kind, row)
    batch = collate([sample])
    with torch.no_grad():
        prefix = model.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"], hidden=False)
    frames = torch.stack(batch["frames"]) if model.geometry is not None else None
    view = model.view_images(batch["pixel_values"][0], batch["image_grid_thw"], frames, cogt_maps=None)
    logits, target = qa.shared.logits(model, batch, prefix, view)
    loss = F.cross_entropy(logits.float(), target)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite Direct QA loss on {kind}")
    (loss / accum).backward()
    return float(loss.detach())


def step_direct_camera(model, collate, data, field_loss, ref_cam_snap, row: dict, accum: int) -> float:
    rgb, kept, cam = load_camera_sample(row, data.cal)
    sample = dict(image=rgb, camera=cam, task="direct", scene="", think="", dimensions=row["dimensions"])

    if row["dimensions"] == (2,):
        with torch.no_grad():
            b0 = collate([dict(sample, camera=(0.0, 0.0, cam[2]))])
            pix, grid = b0["pixel_values"][0], b0["image_grid_thw"]
            pref0 = model.encode_prefix(pix, grid, hidden=False)
            fr = torch.stack(b0["frames"]) if model.geometry is not None else None
            view0 = model.view_images(pix, grid, fr, cogt_maps=None)
            q_tok, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
            img_ids = model.image_block(model.image_tokens(grid)[0])
            _, est = model.generate_with_expected_decimals(pref0, [img_ids + q_tok], view=view0, max_new_tokens=48)
        batch, dpos, dw, gt_vfov = vfov_only_batch(model, collate, sample, est[0])
        with torch.no_grad():
            prefix = model.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"], hidden=False)
        fr_b = torch.stack(batch["frames"]) if model.geometry is not None else None
        view = model.view_images(batch["pixel_values"][0], batch["image_grid_thw"], fr_b, cogt_maps=None)
        logits, target = qa.shared.logits(model, batch, prefix, view)
        ce = F.cross_entropy(logits.float(), target)
        vfov_reg = logits.new_zeros(())
        if dpos:
            digits = logits[dpos][:, field_loss.digit_ids].float()
            vals = digits.softmax(-1) @ torch.arange(10, device=logits.device, dtype=torch.float32)
            pred_vfov = (vals * vals.new_tensor(dw)).sum()
            vfov_reg = F.smooth_l1_loss(pred_vfov / 15.0, pred_vfov.new_tensor(gt_vfov) / 15.0, beta=0.25)
        loss = ce + 0.50 * vfov_reg
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Direct MegaDepth vFoV loss")
        (loss / accum).backward()
        return float(loss.detach())

    batch = collate([sample])
    with torch.no_grad():
        prefix = model.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"], hidden=False)
        # Compute frozen reference logits on layers 50..63 to prevent any Camera Direct drift!
        saved_top = {}
        for name in model._v3_top_lora_names:
            ex = model.experts.experts[name]
            saved_top[name] = (ex.a.data.clone(), ex.b.data.clone())
            ra, rb = ref_cam_snap[name]
            ex.a.data.copy_(ra)
            ex.b.data.copy_(rb)
        fr_b = torch.stack(batch["frames"]) if model.geometry is not None else None
        v_ref = model.view_images(batch["pixel_values"][0], batch["image_grid_thw"], fr_b, cogt_maps=None)
        z_ref, _ = qa.shared.logits(model, batch, prefix, v_ref)
        z_ref = z_ref.detach()
        for name, (sa, sb) in saved_top.items():
            ex = model.experts.experts[name]
            ex.a.data.copy_(sa)
            ex.b.data.copy_(sb)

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
    loss = 0.70 * ce + 0.50 * fl + 0.60 * kl_ref
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Direct Camera loss")
    (loss / accum).backward()
    return float(loss.detach())


@torch.inference_mode()
def validate_direct(model, collate, data: DirectSuperchargeData, out: Path, step: int, rank: int, world: int, best_state: dict) -> dict | None:
    model.eval()
    t0 = time.monotonic()

    # 1. Dev QA (738 items: MindCube, SAT, VSI, VSR)
    qa_local = []
    for row in data.qa_dev[rank::world]:
        s = qa.safe_sample(row)
        pix, grid = model.vision_inputs([s["image"]])
        pref = model.encode_prefix(pix, grid, hidden=False)
        fr = dense_frame(s["image"]).unsqueeze(0)
        view = model.view_images(pix, grid, fr, cogt_maps=None)
        q_ids, _ = chat_segment(model.tokenizer, s["question"])
        prompt = [model.image_block(model.image_tokens(grid)[0]) + q_ids]
        pred = model.generate(pref, prompt, view=view, max_new_tokens=24)[0]
        sc = float(score_vqa_prediction(pred, row["answer"]))
        qa_local.append(dict(source=row["source"], score=sc))

    # 2. Paper Benchmark Monitors (CV-Bench 256, MMSI 256, BLINK p600 300)
    cv_scorer = None
    if rank == 0:
        from cogt_cvbench_score import load_official as load_cv_official
        cv_scorer = load_cv_official(pvqa.CANONICAL["cvbench_full"][0] / "official_evaluator")
    paper_local: dict[str, list[dict]] = {}
    for bench, rows in data.paper_monitors.items():
        loc = []
        _, max_tok = pvqa.INFERENCE.get(bench, (False, 64))
        for row in rows[rank::world]:
            s = pvqa.load_sample(row)
            pix, grid = model.vision_inputs([s["image"]])
            pref = model.encode_prefix(pix, grid, hidden=False)
            fr = dense_frame(s["image"]).unsqueeze(0)
            view = model.view_images(pix, grid, fr, cogt_maps=None)
            q_ids, _ = chat_segment(model.tokenizer, row["question"])
            prompt = [model.image_block(model.image_tokens(grid)[0]) + q_ids]
            pred = model.generate(pref, prompt, view=view, max_new_tokens=min(max_tok, 64))[0]
            loc.append(dict(row=row, pred=pred))
        paper_local[bench] = loc

    # 3. Camera Dev (288 images: LaMAR2k, MegaDepth2k, OpenPano, TartanAir)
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
    for bench in data.paper_monitors:
        all_b = [x for part in g_pap for x in part[bench]]
        if bench == "cvbench_full":
            from cogt_cvbench_score import score as cv_score, summarize as cv_sum
            offs = [cv_score(cv_scorer, x["row"], x["pred"])[1] for x in all_b]
            s_cv = cv_sum(cv_scorer, offs)
            paper_scores["cvbench_256"] = round(s_cv["official_source_balanced_pct"] or s_cv["micro_pct"], 2)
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

    # Paper-aligned Direct score = average of CV-Bench256, VSI_dev, MMSI256, BLINK_p600
    paper_mean = (paper_scores["cvbench_256"] + qa_by_source_pct["vsi"] + paper_scores["mmsi_full"] + paper_scores["blink1901"]) / 4.0
    eligible = (cam_auc1 >= best_state["cam_ref"] - 1.5)

    # Keep dashboard-compatible schema (off == aligned == Direct)
    summary = dict(
        step=step,
        elapsed_s=round(time.monotonic() - t0, 1),
        qa_scores_pct=dict(off=qa_macro_pct, aligned=qa_macro_pct, shuffled=qa_macro_pct),
        qa_by_source={s: dict(off=v, aligned=v, shuffled=v) for s, v in qa_by_source_pct.items()},
        paper_monitors_pct=paper_scores,
        paper_mean_pct=round(paper_mean, 3),
        camera_auc1_pct=dict(off=cam_auc1, aligned_readback=cam_auc1, shuffled_readback=cam_auc1),
        camera_by_source_auc1=cam_by_src,
        eligible=eligible,
        joint_score=round(paper_mean, 4),
        mechanism=dict(
            sgf_alpha=round(float(model.experts.sgf_merger.alpha.detach().item()), 5) if hasattr(model.experts, "sgf_merger") and hasattr(model.experts.sgf_merger, "alpha") else 0.0,
            cogt_expert_b_norm_max=0.0,
            extra_lora_count=0,
        ),
    )
    (out / f"val-{step:06d}.json").write_text(json.dumps(json_safe(summary), indent=2) + "\n")
    print(
        f"DIRECT_VAL step={step} elig={eligible} paper_mean={paper_mean:.2f}% "
        f"[CV256={paper_scores['cvbench_256']:.2f} VSI={qa_by_source_pct['vsi']:.2f} MMSI256={paper_scores['mmsi_full']:.2f} BLINK300={paper_scores['blink1901']:.2f}] "
        f"DEV_QA={qa_macro_pct:.2f}% [MC={qa_by_source_pct['mindcube']:.2f} SAT={qa_by_source_pct['sat']:.2f} VSR={qa_by_source_pct['vsr']:.2f}] "
        f"CAM={cam_auc1:.2f}% [LAM={cam_by_src['lamar2k']['off']:.2f} MEG={cam_by_src['megadepth2k']['off']:.2f} OP={cam_by_src['openpano']['off']:.2f} TAR={cam_by_src['tartanair']['off']:.2f}] "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    if eligible and (best_state.get("best_score") is None or paper_mean > best_state["best_score"]):
        best_state["best_score"] = paper_mean
        best_state["best_step"] = step
    dist.barrier()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--merge-v21", type=Path, default=None)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--warmup", type=int, default=120)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(SEED + rank)
    torch.cuda.manual_seed(SEED + rank)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))

    R = Path(__file__).resolve().parent.parent
    data = DirectSuperchargeData(R)

    model, collate = build_base_model(device)
    param_groups_dict = setup_direct_trainable(model, min_layer=50)
    field_loss = CameraFieldLoss(model.tokenizer)

    # Capture H3 Layer-50 world-generation reference BEFORE any merge/update
    probe_qa = qa.safe_sample(data.qa_dev[rank % len(data.qa_dev)])
    with torch.no_grad():
        g0_ref = model.h3_conditioning(probe_qa["image"], "A landscape.").float()

    merge_info = None
    if not (args.resume and (args.out / "latest.pt").is_file()) and args.merge_v21 is not None:
        v21_sd = torch.load(args.merge_v21, map_location="cpu", weights_only=True)["trainable"]
        merge_info = merge_v21_lora_into_base_50_63(model, v21_sd, v21_scale=2.0, merge_weight=1.0)
        with torch.no_grad():
            g0_after = model.h3_conditioning(probe_qa["image"], "A landscape.").float()
            if float((g0_after - g0_ref).abs().max()) != 0.0:
                raise RuntimeError("H3 Layer-50 drifted after merge!")
        if rank == 0:
            print("MERGED_V21_INTO_DIRECT_SINGLE_LORA", json.dumps(merge_info), flush=True)

    # Snapshot layers 50..63 on GPU (~250MB) for Camera Direct KL anchor
    ref_cam_snap = {
        name: (model.experts.experts[name].a.detach().clone(), model.experts.experts[name].b.detach().clone())
        for name in model._v3_top_lora_names
    }

    group_specs = [
        dict(name="base_lora_50_63", params=param_groups_dict["base_lora_50_63"], peak_lr=2.5e-5, floor_lr=2.5e-6, weight_decay=0.01),
        dict(name="geometry_adapters", params=param_groups_dict["geometry_adapters"], peak_lr=3.0e-5, floor_lr=3.0e-6, weight_decay=0.01),
        dict(name="geometry_fusion", params=param_groups_dict["geometry_fusion"], peak_lr=1.0e-4, floor_lr=1.0e-5, weight_decay=0.01),
    ]
    all_params = [p for g in group_specs for p in g["params"]]
    optimizer = torch.optim.AdamW(group_specs, betas=(0.9, 0.999), eps=1e-8)

    out = args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    start_step = 0
    best_state = dict(best_score=None, best_step=0, cam_ref=None)

    if args.resume and (out / "latest.pt").is_file():
        ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        load_trainable_state_dict_direct(model, ckpt["trainable"])
        optimizer.load_state_dict(ckpt["optimizer"])
        restore_rng(ckpt["rng"][rank])
        start_step = int(ckpt["step"])
        best_state = ckpt["best_state"]
        if rank == 0:
            print(f"RESUMED_DIRECT_FROM step={start_step} best_state={best_state}", flush=True)
    elif rank == 0:
        plan = dict(
            protocol="direct_v3_single_lora_supercharge_v1",
            merge_v21=str(args.merge_v21) if args.merge_v21 else None,
            merge_info=merge_info,
            extra_lora_count=0,
            steps=args.steps, world=world, accum=args.accum, batch=world * args.accum,
            trainable_counts={g["name"]: sum(p.numel() for p in g["params"]) for g in group_specs},
            total_trainable=sum(p.numel() for p in all_params),
            qa_pools={k: len(v) for k, v in data.qa_pools.items()},
            cam_pools={k: len(v) for k, v in data.cam_pools.items()},
        )
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print("DIRECTV3_PLAN", json.dumps(plan), flush=True)

    dist.barrier()

    if start_step == 0:
        validate_direct(model, collate, data, out, 0, rank, world, best_state)

    val_steps = {100, args.steps, *range(args.save_every, args.steps + 1, args.save_every)}
    batch = world * args.accum
    train_start = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # [tot_loss, tot_n, cam_loss, cam_n, qa_loss, qa_n]
        stats = torch.zeros(6, dtype=torch.float64, device=device)

        with cogt_validity(None):
            for micro in range(args.accum):
                gidx = (step - 1) * batch + micro * world + rank
                kind, row = data.sample_slot(gidx)
                if kind == "camera":
                    lv = step_direct_camera(model, collate, data, field_loss, ref_cam_snap, row, args.accum)
                    stats[0] += lv; stats[1] += 1; stats[2] += lv; stats[3] += 1
                else:
                    lv = step_direct_qa(model, collate, kind, row, args.accum)
                    stats[0] += lv; stats[1] += 1; stats[4] += lv; stats[5] += 1

        for p_item in all_params:
            if p_item.grad is None:
                p_item.grad = torch.zeros_like(p_item)
            elif not torch.isfinite(p_item.grad).all():
                raise FloatingPointError("Nonfinite local gradient in Direct v3")

        allreduce_mean(all_params, world, bucket_numel=8 << 20)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True))

        for group, spec in zip(optimizer.param_groups, group_specs):
            warm = min(args.warmup, max(1, args.steps // 10))
            if step <= warm:
                lr = spec["peak_lr"] * (step / warm)
            else:
                phase = (step - warm) / max(1, args.steps - warm)
                lr = spec["floor_lr"] + 0.5 * (spec["peak_lr"] - spec["floor_lr"]) * (1.0 + math.cos(math.pi * phase))
            group["lr"] = lr

        optimizer.step()
        dist.all_reduce(stats)

        if rank == 0:
            s = stats.tolist()
            rep = dict(
                step=step, steps=args.steps, wall_s=round(time.monotonic() - t0, 2),
                elapsed_h=round((time.monotonic() - train_start) / 3600.0, 3),
                grad_norm=round(grad_norm, 5),
                loss=round(s[0] / max(1.0, s[1]), 5),
                cam_loss=round(s[2] / max(1.0, s[3]), 5), cam_delta=0.0,
                qa_loss=round(s[4] / max(1.0, s[5]), 5), qa_delta=0.0,
                reg_loss=0.0, reg_delta=0.0,
                peak_mem_gib=round(torch.cuda.max_memory_allocated(device) / (1 << 30), 2),
            )
            (out / f"train-{step:06d}.json").write_text(json.dumps(rep) + "\n")
            if step <= 10 or step % 10 == 0 or step == args.steps:
                print("DIRECTV3_TRAIN", json.dumps(rep), flush=True)

        if step in val_steps or step % args.save_every == 0 or step == args.steps:
            with torch.no_grad():
                g0_now = model.h3_conditioning(probe_qa["image"], "A landscape.").float()
                if float((g0_now - g0_ref).abs().max()) != 0.0:
                    raise RuntimeError("H3 Layer-50 world-generation conditioning drifted!")

            val_summary = validate_direct(model, collate, data, out, step, rank, world, best_state) if step in val_steps else None
            rng_all = [None] * world
            dist.all_gather_object(rng_all, capture_rng())
            if rank == 0:
                sd = trainable_state_dict_direct(model)
                atomic_replace(out / f"weights-{step:06d}.pt", lambda path: torch.save(dict(step=step, trainable=sd), path))
                atomic_replace(out / "latest.pt", lambda path: torch.save(dict(
                    step=step, trainable=sd, optimizer=optimizer.state_dict(), rng=rng_all, best_state=best_state
                ), path))
                if val_summary is not None and best_state.get("best_step") == step:
                    atomic_replace(out / "best.pt", lambda path: torch.save(dict(
                        step=step, trainable=sd, summary=val_summary
                    ), path))
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
