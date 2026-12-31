"""Multi-node counterfactual CoGT v2.1 training (upgraded multi-frame representation + 9,280 VSI items).

Supports `--init-from` warm-start from converged CoGT v2 checkpoints (exact step-0 equivalence!).
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import train as qa
import cogt_train as legacy
from cogt_joint_counterfactual_trial import native_targets
from cogt_joint_pair_loss import answer_batches, measure_answers
from cogt_joint_trial import gain_loss, predict, retention
from cogt_joint_video_prefix import _VideoReadout as SharedPrefixReadout


def region_interaction(a, w, base, strength, teacher_supported=True):
    separation = 0.5 * F.relu(a.new_tensor(strength) - (a - w)).square() if strength > 0 else a.new_zeros(())
    guard = (0.5 * F.relu(base.detach() - a).square() + 0.5 * (w - base.detach()).square()) if teacher_supported else (a + w) * 0.0
    return separation + guard


def teacher_supports_answer(ref, target, answer, tokenizer=None):
    if ref.ndim != 2 or target.ndim != 1 or len(target) != len(ref) or not len(target):
        raise ValueError("A nonempty native answer and its corresponding teacher logits are required")
    text = str(answer)
    if not text.strip():
        raise ValueError("Empty native QA answer")
    pos = 0
    if text != text.lstrip() or text.lstrip().startswith("<answer>"):
        if tokenizer is None:
            raise ValueError("A tokenizer is required to skip answer formatting")
        ids = target.detach().cpu().tolist()
        pos = None
        for end in range(1, len(ids) + 1):
            part = tokenizer.decode(ids[:end], skip_special_tokens=False).lstrip()
            if not part or "<answer>".startswith(part):
                continue
            content = part.removeprefix("<answer>").lstrip() if part.startswith("<answer>") else part
            if content and not content.startswith(("<|", "</answer>")):
                pos = end - 1
                break
        if pos is None:
            return False
    return bool(ref[pos].detach().argmax() == target[pos])


def truth_margin(z, target, decision):
    if decision is None:
        return z.new_zeros(())
    options, gold = decision
    if target[0].item() != options[gold]:
        raise ValueError("Native correct option and target differ")
    rivals = [token for i, token in enumerate(options) if i != gold]
    return F.relu(0.5 - z[0, options[gold]] + torch.logsumexp(z[0, rivals], 0))


from cogt_postrepair_masked_context_v2 import cogt_validity
from cogt_postrepair_rank_trainstate import capture_rng, restore_rng
from field_loss import CameraFieldLoss
from spatialworld_r1_state.understanding.camera_text import QUESTIONS, answer_text
from spatialworld_r1_state.understanding.experts import experts_disabled
from spatialworld_r1_state.understanding.geometry_weights import attach_checkpoint_geometry, load_checkpoint_experts
from spatialworld_r1_state.understanding.model import H3Understanding, IGNORE_INDEX, chat_segment
from spatialworld_r1_state.understanding.train import CameraCollator, allreduce_mean, dense_frame
from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import verified_checkpoint

from cogt_v2_1_arch import attach_cogt_v2_1, atomic_replace, load_trainable_state_dict, trainable_state_dict
from cogt_v2_1_data import CoGTV21Data
from cogt_v2_1_eval import validate_all
from cogt_v2_cache_camera import load_camera_sample


def find_text_h3() -> Path:
    for p in (
        Path(""),
        Path(""),
        Path(""),
    ):
        if (p / "text_encoder/config.json").is_file() and (p / "processor").is_dir():
            return p
    return Path("")


def build_base_model(device: torch.device):
    release_path, _, _ = verified_checkpoint()
    release_dir = Path(release_path).parent
    cfg = json.loads((release_dir / "state.json").read_text())["config"]
    h3 = find_text_h3()
    model = H3Understanding.from_h3(
        h3, device=device, rank=cfg["expert_rank"], alpha=cfg["expert_alpha"],
        generation_layer=cfg["generation_layer"], free_top_layers=cfg["free_top_layers"],
        understanding_view=cfg["understanding_view"], checkpointing=True,
    )
    attach_checkpoint_geometry(model, release_dir, dict(cfg))
    if cfg.get("cogt_view"):
        model.attach_cogt_maps(num_maps=3)
    if cfg.get("sgf_view"):
        model.attach_sgf()
    load_checkpoint_experts(model, Path(release_path))
    collate = CameraCollator(str(h3), 320, understanding_view=True, dense=True, decimals=2)
    return model, collate


def vfov_only_batch(model, collate, sample: dict, prior_cam):
    vfov = float(sample["camera"][2])
    value = f"{vfov:.2f}"
    if prior_cam is None or not all(map(math.isfinite, prior_cam[:2])):
        question = "What is the vertical field of view of the camera that took this picture? Answer in degrees."
        answer = f"<answer>vertical FoV {value}°</answer>"
    else:
        question = QUESTIONS["direct"]
        answer = answer_text("direct", (prior_cam[0], prior_cam[1], vfov), decimals=2)
    b = collate([sample])
    img_ids = model.image_block(model.image_tokens(b["image_grid_thw"])[0])
    head, _ = chat_segment(model.tokenizer, question)
    body = model.tokenizer(f"{answer}<|im_end|>", add_special_tokens=False, return_offsets_mapping=True)
    ids = img_ids + head
    start = answer.index("vertical FoV ") + len("vertical FoV ")
    end = start + len(value)
    labels = [
        tok if left < end and right > start else IGNORE_INDEX
        for tok, (left, right) in zip(body["input_ids"], body["offset_mapping"])
    ]
    digit_ids = list(range(15, 25))
    digit_pos, digit_weights = [], []
    radix = value.index(".")
    for pos_in_body, (tok, (left, right)) in enumerate(zip(body["input_ids"], body["offset_mapping"])):
        if left < end and right > start and tok in digit_ids:
            offset = left - start
            exp = radix - offset - (offset < radix)
            digit_pos.append(pos_in_body)
            digit_weights.append(10.0 ** exp)
    kept_indices = [i for i, l in enumerate(labels) if l != IGNORE_INDEX]
    kept_pos = [kept_indices.index(p) for p in digit_pos]
    full_batch = dict(
        b,
        ids=torch.tensor([ids + body["input_ids"]]),
        labels=torch.tensor([[IGNORE_INDEX] * len(ids) + labels]),
    )
    return full_batch, kept_pos, digit_weights, vfov


def off_fingerprint(model, collate, sample: dict) -> str:
    import hashlib
    with torch.no_grad(), cogt_validity(None):
        b = collate([sample])
        pix, grid = b["pixel_values"][0], b["image_grid_thw"]
        pref = model.encode_prefix(pix, grid, hidden=False)
        fr = torch.stack(b["frames"]) if model.geometry is not None else None
        view = model.view_images(pix, grid, fr, cogt_maps=None)
        logits, _ = qa.shared.logits(model, b, pref, view)
        return hashlib.sha256(logits.detach().cpu().float().numpy().tobytes()).hexdigest()


def step_camera(model, collate, data, field_loss, row: dict, index: int, accum: int):
    rgb, kept, cam = load_camera_sample(row, data.cal)
    sample = dict(image=rgb, camera=cam, task="direct", scene="", think="", dimensions=row["dimensions"])
    aligned_map, _, _, _ = data.cam_maps.load(row["key"], rgb, model.device)
    donor_info = data.find_camera_donor(row, rgb, cam, index)
    if donor_info is None:
        return 0.0, 0.0, 0

    drow, drgb, dcam = donor_info
    wrong_map, _, _, _ = data.cam_maps.load(drow["key"], drgb, model.device)

    if row["dimensions"] == (2,):
        # MegaDepth vFoV-only supervision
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
            prefix = model.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"])
            z_dir, target = predict(model, batch, prefix, None, None)

        z_w, t_w = predict(model, batch, prefix, wrong_map, None)
        ce_w = F.cross_entropy(z_w, t_w)
        kl_w = retention(z_w, z_dir)
        with torch.no_grad():
            z_a0, _ = predict(model, batch, prefix, aligned_map, None)
            ce_a0 = F.cross_entropy(z_a0, t_w)
            delta = ce_w.detach() - ce_a0
            slope = torch.sigmoid(0.20 - delta)
        loss_w = 1.50 * kl_w - 0.80 * slope * ce_w
        if not torch.isfinite(loss_w):
            raise FloatingPointError("Nonfinite vFoV camera wrong loss")
        (loss_w / accum).backward()
        total = float((1.50 * kl_w + 0.80 * F.softplus(0.20 - delta)).detach())
        del z_w, ce_w, kl_w, loss_w

        z_a, t_a = predict(model, batch, prefix, aligned_map, None)
        ce_a = F.cross_entropy(z_a, t_a)
        vfov_reg = z_a.new_zeros(())
        if dpos:
            digit_ids = field_loss.digit_ids
            digits = z_a[dpos][:, digit_ids].float()
            vals = digits.softmax(-1) @ torch.arange(10, device=z_a.device, dtype=torch.float32)
            pred_vfov = (vals * vals.new_tensor(dw)).sum()
            vfov_reg = F.smooth_l1_loss(pred_vfov / 15.0, pred_vfov.new_tensor(gt_vfov) / 15.0, beta=0.25)

        loss_a = 0.60 * ce_a + 0.50 * vfov_reg + 0.80 * slope * ce_a
        if not torch.isfinite(loss_a):
            raise FloatingPointError("Nonfinite vFoV camera aligned loss")
        (loss_a / accum).backward()
        total += float((0.60 * ce_a + 0.50 * vfov_reg).detach())
        return total, float(delta), 1

    # Full 3-DoF camera (OpenPano, LaMAR, TartanAir)
    other_sample = dict(image=drgb, camera=dcam, task="direct", scene="", think="", dimensions=(0, 1, 2))
    batches = native_targets(model, collate, sample, other_sample, True)
    size = max(int((b["labels"][0] != -100).sum()) for b in batches)
    odds = lambda p: (p[0] - p[1]) / size

    with torch.no_grad():
        prefix = model.encode_prefix(batches[0]["pixel_values"][0], batches[0]["image_grid_thw"])
        p_d, z_d, tar = measure_answers(model, batches, prefix, None, None)
        odds_d = odds(p_d)
        p_a0, _, _ = measure_answers(model, batches, prefix, aligned_map, None)
        p_w0, _, _ = measure_answers(model, batches, prefix, wrong_map, None)
        delta = odds(p_a0) - odds(p_w0)
        slope = torch.sigmoid(0.25 - delta)

    p_w, z_w, _ = measure_answers(model, batches, prefix, wrong_map, None)
    kl_w = retention(z_w, z_d)
    val_w = 0.80 * slope * odds(p_w) + 1.50 * kl_w
    if not torch.isfinite(val_w):
        raise FloatingPointError("Nonfinite camera wrong loss")
    (val_w / accum).backward()
    loss_val = float((1.50 * kl_w + 0.80 * F.softplus(0.25 - delta)).detach())
    del p_w, z_w, kl_w, val_w

    p_a, z_a, t_a = measure_answers(model, batches, prefix, aligned_map, None)
    ce_a = F.cross_entropy(z_a, t_a)
    fl_a = field_loss(z_a, t_a, sample, "direct")
    guard = 0.35 * F.relu(odds_d - odds(p_a)) * float(odds_d > 0)
    if float(odds_d) > 0:
        guard = guard + 0.15 * retention(z_a, z_d)
    val_a = 0.60 * ce_a + 0.50 * fl_a - 0.80 * slope * odds(p_a) + guard
    if not torch.isfinite(val_a):
        raise FloatingPointError("Nonfinite camera aligned loss")
    (val_a / accum).backward()
    loss_val += float((0.60 * ce_a + 0.50 * fl_a + guard).detach())
    return loss_val, float(delta), 1


def step_qa(model, collate, data, option_ids, row: dict, index: int, accum: int):
    is_video = bool(row.get("source_video"))
    path = SharedPrefixReadout(model) if is_video else model
    sample, aligned_map, aligned_mask = data.load_qa_sample_and_maps(row, model.device, is_dev=False)
    batch = collate([sample])
    donor_info = data.find_qa_donor(row, sample, aligned_map.shape, aligned_mask, index)

    with torch.no_grad():
        prefix = path.encode_prefix(batch["pixel_values"][0], batch["image_grid_thw"])
        z_dir, ref_target = predict(path, batch, prefix, None, None)

    teacher_ok = teacher_supports_answer(z_dir, ref_target, sample["answer"], model.tokenizer)
    decision = legacy.decision_choices(row, option_ids)

    if decision is None or donor_info is None:
        nll_dir = F.cross_entropy(z_dir, ref_target).detach()
        delta_val = 0.0
        total_loss = 0.0
        if donor_info is not None:
            _, _, dmaps, dmask = donor_info
            wrong_map = dmaps.to(model.device)
            wrong_mask = dmask.to(model.device) if dmask is not None else None
            z_w, t_w = predict(path, batch, prefix, wrong_map, wrong_mask)
            ce_w = F.cross_entropy(z_w, t_w)
            kl_w = retention(z_w, z_dir)
            with torch.no_grad():
                z_a0, _ = predict(path, batch, prefix, aligned_map, aligned_mask)
                ce_a0 = F.cross_entropy(z_a0, ref_target)
                delta = ce_w.detach() - ce_a0
                slope = torch.sigmoid(0.20 - delta)
            delta_val = float(delta)
            loss_w = 1.50 * kl_w - 0.80 * slope * ce_w
            (loss_w / accum).backward()
            total_loss += float((1.50 * kl_w + 0.80 * F.softplus(0.20 - delta)).detach())
            del z_w, ce_w, kl_w, loss_w

        z_a, t_a = predict(path, batch, prefix, aligned_map, aligned_mask)
        ce_a = F.cross_entropy(z_a, t_a)
        guard = 0.35 * F.relu(ce_a - nll_dir)
        if teacher_ok:
            guard = guard + 0.15 * retention(z_a, z_dir)
        slope_a = slope if donor_info is not None else 0.0
        loss_a = 0.60 * ce_a + guard + 0.80 * slope_a * ce_a
        if not torch.isfinite(loss_a):
            raise FloatingPointError("Nonfinite numeric QA loss")
        (loss_a / accum).backward()
        total_loss += float((0.60 * ce_a + guard).detach())
        return total_loss, delta_val, int(not teacher_ok), int(donor_info is not None)

    donor, dsample, dmaps, dmask = donor_info
    wrong_map = dmaps.to(model.device)
    wrong_mask = dmask.to(model.device) if dmask is not None else None
    batches = None
    try:
        if sample["answer"] != dsample["answer"]:
            batches = answer_batches(path, collate, sample, dsample["answer"])
        elif sample["answer"].lower() in ("yes", "no"):
            batches = answer_batches(path, collate, sample, "no" if sample["answer"].lower() == "yes" else "yes")
        else:
            from regression import CHOICES
            _, gold = decision
            n_opts = len(row.get("options") or ())
            batches = answer_batches(path, collate, sample, CHOICES[(gold + 1) % max(2, n_opts)])
    except ValueError:
        batches = None
    if batches is None:
        z_w, _ = predict(path, batch, prefix, wrong_map, wrong_mask)
        kl_w = retention(z_w, z_dir)
        (1.50 * kl_w / accum).backward()
        loss_val = float((1.50 * kl_w).detach())
        del z_w, kl_w
        z_a, t_a = predict(path, batch, prefix, aligned_map, aligned_mask)
        ce_a = F.cross_entropy(z_a, t_a)
        extra = gain_loss(z_a, z_dir, t_a, decision) if teacher_ok else truth_margin(z_a, t_a, decision)
        guard = 0.15 * retention(z_a, z_dir) if teacher_ok else 0.0
        val_a = 0.60 * ce_a + 0.25 * extra + guard
        (val_a / accum).backward()
        return float(loss_val + val_a.detach()), 0.0, int(not teacher_ok), 0
    size = max(int((b["labels"][0] != -100).sum()) for b in batches)
    odds = lambda p: (p[0] - p[1]) / size

    with torch.no_grad():
        p_d, _, _ = measure_answers(path, batches, prefix, None, None)
        p_a0, _, _ = measure_answers(path, batches, prefix, aligned_map, aligned_mask)
        p_w0, _, _ = measure_answers(path, batches, prefix, wrong_map, wrong_mask)
        delta = odds(p_a0) - odds(p_w0)
        slope = torch.sigmoid(0.25 - delta)

    p_w, z_w, _ = measure_answers(path, batches, prefix, wrong_map, wrong_mask)
    kl_w = retention(z_w, z_dir)
    val_w = 1.50 * kl_w + 0.80 * slope * odds(p_w)
    (val_w / accum).backward()
    total_loss = float((1.50 * kl_w + 0.80 * F.softplus(0.25 - delta)).detach())
    del p_w, z_w, kl_w, val_w

    p_a, z_a, t_a = measure_answers(path, batches, prefix, aligned_map, aligned_mask)
    ce_a = F.cross_entropy(z_a, t_a)
    extra = gain_loss(z_a, z_dir, t_a, decision) if teacher_ok else truth_margin(z_a, t_a, decision)
    guard = 0.15 * retention(z_a, z_dir) if teacher_ok else 0.0
    val_a = 0.60 * ce_a + 0.25 * extra + guard - 0.80 * slope * odds(p_a)
    if not torch.isfinite(val_a):
        raise FloatingPointError("Nonfinite MC QA loss")
    (val_a / accum).backward()
    total_loss += float((0.60 * ce_a + 0.25 * extra + guard).detach())
    return total_loss, float(delta), int(not teacher_ok), 1


def step_vsr_region(model, collate, data, index: int, accum: int):
    reg = data.region
    if reg._lookup is None:
        reg._lookup = {r["key"]: r for r in data.qa_pools["vsr"]}
    r = reg.row(index)
    x, y = reg._lookup[r["key"]], reg._lookup[r["donor"]]
    s, am, _ = data.load_qa_sample_and_maps(x, model.device, is_dev=False)
    t, wm, _ = data.load_qa_sample_and_maps(y, model.device, is_dev=False)
    if s["image"].size != t["image"].size or am.shape != wm.shape:
        return 0.0, 0.0, 0, 0

    batch = answer_batches(model, collate, s, "no" if s["answer"] == "yes" else "yes")
    length = max(int((v["labels"][0] != -100).sum()) for v in batch)
    odds = lambda p: (p[0] - p[1]) / length

    with torch.no_grad():
        prefix = model.encode_prefix(batch[0]["pixel_values"][0], batch[0]["image_grid_thw"])
        p0, z0, tokens = measure_answers(model, batch, prefix, None, None)
        pa, _, _ = measure_answers(model, batch, prefix, am, None)
        pw, _, _ = measure_answers(model, batch, prefix, wm, None)
        base = odds(p0).float()

    teacher_ok = teacher_supports_answer(z0, tokens, s["answer"], model.tokenizer)
    a = odds(pa).detach().float().requires_grad_()
    w = odds(pw).detach().float().requires_grad_()
    val = region_interaction(a, w, base, r["target"], teacher_ok)
    da, dw = torch.autograd.grad(val, (a, w))
    total_loss = float(val.detach())

    for geo, deriv, is_wrong in ((wm, dw, True), (am, da, False)):
        p, z, g = measure_answers(model, batch, prefix, geo, None)
        preserve = (1.50 if is_wrong else 0.20) * retention(z, z0)
        if not is_wrong and not teacher_ok:
            preserve = preserve + 0.60 * F.cross_entropy(z, g)
        back = odds(p) * deriv.detach() + preserve
        (back / accum).backward()
        total_loss += float(preserve.detach())

    return total_loss, float((a - w).detach()), int(not teacher_ok), 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--camera-cache", type=Path, required=True)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--warmup", type=int, default=160)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-val", action="store_true")
    args = p.parse_args()

    rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(20261121 + rank)
    torch.cuda.manual_seed(20261121 + rank)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))

    R = Path(__file__).resolve().parent.parent
    data = CoGTV21Data(
        camera_cache_root=args.camera_cache,
        repair_data_dir=R / "cogt_repair_data_v1",
        vsi_full_train_jsonl=R / "vsi_fullspan12_v2/train.jsonl",
        framewise_train_index=R / "cogt_framewise512_cache_v1/train-map-index.jsonl",
        framewise_dev_index=R / "cogt_framewise512_cache_v1/development-map-index.jsonl",
        static_train_cache=R / "cogt_fullspan400_train_mixed",
        static_dev_cache=R / "cogt_fullspan400_development_mixed",
        region_manifest=R / "cogt_joint_20261119/large-region-input-dfd208ec0e639d15/manifest.json",
    )

    model, collate = build_base_model(device)
    param_groups_dict = attach_cogt_v2_1(model, expert_layers=range(48, 64), expert_rank=16, expert_alpha=32.0)
    field_loss = CameraFieldLoss(model.tokenizer)
    option_ids = legacy.class_ids(model.tokenizer)

    warm_started = False
    if not (args.resume and (args.out / "latest.pt").is_file()) and args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        load_res = load_trainable_state_dict(model, init_ckpt["trainable"], strict=False)
        warm_started = True
        if rank == 0:
            print(f"WARM_STARTED_FROM {args.init_from} step={init_ckpt.get('step')} load_res={load_res}", flush=True)

    probe_qa = qa.safe_sample(data.qa_dev[rank % len(data.qa_dev)])
    frozen_off = off_fingerprint(model, collate, probe_qa)
    with torch.no_grad(), experts_disabled():
        g0_ref = model.h3_conditioning(probe_qa["image"], "A landscape.").float()

    sgf_mod = model.experts.cogt_v2_sgf
    base_alpha_params = [sgf_mod.alpha_attn, sgf_mod.alpha_local]
    base_alpha_ids = {id(x) for x in base_alpha_params}
    base_sgf_rest = [x for x in param_groups_dict["cogt_sgf"] if id(x) not in base_alpha_ids]

    mf_alpha_params = [sgf_mod.alpha_mf]
    mf_sgf_rest = [x for x in param_groups_dict["mf_sgf"] if id(x) != id(sgf_mod.alpha_mf)]
    mf_new_params = param_groups_dict["mf_encoder"] + mf_sgf_rest

    if warm_started:
        group_specs = [
            dict(name="mf_alpha", params=mf_alpha_params, peak_lr=2.0e-3, floor_lr=2.0e-4, weight_decay=0.0),
            dict(name="mf_modules", params=mf_new_params, peak_lr=2.0e-4, floor_lr=2.0e-5, weight_decay=0.01),
            dict(name="alpha_gates", params=base_alpha_params, peak_lr=5.0e-4, floor_lr=5.0e-5, weight_decay=0.0),
            dict(name="map_encoder", params=param_groups_dict["map_encoder"], peak_lr=5.0e-5, floor_lr=5.0e-6, weight_decay=0.01),
            dict(name="cogt_sgf", params=base_sgf_rest, peak_lr=3.0e-5, floor_lr=3.0e-6, weight_decay=0.01),
            dict(name="cogt_experts", params=param_groups_dict["cogt_experts"], peak_lr=1.0e-5, floor_lr=1.0e-6, weight_decay=0.0),
        ]
    else:
        group_specs = [
            dict(name="mf_alpha", params=mf_alpha_params, peak_lr=2.0e-3, floor_lr=2.0e-4, weight_decay=0.0),
            dict(name="mf_modules", params=mf_new_params, peak_lr=2.0e-4, floor_lr=2.0e-5, weight_decay=0.01),
            dict(name="alpha_gates", params=base_alpha_params, peak_lr=2.0e-3, floor_lr=2.0e-4, weight_decay=0.0),
            dict(name="map_encoder", params=param_groups_dict["map_encoder"], peak_lr=2.0e-4, floor_lr=2.0e-5, weight_decay=0.01),
            dict(name="cogt_sgf", params=base_sgf_rest, peak_lr=1.0e-4, floor_lr=1.0e-5, weight_decay=0.01),
            dict(name="cogt_experts", params=param_groups_dict["cogt_experts"], peak_lr=2.5e-5, floor_lr=2.5e-6, weight_decay=0.0),
        ]
    all_params = [p for g in group_specs for p in g["params"]]
    optimizer = torch.optim.AdamW(group_specs, betas=(0.9, 0.999), eps=1e-8)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start_step = 0
    best_state = dict(best_score=None, best_step=0)

    if args.resume and (out / "latest.pt").is_file():
        ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        load_trainable_state_dict(model, ckpt["trainable"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        restore_rng(ckpt["rng"][rank])
        start_step = int(ckpt["step"])
        best_state = ckpt["best_state"]
        if rank == 0:
            print(f"RESUMED_FROM step={start_step} best_state={best_state}", flush=True)
    elif rank == 0:
        plan = dict(
            protocol="cogt_v2_1_multiframe_unified_v1",
            init_from=str(args.init_from) if args.init_from else None,
            steps=args.steps, world=world, accum=args.accum, batch=world * args.accum,
            trainable_counts={g["name"]: sum(p.numel() for p in g["params"]) for g in group_specs},
            total_trainable=sum(p.numel() for p in all_params),
            camera_train=len(data.cam_train), camera_dev=len(data.cam_dev),
            qa_train=len(data.qa_train), vsi_train=len(data.qa_pools["vsi"]), qa_dev=len(data.qa_dev),
        )
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print("COGTV21_PLAN", json.dumps(plan), flush=True)

    dist.barrier()

    if start_step == 0 and (not args.smoke or args.smoke_val):
        validate_all(model, collate, data, out, 0, rank, world, best_state)

    if args.smoke:
        val_steps = {args.steps} if args.smoke_val else set()
    else:
        val_steps = {100, args.steps, *range(args.save_every, args.steps + 1, args.save_every)}
    batch = world * args.accum
    train_start = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        stats = torch.zeros(12, dtype=torch.float64, device=device)

        for micro in range(args.accum):
            gidx = (step - 1) * batch + micro * world + rank
            kind, row = data.sample_slot(gidx)
            if kind == "camera":
                lval, delta, n = step_camera(model, collate, data, field_loss, row, gidx, args.accum)
                stats[0] += lval; stats[1] += n; stats[2] += lval; stats[3] += n; stats[4] += delta
            elif kind == "vsr_region":
                lval, delta, rej, n = step_vsr_region(model, collate, data, row["index"], args.accum)
                stats[0] += lval; stats[1] += n; stats[8] += lval; stats[9] += n; stats[10] += delta; stats[11] += rej
            else:
                lval, delta, rej, n_pair = step_qa(model, collate, data, option_ids, row, gidx, args.accum)
                stats[0] += lval; stats[1] += 1; stats[5] += lval; stats[6] += 1; stats[7] += delta; stats[11] += rej

        for p_item in all_params:
            if p_item.grad is None:
                p_item.grad = torch.zeros_like(p_item)
            elif not torch.isfinite(p_item.grad).all():
                raise FloatingPointError("Nonfinite local gradient")

        allreduce_mean(all_params, world, bucket_numel=8 << 20)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 0.5, error_if_nonfinite=True))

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
            n_tot = max(1.0, s[1])
            exp_b_max = max(
                (float(ex.b.detach().float().norm().item()) for n, ex in model.experts.experts.items() if n.startswith("cogtv2_")),
                default=0.0,
            )
            rep = dict(
                step=step, steps=args.steps, wall_s=round(time.monotonic() - t0, 2),
                elapsed_h=round((time.monotonic() - train_start) / 3600.0, 3),
                grad_norm=round(grad_norm, 5), loss=round(s[0] / n_tot, 5),
                cam_loss=round(s[2] / max(1.0, s[3]), 5), cam_delta=round(s[4] / max(1.0, s[3]), 5),
                qa_loss=round(s[5] / max(1.0, s[6]), 5), qa_delta=round(s[7] / max(1.0, s[6]), 5),
                reg_loss=round(s[8] / max(1.0, s[9]), 5), reg_delta=round(s[10] / max(1.0, s[9]), 5),
                teacher_rejected=int(s[11]),
                alpha_attn=round(float(model.experts.cogt_v2_sgf.alpha_attn.item()), 5),
                alpha_local=round(float(model.experts.cogt_v2_sgf.alpha_local.item()), 5),
                alpha_mf=round(float(model.experts.cogt_v2_sgf.alpha_mf.item()), 5),
                mf_out_proj_norm=round(float(model.experts.cogt_v2_encoder.mf_out_proj.weight.detach().float().norm().item()), 5),
                cogt_expert_b_norm_max=round(exp_b_max, 5),
                peak_mem_gib=round(torch.cuda.max_memory_allocated(device) / (1 << 30), 2),
            )
            (out / f"train-{step:06d}.json").write_text(json.dumps(rep) + "\n")
            if step <= 10 or step % 10 == 0 or step == args.steps:
                print("COGTV21_TRAIN", json.dumps(rep), flush=True)

        if step in val_steps or (not args.smoke and step % args.save_every == 0) or step == args.steps:
            if off_fingerprint(model, collate, probe_qa) != frozen_off:
                raise RuntimeError("Direct off_fingerprint changed!")
            with torch.no_grad(), experts_disabled():
                g0_now = model.h3_conditioning(probe_qa["image"], "A landscape.").float()
                if float((g0_now - g0_ref).abs().max()) != 0.0:
                    raise RuntimeError("H3 Layer-50 generation tap changed!")

            val_summary = validate_all(model, collate, data, out, step, rank, world, best_state) if step in val_steps else None
            rng_all = [None] * world
            dist.all_gather_object(rng_all, capture_rng())
            if rank == 0:
                sd = trainable_state_dict(model)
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
