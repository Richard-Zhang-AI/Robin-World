"""Run archived CV/EASI and BLINK questions on a pinned QA and CoGT bundle."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from cogt_paper_eval import ROOT, atomic_write, build_model, digest, file_pin, json_safe
from cogt_paper_image import POLICY, description as image_policy, identity as image_identity, prepare as prepare_image
from cogt_paper_cache_lock import prefetch_lease


COUNTS = {"cvbench": 600, "mmsi_bench": 600, "erqa": 400, "blink600": 600, "blink1901": 1901,
          "vsi_official": 5130, "vsi590k_legacy": 467, "cvbench_full": 2638,
          "mmsi_full": 1000, "mmsi600_all": 600, "erqa_all": 400}
EASI = ROOT / "runs/puffin_joint_calib_regression_20261112/easi"
BLINK = ROOT / "data/blink"
RUN = Path(__file__).resolve().parent
CANONICAL = {"cvbench_full": (RUN / "cvbench_full_data", 2638),
             "mmsi_full": (RUN / "easi_all_images/mmsi_bench", 1000),
             "mmsi600_all": (RUN / "easi_all_images/mmsi_bench", 1000),
             "erqa_all": (RUN / "easi_all_images/erqa", 400)}
INFERENCE = {"cvbench_full": (False, 128), "blink1901": (False, 16), "blink600": (True, 24),
             "vsi_official": (False, 128), "mmsi_full": (False, 128),
             "mmsi600_all": (False, 128), "erqa_all": (False, 128)}
MIXED_RECIPE = "joint4_camera_normal_depth1_camera45_v1"
PHYSICAL_SHARE = ""
PARENT_DEVELOPMENT = RUN / "paper_parent_qa2000_development.json"
PARENT_ALIASES = {"cvbench":"cvbench_full", "mmsi_bench":"mmsi_full", "mmsi600_all":"mmsi_full",
                  "erqa":"erqa_all", "blink600":"blink1901"}


def parent_development_contract(benchmark, manifest=None):
    name = PARENT_ALIASES.get(benchmark, benchmark)
    if name not in ("cvbench_full", "mmsi_full", "erqa_all", "blink1901"):
        return None
    receipt = json.loads(PARENT_DEVELOPMENT.read_text())
    if receipt["parent_step"] != 2000 or (manifest is not None and
            receipt["parent_sha256"] != manifest["qa"]["sha256"]):
        raise ValueError("Parent development IDs belong to different inherited QA weights")
    for path, expected in receipt["source_sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Historical parent validation source changed: " + path)
    cohort = receipt["cohorts"][name]
    ids = [row["key"] for row in cohort["rows"]]
    if (len(ids) != cohort["n"] or len(set(ids)) != len(ids) or
            hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest() != cohort["ids_sha256"]):
        raise ValueError("Parent development IDs no longer match their fixed receipt")
    return dict(receipt=str(PARENT_DEVELOPMENT), receipt_sha256=digest(PARENT_DEVELOPMENT),
                parent_step=2000, parent_sha256=receipt["parent_sha256"], **cohort,
                complement_interpretation=receipt["caveat"])


def visible_image_path(value):
    """Normalize the verified bastion mount alias without per-rank stat storms."""
    return "" + value[len(PHYSICAL_SHARE):] if value.startswith(PHYSICAL_SHARE) else value


def recipe_configuration(args, state, manifest):
    """Persist semantic sampler choices while keeping cache locations portable."""
    recipe = state["config"].get("cogt_map_recipe", "joint4")
    if recipe not in ("joint4", MIXED_RECIPE):
        raise ValueError(f"Unsupported exported CoGT map recipe: {recipe}")
    declared = manifest.get("cogt", {}).get("map_recipe", "joint4")
    if declared != recipe:
        raise ValueError("Bundle manifest and model configuration declare different map recipes")
    cache = args.cache_dir or RUN / ("paper_image_maps" if recipe == "joint4" else "paper_image_maps_mixed_v1")
    parent = None
    if recipe == MIXED_RECIPE:
        parent = args.parent_cache_dir
        default_parent = RUN / "paper_image_maps"
        if parent is None and default_parent.is_dir():
            parent = default_parent
        if parent is not None:
            if not parent.is_dir():
                raise FileNotFoundError(parent)
            if cache.resolve() == parent.resolve() or parent.resolve() in cache.resolve().parents:
                raise ValueError("Mixed CoGT cache must be separate from its immutable joint4 parent")
    elif args.parent_cache_dir is not None:
        raise ValueError("A parent cache applies only to the mixed-depth recipe")
    return dict(map_recipe=recipe, image_map_cache=str(cache.absolute()),
                parent_map_cache=str(parent.absolute()) if parent is not None else None,
                map_sampler=dict(camera=dict(steps=4, seed=0, joint_channels=["camera", "depth", "normal"]),
                                 normal=dict(steps=4, seed=0, preserved_joint4_bytes=True),
                                 depth=(dict(steps=1, seed=0, camera_deg=[0.0, 0.0, 45.0], standalone=True)
                                        if recipe == MIXED_RECIPE else dict(steps=4, seed=0, standalone=False))))


def load_rows(benchmark, smoke, vsi_data=None, legacy_data=None):
    if benchmark in CANONICAL:
        dataset, full_count = CANONICAL[benchmark]
        path = dataset / "manifest.jsonl"
        ready = json.loads((dataset / "READY.json").read_text())
        normalized = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if ready["n"] != full_count or ready["use"] != "evaluation_only" or ready["manifest_sha256"] != digest(path):
            raise ValueError("Canonical full benchmark media recovery is incomplete")
        if benchmark == "mmsi600_all":
            normalized = [row for row in normalized if row["archived_subset"]]
        sources = [path, dataset / "READY.json"]
        if benchmark == "cvbench_full":
            sources.append(dataset / "official_evaluator/source.json")
    elif benchmark == "vsi590k_legacy":
        path = legacy_data / "manifest.jsonl"
        ready = json.loads((legacy_data / "READY.json").read_text())
        normalized = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if (ready["n"] != 467 or ready["identity_matches"] != 467
                or ready["use"] != "historical_training_source_replay" or ready["manifest_sha256"] != digest(path)):
            raise ValueError("Historical VSI590K source image recovery is incomplete")
        sources = [path, legacy_data / "READY.json"]
    elif benchmark == "vsi_official":
        ready = json.loads((vsi_data / "READY.json").read_text())
        path = vsi_data / "manifest.jsonl"
        normalized = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if (ready["dataset"] != "nyu-visionx/VSI-Bench" or ready["n"] != 5130 or ready["videos"] != 288
                or ready["current_raw_train_test_scene_overlap"] != 0 or ready["manifest_sha256"] != digest(path)):
            raise ValueError("Official VSI test media or separation audit is incomplete")
        for row in normalized:
            row["original_image_count"] = ready["num_sampled_frames"]
        sources = [vsi_data / "READY.json", path, vsi_data / "official_evaluator/source.json"]
    elif benchmark.startswith("blink"):
        rows = [json.loads(line) for line in (BLINK / "blink_val1901.jsonl").read_text().splitlines() if line.strip()]
        keys = (BLINK / "eval_keys.txt").read_text().splitlines()
        train = {json.loads(line)["id"] for line in (BLINK / "blink_train.jsonl").read_text().splitlines() if line.strip()}
        indexed = {row["id"]: row for row in rows}
        if (len(rows) != 1901 or len(indexed) != len(rows) or len(keys) != 600 or len(set(keys)) != 600
                or set(keys) & train or not set(keys).issubset(indexed)):
            raise ValueError("BLINK protected cohort or validation manifest differs from the audited split")
        key_set = set(keys)
        chosen = [indexed[key] for key in keys] if benchmark == "blink600" else rows
        normalized = [dict(key=row["id"], category=row["category"], question=row["question"],
                           gold=str(row.get("answer_letter") or row["answer"]),
                           image=str(Path(row["media_path"]).absolute()),
                           training_exposed=row["id"] in train, protected600=row["id"] in key_set,
                           original_image_count=row.get("n_images", len(row.get("images", ())) or 1),
                           media_kind="blink_canvas") for row in chosen]
        sources = [BLINK / name for name in ("blink_val1901.jsonl", "eval_keys.txt", "blink_train.jsonl")]
    else:
        dataset = EASI / benchmark
        source = json.loads((dataset / "source.json").read_text())
        rows = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text().splitlines() if line.strip()]
        if (source["use"] != "evaluation_only" or source["n"] != COUNTS[benchmark]
                or source["archived_id_category_gold_matches"] != COUNTS[benchmark]):
            raise ValueError("EASI benchmark lacks its matching historical ID receipt")
        normalized = [dict(row, image=str((dataset / row["image"]).absolute()),
                           training_exposed=False, media_kind="archived_image") for row in rows]
        sources = [dataset / "source.json", dataset / "manifest.jsonl"]
    if len(normalized) != COUNTS[benchmark] or len({row["key"] for row in normalized}) != len(normalized):
        raise ValueError(f"Unexpected VQA question coverage: {benchmark}")
    parent = parent_development_contract(benchmark)
    parent_rows = {row["key"]: row for row in parent["rows"]} if parent else {}
    if not parent_rows.keys() <= {row["key"] for row in normalized}:
        raise ValueError("Parent validation IDs are absent from the canonical benchmark")
    if parent:
        sources.append(PARENT_DEVELOPMENT)
    for row in normalized:
        if not row["question"].strip() or not str(row["gold"]).strip():
            raise ValueError("VQA example lacks a question or answer")
        row["canonical_input"] = benchmark in CANONICAL or benchmark in ("blink1901", "vsi_official")
        row["image"] = visible_image_path(row["image"])
        row["parent_development_seen"] = row["key"] in parent_rows
        if row["parent_development_seen"] and (row["category"] != parent_rows[row["key"]]["category"] or
                str(row["gold"]) != str(parent_rows[row["key"]]["gold"])):
            raise ValueError("Parent monitored ID has a different category/gold in the canonical input")
    return (normalized[:2] if smoke else normalized), {str(path): digest(path) for path in sources}


def configuration(args, checksum=False):
    rows, sources = load_rows(args.benchmark, args.smoke, args.vsi_data, args.legacy_data)
    checkpoint = args.checkpoint.resolve(strict=True)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    parent_development = parent_development_contract(args.benchmark, manifest)
    state = json.loads((checkpoint / "state.json").read_text())
    if (manifest.get("qa", {}).get("step") != 2000
            or manifest.get("cogt", {}).get("step") != state["step"]
            or manifest.get("runtime_weight_switching") is not False):
        raise ValueError("Expected an exported unified spatial QA and CoGT bundle")
    names = ("experts.safetensors", "geometry.safetensors", "dense.safetensors", "state.json", "manifest.json")
    pins = {name: file_pin(checkpoint / name, checksum=checksum) for name in names}
    if checksum and (pins["experts.safetensors"]["sha256"] != manifest["sha256"]
                     or pins["geometry.safetensors"]["sha256"] != manifest["geometry"]["sha256"]):
        raise ValueError("VQA checkpoint bytes differ from the pinned bundle")
    media_pins = None
    model_inputs = None
    if checksum:
        media_pins = {}
        model_inputs = {}
        image_hashes = {}
        rendered_inputs = {}
        for row in rows:
            image = row["image"]
            if image not in image_hashes:
                image_hashes[image] = digest(Path(image))
            observed = image_hashes[image]
            if row.get("image_sha256") is not None and observed != row["image_sha256"]:
                raise ValueError(f"VQA input media differs from recovery receipt: {row['key']}")
            media_pins[row["key"]] = observed
            if image not in rendered_inputs:
                rendered_inputs[image] = image_identity(load_sample(row))
            model_inputs[row["key"]] = rendered_inputs[image]
    code = [Path(__file__).resolve(), Path(__file__).with_name("cogt_paper_eval.py"),
            Path(__file__).with_name("cogt_cache.py"),
            Path(__file__).with_name("cogt_paper_image.py"),
            Path(__file__).with_name("cogt_paper_cache_lock.py"),
            ROOT / "runs/puffin_cam15m_jointcalib_20261112/train_puffin.py",
            ROOT / "runs/puffin_cam15m_jointcalib_20261112/puffin_data.py",
            *(ROOT / "JEPA-SpatialWorld-R1-s3/src/spatialworld_r1_state/understanding" / name
              for name in ("spatial_vqa.py", "dense.py", "train.py", "model.py", "geometry_weights.py", "puffin.py"))]
    recipe = recipe_configuration(args, state, manifest)
    if recipe["map_recipe"] == MIXED_RECIPE:
        code.append(Path(__file__).with_name("cogt_mixed_depth_cache.py"))
        core = ROOT / "JEPA-SpatialWorld-R1-s3/src/spatialworld_r1_state/understanding/cogt_sampling.py"
        core_sha = digest(core)
        if manifest["cogt"].get("map_recipe_core_sha256") != core_sha:
            raise ValueError("Mixed sampler source differs from the selected bundle recipe")
        code.append(core)
        recipe["map_recipe_core_sha256"] = core_sha
    if args.benchmark == "vsi_official":
        code.append(Path(__file__).with_name("cogt_vsi_score.py"))
    if args.benchmark == "cvbench_full":
        code.append(Path(__file__).with_name("cogt_cvbench_score.py"))
    donor_plan = None
    if "shuffled" in args.arms:
        from cogt_vsi_effect import shuffled_donors

        _, donor_plan = shuffled_donors(load_rows("vsi_official", False, args.vsi_data)[0])
        code.append(Path(__file__).with_name("cogt_vsi_effect.py"))
    dense = Path(manifest["base_release"]) / "dense.safetensors"
    if not dense.samefile(checkpoint / "dense.safetensors"):
        raise ValueError("VQA map generator dense weights differ from the frozen base component")
    use_prior, max_tokens = INFERENCE.get(args.benchmark, (True, 128))
    return dict(benchmark=args.benchmark, checkpoint=str(checkpoint), bundle=manifest, assets=pins,
                questions=len(rows), world=args.world_size, arms=args.arms, map_steps=4,
                **recipe, frozen_map_dense=str(dense), shuffled_donors=donor_plan,
                camera_prior=("frozen_no_map_prediction_shared_between_arms" if use_prior else "none"),
                prompt_mode=("camera_prior_retention" if use_prior else "direct_original_questions"),
                max_new_tokens=max_tokens,
                ids_sha256=hashlib.sha256(json.dumps([row["key"] for row in rows]).encode()).hexdigest(),
                manifest_sha256=sources, media_sha256=media_pins, model_inputs=model_inputs,
                image_preprocessing=(image_policy() if rows[0]["canonical_input"] else "historical_loader_separate_protocol"),
                code_sha256={str(path.relative_to(ROOT)): digest(path) for path in code},
                smoke=args.smoke, training_exposed=sum(row["training_exposed"] for row in rows),
                protected600=sum(row.get("protected600", False) for row in rows),
                parent_development=parent_development,
                parent_development_seen=sum(row["parent_development_seen"] for row in rows) if parent_development else None,
                training_exposure_flag_scope="training_exposed records exact question membership in the BLINK label-replay manifest where applicable. False does not prove absent inherited image exposure or foundation pretraining; exact image-source audits and parent-development monitoring are separate roles.",
                prompt_provenance=("official_video_questions_uniform_chronological_panels" if args.benchmark == "vsi_official"
                                   else "recovered_public_source_prompt_with_camera_prior" if use_prior
                                   else "original_questions_with_all_ordered_images"),
                exposure_audit=("Historical training source member. Exact prior consumed rows are unavailable."
                                if args.benchmark == "vsi590k_legacy" else "Current training manifest membership where available."),
                scoring=("pinned_official_lmms_eval_vsi_macro" if args.benchmark == "vsi_official"
                         else "pinned_official_cvbench_source_balanced" if args.benchmark == "cvbench_full"
                         else "existing_spatial_vqa_score_vqa_prediction"))


def verify_plan(args):
    plan = json.loads((args.out / "vqa-plan.json").read_text())
    expected = configuration(args)
    for name, pin in expected["assets"].items():
        stored = plan["assets"][name]
        if {key: stored[key] for key in ("bytes", "mtime_ns")} != pin:
            raise RuntimeError(f"VQA checkpoint asset changed after preflight: {name}")
        pin["sha256"] = stored["sha256"]
    expected["media_sha256"] = plan["media_sha256"]
    expected["model_inputs"] = plan["model_inputs"]
    if expected != plan:
        raise RuntimeError("VQA inputs or settings changed after preflight")
    return plan


def load_sample(row):
    from PIL import Image

    if row["media_kind"] == "blink_canvas" and not row["canonical_input"]:
        sys.path.insert(0, str(ROOT / "runs/puffin_cam15m_jointcalib_20261112"))
        from puffin_data import replay_sample

        sample = replay_sample(dict(key=row["key"], media=row["image"],
                                    question=row["question"], answer=row["gold"]))
        with Image.open(row["image"]) as source:
            source_size = list(source.size)
        sample["image_input"] = dict(policy="historical_replay_center_crop_bucket", source_size=source_size,
                                     size=list(sample["image"].size), crop=True)
        return sample
    with Image.open(row["image"]) as source:
        image = source.convert("RGB")
    if row["canonical_input"]:
        image, input_metadata = prepare_image(image)
    else:
        input_metadata = dict(policy="historical_original_pixels", source_size=list(image.size),
                              size=list(image.size), crop=False)
    return dict(image=image, question=row["question"], answer=row["gold"],
                camera=(0.0, 0.0, 60.0), task="vqa", image_input=input_metadata)


def map_key(benchmark, row):
    if row["canonical_input"] and benchmark != "vsi_official":
        return json.dumps(("paper-vqa-image-v3", benchmark, row.get("image_sha256", row["key"]), POLICY),
                          separators=(",", ":"))
    return json.dumps(("paper-vqa-image-v2", benchmark, row.get("image_sha256", row["key"])),
                      separators=(",", ":"))


def output_path(args, rank):
    return args.out / "vqa-shards" / f"rank{rank:03d}.json"


def check_records(records, rows, arms):
    if len(records) != len(rows) or [row["key"] for row in records] != [row["key"] for row in rows]:
        raise ValueError("VQA shard differs from the exact question partition")
    for record, row in zip(records, rows):
        if (record["category"] != row["category"] or record["gold"] != row["gold"]
                or record["parent_development_seen"] != row["parent_development_seen"]
                or set(record["predictions"]) != set(arms) or set(record["scores"]) != set(arms)
                or any(not 0 <= value <= 1 for value in record["scores"].values())):
            raise ValueError(f"VQA metadata or result arms differ for {row['key']}")


def run(args, *, cache_only=False):
    import torch
    from spatialworld_r1_state.understanding.camera_text import QUESTIONS
    from spatialworld_r1_state.understanding.model import chat_segment
    from spatialworld_r1_state.understanding.spatial_vqa import score_vqa_prediction
    from spatialworld_r1_state.understanding.train import dense_frame

    plan = verify_plan(args)
    rank = int(os.environ.get("RANK", "0")) + args.rank_offset
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < args.world_size:
        raise ValueError("VQA rank is outside pinned world size")
    rows, _ = load_rows(args.benchmark, args.smoke, args.vsi_data, args.legacy_data)
    mine = rows[rank::args.world_size]
    path = output_path(args, rank)
    plan_sha = digest(args.out / "vqa-plan.json")
    if path.is_file() and not cache_only:
        saved = json.loads(path.read_text())
        if saved["plan_sha256"] != plan_sha or saved["rank"] != rank:
            raise RuntimeError("Saved VQA shard belongs to a different run")
        check_records(saved["records"], mine, args.arms)
        print(f"VQA_REUSED rank={rank} questions={len(mine)}", flush=True)
        return
    torch.set_num_threads(1)
    torch.manual_seed(20261114)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    cfg = json.loads((args.checkpoint / "state.json").read_text())["config"]
    if plan["map_recipe"] == MIXED_RECIPE:
        # Parent cache paths are runtime storage, never inherited training inputs.
        cfg["cogt_parent_map_cache"] = plan["parent_map_cache"]
    cache = Path(plan["image_map_cache"])
    donors = None
    if "shuffled" in args.arms:
        from cogt_vsi_effect import shuffled_donors

        donors, donor_plan = shuffled_donors(load_rows("vsi_official", False, args.vsi_data)[0])
        if donor_plan != plan["shuffled_donors"]:
            raise RuntimeError("VSI shuffled video permutation differs from preflight")
    if set(args.arms) & {"aligned", "shuffled"}:
        from cogt_cache import generate_cache
        sys.path.insert(0, str(ROOT / "runs/puffin_cam15m_jointcalib_20261112"))
        from train_puffin import h3_path

        unique = {map_key(args.benchmark, row): row for row in rows}
        if donors is not None:
            unique.update((map_key(args.benchmark, donors[row["key"]]), donors[row["key"]]) for row in rows)
        draws = sorted(unique.items())[rank::args.world_size]
        with prefetch_lease(args, plan, rank, enabled=cache_only):
            generated = generate_cache(((key, load_sample(row)) for key, row in draws),
                                       device, cache, cfg, h3_path(), Path(plan["frozen_map_dense"]),
                                       steps=4, use_staged=True,
                                       parent_cache_dir=Path(plan["parent_map_cache"]) if plan["parent_map_cache"] else None)
        print(f"VQA_MAPS_READY rank={rank} generated={generated['generated']} reused={generated['reused']}", flush=True)
        ready = args.out / "maps-ready" / f"rank{rank:03d}.json"
        receipt = dict(plan_sha256=plan_sha, rank=rank, world=args.world_size,
                       unique_images=len(unique), rank_images=len(draws))
        if ready.exists():
            if json.loads(ready.read_text()) != receipt:
                raise RuntimeError("VQA map readiness receipt differs from pinned image partition")
        else:
            atomic_write(ready, receipt)
        deadline = time.monotonic() + 3600
        expected = [args.out / "maps-ready" / f"rank{worker:03d}.json" for worker in range(args.world_size)]
        while not all(path.is_file() for path in expected):
            if time.monotonic() >= deadline:
                raise TimeoutError("A VQA worker did not complete its assigned map images")
            time.sleep(1)
        for worker, ready_path in enumerate(expected):
            saved = json.loads(ready_path.read_text())
            if (saved["plan_sha256"] != plan_sha or saved["rank"] != worker
                    or saved["world"] != args.world_size or saved["unique_images"] != len(unique)):
                raise RuntimeError("VQA map readiness coverage differs from pinned run")
    if cache_only:
        print(f"VQA_CACHE_DONE rank={rank} benchmark={args.benchmark}", flush=True)
        return
    model = build_model(args.checkpoint.resolve(strict=True), device)
    scorer = None
    cv_scorer = None
    if args.benchmark == "vsi_official":
        from cogt_vsi_score import load_official

        scorer = load_official(args.vsi_data / "official_evaluator")
    if args.benchmark == "cvbench_full":
        from cogt_cvbench_score import load_official

        cv_scorer = load_official(CANONICAL["cvbench_full"][0] / "official_evaluator")
    started = time.monotonic()
    results = []
    with torch.no_grad():
        for row in mine:
            media_sha = digest(Path(row["image"]))
            if media_sha != plan["media_sha256"][row["key"]]:
                raise RuntimeError(f"VQA input media changed after preflight: {row['key']}")
            sample = load_sample(row)
            actual_input = image_identity(sample)
            if actual_input != plan["model_inputs"][row["key"]]:
                raise RuntimeError(f"Actual model input differs from the preregistered transform: {row['key']}")
            pixels, grid = model.vision_inputs([sample["image"]])
            prefix = model.encode_prefix(pixels, grid, hidden=False)
            frames = dense_frame(sample["image"]).unsqueeze(0)
            plain = model.view_images(pixels, grid, frames)
            image_ids = model.image_block(model.image_tokens(grid)[0])
            camera = None
            if plan["camera_prior"] != "none":
                question_ids, _ = chat_segment(model.tokenizer, QUESTIONS["direct"])
                _, predicted_camera = model.generate_with_expected_decimals(
                    prefix, [image_ids + question_ids], view=plain, max_new_tokens=48)
                camera = predicted_camera[0]
            question = sample["question"]
            if camera is not None and all(map(math.isfinite, camera)) and 0 < camera[2] < 180:
                roll, pitch, vfov = camera
                question = f"[Camera Physics Prior: roll {roll:.1f}°, pitch {pitch:.1f}°, vertical FoV {vfov:.1f}°]\n{question}"
            question_ids, _ = chat_segment(model.tokenizer, question)
            predictions, scores, official = {}, {}, {}
            for arm in args.arms:
                view = plain
                if arm in ("aligned", "shuffled"):
                    from cogt_cache import read_maps

                    drawn_row = row if arm == "aligned" else donors[row["key"]]
                    maps = read_maps(cache, map_key(args.benchmark, drawn_row), expected_shape=(1, 9, *frames.shape[-2:])).to(device)
                    view = model.view_images(pixels, grid, frames, cogt_maps=maps)
                prediction = model.generate(prefix, [image_ids + question_ids], view=view,
                                            max_new_tokens=plan["max_new_tokens"])[0]
                predictions[arm] = prediction
                if cv_scorer is not None:
                    from cogt_cvbench_score import score

                    scores[arm], official[arm] = score(cv_scorer, row, prediction)
                elif scorer is None:
                    scores[arm] = float(score_vqa_prediction(prediction, row["gold"]))
                else:
                    from cogt_vsi_score import score

                    scores[arm], official[arm] = score(scorer, row["original"], prediction)
            results.append(dict(key=row["key"], archive_key=row.get("archive_key"),
                                category=row["category"], gold=row["gold"],
                                question=question, media_sha256=media_sha,
                                model_input=actual_input,
                                original_image_count=row.get("original_image_count", 1),
                                original_image_sha256=row.get("original_image_sha256"),
                                camera=camera, predictions=predictions, scores=scores,
                                official=official, pruned=row.get("pruned"),
                                shuffled_donor_video=(
                                    f"{donors[row['key']]['original']['dataset']}/{donors[row['key']]['original']['scene_name']}"
                                    if donors is not None else None
                                ),
                                training_exposed=row["training_exposed"], protected600=row.get("protected600", False)))
            results[-1]["parent_development_seen"] = row["parent_development_seen"]
            results[-1]["archived_subset"] = row.get("archived_subset", False)
            if len(results) % 10 == 0:
                print(f"VQA_PROGRESS rank={rank} scored={len(results)}/{len(mine)} seconds={time.monotonic()-started:.1f}", flush=True)
    check_records(results, mine, args.arms)
    atomic_write(path, dict(plan_sha256=plan_sha, rank=rank, world=plan["world"], records=results))
    print(f"VQA_DONE rank={rank} scored={len(results)} seconds={time.monotonic()-started:.1f}", flush=True)


def summarize(args):
    plan = verify_plan(args)
    plan_sha = digest(args.out / "vqa-plan.json")
    rows, _ = load_rows(args.benchmark, args.smoke, args.vsi_data, args.legacy_data)
    records = []
    for rank in range(args.world_size):
        saved = json.loads(output_path(args, rank).read_text())
        if saved["plan_sha256"] != plan_sha or saved["rank"] != rank or saved["world"] != args.world_size:
            raise RuntimeError("VQA shard provenance differs from pinned plan")
        check_records(saved["records"], rows[rank::args.world_size], args.arms)
        records.extend(saved["records"])
    indexed = {row["key"]: row for row in records}
    if len(records) != len(indexed) or indexed.keys() != {row["key"] for row in rows}:
        raise RuntimeError("Incomplete or duplicated VQA predictions")
    if len(list((args.out / "vqa-shards").glob("rank*.json"))) != args.world_size:
        raise RuntimeError("Unexpected additional VQA shard files")
    image_hashes = {}
    for row in rows:
        image = row["image"]
        if image not in image_hashes:
            image_hashes[image] = digest(Path(image))
        if indexed[row["key"]]["media_sha256"] != image_hashes[image]:
            raise RuntimeError(f"VQA media changed during evaluation: {row['key']}")
        if indexed[row["key"]]["model_input"] != plan["model_inputs"][row["key"]]:
            raise RuntimeError(f"VQA model input digest differs from the pinned transform: {row['key']}")
    result = {}
    cohorts = ("all", "protected600", "training_exposed", "archived_subset")
    if plan["parent_development"]:
        cohorts += ("parent_development_seen", "outside_known_parent_development")
    for cohort in cohorts:
        selected = (records if cohort == "all" else [row for row in records if not row["parent_development_seen"]]
                    if cohort == "outside_known_parent_development" else [row for row in records if row[cohort]])
        if not selected:
            continue
        by_arm = {}
        for arm in args.arms:
            categories = defaultdict(list)
            for row in selected:
                categories[row["category"]].append(row["scores"][arm])
            by_category = {name: sum(values) / len(values) for name, values in categories.items()}
            by_arm[arm] = dict(micro_pct=100*sum(row["scores"][arm] for row in selected)/len(selected),
                               category_macro_pct=100*sum(by_category.values())/len(by_category),
                               categories_pct={name: 100*score for name, score in by_category.items()})
        result[cohort] = dict(n=len(selected), arms=by_arm)
    if args.benchmark == "cvbench_full":
        from cogt_cvbench_score import load_official, summarize as summarize_cv

        cv_scorer = load_official(CANONICAL["cvbench_full"][0] / "official_evaluator")
        for cohort, selected in (("full", records), ("matched600", [row for row in records if row["archived_subset"]]),
                                 ("parent_development_seen", [row for row in records if row["parent_development_seen"]]),
                                 ("outside_known_parent_development", [row for row in records if not row["parent_development_seen"]])):
            if selected:
                result["official_cvbench_" + cohort] = {
                    arm: summarize_cv(cv_scorer, [row["official"][arm] for row in selected]) for arm in args.arms
                }
    if args.benchmark == "vsi_official":
        from cogt_vsi_score import load_official, summarize as summarize_vsi

        scorer = load_official(args.vsi_data / "official_evaluator")
        for cohort, selected in (("full", records), ("debiased", [row for row in records if not row["pruned"]])):
            if selected:
                result["official_" + cohort] = {
                    arm: summarize_vsi(scorer, [row["official"][arm] for row in selected]) for arm in args.arms
                }
        if set(args.arms) == {"off", "aligned", "shuffled"} and not args.smoke:
            from cogt_vsi_effect import paired_effect

            result["paired_map_effect"] = paired_effect(records)
    output = dict(plan_sha256=plan_sha, benchmark=plan["benchmark"], results=result,
                  checkpoint=plan["checkpoint"], smoke=plan["smoke"], records=records)
    atomic_write(args.out / "vqa-summary.json", output)
    print(json.dumps(json_safe({key: value for key, value in output.items() if key != "records"}),
                     ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "cache", "run", "summarize"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--benchmark", choices=COUNTS, required=True)
    parser.add_argument("--vsi-data", type=Path, default=Path(__file__).resolve().parent / "vsi_official_data")
    parser.add_argument("--legacy-data", type=Path, default=Path(__file__).resolve().parent / "vsi_legacy_data")
    parser.add_argument("--cache-dir", type=Path, help="Defaults to a separate shared cache root for each persisted recipe")
    parser.add_argument("--parent-cache-dir", type=Path, help="Read-only joint4 source for the mixed-depth recipe")
    parser.add_argument("--arms", default="off,aligned")
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    parser.add_argument("--rank-offset", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.arms = args.arms.split(",")
    if (not 1 <= args.world_size <= 64 or not args.arms or len(set(args.arms)) != len(args.arms)
            or set(args.arms) - {"off", "aligned", "shuffled"}
            or ("shuffled" in args.arms and args.benchmark != "vsi_official")
            or (args.action == "cache" and not set(args.arms) & {"aligned", "shuffled"})):
        raise ValueError("Unexpected VQA evaluation configuration")
    if args.action == "preflight":
        atomic_write(args.out / "vqa-plan.json", configuration(args, checksum=True))
        print(f"VQA_PREFLIGHT benchmark={args.benchmark} world={args.world_size}", flush=True)
    elif args.action in ("run", "cache"):
        run(args, cache_only=args.action == "cache")
    else:
        summarize(args)


if __name__ == "__main__":
    main()
