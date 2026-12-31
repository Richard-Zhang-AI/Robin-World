"""Reevaluate the paper camera protocol with a pinned unified checkpoint bundle."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time


BENCHMARKS = ("megadepth2k", "tartanair", "lamar2k")
ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "Direct_CoT_native_anchor_L4U_geocalib_floor1_v1"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=".paper-", delete=False) as output:
        temporary = Path(output.name)
        output.write(json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False) + "\n")
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_pin(path, *, checksum=False):
    stat = path.stat()
    result = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if checksum:
        result["sha256"] = digest(path)
    return result


def load_truth(root, benchmark, smoke, *, verify_images=False):
    path = root / benchmark / "images.csv"
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 2000 or len({row["fname"] for row in rows}) != 2000:
        raise ValueError(f"Expected exactly 2000 unique camera examples in {path}")
    for row in rows:
        camera = [float(row[name]) for name in ("roll", "pitch", "vfov")]
        if not all(map(math.isfinite, camera)) or not 0 < camera[2] < math.pi:
            raise ValueError(f"Invalid camera label for {benchmark}/{row['fname']}")
    if verify_images:
        required = {}
        for row in rows:
            image = root / benchmark / "images" / row["fname"]
            required.setdefault(image.parent, set()).add(image.name)
        for folder, names in required.items():
            missing = names - set(os.listdir(folder))
            if missing:
                raise FileNotFoundError(folder / sorted(missing)[0])
    return rows[:2] if smoke else rows


def configuration(args, *, checksum=False):
    from retention import CAMERA_ROWS, _probe_samples

    checkpoint = args.checkpoint.resolve(strict=True)
    state = json.loads((checkpoint / "state.json").read_text())
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    if (manifest.get("qa", {}).get("step") != 2000
            or manifest.get("cogt", {}).get("step") != state["step"]
            or not manifest.get("geometry", {}).get("sha256")
            or manifest.get("runtime_weight_switching") is not False):
        raise ValueError("Expected an exported unified QA and CoGT bundle")
    geometry_file = manifest["geometry"]["file"]
    assets = ("experts.safetensors", geometry_file, "state.json", "manifest.json")
    pins = {name: file_pin(checkpoint / name, checksum=checksum) for name in assets}
    if checksum and (pins["experts.safetensors"]["sha256"] != manifest["sha256"]
                     or pins[geometry_file]["sha256"] != manifest["geometry"]["sha256"]):
        raise ValueError("Unified bundle bytes differ from their export receipt")
    suites = {}
    for bench in args.benchmarks:
        rows = load_truth(args.benchmark_root, bench, args.smoke, verify_images=checksum)
        dev_ids = [row["fname"] for row in _probe_samples(args.benchmark_root / bench, CAMERA_ROWS)]
        suites[bench] = dict(count=len(rows), csv_sha256=digest(args.benchmark_root / bench / "images.csv"),
                             ids_sha256=hashlib.sha256(json.dumps([row["fname"] for row in rows]).encode()).hexdigest(),
                             current_cogt_development=dict(count=CAMERA_ROWS, ids=dev_ids,
                                 ids_sha256=hashlib.sha256(json.dumps(sorted(dev_ids), separators=(",", ":")).encode()).hexdigest(),
                                 selection="retention._probe_samples: CSV indices floor(i*2000/64)",
                                 interpretation="Table1 development/monitoring inputs; outside-current-dev1936 does not establish absence of earlier evaluation or inherited pretraining exposure."))
    paths = (Path(__file__).resolve(),
             Path(__file__).with_name("retention.py"),
             ROOT / "JEPA-SpatialWorld-R1-s3/scripts/run_sota_and_vqa_eval.py",
             ROOT / "runs/puffin_cam15m_jointcalib_20261112/train_puffin.py",
             ROOT / "JEPA-SpatialWorld-R1-s3/src/spatialworld_r1_state/understanding/model.py",
             ROOT / "JEPA-SpatialWorld-R1-s3/src/spatialworld_r1_state/understanding/geometry_weights.py",
             ROOT / "JEPA-SpatialWorld-R1-s3/src/spatialworld_r1_state/understanding/benchmarks.py")
    code = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    return dict(protocol=PROTOCOL, checkpoint=str(checkpoint), qa_step=2000, cogt_step=state["step"],
                bundle=manifest, assets=pins, benchmark_root=str(args.benchmark_root.resolve(strict=True)),
                benchmarks=suites, protocols=args.protocols, world=args.world_size, batch_size=args.batch_size,
                smoke=args.smoke, cogt_maps_in_camera_route=False, code_sha256=code)


def verify_plan(args):
    plan = json.loads((args.out / "camera-plan.json").read_text())
    expected = configuration(args)
    for name, pin in expected["assets"].items():
        stored = plan["assets"][name]
        if {key: stored[key] for key in ("bytes", "mtime_ns")} != pin:
            raise RuntimeError(f"Checkpoint asset changed after preflight: {name}")
        pin["sha256"] = stored["sha256"]
    if expected != plan:
        raise RuntimeError("Camera evaluation settings or code differ from the pinned preflight")
    return plan


def build_model(checkpoint, device):
    import torch
    from spatialworld_r1_state.understanding.geometry_weights import attach_checkpoint_geometry, read_checkpoint_experts
    from spatialworld_r1_state.understanding.model import H3Understanding

    sys.path.insert(0, str(ROOT / "runs/puffin_cam15m_jointcalib_20261112"))
    from train_puffin import h3_path

    config = json.loads((checkpoint / "state.json").read_text())["config"]
    model = H3Understanding.from_h3(
        h3_path(), device=device, rank=config["expert_rank"], alpha=config["expert_alpha"],
        generation_layer=config["generation_layer"], free_top_layers=config["free_top_layers"],
        understanding_view=config["understanding_view"], checkpointing=False,
    )
    attach_checkpoint_geometry(model, checkpoint, config)
    if config["cogt_view"]:
        model.attach_cogt_maps(num_maps=3)
    if config["sgf_view"]:
        model.attach_sgf()
    state = read_checkpoint_experts(checkpoint / "experts.safetensors")
    expected = model.experts.state_dict()
    if (expected.keys() != state.keys()
            or any(expected[key].shape != value.shape or expected[key].dtype != value.dtype
                   or not torch.isfinite(value).all().item() for key, value in state.items())):
        raise RuntimeError("Unified checkpoint does not exactly cover the instantiated model expert schema")
    model.experts.load_state_dict(state, strict=True)
    del state, expected
    return model.eval().requires_grad_(False)


def prepare(root, benchmark, rows):
    from PIL import Image
    from spatialworld_r1_state.understanding.benchmarks import SQUARE
    from spatialworld_r1_state.understanding.puffin import to_bucket

    samples, native = [], []
    for row in rows:
        with Image.open(root / benchmark / "images" / row["fname"]) as source:
            rgb = source.convert("RGB")
        camera = [math.degrees(float(row[name])) for name in ("roll", "pitch", "vfov")]
        media_sha = digest(root / benchmark / "images" / row["fname"])
        for result, bucket in ((samples, SQUARE), (native, None)):
            image, kept = to_bucket(rgb, bucket)
            result.append(dict(key=row["fname"], image=image, camera=camera,
                               vfov_scale=1.0 / kept, media_sha256=media_sha))
    return samples, native


def validate_records(records, rows):
    truth = {row["fname"]: [math.degrees(float(row[name])) for name in ("roll", "pitch", "vfov")]
             for row in rows}
    if len(records) != len(truth) or {row["key"] for row in records} != truth.keys():
        raise ValueError("Camera predictions do not cover the exact expected sample IDs")
    for row in records:
        if len(row["camera"]) != 3 or any(not math.isclose(a, b, abs_tol=1e-8)
                                         for a, b in zip(row["camera"], truth[row["key"]])):
            raise ValueError(f"Camera label mismatch for {row['key']}")
        pred = row["pred"]
        if pred is not None and (len(pred) != 3 or not all(map(math.isfinite, pred))):
            raise ValueError(f"Invalid camera prediction for {row['key']}")


def block_path(args, benchmark, protocol, rank, block):
    return args.out / "camera-shards" / f"{benchmark}.{protocol}.rank{rank:03d}.block{block:03d}.json"


def run(args):
    import torch
    from scripts.run_sota_and_vqa_eval import evaluate_sota_camera_bench

    plan = verify_plan(args)
    rank = int(os.environ.get("RANK", "0")) + args.rank_offset
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < args.world_size:
        raise ValueError("Evaluation rank is outside the pinned world size")
    torch.set_num_threads(1)
    torch.manual_seed(20261114)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    started = time.monotonic()
    model = build_model(args.checkpoint.resolve(strict=True), device)
    print(f"CAMERA_READY rank={rank} world={args.world_size} seconds={time.monotonic()-started:.1f}", flush=True)
    with torch.no_grad():
        for benchmark in args.benchmarks:
            rows = load_truth(args.benchmark_root, benchmark, args.smoke)[rank::args.world_size]
            for offset in range(0, len(rows), args.batch_size):
                block = rows[offset:offset + args.batch_size]
                pending = []
                for protocol in args.protocols:
                    path = block_path(args, benchmark, protocol, rank, offset // args.batch_size)
                    if path.exists():
                        saved = json.loads(path.read_text())
                        if saved["plan_sha256"] != digest(args.out / "camera-plan.json"):
                            raise RuntimeError("Saved camera shard belongs to a different preflight")
                        validate_records(saved["records"], block)
                    else:
                        pending.append(protocol)
                if not pending:
                    continue
                samples, native = prepare(args.benchmark_root, benchmark, block)
                for protocol in pending:
                    selected = samples if protocol == "square" else native
                    anchors = native if protocol == "square" else None
                    _, records = evaluate_sota_camera_bench(model, selected, native_samples=anchors,
                                                            batch_size=args.batch_size)
                    validate_records(records, block)
                    media = {sample["key"]: sample["media_sha256"] for sample in selected}
                    for record in records:
                        record["media_sha256"] = media[record["key"]]
                    payload = dict(plan_sha256=digest(args.out / "camera-plan.json"), benchmark=benchmark,
                                   protocol=protocol, rank=rank, world=plan["world"], records=records)
                    atomic_write(block_path(args, benchmark, protocol, rank, offset // args.batch_size), payload)
                    print(f"CAMERA_PROGRESS rank={rank} benchmark={benchmark} protocol={protocol} "
                          f"scored={offset+len(block)}/{len(rows)} seconds={time.monotonic()-started:.1f}", flush=True)
    print(f"CAMERA_DONE rank={rank} seconds={time.monotonic()-started:.1f}", flush=True)


def score_camera_records(records):
    from spatialworld_r1_state.understanding.benchmarks import benchmark_metrics
    from spatialworld_r1_state.understanding.camera_text import camera_metrics

    scores = camera_metrics([row["pred"] for row in records], [row["camera"] for row in records])
    scores.update(benchmark_metrics(records))
    return scores


def camera_cohorts(records, development):
    ids = development["ids"]
    if (len(ids) != development["count"] or len(set(ids)) != len(ids)
            or hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest() != development["ids_sha256"]):
        raise ValueError("Pinned current CoGT camera development IDs differ")
    selected = set(ids)
    groups = dict(current_cogt_development=[row for row in records if row["key"] in selected],
                  outside_current_cogt_development=[row for row in records if row["key"] not in selected])
    return {name: dict(n=len(rows), metrics=score_camera_records(rows))
            for name, rows in groups.items() if rows}


def summarize(args):
    plan = verify_plan(args)
    plan_sha = digest(args.out / "camera-plan.json")
    summaries, cohorts = {}, {}
    for benchmark in args.benchmarks:
        truth = load_truth(args.benchmark_root, benchmark, args.smoke)
        for protocol in args.protocols:
            merged = []
            expected_files = set()
            for rank in range(args.world_size):
                mine = truth[rank::args.world_size]
                for offset in range(0, len(mine), args.batch_size):
                    path = block_path(args, benchmark, protocol, rank, offset // args.batch_size)
                    expected_files.add(path)
                    saved = json.loads(path.read_text())
                    if (saved["plan_sha256"] != plan_sha or saved["benchmark"] != benchmark
                            or saved["protocol"] != protocol or saved["rank"] != rank
                            or saved["world"] != args.world_size):
                        raise ValueError(f"Camera shard provenance mismatch: {path}")
                    validate_records(saved["records"], mine[offset:offset + args.batch_size])
                    merged.extend(saved["records"])
            actual = set((args.out / "camera-shards").glob(f"{benchmark}.{protocol}.rank*.block*.json"))
            if actual != expected_files:
                raise RuntimeError("Camera shard block coverage differs from the pinned partition")
            validate_records(merged, truth)
            for record in merged:
                if record["media_sha256"] != digest(args.benchmark_root / benchmark / "images" / record["key"]):
                    raise RuntimeError(f"Camera image changed during inference: {record['key']}")
            scores = score_camera_records(merged)
            tag = f"{benchmark}-{protocol}"
            summaries[tag] = scores
            cohorts[tag] = camera_cohorts(merged, plan["benchmarks"][benchmark]["current_cogt_development"])
            if (not args.smoke and {name: value["n"] for name, value in cohorts[tag].items()} !=
                    {"current_cogt_development": 64, "outside_current_cogt_development": 1936}):
                raise ValueError("Camera development and outside-development cohorts do not partition the full2000")
            atomic_write(args.out / f"camera-{tag}.json", dict(plan_sha256=plan_sha,
                                                             metrics=scores, cohorts=cohorts[tag], records=merged))
    result = dict(plan_sha256=plan_sha, checkpoint=plan["checkpoint"], qa_step=plan["qa_step"],
                  cogt_step=plan["cogt_step"], smoke=plan["smoke"], camera=summaries,
                  camera_cohorts=cohorts,
                  exposure="Full2000 is the unchanged paper denominator; current CoGT development64 and outside-current-development1936 are separate same-scorer cohorts. Historical earlier evaluation and inherited exposure are not excluded by this split.")
    atomic_write(args.out / "camera-summary.json", result)
    print(json.dumps(json_safe(result), ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "summarize"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--benchmark-root", type=Path,
                        default=ROOT.parent / "3dllm/data/spatial_sft/benchmarks/geocalib")
    parser.add_argument("--bench", default=",".join(BENCHMARKS))
    parser.add_argument("--protocol", choices=("square", "native", "both"), default="square")
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    parser.add_argument("--rank-offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Use two examples per benchmark in a separate output")
    args = parser.parse_args()
    args.benchmarks = args.bench.split(",")
    args.protocols = ["square", "native"] if args.protocol == "both" else [args.protocol]
    if (not args.benchmarks or len(set(args.benchmarks)) != len(args.benchmarks)
            or any(bench not in BENCHMARKS for bench in args.benchmarks)
            or not 1 <= args.world_size <= 64 or not 1 <= args.batch_size <= 16):
        raise ValueError("Unexpected camera evaluation configuration")
    if args.action == "preflight":
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "camera-plan.json"
        if path.exists():
            raise FileExistsError(path)
        atomic_write(path, configuration(args, checksum=True))
        print(f"CAMERA_PREFLIGHT world={args.world_size} out={args.out}", flush=True)
    elif args.action == "run":
        run(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
