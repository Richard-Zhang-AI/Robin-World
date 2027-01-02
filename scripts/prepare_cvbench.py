#!/usr/bin/env python3
"""Prepare the two public CV-Bench test shards and the pinned lmms-eval scorer.

From the repository root, use the understanding environment (pyarrow included):

    python scripts/prepare_cvbench.py --data-root "$SPATIALWM_DATA_ROOT/spatial_vqa"

The destination is <data-root>/cvbench_full_data. It must not already exist.
This downloads the pinned nyu-visionx/CV-Bench Parquet files and three
lmms-eval files. For offline use, --source-dir accepts a directory with
test_2d.parquet, test_3d.parquet and a checkout of lmms-eval in lmms-eval/.
The same SHA-256 checks apply to both modes. No repository samples are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

DATA_REVISION = "bc284db50d036958861cb60cdd7b77612052ce0d"
SCORER_REVISION = "53b3e8cebef6c527a5bd57cbd68b9b7ca42db3c1"
SHARDS = {
    "test_2d.parquet": "33196034ef4bf3265cae4a7ff5c4071b2ff1cc21123e8e285c6a91393897ecbc",
    "test_3d.parquet": "ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25",
}
SCORER_FILES = {
    "lmms_eval/tasks/cv_bench/utils.py": "b8061ce9708913df95baa952bee13cc3ab5dfa3537937734b0597e3455881dbc",
    "lmms_eval/tasks/_task_utils/mcq_extract.py": "6d32440f918c01b24346e430c2fedbbf6986e75e645baae58ad0d71de3d2c767",
    "LICENSE": "17358b5caadacb8108f14a6a319779cc8a20feed699f79c59e396e7e9dd5c33b",
}

# Source rows in the two shards use one global idx, 0..1437 and 1438..2637.
SIZE = 2638
# SHA-256 of sorted TSV records (idx, source_dataset, type/task, answer letter).
ANSWER_KEY_SHA256 = "c5f422243841c49a5118fbfad5d0d8e73f96d3d423ce237e1f23c74efb7f9c13"


def validate_cvbench(rows: list[dict], *, smoke: bool = False) -> None:
    """Check coverage independently of manifest or distributed prediction order."""
    if not rows or (not smoke and len(rows) != SIZE):
        raise ValueError("CV-Bench requires all 2,638 test questions. Use --limit N for a smoke test.")
    answers = {}
    images = set()
    for row in rows:
        key = row["key"]
        parts = key.split(":")
        if len(parts) < 2 or not parts[1].isdecimal():
            raise ValueError(f"Invalid CV-Bench key {key!r}, expected a prefix followed by :<idx>")
        idx = int(parts[1])
        if idx >= SIZE or idx in answers:
            raise ValueError(f"Expected distinct CV-Bench indices 0..2637, found {key!r}")
        # The annotated image paths are unique. Raw source images and prompts can repeat.
        image = row.get("image")
        if image:
            if image in images:
                raise ValueError(f"Repeated CV-Bench image at {key!r}")
            images.add(image)
        gold = row["gold"].strip("()")
        if gold not in tuple("ABCDEF"):
            raise ValueError(f"Invalid CV-Bench answer for {key!r}")
        answers[idx] = f"{idx}\t{row['source_dataset']}\t{row['category']}\t{gold}\n"
    if not smoke:
        ordered = "".join(answers[i] for i in range(SIZE))
        if hashlib.sha256(ordered.encode()).hexdigest() != ANSWER_KEY_SHA256:
            raise ValueError("CV-Bench sources, tasks or answers differ from the published split. "
                             "Rebuild with scripts/prepare_cvbench.py.")


def verified(path: Path, expected: str) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def prepare(destination: Path, source: Path | None) -> None:
    import pyarrow.parquet as pq

    backend = destination / "official_evaluator"
    backend.mkdir(parents=True)
    receipt = dict(repository="https://github.com/EvolvingLMMs-Lab/lmms-eval", revision=SCORER_REVISION, files={})
    for name, digest in SCORER_FILES.items():
        if source is None:
            url = f"https://raw.githubusercontent.com/EvolvingLMMs-Lab/lmms-eval/{SCORER_REVISION}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        else:
            data = (source / "lmms-eval" / name).read_bytes()
        target = backend / Path(name).name
        target.write_bytes(data)
        verified(target, digest)
        receipt["files"][target.name] = dict(path=name, sha256=digest)
    (backend / "source.json").write_text(json.dumps(receipt, indent=2) + "\n")

    rows = []
    for name, digest in SHARDS.items():
        if source is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download("nyu-visionx/CV-Bench", name, repo_type="dataset", revision=DATA_REVISION))
        else:
            path = source / name
        parquet = pq.ParquetFile(verified(path, digest))
        for batch in parquet.iter_batches(batch_size=32):
            for r in batch.to_pylist():
                image = destination / r["filename"]
                image.parent.mkdir(parents=True, exist_ok=True)
                with image.open("xb") as f:
                    f.write(r["image"]["bytes"])
                rows.append(dict(
                    key=f"cvbench:{r['idx']}", category=f"{r['type']}/{r['task']}",
                    image=r["filename"], question=r["prompt"], choices=r["choices"],
                    gold=r["answer"], source_dataset=r["source_dataset"],
                ))
    validate_cvbench(rows)
    with (destination / "manifest.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    provenance = dict(dataset="nyu-visionx/CV-Bench", revision=DATA_REVISION, sha256=SHARDS,
                      answer_key_sha256=ANSWER_KEY_SHA256)
    (destination / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    target = args.data_root / "cvbench_full_data"
    if target.exists():
        parser.error(f"{target} already exists. Choose another data root.")
    args.data_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.data_root) as tmp:
        stage = Path(tmp) / target.name
        prepare(stage, args.source_dir)
        stage.rename(target)
    print(f"Prepared {SIZE} questions in {target}")


if __name__ == "__main__":
    main()
