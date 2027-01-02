"""Prepare and score the 14-task BLINK validation split without loading a model."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

TASK_SIZES = {
    "Art_Style": 117, "Counting": 120, "Forensic_Detection": 132,
    "Functional_Correspondence": 130, "IQ_Test": 150, "Jigsaw": 150,
    "Multi-view_Reasoning": 133, "Object_Localization": 122, "Relative_Depth": 124,
    "Relative_Reflectance": 134, "Semantic_Correspondence": 139, "Spatial_Relation": 143,
    "Visual_Correspondence": 172, "Visual_Similarity": 135,
}
VAL_IDS = {f"val_{task}_{i}": task for task, n in TASK_SIZES.items() for i in range(1, n + 1)}
# Normalized (id, answer) pairs from BLINK_Benchmark/eval/val_answers.json.
OFFICIAL_KEY_SHA256 = "c586847de9f65246ccb31988778baca78dc67bf0ea8af884ae97bfc51cbd46f0"


def letter(text: str) -> str:
    return text.strip().strip("()").upper()


def check_split(rows: list[dict], *, smoke: bool = False) -> str:
    keys = {r["key"] for r in rows}
    if smoke:
        if not rows or len(rows) != len(keys) or not keys <= VAL_IDS.keys():
            raise ValueError("Expected a nonempty subset of distinct BLINK validation IDs")
    elif len(rows) != len(VAL_IDS) or keys != VAL_IDS.keys():
        raise ValueError("Expected each of the 1,901 BLINK validation IDs exactly once.")
    answers = []
    for r in rows:
        key = r["key"]
        gold = letter(r["gold"])
        if r["category"] != VAL_IDS[key] or gold not in ("A", "B", "C", "D"):
            raise ValueError(f"Invalid task or answer for {key}")
        answers.append(f"{key}\t{gold}\n")
    return hashlib.sha256("".join(sorted(answers)).encode()).hexdigest()


def score_blink(predictions: list[dict], *, smoke: bool = False) -> dict:
    partial = smoke and len(predictions) < len(VAL_IDS)
    digest = check_split([x["row"] for x in predictions], smoke=partial)
    correct = Counter()
    for item in predictions:
        row = item["row"]
        correct[row["category"]] += int(letter(item["pred"]) == letter(row["gold"]))
    if partial:
        total = sum(correct.values())
        return {"smoke_test": True, "n": len(predictions), "correct": total,
                "micro_pct": round(100 * total / len(predictions), 2)}
    scores = {task: 100 * correct[task] / n for task, n in TASK_SIZES.items()}
    total = sum(correct.values())
    return {
        "n": len(predictions), "correct": total,
        "macro_pct": round(mean(scores.values()), 2),
        "micro_pct": round(100 * total / len(predictions), 2),
        "by_cat": {k: round(v, 2) for k, v in scores.items()},
        "answer_key_sha256": digest,
    }


def load_blink(directory: Path) -> list[dict]:
    rows = []
    for line in (directory / "blink_val1901.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        paths = item.get("images") or [item["media_path"]]
        images = [str(directory / p) for p in paths]
        for path in images:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        rows.append(dict(
            key=item["id"], category=item["category"].replace(" ", "_"),
            question=item["question"], images=images,
            gold=letter(item.get("answer_letter") or item["answer"]),
            choices=item.get("choices"),
        ))
    digest = check_split(rows)
    if digest != OFFICIAL_KEY_SHA256:
        raise ValueError("BLINK labels differ from eval/val_answers.json. Use the dataset revision in README.md.")
    return rows


def prepare(directory: Path) -> None:
    import pyarrow.parquet as pq

    # Validate the entire split before replacing any existing image panels.
    sources = [(task, path) for task in TASK_SIZES
               for path in sorted((directory / task).glob("val-*.parquet"))]
    keys = []
    for task, path in sources:
        columns = pq.ParquetFile(path).read(columns=["idx", "answer"])
        keys.extend(dict(key=r["idx"], category=task, gold=r["answer"]) for r in columns.to_pylist())
    if check_split(keys) != OFFICIAL_KEY_SHA256:
        raise ValueError("BLINK labels differ from eval/val_answers.json. Use the dataset revision in README.md.")

    image_dir = directory / "panels"
    image_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    for task, path in sources:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                key = row["idx"]
                images = []
                for i in range(1, 5):
                    panel = row.get(f"image_{i}")
                    if panel is not None:
                        dest = image_dir / f"{key}_{i}.jpg"
                        dest.write_bytes(panel["bytes"])
                        images.append(str(dest.relative_to(directory)))
                if not images or not 2 <= len(row["choices"]) <= 4:
                    raise ValueError(f"Invalid BLINK example {key}")
                rows.append(dict(id=key, category=task, question=row["prompt"],
                                 choices=row["choices"], images=images, answer=row["answer"]))
    manifest = directory / "blink_val1901.jsonl"
    tmp = manifest.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(manifest)
    print(f"Prepared {len(rows)} questions in {len(TASK_SIZES)} tasks at {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="BLINK directory containing <task>/val-*.parquet")
    prepare(parser.parse_args().directory)
