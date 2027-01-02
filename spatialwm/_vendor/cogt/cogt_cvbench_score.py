"""Run the pinned CV-Bench parser and original source-balanced aggregate."""

import ast
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

from cogt_paper_eval import digest


FUNCTIONS = {"_extract_answer_letter", "cv_bench_process_results", "cv_bench_aggregate_results",
             "cv_bench_default_aggregate_results"}


def load_official(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "source.json").read_text())
    if not {"utils.py", "mcq_extract.py"} <= receipt["files"].keys():
        raise ValueError("CV-Bench requires checksums for utils.py and mcq_extract.py")
    if any(digest(directory / name) != info["sha256"] for name, info in receipt["files"].items()):
        raise ValueError("Pinned CV-Bench official scoring bytes changed")
    name = "imago_pinned_cv_mcq"
    spec = importlib.util.spec_from_file_location(name, directory / "mcq_extract.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    tree = ast.parse((directory / "utils.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    # Recent lmms-eval versions merged the source-balanced reducer into
    # cv_bench_aggregate_results and added a module-level fallback regex.
    if {node.name for node in nodes} not in (FUNCTIONS, FUNCTIONS - {"cv_bench_default_aggregate_results"}):
        raise RuntimeError("Pinned CV-Bench scorer no longer exposes the expected functions")
    nodes = [node for node in tree.body if node in nodes or (
        isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_LEADING_LABEL" for t in node.targets
        )
    )]
    namespace = dict(re=re, defaultdict=defaultdict, Any=Any, Dict=Dict, List=List, Optional=Optional,
                     extract_final_mcq_answer=module.extract_final_mcq_answer)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(directory / "utils.py"), "exec"), namespace)
    if any(namespace["_extract_answer_letter"](label) != label for label in "ABCDEF"):
        raise RuntimeError("CV-Bench requires an answer extractor supporting options A through F")
    return namespace


def source_name(row):
    source = row["source_dataset"]
    if source == "ADE20K Validation Set":
        return "ADE20K"
    if source == "COCO 2017 Validation Set":
        return "COCO"
    if source in ("Omni3D_Hypersim", "Omni3D_SUNRGBD", "Omni3D_nuScenes"):
        return "Omni3D"
    raise ValueError(f"Unrecognized canonical CV-Bench source dataset: {source}")


def score(namespace, row, prediction):
    kind, task = row["category"].split("/", 1)
    doc = dict(idx=int(row["key"].split(":")[1]), type=kind, task=task,
               answer=row["gold"], source=source_name(row))
    result = namespace["cv_bench_process_results"](doc, [prediction])["cv_bench_acc"]
    return float(result["is_correct"]), result


def summarize(namespace, records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["source"]].append(float(row["is_correct"]))
    accuracy = {name: sum(values) / len(values) for name, values in grouped.items()}
    complete = set(accuracy) == {"ADE20K", "COCO", "Omni3D"}
    aggregate = namespace.get("cv_bench_default_aggregate_results", namespace["cv_bench_aggregate_results"])
    micro = sum(float(row["is_correct"]) for row in records) / len(records)
    return dict(n=len(records), official_source_balanced_pct=(
        100*aggregate(records) if complete else None
    ), micro_pct=100*micro, complete_sources=complete,
                source_accuracy_pct={name:100*value for name,value in accuracy.items()},
                formula="0.5*((ADE20K+COCO)/2+Omni3D)")
