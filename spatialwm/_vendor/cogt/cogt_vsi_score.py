"""Use the pinned official VSI scoring functions without loading video frameworks."""

import ast
from functools import partial
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from cogt_paper_eval import digest


CONSTANTS = {"_NUMBER_WORDS", "_NUM_RE", "MCA_QUESTION_TYPES", "NA_QUESTION_TYPES",
             "METRICS_FOR_MCA", "METRICS_FOR_NA", "WORST_CASE_FOR_METRICS"}
FUNCTIONS = {"fuzzy_matching", "exact_match", "abs_dist_norm", "mean_relative_accuracy",
             "to_float", "extract_number", "vsibench_process_results", "_compute_all_subscores"}


def load_official(directory):
    """Load the unchanged upstream pure scorer with its exact parsing dependency."""
    directory = Path(directory)
    receipt = json.loads((directory / "source.json").read_text())
    if not {"utils.py", "mcq_extract.py"} <= receipt["files"].keys():
        raise ValueError("VSI-Bench requires checksums for utils.py and mcq_extract.py")
    for name, info in receipt["files"].items():
        if digest(directory / name) != info["sha256"]:
            raise RuntimeError("Pinned upstream VSI scorer bytes changed")
    module_name = "imago_pinned_vsi_mcq"
    spec = importlib.util.spec_from_file_location(module_name, directory / "mcq_extract.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    tree = ast.parse((directory / "utils.py").read_text())
    selected = []
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            selected.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if names & CONSTANTS:
                selected.append(node)
                found.update(names)
    if found != CONSTANTS | FUNCTIONS:
        raise RuntimeError(f"Official VSI scorer scope changed: {sorted((CONSTANTS | FUNCTIONS) ^ found)}")
    namespace = dict(np=np, pd=pd, re=re, partial=partial,
                     extract_final_mcq_answer=module.extract_final_mcq_answer)
    code = compile(ast.Module(body=selected, type_ignores=[]), str(directory / "utils.py"), "exec")
    exec(code, namespace)
    return namespace


def score(namespace, original, prediction):
    row = dict(original)
    result = namespace["vsibench_process_results"](row, [prediction])["vsibench_overall"]
    metric = "accuracy" if row["question_type"] in namespace["MCA_QUESTION_TYPES"] else "MRA:.5:.95:.05"
    return float(result[metric]), result


def summarize(namespace, records):
    if not records:
        raise ValueError("No official VSI predictions to score")
    micro = [row["accuracy"] if row["question_type"] in namespace["MCA_QUESTION_TYPES"]
             else row["MRA:.5:.95:.05"] for row in records]
    required = set(namespace["MCA_QUESTION_TYPES"] + namespace["NA_QUESTION_TYPES"])
    if {row["question_type"] for row in records} != required:
        return dict(n=len(records), official_macro_pct=None, micro_pct=100*float(np.mean(micro)),
                    complete_question_types=False)
    metrics = namespace["_compute_all_subscores"](records)
    output = {key: float(value) for key, value in metrics.items()}
    return dict(n=len(records), official_macro_pct=100*output["overall"],
                micro_pct=100*float(np.mean(micro)), complete_question_types=True,
                subscores_pct={key:100*value for key,value in output.items()
                                                                  if key != "overall"})
