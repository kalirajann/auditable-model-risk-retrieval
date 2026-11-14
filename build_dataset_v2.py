#!/usr/bin/env python3
"""Build AMREB v2: a larger, scenario-separated synthetic benchmark."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from build_dataset import MODELS, SOURCES, build_documents, build_questions, dump_json, dump_jsonl, sha256

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_v2"
SPLITS = DATA / "splits"
VERSION = "2.0.0"

PORTFOLIOS = [
    "Northeast", "Southeast", "Midwest", "Southwest", "Pacific",
    "Metro", "Regional", "Digital", "Branch", "Partner",
    "Prime", "Near-prime", "Small Business", "Commercial", "Institutional",
    "Legacy", "Growth", "Core", "Specialty", "Enterprise",
]
QUESTION_WRAPPERS = [
    "For an audit review, {q}",
    "Using the governed records, {q}",
    "For the stated as-of date, {q}",
    "An examiner asks: {q}",
    "Give a citation-ready answer: {q}",
]


def scenario_model(base: dict, number: int) -> dict:
    """Create a deterministic but factually distinct model-risk scenario."""
    model = copy.deepcopy(base)
    code = f"{base['model_id']}{number:02d}"
    model["model_id"] = code
    model["model_name"] = f"{base['model_name']} — {PORTFOLIOS[number - 1]} Portfolio"
    model["owner_old"] = f"{base['owner_old']} ({PORTFOLIOS[number - 1]})"
    model["owner_current"] = f"{base['owner_current']} ({PORTFOLIOS[number - 1]})"
    model["threshold_old"] = f"{base['threshold_old']} [scenario {number:02d}]"
    model["threshold_current"] = f"{base['threshold_current']} [scenario {number:02d}]"
    model["metric_old"] = f"{base['metric_old']} [run {number:02d}]"
    model["metric_current"] = f"{base['metric_current']} [run {number:02d}]"
    model["q1_value"] = f"{base['q1_value']} [run {number:02d}]"
    model["q2_value"] = f"{base['q2_value']} [run {number:02d}]"
    model["dataset"] = f"{base['dataset']}; governed {PORTFOLIOS[number - 1].lower()} scenario {number:02d} extract"
    model["limitation"] = f"{base['limitation']} (scenario {number:02d}, {PORTFOLIOS[number - 1]} portfolio)"
    model["issue"] = f"{base['issue']} in scenario {number:02d}"
    model["remediation"] = f"{base['remediation']} for scenario {number:02d}"
    model["base_family"] = base["model_id"]
    model["scenario_id"] = code
    return model


def expand_questions(model: dict, scenario_number: int) -> list[dict]:
    seeds = build_questions(model)
    by_category: dict[str, list[dict]] = {}
    for seed in seeds:
        by_category.setdefault(seed["category"], []).append(seed)
    split = "train" if scenario_number <= 14 else "development" if scenario_number <= 17 else "test"
    rows: list[dict] = []
    for category, category_seeds in by_category.items():
        for index in range(18):
            seed = copy.deepcopy(category_seeds[index % len(category_seeds)])
            wrapper = QUESTION_WRAPPERS[index % len(QUESTION_WRAPPERS)]
            question = seed["question"].rstrip("?") + "?"
            seed["question"] = wrapper.format(q=question[0].lower() + question[1:])
            seed["question_id"] = f"{model['model_id']}-{category[:3].upper()}-{index + 1:02d}"
            seed["split"] = split
            seed["scenario_id"] = model["scenario_id"]
            seed["base_family"] = model["base_family"]
            seed["paraphrase_group"] = f"{model['base_family']}-{category}-{index % len(category_seeds)}"
            rows.append(seed)
    return rows


def validate(documents: list[dict], questions: list[dict]) -> dict:
    errors: list[str] = []
    doc_ids = [row["document_id"] for row in documents]
    question_ids = [row["question_id"] for row in questions]
    doc_set = set(doc_ids)
    if len(documents) != 1440: errors.append(f"Expected 1440 documents, found {len(documents)}")
    if len(questions) != 10800: errors.append(f"Expected 10800 questions, found {len(questions)}")
    if len(doc_ids) != len(doc_set): errors.append("Duplicate document IDs")
    if len(question_ids) != len(set(question_ids)): errors.append("Duplicate question IDs")
    for row in questions:
        missing = (set(row["gold_document_ids"]) | set(row["superseded_document_ids"])) - doc_set
        if missing: errors.append(f"{row['question_id']} has missing evidence: {sorted(missing)}")
        if row["should_abstain"] == bool(row["gold_document_ids"]):
            errors.append(f"Answerability/gold mismatch: {row['question_id']}")
    split_counts = Counter(row["split"] for row in questions)
    category_counts = Counter(row["category"] for row in questions)
    family_counts = Counter(row["base_family"] for row in questions)
    scenario_splits: dict[str, set[str]] = {}
    for row in questions:
        scenario_splits.setdefault(row["scenario_id"], set()).add(row["split"])
    if dict(split_counts) != {"train": 7560, "development": 1620, "test": 1620}:
        errors.append(f"Split imbalance: {dict(split_counts)}")
    if set(category_counts.values()) != {2160}: errors.append(f"Category imbalance: {dict(category_counts)}")
    if set(family_counts.values()) != {1800}: errors.append(f"Family imbalance: {dict(family_counts)}")
    if any(len(value) != 1 for value in scenario_splits.values()): errors.append("Scenario leakage across splits")
    return {
        "valid": not errors,
        "errors": errors,
        "counts": {
            "documents": len(documents), "questions": len(questions),
            "splits": dict(split_counts), "categories": dict(category_counts),
            "families": dict(family_counts), "scenarios": len(scenario_splits),
        },
        "design_checks": {
            "unique_document_ids": len(doc_ids) == len(doc_set),
            "unique_question_ids": len(question_ids) == len(set(question_ids)),
            "scenario_split_isolation": all(len(value) == 1 for value in scenario_splits.values()),
            "test_reserved": True,
        },
    }


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    scenarios = [scenario_model(base, number) for base in MODELS for number in range(1, 21)]
    documents = [doc for scenario in scenarios for doc in build_documents(scenario)]
    questions = [q for scenario in scenarios for q in expand_questions(scenario, int(scenario["scenario_id"][-2:]))]
    report = validate(documents, questions)
    if not report["valid"]:
        raise SystemExit(json.dumps(report, indent=2))
    dump_jsonl(DATA / "documents.jsonl", documents)
    dump_jsonl(DATA / "questions.jsonl", questions)
    dump_json(DATA / "facts.json", scenarios)
    dump_json(DATA / "source_registry.json", SOURCES)
    dump_json(DATA / "validation_report.json", report)
    for split in ("train", "development", "test"):
        dump_jsonl(SPLITS / f"questions_{split}.jsonl", [q for q in questions if q["split"] == split])
    files = [DATA / "documents.jsonl", DATA / "questions.jsonl", DATA / "facts.json",
             DATA / "source_registry.json", DATA / "validation_report.json"] + list(SPLITS.glob("*.jsonl"))
    dump_json(DATA / "manifest.json", {
        "dataset_name": "Auditable Model Risk Evidence Benchmark", "version": VERSION,
        "generated_by": "build_dataset_v2.py", "synthetic": True,
        "files": {str(path.relative_to(ROOT)): {"sha256": sha256(path), "bytes": path.stat().st_size} for path in files},
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
