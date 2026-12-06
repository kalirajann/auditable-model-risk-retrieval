"""Paired comparison of the Week 5 and Week 6 retrieval paths."""

import argparse
from collections import Counter
import hashlib
import json
import platform
import random
from pathlib import Path
from statistics import mean

import numpy as np
import sklearn

from src.api import EMBEDDING_MODEL, READER_MODEL, PipelineService, QueryRequest


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6"
SEED = 699


def write_json(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def sha256(path):
    with (ROOT / path).open("rb") as artifact:
        return hashlib.file_digest(artifact, "sha256").hexdigest()


def evaluate_ranking(service, question, request, embedding, scoped):
    result = service.rank_evidence(request, embedding, scoped=scoped)
    ids = [row.document_id for row in result.results]
    gold = set(question["gold_document_ids"])
    ranks = [rank for rank, doc_id in enumerate(ids, 1) if doc_id in gold]
    docs = [service.docs_by_id[doc_id] for doc_id in ids]
    return {
        "ids": ids,
        "recall": len(ranks) / len(gold) if gold else None,
        "complete": len(ranks) == len(gold) if gold else None,
        "rr": 1 / ranks[0] if ranks else (0 if gold else None),
        "foreign": any(doc["model_id"] != question["model_id"] for doc in docs),
        "future": any(doc["effective_date"] > question["as_of_date"] for doc in docs),
        "superseded_distractor": bool((set(ids) - gold) & set(question["superseded_document_ids"])),
        "ranking_ms": result.latency_ms,
    }


def request_for(question):
    return QueryRequest(**{key: question[key] for key in
                           ("question", "model_id", "category", "as_of_date")})


def summarize(rows, arm):
    metrics = [row[arm] for row in rows]
    answerable = [row for row in metrics if row["recall"] is not None]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "recall_at_5": mean(row["recall"] for row in answerable) if answerable else None,
        "complete_at_5": sum(row["complete"] for row in answerable),
        "mrr_at_5": mean(row["rr"] for row in answerable) if answerable else None,
        "foreign_queries": sum(row["foreign"] for row in metrics),
        "future_queries": sum(row["future"] for row in metrics),
        "superseded_distractor_queries": sum(row["superseded_distractor"] for row in metrics),
        "median_ranking_ms": float(np.median([row["ranking_ms"] for row in metrics])),
    }


def retrieval_run(service, questions):
    rows = []
    for start in range(0, len(questions), 64):
        batch = questions[start:start + 64]
        inputs = [f"search_query: {service.model_name(q['model_id'])}: {q['question']}" for q in batch]
        vectors = service.ollama.embed(EMBEDDING_MODEL, inputs)
        for question, embedding in zip(batch, vectors, strict=True):
            request = request_for(question)
            row = {key: question[key] for key in
                   ("question_id", "scenario_id", "base_family", "category", "gold_document_ids")}
            for arm in (("A", "B") if len(rows) % 2 == 0 else ("B", "A")):
                row[arm] = evaluate_ranking(service, question, request, embedding, scoped=arm == "B")
            rows.append(row)
        print(f"Paired retrieval: {len(rows)}/{len(questions)}", flush=True)
    categories = sorted({row["category"] for row in rows})
    families = sorted({row["base_family"] for row in rows})
    write_json("retrieval_cases.json", rows)
    write_json("retrieval_summary.json", {
        "split": questions[0]["split"], "scenarios": len({row["scenario_id"] for row in rows}),
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "embedding_model": EMBEDDING_MODEL,
        "sha256": {path: sha256(path)
                   for path in ("data_v2/questions.jsonl", "data_v2/documents.jsonl",
                                "results/week4/cache/documents.npz", "results/week4/optimized_ranker.joblib")},
        "overall": {arm: summarize(rows, arm) for arm in ("A", "B")},
        "paired_complete_outcomes": dict(Counter(
            f"A={row['A']['complete']}, B={row['B']['complete']}"
            for row in rows if row["gold_document_ids"])),
        "by_category": {category: {
            arm: summarize([row for row in rows if row["category"] == category], arm)
            for arm in ("A", "B")} for category in categories},
        "by_family": {family: {
            arm: summarize([row for row in rows if row["base_family"] == family], arm)
            for arm in ("A", "B")} for family in families},
    })


def reader_run(service, questions):
    rng = random.Random(SEED)
    groups = sorted({(q["base_family"], q["category"]) for q in questions})
    sample = [rng.choice([q for q in questions if (q["base_family"], q["category"]) == group])
              for group in groups]
    rows = []
    for q in sample:
        response = service.answer(request_for(q))
        row = {key: q[key] for key in ("question_id", "question", "category", "expected_answer",
                                      "gold_document_ids", "should_abstain")}
        row.update(response.model_dump(exclude={"evidence", "request_id"}))
        row["retrieved_document_ids"] = [doc.document_id for doc in response.evidence]
        rows.append(row)
        print(f"Reader smoke check: {len(rows)}/{len(sample)}", flush=True)
        write_json("reader_cases.json", {"seed": SEED, "reader_model": READER_MODEL,
                                         "planned_sample": len(sample), "cases": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", action="store_true", help="Run the live reader sample instead.")
    args = parser.parse_args()
    service = PipelineService()
    questions = [row for row in service.questions if row["split"] == "test"]
    (reader_run if args.reader else retrieval_run)(service, questions)
