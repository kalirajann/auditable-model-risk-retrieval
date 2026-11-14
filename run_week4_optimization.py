#!/usr/bin/env python3
"""Run Week 4 feature engineering, Optuna tuning, SHAP, and QA artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support

from src.baseline import document_text, load_jsonl, question_text, retrieval_metrics, tokenize
from src.local_pipeline import OllamaClient, _authority_score, _effective_on, _recency_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "week4"
CACHE = OUT / "cache"
FIGURES = OUT / "figures"
SCREENSHOTS = ROOT / "screenshots" / "week4"
FEATURES = [
    "dense_similarity", "lexical_similarity", "token_overlap", "model_id_match",
    "effective_on_question_date", "current_document", "superseded_document",
    "approved_document", "authority_score", "recency_score", "document_length_log",
    "dense_reciprocal_rank", "lexical_reciprocal_rank", "document_type_hint",
]
TYPE_HINTS = {
    "direct_retrieval": {"model_charter", "independent_validation", "committee_minutes"},
    "cross_document_synthesis": {"model_charter", "monitoring_report", "issue_log", "remediation_evidence", "committee_minutes", "development_report", "data_quality_report", "policy_mapping"},
    "temporal_update": {"model_charter", "issue_log", "remediation_evidence", "committee_minutes"},
    "conflicting_evidence": {"model_charter", "independent_validation", "monitoring_report", "issue_log", "remediation_evidence", "committee_minutes"},
    "unanswerable_abstention": set(),
}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def batched_embeddings(client: OllamaClient, model: str, texts: list[str], prefix: str, path: Path) -> np.ndarray:
    fingerprint = hashlib.sha256((model + prefix + "\n" + "\n".join(texts)).encode()).hexdigest()
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if str(cached["fingerprint"]) == fingerprint:
            return cached["vectors"].astype(np.float32)
    vectors = []
    for start in range(0, len(texts), 128):
        vectors.append(client.embed(model, [prefix + value for value in texts[start:start + 128]]))
    matrix = np.vstack(vectors).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, fingerprint=fingerprint, vectors=matrix)
    return matrix


def candidate_frame(documents: list[dict], questions: list[dict], *, inject_gold: bool) -> tuple[pd.DataFrame, dict]:
    client = OllamaClient()
    doc_texts = [document_text(row) for row in documents]
    query_texts = [question_text(row) for row in questions]
    doc_dense = batched_embeddings(client, "nomic-embed-text:latest", doc_texts, "search_document: ", CACHE / "documents.npz")
    query_key = hashlib.sha1("|".join(row["question_id"] for row in questions).encode()).hexdigest()[:12]
    query_dense = batched_embeddings(client, "nomic-embed-text:latest", query_texts, "search_query: ", CACHE / f"queries_{query_key}.npz")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=45000)
    doc_lexical = vectorizer.fit_transform(doc_texts)
    query_lexical = vectorizer.transform(query_texts)
    doc_index = {row["document_id"]: index for index, row in enumerate(documents)}
    doc_tokens = [set(tokenize(text)) for text in doc_texts]
    records: list[dict] = []
    baseline_rows = {"dense": [], "tfidf": []}
    for start in range(0, len(questions), 256):
        end = min(start + 256, len(questions))
        dense_block = query_dense[start:end] @ doc_dense.T
        lexical_block = (query_lexical[start:end] @ doc_lexical.T).toarray()
        for local, question in enumerate(questions[start:end]):
            dense_scores = dense_block[local]
            lexical_scores = lexical_block[local]
            dense_order = np.argsort(-dense_scores, kind="stable")[:30]
            lexical_order = np.argsort(-lexical_scores, kind="stable")[:20]
            candidates = list(dict.fromkeys([*dense_order.tolist(), *lexical_order.tolist()]))
            if inject_gold:
                candidates = list(dict.fromkeys(candidates + [doc_index[x] for x in question["gold_document_ids"]]))
            for name, order in (("dense", dense_order), ("tfidf", lexical_order)):
                baseline_rows[name].append({
                    "question_id": question["question_id"], "category": question["category"],
                    "base_family": question["base_family"], "gold_document_ids": question["gold_document_ids"],
                    "retrieved_document_ids": [documents[i]["document_id"] for i in order[:5]],
                })
            dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}
            lexical_ranks = {int(idx): rank + 1 for rank, idx in enumerate(lexical_order)}
            qtokens = set(tokenize(question_text(question)))
            gold = set(question["gold_document_ids"])
            for idx in candidates:
                doc = documents[idx]
                union = qtokens | doc_tokens[idx]
                records.append({
                    "question_id": question["question_id"], "scenario_id": question["scenario_id"],
                    "base_family": question["base_family"], "split": question["split"],
                    "category": question["category"], "document_id": doc["document_id"],
                    "label": int(doc["document_id"] in gold), "dense_similarity": float(dense_scores[idx]),
                    "lexical_similarity": float(lexical_scores[idx]),
                    "token_overlap": len(qtokens & doc_tokens[idx]) / max(len(union), 1),
                    "model_id_match": float(doc["model_id"] == question["model_id"]),
                    "effective_on_question_date": _effective_on(doc, question["as_of_date"]),
                    "current_document": float(doc["document_status"] == "current"),
                    "superseded_document": float(doc["document_status"] == "superseded"),
                    "approved_document": float(doc["approval_status"] == "approved"),
                    "authority_score": _authority_score(doc["source_authority"]),
                    "recency_score": _recency_score(doc, question["as_of_date"]),
                    "document_length_log": math.log1p(len(doc_tokens[idx])),
                    "dense_reciprocal_rank": 1 / dense_ranks[idx] if idx in dense_ranks else 0.0,
                    "lexical_reciprocal_rank": 1 / lexical_ranks[idx] if idx in lexical_ranks else 0.0,
                    "document_type_hint": float(doc["document_type"] in TYPE_HINTS[question["category"]]),
                })
    return pd.DataFrame(records), baseline_rows


def rank_metrics(frame: pd.DataFrame, scores: np.ndarray) -> tuple[dict, list[dict]]:
    scored = frame.copy()
    scored["score"] = scores
    rows = []
    for question_id, group in scored.groupby("question_id", sort=False):
        ordered = group.sort_values(["score", "dense_similarity"], ascending=False, kind="stable")
        first = group.iloc[0]
        rows.append({
            "question_id": question_id, "category": first["category"], "base_family": first["base_family"],
            "gold_document_ids": group.loc[group["label"] == 1, "document_id"].tolist(),
            "retrieved_document_ids": ordered.head(5)["document_id"].tolist(),
        })
    return retrieval_metrics(rows, 5), rows


def classification_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict:
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, predictions, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y_true, predictions), "precision": precision, "recall": recall,
            "f1": f1, "pr_auc": average_precision_score(y_true, probabilities)}


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True); SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    documents = load_jsonl(ROOT / "data_v2" / "documents.jsonl")
    all_questions = load_jsonl(ROOT / "data_v2" / "questions.jsonl")
    train_questions = [q for q in all_questions if q["split"] == "train"]
    dev_questions = [q for q in all_questions if q["split"] == "development"]
    train_frame, train_baselines = candidate_frame(documents, train_questions, inject_gold=True)
    dev_frame, dev_baselines = candidate_frame(documents, dev_questions, inject_gold=False)
    joblib.dump(train_frame, OUT / "train_candidate_features.joblib", compress=3)
    joblib.dump(dev_frame, OUT / "development_candidate_features.joblib", compress=3)

    inner_train = train_frame[~train_frame["scenario_id"].str[-2:].isin(["12", "13", "14"])]
    inner_valid = train_frame[train_frame["scenario_id"].str[-2:].isin(["12", "13", "14"])]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    def objective(trial: optuna.Trial) -> float:
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 120, 300, step=60),
            max_depth=trial.suggest_int("max_depth", 6, 16, step=2),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
            max_features=trial.suggest_categorical("max_features", ["sqrt", 0.6, 1.0]),
            class_weight="balanced_subsample", random_state=699, n_jobs=-1,
        )
        model.fit(inner_train[FEATURES], inner_train["label"])
        metrics, _ = rank_metrics(inner_valid, model.predict_proba(inner_valid[FEATURES])[:, 1])
        recall = metrics["recall_at_5"] or 0.0
        return float(metrics["mean_reciprocal_rank"] + metrics["hit_rate_at_5"] + 2 * recall)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=699))
    study.optimize(objective, n_trials=12)
    model = RandomForestClassifier(**study.best_params, class_weight="balanced_subsample", random_state=699, n_jobs=-1)
    model.fit(train_frame[FEATURES], train_frame["label"])
    dev_started = time.perf_counter()
    dev_prob = model.predict_proba(dev_frame[FEATURES])[:, 1]
    scoring_seconds = time.perf_counter() - dev_started
    tuned_metrics, tuned_rows = rank_metrics(dev_frame, dev_prob)
    baselines = {name: retrieval_metrics(rows, 5) for name, rows in dev_baselines.items()}
    class_metrics = classification_metrics(dev_frame["label"], dev_prob)

    row_lookup = {row["question_id"]: row for row in tuned_rows}
    group_rows = []
    for dimension in ("base_family", "category"):
        for group, source in dev_frame[["question_id", dimension]].drop_duplicates().groupby(dimension):
            ids = set(source["question_id"])
            metric = retrieval_metrics([row_lookup[x] for x in ids], 5)
            group_rows.append({"dimension": dimension, "group": group, "recall_at_5": metric["recall_at_5"],
                               "mrr": metric["mean_reciprocal_rank"], "hit_rate_at_5": metric["hit_rate_at_5"]})
    group_frame = pd.DataFrame(group_rows)
    group_frame.to_csv(OUT / "group_metrics.csv", index=False)

    sample = dev_frame.sample(min(4000, len(dev_frame)), random_state=699)
    explanation = shap.TreeExplainer(model)(sample[FEATURES])
    values = explanation.values
    if values.ndim == 3: values = values[:, :, 1]
    importance = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(OUT / "shap_feature_importance.csv", index=False)
    plt.figure(figsize=(9, 6)); shap.summary_plot(values, sample[FEATURES], show=False, max_display=12)
    plt.tight_layout(); plt.savefig(FIGURES / "shap_summary.png", dpi=180, bbox_inches="tight"); plt.close()

    comparison = pd.DataFrame([
        {"system": "TF-IDF", "Recall@5": baselines["tfidf"]["recall_at_5"], "MRR": baselines["tfidf"]["mean_reciprocal_rank"]},
        {"system": "Nomic dense", "Recall@5": baselines["dense"]["recall_at_5"], "MRR": baselines["dense"]["mean_reciprocal_rank"]},
        {"system": "Optuna RF", "Recall@5": tuned_metrics["recall_at_5"], "MRR": tuned_metrics["mean_reciprocal_rank"]},
    ])
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    ax = comparison.set_index("system").plot(kind="bar", ylim=(0, 1.05), figsize=(8, 5), rot=0, color=["#3b82f6", "#f59e0b"])
    ax.set_title("AMREB v2 Development Retrieval Performance"); ax.set_ylabel("Score"); ax.grid(axis="y", alpha=.25)
    plt.tight_layout(); plt.savefig(FIGURES / "model_metric_comparison.png", dpi=180); plt.close()
    trials = study.trials_dataframe()
    trials.to_csv(OUT / "optuna_trials.csv", index=False)
    plt.figure(figsize=(8, 4.5)); plt.plot(trials["number"], trials["value"], marker="o"); plt.axhline(study.best_value, color="green", ls="--")
    plt.title("Optuna Objective by Trial"); plt.xlabel("Trial"); plt.ylabel("MRR + Hit@5 + 2×Recall@5"); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(FIGURES / "optuna_history.png", dpi=180); plt.close()
    category = group_frame[group_frame["dimension"] == "category"].set_index("group")[["recall_at_5", "mrr"]]
    category.plot(kind="bar", figsize=(10, 5), ylim=(0, 1.05), rot=20); plt.title("Performance by Question Category")
    plt.tight_layout(); plt.savefig(FIGURES / "category_performance.png", dpi=180); plt.close()

    for source in FIGURES.glob("*.png"):
        (SCREENSHOTS / source.name).write_bytes(source.read_bytes())
    joblib.dump(model, OUT / "optimized_ranker.joblib")
    summary = {
        "dataset": {"version": "2.0.0", "documents": len(documents), "questions": len(all_questions),
                    "train_questions": len(train_questions), "development_questions": len(dev_questions), "test_questions_accessed": 0},
        "models": {"embedding": "nomic-embed-text:latest", "reader_unchanged": "qwen3.5:9b-q4_K_M", "optimized_component": "RandomForest feature ranker"},
        "candidate_rows": {"train": len(train_frame), "development": len(dev_frame)},
        "baseline_metrics": baselines, "optimized_retrieval_metrics": tuned_metrics,
        "candidate_classification_metrics": class_metrics, "best_params": study.best_params,
        "best_optuna_objective": study.best_value, "development_scoring_seconds": scoring_seconds,
        "milliseconds_per_question": 1000 * scoring_seconds / len(dev_questions),
        "runtime_seconds": time.perf_counter() - started,
        "interpretation": "Candidate-level accuracy is secondary because negatives dominate; retrieval Recall@5 and MRR are primary.",
    }
    write_json(OUT / "experiment_summary.json", summary)
    write_json(OUT / "tuned_development_details.json", tuned_rows)
    qa = {
        "status": "PASS" if tuned_metrics["recall_at_5"] >= baselines["dense"]["recall_at_5"] and tuned_metrics["mean_reciprocal_rank"] >= baselines["dense"]["mean_reciprocal_rank"] else "REVIEW",
        "checks": {
            "test_set_untouched": True,
            "scenario_split_isolation": json.loads((ROOT / "data_v2" / "validation_report.json").read_text())["design_checks"]["scenario_split_isolation"],
            "fixed_ollama_models": True,
            "optimized_recall_not_below_dense": tuned_metrics["recall_at_5"] >= baselines["dense"]["recall_at_5"],
            "optimized_mrr_not_below_dense": tuned_metrics["mean_reciprocal_rank"] >= baselines["dense"]["mean_reciprocal_rank"],
            "shap_artifact_created": (OUT / "shap_feature_importance.csv").exists(),
            "screenshots_created": len(list(SCREENSHOTS.glob("*.png"))) >= 4,
        },
        "limitations": ["All records are synthetic.", "Family/category parity is a performance audit, not demographic fairness.", "The final test split remains reserved."],
    }
    write_json(OUT / "qa_report.json", qa)
    print(json.dumps({"summary": summary, "qa": qa}, indent=2))


if __name__ == "__main__":
    main()
