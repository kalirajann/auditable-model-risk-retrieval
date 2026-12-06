"""FastAPI service for the optimized AMREB retrieval and answering pipeline."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from .baseline import document_text, load_jsonl, tokenize
from .local_pipeline import (
    OllamaClient,
    _authority_score,
    _effective_on,
    _recency_score,
    checked_reader_response,
    grounded_reader_local,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_v2"
WEEK4_DIR = ROOT / "results" / "week4"
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
READER_MODEL = os.getenv("READER_MODEL", "qwen3.5:9b-q4_K_M")

FEATURES = [
    "dense_similarity",
    "lexical_similarity",
    "token_overlap",
    "model_id_match",
    "effective_on_question_date",
    "current_document",
    "superseded_document",
    "approved_document",
    "authority_score",
    "recency_score",
    "document_length_log",
    "dense_reciprocal_rank",
    "lexical_reciprocal_rank",
    "document_type_hint",
]

QuestionCategory = Literal[
    "direct_retrieval",
    "cross_document_synthesis",
    "temporal_update",
    "conflicting_evidence",
    "unanswerable_abstention",
]

TYPE_HINTS: dict[str, set[str]] = {
    "direct_retrieval": {"model_charter", "independent_validation", "committee_minutes"},
    "cross_document_synthesis": {
        "model_charter",
        "monitoring_report",
        "issue_log",
        "remediation_evidence",
        "committee_minutes",
        "development_report",
        "data_quality_report",
        "policy_mapping",
    },
    "temporal_update": {"model_charter", "issue_log", "remediation_evidence", "committee_minutes"},
    "conflicting_evidence": {
        "model_charter",
        "independent_validation",
        "monitoring_report",
        "issue_log",
        "remediation_evidence",
        "committee_minutes",
    },
    "unanswerable_abstention": set(),
}


class QueryRequest(BaseModel):
    """A model-risk evidence request with the context needed by the ranker."""

    question: Annotated[str, Field(min_length=5, max_length=2000)]
    model_id: Annotated[str, Field(min_length=2, max_length=80)]
    category: QuestionCategory = "direct_retrieval"
    as_of_date: date = Field(default_factory=date.today)
    top_k: Annotated[int, Field(ge=1, le=10)] = 5

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What is the current validation status and remaining limitation?",
                    "model_id": "CTF15",
                    "category": "direct_retrieval",
                    "as_of_date": "2026-10-15",
                    "top_k": 5,
                }
            ]
        }
    }


class EvidenceResult(BaseModel):
    rank: int
    document_id: str
    document_type: str
    document_status: str
    approval_status: str
    score: float
    dense_similarity: float
    lexical_similarity: float
    content_preview: str


class RetrievalResponse(BaseModel):
    request_id: str
    model_id: str
    model_name: str
    results: list[EvidenceResult]
    latency_ms: float


class AnswerResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[str]
    abstained: bool
    evidence: list[EvidenceResult]
    retrieval_latency_ms: float
    reader_latency_seconds: float | None = None


class PipelineService:
    """Loads the fixed Week 4 artifacts once and serves deterministic retrieval."""

    def __init__(self) -> None:
        self.documents = load_jsonl(DATA_DIR / "documents.jsonl")
        self.questions = load_jsonl(DATA_DIR / "questions.jsonl")
        self.docs_by_id = {row["document_id"]: row for row in self.documents}
        self.docs_by_model: dict[str, list[dict]] = {}
        self.indices_by_model: dict[str, list[int]] = {}
        for index, row in enumerate(self.documents):
            self.docs_by_model.setdefault(row["model_id"], []).append(row)
            self.indices_by_model.setdefault(row["model_id"], []).append(index)

        self.document_texts = [document_text(row) for row in self.documents]
        self.document_tokens = [set(tokenize(value)) for value in self.document_texts]
        cached = np.load(WEEK4_DIR / "cache" / "documents.npz", allow_pickle=False)
        self.document_embeddings = cached["vectors"].astype(np.float32)
        if len(self.document_embeddings) != len(self.documents):
            raise RuntimeError("Cached embeddings do not match the AMREB v2 document count.")

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=45000,
        )
        self.document_lexical = self.vectorizer.fit_transform(self.document_texts)
        self.ranker = joblib.load(WEEK4_DIR / "optimized_ranker.joblib")
        self.ollama = OllamaClient(OLLAMA_URL)

    def model_name(self, model_id: str) -> str:
        matches = self.docs_by_model.get(model_id)
        if not matches:
            sample = sorted(self.docs_by_model)[:8]
            raise HTTPException(
                status_code=404,
                detail={"message": f"Unknown model_id: {model_id}", "example_model_ids": sample},
            )
        return str(matches[0]["model_name"])

    def retrieve(self, request: QueryRequest) -> RetrievalResponse:
        started = time.perf_counter()
        model_name = self.model_name(request.model_id)
        query = f"{model_name}: {request.question}"
        query_embedding = self.ollama.embed(EMBEDDING_MODEL, ["search_query: " + query])[0]
        result = self.rank_evidence(request, query_embedding)
        result.latency_ms = round((time.perf_counter() - started) * 1000, 3)
        return result

    def rank_evidence(
        self, request: QueryRequest, query_embedding: np.ndarray, *, scoped: bool = True
    ) -> RetrievalResponse:
        started = time.perf_counter()
        model_name = self.model_name(request.model_id)
        query = f"{model_name}: {request.question}"
        dense_scores = self.document_embeddings @ query_embedding
        query_lexical = self.vectorizer.transform([query])
        lexical_scores = (self.document_lexical @ query_lexical.T).toarray().ravel()

        dense_order = np.argsort(-dense_scores, kind="stable")[:30]
        lexical_order = np.argsort(-lexical_scores, kind="stable")[:20]
        candidates = list(dict.fromkeys([*dense_order.tolist(), *lexical_order.tolist()]))
        if scoped:
            as_of = request.as_of_date.isoformat()
            # Retired records can still be needed for historical comparisons.
            candidates = [
                index for index in self.indices_by_model[request.model_id]
                if self.documents[index]["effective_date"] <= as_of
            ]
        dense_ranks = {int(index): rank + 1 for rank, index in enumerate(dense_order)}
        lexical_ranks = {int(index): rank + 1 for rank, index in enumerate(lexical_order)}
        query_tokens = set(tokenize(query))

        feature_rows: list[list[float]] = []
        for index in candidates:
            doc = self.documents[index]
            union = query_tokens | self.document_tokens[index]
            feature_rows.append(
                [
                    float(dense_scores[index]),
                    float(lexical_scores[index]),
                    len(query_tokens & self.document_tokens[index]) / max(len(union), 1),
                    float(doc["model_id"] == request.model_id),
                    _effective_on(doc, request.as_of_date.isoformat()),
                    float(doc["document_status"] == "current"),
                    float(doc["document_status"] == "superseded"),
                    float(doc["approval_status"] == "approved"),
                    _authority_score(doc["source_authority"]),
                    _recency_score(doc, request.as_of_date.isoformat()),
                    math.log1p(len(self.document_tokens[index])),
                    1 / dense_ranks[index] if index in dense_ranks else 0.0,
                    1 / lexical_ranks[index] if index in lexical_ranks else 0.0,
                    float(doc["document_type"] in TYPE_HINTS[request.category]),
                ]
            )

        feature_frame = pd.DataFrame(feature_rows, columns=FEATURES)
        probabilities = self.ranker.predict_proba(feature_frame)[:, 1] if candidates else []
        ordered = sorted(
            zip(candidates, probabilities, strict=True),
            key=lambda item: (float(item[1]), float(dense_scores[item[0]])),
            reverse=True,
        )[: request.top_k]
        results = []
        for rank, (index, score) in enumerate(ordered, start=1):
            doc = self.documents[index]
            preview = " ".join(str(doc["content"]).split())[:360]
            results.append(
                EvidenceResult(
                    rank=rank,
                    document_id=doc["document_id"],
                    document_type=doc["document_type"],
                    document_status=doc["document_status"],
                    approval_status=doc["approval_status"],
                    score=round(float(score), 8),
                    dense_similarity=round(float(dense_scores[index]), 8),
                    lexical_similarity=round(float(lexical_scores[index]), 8),
                    content_preview=preview,
                )
            )

        elapsed_ms = (time.perf_counter() - started) * 1000
        request_id = f"amreb-{time.time_ns()}"
        return RetrievalResponse(
            request_id=request_id,
            model_id=request.model_id,
            model_name=model_name,
            results=results,
            latency_ms=round(elapsed_ms, 3),
        )

    def answer(self, request: QueryRequest) -> AnswerResponse:
        retrieval = self.retrieve(request)
        evidence_docs = [self.docs_by_id[row.document_id] for row in retrieval.results]
        reader = grounded_reader_local(
            {
                "question": request.question,
                "as_of_date": request.as_of_date.isoformat(),
            },
            evidence_docs,
            READER_MODEL,
            OLLAMA_URL,
        ) if evidence_docs else checked_reader_response({}, set())
        return AnswerResponse(
            request_id=retrieval.request_id,
            answer=str(reader.get("answer", "")),
            citations=[str(value) for value in reader.get("citations", [])],
            abstained=bool(reader.get("abstained", False)),
            evidence=retrieval.results,
            retrieval_latency_ms=retrieval.latency_ms,
            reader_latency_seconds=reader.get("latency_seconds"),
        )


service: PipelineService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service
    service = PipelineService()
    yield
    service = None


app = FastAPI(
    title="Auditable Model-Risk Evidence API",
    summary="Local, cloud-ready API for the AMREB banking model-risk retrieval system.",
    description=(
        "This prototype serves the fixed Nomic embedding model, Optuna-tuned random-forest "
        "ranker, and Qwen grounded reader through Ollama. All benchmark records are synthetic."
    ),
    version="0.6.0",
    lifespan=lifespan,
    contact={"name": "Kalirajan Natarajan"},
)


def get_service() -> PipelineService:
    if service is None:
        raise HTTPException(status_code=503, detail="Pipeline is still starting.")
    return service


def ollama_status() -> tuple[bool, list[str], str | None]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as response:
            payload = json.load(response)
        models = sorted(str(item.get("name", "")) for item in payload.get("models", []))
        return True, models, None
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        return False, [], str(error)


@app.get("/", tags=["Service"])
def root() -> dict:
    return {
        "service": app.title,
        "version": app.version,
        "swagger_ui": "/docs",
        "openapi_schema": "/openapi.json",
    }


@app.get("/health", tags=["Service"])
def health() -> dict:
    running, models, error = ollama_status()
    required = {EMBEDDING_MODEL, READER_MODEL}
    return {
        "status": "healthy" if running and required.issubset(set(models)) else "degraded",
        "api_ready": service is not None,
        "ollama_running": running,
        "required_models": sorted(required),
        "available_models": models,
        "missing_models": sorted(required - set(models)),
        "error": error,
    }


@app.get("/model-info", tags=["Service"])
def model_info() -> dict:
    pipeline = get_service()
    return {
        "dataset": "AMREB v2 synthetic benchmark",
        "document_count": len(pipeline.documents),
        "embedding_model": EMBEDDING_MODEL,
        "ranker": "Optuna-tuned RandomForestClassifier",
        "reader_model": READER_MODEL,
        "test_set_accessed": False,
    }


@app.get(
    "/model-risk-evidence/catalog",
    tags=["Model-Risk Evidence"],
    summary="Describe the AMREB benchmark",
)
def benchmark_catalog() -> dict:
    """Return dataset scope and split metadata without exposing reserved test answers."""
    pipeline = get_service()
    split_counts = Counter(row["split"] for row in pipeline.questions)
    category_counts = Counter(row["category"] for row in pipeline.questions)
    document_type_counts = Counter(row["document_type"] for row in pipeline.documents)
    scenarios_by_split = {
        split: sorted({row["scenario_id"] for row in pipeline.questions if row["split"] == split})
        for split in ("train", "development", "test")
    }
    family_examples: dict[str, dict] = {}
    for row in pipeline.questions:
        family_examples.setdefault(
            row["base_family"],
            {"example_model_id": row["model_id"], "example_model_name": row["model_name"]},
        )
    return {
        "dataset": "Auditable Model Risk Evidence Benchmark",
        "version": "2.0.0",
        "synthetic": True,
        "documents": len(pipeline.documents),
        "questions": len(pipeline.questions),
        "model_scenarios": len(pipeline.docs_by_model),
        "question_splits": dict(split_counts),
        "scenarios_per_split": {key: len(value) for key, value in scenarios_by_split.items()},
        "test_policy": "Reserved for final evaluation; test expected answers are not served by this API.",
        "question_categories": dict(category_counts),
        "document_types": dict(document_type_counts),
        "model_families": family_examples,
    }


@app.get(
    "/model-risk-evidence/examples",
    tags=["Model-Risk Evidence"],
    summary="Show development question and answer examples",
)
def benchmark_examples() -> dict:
    """Return one safe development example per question category for Swagger users."""
    pipeline = get_service()
    categories = [
        "direct_retrieval",
        "cross_document_synthesis",
        "temporal_update",
        "conflicting_evidence",
        "unanswerable_abstention",
    ]
    examples = []
    for category in categories:
        row = next(
            item
            for item in pipeline.questions
            if item["split"] == "development"
            and item["model_id"] == "CTF15"
            and item["category"] == category
        )
        examples.append(
            {
                "question_id": row["question_id"],
                "category": row["category"],
                "request_payload": {
                    "question": row["question"],
                    "model_id": row["model_id"],
                    "category": row["category"],
                    "as_of_date": row["as_of_date"],
                    "top_k": 5,
                },
                "expected_answer": row["expected_answer"],
                "gold_document_ids": row["gold_document_ids"],
                "should_abstain": row["should_abstain"],
            }
        )
    return {
        "split": "development",
        "model_id": "CTF15",
        "notice": "These are development examples. Reserved test answers are intentionally excluded.",
        "examples": examples,
    }


@app.post("/retrieve", response_model=RetrievalResponse, tags=["Inference"])
def retrieve(request: QueryRequest) -> RetrievalResponse:
    try:
        return get_service().retrieve(request)
    except (urllib.error.URLError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=f"Ollama embedding service unavailable: {error}") from error


@app.post(
    "/model-risk-evidence/query",
    response_model=AnswerResponse,
    tags=["Model-Risk Evidence"],
    summary="Query model-risk evidence",
    description=(
        "Retrieves the most relevant model-risk records and returns a grounded Qwen response "
        "with citations, abstention status, ranked evidence, and latency measurements."
    ),
)
def query_model_risk_evidence(request: QueryRequest) -> AnswerResponse:
    try:
        return get_service().answer(request)
    except (urllib.error.URLError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=f"Ollama model service unavailable: {error}") from error
