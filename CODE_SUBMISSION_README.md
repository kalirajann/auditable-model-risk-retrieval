# Code Repository Submission Guide

**Auditable Long-Memory Retrieval for Bank Model Risk Management**  
Kalirajan Natarajan · MSAI-699 Capstone Project

## Repository

Public GitHub repository: https://github.com/kalirajann/auditable-model-risk-retrieval

The repository contains reproducible source code, synthetic benchmark data, executed notebooks, saved experiment outputs, automated tests, and local deployment files for the capstone system. The implementation uses a feature-based retrieval/reranking pipeline with a local Ollama reader option and a FastAPI evidence endpoint.

## What is included

| Area | Location | Purpose |
|---|---|---|
| Dataset construction | `build_dataset.py`, `build_dataset_v2.py`, `data/`, `data_v2/` | Creates and validates the synthetic banking model-risk evidence benchmark, source registry, splits, and manifests. |
| Baseline and retrieval | `src/baseline.py`, `src/local_pipeline.py`, `run_baseline.py` | Implements lexical retrieval, optional local dense retrieval, and grounded evidence assembly. |
| Tuning and explainability | `run_week4_optimization.py`, `results/week4/` | Runs feature-ranker optimization, records trials, compares retrieval metrics, and stores SHAP explanations. |
| Executed notebooks | `notebooks/01_*` through `notebooks/08_*` | Documents validation, baseline comparison, ranker optimization, SHAP/fairness checks, and expanded-data quality checks. |
| API integration | `src/api.py`, `deployment/`, `Dockerfile`, `docker-compose.yml` | Exposes the model-risk evidence query through FastAPI, OpenAPI/Swagger, health, and model-information endpoints. |
| Testing and debugging | `tests/`, `run_week6_evaluation.py`, `results/week6/` | Provides unit tests, held-out paired evaluation, error cases, reader checks, and executed test evidence. |
| Documentation | `deliverables/` | Includes the final technical report and assignment-specific evidence packages. |

## Reproducibility

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-week6.txt
python -m unittest discover -s tests -v
```

For the local retrieval and answer-generation path, run Ollama separately:

```bash
ollama pull nomic-embed-text:latest
ollama pull qwen3.5:9b-q4_K_M
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Swagger is then available at `http://127.0.0.1:8000/docs`. The API accepts a model-risk question plus optional model identifier, evidence category, date, and top-k controls. It returns retrieved evidence, citations, a risk status, and a grounded answer when the local reader is enabled.

## Evidence of execution

The expanded benchmark contains 10,800 questions over 1,440 evidence documents, with a held-out paired set of 1,620 questions. Week 6 evaluation files record retrieval metrics, case-level failures, reader checks, and the unit-test transcript. The executed notebooks retain their output cells and provide the experiment trail from data validation through API and evaluation evidence.

## Scope and limitations

The benchmark is synthetic and is intended for reproducibility and method evaluation; it is not a credit-underwriting or production decision system. Model weights are downloaded separately by Ollama and are not committed to the repository. Any production deployment would require institution-approved data governance, access control, monitoring, bias testing, privacy review, and independent model validation.

## Submission contents

The accompanying ZIP archive contains the source tree and executed evidence in a portable layout. It excludes local workspace paths and credentials. The public repository is the authoritative version; the ZIP is a convenient offline copy for submission.
