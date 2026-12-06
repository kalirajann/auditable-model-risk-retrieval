# Final capstone source and evidence

**Auditable Long-Memory Retrieval for Bank Model Risk Management**  
Kalirajan Natarajan · University of the Cumberlands · MSAI-699

| Stage | Entry point | Recorded evidence |
| --- | --- | --- |
| Synthetic benchmark | `build_dataset.py`, `build_dataset_v2.py` | `data/`, `data_v2/` |
| Week 3 baseline | `run_baseline.py`, `src/baseline.py`, `src/local_pipeline.py` | Week 3 development summaries in `results/` |
| Week 4 tuning and SHAP | `run_week4_optimization.py` | Ranker, comparison table, Optuna trials, and SHAP summary in `results/week4/` |
| Week 5 API | `src/api.py`, `Dockerfile`, `docker-compose.yml` | Benchmarks and checks in `results/week5/`, Swagger screenshots in `screenshots/week5/` |
| Week 6 evaluation | `run_week6_evaluation.py`, `tests/` | Case-level results and the executed notebook in `results/week6/` |

## Run the API locally

Use Python 3.14. From the extracted archive root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-week6.txt
python -m unittest discover -s tests -v
```

Start Ollama in its own terminal or through the desktop app. With Ollama running:

```bash
ollama pull nomic-embed-text:latest
ollama pull qwen3.5:9b-q4_K_M
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [local Swagger](http://127.0.0.1:8000/docs). A development example:

```bash
curl -fsS http://127.0.0.1:8000/model-risk-evidence/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the current validation status and remaining limitation?","model_id":"CTF15","category":"direct_retrieval","as_of_date":"2026-10-15","top_k":5}'
```

The Docker alternative is documented in `deployment/README.md`. The provided Compose file is for a trusted local development machine with synthetic data. Model weights are downloaded separately.

## Reproduce the experiments

```bash
python run_baseline.py --retriever tfidf --split development --top-k 5
python run_baseline.py --retriever ollama --split development --top-k 5
python run_week6_evaluation.py
python run_week6_evaluation.py --reader
```

Install `requirements.txt` alongside `requirements-week6.txt` before rerunning Week 4 training. That stage fits and writes a new ranker, so rerun it in a separate copy to preserve the bundled frozen artifact:

```bash
python -m pip install -r requirements.txt -r requirements-week6.txt
python run_week4_optimization.py
```

The two Week 6 runs use the frozen asset included in the archive. The first executes the paired retrieval comparison and the second reruns the 30-case reader check. The executed evidence notebook can also reconstruct the displayed findings from the original saved runs without running Ollama. Run its cells with the extracted archive root as the working directory.
