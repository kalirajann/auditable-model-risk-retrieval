# Week 6 Model Testing and Debugging

This package continues *Auditable Long-Memory Retrieval for Bank Model Risk Management*. It includes the updated FastAPI application, retrieval and reader checks, paired evaluation code, synthetic benchmark data, and the frozen Week 4 ranker and document embeddings. Ollama model weights are downloaded separately.

## Reproduce the results

From the extracted directory, with Python 3.14 and Ollama installed:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-week6.txt
ollama pull nomic-embed-text:latest
ollama pull qwen3.5:9b-q4_K_M
python -m unittest discover -s tests -v
python run_week6_evaluation.py
python run_week6_evaluation.py --reader
```

Start Ollama before running the evaluations. The first command for evaluation scores both retrieval arms on the same 1,620 held-out questions. It writes aggregate and question-level results to `results/week6/`. The second records a seeded live Qwen sample with one question per model family and category. Compare regenerated quality counts to the supplied results. Latency will vary with hardware and load. Keep the supplied ranker and corpus paired with the shipped document embeddings. The recorded Ollama model IDs are `0a109f422b47` (Nomic) and `56671c2ab938` (Qwen). Check `ollama list` before comparing runs.

The revised report shows four executed notebook outputs. View `results/week6/Week6_Test_Evidence_Executed.ipynb` directly, or regenerate it from the saved artifacts by installing `nbclient` and `ipykernel` and running `python create_week6_evidence_notebook.py` from the package root. This notebook does not require running Ollama.

To run the local API with Swagger:

```sh
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. The supplied Docker files also support the Week 5 local Compose workflow. An example run using Docker-only Ollama and API services:

```sh
docker compose up -d ollama
docker compose exec ollama ollama pull nomic-embed-text:latest
docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M
docker compose up -d --build api
```

Run either local setup at a time to avoid port conflicts. Use only the synthetic benchmark in this prototype. The ranking evidence scope depends on the requested model and date. Review cited passages before relying on generated claims, as a matching citation ID does not verify the claim itself.
