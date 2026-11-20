# MSAI 699 Week 5 Complete Deployment Submission

This package contains the complete local and container-ready implementation for the Week 5
Deployment Strategy assignment. The project exposes the optimized AMREB v2 model-risk evidence
retrieval pipeline through FastAPI and Swagger.

## Included components

- `src/`: complete FastAPI, retrieval, and local Ollama pipeline source code
- `data_v2/`: synthetic runtime documents and questions
- `results/week4/`: trained ranker and cached document embeddings required at startup
- `tests/`: automated API regression tests
- `deployment/`: benchmark, figure-generation, and deployment documentation
- `results/week5/`: API benchmarks, QA report, and report figures
- `screenshots/week5/`: executed Swagger evidence
- `Dockerfile`, `docker-compose.yml`, and `.dockerignore`: reproducible containers
- `reports/`: final Week 5 PDF and editable DOCX

Ollama model weights are not included. They are large third-party runtime dependencies and are
downloaded using the commands below.

## Local execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-api.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:9b-q4_K_M
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for Swagger and
`http://127.0.0.1:8000/health` for the readiness check.

## Docker Compose execution

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M
docker compose up -d --build api
```

The API is then available at `http://127.0.0.1:8000/docs`. Stop the containers with
`docker compose down`.

## Testing

```bash
python -m unittest discover -s tests -p 'test_api.py' -v
python deployment/benchmark_api.py
```

The benchmark uses development examples. The reserved test answers are not served by the API.

## Deployment scope

This is a validated local deployment and a cloud-ready container package. The assignment asks
for API integration or preparation for cloud deployment; it does not require a paid public cloud
endpoint. The proposed production target is a private Azure deployment behind API Management.
