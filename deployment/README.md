# Week 5 deployment prototype

The Week 5 implementation exposes the fixed AMREB v2 retrieval and grounded-reader pipeline through FastAPI. It is tested locally and packaged for a future Azure deployment. It does not claim that a paid Azure deployment has occurred.

## Local service

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull qwen3.5:9b-q4_K_M
./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Swagger is available at `http://127.0.0.1:8000/docs`.

## Automated checks

```bash
./.venv/bin/python -m unittest discover -s tests -p 'test_api.py' -v
./.venv/bin/python deployment/benchmark_api.py
```

## Container build

The API container expects an Ollama service reachable through `OLLAMA_BASE_URL`.

```bash
docker build -t amreb-api:week5 .
docker run --rm -p 8000:8000 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  amreb-api:week5
```

## Selected cloud approach

The proposed production target is a private Azure deployment. Azure API Management provides authentication, TLS termination, request quotas, and policy enforcement. FastAPI and Ollama run in a private virtual network on compute sized from measured CPU, memory, latency, and throughput. Azure Key Vault stores secrets; Azure Monitor and Application Insights collect operational telemetry. The synthetic corpus and model artifacts are encrypted at rest. Real banking documents would additionally require document-level access control before retrieval.

The local prototype supplies API and container evidence. Cloud provisioning is intentionally deferred to avoid an unsupported claim and unapproved GPU cost.
