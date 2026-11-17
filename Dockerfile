FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL=http://ollama:11434 \
    EMBEDDING_MODEL=nomic-embed-text:latest \
    READER_MODEL=qwen3.5:9b-q4_K_M

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY data_v2/documents.jsonl data_v2/questions.jsonl ./data_v2/
COPY results/week4/cache/documents.npz ./results/week4/cache/documents.npz
COPY results/week4/optimized_ranker.joblib ./results/week4/optimized_ranker.joblib

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
