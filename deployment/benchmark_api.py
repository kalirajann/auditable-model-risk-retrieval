#!/usr/bin/env python3
"""Reproducible localhost latency and concurrency benchmark for the Week 5 API."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def call_json(url: str, payload: dict | None = None) -> tuple[float, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.load(response)
    return time.perf_counter() - started, body


def summarize(values: list[float], wall_seconds: float) -> dict:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(round(0.95 * len(ordered) + 0.5)) - 1))
    return {
        "requests": len(values),
        "success_rate": 1.0,
        "mean_seconds": round(statistics.mean(values), 4),
        "median_seconds": round(statistics.median(values), 4),
        "p95_seconds": round(ordered[p95_index], 4),
        "min_seconds": round(min(values), 4),
        "max_seconds": round(max(values), 4),
        "wall_seconds": round(wall_seconds, 4),
        "throughput_requests_per_second": round(len(values) / wall_seconds, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--retrieval-requests", type=int, default=20)
    parser.add_argument("--reader-requests", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results/week5/api_benchmark.json"))
    args = parser.parse_args()

    _, sample_data = call_json(args.base_url + "/model-risk-evidence/examples")
    samples = [row["request_payload"] for row in sample_data["examples"]]
    retrieval_payloads = [samples[index % len(samples)] for index in range(args.retrieval_requests)]

    retrieval_started = time.perf_counter()
    retrieval_latencies: list[float] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(call_json, args.base_url + "/retrieve", payload) for payload in retrieval_payloads]
        for future in as_completed(futures):
            elapsed, response = future.result()
            if not response.get("results"):
                raise RuntimeError("Retrieval returned no evidence.")
            retrieval_latencies.append(elapsed)
    retrieval_wall = time.perf_counter() - retrieval_started

    reader_latencies = []
    reader_started = time.perf_counter()
    for index in range(args.reader_requests):
        elapsed, response = call_json(args.base_url + "/model-risk-evidence/query", samples[index % len(samples)])
        if "answer" not in response or "citations" not in response:
            raise RuntimeError("Reader response is missing required fields.")
        reader_latencies.append(elapsed)
    reader_wall = time.perf_counter() - reader_started

    result = {
        "run_type": "local_week5_deployment_benchmark",
        "base_url": args.base_url,
        "retrieval_concurrency": args.concurrency,
        "retrieval": summarize(retrieval_latencies, retrieval_wall),
        "grounded_reader": summarize(reader_latencies, reader_wall),
        "limitations": [
            "Local single-machine results are not Azure capacity estimates.",
            "The Ollama model was warm before measurement.",
            "Development examples were used; the reserved test split was not accessed.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
