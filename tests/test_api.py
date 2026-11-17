"""Automated checks for the Week 5 FastAPI deployment prototype."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._context = TestClient(app)
        cls.client = cls._context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._context.__exit__(None, None, None)

    def test_openapi_exposes_project_aligned_routes(self) -> None:
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        paths = response.json()["paths"]
        self.assertIn("/model-risk-evidence/query", paths)
        self.assertIn("/model-risk-evidence/catalog", paths)
        self.assertIn("/model-risk-evidence/examples", paths)
        self.assertNotIn("/answer", paths)

    def test_catalog_reports_verified_dataset_counts(self) -> None:
        response = self.client.get("/model-risk-evidence/catalog")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["documents"], 1440)
        self.assertEqual(payload["questions"], 10800)
        self.assertEqual(payload["question_splits"], {"train": 7560, "development": 1620, "test": 1620})
        self.assertIn("Reserved", payload["test_policy"])

    def test_examples_are_development_only_and_cover_all_categories(self) -> None:
        response = self.client.get("/model-risk-evidence/examples")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["split"], "development")
        self.assertEqual(len(payload["examples"]), 5)
        self.assertEqual(
            {row["category"] for row in payload["examples"]},
            {
                "direct_retrieval",
                "cross_document_synthesis",
                "temporal_update",
                "conflicting_evidence",
                "unanswerable_abstention",
            },
        )

    @patch("src.api.ollama_status", return_value=(True, ["nomic-embed-text:latest", "qwen3.5:9b-q4_K_M"], None))
    def test_health_reports_required_models(self, _mock_status) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_unknown_model_id_fails_before_inference(self) -> None:
        response = self.client.post(
            "/retrieve",
            json={
                "question": "Who owns this model?",
                "model_id": "NOT-A-MODEL",
                "category": "direct_retrieval",
                "as_of_date": "2026-09-15",
                "top_k": 5,
            },
        )
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
