"""Automated checks for the Week 5 FastAPI deployment prototype."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.api import app, get_service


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

    def test_scoped_retrieval_keeps_history_and_excludes_future_and_other_models(self):
        pipeline = get_service()
        vectors = np.zeros((1, pipeline.document_embeddings.shape[1]))
        with patch.object(pipeline.ollama, "embed", return_value=vectors):
            response = self.client.post("/retrieve", json={
                "question": "Who was the model owner at this date?",
                "model_id": "RCD01", "as_of_date": "2025-01-15", "top_k": 10,
            })
        self.assertEqual(response.status_code, 200)
        ids = {row["document_id"] for row in response.json()["results"]}
        self.assertIn("RCD01-CHR-v1", ids)
        self.assertNotIn("RCD01-CHR-v2", ids)
        for doc_id in ids:
            self.assertEqual(pipeline.docs_by_id[doc_id]["model_id"], "RCD01")
            self.assertLessEqual(pipeline.docs_by_id[doc_id]["effective_date"], "2025-01-15")

    def test_no_eligible_evidence_skips_generation(self):
        pipeline = get_service()
        vectors = np.zeros((1, pipeline.document_embeddings.shape[1]))
        with patch.object(pipeline.ollama, "embed", return_value=vectors), patch(
            "src.api.grounded_reader_local"
        ) as reader:
            response = self.client.post("/model-risk-evidence/query", json={
                "question": "Who was the model owner at this date?",
                "model_id": "RCD01", "as_of_date": "1900-01-01",
            })
        reader.assert_not_called()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["abstained"])
        self.assertEqual(response.json()["evidence"], [])


if __name__ == "__main__":
    unittest.main()
