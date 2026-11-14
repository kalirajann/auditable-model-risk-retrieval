import json
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]


class Week4QualityTests(unittest.TestCase):
    def test_expanded_dataset_valid_and_isolated(self):
        report = json.loads((ROOT / "data_v2" / "validation_report.json").read_text())
        self.assertTrue(report["valid"])
        self.assertEqual(report["counts"]["documents"], 1440)
        self.assertEqual(report["counts"]["questions"], 10800)
        self.assertTrue(report["design_checks"]["scenario_split_isolation"])

    def test_test_set_remained_reserved(self):
        summary = json.loads((ROOT / "results" / "week4" / "experiment_summary.json").read_text())
        self.assertEqual(summary["dataset"]["test_questions_accessed"], 0)

    def test_optimization_improved_dense_development_baseline(self):
        summary = json.loads((ROOT / "results" / "week4" / "experiment_summary.json").read_text())
        dense = summary["baseline_metrics"]["dense"]
        tuned = summary["optimized_retrieval_metrics"]
        self.assertGreaterEqual(tuned["recall_at_5"], dense["recall_at_5"])
        self.assertGreaterEqual(tuned["mean_reciprocal_rank"], dense["mean_reciprocal_rank"])

    def test_qa_checks_pass(self):
        qa = json.loads((ROOT / "results" / "week4" / "qa_report.json").read_text())
        self.assertEqual(qa["status"], "PASS")
        self.assertTrue(all(qa["checks"].values()))

    def test_notebooks_executed_without_errors(self):
        for name in ("06_expanded_dataset_validation.ipynb", "07_optuna_feature_ranker_optimization.ipynb", "08_shap_fairness_efficiency_qa.ipynb"):
            notebook = nbformat.read(ROOT / "notebooks" / name, as_version=4)
            code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            self.assertTrue(code_cells)
            self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
            errors = [output for cell in code_cells for output in cell.get("outputs", []) if output.output_type == "error"]
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
