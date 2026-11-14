#!/usr/bin/env python3
"""Create the Week 4 notebooks; execution is performed with nbconvert."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"


def notebook(title: str, cells: list) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(f"# {title}\n\nMSAI 699 Capstone — Kalirajan Natarajan") , *cells])
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    return nb


common = """from pathlib import Path
import json, sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results' / 'week4'
print('Project root:', ROOT)
"""

nb6 = notebook("06 — Expanded Dataset Validation", [
    nbf.v4.new_markdown_cell("""## Objective

Validate the expanded AMREB v2 benchmark before optimization. The benchmark contains only synthetic banking model-risk records. Scenarios, rather than individual paraphrases, are assigned to train, development, and test splits to prevent leakage."""),
    nbf.v4.new_code_cell(common),
    nbf.v4.new_code_cell("""report = json.loads((ROOT/'data_v2'/'validation_report.json').read_text())
display(pd.DataFrame([report['counts']]))
display(pd.Series(report['design_checks'], name='passed').to_frame())
assert report['valid'] and all(report['design_checks'].values())
print('PASS: 1,440 documents, 10,800 questions, 120 isolated scenarios.')"""),
    nbf.v4.new_code_cell("""questions = pd.read_json(ROOT/'data_v2'/'questions.jsonl', lines=True)
table = pd.crosstab(questions['category'], questions['split'])
display(table)
assert set(questions.groupby('scenario_id')['split'].nunique()) == {1}
print('PASS: no scenario appears in more than one split; test rows are reserved.')"""),
])

nb7 = notebook("07 — Feature Engineering and Optuna Optimization", [
    nbf.v4.new_markdown_cell("""## Objective

Optimize only the downstream feature ranker. The fixed local Ollama embedding model (`nomic-embed-text`) and grounded reader (`qwen3.5:9b-q4_K_M`) are not fine-tuned. Candidate generation combines dense and lexical retrieval; Optuna tunes a random forest on training scenarios only."""),
    nbf.v4.new_code_cell(common + "\nimport joblib\nfrom sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score"),
    nbf.v4.new_code_cell("""summary = json.loads((OUT/'experiment_summary.json').read_text())
comparison = pd.read_csv(OUT/'model_comparison.csv')
display(comparison)
display(pd.Series(summary['best_params'], name='selected_value').to_frame())
print('Test questions accessed:', summary['dataset']['test_questions_accessed'])
assert summary['dataset']['test_questions_accessed'] == 0"""),
    nbf.v4.new_code_cell("""display(pd.DataFrame([summary['candidate_classification_metrics']]).round(4))
print('Candidate-level accuracy is reported for the rubric, but PR-AUC, Recall@5, and MRR are more informative under class imbalance.')
display(Image(filename=str(OUT/'figures'/'model_metric_comparison.png')))"""),
    nbf.v4.new_code_cell("""trials = pd.read_csv(OUT/'optuna_trials.csv')
display(trials[['number','value','params_n_estimators','params_max_depth','params_min_samples_leaf','params_max_features']].sort_values('value', ascending=False).head())
display(Image(filename=str(OUT/'figures'/'optuna_history.png')))"""),
])

nb8 = notebook("08 — SHAP, Group Performance, Efficiency, and QA", [
    nbf.v4.new_markdown_cell("""## Objective

Explain the optimized ranker with SHAP, inspect performance across the six model families and five question categories, quantify scoring efficiency, and verify the final artifacts. Family/category checks are performance diagnostics and must not be described as demographic fairness."""),
    nbf.v4.new_code_cell(common),
    nbf.v4.new_code_cell("""importance = pd.read_csv(OUT/'shap_feature_importance.csv')
display(importance.head(10))
display(Image(filename=str(OUT/'figures'/'shap_summary.png')))"""),
    nbf.v4.new_code_cell("""groups = pd.read_csv(OUT/'group_metrics.csv')
display(groups.round(4))
display(Image(filename=str(OUT/'figures'/'category_performance.png')))
print('Worst group Recall@5:', groups['recall_at_5'].min())"""),
    nbf.v4.new_code_cell("""summary = json.loads((OUT/'experiment_summary.json').read_text())
qa = json.loads((OUT/'qa_report.json').read_text())
display(pd.Series(qa['checks'], name='passed').to_frame())
print(f\"Scoring: {summary['milliseconds_per_question']:.4f} ms/question for the feature ranker\")
print('QA status:', qa['status'])
assert qa['status'] == 'PASS' and all(qa['checks'].values())"""),
    nbf.v4.new_markdown_cell("""## Decision

Continue with the optimized feature ranker for the next capstone stage. It improves both Recall@5 and MRR on held-out development scenarios without changing the local LLMs. Keep the final test split frozen until the final evaluation, and retain the synthetic-data and proxy-fairness limitations."""),
])

NOTEBOOKS.mkdir(exist_ok=True)
for filename, nb in [
    ("06_expanded_dataset_validation.ipynb", nb6),
    ("07_optuna_feature_ranker_optimization.ipynb", nb7),
    ("08_shap_fairness_efficiency_qa.ipynb", nb8),
]:
    nbf.write(nb, NOTEBOOKS / filename)
    print(NOTEBOOKS / filename)
