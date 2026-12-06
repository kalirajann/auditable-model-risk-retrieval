"""Execute a notebook that reconstructs Week 6 results from recorded runs."""

from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6/Week6_Test_Evidence_Executed.ipynb"

notebook = nb.v4.new_notebook(cells=[
    nb.v4.new_markdown_cell(
        "# Week 6 test evidence\nThese executed cells reconstruct and validate the "
        "saved retrieval, live reader, and regression results. They do not rerun Ollama."
    ),
    nb.v4.new_code_cell("""import json
from pathlib import Path
from statistics import mean

root = Path.cwd()
out = root / "results/week6"
def records(path):
    return [json.loads(line) for line in (root / path).read_text().splitlines()]

docs = {d["document_id"]: d for d in records("data_v2/documents.jsonl")}
questions = {q["question_id"]: q for q in records("data_v2/questions.jsonl")
             if q["split"] == "test"}
cases = json.loads((out / "retrieval_cases.json").read_text())
assert len(cases) == len(questions) == len({r["question_id"] for r in cases})
print(f"Paired questions: {len(cases):,}")
print(f"{'Metric':30} {'A: Week 5':>11} {'B: Week 6':>11}")
scores = {}
for arm in ("A", "B"):
    recall, rr = [], []
    foreign = future = complete = 0
    for case in cases:
        q = questions[case["question_id"]]
        ids = case[arm]["ids"]
        gold = set(q["gold_document_ids"])
        ranks = [i for i, doc_id in enumerate(ids, 1) if doc_id in gold]
        foreign += any(docs[i]["model_id"] != q["model_id"] for i in ids)
        future += any(docs[i]["effective_date"] > q["as_of_date"] for i in ids)
        if gold:
            recall.append(len(ranks) / len(gold))
            complete += len(ranks) == len(gold)
            rr.append(1 / ranks[0] if ranks else 0)
    scores[arm] = (f"{mean(recall):.2%}", f"{complete:,}", f"{mean(rr):.4f}",
                   str(foreign), str(future))
for label, a, b in zip(("Recall@5", "Complete evidence@5", "MRR@5",
                        "Cross-model questions", "Future-dated questions"),
                       scores["A"], scores["B"]):
    print(f"{label:30} {a:>11} {b:>11}")"""),
    nb.v4.new_code_cell("""case = next(r for r in cases if r["question_id"] == "RCD18-TEM-05")
q = questions[case["question_id"]]
print(q["question_id"], "| requested as-of date:", q["as_of_date"])
print("Required document:", ", ".join(q["gold_document_ids"]))
for arm in ("A", "B"):
    print(arm, ", ".join(case[arm]["ids"]))"""),
    nb.v4.new_code_cell("""reader = json.loads((out / "reader_cases.json").read_text())["cases"]
answerable = [row for row in reader if not row["should_abstain"]]
unanswerable = [row for row in reader if row["should_abstain"]]
print("Reader cases:", len(reader))
print("Correct abstention decisions:",
      sum(row["abstained"] == row["should_abstain"] for row in reader))
print("Unanswerable cases correctly declined:", sum(row["abstained"] for row in unanswerable))
misses = [row for row in answerable
          if not set(row["gold_document_ids"]) <= set(row["citations"])]
print("Answerable cases with full citation coverage:", len(answerable) - len(misses))
for row in misses:
    print(row["question_id"], "| answer:", row["answer"])
    print("  Missing citation:", ", ".join(sorted(set(row["gold_document_ids"]) -
                                                   set(row["citations"]))))"""),
    nb.v4.new_code_cell("""test_log = (out / "unit_tests.txt").read_text().strip().splitlines()
test_names = ("test_scoped_retrieval", "test_no_eligible_evidence",
              "test_non_object_json", "test_rejects_malformed")
for line in test_log:
    if line.startswith(test_names):
        print(line.split(" (")[0], "|", line.rsplit(" ... ", 1)[-1])
print(next(line for line in test_log if line.startswith("Ran ")))
print(test_log[-1])
assert test_log[-1] == "OK" """),
])

if __name__ == "__main__":
    NotebookClient(notebook, kernel_name="python3", timeout=60,
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nb.write(notebook, OUT)
