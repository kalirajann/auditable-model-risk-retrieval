"""Render the Week 6 technical report from the recorded evaluation."""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/week6"
OUT = ROOT / "deliverables/MSAI699_Week6_Model_Testing_and_Debugging_Report_Kalirajan_Natarajan.pdf"
TITLE = "Week 6 Model Testing and Debugging Report"
PROJECT = "Auditable Long-Memory Retrieval for Bank Model Risk Management"


def build_report():
    summary = json.loads((RESULTS / "retrieval_summary.json").read_text())
    reader = json.loads((RESULTS / "reader_cases.json").read_text())
    notebook = json.loads((RESULTS / "Week6_Test_Evidence_Executed.ipynb").read_text())
    cases = reader["cases"]
    assert len(cases) == reader["planned_sample"]
    a, b = (summary["overall"][arm] for arm in ("A", "B"))
    abstention_hits = sum(row["abstained"] == row["should_abstain"] for row in cases)
    unanswerable = [row for row in cases if row["should_abstain"]]
    abstentions = sum(row["abstained"] for row in unanswerable)
    answered = [row for row in cases if not row["abstained"]]
    supported_ids = sum(set(row["citations"]) <= set(row["retrieved_document_ids"]) for row in answered)
    answerable = [row for row in cases if not row["should_abstain"]]
    full_citations = sum(set(row["gold_document_ids"]) <= set(row["citations"]) for row in answerable)

    font_path = Path("/System/Library/Fonts/Supplemental")
    normal, bold, mono = "Helvetica", "Helvetica-Bold", "Courier"
    if (font_path / "Arial.ttf").exists():
        pdfmetrics.registerFont(TTFont("Arial", font_path / "Arial.ttf"))
        pdfmetrics.registerFont(TTFont("ArialBold", font_path / "Arial Bold.ttf"))
        pdfmetrics.registerFont(TTFont("ArialItalic", font_path / "Arial Italic.ttf"))
        pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="ArialBold", italic="ArialItalic")
        normal, bold = "Arial", "ArialBold"
    if (font_path / "Courier New.ttf").exists():
        pdfmetrics.registerFont(TTFont("CourierNew", font_path / "Courier New.ttf"))
        mono = "CourierNew"

    body = ParagraphStyle("APA Body", fontName=normal, fontSize=11, leading=22,
                          firstLineIndent=36, allowWidows=0, allowOrphans=0)
    plain = ParagraphStyle("APA Body No Indent", parent=body, firstLineIndent=0)
    heading = ParagraphStyle("Level 2", parent=plain, fontName=bold, spaceBefore=3, keepWithNext=True)
    section = ParagraphStyle("Level 1", parent=heading, alignment=1)
    title = ParagraphStyle("Title", parent=section, fontSize=12, leading=24, spaceBefore=0)
    center = ParagraphStyle("Center", parent=plain, alignment=1)
    note = ParagraphStyle("Note", parent=plain, fontSize=10, leading=13)
    reference = ParagraphStyle("Reference", parent=plain, leftIndent=36, firstLineIndent=-36)
    terminal = ParagraphStyle("Notebook output", fontName=mono, fontSize=9, leading=14)
    story = []

    def para(value, style=body):
        story.append(Paragraph(value, style))

    def snapshot(number, label):
        cell = next(c for c in notebook["cells"] if c.get("execution_count") == number)
        output = "".join("".join(item["text"]) for item in cell["outputs"] if item["output_type"] == "stream")
        assert output.strip()
        para(label, heading)
        block = Table([[
            Paragraph(f"Out [{number}] &nbsp; | &nbsp; Week6_Test_Evidence_Executed.ipynb", note),
        ], [Preformatted(output.rstrip(), terminal, maxLineLength=79)]], colWidths=[456])
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#e9edf2")),
            ("BACKGROUND", (0, 1), (0, 1), colors.HexColor("#f5f7fa")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbc4ce")),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([block, Spacer(1, 12)])

    story.append(Spacer(1, 90))
    para(TITLE, title)
    para(PROJECT, title)
    story.append(Spacer(1, 64.8))
    for line in (
        "Kalirajan Natarajan",
        "University of the Cumberlands",
        "Submitted to the University of the Cumberlands",
        "in Partial Fulfillment of the Requirements of the Degree of",
        "Master of Science in Artificial Intelligence",
        "November 28, 2026",
    ):
        para(line, center)
    story.append(PageBreak())
    para(TITLE, section)
    para("Project and Testing Objective", heading)
    para("This capstone retrieves bank model governance records relevant to a question and date. "
         "Week 4 selected Nomic embeddings and an Optuna-tuned random forest ranker. Week 5 "
         "integrated them with a Qwen reader in FastAPI. Week 6 tests evidence scope and "
         "the reader's response to insufficient evidence.")
    para("Paired A/B Testing Methodology", heading)
    para(f"An A/B test compares two system versions. Both versions ranked the same {a['questions']:,} "
         f"held-out questions from {summary['scenarios']} synthetic scenarios in the Auditable Model "
         "Risk Evidence Benchmark (AMREB v2). A used Week 5's global search. B admitted only "
         "records for the requested model that took effect by the as-of date. Both used "
         "the same input, embedding, frozen ranker, and five-document limit. Evaluation "
         "questions were held out by scenario (Scikit-learn developers, n.d.). The shared corpus "
         "included records from those scenarios. Expected IDs were used only for scoring.")
    para("Key Terms and Scoring Rules", heading)
    para("<b>Retrieval</b> finds evidence documents. An <b>embedding</b> represents text as a vector "
         "for similarity search. The <b>ranker</b> orders candidates using a random forest, an "
         "ensemble of decision trees. The <b>reader</b> is the Qwen model that writes an answer "
         "from retrieved evidence. <b>Abstention</b> means declining to answer when evidence is insufficient.")
    para("<b>Recall@5</b> averages the fraction of expected documents found among the first five. "
         "<b>Complete evidence@5</b> counts questions with every expected document in those results. "
         "<b>Mean reciprocal rank (MRR@5)</b> averages 1 divided by the rank of the first expected "
         "document, using zero if none appears in the first five. These measures use answerable "
         "questions. Scope checks cover all 1,620 questions.")
    story.append(PageBreak())

    para("Retrieval Results and Error Analysis", section)
    para("<b>Table 1</b><br/><i>Paired Retrieval Results on the AMREB v2 Test Split</i>", note)
    rows = [
        ["Metric", "A (Week 5)", "B (Week 6)", "B minus A"],
        ["Mean Recall@5", f"{a['recall_at_5']:.2%}", f"{b['recall_at_5']:.2%}",
         f"{100 * (b['recall_at_5'] - a['recall_at_5']):.2f} pp"],
        ["MRR@5", f"{a['mrr_at_5']:.4f}", f"{b['mrr_at_5']:.4f}",
         f"{b['mrr_at_5'] - a['mrr_at_5']:.4f}"],
    ]
    for label, key in (
        ("Complete evidence@5", "complete_at_5"),
        ("Questions with cross-model records", "foreign_queries"),
        ("Questions with future-dated records", "future_queries"),
        ("Questions with superseded distractors", "superseded_distractor_queries"),
    ):
        rows.append([label, f"{a[key]:,}", f"{b[key]:,}", f"{b[key] - a[key]:,}"])
    table = Table(rows, colWidths=(236, 71, 71, 78))
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), normal),
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([table, Spacer(1, 13)])
    para("Note. Retrieval quality uses 1,296 answerable questions. The last three rows "
         "count questions with at least one flagged record out of all 1,620. "
         "The same question can appear in multiple rows. pp = percentage points.", note)
    para("The baseline returned records for a different model on 49.2% of questions and records "
         "taking effect after the requested date on 16.1%. Both rates fell to zero. Of the 261 "
         "future-date cases, 244 asked about changes over time. In RCD18-TEM-05, both versions ranked "
         "the correct historical charter first. Week 6 also removed its future replacement and "
         "records for model RCD11. Recall alone missed these errors.")
    para("A superseded document has been replaced but can still support historical comparisons. "
         "Both versions returned a benchmark-labeled superseded distractor on 337 questions, including "
         "247 about conflicting evidence. In RCD18-TEM-02, Week 6 ranked the current charter first "
         "and the retired one third. The reader still has to identify which document applies.")
    para("Ranking quality held across all four answerable categories. The synthetic records and "
         "repeated question patterns limit conclusions about bank-wide performance and fairness.")
    story.append(PageBreak())

    para("Reader Reliability and Regression Tests", section)
    para(f"The live Qwen check used {len(cases)} questions sampled with seed 699, one per model "
         f"family and question category. Abstention status matched the benchmark in {abstention_hits} "
         f"of {len(cases)} cases. The reader abstained on {abstentions} of {len(unanswerable)} "
         f"unanswerable questions. In {supported_ids} of {len(answered)} responses that gave an answer, "
         f"every citation ID came from the retrieved evidence. Full citation coverage reached "
         f"{full_citations} of {len(answerable)} answerable cases. These checks measure abstention "
         "and citation behavior. Full coverage means all benchmark-expected IDs appear in the "
         "answer's citation list. A separate review of the cited passages is needed to establish "
         "the correctness and completeness of each answer.")
    para("A regression test checks that a behavior stays correct after a code change. The "
         "application programming interface (API) skips generation when there are no eligible "
         "records. It abstains when Qwen "
         "returns malformed output, provides no citations, or cites a document outside the "
         "retrieved set. All 18 regression tests passed, including checks for historical retrieval, "
         "the empty-evidence path, and invalid reader responses. On CTF19-CON-17, the reader gave "
         "the correct threshold and cited both charters, but omitted the reason the new charter "
         "takes precedence. On MDP19-TEM-16, it returned “CLOSED” and cited the committee minutes "
         "while omitting the effective date and the remediation record.")
    para("Reproducibility and Next Validation Step", heading)
    para("The archive contains the data, frozen model files, dependency versions, run instructions, "
         "and test logs. Re-run both evaluations after a model or corpus change. Before use with "
         "real bank records, validate against an independent corpus and have reviewers confirm the "
         "record version, effective date, and supporting passage. Document residual risk, the risk "
         "that remains after safeguards are applied (Tabassi, 2023).")
    para("Week 6 improved evidence scope while preserving retrieval quality. Since the reader "
         "check covered Week 6 alone, it cannot establish a gain in answer accuracy.")
    story.append(PageBreak())
    para("References", section)
    para("Scikit-learn developers. (n.d.). <i>Cross-validation: Evaluating estimator performance.</i> "
         '<link href="https://scikit-learn.org/stable/modules/cross_validation.html">'
         "https://scikit-learn.org/stable/modules/cross_validation.html</link>", reference)
    para("Tabassi, E. (2023). <i>Artificial intelligence risk management framework "
         "(AI RMF 1.0)</i> (NIST AI 100-1). National Institute of Standards and Technology. "
         '<link href="https://doi.org/10.6028/NIST.AI.100-1">https://doi.org/10.6028/NIST.AI.100-1</link>', reference)
    story.append(PageBreak())
    para("Appendix A", section)
    para("Executed Notebook Snapshots for the Retrieval A/B Run", section)
    para("The snapshots show output captured from the executed evidence notebook included in the ZIP. "
         "The notebook recomputes the comparison from the recorded document IDs, benchmark labels, "
         "and corpus metadata. It also displays saved reader and regression results.")
    snapshot(1, "A1. Recomputed comparison from all paired cases")
    snapshot(2, "A2. Historical charter case")
    para("The first relevant document remained at rank one. Week 6 also removed the replacement "
         "that was not yet effective and both records belonging to a different model. The three "
         "returned records reflect the number eligible on that date.")
    story.append(PageBreak())
    para("Appendix B", section)
    para("Executed Notebook Snapshots for Reader and Regression Checks", section)
    snapshot(3, "B1. Live reader results from the saved run")
    para("Both citation gaps were for temporal issue-status questions. In each, the reader gave the "
         "correct status but missed the remediation record expected by the benchmark.")
    snapshot(4, "B2. Selected regression results and full-suite outcome")
    para("The full test log is included in the ZIP. To reproduce the model runs, use "
         f"<font name='{mono}'>run_week6_evaluation.py</font> with and without "
         f"<font name='{mono}'>--reader</font>. To reproduce the snapshots without loading the "
         "models, open the executed notebook from the archive root and rerun its cells.")

    def page_number(canvas, document):
        canvas.setFont(normal, 11)
        canvas.drawRightString(540, 752.4, str(document.page))

    OUT.parent.mkdir(exist_ok=True)
    document = SimpleDocTemplate(str(OUT), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                                 topMargin=72, bottomMargin=72, title=TITLE, author="Kalirajan Natarajan")
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)


if __name__ == "__main__":
    build_report()
