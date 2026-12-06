"""Build the seven-page capstone report from frozen project evidence."""

import csv
import json
from pathlib import Path
import re
from textwrap import dedent

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables/MSAI699_Final_Technical_Report_Kalirajan_Natarajan.pdf"
PROJECT = "Auditable Long-Memory Retrieval for Bank Model Risk Management"
AUTHOR = "Kalirajan Natarajan"


def read_json(path):
    return json.loads((ROOT / path).read_text())


def build_report():
    experiment = read_json("results/week4/experiment_summary.json")
    with (ROOT / "results/week4/model_comparison.csv").open(newline="") as stream:
        dev = list(csv.DictReader(stream))
    test = read_json("results/week6/retrieval_summary.json")
    a, b = (test["overall"][arm] for arm in ("A", "B"))
    reader = read_json("results/week6/reader_cases.json")["cases"]
    correct = sum(row["abstained"] == row["should_abstain"] for row in reader)
    unanswerable = [row for row in reader if row["should_abstain"]]
    answerable = [row for row in reader if not row["should_abstain"]]
    covered = sum(set(row["gold_document_ids"]) <= set(row["citations"]) for row in answerable)
    log = (ROOT / "results/week6/unit_tests.txt").read_text()
    assert log.rstrip().endswith("OK")
    tests = int(re.search(r"^Ran (\d+) tests", log, re.M).group(1))
    benchmark = read_json("results/week5/api_benchmark.json")
    perf, reader_perf = (benchmark[key] for key in ("retrieval", "grounded_reader"))

    fonts = Path("/System/Library/Fonts/Supplemental")
    for name, filename in (
        ("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"),
        ("Arial-BoldItalic", "Arial Bold Italic.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, fonts / filename))
    pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                                  italic="Arial-Italic", boldItalic="Arial-BoldItalic")
    body = ParagraphStyle("Technical body", fontName="Arial", fontSize=11, leading=18,
                          firstLineIndent=36, allowWidows=0, allowOrphans=0)
    plain = ParagraphStyle("No indent", parent=body, firstLineIndent=0)
    major = ParagraphStyle("Level one", parent=plain, fontName="Arial-Bold",
                           alignment=1, keepWithNext=True)
    minor = ParagraphStyle("Level two", parent=major, alignment=0)
    title = ParagraphStyle("Cover title", parent=major, fontSize=12, leading=24)
    center = ParagraphStyle("Cover details", parent=plain, alignment=1, leading=22)
    small = ParagraphStyle("Caption", parent=plain, fontSize=10, leading=14)
    cite = ParagraphStyle("Reference", parent=plain, leading=22, leftIndent=36, firstLineIndent=-36)
    pdfmetrics.registerFont(TTFont("CourierNew", fonts / "Courier New.ttf"))
    code = ParagraphStyle("Code", fontName="CourierNew", fontSize=9.5, leading=13)
    story = []

    def p(value, style=body):
        story.append(Paragraph(value, style))

    def new_page():
        story.append(PageBreak())

    def listing(label, source):
        p(label, small)
        block = Table([[Preformatted(source, code)]], colWidths=[456], hAlign="LEFT")
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#f2f4f6")),
            ("TOPPADDING", (0, 0), (0, 0), 5),
            ("BOTTOMPADDING", (0, 0), (0, 0), 5),
        ]))
        story.extend([block, Spacer(1, 4)])

    def table(rows, widths):
        grid = Table(rows, colWidths=widths, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Arial-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Arial"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
        ]))
        story.append(grid)
        story.append(Spacer(1, 4))

    def linked(url, label=None):
        return f'<link href="{url}">{label or url}</link>'

    story.append(Spacer(1, 90))
    p("Final Technical Report", title)
    p(PROJECT, title)
    story.append(Spacer(1, 64.8))
    for line in (
        AUTHOR, "University of the Cumberlands",
        "Submitted to the University of the Cumberlands",
        "in Partial Fulfillment of the Requirements of the Degree of",
        "Master of Science in Artificial Intelligence", "December 2, 2026",
    ):
        p(line, center)

    new_page()
    p("Introduction", major)
    p("A bank model-risk reviewer often needs to establish which charter, validation report, "
      "monitoring record, or committee decision applied on a specific date. A search can surface "
      "a convincing record from a different model or a newer document that was not yet effective. "
      "Either mistake can send a reviewer to the wrong evidence even when some relevant records appear.")
    p("This capstone asks whether a local evidence assistant can retrieve the applicable documents "
      "for a named model and date, then produce an answer with traceable citations. "
      "Retrieval-augmented generation uses an external document collection to supply context at "
      "answer time (Lewis et al., 2020). Here, the collection serves as the system's long-term "
      "memory. The intended users are model-risk reviewers and auditors. The prototype supports "
      "governance review of models and has no role in consumer lending decisions.")
    p("Data and Benchmark Design", minor)
    n = experiment["dataset"]
    p(f"The Auditable Model Risk Evidence Benchmark (AMREB v2) contains {n['documents']:,} synthetic "
      f"records and {n['questions']:,} questions stored as JSON Lines, with one JSON object per line. "
      "Document metadata includes model ID, effective date, version, and status. Each question "
      "specifies expected document IDs or that the evidence is insufficient. Cases cover direct "
      "lookup, synthesis across records, changes over time, conflicting records, and abstention.")
    p(f"The training, development, and test sets contain {n['train_questions']:,}, "
      f"{n['development_questions']:,}, and {a['questions']:,} questions, respectively. Grouping "
      "questions by model scenario kept each scenario's question variants together. The systems "
      "searched the same full corpus, including documents for test scenarios. The experiment "
      "therefore measures held-out questions within this synthetic collection.")
    p("Project Progression", minor)
    p("Weeks 1 and 2 scoped the research question and reviewed external memory and retrieval "
      "benchmarks. Week 3 ran TF-IDF and local Ollama baselines on an initial corpus of 72 records "
      "and 120 questions. Week 4 expanded AMREB to 120 scenarios and optimized the ranker. "
      "Week 5 added FastAPI, Swagger, and Docker. Week 6 evaluated the held-out questions and "
      "repaired evidence scoping and reader validation. The final code bundle includes the data "
      "builders, experiment runners, test evidence, and deployment files.")

    new_page()
    p("Methodology", major)
    p("1. Establish Retrieval Baselines", minor)
    p("TF-IDF provided a keyword baseline that weights terms by frequency and corpus rarity. "
      "<b>nomic-embed-text:latest</b> supplied the semantic baseline for matching paraphrases "
      "(Ollama, n.d.-a). The system encodes documents with the <i>search_document:</i> prefix "
      "and caches normalized vectors in <i>documents.npz</i>. At request time it prepends the "
      "model name to the question, embeds it with <i>search_query:</i>, and takes dot products "
      "against the document vectors. A separate TF-IDF index supplies lexical scores.")
    p("2. Rank Evidence Using Similarity and Governance Metadata", minor)
    p("Week 5 pooled the top 30 dense and top 20 lexical hits. A scikit-learn random forest "
      "scored 14 features, including both similarity scores, reciprocal ranks, model ID match, "
      "and effective-date and status signals. Optuna tested 12 settings (Akiba et al., 2019). "
      "The saved forest uses 180 trees, depth 16, minimum leaf size 4, and feature fraction 0.6. "
      "SHAP, a feature attribution method, ranked dense reciprocal rank and model-ID match highest "
      "(Lundberg &amp; Lee, 2017). The API loads the frozen forest and orders evidence by the "
      "predicted relevance score, with dense similarity breaking ties.")
    p("3. Generate a Grounded Answer and Test the Scope Rule", minor)
    p("The reader is <b>qwen3.5:9b-q4_K_M</b>, a quantized local model selected to generate "
      "structured answers on the project machine (Ollama, n.d.-b). Ollama receives the question, "
      "as-of date, and selected records, with JSON mode, temperature 0, seed 699, and a "
      "350-token generation limit. The prompt asks for answer, citations, and abstention. "
      "The embedder and reader stayed fixed. Optuna tuned the forest alone.")
    src = (ROOT / "src/api.py").read_text()
    scope = src.split("        if scoped:\n", 1)[1].split("        dense_ranks", 1)[0]
    listing("<b>Listing 1.</b> Week 6 candidate scope, excerpt from <i>src/api.py</i>",
            dedent(scope.replace("            # Retired records can still be needed for historical comparisons.\n", "")).rstrip())

    new_page()
    p("Results", major)
    p("Recall@5 is the mean share of required records in the first five results. Mean reciprocal "
      "rank (MRR) rewards finding the first required record earlier. Complete evidence means "
      "the system found every expected record within the first five.", small)
    p("<b>Table 1</b><br/><i>Development Set Comparison Across Retrieval Methods</i>", small)
    table([["Retriever", "Recall@5", "MRR"]] + [
        [row["system"], f"{float(row['Recall@5']):.2%}", f"{float(row['MRR']):.4f}"] for row in dev
    ], (264, 96, 96))
    p("Note. Retrieval scores cover 1,296 answerable development questions.", small)
    p("The tuned random forest increased Recall@5 by 4.60 percentage points over dense-only "
      "retrieval. The development results justified retaining the hybrid ranker for the API.")
    p("<b>Table 2</b><br/><i>Paired Retrieval Results on the Held-Out Test Set</i>", small)
    rows = [
        ["Metric", "A: Global", "B: Scoped", "Change"],
        ["Mean Recall@5", f"{a['recall_at_5']:.2%}", f"{b['recall_at_5']:.2%}", "0.00 pp"],
        ["MRR@5", f"{a['mrr_at_5']:.4f}", f"{b['mrr_at_5']:.4f}", "0.0000"],
    ]
    for label, key in (
        ("Questions with complete evidence", "complete_at_5"),
        ("Questions with other model records", "foreign_queries"),
        ("Questions with future-dated records", "future_queries"),
        ("Questions with superseded distractors", "superseded_distractor_queries"),
    ):
        rows.append([label, f"{a[key]:,}", f"{b[key]:,}", f"{b[key]-a[key]:,}"])
    table(rows, (228, 76, 76, 76))
    p("Note. Quality metrics use 1,296 answerable cases. The last three rows count questions "
      "with at least one flagged record across all 1,620 cases. pp = percentage points.", small)
    p("Variant B removed both kinds of out-of-scope evidence without losing any expected "
      "document. The baseline's 100% recall missed this defect because the correct record could "
      "appear alongside several irrelevant ones.")
    p(f"The live reader check matched expected abstention decisions in {correct}/{len(reader)} cases, "
      f"including all {len(unanswerable)} unanswerable cases. It cited every benchmark-expected "
      f"record in {covered}/{len(answerable)} answerable cases. All {tests} regression tests passed. "
      "The reader check evaluated Variant B alone and did not estimate a change in answer accuracy.")

    new_page()
    p("Deployment and Final Output", major)
    p("The project chose local-first deployment for a reproducible classroom demonstration. "
      "FastAPI validates the request and exposes Swagger at <i>http://127.0.0.1:8000/docs</i> "
      "(FastAPI, n.d.). The Docker image includes the API, corpus, cached vectors, and forest. "
      "Compose runs the API and Ollama separately. The API uses <i>http://ollama:11434</i> within "
      "the Docker network. The named <i>ollama_models</i> volume keeps model downloads across restarts.")
    listing("<b>Listing 2.</b> Local container startup from the source bundle",
            "docker compose up -d ollama\n"
            "docker compose exec ollama ollama pull nomic-embed-text:latest\n"
            "docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M\n"
            "docker compose up -d --build api\n"
            "curl -fsS http://127.0.0.1:8000/health")
    p("<b>Figure 1</b><br/><i>Local Model-Risk Evidence API Response</i>", small)
    shot = Image(str(ROOT / "screenshots/week5/swagger_model_risk_query_response.png"),
                 width=119, height=119 * 785 / 452)
    explanation = Paragraph(
        "<b>Input.</b> POST /model-risk-evidence/query takes a question, model ID, as-of date, "
        "category, and top-k limit. The default top-k is five.<br/><br/>"
        "<b>Output.</b> An answer, citation IDs, ranked evidence, an abstention flag, "
        "and latency fields. The HTTP 200 example cited two CTF15 records and reported "
        "0.713 precision at the review-capacity cutoff.<br/><br/>"
        "<b>Review.</b> The response gives the reviewer document IDs to open and verify.",
        ParagraphStyle("Figure explanation", parent=plain, leading=19),
    )
    figure = Table([[shot, explanation]], colWidths=(137, 319), hAlign="LEFT")
    figure.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LEFTPADDING", (0, 0), (0, 0), 0)]))
    story.append(figure)
    p("Note. Screenshot from the Week 5 local Swagger demonstration.", small)
    p(f"With models already loaded, {perf['requests']} retrieval requests averaged "
      f"{perf['mean_seconds']:.2f} seconds. The {reader_perf['requests']} requests that also "
      f"generated answers averaged {reader_perf['mean_seconds']:.2f} seconds. These small local "
      "runs followed a successful image build and container retrieval check. Azure remained "
      "a proposed deployment option.")
    p("Reproducibility: " + linked("https://github.com/kalirajann/auditable-model-risk-retrieval",
                                    "project repository (through Week 5)") +
      " and Week 6 code and test evidence archive.", small)

    new_page()
    p("Discussion", major)
    p("Version and date confusion was the most important retrieval failure. The global baseline "
      "found the correct historical charter for RCD18-TEM-05 but also returned its future replacement "
      "and another model's records. A hard scope rule removed those candidates. It retained older "
      "records needed for legitimate historical review, which means the reader still has to identify "
      "which record applies to each claim.")
    p("The paired A/B evaluation used the same 1,620 questions, embeddings, and trained ranker. "
      "Variant A replayed global candidates. Variant B ranked records with a matching model ID "
      "and an effective date at or before the request date. The deployed path also checks that "
      "the reader returns a valid answer with citations drawn from the evidence supplied. "
      "If there are no eligible records, it skips generation.")
    p("Answer completeness remains a separate challenge. For MDP19-TEM-16, Qwen answered "
      "“CLOSED” and cited a committee record, but omitted the effective date and the expected "
      "remediation record. Citation validation verifies that a cited ID was retrieved. A reviewer "
      "still has to check that the document supports the claim and that the answer addresses "
      "every part of the question.")
    p("Future Work", major)
    p("The next evaluation should use an independent, access-approved corpus with reviewer-labeled "
      "claims. It should measure correct versions and dates, completeness, citation support, "
      "and abstention by question type. The current synthetic data share question templates, "
      "and the 30-case reader sample provides limited coverage.")
    p("The Week 5 cloud design proposed Azure API Management for authentication and quotas, "
      "private compute for FastAPI and Ollama, Key Vault for secrets, and Azure Monitor for "
      "telemetry (Microsoft, n.d.). A pilot would require document-level authorization and "
      "cold-start and concurrency tests. Assign owners for remaining risks (Tabassi, 2023).")
    p("Conclusion", major)
    p("The capstone delivered a local, reproducible evidence-review prototype. On this benchmark, "
      "explicit model and date rules improved the evidence shown to reviewers while preserving "
      "retrieval quality. Validation of generated claims is the next requirement for a pilot.")

    new_page()
    p("References", major)
    refs = [
        ("Akiba, T., Sano, S., Yanase, T., Ohta, T., &amp; Koyama, M. (2019). <i>Optuna: A "
         "next-generation hyperparameter optimization framework</i> [Preprint]. arXiv. ",
         "https://arxiv.org/abs/1907.10902"),
        ("FastAPI. (n.d.). <i>Features.</i> ", "https://fastapi.tiangolo.com/features/"),
        ("Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., "
         "Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., &amp; Kiela, D. (2020). "
         "<i>Retrieval-augmented generation for knowledge-intensive NLP tasks</i> [Preprint]. arXiv. ",
         "https://arxiv.org/abs/2005.11401"),
        ("Lundberg, S. M., &amp; Lee, S.-I. (2017). A unified approach to interpreting model "
         "predictions. <i>Advances in Neural Information Processing Systems, 30.</i> ",
         "https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html"),
        ("Microsoft. (n.d.). <i>What is Azure API Management?</i> Microsoft Learn. ",
         "https://learn.microsoft.com/en-us/azure/api-management/api-management-key-concepts"),
        ("Ollama. (n.d.-a). <i>nomic-embed-text</i> [Model library entry]. ",
         "https://ollama.com/library/nomic-embed-text"),
        ("Ollama. (n.d.-b). <i>qwen3.5:9b-q4_K_M</i> [Model library entry]. ",
         "https://ollama.com/library/qwen3.5:9b-q4_K_M"),
        ("Tabassi, E. (2023). <i>Artificial intelligence risk management framework (AI RMF 1.0)</i> "
         "(NIST AI 100-1). National Institute of Standards and Technology. ",
         "https://doi.org/10.6028/NIST.AI.100-1"),
    ]
    for entry, url in refs:
        p(entry + linked(url), cite)

    def page_number(canvas, doc):
        canvas.setFont("Arial", 11)
        canvas.drawRightString(540, 752.4, str(doc.page))

    OUT.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                            topMargin=72, bottomMargin=72, title=PROJECT, author=AUTHOR)
    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)


if __name__ == "__main__":
    build_report()
