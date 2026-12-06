"""Render the final research manuscript and its evidence appendices."""

import csv
import json
from pathlib import Path
import re
from textwrap import dedent

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables/MSAI699_Final_Technical_Report_Kalirajan_Natarajan.pdf"
TITLE = "Auditable Long-Memory Retrieval for Bank Model Risk Management"
AUTHOR = "Kalirajan Natarajan"


def read(path):
    return json.loads((ROOT / path).read_text())


class ScreenshotExcerpt(Flowable):
    """Place a selected region of a stored screenshot without changing the file."""

    def __init__(self, path, width, start, end):
        super().__init__()
        self.path = path
        self.width = width
        self.scale = width / 452
        self.height = (end - start) * self.scale
        self.image_y = (end - 785) * self.scale

    def draw(self):
        self.canv.saveState()
        path = self.canv.beginPath()
        path.rect(0, 0, self.width, self.height)
        self.canv.clipPath(path, stroke=0)
        self.canv.drawImage(str(self.path), 0, self.image_y, self.width, 785 * self.scale)
        self.canv.restoreState()


def build():
    with (ROOT / "results/week4/model_comparison.csv").open(newline="") as stream:
        dev = list(csv.DictReader(stream))
    test = read("results/week6/retrieval_summary.json")
    a, b = (test["overall"][arm] for arm in "AB")
    reader = read("results/week6/reader_cases.json")["cases"]
    verdicts = sum(row["abstained"] == row["should_abstain"] for row in reader)
    covered = sum(not row["should_abstain"] and set(row["gold_document_ids"]) <= set(row["citations"])
                  for row in reader)
    test_log = (ROOT / "results/week6/unit_tests.txt").read_text()
    tests = int(re.search(r"^Ran (\d+) tests", test_log, re.M).group(1))
    assert test_log.rstrip().endswith("OK")

    font_dir = Path("/System/Library/Fonts/Supplemental")
    for name, filename in (
        ("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"),
        ("Arial-Italic", "Arial Italic.ttf"), ("Arial-BoldItalic", "Arial Bold Italic.ttf"),
        ("CourierNew", "Courier New.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, font_dir / filename))
    pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                                  italic="Arial-Italic", boldItalic="Arial-BoldItalic")
    body = ParagraphStyle("Body", fontName="Arial", fontSize=11, leading=22,
                          firstLineIndent=36, allowWidows=0, allowOrphans=0)
    plain = ParagraphStyle("Unindented", parent=body, firstLineIndent=0)
    centered = ParagraphStyle("Centered", parent=plain, alignment=1)
    h1 = ParagraphStyle("Level 1", parent=centered, fontName="Arial-Bold", keepWithNext=True)
    h2 = ParagraphStyle("Level 2", parent=plain, fontName="Arial-Bold", keepWithNext=True)
    h3 = ParagraphStyle("Level 3", parent=h2, fontName="Arial-BoldItalic")
    note = ParagraphStyle("Table and Figure Note", parent=plain, fontSize=10, leading=14)
    caption = ParagraphStyle("Caption", parent=plain, leading=17, keepWithNext=True)
    ref = ParagraphStyle("Reference", parent=plain, leftIndent=36, firstLineIndent=-36)
    mono = ParagraphStyle("Code", fontName="CourierNew", fontSize=9.5, leading=13)
    story = []

    def p(text, style=body):
        story.append(Paragraph(text, style))

    def page():
        story.append(PageBreak())

    def caption_for(label, title):
        p(f"<b>{label}</b><br/><i>{title}</i>", caption)

    def table(rows, widths):
        item = Table([[Paragraph(value, note) for value in row] for row in rows],
                     colWidths=widths, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f6")),
            ("LINEABOVE", (0, 0), (-1, 0), 0.65, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.65, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.extend([item, Spacer(1, 5)])

    def listing(label, value):
        p(label, caption)
        block = Table([[Preformatted(value, mono)]], colWidths=(456,), hAlign="LEFT")
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#f2f4f6")),
            ("TOPPADDING", (0, 0), (0, 0), 6),
            ("BOTTOMPADDING", (0, 0), (0, 0), 6),
        ]))
        story.extend([block, Spacer(1, 3)])

    def link(url, label=None):
        return f'<link href="{url}" color="#174b6b">{label or url}</link>'

    story.append(Spacer(1, 66))
    p(TITLE, h1)
    story.append(Spacer(1, 22))
    for line in (
        AUTHOR, "University of the Cumberlands", "MSAI 699: Capstone Course",
        "Dr. Gamini Bulumulle", "December 2, 2026",
    ):
        p(line, centered)

    page()
    p("Abstract", h1)
    p("Bank model-risk reviewers need to know which version of a governance record applied on "
      "a specific date and whether it supports an answer. This project developed a local "
      "retrieval-augmented generation system that returns an answer, ranked evidence, and "
      "document IDs for review. An initial synthetic benchmark established lexical and semantic "
      "search baselines. The expanded benchmark comprised 1,440 records and 10,800 questions. "
      "The system used Nomic Embed Text for semantic search, an Optuna-tuned random forest for "
      "reranking, and a quantized Qwen3.5 9B model for evidence-based answer generation. In "
      "development, the tuned system improved mean Recall@5 from 95.40% for dense search alone "
      "to 100%. A paired evaluation of 1,620 held-out questions showed that an explicit model "
      "and date filter reduced questions with other-model records from 797 to zero and "
      "questions with future-dated records from 261 to zero. Both variants recovered all expected evidence "
      "for 1,296 answerable cases. In a separate 30-case check, Qwen matched all expected "
      "abstention decisions and provided full benchmark citation coverage in 22 of 24 answerable "
      "cases. The prototype runs locally through FastAPI and Docker. The results support scoped "
      "retrieval for this benchmark and identify claim verification and independent data as "
      "the next priorities.", plain)
    p("<i>Keywords:</i> model risk management, retrieval-augmented generation, evidence retrieval, "
      "effective dates, citation validation")

    # Seven pages of research text follow. The references and appendices are separate.
    page()
    p(TITLE, h1)
    p("Problem and Purpose", h2)
    p("Consider a reviewer who asks which model charter applied on June 1. Search can return the "
      "right charter beside a newer replacement or a similarly named model's charter. Even if "
      "the right document appears first, a language model could use the wrong threshold or owner "
      "when writing the answer. A reviewer needs the model identifier, the date on which a "
      "record took effect, and a document ID that can be checked.")
    p("The project uses retrieval-augmented generation (RAG), which gives a language model "
      "documents to use at answer time (Lewis et al., 2020). Storing governance history outside "
      "the generation model allows the evidence collection to change without retraining its "
      "weights. The goal is a tool for reviewers and auditors to look up governance evidence "
      "about models, including independent validations, issue logs, and committee decisions.")
    p("Research Questions", h2)
    p("<b>RQ1.</b> Does reranking with semantic, lexical, and governance features improve "
      "retrieval over keyword or vector search alone?")
    p("<b>RQ2.</b> Can model and effective-date rules remove out-of-scope evidence while "
      "preserving the documents needed to answer?")
    p("<b>RQ3.</b> Can the local system return checkable citations and decline questions "
      "that the records cannot support?")
    p("The work progressed from constructing test cases to comparing retrieval methods, "
      "fitting the ranker, integrating answer generation, and testing the deployed workflow. "
      "Each stage produced an artifact, from a validated dataset to a runnable service and "
      "a held-out evaluation.")

    page()
    p("Methodology", h1)
    p("Benchmark Construction and Validation", h2)
    p("The first task was to make evidence selection measurable without using confidential bank "
      "records. The initial benchmark contained 72 documents and 120 questions. It was small "
      "enough to inspect manually, but only 60 questions were available for training. The "
      "expanded Auditable Model Risk Evidence Benchmark (AMREB v2) used 120 synthetic model "
      "scenarios and 1,440 records, producing 10,800 questions across six model families.")
    p("The dataset builder writes JSON Lines, a format with one JSON object per line. Each "
      "document carries an ID, model ID, type, effective date, authority, and status. Questions "
      "have an as-of date and either expected evidence IDs or a label indicating insufficient "
      "evidence. Cases cover direct lookup, cross-document synthesis, temporal updates, "
      "conflicting records, and unanswerable requests.")
    caption_for("Table 1", "Question Splits Used for Model Development and Evaluation")
    table([
        ["<b>Partition</b>", "<b>Questions</b>", "<b>Purpose</b>"],
        ["Training", "7,560", "Fit the ranker and select settings using an inner validation split."],
        ["Development", "1,620", "Compare retrieval methods on separate questions."],
        ["Test", "1,620", "Run the paired comparison after freezing the ranker."],
    ], (103, 77, 276))
    p("The builder checked unique IDs and scenario-level separation of questions. Keeping "
      "variants of a scenario together reduced leakage across question sets. The complete "
      "corpus remained searchable and was available when constructing candidates. Shared "
      "templates also recur across scenarios. The output was a benchmark for unseen "
      "questions within this corpus, with no claim of transfer to an independent bank corpus.")

    page()
    p("Baseline Retrieval and Reranking", h2)
    p("Term frequency-inverse document frequency (TF-IDF) was the lexical baseline because "
      "identifiers and specialized terms can be exact matches. It weights terms by frequency "
      "within a record and rarity across records. The semantic baseline was "
      "<b>nomic-embed-text:latest</b> (Ollama, n.d.-a). An embedding represents text as a "
      "numerical vector. Nomic was suitable because it runs locally and can match phrasing "
      "differences that keyword search can miss. The pilot yielded 95.83% and 100% mean "
      "Recall@5 for TF-IDF and Nomic, respectively, on 24 answerable development questions.")
    p("The expanded system encodes document text with the <i>search_document:</i> prefix "
      "and caches normalized vectors. It uses <i>search_query:</i> for questions, prepends "
      "the readable model name, and compares the vectors by dot product. It also computes "
      "TF-IDF scores. The initial candidate set merged the top 30 dense and top 20 lexical "
      "results. This combined complementary signals without fitting a classifier on every "
      "document-question pair.")
    p("A scikit-learn random forest combines predictions from multiple decision trees. It "
      "was selected to learn interactions among 14 explicit features, including similarity, "
      "model ID match, document type, status, and effective date. Optuna searched 12 settings "
      "on an inner validation split, weighting retrieval coverage in the objective "
      "(Akiba et al., 2019). The selected settings were 180 trees, maximum depth 16, "
      "minimum leaf size 4, and feature fraction 0.6 (Figure A1).")
    p("SHAP estimates how each input feature contributes to an individual prediction "
      "(Lundberg &amp; Lee, 2017). Dense reciprocal rank and model ID match had the largest "
      "average absolute contributions (Figure A2). The output was a frozen forest and cached "
      "document embeddings ready for the API. SHAP explains ranking scores.")

    page()
    p("Answer Generation and Local Deployment", h2)
    p("Qwen was the <i>answer generator</i>. The project selected "
      "<b>qwen3.5:9b-q4_K_M</b> because the 6.6 GB quantized artifact fit the local Ollama setup "
      "and could turn several retrieved records into a single structured response "
      "(Ollama, n.d.-b). This was a deployment choice. The project did not compare Qwen "
      "against other generators. Neither Qwen nor Nomic was fine-tuned.")
    p("The API sends the question, date, document IDs, and record content to Ollama. It "
      "requests JSON with an answer, citations, and an abstention flag. A temperature of "
      "zero, seed 699, and 350-token generation budget support repeatable testing. The "
      "updated API rejects malformed responses, missing citations, and citation IDs outside "
      "the supplied evidence. It skips generation when there are no eligible records.")
    p("FastAPI validates the model ID, question, date, and result limit, and serves "
      "interactive Swagger documentation (FastAPI, n.d.). The local deployment kept "
      "evidence and inference on the development machine. Docker packages the API and "
      "its data artifacts. Compose connects the API to an Ollama service over its "
      "container network and preserves downloaded weights in a named volume.")
    listing("<b>Local Container Commands</b>",
            "docker compose up -d ollama\n"
            "docker compose exec ollama ollama pull nomic-embed-text:latest\n"
            "docker compose exec ollama ollama pull qwen3.5:9b-q4_K_M\n"
            "docker compose up -d --build api\n"
            "curl -fsS http://127.0.0.1:8000/health")
    p("The deliverable is a response from <i>POST /model-risk-evidence/query</i> with "
      "answer text, citation IDs, ranked evidence, an abstention flag, and latency. Figures "
      "B1 and B2 show the endpoints and an example response. The "
      + link("https://github.com/kalirajann/auditable-model-risk-retrieval", "public repository")
      + " contains the prototype baseline. The companion source bundle includes the final tests.")

    page()
    p("Results", h1)
    p("Development Comparison", h2)
    p("Mean Recall@5 is the average share of a question's expected evidence among the first "
      "five results. Mean reciprocal rank (MRR) rewards placing the first relevant result "
      "higher. These measures evaluate document retrieval.")
    caption_for("Table 2", "Retrieval Comparison on the Development Set")
    table([["<b>Method</b>", "<b>Mean Recall@5</b>", "<b>MRR</b>"]] + [
        [name, f"{float(row['Recall@5']):.2%}", f"{float(row['MRR']):.4f}"]
        for name, row in zip(("TF-IDF keyword search", "Nomic dense search", "Hybrid with tuned forest"), dev, strict=True)
    ], (231, 122, 103))
    p("<i>Note.</i> Scores use 1,296 answerable questions from the expanded development set.", note)
    p("The hybrid system gained 4.60 percentage points in Recall@5 over dense search. "
      "The comparison supports keeping the full hybrid approach. It does not isolate how "
      "much of the gain came from candidate pooling, metadata, or tuning alone.")
    p("Debugging the Evidence Scope", h2)
    p("The global system could return the correct record and still include evidence from "
      "another model or from the future. In case RCD18-TEM-05, both variants placed the "
      "correct historical charter first. Only the scoped version removed the later charter "
      "and records for RCD11. We kept valid older records because they can establish what "
      "changed or help explain conflicting documents.")
    src = (ROOT / "src/api.py").read_text()
    scope = src.split("        if scoped:\n", 1)[1].split("        dense_ranks", 1)[0]
    scope = dedent(scope.replace("            # Retired records can still be needed for historical comparisons.\n", ""))
    listing("<b>Source Excerpt.</b> Candidate Filter in <i>src/api.py</i>", scope.rstrip())

    page()
    p("Held-Out Evaluation", h2)
    p("The paired comparison used the same 1,620 questions, embeddings, and frozen ranker "
      "for the global and scoped variants. Scope errors count questions with one or more "
      "out-of-scope documents. A question can count in both error rows in Table 3. "
      "Figure B3 shows the notebook output from the comparison.")
    caption_for("Table 3", "Global Versus Scoped Retrieval on Held-Out Questions")
    rows = [
        ["<b>Measure</b>", "<b>Global</b>", "<b>Scoped</b>"],
        ["Mean Recall@5", f"{a['recall_at_5']:.2%}", f"{b['recall_at_5']:.2%}"],
        ["Questions with all required records", f"{a['complete_at_5']:,}", f"{b['complete_at_5']:,}"],
        ["MRR@5", f"{a['mrr_at_5']:.4f}", f"{b['mrr_at_5']:.4f}"],
    ]
    for label, key in (
        ("Questions with other-model records", "foreign_queries"),
        ("Questions with future-dated records", "future_queries"),
        ("Questions with superseded distractors", "superseded_distractor_queries"),
    ):
        rows.append([label, f"{a[key]:,}", f"{b[key]:,}"])
    table(rows, (276, 90, 90))
    p("<i>Note.</i> Retrieval-quality measures use the 1,296 answerable cases. "
      "Evidence scope and distractor counts use all 1,620 cases.", note)
    p("The filter removed both types of scope error across the benchmark and retained every "
      "expected document. Historical distractors remained on 337 questions. Their continued "
      "presence means an answer can still cite an older record without explaining why a "
      "different version governs the request.")
    p("Answer Generation and Service Checks", h2)
    p(f"Qwen matched the expected abstention decision in {verdicts} of 30 cases, including "
      f"all six unanswerable cases. It cited every expected record in {covered} of 24 "
      f"answerable cases. All {tests} regression tests passed. In a separate local warm-model "
      "check, 20 retrieval requests averaged 0.11 seconds and three requests that generated "
      "answers averaged 4.56 seconds. This was a feasibility check rather than a capacity test.")

    page()
    p("Discussion", h1)
    p("The scoped system is the better choice for this prototype. It delivered the same "
      "retrieval quality while preventing the API from presenting another model's record or "
      "a record that took effect after the requested date. This result is useful for "
      "auditors because it makes the returned evidence easier to review. It establishes "
      "that the scope rules worked on the benchmark with no observed loss of required evidence.")
    p("Answer generation has a different failure mode. In MDP19-TEM-16, Qwen answered “CLOSED” "
      "and cited the committee minutes but omitted the effective date and remediation "
      "record. A matching citation ID shows that the source was retrieved. It does not "
      "establish that each claim follows from the source. The Qwen check covered only "
      "the final system, so it cannot show an improvement over the global variant. "
      "Synthetic templates and the small generator sample also limit generalization.")
    p("Future Work", h1)
    p("First, evaluate on an independent, access-approved corpus. Ask reviewers to "
      "label the exact passage, effective date, and complete set of claims for each answer. "
      "Then compare both variants end to end and measure whether an answer includes all "
      "required facts, correctly explains precedence, and abstains when it should.")
    p("Before an operational pilot, add document-level authorization, redacted audit logs, "
      "and monitoring for invalid citations. The proposed Azure design puts API Management "
      "in front of private compute, with Key Vault and Azure Monitor (Microsoft, n.d.). Benchmark cold starts "
      "and concurrent requests before sizing that deployment. Assign ownership for these "
      "checks and residual risks (Tabassi, 2023).")
    p("Conclusion", h1)
    p("The local prototype meets the evidence-scope objective on the benchmark. Keep the "
      "scoped design for the next evaluation and require claim-level review before use "
      "with bank records.")

    page()
    p("References", h1)
    refs = [
        ("Akiba, T., Sano, S., Yanase, T., Ohta, T., &amp; Koyama, M. (2019). "
         "<i>Optuna: A next-generation hyperparameter optimization framework</i> [Preprint]. arXiv. ",
         "https://arxiv.org/abs/1907.10902"),
        ("FastAPI. (n.d.). <i>Features.</i> ", "https://fastapi.tiangolo.com/features/"),
        ("Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., "
         "Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., &amp; Kiela, D. (2020). "
         "Retrieval-augmented generation for knowledge-intensive NLP tasks. "
         "<i>Advances in Neural Information Processing Systems, 33.</i> ",
         "https://proceedings.neurips.cc/paper/2020/hash/6b493230-Abstract.html"),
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
        p(entry + link(url), ref)

    page()
    p("Appendix A", h1)
    p("Optimization and Feature Attribution Evidence", h1)
    caption_for("Figure A1", "Optuna Objective Across the 12 Tuning Trials")
    plot_dir = ROOT / "screenshots/week4"
    story.append(Image(str(plot_dir / "optuna_history.png"), width=354, height=354 * 810 / 1440))
    p("<i>Note.</i> The dashed line marks the best objective. The score sums MRR, the "
      "rate of finding at least one expected record in the top five, and twice Recall@5.", note)
    caption_for("Figure A2", "SHAP Feature Contributions for the Trained Forest")
    story.append(Image(str(plot_dir / "shap_summary.png"), width=304, height=304 * 1116 / 1413))
    p("<i>Note.</i> The top rows show that dense retrieval position and model ID match "
      "were the most influential features on the sampled development candidates.", note)

    page()
    p("Appendix B", h1)
    p("Local Deployment and Recorded Evaluation Evidence", h1)
    swagger = ROOT / "screenshots/week5"
    left = [
        Paragraph("<b>Figure B1</b><br/><i>Swagger Endpoint Catalog</i>", caption),
        ScreenshotExcerpt(swagger / "swagger_api_overview.png", 215, 337, 785),
        Paragraph("<i>Note.</i> The lower section shows the health, model-info, and evidence routes.", note),
    ]
    right = [
        Paragraph("<b>Figure B2</b><br/><i>HTTP 200 Evidence Response</i>", caption),
        ScreenshotExcerpt(swagger / "swagger_model_risk_query_response.png", 215, 32, 534),
        Paragraph("<i>Note.</i> The CTF15 example returns an answer, two document IDs, "
                  "and a false abstention flag.", note),
    ]
    panels = Table([[left, right]], colWidths=(228, 228), hAlign="LEFT")
    panels.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LEFTPADDING", (0, 0), (0, 0), 0)]))
    story.append(panels)
    story.append(Spacer(1, 7))
    notebook = read("results/week6/Week6_Test_Evidence_Executed.ipynb")
    cells = {cell.get("execution_count"): cell for cell in notebook["cells"]
             if cell["cell_type"] == "code"}
    output = "".join("".join(item["text"]) for item in cells[1]["outputs"])
    output = output.replace("A: Week 5", "A: Global").replace("B: Week 6", "B: Scoped")
    listing("<b>Figure B3</b><br/><i>Output From the Executed Evidence Notebook</i>", output.rstrip())
    p("<i>Note.</i> The notebook recomputed the comparison from archived results. Column "
      "headings identify the global and scoped variants.", note)

    def number(canvas, doc):
        canvas.setFont("Arial", 11)
        canvas.drawRightString(540, 756, str(doc.page))

    document = SimpleDocTemplate(str(OUT), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                                 topMargin=72, bottomMargin=72, title=TITLE, author=AUTHOR)
    document.build(story, onFirstPage=number, onLaterPages=number)


if __name__ == "__main__":
    build()
