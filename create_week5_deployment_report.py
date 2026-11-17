#!/usr/bin/env python3
"""Create the APA-style Week 5 deployment strategy report."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables"
DOCX = OUT / "MSAI699_Week5_Deployment_Strategy_Report_Kalirajan_Natarajan.docx"
ARCH = ROOT / "results" / "week5" / "figures" / "azure_deployment_architecture.png"
SWAGGER = ROOT / "results" / "week5" / "figures" / "swagger_query_evidence_crop.png"
REPO_URL = "https://github.com/kalirajann/auditable-model-risk-retrieval"


def set_font(run, name: str = "Arial", size: float = 11, bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar"); fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText"); instr_text.set(qn("xml:space"), "preserve"); instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar"); fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])
    set_font(run, size=11)


def add_hyperlink(paragraph, text: str, url: str) -> None:
    relationship = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink"); hyperlink.set(qn("r:id"), relationship)
    new_run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color"); color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single")
    size = OxmlElement("w:sz"); size.set(qn("w:val"), "22")
    properties.extend([color, underline, size]); new_run.append(properties)
    text_node = OxmlElement("w:t"); text_node.text = text; new_run.append(text_node)
    hyperlink.append(new_run); paragraph._p.append(hyperlink)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd"); tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 110, start: int = 110, bottom: int = 110, end: int = 110) -> None:
    tc = cell._tc; tc_pr = tc.get_or_add_tcPr(); tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar"); tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}"); tc_mar.append(node)
        node.set(qn("w:w"), str(value)); node.set(qn("w:type"), "dxa")


def add_body(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Inches(0.5)
    paragraph.paragraph_format.line_spacing = 2
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text); set_font(run)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.paragraph_format.space_before = Pt(6 if level == 1 else 3)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text); set_font(run, size=11, bold=True)


def add_caption(doc: Document, number: int, title: str) -> None:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
    r1 = p.add_run(f"Figure {number}\n"); set_font(r1, size=10, bold=True)
    r2 = p.add_run(title); set_font(r2, size=10, italic=True)


def page_break(doc: Document) -> None:
    doc.add_page_break()


def create() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5); section.page_height = Inches(11)
    section.top_margin = Inches(1); section.bottom_margin = Inches(1)
    section.left_margin = Inches(1); section.right_margin = Inches(1)
    section.header_distance = Inches(0.5)
    add_page_number(section.header.paragraphs[0])

    styles = doc.styles
    for style_name in ("Normal", "Title", "Heading 1", "Heading 2"):
        style = styles[style_name]
        style.font.name = "Arial"; style._element.rPr.rFonts.set(qn("w:ascii"), "Arial"); style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style.font.color.rgb = RGBColor(0, 0, 0)
    styles["Normal"].font.size = Pt(11)

    # Title page
    for _ in range(5):
        doc.add_paragraph()
    title = doc.add_paragraph(); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Deployment Strategy for Auditable Model Risk Evidence Retrieval"); set_font(r, size=15, bold=True)
    for text in (
        "Kalirajan Natarajan",
        "University of the Cumberlands",
        "MSAI 699: Capstone Project",
        "Week 5 Assignment: Deployment Strategy Report",
        "November 17, 2026",
    ):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 2
        run = p.add_run(text); set_font(run)
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Public project repository\n"); set_font(r, bold=True)
    add_hyperlink(p, REPO_URL, REPO_URL)

    # Body page 1
    page_break(doc)
    add_heading(doc, "Deployment Strategy for Auditable Model Risk Evidence Retrieval")
    add_heading(doc, "Project Context and Deployment Decision", 2)
    add_body(doc, "The capstone project, Auditable Long Memory Retrieval for Bank Model Risk Management, tests whether a retrieval augmented generation system can find current evidence, respect document versions and dates, cite its sources, and abstain when evidence is insufficient. Earlier work created the synthetic AMREB v2 benchmark with 1,440 documents and 10,800 questions, selected Nomic embeddings and a Qwen reader, and optimized an explainable random forest ranker. Week 5 exposes that evaluated pipeline as an integration-ready service.")
    add_body(doc, "Cloud deployment is selected over edge-only distribution. A centralized Azure service supports common access control, monitoring, version management, audit logs, and scaling across risk and audit teams; separate workstations could fragment those controls. Local execution remains useful for development and continuity. This work validates the API and container locally and defines an Azure target, but it does not claim that paid infrastructure was provisioned. The approach follows systems-design guidance to separate experimental results from production requirements (Huyen, 2022).")
    add_caption(doc, 1, "Selected private Azure deployment architecture")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(ARCH), width=Inches(5.45))

    # Body page 2
    page_break(doc)
    add_heading(doc, "API Integration and Implementation Evidence")
    add_body(doc, "FastAPI provides typed validation and automatic OpenAPI documentation (FastAPI, n.d.). POST /model-risk-evidence/query accepts a question, model ID, category, date, and retrieval depth, then returns a grounded answer, citations, abstention status, evidence, and timing. Catalog and example endpoints describe the benchmark without exposing reserved test answers. Health and model-information endpoints support operations.")
    add_body(doc, "At startup, the service loads the fixed Week 4 ranker and cached embeddings. Nomic embeds the query, dense and lexical retrieval create candidates, the random forest reranks them, and Qwen answers from the highest-ranked evidence. Five tests passed. The amreb-api:week5 image built successfully; a temporary container reached Ollama, reported healthy, and completed retrieval. Environment variables configure model connectivity.")
    add_caption(doc, 2, "Executed Swagger request with grounded answer and document citations")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(str(SWAGGER), width=Inches(3.0))
    table = doc.add_table(rows=1, cols=4); table.alignment = WD_TABLE_ALIGNMENT.CENTER; table.style = "Table Grid"
    headers = ["Operation", "Requests", "Mean", "P95"]
    for cell, value in zip(table.rows[0].cells, headers, strict=True):
        shade_cell(cell, "1F4E78"); cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = p.add_run(value); set_font(rr, size=9, bold=True); rr.font.color.rgb = RGBColor(255, 255, 255); set_cell_margins(cell)
    rows = [("Concurrent retrieval", "20", "0.111 s", "0.378 s"), ("Grounded reader", "3", "4.556 s", "5.607 s")]
    for row_index, values in enumerate(rows, start=1):
        cells = table.add_row().cells
        for cell, value in zip(cells, values, strict=True):
            shade_cell(cell, "F2F6FA" if row_index % 2 else "FFFFFF"); cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = p.add_run(value); set_font(rr, size=9); set_cell_margins(cell)

    # Body page 3
    page_break(doc)
    add_heading(doc, "Scalability, Security, Ethics, and Conclusion")
    add_heading(doc, "Efficiency and Scalability", 2)
    add_body(doc, "Using development examples, 20 retrieval requests at concurrency four achieved 100% success, 0.111-second mean latency, 0.378-second P95 latency, and 35.06 requests per second. Three grounded-reader requests also achieved 100% success, with 4.556-second mean and 5.607-second P95 latency. The reader is the capacity constraint. These local results prove functionality, not Azure capacity. Production tests must cover cold starts, sustained load, failures, and cost. Cached embeddings, bounded generation, queues, and horizontal API scaling support higher demand.")
    add_heading(doc, "Security and Ethical Controls", 2)
    add_body(doc, "Azure API Management would provide OAuth, TLS, quotas, and policy enforcement while FastAPI and Ollama remain private. Key Vault would hold secrets, and Azure Monitor would collect audit telemetry. Evidence must be encrypted and authorized before retrieval. Controls must also address prompt injection, sensitive logs, image scanning, and immutable request, model-version, citation, and decision records.")
    add_body(doc, "Fairness means comparable retrieval quality across model families and question categories; AMREB contains no people, so no demographic claim is made. Synthetic balance may hide missing or restricted evidence. Production evaluation requires authorized records, human review, failure analysis, and escalation. NIST AI RMF emphasizes transparency, privacy, security, and accountability (Tabassi, 2023); banking guidance supports validation and monitoring (Board of Governors of the Federal Reserve System, 2026).")
    add_heading(doc, "Conclusion", 2)
    add_body(doc, "Week 5 produced a working API, Swagger evidence, five passing tests, measured latency, and a verified container. The production direction is private Azure, followed by identity controls, load and failure tests, and validation with governed records. Code and evidence are in the public repository.")

    # References
    page_break(doc)
    add_heading(doc, "References")
    references = [
        "Board of Governors of the Federal Reserve System. (2026, April 17). Revised guidance on model risk management (SR 26-2). https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm",
        "FastAPI. (n.d.). FastAPI. https://fastapi.tiangolo.com/",
        "Huyen, C. (2022). Designing machine learning systems: An iterative process for production-ready applications. O'Reilly Media.",
        "Microsoft. (n.d.). Azure Well-Architected Framework. Retrieved November 17, 2026, from https://learn.microsoft.com/en-us/azure/well-architected/",
        "Tabassi, E. (2023). Artificial intelligence risk management framework (AI RMF 1.0) (NIST AI 100-1). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-1",
    ]
    for text in references:
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.5); p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.line_spacing = 2; p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text); set_font(run)

    core = doc.core_properties
    core.title = "Deployment Strategy for Auditable Model Risk Evidence Retrieval"
    core.author = "Kalirajan Natarajan"
    core.subject = "MSAI 699 Week 5 Deployment Strategy Report"
    doc.save(DOCX)
    return DOCX


if __name__ == "__main__":
    print(create())
