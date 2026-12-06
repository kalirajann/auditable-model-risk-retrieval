from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'deliverables' / 'MSAI699_Code_Repository_Readme_Kalirajan_Natarajan.pdf'
ss = getSampleStyleSheet()
ss['Code'].fontSize = 9
ss['Code'].leading = 13
ss.add(ParagraphStyle(name='TitleA', parent=ss['Title'], fontName='Helvetica-Bold', fontSize=18, leading=23, alignment=TA_CENTER, spaceAfter=18))
ss.add(ParagraphStyle(name='Sub', parent=ss['Normal'], fontSize=11, leading=16, alignment=TA_CENTER, spaceAfter=8))
ss.add(ParagraphStyle(name='BodyA', parent=ss['BodyText'], fontSize=10.5, leading=17, spaceAfter=8))
ss.add(ParagraphStyle(name='HeadA', parent=ss['Heading2'], fontName='Helvetica-Bold', fontSize=13, leading=17, spaceBefore=12, spaceAfter=7))
ss.add(ParagraphStyle(name='SmallA', parent=ss['BodyText'], fontSize=8.5, leading=12))

def P(x, s='BodyA'): return Paragraph(x, ss[s])

doc = SimpleDocTemplate(str(OUT), pagesize=letter, rightMargin=.8*inch, leftMargin=.8*inch, topMargin=.7*inch, bottomMargin=.7*inch, title='MSAI-699 Code Repository Submission Guide', author='Kalirajan Natarajan')
story = [Spacer(1, inch), P('Code Repository Submission Guide', 'TitleA'), P('Auditable Long-Memory Retrieval for Bank Model Risk Management', 'Sub'), P('Kalirajan Natarajan', 'Sub'), P('MSAI-699 Capstone Project', 'Sub'), Spacer(1, .3*inch), P('Public repository', 'HeadA'), P("<link href='https://github.com/kalirajann/auditable-model-risk-retrieval' color='blue'>https://github.com/kalirajann/auditable-model-risk-retrieval</link>", 'Sub'), Spacer(1, 1.1*inch), P('This guide identifies the submitted source code, executed notebooks, saved results, tests, and local deployment materials. The GitHub repository is the authoritative public copy; the accompanying ZIP is an offline copy for submission.'), PageBreak()]
story += [P('Repository contents', 'HeadA'), P('The implementation is a reproducible evidence-retrieval benchmark for banking model-risk documentation. It uses a feature-based retrieval/reranking pipeline, an optional local Ollama reader, and a FastAPI endpoint that returns evidence and citations.')]
rows = [['Area', 'Location', 'Purpose'], ['Dataset', 'build_dataset.py; build_dataset_v2.py; data/; data_v2/', 'Creates the synthetic benchmark, source registry, splits, and manifests.'], ['Retrieval', 'src/baseline.py; src/local_pipeline.py; run_baseline.py', 'Runs lexical retrieval, optional local dense retrieval, and grounded evidence assembly.'], ['Optimization', 'run_week4_optimization.py; results/week4/', 'Stores feature-ranker trials, comparisons, and SHAP explanations.'], ['Notebooks', 'notebooks/01_* through notebooks/08_*', 'Preserves executed validation, tuning, explainability, fairness, and quality checks.'], ['API', 'src/api.py; deployment/; Dockerfile; docker-compose.yml', 'Provides FastAPI, Swagger/OpenAPI, health, and model-information endpoints.'], ['Testing', 'tests/; run_week6_evaluation.py; results/week6/', 'Contains unit tests, held-out evaluation, reader checks, and saved transcripts.']]
tbl = Table([[P(c,'SmallA') for c in row] for row in rows], colWidths=[1.0*inch, 2.45*inch, 2.65*inch], repeatRows=1)
tbl.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D9EAF7')),('GRID',(0,0),(-1,-1),.35,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
story += [tbl, Spacer(1, 10), P('Key executed materials', 'HeadA'), P('The eight notebooks provide the visible experiment trail. Notebook outputs and the files in results/week4 and results/week6 preserve the figures, metrics, case-level checks, and test transcript used in the report. The API package includes Docker and Compose configuration for a trusted local development environment.'), PageBreak()]
story += [P('Reproduce the submission', 'HeadA'), P('Run these commands from the repository root:'), Preformatted('python3.14 -m venv .venv\nsource .venv/bin/activate\npython -m pip install -r requirements.txt -r requirements-week6.txt\npython -m unittest discover -s tests -v', ss['Code']), P('For the local API, run Ollama separately and pull the documented models:'), Preformatted('ollama pull nomic-embed-text:latest\nollama pull qwen3.5:9b-q4_K_M\npython -m uvicorn src.api:app --host 127.0.0.1 --port 8000', ss['Code']), P('Open http://127.0.0.1:8000/docs to inspect and call the Swagger interface. A request includes a model-risk question and may include a model identifier, evidence category, date, and top-k value. The response contains retrieved evidence, citations, risk status, and a grounded answer when the reader is enabled.'), P('Execution summary', 'HeadA'), P('The expanded synthetic benchmark contains 10,800 questions over 1,440 evidence documents, with a held-out paired set of 1,620 questions. Week 6 results preserve retrieval metrics, case-level failure analysis, reader checks, and the automated test transcript.'), PageBreak()]
story += [P('Scope, limitations, and submission checklist', 'HeadA'), P('The benchmark is synthetic and is intended for reproducibility and method evaluation. It is not a credit-underwriting or production decision system. Ollama model weights are downloaded separately and are not committed to GitHub. A production implementation would require approved data governance, authentication and authorization, privacy controls, monitoring, fairness testing, independent validation, and incident response.'), P('The offline ZIP includes the source tree, executed notebooks, saved evidence, tests, and deployment files in a portable layout. Local workspace paths and credentials are excluded.'), P('Submission checklist', 'HeadA'), P('✓ Public repository URL is listed on the title page and in the source README.<br/>✓ Source code and configuration files are included.<br/>✓ Executed notebooks and saved outputs are included.<br/>✓ Unit tests and evaluation evidence are included.<br/>✓ Docker/FastAPI deployment files are included.<br/>✓ A portable ZIP is supplied for offline upload.'), Spacer(1, 24), P('Repository: https://github.com/kalirajann/auditable-model-risk-retrieval', 'SmallA')]

# Replace the final checklist page with the requested notebook-by-notebook guide.
last_break = max(i for i, item in enumerate(story) if isinstance(item, PageBreak))
story = story[:last_break + 1]
story += [P('Executed notebook guide', 'HeadA')]
notebooks = [
    ('01_dataset_validation_eda.ipynb', 'Checks the original document/question schema, split integrity, and benchmark composition.'),
    ('02_local_dense_retrieval_baseline.ipynb', 'Compares TF-IDF lexical retrieval with Nomic dense retrieval using saved development results.'),
    ('03_local_grounded_reader.ipynb', 'Examines Qwen answers, evidence citations, and abstention behavior.'),
    ('04_optuna_feature_ranker.ipynb', 'Fits and tunes the original feature ranker using Optuna trials.'),
    ('05_shap_explainability_comparison.ipynb', 'Explains ranking features using SHAP and compares baseline systems.'),
    ('06_expanded_dataset_validation.ipynb', 'Validates the expanded 1,440-document, 10,800-question benchmark and scenario splits.'),
    ('07_optuna_feature_ranker_optimization.ipynb', 'Reports expanded-data tuning, retrieval quality, and candidate classification metrics.'),
    ('08_shap_fairness_efficiency_qa.ipynb', 'Reviews feature attribution, group-level performance, efficiency, and quality checks.'),
    ('results/week6/Week6_Test_Evidence_Executed.ipynb', 'Summarizes held-out paired retrieval tests, reader checks, failures, and regression-test evidence.'),
]
for name, purpose in notebooks:
    story += [P(name, 'SmallA'), P(purpose)]
story += [P('Evidence and scope', 'HeadA'), P('All eight primary notebooks and the final evidence notebook retain executed output cells. The latest verification passed all 18 automated tests. Saved artifacts preserve prior model runs; rerunning inference requires Ollama and the documented model weights. The benchmark uses synthetic data and does not establish production banking performance.')]

def footer(canvas, doc):
    canvas.saveState(); canvas.setFont('Helvetica', 8); canvas.drawCentredString(letter[0]/2, .38*inch, f'Kalirajan Natarajan · MSAI-699 · {doc.page}'); canvas.restoreState()

OUT.parent.mkdir(exist_ok=True)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
