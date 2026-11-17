#!/usr/bin/env python3
"""Create the verified architecture and latency figures used in the Week 5 report."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "week5" / "figures"
REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
BLACK = "#0f172a"
SLATE = "#475569"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else REGULAR, size)


def centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, text_font: ImageFont.FreeTypeFont, fill: str) -> None:
    bounds = draw.textbbox((0, 0), text, font=text_font)
    draw.text((xy[0] - (bounds[2] - bounds[0]) / 2, xy[1] - (bounds[3] - bounds[1]) / 2), text, font=text_font, fill=fill)


def node(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], title: str, detail: str, fill: str) -> None:
    draw.rounded_rectangle(rect, radius=20, fill=fill, outline="#334155", width=3)
    x1, y1, x2, _ = rect
    centered(draw, ((x1 + x2) // 2, y1 + 52), title, font(24, True), BLACK)
    lines = textwrap.wrap(detail, width=max(16, int((x2 - x1) / 14)))
    start = y1 + 105
    for index, line in enumerate(lines):
        centered(draw, ((x1 + x2) // 2, start + index * 24), line, font(18), SLATE)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    draw.line([start, end], fill=SLATE, width=5)
    x, y = end
    if abs(end[0] - start[0]) >= abs(end[1] - start[1]):
        direction = 1 if end[0] > start[0] else -1
        head = [(x, y), (x - 18 * direction, y - 11), (x - 18 * direction, y + 11)]
    else:
        direction = 1 if end[1] > start[1] else -1
        head = [(x, y), (x - 11, y - 18 * direction), (x + 11, y - 18 * direction)]
    draw.polygon(head, fill=SLATE)


def architecture() -> None:
    image = Image.new("RGB", (2000, 1060), "white")
    draw = ImageDraw.Draw(image)
    centered(draw, (1000, 70), "Selected Azure Deployment Architecture", font(38, True), BLACK)
    centered(draw, (1000, 120), "Cloud target with private model serving and auditable evidence retrieval", font(22), SLATE)

    user = (45, 390, 300, 610); apim = (365, 390, 680, 610); api = (745, 390, 1060, 610)
    retrieval = (1170, 245, 1495, 455); reader = (1170, 570, 1495, 780); store = (1595, 390, 1950, 610)
    node(draw, user, "Authorized User", "Model risk, validation, audit, or compliance", "#f8fafc")
    node(draw, apim, "Azure API Management", "OAuth, TLS, quotas, and request policy", "#dbeafe")
    node(draw, api, "FastAPI Container", "Validation, routing, and OpenAPI contract", "#dcfce7")
    node(draw, retrieval, "Retrieval Service", "Nomic embeddings and optimized ranker", "#fef3c7")
    node(draw, reader, "Grounded Reader", "Qwen through private Ollama service", "#fae8ff")
    node(draw, store, "Evidence Store", "Encrypted documents, index, and artifacts", "#fee2e2")
    arrow(draw, (300, 500), (365, 500)); arrow(draw, (680, 500), (745, 500))
    arrow(draw, (1060, 465), (1170, 350)); arrow(draw, (1060, 535), (1170, 675))
    arrow(draw, (1495, 350), (1595, 465)); arrow(draw, (1495, 675), (1595, 535))

    governance = (350, 850, 890, 1010); monitoring = (1110, 850, 1650, 1010)
    node(draw, governance, "Security and Governance", "Private network, managed identity, Key Vault, encryption, and document ACLs", "#e2e8f0")
    node(draw, monitoring, "Monitoring and Operations", "Application Insights, Azure Monitor, audit logs, latency, failures, and drift", "#e2e8f0")
    draw.line([(1000, 610), (1000, 820)], fill="#94a3b8", width=3)
    centered(draw, (1000, 825), "Cross-cutting controls", font(18), "#64748b")
    image.save(OUT / "azure_deployment_architecture.png", optimize=True)


def latency() -> None:
    metrics = json.loads((ROOT / "results" / "week5" / "api_benchmark.json").read_text())
    values = [
        ("Retrieval", metrics["retrieval"]["mean_seconds"], metrics["retrieval"]["p95_seconds"]),
        ("Grounded reader", metrics["grounded_reader"]["mean_seconds"], metrics["grounded_reader"]["p95_seconds"]),
    ]
    image = Image.new("RGB", (1400, 800), "white"); draw = ImageDraw.Draw(image)
    centered(draw, (700, 60), "Local API Latency", font(38, True), BLACK)
    draw.line([(130, 670), (130, 135)], fill="#64748b", width=3); draw.line([(130, 670), (1300, 670)], fill="#64748b", width=3)
    maximum = max(row[2] for row in values) * 1.15
    colors = {"Mean": "#2563eb", "P95": "#f59e0b"}; centers = [430, 980]
    for center, (label, mean, p95) in zip(centers, values, strict=True):
        for offset, (kind, value) in zip((-90, 90), (("Mean", mean), ("P95", p95)), strict=True):
            height = int((value / maximum) * 500); rect = (center + offset - 65, 670 - height, center + offset + 65, 670)
            draw.rounded_rectangle(rect, radius=10, fill=colors[kind])
            centered(draw, (center + offset, 642 - height), f"{value:.2f}s", font(22, True), BLACK)
        centered(draw, (center, 725), label, font(24, True), BLACK)
    draw.rectangle((1040, 95, 1070, 125), fill=colors["Mean"]); draw.text((1085, 96), "Mean", font=font(20), fill=BLACK)
    draw.rectangle((1175, 95, 1205, 125), fill=colors["P95"]); draw.text((1220, 96), "P95", font=font(20), fill=BLACK)
    draw.text((25, 360), "Seconds", font=font(22, True), fill=BLACK)
    image.save(OUT / "api_latency.png", optimize=True)


def swagger_crop() -> None:
    """Create a compact evidence crop while preserving the original execution screenshot."""
    source = ROOT / "screenshots" / "week5" / "swagger_model_risk_query_response.png"
    image = Image.open(source)
    image.crop((0, 0, image.width, min(545, image.height))).save(
        OUT / "swagger_query_evidence_crop.png", optimize=True
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); architecture(); latency(); swagger_crop(); print(OUT)


if __name__ == "__main__":
    main()
