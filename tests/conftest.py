"""Programmatic sample documents used across the test suite."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pymupdf
import pytest
from docx import Document
from openpyxl import Workbook
from pptx import Presentation

from rag.embeddings import EmbeddingEngine


@pytest.fixture(scope="session")
def embeddings() -> EmbeddingEngine:
    return EmbeddingEngine()

SAMPLE_TEXT = (
    "Quarterly Financial Review\n\n"
    "Revenue increased by 18% in 2024 to $4.2 million. "
    "Operating costs rose by 7%, producing a net profit margin of 22%.\n\n"
    "Major challenges included supply chain delays and rising cloud infrastructure costs."
)


def create_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Annual Report 2024", fontsize=18)
    page.insert_text((72, 110), "Revenue grew 18 percent to 4.2 million dollars.")
    page = doc.new_page()
    page.insert_text((72, 72), "Challenges and Outlook", fontsize=16)
    page.insert_text((72, 110), "Supply chain delays affected Q3 delivery schedules.")
    doc.save(path)
    doc.close()
    return path


def create_sample_docx(path: Path) -> Path:
    doc = Document()
    doc.add_heading("Project Requirements", level=1)
    doc.add_paragraph("The platform must support seven document formats.")
    doc.add_heading("Objectives", level=2)
    doc.add_paragraph("Enable multi-document retrieval with source citations.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Milestone"
    table.cell(0, 1).text = "Deadline"
    table.cell(1, 0).text = "Phase 1"
    table.cell(1, 1).text = "2026-03-01"
    doc.save(path)
    return path


def create_sample_txt(path: Path) -> Path:
    path.write_text(SAMPLE_TEXT, encoding="utf-8")
    return path


def create_sample_csv(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Region", "Revenue", "Units"])
        writer.writerow(["North", "1200", "40"])
        writer.writerow(["South", "950", ""])
        writer.writerow(["East", "1500", "52"])
    return path


def create_sample_xlsx(path: Path) -> Path:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Revenue"
    sheet.append(["Region", "Revenue", "Units"])
    sheet.append(["North", 1200, 40])
    sheet.append(["South", 950, None])
    sheet.append(["East", 1500, 52])
    sheet["B5"] = "=SUM(B2:B4)"
    second = workbook.create_sheet("Costs")
    second.append(["Region", "Cost"])
    second.append(["North", 700])
    second.append(["East", 810])
    workbook.save(path)
    return path


def create_sample_pptx(path: Path) -> Path:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Company Presentation"
    slide.placeholders[1].text = "Founded in 2018 with 45 employees."
    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Growth Strategy"
    slide2.placeholders[1].text = "Expand into European markets during 2026."
    prs.save(path)
    return path


def create_sample_md(path: Path) -> Path:
    path.write_text(
        "# Solution Architecture\n\n"
        "The system uses ChromaDB for vector storage.\n\n"
        "## Retrieval\n\n"
        "Hybrid search combines BM25 and semantic search.\n",
        encoding="utf-8",
    )
    return path


SAMPLE_BUILDERS = {
    ".pdf": create_sample_pdf,
    ".docx": create_sample_docx,
    ".txt": create_sample_txt,
    ".csv": create_sample_csv,
    ".xlsx": create_sample_xlsx,
    ".pptx": create_sample_pptx,
    ".md": create_sample_md,
}


def make_sample(extension: str, directory: Path, name: str | None = None) -> Path:
    path = directory / (name or f"sample{extension}")
    SAMPLE_BUILDERS[extension](path)
    return path


def make_dataframe_csv(path: Path) -> pd.DataFrame:
    create_sample_csv(path)
    return pd.read_csv(path)


class StaticLLM:
    """Configured test LLM returning a predetermined response and recording prompts."""

    def __init__(self, response: str = "Grounded answer [1].") -> None:
        self.is_configured = True
        self.response = response
        self.system = ""
        self.user = ""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.system = system_prompt
        self.user = user_prompt
        return self.response
