"""Phase 1 tests: extraction, metadata, validation, deduplication, and citations."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import settings
from processors.base import (
    DocumentProcessingError,
    DocumentValidationError,
    UnsupportedFileTypeError,
    format_citation,
    sanitize_filename,
)
from processors.registry import DocumentRegistry, get_processor, process_file
from tests.conftest import make_sample
from utils.text import detect_scanned_text, normalize_text


@pytest.mark.parametrize("ext", [".pdf", ".docx", ".txt", ".csv", ".xlsx", ".pptx", ".md"])
def test_all_formats_extract_content_and_metadata(tmp_path: Path, ext: str) -> None:
    path = make_sample(ext, tmp_path)
    doc = process_file(path)
    assert doc.sections, f"{ext} produced no sections"
    assert doc.file_type == ext.lstrip(".")
    assert doc.filename == path.name
    assert doc.content_hash and doc.document_id == doc.content_hash[:16]
    assert doc.total_chars > 0
    for section in doc.sections:
        assert section.text
        assert section.metadata["filename"] == path.name
        assert section.metadata["file_type"] == ext.lstrip(".")


def test_pdf_page_numbers(tmp_path: Path) -> None:
    doc = process_file(make_sample(".pdf", tmp_path))
    pages = [s.metadata.get("page_number") for s in doc.sections]
    assert pages == [1, 2]
    assert doc.document_metadata["page_count"] == 2
    assert "Revenue" in doc.sections[0].text
    assert "Supply chain" in doc.sections[1].text


def test_pdf_scanned_detection(tmp_path: Path) -> None:
    import pymupdf

    path = tmp_path / "scanned_like.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), ".")
    pdf.save(path)
    pdf.close()
    doc = process_file(path)
    assert doc.document_metadata["scanned_pages"] == [1]
    assert any("OCR" in warning for warning in doc.warnings)


def test_docx_headings_and_tables(tmp_path: Path) -> None:
    doc = process_file(make_sample(".docx", tmp_path))
    sections = [s.text for s in doc.sections]
    assert any("Project Requirements" in text for text in sections)
    assert any("Objectives" in text for text in sections)
    assert any("Milestone" in text and "2026-03-01" in text for text in sections)
    assert "Objectives" in doc.document_metadata["headings"]
    assert doc.document_metadata["table_count"] == 1
    assert doc.sections[-1].metadata["table_index"] == 1


def test_csv_preserves_rows_and_columns(tmp_path: Path) -> None:
    doc = process_file(make_sample(".csv", tmp_path))
    assert doc.document_metadata["column_count"] == 3
    assert doc.document_metadata["row_count"] == 3
    assert "Region" in doc.sections[0].text
    assert any("Row 2:" in s.text and "1200" in s.text for s in doc.sections)
    assert any("Row 4:" in s.text and "(missing)" in s.text for s in doc.sections)
    assert doc.sections[1].metadata["row_range"] == "2-4"


def test_excel_preserves_sheets_and_avoid_formula_execution(tmp_path: Path) -> None:
    doc = process_file(make_sample(".xlsx", tmp_path))
    assert doc.document_metadata["sheet_count"] == 2
    assert "Revenue" in doc.document_metadata["sheet_names"]
    assert "Costs" in doc.document_metadata["sheet_names"]
    revenue_sections = [s for s in doc.sections if s.metadata["sheet_name"] == "Revenue"]
    cost_sections = [s for s in doc.sections if s.metadata["sheet_name"] == "Costs"]
    assert revenue_sections and cost_sections
    assert any("810" in s.text for s in cost_sections)
    assert "=SUM" not in "\n".join(s.text for s in revenue_sections)


def test_pptx_preserves_slide_numbers(tmp_path: Path) -> None:
    doc = process_file(make_sample(".pptx", tmp_path))
    assert doc.document_metadata["slide_count"] == 2
    assert [s.metadata["slide_number"] for s in doc.sections] == [1, 2]
    assert "45 employees" in doc.sections[0].text
    assert "European markets" in doc.sections[1].text
    assert doc.sections[1].metadata["section"] == "Growth Strategy"


def test_markdown_heading_hierarchy(tmp_path: Path) -> None:
    doc = process_file(make_sample(".md", tmp_path))
    assert doc.document_metadata["heading_count"] == 2
    assert any(s.metadata["section"] == "Solution Architecture" for s in doc.sections)
    assert any(s.metadata["section"] == "Solution Architecture > Retrieval" for s in doc.sections)


def test_txt_normalization(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes("Line 1\r\n\r\n\r\nLine   2\u00a0end".encode("utf-8"))
    doc = process_file(path)
    assert doc.sections[0].text == "Line 1\n\nLine 2 end"
    assert normalize_text("  a\u00a0\tb  ") == "a b"


@pytest.mark.parametrize("bad_name", ["image.png", "archive.zip", "no_extension"])
def test_unsupported_extension_rejected(tmp_path: Path, bad_name: str) -> None:
    path = tmp_path / bad_name
    path.write_text("data", encoding="utf-8")
    with pytest.raises(UnsupportedFileTypeError):
        process_file(path)


def test_invalid_signatures_and_empty_file(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(DocumentValidationError):
        process_file(fake_pdf)

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    with pytest.raises(DocumentValidationError):
        process_file(empty)


def test_file_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "max_file_size_mb", 0)
    path = make_sample(".txt", tmp_path)
    with pytest.raises(DocumentValidationError, match="limit"):
        process_file(path)


def test_duplicate_detection_and_registry(tmp_path: Path) -> None:
    path = make_sample(".txt", tmp_path, "report.txt")
    registry = DocumentRegistry(tmp_path / "manifest.json")
    first = registry.add_from_path(path)
    assert len(registry.list_documents()) == 1
    with pytest.raises(DocumentValidationError, match="duplicate"):
        registry.add_from_path(path)
    assert registry.remove_document(first.document_id) is True
    assert registry.remove_document("missing") is False
    assert registry.list_documents() == []


def test_citation_formatting_and_sanitization() -> None:
    assert format_citation({"filename": "Annual_Report.pdf", "page_number": 12}) == "Annual_Report.pdf, Page 12"
    assert format_citation({"filename": "Financial_Data.xlsx", "sheet_name": "Revenue"}) == "Financial_Data.xlsx, Sheet: Revenue"
    assert format_citation({"filename": "Deck.pptx", "slide_number": 8}) == "Deck.pptx, Slide 8"
    assert format_citation({"filename": "Notes.md", "section": "Retrieval"}) == "Notes.md, Section: Retrieval"
    assert format_citation({"filename": "Unknown.txt"}) == "Unknown.txt"
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert detect_scanned_text("   ...   ") is True
    assert detect_scanned_text("Revenue increased by 18 percent to 4.2 million dollars.") is False


def test_processor_factory_errors() -> None:
    assert get_processor(".PDF").format_name == "PDF"
    with pytest.raises(UnsupportedFileTypeError):
        get_processor(".exe")
