"""DOCX extraction preserving headings, body order, and tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocumentType
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P

from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentSection,
    DocumentValidationError,
)
from utils.text import normalize_text

TABLE_ROW_BATCH = 30


class DOCXProcessor(BaseProcessor):
    supported_extensions = (".docx",)
    format_name = "DOCX"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            if handle.read(2) != b"PK":
                raise DocumentValidationError(f"{filename}: invalid DOCX archive.")
        try:
            Document(path)
        except Exception as exc:
            raise DocumentValidationError(f"{filename}: invalid DOCX file ({exc}).") from exc

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        try:
            document: DocumentType = Document(path)
        except Exception as exc:
            raise DocumentProcessingError(f"{filename}: could not open DOCX ({exc}).") from exc

        sections: list[DocumentSection] = []
        headings: list[str] = []
        current_section = "Document Body"
        paragraph_count = 0
        table_count = 0
        buffer: list[str] = []

        def flush_buffer() -> None:
            if buffer:
                sections.append(
                    DocumentSection(
                        text="\n".join(buffer),
                        metadata={
                            "filename": filename,
                            "file_type": "docx",
                            "section": current_section,
                        },
                    )
                )
                buffer.clear()

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                text = normalize_text(paragraph.text)
                if not text:
                    continue
                style = (paragraph.style.name or "") if paragraph.style else ""
                is_heading = style.lower().startswith("heading") or style.lower() == "title"
                if is_heading:
                    flush_buffer()
                    current_section = text
                    headings.append(text)
                    buffer.append(text)
                else:
                    paragraph_count += 1
                    buffer.append(text)
            elif isinstance(child, CT_Tbl):
                buffer.append(f"[Table {table_count + 1}]")
                table = Table(child, document)
                for start in range(0, len(table.rows), TABLE_ROW_BATCH):
                    end = min(start + TABLE_ROW_BATCH, len(table.rows))
                    flush_buffer()
                    rows_text = []
                    for row in table.rows[start:end]:
                        cells = [normalize_text(cell.text).replace("\n", " ") for cell in row.cells]
                        rows_text.append(" | ".join(cells))
                    sections.append(
                        DocumentSection(
                            text="\n".join(rows_text),
                            metadata={
                                "filename": filename,
                                "file_type": "docx",
                                "section": current_section,
                                "table_index": table_count + 1,
                                "row_range": f"{start + 1}-{end}",
                            },
                        )
                    )
                table_count += 1
        flush_buffer()

        metadata = {
            "paragraph_count": paragraph_count,
            "table_count": table_count,
            "headings": headings,
            "warnings": [],
        }
        return sections, metadata
