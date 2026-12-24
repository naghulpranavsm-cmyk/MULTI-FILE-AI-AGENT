"""PPTX extraction preserving slide numbers, titles, body text, and tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentSection,
    DocumentValidationError,
)
from utils.text import normalize_text


class PPTXProcessor(BaseProcessor):
    supported_extensions = (".pptx",)
    format_name = "PPTX"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            if handle.read(2) != b"PK":
                raise DocumentValidationError(f"{filename}: invalid PPTX archive.")
        try:
            Presentation(path)
        except Exception as exc:
            raise DocumentValidationError(f"{filename}: invalid PPTX file ({exc}).") from exc

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        try:
            presentation = Presentation(path)
        except Exception as exc:
            raise DocumentProcessingError(f"{filename}: could not open PPTX ({exc}).") from exc

        sections: list[DocumentSection] = []
        slide_titles: list[str] = []
        warnings: list[str] = []

        for slide_num, slide in enumerate(presentation.slides, start=1):
            title = ""
            if slide.shapes.title is not None:
                title = normalize_text(slide.shapes.title.text)
            if not title:
                for shape in slide.shapes:
                    if shape.has_text_frame and normalize_text(shape.text_frame.text):
                        title = normalize_text(shape.text_frame.text).splitlines()[0][:120]
                        break
            section_name = title or f"Slide {slide_num}"
            slide_titles.append(section_name)
            lines: list[str] = []
            if title:
                lines.append(title)

            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.TABLE and shape.has_table:
                    for row in shape.table.rows:
                        cells = [normalize_text(cell.text).replace("\n", " ") for cell in row.cells]
                        lines.append(" | ".join(cells))
                elif shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = normalize_text(paragraph.text)
                        if text and text != title:
                            lines.append(text)

            if slide.has_notes_slide:
                notes = normalize_text(slide.notes_slide.notes_text_frame.text)
                if notes:
                    lines.append(f"[Speaker Notes] {notes}")

            if len(lines) > (1 if title else 0):
                sections.append(
                    DocumentSection(
                        text="\n".join(lines),
                        metadata={
                            "filename": filename,
                            "file_type": "pptx",
                            "slide_number": slide_num,
                            "section": section_name,
                        },
                    )
                )
            else:
                warnings.append(f"Slide {slide_num} contained no extractable text.")

        metadata = {
            "slide_count": len(presentation.slides),
            "slide_titles": slide_titles,
            "warnings": warnings,
        }
        return sections, metadata
