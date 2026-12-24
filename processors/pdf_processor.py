"""PDF text extraction with per-page metadata and scanned-page detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentSection,
    DocumentValidationError,
)
from utils.text import detect_scanned_text, normalize_text


class PDFProcessor(BaseProcessor):
    supported_extensions = (".pdf",)
    format_name = "PDF"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            header = handle.read(8)
        if b"%PDF-" not in header:
            raise DocumentValidationError(f"{filename}: invalid PDF header.")

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        try:
            doc = pymupdf.open(path)
        except Exception as exc:
            raise DocumentProcessingError(f"{filename}: could not open PDF ({exc}).") from exc

        try:
            if doc.is_encrypted and not doc.authenticate(""):
                raise DocumentProcessingError(f"{filename}: PDF is password protected.")
            warnings: list[str] = []
            scanned_pages: list[int] = []
            sections: list[DocumentSection] = []
            for index in range(doc.page_count):
                page = doc.load_page(index)
                page_num = index + 1
                try:
                    raw_text = page.get_text("text")
                except Exception as exc:
                    warnings.append(f"Page {page_num}: text extraction failed ({type(exc).__name__}).")
                    continue
                text = normalize_text(raw_text)
                if detect_scanned_text(text):
                    has_images = bool(page.get_images(full=True))
                    scanned_pages.append(page_num)
                    if has_images:
                        continue
                if text:
                    sections.append(
                        DocumentSection(
                            text=text,
                            metadata={
                                "filename": filename,
                                "file_type": "pdf",
                                "page_number": page_num,
                                "section": f"Page {page_num}",
                            },
                        )
                    )
            if scanned_pages:
                warnings.append(
                    f"Pages {', '.join(map(str, scanned_pages))} appear to be scanned images; "
                    "OCR is not enabled, so their text was not extracted."
                )
            metadata: dict[str, Any] = {
                "page_count": doc.page_count,
                "extracted_pages": len(sections),
                "scanned_pages": scanned_pages,
                "title": normalize_text(doc.metadata.get("title") or ""),
                "author": normalize_text(doc.metadata.get("author") or ""),
                "warnings": warnings,
            }
            return sections, metadata
        finally:
            doc.close()
