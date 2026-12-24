"""Plain text extraction with robust encoding detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentSection,
    DocumentValidationError,
)
from utils.text import normalize_text

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class TXTProcessor(BaseProcessor):
    supported_extensions = (".txt",)
    format_name = "TXT"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            sample = handle.read(4096)
        if b"\x00" in sample:
            raise DocumentValidationError(f"{filename}: appears to be a binary file, not plain text.")

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        last_error: Exception | None = None
        for encoding in ENCODINGS:
            try:
                raw = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError as exc:
                last_error = exc
        else:
            raise DocumentProcessingError(
                f"{filename}: could not decode text ({last_error})."
            )
        text = normalize_text(raw)
        if not text:
            return [], {"encoding": "utf-8", "line_count": 0, "warnings": ["No readable text found."]}
        return (
            [DocumentSection(text=text, metadata={"filename": filename, "file_type": "txt", "section": "Content"})],
            {"encoding": encoding, "line_count": len(text.splitlines()), "warnings": []},
        )
