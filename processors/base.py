"""Shared data models, exceptions, and base class for document processors."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from config.settings import settings
from utils.text import normalize_text

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\- ]+")


def sanitize_filename(filename: str) -> str:
    """Return a safe display filename, stripping path separators and control chars."""
    name = Path(filename.replace("\\", "/")).name
    name = _SAFE_NAME.sub("_", name).strip(" .")
    return name or "unnamed_document"


def compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentProcessingError(Exception):
    """Raised when a document cannot be read or extracted."""


class DocumentValidationError(DocumentProcessingError):
    """Raised when a file fails extension, size, or format validation."""


class UnsupportedFileTypeError(DocumentValidationError):
    """Raised for file types outside the supported list."""


class FileTooLargeError(DocumentValidationError):
    """Raised when a file exceeds the configured size limit."""


class DocumentSection(BaseModel):
    """A single normalized text unit with precise source location metadata."""

    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation(self) -> str:
        return format_citation(self.metadata)


class ProcessedDocument(BaseModel):
    """Structured result of processing one uploaded file."""

    document_id: str
    filename: str
    file_type: str
    size_bytes: int
    content_hash: str
    sections: list[DocumentSection] = Field(default_factory=list)
    document_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def total_chars(self) -> int:
        return sum(len(section.text) for section in self.sections)

    @property
    def status(self) -> str:
        if self.warnings and not self.sections:
            return "warning"
        return "processed" if self.sections else "empty"


def format_citation(metadata: dict[str, Any]) -> str:
    """Build a truthful human-readable citation from available source metadata."""
    filename = metadata.get("filename", "Unknown document")
    parts: list[str] = []
    if metadata.get("page_number") is not None:
        parts.append(f"Page {metadata['page_number']}")
    if metadata.get("sheet_name"):
        parts.append(f"Sheet: {metadata['sheet_name']}")
    if metadata.get("slide_number") is not None:
        parts.append(f"Slide {metadata['slide_number']}")
    if metadata.get("section"):
        section = str(metadata["section"]).strip()
        if section and section.lower() not in {"content", "body", "text"}:
            parts.append(f"Section: {section}")
    if metadata.get("row_range"):
        parts.append(f"Rows {metadata['row_range']}")
    if metadata.get("table_index") is not None:
        parts.append(f"Table {metadata['table_index']}")
    location = ", ".join(parts)
    return f"{filename}, {location}" if location else filename


class BaseProcessor(ABC):
    """Contract implemented by every format-specific document processor."""

    supported_extensions: ClassVar[tuple[str, ...]] = ()
    format_name: ClassVar[str] = ""

    def validate(self, path: Path, filename: str = "") -> None:
        display_name = sanitize_filename(filename or path.name)
        ext = Path(display_name).suffix.lower()
        if ext not in self.supported_extensions:
            raise UnsupportedFileTypeError(
                f"{display_name}: unsupported file type '{ext or '(none)'}'; "
                f"expected {', '.join(self.supported_extensions)}."
            )
        if not path.is_file():
            raise DocumentValidationError(f"{display_name}: file not found.")
        size = path.stat().st_size
        if size == 0:
            raise DocumentValidationError(f"{display_name}: file is empty.")
        if size > settings.max_file_size_bytes:
            raise DocumentValidationError(
                f"{display_name}: exceeds the {settings.max_file_size_mb} MB upload limit."
            )
        self._validate_signature(path, display_name)

    def _validate_signature(self, path: Path, filename: str) -> None:
        """Optional magic-byte check; subclasses override for binary formats."""

    @abstractmethod
    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        """Extract raw sections and document-level metadata from a validated file."""

    def process(
        self,
        path: Path,
        filename: str = "",
        document_id: str | None = None,
        content_hash: str | None = None,
    ) -> ProcessedDocument:
        display_name = sanitize_filename(filename or path.name)
        self.validate(path, display_name)
        raw_sections, doc_metadata = self.extract(path, display_name)
        sections: list[DocumentSection] = []
        for raw in raw_sections:
            cleaned = normalize_text(raw.text)
            if not cleaned:
                continue
            metadata = dict(raw.metadata)
            metadata.setdefault("filename", display_name)
            metadata.setdefault("file_type", Path(display_name).suffix.lower().lstrip("."))
            sections.append(DocumentSection(text=cleaned, metadata=metadata))
        return ProcessedDocument(
            document_id=document_id or (content_hash or compute_file_hash(path))[:16],
            filename=display_name,
            file_type=Path(display_name).suffix.lower().lstrip("."),
            size_bytes=path.stat().st_size,
            content_hash=content_hash or compute_file_hash(path),
            sections=sections,
            document_metadata=doc_metadata,
            warnings=list(doc_metadata.get("warnings", [])),
        )
