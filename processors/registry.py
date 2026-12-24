"""Processor factory, upload validation, duplicate detection, and document manifest."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from config.settings import settings
from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentValidationError,
    ProcessedDocument,
    UnsupportedFileTypeError,
    compute_file_hash,
    sanitize_filename,
)
from processors.csv_processor import CSVProcessor
from processors.docx_processor import DOCXProcessor
from processors.excel_processor import ExcelProcessor
from processors.markdown_processor import MarkdownProcessor
from processors.pdf_processor import PDFProcessor
from processors.pptx_processor import PPTXProcessor
from processors.txt_processor import TXTProcessor
from utils.logging import get_logger

logger = get_logger("processors.registry")

_FILE_LOCK = threading.RLock()

PROCESSORS: dict[str, BaseProcessor] = {
    ext: processor
    for processor in (
        PDFProcessor(),
        DOCXProcessor(),
        TXTProcessor(),
        CSVProcessor(),
        ExcelProcessor(),
        PPTXProcessor(),
        MarkdownProcessor(),
    )
    for ext in processor.supported_extensions
}


def get_processor(filename_or_ext: str) -> BaseProcessor:
    candidate = filename_or_ext.strip().lower()
    ext = candidate if candidate in PROCESSORS else Path(sanitize_filename(filename_or_ext)).suffix.lower()
    processor = PROCESSORS.get(ext)
    if processor is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or '(none)'}' for '{sanitize_filename(filename_or_ext)}'. "
            f"Supported: {', '.join(sorted(PROCESSORS))}"
        )
    return processor


def process_file(
    path: Path,
    filename: str | None = None,
    *,
    allow_duplicate: bool = False,
    existing_hashes: Iterable[str] = (),
) -> ProcessedDocument:
    """Validate, deduplicate, and extract one file into a structured document."""
    display_name = sanitize_filename(filename or path.name)
    processor = get_processor(display_name)
    processor.validate(path, display_name)
    content_hash = compute_file_hash(path)
    if not allow_duplicate and content_hash in set(existing_hashes):
        raise DocumentValidationError(f"{display_name}: duplicate content already uploaded.")
    result = processor.process(
        path, filename=display_name, document_id=content_hash[:16], content_hash=content_hash
    )
    logger.info(
        "Processed %s (%s): %d sections, %d chars",
        display_name,
        processor.format_name,
        len(result.sections),
        result.total_chars,
    )
    return result


class DocumentRegistry:
    """Persistent manifest of processed documents for UI and downstream phases."""

    def __init__(self, manifest_path: Path | None = None) -> None:
        self.manifest_path = Path(manifest_path or settings.manifest_file)
        self._lock = _FILE_LOCK

    def _load(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.manifest_path.is_file():
                return []
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else []
            except (OSError, json.JSONDecodeError):
                logger.warning("Manifest unreadable; starting from empty list.")
                return []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        with self._lock:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.manifest_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(self.manifest_path)

    def list_documents(self) -> list[dict[str, Any]]:
        return self._load()

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        return next((d for d in self._load() if d.get("document_id") == document_id), None)

    def add_document(self, document: ProcessedDocument, source_path: str = "") -> dict[str, Any]:
        entry = document.model_dump(mode="json")
        entry["source_path"] = source_path
        entry["added_at"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            entries = self._load()
            entries = [item for item in entries if item.get("document_id") != document.document_id]
            entries.append(entry)
            self._save(entries)
        return entry

    def remove_document(self, document_id: str) -> bool:
        with self._lock:
            entries = self._load()
            remaining = [item for item in entries if item.get("document_id") != document_id]
            if len(remaining) == len(entries):
                return False
            self._save(remaining)
            return True

    def clear(self) -> None:
        self._save([])

    def add_from_path(self, path: Path, filename: str | None = None) -> ProcessedDocument:
        entries = self._load()
        hashes = [item.get("content_hash", "") for item in entries if item.get("content_hash")]
        document = process_file(path, filename, existing_hashes=hashes)
        self.add_document(document, source_path=str(path.resolve()))
        return document
