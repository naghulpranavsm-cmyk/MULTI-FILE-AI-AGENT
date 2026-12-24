"""Configurable metadata-preserving text chunking."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from config.settings import settings
from processors.base import ProcessedDocument, format_citation
from utils.text import normalize_text

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class TextChunk(BaseModel):
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return str(self.metadata.get("chunk_id", ""))

    @property
    def citation(self) -> str:
        return format_citation(self.metadata)


def _split_long_unit(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size // 5)
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + step, len(words))
        piece = " ".join(words[start:end])
        if len(piece) > chunk_size and len(piece.split()) > 1:
            piece = piece[:chunk_size].rstrip()
        pieces.append(piece)
        if end == len(words):
            break
        overlap_words = max(1, overlap // 5)
        start = max(start + 1, end - overlap_words)
    return pieces


def _split_section(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [normalize_text(p) for p in text.split("\n\n") if normalize_text(p)]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]
        if sentences:
            units.extend(sentences)
        else:
            units.append(paragraph)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_unit(unit, chunk_size, overlap))
            continue
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = current + "\n" + unit
        else:
            chunks.append(current)
            tail_words = current.split()[-max(1, overlap // 5) :] if overlap else []
            current = (" ".join(tail_words) + " " + unit).strip() if tail_words else unit
    if current:
        chunks.append(current)
    return [c for c in (normalize_text(c) for c in chunks) if c]


def chunk_document(
    document: ProcessedDocument,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split all sections of a processed document into overlapping indexed chunks."""
    size = int(chunk_size if chunk_size is not None else settings.chunk_size)
    overlap = int(chunk_overlap if chunk_overlap is not None else settings.chunk_overlap)
    if size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if overlap < 0 or overlap >= size // 2:
        raise ValueError("chunk_overlap must be >= 0 and less than half of chunk_size.")

    chunks: list[TextChunk] = []
    for section in document.sections:
        parts = _split_section(section.text, size, overlap)
        for part in parts:
            metadata = dict(section.metadata)
            metadata.update(
                {
                    "document_id": document.document_id,
                    "filename": document.filename,
                    "file_type": document.file_type,
                    "chunk_index": len(chunks),
                    "chunk_id": f"{document.document_id}:{len(chunks)}",
                }
            )
            metadata["citation"] = format_citation(metadata)
            metadata["source_label"] = metadata["filename"]
            chunks.append(TextChunk(text=part, metadata=metadata))
            if len(chunks) >= settings.max_chunks_per_document:
                return chunks
    return chunks
