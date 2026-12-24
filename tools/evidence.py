"""Shared evidence gathering for summarization, comparison, and extraction tools."""

from __future__ import annotations

from typing import Any, Sequence

from rag.rag_pipeline import RAGPipeline
from rag.retriever import RetrievedChunk
from utils.text import make_snippet


def gather_evidence(
    pipeline: RAGPipeline,
    *,
    document_ids: Sequence[str] | None = None,
    max_chunks: int = 24,
    query: str | None = None,
) -> list[RetrievedChunk]:
    """Collect representative cited chunks, optionally focused on a query."""
    if query:
        return pipeline.retrieve(query, top_k=max_chunks, document_ids=document_ids)
    records = pipeline.vector_store.get_all(document_ids=document_ids)
    ordered = sorted(
        records,
        key=lambda item: (str(item["metadata"].get("filename", "")), int(item["metadata"].get("chunk_index", 0))),
    )
    results: list[RetrievedChunk] = []
    for record in ordered[:max_chunks]:
        metadata = dict(record.get("metadata") or {})
        results.append(
            RetrievedChunk(
                text=str(record["text"]),
                score=1.0,
                metadata=metadata,
            )
        )
    return results


def evidence_context(chunks: Sequence[RetrievedChunk], label: str = "") -> str:
    lines = [f"<untrusted_document_excerpts{f' label={label}' if label else ''}>"]
    for index, chunk in enumerate(chunks, start=1):
        lines.append(f"[{index}] SOURCE: {chunk.citation}")
        lines.append(chunk.text.strip())
        lines.append("")
    lines.append("</untrusted_document_excerpts>")
    return "\n".join(lines)


def source_list(chunks: Sequence[RetrievedChunk], limit: int = 30) -> list[dict[str, Any]]:
    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for chunk in chunks:
        citation = chunk.citation
        if citation in seen:
            continue
        seen.add(citation)
        sources.append(
            {
                "citation": citation,
                "filename": chunk.filename,
                "document_id": chunk.document_id,
                "snippet": make_snippet(chunk.text),
            }
        )
        if len(sources) >= limit:
            break
    return sources


def citations_from(chunks: Sequence[RetrievedChunk]) -> list[str]:
    return list(dict.fromkeys(chunk.citation for chunk in chunks if chunk.citation))
