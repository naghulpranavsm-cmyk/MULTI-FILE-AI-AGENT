"""Tool 1: evidence-grounded document search across uploaded files."""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel, Field

from config.settings import settings
from rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from utils.security import validate_positive_int


class SearchArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Information to look for across the documents.")
    document_ids: list[str] | None = Field(default=None, description="Optional document IDs to restrict the search.")
    top_k: int = Field(default=8, ge=1, le=50, description="Number of relevant chunks to retrieve.")


class DocumentSearchTool:
    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    @property
    def args_schema(self) -> type[BaseModel]:
        return SearchArgs

    @property
    def name(self) -> str:
        return "document_search"

    @property
    def description(self) -> str:
        return (
            "Search uploaded documents for relevant passages using semantic retrieval. "
            "Returns cited evidence snippets with document names, page/sheet/slide/section locations, "
            "and relevance scores. Use this before answering any factual question."
        )

    def run(self, **kwargs: Any) -> dict[str, Any]:
        args = SearchArgs.model_validate(kwargs)
        limit = validate_positive_int(args.top_k, name="top_k", maximum=50)
        chunks = self.pipeline.retrieve(
            args.query,
            top_k=limit,
            document_ids=args.document_ids or None,
        )
        if not chunks:
            return {
                "found": False,
                "message": INSUFFICIENT_EVIDENCE,
                "evidence": [],
                "sources": [],
                "citations": [],
            }
        evidence = [
            {
                "citation": chunk.citation,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "score": chunk.score,
                "text": chunk.text,
                "metadata": {
                    k: v
                    for k, v in chunk.metadata.items()
                    if k in {"page_number", "sheet_name", "slide_number", "section", "row_range", "file_type"}
                },
            }
            for chunk in chunks
        ]
        sources = [
            {
                "citation": item["citation"],
                "filename": item["filename"],
                "document_id": item["document_id"],
                "score": item["score"],
                "snippet": item["text"][:240],
            }
            for item in evidence
        ]
        return {
            "found": True,
            "query": args.query[: settings.max_prompt_chars],
            "evidence": evidence,
            "sources": sources,
            "citations": list(dict.fromkeys(item["citation"] for item in evidence)),
        }
