"""Semantic vector retrieval with similarity scoring and source citations."""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel, Field

from config.settings import settings
from rag.embeddings import EmbeddingEngine
from rag.vector_store import ChromaVectorStore
from utils.text import make_snippet


class RetrievedChunk(BaseModel):
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation(self) -> str:
        return str(self.metadata.get("citation", ""))

    @property
    def document_id(self) -> str:
        return str(self.metadata.get("document_id", ""))

    @property
    def filename(self) -> str:
        return str(self.metadata.get("filename", "Unknown document"))

    @property
    def snippet(self) -> str:
        return make_snippet(self.text)


class SemanticRetriever:
    """Query the persistent vector store using Sentence Transformers embeddings."""

    def __init__(
        self,
        embeddings: EmbeddingEngine | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.embeddings = embeddings or EmbeddingEngine()
        self.vector_store = vector_store or ChromaVectorStore()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        limit = int(top_k if top_k is not None else settings.top_k)
        threshold = float(
            similarity_threshold
            if similarity_threshold is not None
            else settings.similarity_threshold
        )
        query_vector = self.embeddings.embed_query(query)
        raw = self.vector_store.query(
            query_vector, n_results=max(limit * 3, limit), document_ids=document_ids
        )
        ids = raw.get("ids") or [[]]
        documents = raw.get("documents") or [[]]
        metadatas = raw.get("metadatas") or [[]]
        distances = raw.get("distances") or [[]]
        results: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk_id, text, metadata, distance in zip(
            ids[0],
            documents[0],
            metadatas[0],
            distances[0],
        ):
            if chunk_id in seen or not text:
                continue
            seen.add(chunk_id)
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            if score < threshold:
                continue
            meta = dict(metadata or {})
            meta.setdefault("chunk_id", chunk_id)
            results.append(RetrievedChunk(text=text, score=round(score, 4), metadata=meta))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]
