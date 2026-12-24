"""Persistent ChromaDB vector store keyed by document/chunk metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import chromadb

from config.settings import settings
from rag.chunking import TextChunk
from utils.logging import get_logger

logger = get_logger("rag.vector_store")


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


class ChromaVectorStore:
    """Cosine-similarity collection backed by a persistent Chroma client."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str = "multi_file_documents",
    ) -> None:
        self.persist_dir = Path(persist_dir or settings.chroma_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client: chromadb.PersistentClient | None = None
        self._collection: chromadb.api.Collection | None = None

    @property
    def client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    @property
    def collection(self) -> chromadb.api.Collection:
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def upsert_chunks(self, chunks: Sequence[TextChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length.")
        if not chunks:
            return 0
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [_clean_metadata(chunk.metadata) for chunk in chunks]
        for start in range(0, len(chunks), 200):
            self.collection.upsert(
                ids=ids[start : start + 200],
                documents=documents[start : start + 200],
                embeddings=[list(e) for e in embeddings[start : start + 200]],
                metadatas=metadatas[start : start + 200],
            )
        logger.info("Upserted %d chunks into collection '%s'", len(chunks), self.collection_name)
        return len(chunks)

    def query(
        self,
        query_embedding: Sequence[float],
        *,
        n_results: int = 8,
        document_ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.count() == 0:
            return {"ids": [], "documents": [], "metadatas": [], "distances": []}
        filters: list[dict[str, Any]] = []
        if document_ids:
            filters.append({"document_id": {"$in": list(document_ids)}})
        if where:
            filters.append(where)
        where_clause: dict[str, Any] | None = None
        if len(filters) == 1:
            where_clause = filters[0]
        elif len(filters) > 1:
            where_clause = {"$and": filters}
        return self.collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(max(1, n_results), self.count()),
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

    def get_all(self, document_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []
        where = {"document_id": {"$in": list(document_ids)}} if document_ids else None
        result = self.collection.get(
            where=where, include=["documents", "metadatas", "embeddings"]
        )
        embeddings = result["embeddings"]
        if embeddings is None:
            embeddings = [None] * len(result["ids"])
        return [
            {
                "id": chunk_id,
                "text": text,
                "metadata": metadata or {},
                "embedding": embedding,
            }
            for chunk_id, text, metadata, embedding in zip(
                result["ids"],
                result["documents"],
                result["metadatas"],
                embeddings,
            )
        ]

    def delete_document(self, document_id: str) -> int:
        existing = self.collection.get(where={"document_id": document_id}, include=[])
        ids = existing["ids"]
        if ids:
            self.collection.delete(ids=ids)
        logger.info("Deleted %d chunks for document %s", len(ids), document_id)
        return len(ids)

    def document_ids(self) -> list[str]:
        result = self.collection.get(include=["metadatas"])
        return sorted({str(meta.get("document_id")) for meta in result["metadatas"] if meta and meta.get("document_id")})

    def count(self) -> int:
        return int(self.collection.count())

    def clear(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = None
