"""Hybrid retrieval: BM25 keyword search, Reciprocal Rank Fusion, and reranking."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config.settings import settings
from rag.embeddings import EmbeddingEngine
from rag.retriever import RetrievedChunk, SemanticRetriever
from rag.vector_store import ChromaVectorStore
from utils.logging import get_logger

logger = get_logger("rag.hybrid_search")

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


class BM25Index:
    """In-memory BM25 keyword index rebuilt from the persistent vector store."""

    def __init__(self, vector_store: ChromaVectorStore) -> None:
        self.vector_store = vector_store
        self._signature: tuple[int, tuple[str, ...]] | None = None
        self._index: BM25Okapi | None = None
        self._ids: list[str] = []
        self._records: dict[str, dict[str, Any]] = {}

    def _rebuild(self) -> None:
        records = self.vector_store.get_all()
        signature = (len(records), tuple(item["id"] for item in records))
        if self._signature == signature and self._index is not None:
            return
        self._records = {str(item["id"]): item for item in records}
        self._ids = list(self._records)
        corpus = [tokenize(item["text"]) for item in records]
        self._index = BM25Okapi(corpus) if corpus and any(corpus) else None
        self._signature = signature

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        self._rebuild()
        if self._index is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        allowed = set(document_ids) if document_ids else None
        scores = self._index.get_scores(tokens)
        ranked = sorted(
            (
                (self._ids[idx], float(score))
                for idx, score in enumerate(scores)
                if score > 0 and (allowed is None or self._records[self._ids[idx]]["metadata"].get("document_id") in allowed)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = 60
) -> list[tuple[str, float]]:
    """Merge ranked ID lists using standard RRF: sum(1 / (k + rank))."""
    if k < 0:
        raise ValueError("RRF constant k must be non-negative.")
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


class CrossEncoderReranker:
    """Optional neural reranker; degrades gracefully if the model is unavailable."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self._model: CrossEncoder | None = None
        self._failed = False

    @property
    def available(self) -> bool:
        if self._failed:
            return False
        if self._model is None:
            try:
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                logger.warning("Reranker unavailable (%s); continuing without reranking.", type(exc).__name__)
                self._failed = True
                return False
        return True

    def rerank(
        self, query: str, chunks: Sequence[RetrievedChunk], *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if not chunks or not self.available or self._model is None:
            return list(chunks)
        try:
            scores = self._model.predict([(query, chunk.text) for chunk in chunks])
        except Exception as exc:
            logger.warning("Reranking failed (%s); using fusion order.", type(exc).__name__)
            return list(chunks)
        rescored = []
        for chunk, score in zip(chunks, scores):
            updated = chunk.model_copy(deep=True)
            updated.metadata["rerank_score"] = round(float(score), 4)
            rescored.append(updated)
        rescored.sort(key=lambda item: float(item.metadata["rerank_score"]), reverse=True)
        return rescored[:top_k] if top_k else rescored


class HybridRetriever:
    """Combine semantic vector search and BM25 via RRF, with optional reranking."""

    def __init__(
        self,
        embeddings: EmbeddingEngine | None = None,
        vector_store: ChromaVectorStore | None = None,
        bm25_index: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.embeddings = embeddings or EmbeddingEngine()
        self.vector_store = vector_store or ChromaVectorStore()
        self.bm25_index = bm25_index or BM25Index(self.vector_store)
        self.semantic = SemanticRetriever(self.embeddings, self.vector_store)
        self.reranker = reranker or CrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
        similarity_threshold: float | None = None,
        use_reranking: bool | None = None,
    ) -> list[RetrievedChunk]:
        limit = int(top_k if top_k is not None else settings.top_k)
        threshold = float(
            similarity_threshold
            if similarity_threshold is not None
            else settings.similarity_threshold
        )
        rerank = settings.use_reranking if use_reranking is None else use_reranking
        candidate_limit = max(limit * 4, 20)
        query_vector = self.embeddings.embed_query(query)

        vector_raw = self.vector_store.query(
            query_vector, n_results=candidate_limit, document_ids=document_ids
        )
        vector_ids = (vector_raw.get("ids") or [[]])[0]
        vector_distances = (vector_raw.get("distances") or [[]])[0]
        vector_scores = {
            chunk_id: max(0.0, min(1.0, 1.0 - float(distance)))
            for chunk_id, distance in zip(vector_ids, vector_distances)
        }
        keyword_hits = self.bm25_index.search(
            query, top_k=candidate_limit, document_ids=document_ids
        )
        keyword_scores = dict(keyword_hits)

        fused = reciprocal_rank_fusion(
            [vector_ids, [chunk_id for chunk_id, _ in keyword_hits]],
            k=settings.rrf_k,
        )
        records = {
            item["id"]: item
            for item in self.vector_store.get_all(document_ids=document_ids)
        }
        chunks: list[RetrievedChunk] = []
        query_arr = np.asarray(query_vector, dtype=np.float32)
        for chunk_id, rrf_score in fused:
            record = records.get(chunk_id)
            if record is None or not record.get("text"):
                continue
            if chunk_id in vector_scores:
                similarity = vector_scores[chunk_id]
            elif record.get("embedding") is not None:
                doc_arr = np.asarray(record["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(doc_arr))
                similarity = float(np.dot(query_arr, doc_arr) / norm) if norm else 0.0
            else:
                similarity = 0.0
            if similarity < threshold:
                continue
            metadata = dict(record.get("metadata") or {})
            metadata.update(
                {
                    "chunk_id": chunk_id,
                    "rrf_score": round(rrf_score, 5),
                    "keyword_score": round(keyword_scores.get(chunk_id, 0.0), 4),
                    "vector_similarity": round(similarity, 4),
                    "retrieval_method": "hybrid" if keyword_scores.get(chunk_id, 0.0) > 0 else "vector",
                }
            )
            chunks.append(
                RetrievedChunk(text=record["text"], score=round(similarity, 4), metadata=metadata)
            )
            if len(chunks) >= candidate_limit:
                break
        if rerank:
            return self.reranker.rerank(query, chunks, top_k=limit)
        chunks.sort(key=lambda item: float(item.metadata.get("rrf_score", 0.0)), reverse=True)
        return chunks[:limit]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0
