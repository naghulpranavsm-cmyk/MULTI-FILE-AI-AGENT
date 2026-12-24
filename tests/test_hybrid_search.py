"""Phase 4 tests: BM25, Reciprocal Rank Fusion, hybrid retrieval, and reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from processors.registry import process_file
from rag.embeddings import EmbeddingEngine
from rag.hybrid_search import (
    BM25Index,
    CrossEncoderReranker,
    HybridRetriever,
    cosine_similarity,
    reciprocal_rank_fusion,
    tokenize,
)
from rag.rag_pipeline import RAGPipeline
from rag.retriever import RetrievedChunk
from rag.vector_store import ChromaVectorStore
from tests.conftest import make_sample


def test_tokenize_and_rrf_scoring() -> None:
    assert tokenize("Revenue_2024 grew 18%!") == ["revenue_2024", "grew", "18"]
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]], k=60)
    assert [item[0] for item in fused][:2] == ["a", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)


def test_bm25_index_keyword_ranking_and_filtering(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma")
    doc1 = process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf"))
    doc2 = process_file(make_sample(".docx", tmp_path, "Project_Requirements.docx"))
    pipeline = RAGPipeline(embeddings, store)
    pipeline.index_document(doc1)
    pipeline.index_document(doc2)

    bm25 = BM25Index(store)
    hits = bm25.search("supply chain delays", top_k=5)
    assert hits
    records = {item["id"]: item["metadata"] for item in store.get_all()}
    assert records[hits[0][0]]["filename"] == "Annual_Report.pdf"
    filtered = bm25.search("supply chain", top_k=5, document_ids=[doc2.document_id])
    assert all(records[chunk_id]["document_id"] == doc2.document_id for chunk_id, _ in filtered)
    assert bm25.search("   ") == []


def test_hybrid_retrieval_merges_sources_and_sets_metadata(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma")
    pipeline = RAGPipeline(embeddings, store)
    pipeline.index_document(process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf")))
    pipeline.index_document(process_file(make_sample(".xlsx", tmp_path, "Financial_Data.xlsx")))

    retriever = HybridRetriever(embeddings, store)
    results = retriever.retrieve("supply chain delays", top_k=4)
    assert results
    assert all("rrf_score" in item.metadata and "vector_similarity" in item.metadata for item in results)
    assert any(item.metadata.get("keyword_score", 0) > 0 for item in results)
    assert "Page" in results[0].citation
    assert retriever.retrieve("supply chain", similarity_threshold=0.999) == []
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)

    xlsx_id = next(
        record["metadata"]["document_id"]
        for record in store.get_all()
        if record["metadata"].get("filename") == "Financial_Data.xlsx"
    )
    only_xlsx = retriever.retrieve("Revenue", document_ids=[xlsx_id], similarity_threshold=0.0)
    assert only_xlsx and all(item.document_id == xlsx_id for item in only_xlsx)


class FakeReranker:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [1.0 if "Supply chain" in text else -1.0 for _, text in pairs]


def test_reranker_reorders_results_and_handles_failures(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma")
    pipeline = RAGPipeline(embeddings, store)
    pipeline.index_document(process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf")))
    reranker = CrossEncoderReranker()
    reranker._model = FakeReranker()  # type: ignore[assignment]
    retriever = HybridRetriever(embeddings, store, reranker=reranker)
    results = retriever.retrieve("Revenue growth", top_k=2, use_reranking=True, similarity_threshold=0.0)
    assert results
    assert "rerank_score" in results[0].metadata
    assert "Supply chain" in results[0].text

    chunks = [
        RetrievedChunk(text="a", score=0.5, metadata={"citation": "A"}),
        RetrievedChunk(text="b", score=0.4, metadata={"citation": "B"}),
    ]
    assert len(CrossEncoderReranker("nonexistent/model/for/test").rerank("q", chunks)) == 2
