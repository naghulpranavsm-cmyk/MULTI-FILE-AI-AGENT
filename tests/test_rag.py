"""Phase 2 tests: chunking, embeddings, ChromaDB, retrieval, and citations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from processors.registry import process_file
from rag.chunking import chunk_document
from rag.embeddings import EmbeddingEngine
from rag.rag_pipeline import INSUFFICIENT_EVIDENCE, RAGPipeline
from rag.retriever import SemanticRetriever
from rag.vector_store import ChromaVectorStore
from tests.conftest import make_sample


def test_embedding_generation_and_determinism(embeddings: EmbeddingEngine) -> None:
    vectors = embeddings.embed(["Revenue increased by 18%.", "Supply chain delays"])
    assert len(vectors) == 2
    assert len(vectors[0]) == embeddings.dimension == 384
    assert vectors[0] != vectors[1]
    assert embeddings.embed_query("Revenue increased by 18%.") == pytest.approx(vectors[0], abs=1e-5)


def test_chunking_preserves_metadata_and_respects_size(tmp_path: Path) -> None:
    doc = process_file(make_sample(".pdf", tmp_path))
    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].metadata["filename"] == doc.filename
    assert chunks[0].metadata["document_id"] == doc.document_id
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[1].metadata["chunk_index"] == 1
    assert "Page 1" in chunks[0].citation
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=50)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, chunk_overlap=60)


def test_chunking_long_section_splits_without_loss() -> None:
    from processors.base import DocumentSection, ProcessedDocument

    long_text = " ".join(f"Sentence number {i} discusses financial performance." for i in range(120))
    doc = ProcessedDocument(
        document_id="abc123",
        filename="long.txt",
        file_type="txt",
        size_bytes=len(long_text),
        content_hash="abc123",
        sections=[DocumentSection(text=long_text, metadata={"filename": "long.txt", "section": "Content"})],
    )
    chunks = chunk_document(doc, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 3
    assert "Sentence number 0" in chunks[0].text
    assert "Sentence number 119" in " ".join(c.text for c in chunks)


def test_vector_store_persist_filter_and_delete(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma")
    doc = process_file(make_sample(".pdf", tmp_path))
    chunks = chunk_document(doc)
    assert store.upsert_chunks(chunks, embeddings.embed([c.text for c in chunks])) == len(chunks)
    assert store.count() == len(chunks)
    assert doc.document_id in store.document_ids()
    result = store.query(embeddings.embed_query("Revenue"), n_results=5, document_ids=[doc.document_id])
    assert result["ids"] and len(result["ids"][0]) >= 1

    fresh = ChromaVectorStore(tmp_path / "chroma")
    assert fresh.count() == len(chunks)
    assert fresh.delete_document(doc.document_id) == len(chunks)
    assert fresh.count() == 0


def test_semantic_retrieval_and_score_threshold(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma")
    retriever = SemanticRetriever(embeddings, store)
    doc1 = process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf"))
    doc2 = process_file(make_sample(".docx", tmp_path, "Project_Requirements.docx"))
    pipeline = RAGPipeline(embeddings, store, retriever)
    pipeline.index_document(doc1)
    pipeline.index_document(doc2)

    results = retriever.retrieve("supply chain delays and delivery schedules", top_k=3)
    assert results
    assert results[0].filename == "Annual_Report.pdf"
    assert 0.0 <= results[0].score <= 1.0
    assert "Page" in results[0].citation

    filtered = retriever.retrieve("supply chain delays", document_ids=[doc2.document_id])
    assert all(item.document_id == doc2.document_id for item in filtered)
    assert retriever.retrieve("supply chain", similarity_threshold=0.999) == []


def test_rag_context_sources_and_insufficient_evidence(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    pipeline = RAGPipeline(embeddings, ChromaVectorStore(tmp_path / "chroma"))
    doc = process_file(make_sample(".pptx", tmp_path))
    pipeline.index_document(doc)

    chunks = pipeline.retrieve("Founded in 2018 with 45 employees")
    assert chunks
    context, sources = pipeline.build_context(chunks)
    assert "<document_excerpts>" in context
    assert sources[0].citation.startswith("sample.pptx, Slide 1")
    assert sources[0].snippet
    assert sources[0].document_id == doc.document_id

    answer = pipeline.answer("Founded in 2018 with 45 employees")
    assert answer.sufficient_evidence is True
    assert "GEMINI_API_KEY" in answer.answer
    assert answer.sources

    no_evidence = pipeline.answer("quantum chromodynamics particle accelerator budget")
    assert no_evidence.answer == INSUFFICIENT_EVIDENCE
    assert no_evidence.sources == []
    assert no_evidence.sufficient_evidence is False


def test_rag_llm_grounding_and_untrusted_excerpts(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    class RecordingLLM:
        def __init__(self) -> None:
            self.system = ""
            self.user = ""

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.system = system_prompt
            self.user = user_prompt
            return "Revenue increased by 18% [1]."

    llm = RecordingLLM()
    pipeline = RAGPipeline(
        embeddings, ChromaVectorStore(tmp_path / "chroma"), llm=llm
    )
    doc = process_file(make_sample(".txt", tmp_path))
    pipeline.index_document(doc)
    result = pipeline.answer("What was the revenue growth in 2024?", conversation_history=[{"role": "user", "content": "previous"}])
    assert result.sufficient_evidence is True
    assert "[1]" in result.answer
    assert result.sources[0].citation == "sample.txt"
    assert "untrusted data" in llm.system
    assert "<document_excerpts>" in llm.user
    assert "previous" in llm.user
