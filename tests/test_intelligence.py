"""Phase 5 tests: summarization, comparison, and structured extraction tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.task_planner import TaskPlanner
from agent.tool_setup import build_tool_registry
from processors.registry import process_file
from rag.embeddings import EmbeddingEngine
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import ChromaVectorStore
from tests.conftest import StaticLLM, make_sample


@pytest.fixture
def intelligence_pipeline(tmp_path: Path, embeddings: EmbeddingEngine) -> tuple[RAGPipeline, list[str]]:
    pipeline = RAGPipeline(embeddings, ChromaVectorStore(tmp_path / "chroma"))
    docs = [
        pipeline.index_document(process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf"))),
        pipeline.index_document(process_file(make_sample(".docx", tmp_path, "Project_Requirements.docx"))),
    ]
    del docs
    return pipeline, pipeline.indexed_document_ids()


def test_summarizer_with_llm_and_citations(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    pdf_id = next(
        record["metadata"]["document_id"]
        for record in pipeline.vector_store.get_all()
        if record["metadata"].get("filename") == "Annual_Report.pdf"
    )
    llm = StaticLLM("Revenue grew 18% [Annual_Report.pdf, Page 1].")
    result = build_tool_registry(pipeline, llm=llm).execute(
        "document_summarizer", {"style": "short", "document_ids": [pdf_id]}
    )
    assert result.success
    assert "Revenue grew 18%" in result.output["summary"]
    assert result.citations
    assert "Annual_Report.pdf" in result.citations[0]
    assert "untrusted" in llm.system


def test_summarizer_extractive_key_points_offline(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    result = build_tool_registry(pipeline).execute(
        "document_summarizer", {"style": "key_points", "document_ids": [doc_ids[0]]}
    )
    assert result.success
    assert result.output["method"] == "extractive"
    assert result.output["summary"].startswith("- ")
    assert result.citations


def test_comparison_deterministic_profile(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    result = build_tool_registry(pipeline).execute(
        "document_comparison", {"document_ids": doc_ids[:2]}
    )
    assert result.success
    assert result.output["method"] == "deterministic_profile"
    assert result.output["similarities"] or result.output["differences"]
    assert len(result.output["important_findings"]) == 2
    assert result.citations
    assert "GEMINI_API_KEY" in result.output["missing_information"][0]["statement"]


def test_comparison_structured_llm_result(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    payload = {
        "similarities": [{"statement": "Both mention reporting.", "citations": ["Annual_Report.pdf, Page 1", "Project_Requirements.docx, Document Body"]}],
        "differences": [{"statement": "Only one contains financial figures.", "citations": ["Annual_Report.pdf, Page 1"]}],
        "conflicts": [],
        "missing_information": [],
        "important_findings": [{"statement": "Revenue grew 18%.", "citations": ["Annual_Report.pdf, Page 1"]}],
        "narrative": "Comparison narrative.",
    }
    llm = StaticLLM(json.dumps(payload))
    result = build_tool_registry(pipeline, llm=llm).execute(
        "document_comparison", {"document_ids": doc_ids[:2], "focus": "financial performance"}
    )
    assert result.success
    assert len(result.output["similarities"]) == 1
    assert result.output["narrative"] == "Comparison narrative."
    assert result.citations
    assert "financial performance" in llm.user


def test_comparison_rejects_single_document(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    result = build_tool_registry(pipeline).execute(
        "document_comparison", {"document_ids": [doc_ids[0]]}
    )
    assert result.success is False
    assert "Invalid arguments" in result.error


def test_extraction_deterministic_and_llm_structured(
    intelligence_pipeline: tuple[RAGPipeline, list[str]]
) -> None:
    pipeline, doc_ids = intelligence_pipeline
    by_name = {
        record["metadata"]["filename"]: record["metadata"]["document_id"]
        for record in pipeline.vector_store.get_all()
    }
    offline = build_tool_registry(pipeline).execute(
        "information_extraction", {"document_ids": [by_name["Annual_Report.pdf"]]}
    )
    assert offline.success
    assert offline.output["method"] == "deterministic_regex"
    assert any("18" in item["value"] for item in offline.output["extracted"]["financial_figures"])
    assert offline.citations

    payload = {
        "dates": [{"value": "2026-03-01", "citation": "Project_Requirements.docx, Table 1, Rows 1-2", "context": "Deadline"}],
        "objectives": [{"value": "Multi-document retrieval", "citation": "Project_Requirements.docx, Objectives", "context": "Enable"}],
    }
    llm = StaticLLM(json.dumps(payload))
    structured = build_tool_registry(pipeline, llm=llm).execute(
        "information_extraction", {"document_ids": [by_name["Project_Requirements.docx"]], "categories": ["dates", "objectives"]}
    )
    assert structured.success
    assert structured.output["method"] == "llm_structured"
    assert structured.output["extracted"]["dates"][0]["value"] == "2026-03-01"
    assert structured.citations


def test_planner_includes_intelligence_tools() -> None:
    planner = TaskPlanner(["document_search", "document_summarizer", "document_comparison", "information_extraction", "report_generator"])
    docs = [
        {"document_id": "a", "filename": "A.pdf", "file_type": "pdf"},
        {"document_id": "b", "filename": "B.pdf", "file_type": "pdf"},
    ]
    compare_plan = planner.plan("Compare A.pdf and B.pdf", docs)
    assert "document_comparison" in [step.tool for step in compare_plan.steps]
    extract_plan = planner.plan("Extract dates and financial figures", docs)
    assert "information_extraction" in [step.tool for step in extract_plan.steps]
    summary_plan = planner.plan("Summarize A.pdf", docs)
    assert "document_summarizer" in [step.tool for step in summary_plan.steps]
