"""Phase 7 tests: PDF/DOCX report rendering, evidence, and source references."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from pydantic import ValidationError

from agent.tool_setup import build_tool_registry
from processors.registry import process_file
from rag.embeddings import EmbeddingEngine
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import ChromaVectorStore
from tests.conftest import StaticLLM, make_sample
from tools.report_tool import ReportArgs, ReportContent, ReportGenerator


def _pipeline(tmp_path: Path, embeddings: EmbeddingEngine) -> RAGPipeline:
    pipeline = RAGPipeline(embeddings, ChromaVectorStore(tmp_path / "chroma"))
    pipeline.index_document(process_file(make_sample(".pdf", tmp_path, "Annual_Report.pdf")))
    return pipeline


def test_pdf_and_docx_report_generation(tmp_path: Path, embeddings: EmbeddingEngine) -> None:
    generator = ReportGenerator(_pipeline(tmp_path, embeddings))
    content = generator.build_content(
        ReportArgs(title="Financial Performance Review", focus="revenue growth")
    )
    assert content.sources
    assert "Annual_Report.pdf" in content.sources[0].citation
    pdf = generator.generate_pdf(content, tmp_path / "reports")
    docx = generator.generate_docx(content, tmp_path / "reports")
    assert pdf.is_file() and pdf.read_bytes().startswith(b"%PDF-")
    assert docx.is_file()
    word = Document(docx)
    text = "\n".join(p.text for p in word.paragraphs)
    assert "Financial Performance Review" in text
    assert "Annual_Report.pdf" in text


def test_report_includes_tables_and_calculated_labels(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    llm = StaticLLM("Revenue grew 18% [Annual_Report.pdf, Page 1].")
    generator = ReportGenerator(_pipeline(tmp_path, embeddings), llm=llm)
    tool_results = [
        {
            "tool": "spreadsheet_analyzer",
            "output": {
                "operation": "aggregate",
                "source": {"citation": "Financial_Data.csv, Sheet: Revenue", "calculated_analysis": True},
                "function": "sum",
                "column": "Revenue",
                "rows": [{"Region": "North", "value": 1200}, {"Region": "South", "value": 950}],
            },
        }
    ]
    content = generator.build_content(
        ReportArgs(title="Quarterly Analysis", narrative="Revenue grew 18% [1]."),
        tool_results=tool_results,
    )
    assert content.executive_summary == "Revenue grew 18% [1]."
    assert content.tables and content.tables[0].headers == ["Region", "value"]
    assert "calculated_analysis" not in content.executive_summary
    assert content.calculated_analyses
    pdf = generator.generate_pdf(content, tmp_path / "reports")
    assert pdf.stat().st_size > 1000
    docx = generator.generate_docx(content, tmp_path / "reports")
    assert len(Document(docx).tables) >= 1


def test_report_generator_tool_returns_downloadable_files(
    tmp_path: Path, embeddings: EmbeddingEngine
) -> None:
    registry = build_tool_registry(
        _pipeline(tmp_path, embeddings), output_dir=tmp_path / "out"
    )
    result = registry.execute(
        "report_generator", {"title": "Executive Brief", "format": "both"}
    )
    assert result.success
    assert result.output["generated"] is True
    assert {f["format"] for f in result.output["files"]} == {"pdf", "docx"}
    assert all(Path(f["path"]).is_file() for f in result.output["files"])
    assert result.citations and "Annual_Report.pdf" in result.citations[0]


def test_report_content_validation() -> None:
    try:
        ReportArgs(title="")
    except ValidationError:
        pass
    else:
        raise AssertionError("Empty title should fail validation")
    content = ReportContent(title="Test", executive_summary="Summary")
    assert content.sources == []
