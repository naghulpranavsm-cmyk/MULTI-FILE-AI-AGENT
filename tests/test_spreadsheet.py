"""Phase 6 tests: safe Pandas spreadsheet analysis, charts, and tool integration."""

from __future__ import annotations

import base64
from pathlib import Path

from agent.tool_setup import build_tool_registry
from rag.embeddings import EmbeddingEngine
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import ChromaVectorStore
from tests.conftest import make_sample
from tools.charts import chart_from_analysis
from tools.data_analysis import SpreadsheetAnalyzer, load_dataframe


def test_safe_csv_loading_and_missing_values(tmp_path: Path) -> None:
    path = make_sample(".csv", tmp_path)
    frame, sheet = load_dataframe(path)
    assert sheet is None
    assert list(frame.columns) == ["Region", "Revenue", "Units"]
    assert frame["Units"].isna().sum() == 1
    assert frame["Revenue"].sum() == 3650


def test_safe_excel_loading_sheets_and_formula_protection(tmp_path: Path) -> None:
    path = make_sample(".xlsx", tmp_path)
    frame, sheet = load_dataframe(path, sheet_name="Revenue")
    assert sheet == "Revenue"
    assert len(frame) == 3
    assert frame["Revenue"].sum() == 3650
    assert "=SUM" not in frame.astype(str).to_string()
    costs, cost_sheet = load_dataframe(path, sheet_name="Costs")
    assert cost_sheet == "Costs" and costs["Cost"].sum() == 1510


def test_profile_and_statistics(tmp_path: Path) -> None:
    frame, _ = load_dataframe(make_sample(".csv", tmp_path))
    analyzer = SpreadsheetAnalyzer(frame, filename="Financial_Data.csv", document_id="abc")
    profile = analyzer.profile()
    assert profile["row_count"] == 3 and profile["column_count"] == 3
    assert profile["total_missing_values"] == 1
    assert "Revenue" in profile["numeric_columns"]
    assert "Region" in profile["categorical_columns"]
    stats = analyzer.statistics("Revenue")
    assert stats["numeric"]["Revenue"]["mean"] == 3650 / 3
    assert stats["source"]["calculated_analysis"] is True
    assert "Financial_Data.csv" in stats["source"]["citation"]
    all_stats = analyzer.statistics()
    assert "missing" in all_stats["categorical"]["Region"]
    assert analyzer.statistics("Unknown")["found"] is False


def test_aggregate_filter_compare_trend(tmp_path: Path) -> None:
    path = tmp_path / "sales.csv"
    path.write_text(
        "Period,Quarter,Region,Revenue,Cost\n"
        "1,Q1,North,1000,700\n2,Q2,North,1200,750\n"
        "3,Q1,South,1300,800\n4,Q2,South,1500,900\n",
        encoding="utf-8",
    )
    frame, _ = load_dataframe(path)
    analyzer = SpreadsheetAnalyzer(frame, filename="sales.csv")

    agg = analyzer.aggregate(group_by="Region", column="Revenue", function="sum")
    values = {row["Region"]: row["value"] for row in agg["rows"]}
    assert values == {"North": 2200, "South": 2800}

    filtered = analyzer.filter_rows([{"column": "Region", "operator": "eq", "value": "North"}])
    assert filtered["matched_rows"] == 2
    assert all(row["Region"] == "North" for row in filtered["rows"])

    diff = analyzer.compare_columns(column_a="Revenue", column_b="Cost", operation="difference")
    assert diff["paired_rows"] == 4
    assert diff["summary"]["mean"] == 462.5
    corr = analyzer.compare_columns(column_a="Revenue", column_b="Cost", operation="correlation")
    assert corr["correlation"] > 0.9

    trend = analyzer.trend(x_column="Period", y_column="Revenue")
    assert len(trend["points"]) == 4
    assert trend["direction"] == "increasing"
    assert trend["slope_basis"] == "Period"
    assert base64.b64decode(chart_from_analysis(agg)).startswith(b"\x89PNG")
    assert base64.b64decode(chart_from_analysis(trend)).startswith(b"\x89PNG")


def test_spreadsheet_tool_registry_integration(tmp_path: Path) -> None:
    path = make_sample(".xlsx", tmp_path, "Financial_Data.xlsx")
    entry = {
        "document_id": "sheet123",
        "filename": "Financial_Data.xlsx",
        "source_path": str(path),
        "file_type": "xlsx",
    }
    embeddings = EmbeddingEngine()
    registry = build_tool_registry(
        RAGPipeline(embeddings, ChromaVectorStore(tmp_path / "chroma")),
        document_provider=lambda: [entry],
    )
    result = registry.execute(
        "spreadsheet_analyzer",
        {"document_id": "sheet123", "sheet_name": "Revenue", "operation": "aggregate", "group_by": "Region", "column": "Revenue", "function": "sum"},
    )
    assert result.success
    assert {row["Region"]: row["value"] for row in result.output["rows"]}["North"] == 1200
    assert result.output["source"]["calculated_analysis"] is True
    assert "Sheet: Revenue" in result.output["source"]["citation"]

    bad = registry.execute("spreadsheet_analyzer", {"document_id": "sheet123", "operation": "aggregate", "column": "Nope"})
    assert bad.output["found"] is False
