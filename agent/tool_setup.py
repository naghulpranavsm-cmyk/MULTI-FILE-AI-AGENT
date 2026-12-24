"""Factory assembling the agent's tool registry from available services."""

from __future__ import annotations

from typing import Any, Callable

from agent.llm_client import LLMBackend
from agent.tool_registry import ToolRegistry
from rag.rag_pipeline import RAGPipeline
from tools.compare_tool import DocumentComparisonTool
from tools.extraction_tool import InformationExtractionTool
from tools.report_tool import ReportGeneratorTool
from tools.search_tool import DocumentSearchTool
from tools.spreadsheet_tool import SpreadsheetAnalysisTool
from tools.summarize_tool import DocumentSummarizer


def build_tool_registry(
    pipeline: RAGPipeline,
    *,
    llm: LLMBackend | None = None,
    document_provider: Callable[[], list[dict[str, Any]]] | None = None,
    tool_results_provider: Callable[[], list[dict[str, Any]]] | None = None,
    output_dir: Any = None,
    **services: Any,
) -> ToolRegistry:
    """Register deterministic and LLM-coordinated tools."""
    registry = ToolRegistry()
    tools = [
        DocumentSearchTool(pipeline),
        DocumentSummarizer(pipeline, llm=llm),
        DocumentComparisonTool(pipeline, llm=llm),
        InformationExtractionTool(pipeline, llm=llm),
        SpreadsheetAnalysisTool(document_provider or (lambda: [])),
        ReportGeneratorTool(
            pipeline,
            llm=llm,
            output_dir=output_dir,
            history_provider=tool_results_provider or (lambda: []),
        ),
    ]
    categories = {
        "document_search": "retrieval",
        "document_summarizer": "summarization",
        "spreadsheet_analyzer": "data_analysis",
        "report_generator": "reporting",
    }
    for tool in tools:
        registry.register(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            func=tool.run,
            category=categories.get(tool.name, "intelligence"),
        )
    return registry
