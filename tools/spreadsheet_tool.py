"""Tool 4: safe Pandas-based spreadsheet analysis for CSV and Excel files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from tools.data_analysis import (
    AggregationFunction,
    AnalysisOperation,
    FilterOperator,
    SpreadsheetAnalyzer,
    load_dataframe,
)
from utils.security import validate_positive_int


class FilterSpec(BaseModel):
    column: str
    operator: FilterOperator = "eq"
    value: str | int | float


class AnalysisArgs(BaseModel):
    document_id: str = Field(..., description="ID of the uploaded CSV or XLSX document.")
    sheet_name: str | None = Field(default=None, description="Excel sheet name (optional).")
    operation: AnalysisOperation = Field(default="profile", description="Analysis to perform.")
    column: str | None = Field(default=None, description="Target column for statistics or aggregation.")
    group_by: str | None = Field(default=None, description="Column to group by for aggregation.")
    function: AggregationFunction = Field(default="sum", description="Aggregation function.")
    filters: list[FilterSpec] = Field(default_factory=list, description="Row filters.")
    column_a: str | None = Field(default=None, description="First column for comparison.")
    column_b: str | None = Field(default=None, description="Second column for comparison.")
    comparison: str = Field(default="difference", description="difference, ratio, or correlation.")
    x_column: str | None = Field(default=None, description="X column for trend analysis.")
    y_column: str | None = Field(default=None, description="Y column for trend analysis.")
    limit: int = Field(default=50, ge=1, le=500, description="Row limit for filter results.")


class SpreadsheetAnalysisTool:
    def __init__(self, document_provider: Callable[[], list[dict[str, Any]]]) -> None:
        self.document_provider = document_provider

    @property
    def args_schema(self) -> type[BaseModel]:
        return AnalysisArgs

    @property
    def name(self) -> str:
        return "spreadsheet_analyzer"

    @property
    def description(self) -> str:
        return (
            "Analyze an uploaded CSV or Excel dataset using safe Pandas operations: profile columns, "
            "descriptive statistics, aggregations/grouping, row filtering, numerical column comparison, "
            "and trend analysis. Returns calculated results with dataset source attribution."
        )

    def run(self, **kwargs: Any) -> dict[str, Any]:
        args = AnalysisArgs.model_validate(kwargs)
        entry = next(
            (
                item
                for item in self.document_provider()
                if item.get("document_id") == args.document_id
            ),
            None,
        )
        if entry is None:
            return {"found": False, "error": f"Document '{args.document_id}' not found."}
        source_path = Path(str(entry.get("source_path", "")))
        if not source_path.is_file():
            return {"found": False, "error": "Original spreadsheet file is no longer available."}
        frame, active_sheet = load_dataframe(source_path, sheet_name=args.sheet_name)
        analyzer = SpreadsheetAnalyzer(
            frame,
            filename=str(entry.get("filename", source_path.name)),
            document_id=args.document_id,
            sheet_name=active_sheet,
        )
        if frame.empty:
            return analyzer._error("Spreadsheet contains no data rows.")

        if args.operation == "profile":
            return analyzer.profile()
        if args.operation == "statistics":
            return analyzer.statistics(args.column)
        if args.operation == "aggregate":
            if not args.column:
                return analyzer._error("'column' is required for aggregation.")
            return analyzer.aggregate(group_by=args.group_by, column=args.column, function=args.function)
        if args.operation == "filter":
            return analyzer.filter_rows(
                [item.model_dump() for item in args.filters],
                limit=validate_positive_int(args.limit, name="limit", maximum=500),
            )
        if args.operation == "compare":
            if not args.column_a or not args.column_b:
                return analyzer._error("'column_a' and 'column_b' are required for comparison.")
            comparison = args.comparison if args.comparison in {"difference", "ratio", "correlation"} else "difference"
            return analyzer.compare_columns(
                column_a=args.column_a, column_b=args.column_b, operation=comparison  # type: ignore[arg-type]
            )
        if args.operation == "trend":
            if not args.x_column or not args.y_column:
                return analyzer._error("'x_column' and 'y_column' are required for trend analysis.")
            return analyzer.trend(x_column=args.x_column, y_column=args.y_column)
        return analyzer._error(f"Unsupported operation '{args.operation}'.")
