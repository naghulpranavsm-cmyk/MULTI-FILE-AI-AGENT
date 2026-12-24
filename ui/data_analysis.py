"""Interactive CSV and Excel analysis with deterministic statistics and charts."""

from __future__ import annotations

import base64
from typing import Any

import pandas as pd
import streamlit as st
from openpyxl import load_workbook

from tools.charts import chart_from_analysis
from tools.data_analysis import load_dataframe
from ui import components
from ui.services import AppServices


def _spreadsheets(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [d for d in documents if str(d.get("file_type", "")).lower() in {"csv", "xlsx"}]


def _sheet_names(path: Any) -> list[str | None]:
    if str(path).lower().endswith(".xlsx"):
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return list(workbook.sheetnames)
        finally:
            workbook.close()
    return [None]


def _render_chart(analysis: dict[str, Any]) -> None:
    encoded = chart_from_analysis(analysis)
    if not encoded:
        return
    st.image(base64.b64decode(encoded), use_container_width=True, caption="Calculated visualization")


def _download_rows(analysis: dict[str, Any], filename: str) -> None:
    rows = analysis.get("rows") or analysis.get("points") or []
    if rows:
        st.download_button(
            "Download result CSV",
            data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
        )


def render(services: AppServices) -> None:
    components.header(
        "Spreadsheet Analysis",
        "Safe Pandas profiling, statistics, aggregation, filtering, comparison, and trend analysis for CSV and Excel files.",
    )
    sheets = _spreadsheets(services.documents)
    if not sheets:
        components.empty_state("Upload a CSV or XLSX file in the Document Library to analyze tabular data.")
        return

    options = {
        f"{d.get('filename')} · {str(d.get('document_id', ''))[:8]}": str(d.get("document_id"))
        for d in sheets
    }
    choice = st.selectbox("Dataset", list(options), key="dataset_choice")
    document_id = options[choice]
    entry = services.registry.get_document(document_id)
    path = entry.get("source_path") if entry else None
    if not path:
        st.error("Source file is no longer available.")
        return
    available_sheets = _sheet_names(path)
    sheet_name = st.selectbox("Sheet", available_sheets, key="dataset_sheet") if len(available_sheets) > 1 else available_sheets[0]

    try:
        frame, active_sheet = load_dataframe(path, sheet_name=sheet_name)
    except Exception as exc:
        st.error(f"Could not load spreadsheet: {exc}")
        return
    columns = [str(column) for column in frame.columns]
    numeric = [str(column) for column in frame.select_dtypes(include="number").columns]
    st.caption(f"{len(frame):,} rows · {len(columns)} columns · sheet: {active_sheet or 'CSV'}")
    with st.expander("Preview dataset"):
        st.dataframe(frame.head(50), use_container_width=True, hide_index=True)

    operation = st.selectbox(
        "Analysis operation",
        ["profile", "statistics", "aggregate", "filter", "compare", "trend"],
        key="analysis_operation",
    )
    args: dict[str, Any] = {"document_id": document_id, "sheet_name": active_sheet, "operation": operation}

    if operation == "statistics":
        args["column"] = st.selectbox("Column", ["All columns"] + columns, key="stat_column")
        if args["column"] == "All columns":
            args["column"] = None
    elif operation == "aggregate":
        args["column"] = st.selectbox("Numeric column", numeric or columns, key="agg_column")
        args["group_by"] = st.selectbox("Group by", ["None"] + columns, key="agg_group")
        if args["group_by"] == "None":
            args["group_by"] = None
        args["function"] = st.selectbox("Function", ["sum", "mean", "median", "min", "max", "count", "std"], key="agg_function")
    elif operation == "filter":
        filter_column = st.selectbox("Column", columns, key="filter_column")
        operator = st.selectbox("Operator", ["eq", "ne", "gt", "gte", "lt", "lte", "contains"], key="filter_operator")
        value = st.text_input("Value", key="filter_value")
        args["filters"] = [{"column": filter_column, "operator": operator, "value": value}]
        args["limit"] = st.slider("Row limit", 1, 200, 50, key="filter_limit")
    elif operation == "compare":
        args["column_a"] = st.selectbox("Column A", numeric or columns, key="compare_a")
        args["column_b"] = st.selectbox("Column B", numeric or columns, key="compare_b")
        args["comparison"] = st.selectbox("Comparison", ["difference", "ratio", "correlation"], key="compare_mode")
    elif operation == "trend":
        args["x_column"] = st.selectbox("X column", columns, key="trend_x")
        args["y_column"] = st.selectbox("Y column", numeric or columns, key="trend_y")

    if st.button("Run analysis", type="primary", key="run_analysis"):
        result = services.tool_registry.execute("spreadsheet_analyzer", args)
        analysis = result.output
        if not result.success or not analysis.get("found"):
            st.error(str(analysis.get("error") or result.error))
            return
        st.success(f"Calculated analysis · source: {analysis.get('source', {}).get('citation', 'dataset')}")
        if operation == "profile":
            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", analysis.get("row_count", 0))
            col2.metric("Columns", analysis.get("column_count", 0))
            col3.metric("Missing values", analysis.get("total_missing_values", 0))
            components.show_table(analysis.get("columns", []), title="Column profile")
        elif operation == "statistics":
            for group in ("numeric", "categorical"):
                values = analysis.get(group) or {}
                if values:
                    rows = [{"column": name, **stats} for name, stats in values.items()]
                    components.show_table(rows, title=group.title() + " statistics")
        elif operation == "aggregate":
            components.show_table(analysis.get("rows", []), title="Aggregation result")
            _render_chart(analysis)
            _download_rows(analysis, "aggregation_result.csv")
        elif operation == "filter":
            st.caption(f"Matched {analysis.get('matched_rows', 0)} row(s)")
            components.show_table(analysis.get("rows", []), title="Filtered rows")
            _download_rows(analysis, "filtered_rows.csv")
        elif operation == "compare":
            st.json({k: v for k, v in analysis.items() if k != "source"})
        elif operation == "trend":
            st.json({k: v for k, v in analysis.items() if k not in {"source", "points"}})
            components.show_table(analysis.get("points", []), title="Trend points")
            _render_chart(analysis)
            _download_rows(analysis, "trend_points.csv")
        with st.expander("Raw analysis JSON"):
            st.json(analysis)
