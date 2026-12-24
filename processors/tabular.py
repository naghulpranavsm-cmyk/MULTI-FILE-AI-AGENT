"""Shared safe tabular text rendering used by CSV and Excel processors."""

from __future__ import annotations

from typing import Any

import pandas as pd

from processors.base import DocumentSection

ROW_BATCH_SIZE = 25


def _format_value(value: Any) -> str:
    if value is None:
        return "(missing)"
    try:
        if pd.isna(value):
            return "(missing)"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text else "(missing)"


def tabular_sections(
    dataframe: pd.DataFrame,
    *,
    filename: str,
    file_type: str,
    sheet_name: str | None = None,
    row_offset: int = 1,
) -> list[DocumentSection]:
    """Convert a DataFrame into overview + row-batch sections with source metadata."""
    base_meta: dict[str, Any] = {
        "filename": filename,
        "file_type": file_type,
        "sheet_name": sheet_name,
        "section": sheet_name or "Dataset",
    }
    columns = [str(col).strip() or f"Column {idx + 1}" for idx, col in enumerate(dataframe.columns)]
    if not columns:
        return []

    missing = {col: int(dataframe.iloc[:, idx].isna().sum()) for idx, col in enumerate(columns)}
    overview_lines = [
        f"Dataset: {filename}" + (f" | Sheet: {sheet_name}" if sheet_name else ""),
        f"Rows: {len(dataframe)} | Columns: {len(columns)}",
        "Columns: " + ", ".join(columns),
        "Missing values: " + ", ".join(f"{col}={count}" for col, count in missing.items()),
    ]
    sections = [
        DocumentSection(text="\n".join(overview_lines), metadata={**base_meta, "section": "Dataset Overview"})
    ]

    for start in range(0, len(dataframe), ROW_BATCH_SIZE):
        end = min(start + ROW_BATCH_SIZE, len(dataframe))
        lines = [" | ".join(columns)]
        for position in range(start, end):
            row_num = row_offset + position
            values = [_format_value(v) for v in dataframe.iloc[position].tolist()]
            lines.append(f"Row {row_num}: " + " | ".join(values))
        sections.append(
            DocumentSection(
                text="\n".join(lines),
                metadata={
                    **base_meta,
                    "section": sheet_name or "Data Rows",
                    "row_range": f"{row_offset + start}-{row_offset + end - 1}",
                    "row_start": row_offset + start,
                    "row_end": row_offset + end - 1,
                },
            )
        )
    return sections
