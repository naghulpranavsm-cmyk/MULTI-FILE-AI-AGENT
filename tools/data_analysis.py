"""Safe, deterministic Pandas analysis engine for CSV and Excel datasets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from processors.base import DocumentValidationError, sanitize_filename
from utils.security import validate_positive_int

AggregationFunction = Literal["sum", "mean", "median", "min", "max", "count", "std"]
FilterOperator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains"]
AnalysisOperation = Literal["profile", "statistics", "aggregate", "filter", "compare", "trend"]

_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _is_formula_like(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(_FORMULA_PREFIXES)


def safe_numeric(series: pd.Series) -> pd.Series:
    """Coerce to numeric without evaluating spreadsheet formulas or arbitrary code."""
    cleaned = series.map(lambda value: None if _is_formula_like(value) else value)
    return pd.to_numeric(cleaned, errors="coerce")


def load_dataframe(path: Path, *, sheet_name: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Load a CSV or XLSX into a DataFrame, never evaluating formulas."""
    ext = path.suffix.lower()
    if ext == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=True, on_bad_lines="skip")
        for column in frame.columns:
            numeric = safe_numeric(frame[column])
            if numeric.notna().sum() > 0:
                frame[column] = numeric
        return frame, None
    if ext == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            target = sheet_name or workbook.sheetnames[0]
            if target not in workbook.sheetnames:
                raise DocumentValidationError(
                    f"Sheet '{target}' not found. Available sheets: {', '.join(workbook.sheetnames)}"
                )
            rows = [
                list(row)
                for row in workbook[target].iter_rows(values_only=True)
                if any(cell is not None and str(cell).strip() for cell in row)
            ]
        finally:
            workbook.close()
        if not rows:
            return pd.DataFrame(), target
        headers = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
        headers = [header or f"Column {idx + 1}" for idx, header in enumerate(headers)]
        width = len(headers)
        data = [
            (list(row)[:width] + [None] * max(0, width - len(list(row)))) for row in rows[1:]
        ]
        frame = pd.DataFrame(data, columns=headers)
        for column in frame.columns:
            numeric = safe_numeric(frame[column])
            if numeric.notna().sum() > 0:
                frame[column] = numeric
        return frame, target
    raise DocumentValidationError(f"Unsupported spreadsheet format: {ext}")


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float, str, bool)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    return str(value)


class SpreadsheetAnalyzer:
    """Deterministic statistics, aggregation, filtering, comparison, and trends."""

    def __init__(self, frame: pd.DataFrame, *, filename: str = "", document_id: str = "", sheet_name: str | None = None) -> None:
        self.frame = frame.copy()
        self.filename = sanitize_filename(filename)
        self.document_id = document_id
        self.sheet_name = sheet_name

    def _source(self, calculated: bool = False) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "document_id": self.document_id,
            "sheet_name": self.sheet_name,
            "calculated_analysis": calculated,
            "citation": f"{self.filename}, Sheet: {self.sheet_name}" if self.sheet_name else self.filename,
        }

    def _error(self, message: str) -> dict[str, Any]:
        return {"found": False, "error": message, "source": self._source()}

    def profile(self) -> dict[str, Any]:
        columns: list[dict[str, Any]] = []
        for column in self.frame.columns:
            series = self.frame[column]
            null_count = int(series.isna().sum())
            numeric = pd.api.types.is_numeric_dtype(series)
            columns.append(
                {
                    "name": str(column),
                    "dtype": str(series.dtype),
                    "is_numeric": bool(numeric),
                    "non_null": int(series.notna().sum()),
                    "missing": null_count,
                    "missing_pct": round(100.0 * null_count / max(1, len(series)), 2),
                    "unique": int(series.nunique(dropna=True)),
                    "sample_values": [_json_safe(v) for v in series.dropna().head(5).tolist()],
                }
            )
        return {
            "found": True,
            "operation": "profile",
            "source": self._source(),
            "row_count": int(len(self.frame)),
            "column_count": int(len(self.frame.columns)),
            "columns": columns,
            "numeric_columns": [c["name"] for c in columns if c["is_numeric"]],
            "categorical_columns": [c["name"] for c in columns if not c["is_numeric"]],
            "total_missing_values": sum(c["missing"] for c in columns),
        }

    def statistics(self, column: str | None = None) -> dict[str, Any]:
        columns = [column] if column else list(self.frame.columns)
        missing = [c for c in columns if c not in self.frame.columns]
        if missing:
            return self._error(f"Column(s) not found: {', '.join(missing)}")
        numeric_stats: dict[str, Any] = {}
        categorical_stats: dict[str, Any] = {}
        for name in columns:
            series = self.frame[name]
            if pd.api.types.is_numeric_dtype(series) and series.notna().any():
                desc = series.describe().to_dict()
                numeric_stats[str(name)] = {
                    key: _json_safe(value) for key, value in desc.items()
                } | {"missing": int(series.isna().sum())}
            else:
                counts = series.dropna().astype(str).value_counts().head(10).to_dict()
                categorical_stats[str(name)] = {
                    "top_values": {str(k): int(v) for k, v in counts.items()},
                    "missing": int(series.isna().sum()),
                    "unique": int(series.nunique(dropna=True)),
                }
        return {
            "found": True,
            "operation": "statistics",
            "source": self._source(calculated=True),
            "numeric": numeric_stats,
            "categorical": categorical_stats,
        }

    def aggregate(
        self, *, group_by: str | None, column: str, function: AggregationFunction = "sum"
    ) -> dict[str, Any]:
        if column not in self.frame.columns:
            return self._error(f"Column '{column}' not found.")
        if group_by and group_by not in self.frame.columns:
            return self._error(f"Group column '{group_by}' not found.")
        series = safe_numeric(self.frame[column]) if function != "count" else self.frame[column]
        working = self.frame.assign(__value__=series)
        if group_by:
            grouped = working.groupby(group_by, dropna=False)["__value__"]
        else:
            grouped = working["__value__"].to_frame().assign(__all__="All rows").groupby("__all__")["__value__"]
        try:
            result = getattr(grouped, function)()
        except (AttributeError, TypeError) as exc:
            return self._error(f"Aggregation '{function}' failed: {exc}")
        rows = [
            {
                (group_by or "scope"): _json_safe(key),
                "function": function,
                "column": column,
                "value": _json_safe(value),
            }
            for key, value in result.items()
        ]
        return {
            "found": True,
            "operation": "aggregate",
            "source": self._source(calculated=True),
            "group_by": group_by,
            "column": column,
            "function": function,
            "rows": rows,
        }

    def filter_rows(self, filters: list[dict[str, Any]], *, limit: int = 50) -> dict[str, Any]:
        if not filters:
            return self._error("At least one filter is required.")
        mask = pd.Series(True, index=self.frame.index)
        for item in filters:
            column = str(item.get("column", ""))
            operator = str(item.get("operator", "eq"))
            target = item.get("value")
            if column not in self.frame.columns:
                return self._error(f"Column '{column}' not found.")
            series = self.frame[column]
            if operator == "contains":
                condition = series.astype(str).str.contains(str(target), case=False, na=False)
            else:
                numeric_target = safe_numeric(pd.Series([target])).iloc[0]
                left = safe_numeric(series) if pd.notna(numeric_target) else series.astype(str)
                right = numeric_target if pd.notna(numeric_target) else str(target)
                ops = {
                    "eq": left == right,
                    "ne": left != right,
                    "gt": left > right,
                    "gte": left >= right,
                    "lt": left < right,
                    "lte": left <= right,
                }
                if operator not in ops:
                    return self._error(f"Unsupported filter operator '{operator}'.")
                condition = ops[operator].fillna(False)
            mask &= condition.astype(bool)
        matched = self.frame.loc[mask]
        cap = validate_positive_int(limit, name="limit", maximum=500)
        records = [
            {str(k): _json_safe(v) for k, v in row.items()}
            for row in matched.head(cap).to_dict(orient="records")
        ]
        return {
            "found": True,
            "operation": "filter",
            "source": self._source(calculated=True),
            "matched_rows": int(len(matched)),
            "filters": filters,
            "rows": records,
        }

    def compare_columns(
        self, *, column_a: str, column_b: str, operation: Literal["difference", "ratio", "correlation"] = "difference"
    ) -> dict[str, Any]:
        for name in (column_a, column_b):
            if name not in self.frame.columns:
                return self._error(f"Column '{name}' not found.")
        a = safe_numeric(self.frame[column_a])
        b = safe_numeric(self.frame[column_b])
        valid = a.notna() & b.notna()
        if operation == "correlation":
            corr = a[valid].corr(b[valid]) if valid.sum() >= 2 else None
            return {
                "found": True,
                "operation": "compare",
                "source": self._source(calculated=True),
                "comparison": "correlation",
                "column_a": column_a,
                "column_b": column_b,
                "correlation": _json_safe(corr),
                "paired_rows": int(valid.sum()),
            }
        if operation == "ratio":
            nonzero = valid & (b != 0)
            values = (a[nonzero] / b[nonzero]).tolist()
        else:
            values = (a[valid] - b[valid]).tolist()
        summary = pd.Series(values, dtype="float64").describe().to_dict() if values else {}
        return {
            "found": True,
            "operation": "compare",
            "source": self._source(calculated=True),
            "comparison": operation,
            "column_a": column_a,
            "column_b": column_b,
            "summary": {k: _json_safe(v) for k, v in summary.items()},
            "paired_rows": len(values),
        }

    def trend(self, *, x_column: str, y_column: str) -> dict[str, Any]:
        if x_column not in self.frame.columns or y_column not in self.frame.columns:
            return self._error(f"Columns '{x_column}' and/or '{y_column}' not found.")
        working = self.frame[[x_column, y_column]].copy()
        working[y_column] = safe_numeric(working[y_column])
        working = working.dropna(subset=[y_column]).sort_values(x_column)
        values = working[y_column].astype(float)
        diffs = values.diff()
        pct = values.pct_change() * 100
        slope = None
        slope_basis = "row_order"
        if len(values) >= 2:
            x_numeric = safe_numeric(working[x_column])
            if x_numeric.notna().all() and x_numeric.nunique() > 1:
                xs = x_numeric.astype(float)
                slope_basis = str(x_column)
            else:
                xs = pd.Series(range(len(values)), dtype="float64")
            denom = ((xs - xs.mean()) ** 2).sum()
            slope = float(((xs - xs.mean()) * (values - values.mean())).sum() / denom) if denom else None
        points = [
            {
                "x": _json_safe(x),
                "y": _json_safe(y),
                "change": _json_safe(d),
                "change_pct": _json_safe(p),
            }
            for x, y, d, p in zip(working[x_column], values, diffs, pct)
        ]
        direction = "increasing" if slope and slope > 0 else "decreasing" if slope and slope < 0 else "flat"
        return {
            "found": True,
            "operation": "trend",
            "source": self._source(calculated=True),
            "x_column": x_column,
            "y_column": y_column,
            "start_value": _json_safe(values.iloc[0]) if len(values) else None,
            "end_value": _json_safe(values.iloc[-1]) if len(values) else None,
            "total_change": _json_safe(values.iloc[-1] - values.iloc[0]) if len(values) >= 2 else None,
            "slope": _json_safe(slope),
            "slope_basis": slope_basis,
            "direction": direction,
            "points": points,
        }
