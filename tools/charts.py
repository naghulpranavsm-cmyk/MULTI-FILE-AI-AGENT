"""Matplotlib chart rendering returning base64-encoded PNG images."""

from __future__ import annotations

import base64
import io
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_png(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def bar_chart(
    labels: Sequence[Any], values: Sequence[float], *, title: str = "", xlabel: str = "", ylabel: str = ""
) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar([str(label) for label in labels], [float(v) for v in values], color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    return _to_png(fig)


def line_chart(
    x: Sequence[Any], y: Sequence[float], *, title: str = "", xlabel: str = "", ylabel: str = ""
) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot([str(v) for v in x], [float(v) for v in y], marker="o", color="#0d9488", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3)
    return _to_png(fig)


def chart_from_analysis(analysis: dict[str, Any]) -> str | None:
    """Produce a chart PNG for a supported deterministic analysis result."""
    if not analysis.get("found"):
        return None
    operation = analysis.get("operation")
    if operation == "aggregate":
        rows = analysis.get("rows", [])
        if len(rows) <= 30:
            key = analysis.get("group_by") or "scope"
            labels = [row.get(key, "") for row in rows]
            values = [row.get("value") or 0 for row in rows]
            return bar_chart(labels, values, title=f"{analysis['function']} of {analysis['column']} by {key}", ylabel=analysis["column"])
    if operation == "trend":
        points = analysis.get("points", [])
        if points:
            return line_chart(
                [p["x"] for p in points],
                [p["y"] for p in points],
                title=f"{analysis['y_column']} over {analysis['x_column']}",
                xlabel=str(analysis["x_column"]),
                ylabel=str(analysis["y_column"]),
            )
    if operation == "statistics":
        numeric = analysis.get("numeric", {})
        if numeric:
            first_col = next(iter(numeric))
            stats = numeric[first_col]
            keys = ["mean", "median", "min", "max"]
            if all(stats.get(k) is not None for k in keys):
                return bar_chart(keys, [stats[k] for k in keys], title=f"Distribution statistics: {first_col}")
    return None
