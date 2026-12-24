"""Reusable Streamlit presentation helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

_CSS = """
<style>
.stApp { background: #f8fafc; }
.block-container { max-width: 1180px; padding-top: 1.4rem; }
.mfa-header {
    background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    color: #ffffff;
    padding: 1.3rem 1.6rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
}
.mfa-header h1 { color: #ffffff; margin: 0 0 0.3rem 0; font-size: 1.75rem; }
.mfa-header p { color: #dbeafe; margin: 0; font-size: 0.95rem; }
.mfa-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
.mfa-source {
    background: #f1f5f9;
    border-left: 4px solid #2563eb;
    border-radius: 6px;
    padding: 0.55rem 0.8rem;
    margin: 0.45rem 0;
    font-size: 0.88rem;
}
.mfa-badge {
    display: inline-block;
    background: #dbeafe;
    color: #1e40af;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.mfa-warning {
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #92400e;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.8rem;
}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="mfa-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def card(content: str) -> None:
    st.markdown(f'<div class="mfa-card">{content}</div>', unsafe_allow_html=True)


def badge(text: str) -> str:
    safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<span class="mfa-badge">{safe}</span>'


def warning_box(message: str) -> None:
    safe = str(message).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(f'<div class="mfa-warning">{safe}</div>', unsafe_allow_html=True)


def source_card(citation: str, snippet: str = "", score: float | None = None) -> None:
    safe_citation = str(citation).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_snippet = str(snippet).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    score_part = f" · relevance {score:.3f}" if score is not None else ""
    st.markdown(
        f'<div class="mfa-source"><strong>{safe_citation}</strong>{score_part}'
        + (f"<br>{safe_snippet}" if safe_snippet else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def show_sources(sources: list[dict[str, Any]]) -> None:
    for source in sources[:15]:
        source_card(
            str(source.get("citation", "Unknown source")),
            str(source.get("snippet", "")),
            source.get("score") if isinstance(source.get("score"), (int, float)) else None,
        )


def show_table(records: list[dict[str, Any]], *, title: str = "") -> None:
    if title:
        st.markdown(f"**{title}**")
    if not records:
        st.info("No rows to display.")
        return
    st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)


def empty_state(message: str, icon: str = ":file_folder:") -> None:
    st.markdown(
        f'<div class="mfa-card" style="text-align:center;padding:2rem 1rem;">'
        f'<div style="font-size:2rem">{icon}</div><p>{message}</p></div>',
        unsafe_allow_html=True,
    )
