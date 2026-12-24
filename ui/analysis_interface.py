"""Document summarization, comparison, and structured extraction workspace."""

from __future__ import annotations

from typing import Any

import streamlit as st

from tools.compare_tool import CompareArgs
from tools.extraction_tool import ExtractArgs
from tools.summarize_tool import SummarizeArgs
from ui import components
from ui.services import AppServices


def _doc_options(documents: list[dict[str, Any]]) -> dict[str, str]:
    return {
        f"{d.get('filename')} · {str(d.get('document_id', ''))[:8]}": str(d.get("document_id"))
        for d in documents
    }


def _selected_ids(options: dict[str, str], key: str, *, min_count: int = 0) -> list[str]:
    chosen = st.multiselect("Documents", list(options), key=key)
    if len(chosen) < min_count:
        st.info(f"Select at least {min_count} document(s).")
        return []
    return [options[item] for item in chosen]


def _show_result(result: dict[str, Any]) -> None:
    st.json(result, expanded=False)
    sources = result.get("sources") or []
    if sources:
        with st.expander(f"Cited sources ({len(sources)})"):
            components.show_sources(sources)


def _summarize_tab(services: AppServices, options: dict[str, str]) -> None:
    st.subheader("Grounded summarization")
    document_ids = _selected_ids(options, "summary_docs")
    style = st.selectbox("Summary style", ["short", "detailed", "chapter_wise", "key_points"], key="summary_style")
    focus = st.text_input("Optional focus topic", key="summary_focus")
    if st.button("Generate summary", type="primary", key="run_summary"):
        result = services.tool_registry.execute(
            "document_summarizer",
            SummarizeArgs(
                document_ids=document_ids or None,
                style=style,  # type: ignore[arg-type]
                focus=focus.strip() or None,
            ).model_dump(),
        ).output
        if result.get("found"):
            st.markdown("### Summary")
            st.markdown(str(result.get("summary", "")))
            _show_result(result)
        else:
            st.warning(str(result.get("summary", "No evidence found.")))


def _compare_tab(services: AppServices, options: dict[str, str]) -> None:
    st.subheader("Multi-document comparison")
    document_ids = _selected_ids(options, "compare_docs", min_count=2)
    focus = st.text_input("Optional comparison focus", key="compare_focus")
    if st.button("Compare documents", type="primary", key="run_compare"):
        result = services.tool_registry.execute(
            "document_comparison",
            CompareArgs(document_ids=document_ids, focus=focus.strip() or None).model_dump(),
        ).output
        if not result.get("found"):
            st.warning(str(result.get("comparison", "No evidence found.")))
            return
        if result.get("method") == "deterministic_profile":
            st.info("Deterministic lexical/structural comparison (GEMINI_API_KEY not configured).")
        if result.get("narrative"):
            st.markdown("### Narrative")
            st.markdown(str(result["narrative"]))
        for category in ("similarities", "differences", "conflicts", "missing_information", "important_findings"):
            items = result.get(category) or []
            if items:
                with st.expander(f"{category.replace('_', ' ').title()} ({len(items)})"):
                    for item in items:
                        if isinstance(item, dict):
                            st.markdown(f"- {item.get('statement', '')}")
                        else:
                            st.markdown(f"- {item}")
        if result.get("comparison"):
            st.markdown(str(result["comparison"]))
        _show_result(result)


def _extract_tab(services: AppServices, options: dict[str, str]) -> None:
    st.subheader("Structured information extraction")
    document_ids = _selected_ids(options, "extract_docs")
    categories = [
        "names",
        "dates",
        "organizations",
        "financial_figures",
        "objectives",
        "deadlines",
        "key_findings",
        "emails",
    ]
    chosen = st.multiselect("Categories", categories, default=categories, key="extract_categories")
    custom = st.text_input("Optional additional extraction target", key="extract_custom")
    if st.button("Extract information", type="primary", key="run_extract"):
        result = services.tool_registry.execute(
            "information_extraction",
            ExtractArgs(
                document_ids=document_ids or None,
                categories=chosen or categories,
                custom_prompt=custom.strip() or None,
            ).model_dump(),
        ).output
        if not result.get("found"):
            st.warning("No indexed evidence was found.")
            return
        extracted = result.get("extracted") or {}
        if not extracted:
            st.info("No matching values were found for the selected categories.")
        for category, items in extracted.items():
            if items:
                with st.expander(f"{category.replace('_', ' ').title()} ({len(items)})"):
                    components.show_table(items, title="")
        _show_result(result)


def render(services: AppServices) -> None:
    components.header(
        "Document Intelligence",
        "Summarize, compare, and extract structured facts with exact source citations using the registered tools.",
    )
    documents = services.documents
    if not documents:
        components.empty_state("Upload at least one document to use document intelligence tools.")
        return
    options = _doc_options(documents)
    summarize_tab, compare_tab, extract_tab = st.tabs(["Summarize", "Compare", "Extract"])
    with summarize_tab:
        _summarize_tab(services, options)
    with compare_tab:
        _compare_tab(services, options)
    with extract_tab:
        _extract_tab(services, options)
