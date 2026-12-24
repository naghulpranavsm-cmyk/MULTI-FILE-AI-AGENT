"""Document upload, validation, indexing, and library management."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config.settings import settings
from ui import components
from ui.services import AppServices


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _document_rows(documents: list[dict[str, Any]], query: str, file_type: str) -> list[dict[str, Any]]:
    needle = query.strip().lower()
    rows: list[dict[str, Any]] = []
    for item in documents:
        filename = str(item.get("filename", ""))
        ext = str(item.get("file_type", "")).lower()
        if file_type != "All" and ext != file_type:
            continue
        if needle and needle not in filename.lower() and needle not in str(item.get("document_id", "")).lower():
            continue
        sections = item.get("sections") or []
        rows.append(
            {
                "Filename": filename,
                "Type": ext.upper(),
                "Size": _format_bytes(int(item.get("size_bytes", 0))),
                "Sections": len(sections),
                "Characters": sum(len(str(section.get("text", ""))) for section in sections),
                "ID": str(item.get("document_id", ""))[:12],
                "Added": str(item.get("added_at", ""))[:19].replace("T", " "),
            }
        )
    return rows


def render(services: AppServices) -> None:
    components.header(
        "Document Library",
        "Upload PDF, DOCX, TXT, CSV, XLSX, PPTX, and Markdown files; extraction, deduplication, and indexing happen automatically.",
    )

    if not services.llm.is_configured:
        components.warning_box(
            "GEMINI_API_KEY is not configured. Upload, extraction, hybrid retrieval, deterministic analysis, and reports work offline; add the key in .env to enable grounded AI answers."
        )

    with st.container():
        st.subheader("Upload documents")
        st.caption(
            f"Supported: {', '.join(settings.supported_extensions)} · Max {settings.max_file_size_mb} MB per file"
        )
        uploaded = st.file_uploader(
            "Choose one or more files",
            type=list(settings.supported_extensions),
            accept_multiple_files=True,
            key="document_uploader",
        )
        if uploaded and st.button("Process and index", type="primary", key="process_uploads"):
            with st.spinner("Validating, extracting, and indexing..."):
                outcomes = services.upload_files(uploaded)
            for name, document, error in outcomes:
                if document is not None:
                    st.success(
                        f"{name}: indexed {len(document.sections)} section(s) · {document.total_chars:,} characters"
                    )
                    for warning in document.warnings[:3]:
                        st.warning(warning)
                else:
                    st.error(f"{name}: {error}")
            st.rerun()

    documents = services.documents
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", len(documents))
    col2.metric("Indexed chunks", services.pipeline.chunk_count)
    col3.metric("Total size", _format_bytes(sum(int(d.get("size_bytes", 0)) for d in documents)))
    col4.metric("Formats", len({str(d.get("file_type", "")).lower() for d in documents}))

    st.subheader("Indexed files")
    if not documents:
        components.empty_state("No documents uploaded yet. Add a file above to begin.")
        return

    search_col, type_col, action_col = st.columns([2, 1, 1])
    query = search_col.text_input("Search filename or ID", key="library_search")
    available_types = ["All"] + sorted({str(d.get("file_type", "")).lower() for d in documents})
    file_type = type_col.selectbox("Filter by type", available_types, key="library_type")
    rows = _document_rows(documents, query, file_type)
    if not rows:
        st.info("No documents match the current filter.")
    else:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with action_col:
        confirm_clear = st.checkbox("Confirm clear all", key="confirm_clear_library")
        if st.button("Clear library", disabled=not confirm_clear, key="clear_library"):
            services.clear_all()
            st.session_state.messages = []
            st.session_state.tool_history = []
            st.success("All documents and index entries removed.")
            st.rerun()

    st.subheader("Document details")
    options = {f"{d.get('filename')} ({str(d.get('document_id'))[:8]})": str(d.get("document_id")) for d in documents}
    choice = st.selectbox("Inspect a document", list(options), key="inspect_document")
    selected = services.registry.get_document(options[choice])
    if selected is None:
        return
    meta_col, remove_col = st.columns([4, 1])
    with meta_col:
        st.markdown(
            " ".join(
                [
                    components.badge(str(selected.get("file_type", "")).upper()),
                    components.badge(_format_bytes(int(selected.get("size_bytes", 0)))),
                    components.badge(f"{len(selected.get('sections') or [])} sections"),
                    components.badge(str(selected.get("document_id", ""))[:16]),
                ]
            ),
            unsafe_allow_html=True,
        )
        doc_meta = selected.get("document_metadata") or {}
        if isinstance(doc_meta, dict) and doc_meta:
            st.json({k: v for k, v in doc_meta.items() if k != "warnings"})
        for warning in selected.get("warnings") or []:
            st.warning(warning)
    with remove_col:
        if st.button("Remove document", type="secondary", key="remove_selected_document"):
            services.remove_document(str(selected["document_id"]))
            st.success(f"Removed {selected.get('filename')}.")
            st.rerun()

    sections = selected.get("sections") or []
    if sections:
        with st.expander(f"Preview extracted sections ({len(sections)})"):
            for index, section in enumerate(sections[:12], start=1):
                citation = str(section.get("metadata", {}).get("citation") or selected.get("filename"))
                st.markdown(f"**{index}. {citation}**")
                st.text(str(section.get("text", ""))[:700])
