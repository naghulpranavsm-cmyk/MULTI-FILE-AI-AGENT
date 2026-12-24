"""Streamlit application entry point for the Multi-File AI Agent."""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from ui import (
    analysis_interface,
    chat_interface,
    components,
    data_analysis,
    document_manager,
    report_center,
)
from ui import settings as settings_page
from ui.services import get_services

st.set_page_config(
    page_title="Multi-File AI Agent",
    page_icon=":books:",
    layout="wide",
    initial_sidebar_state="expanded",
)

components.inject_css()
services = get_services()

_PAGES = {
    "Ask Your Documents": chat_interface,
    "Document Library": document_manager,
    "Document Intelligence": analysis_interface,
    "Spreadsheet Analysis": data_analysis,
    "Report Center": report_center,
    "Settings & Diagnostics": settings_page,
}

with st.sidebar:
    st.markdown("## Multi-File AI Agent")
    st.caption("Grounded document intelligence across PDF, Office, CSV, and text files")
    st.divider()
    status = "Gemini Ready" if services.llm.is_configured else "Offline Mode"
    st.markdown(f"**Status:** {status}")
    st.metric("Documents", len(services.documents))
    st.metric("Indexed chunks", services.pipeline.chunk_count)
    st.metric("Tools", len(services.tool_registry.names))
    st.divider()
    page = st.radio("Navigation", list(_PAGES), key="main_navigation")
    st.divider()
    st.caption(f"Embeddings: {settings.embedding_model}")
    st.caption(f"Upload limit: {settings.max_file_size_mb} MB per file")

_PAGES[page].render(services)
