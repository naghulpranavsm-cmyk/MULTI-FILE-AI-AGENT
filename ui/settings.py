"""System status, configuration reference, and maintenance controls."""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from ui import components
from ui.services import AppServices


def render(services: AppServices) -> None:
    components.header(
        "Settings & Diagnostics",
        "Inspect retrieval configuration, manage the Gemini key for this session, and review registered tools.",
    )

    st.subheader("Gemini API")
    configured = services.llm.is_configured
    if configured:
        st.success(f"Gemini API configured for this session · model: {services.llm.model}")
    else:
        components.warning_box(
            "No API key detected. Add GEMINI_API_KEY=your_key to C:\\Users\\LENOVO\\multi_file_ai_agent\\.env "
            "and restart the app, or paste a key below for this session only. The key is never written to disk or logged."
        )
    with st.form("session_key_form"):
        key = st.text_input("Session API key", type="password", key="session_api_key")
        submitted = st.form_submit_button("Apply for this session")
        if submitted:
            services.llm.api_key = key.strip()
            services.llm._model = None
            services.llm._bound = None
            services.pipeline.llm = services.llm if services.llm.is_configured else None
            if services.llm.is_configured:
                st.success("Gemini API enabled for this session.")
                st.rerun()
            else:
                st.error("Enter a non-empty API key.")

    st.subheader("Retrieval and processing")
    col1, col2 = st.columns(2)
    col1.metric("Embedding model", settings.embedding_model)
    col1.metric("Chunk size / overlap", f"{settings.chunk_size} / {settings.chunk_overlap}")
    col2.metric("Gemini model", settings.gemini_model)
    col2.metric("Top-K / threshold", f"{settings.top_k} / {settings.similarity_threshold}")
    st.json(
        {
            "hybrid_search": settings.use_hybrid_search,
            "reranking": settings.use_reranking,
            "reranker_model": settings.reranker_model,
            "rrf_k": settings.rrf_k,
            "max_file_size_mb": settings.max_file_size_mb,
            "max_prompt_chars": settings.max_prompt_chars,
            "supported_extensions": list(settings.supported_extensions),
            "data_dir": str(settings.data_dir),
            "chroma_dir": str(settings.chroma_dir),
            "reports_dir": str(settings.reports_dir),
        }
    )

    st.subheader("Registered tools")
    components.show_table(
        services.tool_registry.describe(),
        title=f"{len(services.tool_registry.names)} tools available",
    )

    st.subheader("Maintenance")
    st.caption(f"Tool history entries: {len(services.tool_registry.history)} · Indexed chunks: {services.pipeline.chunk_count}")
    if st.button("Clear tool history", key="clear_tool_history"):
        services.tool_registry.history.clear()
        st.success("Tool history cleared.")
    confirm = st.checkbox("Confirm full reset (documents, index, and chat)", key="confirm_full_reset")
    if st.button("Reset workspace", disabled=not confirm, key="reset_workspace"):
        services.clear_all()
        st.session_state.messages = []
        st.session_state.last_narrative = ""
        st.session_state.last_sources = []
        st.success("Workspace reset.")
        st.rerun()
