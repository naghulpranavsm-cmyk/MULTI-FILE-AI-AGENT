"""Grounded conversational interface powered by the Gemini tool-calling agent."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import streamlit as st

from ui import components
from ui.services import AppServices

_SUGGESTIONS = [
    "Summarize the key findings across all uploaded documents.",
    "Compare the uploaded documents and highlight any conflicts.",
    "Analyze numeric trends in the uploaded spreadsheet data.",
    "Generate a professional report with cited sources.",
]


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_narrative", "")
    st.session_state.setdefault("last_sources", [])


def _scope_selector(documents: list[dict[str, Any]]) -> list[str]:
    if not documents:
        return []
    labels = {
        f"{d.get('filename')} · {str(d.get('document_id', ''))[:8]}": str(d.get("document_id"))
        for d in documents
    }
    selected = st.multiselect(
        "Scope answer to specific documents (optional)",
        list(labels),
        key="chat_scope",
        help="Leave empty to search across all indexed documents.",
    )
    return [labels[item] for item in selected]


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        components.show_sources(sources)


def _render_trace(trace: list[dict[str, Any]]) -> None:
    if not trace:
        return
    with st.expander(f"Tool execution trace ({len(trace)})", expanded=False):
        components.show_table(trace, title="Agent tool calls")


def render(services: AppServices) -> None:
    _init_state()
    components.header(
        "Ask Your Documents",
        "Multi-step Gemini agent with deterministic tools, traceable citations, and evidence-grounded answers.",
    )

    documents = services.documents
    if not documents:
        components.empty_state("Upload documents in the Document Library first to ask grounded questions.")
        return

    scope = _scope_selector(documents)
    st.caption("Suggested prompts")
    suggestion_cols = st.columns(2)
    for index, suggestion in enumerate(_SUGGESTIONS):
        target = suggestion_cols[index % 2]
        if target.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
            st.session_state["pending_prompt"] = suggestion

    if not services.llm.is_configured:
        components.warning_box(
            "GEMINI_API_KEY is not configured. The agent cannot call Gemini yet; retrieved evidence excerpts are shown below each question."
        )

    for message in st.session_state.messages:
        role = str(message.get("role", "user"))
        with st.chat_message(role):
            st.markdown(str(message.get("content", "")))
            if role == "assistant":
                _render_sources(message.get("sources") or [])
                _render_trace(message.get("trace") or [])

    prompt = st.chat_input("Ask a question about your documents...")
    pending = st.session_state.pop("pending_prompt", None)
    query = prompt or pending
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    history = [
        {"role": str(m.get("role")), "content": str(m.get("content"))}
        for m in st.session_state.messages[:-1]
        if m.get("role") in {"user", "assistant"}
    ][-8:]
    with st.chat_message("assistant"):
        with st.spinner("Planning, retrieving evidence, and executing tools..."):
            response = services.agent.run(query, document_ids=scope or None, history=history)
        st.markdown(response.answer)
        sources = response.sources
        if not sources and not response.configured:
            chunks = services.pipeline.retrieve(query, document_ids=scope or None, top_k=5)
            _, refs = services.pipeline.build_context(chunks)
            sources = [ref.model_dump() for ref in refs]
            if chunks:
                st.caption("Retrieved evidence (LLM synthesis unavailable)")
                for ref in refs[:4]:
                    components.source_card(ref.citation, ref.snippet, ref.score)
        _render_sources(sources)
        _render_trace(response.tool_trace)
        if response.plan is not None:
            with st.expander("Execution plan", expanded=False):
                st.json([asdict(step) for step in response.plan.steps])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": sources,
            "trace": response.tool_trace,
        }
    )
    if response.configured and response.answer and not response.answer.startswith("Gemini API is not configured"):
        st.session_state.last_narrative = response.answer
        st.session_state.last_sources = sources
