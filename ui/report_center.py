"""Report generation center with downloadable PDF and DOCX deliverables."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config.settings import settings
from tools.report_tool import ReportArgs
from ui import components
from ui.services import AppServices


def _scope_selector(documents: list[dict[str, Any]]) -> list[str]:
    labels = {
        f"{d.get('filename')} · {str(d.get('document_id', ''))[:8]}": str(d.get("document_id"))
        for d in documents
    }
    chosen = st.multiselect("Include specific documents (optional)", list(labels), key="report_scope")
    return [labels[item] for item in chosen]


def _download_report(path: Any) -> None:
    data = path.read_bytes()
    st.download_button(
        f"Download {path.suffix.upper()}",
        data=data,
        file_name=path.name,
        mime="application/pdf" if path.suffix.lower() == ".pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key=f"download_{path.name}",
    )


def render(services: AppServices) -> None:
    components.header(
        "Report Center",
        "Generate evidence-backed PDF and DOCX reports with executive summaries, tables, calculated analyses, and source references.",
    )
    documents = services.documents
    if not documents:
        components.empty_state("Upload documents in the Document Library before generating a report.")
        return

    report_col, history_col = st.columns([3, 2])
    with report_col:
        st.subheader("Create a report")
        title = st.text_input("Report title", value="Document Intelligence Report", key="report_title")
        fmt = st.selectbox("Format", ["pdf", "docx", "both"], key="report_format")
        document_ids = _scope_selector(documents)
        focus = st.text_input("Optional focus topic", key="report_focus")
        last_narrative = str(st.session_state.get("last_narrative", ""))
        use_narrative = False
        if last_narrative:
            use_narrative = st.checkbox(
                "Use the last chat answer as the executive summary",
                value=True,
                key="report_use_narrative",
            )
        narrative = last_narrative if use_narrative else None
        sources_json = st.session_state.get("last_sources") or None
        if st.button("Generate report", type="primary", key="generate_report"):
            args = ReportArgs(
                title=title.strip() or "Document Intelligence Report",
                format=fmt,  # type: ignore[arg-type]
                document_ids=document_ids or None,
                focus=focus.strip() or None,
                narrative=narrative,
                sources_json=sources_json,
            )
            with st.spinner("Compiling evidence and rendering documents..."):
                result = services.tool_registry.execute("report_generator", args.model_dump())
            if not result.success:
                st.error(result.error)
                return
            output = result.output
            st.success(f"Generated {len(output.get('files', []))} report file(s): {output.get('title')}")
            st.markdown("**Executive summary**")
            st.markdown(str(output.get("executive_summary", "")))
            for file_info in output.get("files", []):
                path = settings.reports_dir / str(file_info["filename"])
                if path.is_file():
                    _download_report(path)
            components.show_sources(output.get("sources", []))

    with history_col:
        st.subheader("Generated reports")
        reports = services.list_reports()
        if not reports:
            components.empty_state("No reports generated yet.", icon=":page_facing_up:")
            return
        for path in reports[:25]:
            with st.container():
                st.markdown(f"**{path.name}**")
                st.caption(f"{path.stat().st_size:,} bytes · {path.suffix.upper()}")
                _download_report(path)
                st.divider()
