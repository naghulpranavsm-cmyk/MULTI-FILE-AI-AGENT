"""Smoke and workflow tests for the Streamlit user interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from agent.agent_controller import AgentController
from agent.llm_client import GeminiClient
from agent.tool_setup import build_tool_registry
from config.settings import settings
from processors.registry import DocumentRegistry
from rag.embeddings import EmbeddingEngine
from rag.rag_pipeline import RAGPipeline
from rag.vector_store import ChromaVectorStore
from tools.report_tool import ReportGenerator
from ui.services import AppServices, TrackedToolRegistry, get_services, reset_services
from tests.conftest import make_sample

ROOT = Path(__file__).resolve().parent.parent


class _Upload:
    def __init__(self, path: Path) -> None:
        self.name = path.name
        self._data = path.read_bytes()

    def getbuffer(self) -> bytes:
        return self._data


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "chroma_dir", tmp_path / "chroma")
    monkeypatch.setattr(settings, "reports_dir", tmp_path / "generated_reports")
    monkeypatch.setattr(settings, "manifest_file", tmp_path / "data" / "document_manifest.json")
    reset_services()
    try:
        yield tmp_path
    finally:
        reset_services()


@pytest.fixture
def ui_services(isolated_settings: Path, embeddings: EmbeddingEngine) -> AppServices:
    registry = DocumentRegistry(settings.manifest_file)
    llm = GeminiClient(api_key="")
    vector_store = ChromaVectorStore(settings.chroma_dir)
    pipeline = RAGPipeline(embeddings, vector_store, llm=None)
    tracked = TrackedToolRegistry()
    base = build_tool_registry(
        pipeline,
        llm=llm,
        document_provider=registry.list_documents,
        tool_results_provider=lambda: tracked.history,
    )
    tracked.adopt(base)
    agent = AgentController(pipeline, tracked, llm=llm, documents_provider=registry.list_documents)
    return AppServices(
        registry=registry,
        pipeline=pipeline,
        llm=llm,
        tool_registry=tracked,
        agent=agent,
        report_generator=ReportGenerator(pipeline, llm=llm),
        upload_dir=settings.data_dir / "uploads",
    )


def _populate(services: AppServices, directory: Path) -> None:
    files = [
        make_sample(".pdf", directory, "Annual_Report.pdf"),
        make_sample(".txt", directory, "Financial_Notes.txt"),
        make_sample(".csv", directory, "Financial_Data.csv"),
        make_sample(".xlsx", directory, "Budget.xlsx"),
    ]
    outcomes = services.upload_files([_Upload(path) for path in files])
    assert all(document is not None and not error for _, document, error in outcomes)


def _run_page(module_name: str) -> AppTest:
    script = (
        "from ui.services import get_services\n"
        f"from ui import {module_name}\n"
        "services = get_services()\n"
        f"{module_name}.render(services)\n"
    )
    return AppTest.from_string(script).run()


def test_upload_dedupe_remove_and_clear(ui_services: AppServices, isolated_settings: Path) -> None:
    pdf = make_sample(".pdf", isolated_settings, "Annual_Report.pdf")
    outcomes = ui_services.upload_files([_Upload(pdf)])
    assert outcomes[0][1] is not None
    assert len(ui_services.documents) == 1
    assert ui_services.pipeline.chunk_count > 0

    duplicate = ui_services.upload_files([_Upload(pdf)])
    assert duplicate[0][1] is None
    assert "duplicate" in duplicate[0][2].lower()

    doc_id = str(ui_services.documents[0]["document_id"])
    assert ui_services.remove_document(doc_id)
    assert ui_services.documents == []
    assert ui_services.pipeline.chunk_count == 0

    _populate(ui_services, isolated_settings)
    ui_services.clear_all()
    assert ui_services.documents == []
    assert ui_services.pipeline.chunk_count == 0


def test_all_page_renders_with_documents(isolated_settings: Path) -> None:
    services = get_services()
    _populate(services, isolated_settings)
    for module_name in (
        "document_manager",
        "chat_interface",
        "analysis_interface",
        "data_analysis",
        "report_center",
        "settings",
    ):
        at = _run_page(module_name)
        assert not at.exception, (module_name, at.exception)


def test_all_page_renders_empty(isolated_settings: Path) -> None:
    get_services()
    for module_name in (
        "document_manager",
        "chat_interface",
        "analysis_interface",
        "data_analysis",
        "report_center",
        "settings",
    ):
        at = _run_page(module_name)
        assert not at.exception, (module_name, at.exception)


def test_main_app_smoke(isolated_settings: Path) -> None:
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not at.exception, at.exception
    assert at.markdown


def test_report_generation_from_services(ui_services: AppServices, isolated_settings: Path) -> None:
    _populate(ui_services, isolated_settings)
    result = ui_services.tool_registry.execute(
        "report_generator",
        {"title": "UI Smoke Report", "format": "both"},
    )
    assert result.success, result.error
    files = result.output["files"]
    assert {item["format"] for item in files} == {"pdf", "docx"}
    assert all(Path(item["path"]).is_file() for item in files)
    assert all(Path(item["path"]).parent == settings.reports_dir for item in files)
    assert any(item["tool"] == "report_generator" for item in ui_services.tool_registry.history)


def test_tool_history_tracks_execution(ui_services: AppServices, isolated_settings: Path) -> None:
    _populate(ui_services, isolated_settings)
    result: dict[str, Any] = ui_services.tool_registry.execute(
        "document_summarizer",
        {"style": "key_points"},
    ).output
    assert result["found"]
    assert any(item["tool"] == "document_summarizer" for item in ui_services.tool_registry.history)
