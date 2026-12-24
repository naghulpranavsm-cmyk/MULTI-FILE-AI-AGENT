"""Cached application services shared across Streamlit pages."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.agent_controller import AgentController
from agent.llm_client import GeminiClient, LLMBackend
from agent.tool_registry import ToolRegistry, ToolResult
from agent.tool_setup import build_tool_registry
from config.settings import settings
from processors.base import DocumentProcessingError, ProcessedDocument, sanitize_filename
from processors.registry import DocumentRegistry, process_file
from rag.rag_pipeline import RAGPipeline
from tools.report_tool import ReportGenerator
from utils.logging import get_logger

logger = get_logger("ui.services")


class TrackedToolRegistry(ToolRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[dict[str, Any]] = []

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        result = super().execute(name, arguments)
        if result.success and isinstance(result.output, dict):
            self.history.append({"tool": name, "output": result.output})
            self.history = self.history[-40:]
        return result

    def adopt(self, other: ToolRegistry) -> None:
        self._tools = dict(other._tools)


@dataclass
class AppServices:
    registry: DocumentRegistry
    pipeline: RAGPipeline
    llm: GeminiClient
    tool_registry: TrackedToolRegistry
    agent: AgentController
    report_generator: ReportGenerator
    upload_dir: Path = field(default_factory=lambda: settings.data_dir / "uploads")

    def __post_init__(self) -> None:
        settings.ensure_directories()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._reconcile_index()

    def _reconcile_index(self) -> None:
        indexed = set(self.pipeline.indexed_document_ids())
        expected = {str(item.get("document_id", "")) for item in self.registry.list_documents()}
        for doc_id in indexed - expected:
            self.pipeline.remove_document(doc_id)
        for item in self.registry.list_documents():
            doc_id = str(item.get("document_id", ""))
            path = Path(str(item.get("source_path", "")))
            if doc_id and doc_id not in indexed and path.is_file():
                try:
                    document = process_file(path, item.get("filename"), allow_duplicate=True)
                    self.pipeline.index_document(document)
                except (DocumentProcessingError, OSError) as exc:
                    logger.warning("Could not reindex %s: %s", item.get("filename"), type(exc).__name__)

    @property
    def documents(self) -> list[dict[str, Any]]:
        return self.registry.list_documents()

    @property
    def llm_backend(self) -> LLMBackend:
        return self.llm

    def upload_files(
        self, uploaded: list[Any]
    ) -> list[tuple[str, ProcessedDocument | None, str]]:
        outcomes: list[tuple[str, ProcessedDocument | None, str]] = []
        hashes = [
            str(item.get("content_hash", ""))
            for item in self.registry.list_documents()
            if item.get("content_hash")
        ]
        for item in uploaded:
            display = sanitize_filename(getattr(item, "name", "upload"))
            saved: Path | None = None
            try:
                saved = self.upload_dir / f"{uuid.uuid4().hex[:10]}_{display}"
                with saved.open("wb") as handle:
                    handle.write(item.getbuffer())
                document = process_file(saved, display, existing_hashes=hashes)
                self.pipeline.index_document(document)
                self.registry.add_document(document, source_path=str(saved.resolve()))
                hashes.append(document.content_hash)
                outcomes.append((display, document, ""))
            except (DocumentProcessingError, OSError, ValueError) as exc:
                if saved is not None and saved.is_file():
                    saved.unlink(missing_ok=True)
                outcomes.append((display, None, str(exc)))
                logger.info("Upload rejected for %s: %s", display, type(exc).__name__)
        return outcomes

    def remove_document(self, document_id: str) -> bool:
        entry = self.registry.get_document(document_id)
        if entry is None:
            return False
        self.pipeline.remove_document(document_id)
        self.registry.remove_document(document_id)
        source = Path(str(entry.get("source_path", "")))
        if source.is_file() and source.parent.resolve() == self.upload_dir.resolve():
            source.unlink(missing_ok=True)
        self.tool_registry.history = [
            item
            for item in self.tool_registry.history
            if item.get("output", {}).get("source", {}).get("document_id") != document_id
        ]
        return True

    def clear_all(self) -> None:
        self.pipeline.clear()
        self.registry.clear()
        self.tool_registry.history.clear()
        if self.upload_dir.is_dir():
            for child in self.upload_dir.iterdir():
                if child.is_file():
                    child.unlink(missing_ok=True)

    def list_reports(self) -> list[Path]:
        if not settings.reports_dir.is_dir():
            return []
        return sorted(
            (
                path
                for path in settings.reports_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".pdf", ".docx"}
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )


_SERVICES: AppServices | None = None
_SERVICES_KEY: tuple[str, str, str, str] | None = None


def reset_services() -> None:
    global _SERVICES, _SERVICES_KEY
    _SERVICES = None
    _SERVICES_KEY = None


def get_services() -> AppServices:
    global _SERVICES, _SERVICES_KEY
    key = (
        str(settings.data_dir),
        str(settings.chroma_dir),
        str(settings.manifest_file),
        str(settings.reports_dir),
    )
    if _SERVICES is not None and _SERVICES_KEY == key:
        return _SERVICES
    settings.ensure_directories()
    registry = DocumentRegistry()
    llm = GeminiClient()
    pipeline = RAGPipeline(llm=llm if llm.is_configured else None)
    tracked = TrackedToolRegistry()
    base = build_tool_registry(
        pipeline,
        llm=llm,
        document_provider=registry.list_documents,
        tool_results_provider=lambda: tracked.history,
    )
    tracked.adopt(base)
    agent = AgentController(
        pipeline,
        tracked,
        llm=llm,
        documents_provider=registry.list_documents,
    )
    report_generator = ReportGenerator(pipeline, llm=llm)
    _SERVICES = AppServices(
        registry=registry,
        pipeline=pipeline,
        llm=llm,
        tool_registry=tracked,
        agent=agent,
        report_generator=report_generator,
    )
    _SERVICES_KEY = key
    return _SERVICES
