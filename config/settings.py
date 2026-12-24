"""Central application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = "gemini-2.5-flash"
    gemini_pro_model: str = "gemini-2.5-pro"
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 4096

    # Embeddings & retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 8
    similarity_threshold: float = 0.25
    use_hybrid_search: bool = True
    use_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60

    # Uploads & storage
    max_file_size_mb: int = 25
    data_dir: Path = BASE_DIR / "data"
    chroma_dir: Path = BASE_DIR / "chroma_db"
    reports_dir: Path = BASE_DIR / "generated_reports"
    manifest_file: Path = BASE_DIR / "data" / "document_manifest.json"
    max_chunks_per_document: int = 2000

    # Security
    max_prompt_chars: int = 12000

    @field_validator("data_dir", "chroma_dir", "reports_dir", "manifest_file", mode="before")
    @classmethod
    def _expand_path(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(os.path.expanduser(value)).resolve()
        return value

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def supported_extensions(self) -> Tuple[str, ...]:
        return (".pdf", ".docx", ".txt", ".csv", ".xlsx", ".pptx", ".md")

    @property
    def api_key_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
