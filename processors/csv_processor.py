"""CSV extraction via Pandas with safe parsing and preserved row/column metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from processors.base import BaseProcessor, DocumentProcessingError, DocumentValidationError
from processors.tabular import tabular_sections

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class CSVProcessor(BaseProcessor):
    supported_extensions = (".csv",)
    format_name = "CSV"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            sample = handle.read(4096)
        if b"\x00" in sample:
            raise DocumentValidationError(f"{filename}: appears to be binary, not CSV text.")

    def extract(self, path: Path, filename: str) -> tuple[list, dict[str, Any]]:
        frame: pd.DataFrame | None = None
        encoding_used = "utf-8"
        last_error: Exception | None = None
        for encoding in ENCODINGS:
            try:
                frame = pd.read_csv(
                    path,
                    encoding=encoding,
                    on_bad_lines="skip",
                    dtype=str,
                    keep_default_na=True,
                )
                encoding_used = encoding
                break
            except UnicodeDecodeError as exc:
                last_error = exc
            except pd.errors.ParserError as exc:
                raise DocumentProcessingError(f"{filename}: malformed CSV ({exc}).") from exc
            except Exception as exc:
                raise DocumentProcessingError(f"{filename}: could not read CSV ({exc}).") from exc
        if frame is None:
            raise DocumentProcessingError(f"{filename}: could not decode CSV ({last_error}).")

        warnings: list[str] = []
        if frame.empty and len(frame.columns) == 0:
            warnings.append("CSV file contains no parseable columns or rows.")
        sections = tabular_sections(
            frame, filename=filename, file_type="csv", sheet_name=None, row_offset=2
        )
        metadata = {
            "row_count": int(len(frame)),
            "column_count": int(len(frame.columns)),
            "columns": [str(col) for col in frame.columns],
            "encoding": encoding_used,
            "warnings": warnings,
        }
        return sections, metadata
