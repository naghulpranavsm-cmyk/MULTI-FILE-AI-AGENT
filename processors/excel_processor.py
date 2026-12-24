"""Excel (XLSX) extraction preserving sheet names, headers, and safe formula handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from processors.base import (
    BaseProcessor,
    DocumentProcessingError,
    DocumentSection,
    DocumentValidationError,
)
from processors.tabular import tabular_sections

MAX_SHEET_ROWS = 10000


class ExcelProcessor(BaseProcessor):
    supported_extensions = (".xlsx",)
    format_name = "XLSX"

    def _validate_signature(self, path: Path, filename: str) -> None:
        with path.open("rb") as handle:
            if handle.read(2) != b"PK":
                raise DocumentValidationError(f"{filename}: invalid XLSX archive.")
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
            workbook.close()
        except Exception as exc:
            raise DocumentValidationError(f"{filename}: invalid XLSX file ({exc}).") from exc

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        warnings: list[str] = []
        sections: list[DocumentSection] = []
        sheet_info: list[dict[str, Any]] = []
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            raise DocumentProcessingError(f"{filename}: could not open XLSX ({exc}).") from exc

        try:
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                rows: list[list[Any]] = []
                for row_index, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
                    if row_index > MAX_SHEET_ROWS:
                        warnings.append(
                            f"Sheet '{sheet_name}' truncated at {MAX_SHEET_ROWS} rows."
                        )
                        break
                    if any(cell is not None and str(cell).strip() for cell in row):
                        rows.append(list(row))
                if not rows:
                    warnings.append(f"Sheet '{sheet_name}' is empty and was skipped.")
                    continue
                headers = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
                headers = [
                    header or f"Column {idx + 1}" for idx, header in enumerate(headers)
                ]
                width = len(headers)
                data_rows = [
                    (list(row)[:width] + [None] * max(0, width - len(list(row))))
                    for row in rows[1:]
                ]
                frame = pd.DataFrame(data_rows, columns=headers)
                sheet_sections = tabular_sections(
                    frame,
                    filename=filename,
                    file_type="xlsx",
                    sheet_name=str(sheet_name),
                    row_offset=2,
                )
                sections.extend(sheet_sections)
                sheet_info.append(
                    {
                        "sheet_name": str(sheet_name),
                        "rows": int(len(frame)),
                        "columns": headers,
                    }
                )
        finally:
            workbook.close()

        metadata = {
            "sheet_names": [item["sheet_name"] for item in sheet_info],
            "sheets": sheet_info,
            "sheet_count": len(sheet_info),
            "warnings": warnings,
        }
        return sections, metadata
