"""Markdown extraction retaining heading hierarchy as section metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from processors.base import BaseProcessor, DocumentProcessingError, DocumentSection
from utils.text import normalize_text

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


class MarkdownProcessor(BaseProcessor):
    supported_extensions = (".md",)
    format_name = "Markdown"

    def extract(self, path: Path, filename: str) -> tuple[list[DocumentSection], dict[str, Any]]:
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                raw = path.read_text(encoding="cp1252")
            except Exception as exc:
                raise DocumentProcessingError(f"{filename}: could not decode Markdown ({exc}).") from exc
        except Exception as exc:
            raise DocumentProcessingError(f"{filename}: could not read Markdown ({exc}).") from exc

        sections: list[DocumentSection] = []
        headings: list[str] = []
        heading_stack: dict[int, str] = {}
        buffer: list[str] = []
        current_section = "Document Body"
        in_fence = False
        fence_marker = ""

        def flush() -> None:
            if buffer:
                sections.append(
                    DocumentSection(
                        text="\n".join(buffer),
                        metadata={
                            "filename": filename,
                            "file_type": "md",
                            "section": current_section,
                        },
                    )
                )
                buffer.clear()

        for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            fence_match = FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)[0]
                if not in_fence:
                    in_fence = True
                    fence_marker = marker
                elif marker == fence_marker:
                    in_fence = False
                    fence_marker = ""
                buffer.append(line.strip())
                continue
            if not in_fence:
                heading_match = HEADING_RE.match(line)
                if heading_match:
                    flush()
                    level = len(heading_match.group(1))
                    title = normalize_text(heading_match.group(2))
                    heading_stack = {k: v for k, v in heading_stack.items() if k < level}
                    heading_stack[level] = title
                    headings.append(title)
                    current_section = " > ".join(heading_stack[k] for k in sorted(heading_stack))
                    buffer.append(f"{heading_match.group(1)} {title}")
                    continue
            cleaned = normalize_text(line)
            if cleaned:
                buffer.append(cleaned)
        flush()

        metadata = {"headings": headings, "heading_count": len(headings), "warnings": []}
        return sections, metadata
