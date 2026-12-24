"""Text cleaning, whitespace normalization, and safe snippet helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACE = re.compile(r"[ \t\u00a0]+")
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_REPEATED_PUNCT = re.compile(r"([._\-]){4,}", re.MULTILINE)


def normalize_text(text: str) -> str:
    """Normalize unicode and whitespace without altering document meaning."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    text = _REPEATED_PUNCT.sub(r"\1\1\1", text)
    return text.strip()


def clean_lines(lines: Iterable[str]) -> list[str]:
    """Normalize and drop empty lines from an iterable."""
    return [line for line in (normalize_text(item) for item in lines) if line]


def make_snippet(text: str, max_chars: int = 240) -> str:
    """Return a single-line citation snippet with ellipsis when truncated."""
    snippet = normalize_text(text).replace("\n", " ")
    if len(snippet) <= max_chars:
        return snippet
    return snippet[: max_chars - 3].rstrip() + "..."


def detect_scanned_text(text: str, min_meaningful_chars: int = 40) -> bool:
    """Heuristic to identify pages with essentially no extractable text."""
    meaningful = re.sub(r"[^A-Za-z0-9]", "", text)
    return len(meaningful) < min_meaningful_chars


_STOPWORDS = frozenset(
    "the a an and or of to in for on with by is are was were be been being as at from that this it its "
    "into during after before between out up down over under than then also which who whom whose what when where why how".split()
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize_summary_sentences(
    texts: Sequence[str], citation: str = ""
) -> list[tuple[str, str]]:
    """Rank sentences by informative term frequency for extractive key points."""
    from collections import Counter

    candidates: list[tuple[str, str]] = []
    for text in texts:
        for raw in _SENTENCE_SPLIT.split(normalize_text(text)):
            sentence = raw.strip(" -|•")
            if len(sentence.split()) >= 5:
                candidates.append((sentence, citation))
    if not candidates:
        return []
    counts = Counter(
        word.lower()
        for sentence, _ in candidates
        for word in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", sentence)
        if word.lower() not in _STOPWORDS
    )
    scored = [
        (sum(counts[word.lower()] for word in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", sentence)), idx, sentence, cite)
        for idx, (sentence, cite) in enumerate(candidates)
    ]
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [(sentence, cite) for _, _, sentence, cite in scored]
