"""Intent-aware task planner producing multi-step tool execution guidance."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from utils.security import sanitize_user_input


class TaskIntent(str, Enum):
    QUESTION_ANSWERING = "question_answering"
    MULTI_DOCUMENT_QA = "multi_document_qa"
    SUMMARIZATION = "summarization"
    COMPARISON = "comparison"
    INFORMATION_EXTRACTION = "information_extraction"
    SPREADSHEET_ANALYSIS = "spreadsheet_analysis"
    KEY_POINT_EXTRACTION = "key_point_extraction"
    REPORT_GENERATION = "report_generation"
    GENERAL = "general"


@dataclass
class PlanStep:
    order: int
    tool: str
    purpose: str


@dataclass
class TaskPlan:
    intent: TaskIntent
    steps: list[PlanStep] = field(default_factory=list)
    target_documents: list[str] = field(default_factory=list)
    reasoning: str = ""


_PATTERNS: list[tuple[TaskIntent, re.Pattern[str]]] = [
    (
        TaskIntent.REPORT_GENERATION,
        re.compile(r"\b(generate|create|build|export|download|produce)\b.{0,40}\b(report|pdf|docx)\b", re.I),
    ),
    (TaskIntent.COMPARISON, re.compile(r"\b(compare|comparison|contrast|differences?|similarities|versus|vs\.?)\b", re.I)),
    (TaskIntent.SPREADSHEET_ANALYSIS, re.compile(r"\b(statistics|average|mean|median|sum|total|group by|trend|aggregat|column|row|dataset|spreadsheet|excel|csv)\b", re.I)),
    (TaskIntent.INFORMATION_EXTRACTION, re.compile(r"\b(extract|entities|names|dates|organizations|deadlines|figures|structured)\b", re.I)),
    (TaskIntent.KEY_POINT_EXTRACTION, re.compile(r"\b(key points?|takeaways?|highlights?|bullet points?)\b", re.I)),
    (TaskIntent.SUMMARIZATION, re.compile(r"\b(summar(y|ize|ise)|summary|brief|overview|digest)\b", re.I)),
]
_MULTI_DOC_PATTERN = re.compile(
    r"\b(all|both|across|multiple|two|three|each|every)\s+(documents?|files?|papers?|reports?)\b", re.I
)

_INTENT_TOOLS: dict[TaskIntent, list[tuple[str, str]]] = {
    TaskIntent.COMPARISON: [
        ("document_search", "Retrieve comparable sections from each document"),
        ("document_comparison", "Compare similarities, differences, and conflicts"),
    ],
    TaskIntent.SPREADSHEET_ANALYSIS: [
        ("spreadsheet_analyzer", "Compute deterministic DataFrame statistics"),
    ],
    TaskIntent.INFORMATION_EXTRACTION: [
        ("information_extraction", "Extract validated structured information"),
    ],
    TaskIntent.KEY_POINT_EXTRACTION: [
        ("document_summarizer", "Extract key points"),
    ],
    TaskIntent.SUMMARIZATION: [
        ("document_summarizer", "Generate a grounded summary"),
    ],
    TaskIntent.REPORT_GENERATION: [
        ("report_generator", "Generate a downloadable cited report"),
    ],
}


class TaskPlanner:
    """Suggests a tool execution plan and injects it as guidance for the LLM agent."""

    def __init__(self, available_tools: Sequence[str]) -> None:
        self.available_tools = set(available_tools)

    def _matched_intents(
        self, text: str, documents: Sequence[dict[str, Any]]
    ) -> list[TaskIntent]:
        matched: list[TaskIntent] = []
        for intent, pattern in _PATTERNS:
            if pattern.search(text):
                if intent == TaskIntent.SPREADSHEET_ANALYSIS and not self._has_tabular(documents):
                    continue
                matched.append(intent)
        return matched

    def classify(self, query: str, documents: Sequence[dict[str, Any]] | None = None) -> TaskIntent:
        text = sanitize_user_input(query)
        docs = documents or []
        matched = self._matched_intents(text, docs)
        if matched:
            return matched[0]
        if _MULTI_DOC_PATTERN.search(text):
            return TaskIntent.MULTI_DOCUMENT_QA
        return TaskIntent.QUESTION_ANSWERING

    @staticmethod
    def _has_tabular(documents: Sequence[dict[str, Any]]) -> bool:
        return any(str(doc.get("file_type", "")).lower() in {"csv", "xlsx"} for doc in documents)

    def plan(
        self,
        query: str,
        documents: Sequence[dict[str, Any]] | None = None,
    ) -> TaskPlan:
        docs = documents or []
        text = sanitize_user_input(query)
        intent = self.classify(text, docs)
        target = self._identify_documents(text, docs)
        steps = self._steps_for(text, docs)
        reasoning = (
            f"Detected '{intent.value}' intent across {len(docs)} uploaded document(s); "
            "use real tools to gather evidence before composing the final answer."
        )
        return TaskPlan(intent=intent, steps=steps, target_documents=target, reasoning=reasoning)

    def _identify_documents(
        self, query: str, documents: Sequence[dict[str, Any]]
    ) -> list[str]:
        lower = query.lower()
        matched: list[str] = []
        for doc in documents:
            name = str(doc.get("filename", "")).lower()
            stem = name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
            if name in lower or (len(stem) > 3 and stem in lower):
                matched.append(str(doc.get("document_id", "")))
        return matched

    def _steps_for(
        self, text: str, documents: Sequence[dict[str, Any]]
    ) -> list[PlanStep]:
        candidates: list[tuple[str, str]] = [
            ("document_search", "Retrieve relevant cited passages")
        ]
        priority = [
            TaskIntent.COMPARISON,
            TaskIntent.SPREADSHEET_ANALYSIS,
            TaskIntent.INFORMATION_EXTRACTION,
            TaskIntent.KEY_POINT_EXTRACTION,
            TaskIntent.SUMMARIZATION,
            TaskIntent.REPORT_GENERATION,
        ]
        matched = self._matched_intents(text, documents)
        for intent in sorted(matched, key=lambda item: priority.index(item) if item in priority else 99):
            for item in _INTENT_TOOLS.get(intent, []):
                if not any(existing[0] == item[0] for existing in candidates):
                    candidates.append(item)
        steps: list[PlanStep] = []
        for tool, purpose in candidates:
            if tool in self.available_tools:
                steps.append(PlanStep(len(steps) + 1, tool, purpose))
        return steps

    def guidance(self, plan: TaskPlan) -> str:
        lines = [
            f"Suggested intent: {plan.intent.value}",
            "Suggested tool sequence (adapt as needed to the actual request):",
        ]
        lines.extend(f"  {step.order}. {step.tool} - {step.purpose}" for step in plan.steps)
        if plan.target_documents:
            lines.append("Document IDs mentioned in the request: " + ", ".join(plan.target_documents))
        return "\n".join(lines)
