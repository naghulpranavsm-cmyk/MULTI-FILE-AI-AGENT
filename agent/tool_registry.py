"""Typed tool registry and safe deterministic tool execution layer."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

from utils.logging import get_logger

logger = get_logger("agent.tool_registry")


class ToolExecutionError(Exception):
    """Raised when a registered tool fails to validate or execute."""


class ToolResult(BaseModel):
    tool: str
    success: bool
    output: Any = None
    citations: list[str] = []
    error: str = ""
    duration_ms: float = 0.0

    def to_payload(self, max_chars: int = 6000) -> str:
        body = self.error if not self.success else json.dumps(self.output, ensure_ascii=False, default=str)
        if len(body) > max_chars:
            body = body[:max_chars] + "... [truncated]"
        return json.dumps(
            {"tool": self.tool, "success": self.success, "result": body},
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    args_schema: type[BaseModel]
    func: Callable[..., Any]
    category: str = "general"

    def as_langchain_tool(self) -> StructuredTool:
        return StructuredTool.from_function(
            func=self.func,
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
        )


class ToolRegistry:
    """Registry of deterministic tools callable by the LLM."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        func: Callable[..., Any],
        category: str = "general",
    ) -> None:
        self._tools[name] = RegisteredTool(name, description, args_schema, func, category)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def as_langchain_tools(self) -> list[StructuredTool]:
        return [tool.as_langchain_tool() for tool in self._tools.values()]

    def describe(self) -> list[dict[str, str]]:
        return [
            {"name": tool.name, "description": tool.description, "category": tool.category}
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        start = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool=name,
                success=False,
                error=f"Unknown tool '{name}'. Available tools: {', '.join(self.names)}",
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
            )
        try:
            validated = tool.args_schema.model_validate(arguments or {})
            result = tool.func(**validated.model_dump())
            citations = _extract_citations(result)
            return ToolResult(
                tool=name,
                success=True,
                output=result,
                citations=citations,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
            )
        except ValidationError as exc:
            error = f"Invalid arguments for '{name}': {exc.errors()[0]['msg']}"
            logger.warning("Validation failed for tool %s", name)
        except Exception as exc:
            error = f"Tool '{name}' failed: {type(exc).__name__}: {exc}"
            logger.error("Tool %s failed: %s", name, type(exc).__name__)
        return ToolResult(
            tool=name,
            success=False,
            error=error,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )


def _extract_citations(result: Any) -> list[str]:
    if not isinstance(result, dict):
        return []
    for key in ("citations", "sources"):
        items = result.get(key)
        if isinstance(items, list):
            values: list[str] = []
            for item in items:
                if isinstance(item, str):
                    values.append(item)
                elif isinstance(item, dict) and item.get("citation"):
                    values.append(str(item["citation"]))
            if values:
                return list(dict.fromkeys(values))
    return []
