"""Gemini LLM client wrapping LangChain's ChatGoogleGenerativeAI."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import settings
from utils.logging import get_logger

logger = get_logger("agent.llm_client")


class ToolBoundModel(Protocol):
    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage: ...


class LLMBackend(Protocol):
    @property
    def is_configured(self) -> bool: ...

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    def bind_tools(self, tools: Sequence[Any]) -> ToolBoundModel: ...


class GeminiClient:
    """Thin, testable adapter for Gemini text generation and native tool calling."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model = model or settings.gemini_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_output_tokens = max_output_tokens or settings.llm_max_output_tokens
        self._model: ChatGoogleGenerativeAI | None = None
        self._bound: ToolBoundModel | None = None
        self._bound_tools_key: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def model_instance(self) -> ChatGoogleGenerativeAI:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        if self._model is None:
            self._model = ChatGoogleGenerativeAI(
                model=self.model,
                google_api_key=self.api_key,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = self.model_instance.invoke(messages)
        return str(response.content or "")

    def bind_tools(self, tools: Sequence[Any]) -> ToolBoundModel:
        key = "|".join(getattr(tool, "name", str(tool)) for tool in tools)
        if self._bound is None or self._bound_tools_key != key:
            self._bound = self.model_instance.bind_tools(list(tools))
            self._bound_tools_key = key
        return self._bound


def build_messages(
    system_prompt: str,
    history: Sequence[dict[str, str]],
    user_prompt: str,
) -> list[BaseMessage]:
    messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    for item in history[-8:]:
        role = str(item.get("role", "")).lower()
        content = str(item.get("content", ""))
        if role == "assistant":
            messages.append(AIMessage(content=content))
        elif role == "user":
            messages.append(HumanMessage(content=content))
    messages.append(HumanMessage(content=user_prompt))
    return messages
