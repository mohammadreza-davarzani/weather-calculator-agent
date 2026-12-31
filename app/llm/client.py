import os
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class LLMError(Exception):
    """Base exception for LLM client errors."""


class LLMConnectionError(LLMError):
    """Raised when the Ollama server cannot be reached."""


class LLMAPIError(LLMError):
    """Raised when Ollama returns an unsuccessful HTTP response."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an invalid response."""


class ToolFunctionCall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    function: ToolFunctionCall


class LLMMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    message: LLMMessage


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.2,
        think: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            )
        ).rstrip("/")

        self.model = model or os.getenv(
            "OLLAMA_MODEL",
            "qwen3.5:9b",
        )

        self.temperature = temperature
        self.think = think

        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMMessage:
        if not messages:
            raise ValueError("Messages cannot be empty.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": self.temperature,
            },
        }

        if tools is not None:
            payload["tools"] = tools

        try:
            response = self._client.post(
                "/api/chat",
                json=payload,
            )
            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            raise LLMAPIError(
                f"Ollama returned HTTP {exc.response.status_code}."
            ) from exc

        except httpx.RequestError as exc:
            raise LLMConnectionError("Could not connect to the Ollama server.") from exc

        try:
            data = response.json()
            parsed_response = LLMResponse.model_validate(data)

        except (ValueError, ValidationError) as exc:
            raise LLMResponseError("Ollama returned an invalid response.") from exc

        return parsed_response.message

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
