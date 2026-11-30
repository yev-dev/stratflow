"""Provider-aware LiteLLM response extraction with raw fallback."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExtractedResponse:
    text: str
    raw_text: str
    warning: str = ""


class ResponseAdapter(ABC):
    """Convert a LiteLLM-normalized provider message into application text."""

    @abstractmethod
    def extract(self, message: Any) -> ExtractedResponse:
        raise NotImplementedError

    @staticmethod
    def content_text(content: Any) -> str:
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict)
                else str(getattr(part, "text", ""))
                for part in content
            )
        return str(content or "")


class ContentResponseAdapter(ResponseAdapter):
    """Default adapter for LiteLLM-normalized chat message content."""

    def extract(self, message: Any) -> ExtractedResponse:
        content = self.content_text(getattr(message, "content", ""))
        return ExtractedResponse(text=content, raw_text=content)


class RawFallbackResponseAdapter(ResponseAdapter):
    """Last-resort adapter retaining any provider-visible content as raw text."""

    def extract(self, message: Any) -> ExtractedResponse:
        raw = self.content_text(getattr(message, "content", ""))
        return ExtractedResponse(
            text=raw,
            raw_text=raw,
            warning="Provider-specific response extraction failed; retained LiteLLM raw text.",
        )


class OllamaResponseAdapter(ContentResponseAdapter):
    pass


class DeepSeekResponseAdapter(ContentResponseAdapter):
    pass


class OpenAIResponseAdapter(ContentResponseAdapter):
    pass


class AnthropicResponseAdapter(ContentResponseAdapter):
    pass


class AzureResponseAdapter(ContentResponseAdapter):
    pass


class GitHubResponseAdapter(ContentResponseAdapter):
    pass


class ResponseAdapterFactory:
    _adapters: dict[str, type[ResponseAdapter]] = {
        "ollama": OllamaResponseAdapter,
        "deepseek": DeepSeekResponseAdapter,
        "openai": OpenAIResponseAdapter,
        "anthropic": AnthropicResponseAdapter,
        "azure": AzureResponseAdapter,
        "github": GitHubResponseAdapter,
        "github_proxied": GitHubResponseAdapter,
        "custom": ContentResponseAdapter,
    }

    @classmethod
    def create(cls, provider: str) -> ResponseAdapter:
        adapter = cls._adapters.get(provider, ContentResponseAdapter)
        return adapter()

    @classmethod
    def extract(cls, provider: str, message: Any) -> ExtractedResponse:
        try:
            return cls.create(provider).extract(message)
        except Exception as exc:
            fallback = RawFallbackResponseAdapter().extract(message)
            return ExtractedResponse(
                text=fallback.text,
                raw_text=fallback.raw_text,
                warning=(f"{fallback.warning} Adapter error: {type(exc).__name__}."),
            )
