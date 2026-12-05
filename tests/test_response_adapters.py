from types import SimpleNamespace

import pytest

from stratflow.clients.model_catalogue import ModelCatalogue
from stratflow.clients.response_adapters import (
    DeepSeekResponseAdapter,
    OllamaResponseAdapter,
    ResponseAdapterFactory,
)
from stratflow.clients.models import configure_llm
from stratflow.config import LLMSettings


def test_factory_selects_provider_adapter():
    assert isinstance(ResponseAdapterFactory.create("ollama"), OllamaResponseAdapter)
    assert isinstance(ResponseAdapterFactory.create("deepseek"), DeepSeekResponseAdapter)


def test_adapter_preserves_exact_raw_text_for_provider_content():
    message = SimpleNamespace(content='{"action":"final","confidence":"high"}')
    result = ResponseAdapterFactory.extract("deepseek", message)
    assert result.text == message.content
    assert result.raw_text == message.content
    assert result.warning == ""


def test_adapter_fallback_keeps_raw_and_returns_message(monkeypatch):
    class BrokenAdapter:
        def extract(self, _message):
            raise TypeError("unsupported provider payload")

    monkeypatch.setattr(ResponseAdapterFactory, "create", lambda _provider: BrokenAdapter())
    message = SimpleNamespace(content='{"raw":"still available"}')
    result = ResponseAdapterFactory.extract("ollama", message)
    assert result.text == message.content
    assert result.raw_text == message.content
    assert "retained LiteLLM raw text" in result.warning
    assert "TypeError" in result.warning


def test_model_catalogue_cache_is_provider_endpoint_and_kind_scoped(tmp_path):
    catalogue = ModelCatalogue(tmp_path / "models.json")
    chat = catalogue.put("ollama", "http://localhost:11434", "chat", None,
                        ["ollama_chat/llama3.1:8b", "ollama_chat/llama3.2"])
    embeddings = catalogue.put("ollama", "http://localhost:11434", "embedding", None,
                               ["ollama/nomic-embed-text"])
    assert catalogue.get("ollama", "http://localhost:11434", "chat", None) == chat
    assert catalogue.get("ollama", "http://localhost:11434", "embedding", None) == embeddings
    assert catalogue.get("openai", "https://api.openai.com/v1", "chat", "key") is None


def test_github_proxied_provider_is_not_available():
    with pytest.raises(ValueError, match="Unsupported LiteLLM provider policy|Unsupported LLM provider"):
        configure_llm(LLMSettings(), provider="github_proxied")
