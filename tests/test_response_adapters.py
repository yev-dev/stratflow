from types import SimpleNamespace

from stratflow.clients.response_adapters import (
    DeepSeekResponseAdapter,
    OllamaResponseAdapter,
    ResponseAdapterFactory,
)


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
