"""Ollama model enumeration remains injectable and does not need a real server."""

from io import BytesIO

import pytest

from stratflow.clients.models import configure_llm, list_ollama_models, ollama_chat_model
from stratflow.config import LLMSettings


class FakeHTTPResponse(BytesIO):
    pass


def test_model_catalog_translates_tags_and_validates_provider():
    def fake_open(url, timeout):
        assert url == "http://localhost:11434/api/tags"
        assert timeout == 3
        return FakeHTTPResponse(b'{"models":[{"name":"llama3.2:latest"},'
                                b'{"name":"mistral:7b"}]}')

    assert list_ollama_models(opener=fake_open) == [
        "ollama_chat/llama3.2:latest", "ollama_chat/mistral:7b",
    ]
    assert ollama_chat_model("llama3.2") == "ollama_chat/llama3.2"
    assert configure_llm(LLMSettings(), provider="ollama",
                         model="mistral:7b").model == "ollama_chat/mistral:7b"
    assert configure_llm(LLMSettings(), provider="openai").model == "openai/gpt-4o-mini"
    with pytest.raises(ValueError, match="HTTP"):
        list_ollama_models("file:///etc/passwd")


def test_live_listing_uses_selected_token_and_follows_anthropic_pages(monkeypatch):
    import httpx
    from stratflow.clients.model_catalog import discover_chat_models

    def respond(request):
        assert request.url.host == "api.anthropic.com"
        assert request.headers["x-api-key"] == "session-token"
        second = request.url.params.get("after_id") == "first"
        return httpx.Response(200, json={
            "data": [{"id": "second" if second else "first"}],
            "has_more": not second, "last_id": "second" if second else "first",
        })

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    assert discover_chat_models("anthropic", None, "session-token", LLMSettings()) == [
        "anthropic/first", "anthropic/second"]
