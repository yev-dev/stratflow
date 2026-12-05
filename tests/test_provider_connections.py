"""Offline tests for unified LiteLLM routing, OAuth token scoping, and Px."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import os
import pytest

from stratflow.clients import create_llm_client, create_embedding_client, configure_llm
from stratflow.clients.llm import LLMRequest
from stratflow.clients.provider_auth import (credential_for, litellm_transport,
                                          validate_proxy_url)
from stratflow.config import LLMSettings, EmbeddingSettings, load_app_config


def _answer(**kwargs):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="MODEL ANSWER"))],
        usage={"prompt_tokens": 5, "completion_tokens": 2},
    )


def test_env_token_provider_mapping(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_TOKEN", "key-from-env")
    monkeypatch.setenv("GITHUB_TOKEN", "github-from-env")
    assert credential_for("deepseek") == "key-from-env"
    assert credential_for("github") == "github-from-env"
    assert credential_for("deepseek", "override-value") == "override-value"


def test_user_env_precedes_workspace_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home.mkdir()
    workspace.mkdir()
    (home / ".env").write_text("GITHUB_TOKEN=user-token\n", encoding="utf-8")
    (workspace / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (workspace / ".env").write_text("GITHUB_TOKEN=workspace-token\n", encoding="utf-8")
    monkeypatch.setenv("STRATFLOW_HOME", str(home))
    monkeypatch.chdir(workspace)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert credential_for("github") == "user-token"


def test_deepseek_route_and_request_token_precedence(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_TOKEN", "env-secret")
    collected = []
    def completion(**kw):
        collected.append(kw)
        return _answer(**kw)
    settings = configure_llm(LLMSettings(), provider="deepseek")
    client = create_llm_client(settings, completion_fn=completion)
    resp = client.request(LLMRequest("What is value at risk?", api_token="request-secret"))
    assert resp.text == "MODEL ANSWER"
    assert collected[0]["model"].startswith("deepseek/")
    assert collected[0]["api_key"] == "request-secret"
    assert "secret" not in repr(client.settings) and "secret" not in repr(LLMRequest("q", api_token="secret"))
    assert client.settings.api_base is None


def test_factory_all_modes_preserve_provider_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_TOKEN", "my-key")
    called = []
    def completion(**kwargs):
        called.append(kwargs)
        return _answer()
    for mode in ("single", "batched", "budgeted"):
        settings = replace(configure_llm(LLMSettings(), provider="deepseek"), mode=mode,
                           budget_min_interval_seconds=0)
        client = create_llm_client(settings, completion_fn=completion)
        assert client.request(LLMRequest("say hello")).text == "MODEL ANSWER"
    assert all(call["api_key"] == "my-key" for call in called)


def test_switch_provider_does_not_reuse_prior_secret():
    local = replace(LLMSettings(), api_token="local-only-secret")
    hosted = configure_llm(local, provider="github")
    assert hosted.api_token is None
    hosted = configure_llm(local, provider="deepseek", api_token="deepseek-secret")
    assert hosted.api_token == "deepseek-secret"


def test_github_direct_and_proxied_use_litellm(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-copilot-oauth")
    import stratflow.clients.provider_auth as auth
    monkeypatch.setattr(auth, "proxy_url_for", lambda settings: None)
    seen = []

    def completion(**params):
        # This is the same completion(**kwargs) interface used by every provider.
        token_dir = os.environ.get("GITHUB_COPILOT_TOKEN_DIR")
        assert token_dir and Path(token_dir, "access-token").read_text() == "synthetic-copilot-oauth"
        seen.append((params["model"], params.get("api_key"), os.environ.get("HTTPS_PROXY")))
        return _answer()

    for provider in ("github",):
        for mode in ("single", "batched", "budgeted"):
            s = replace(configure_llm(LLMSettings(), provider=provider,
                                      model="github_copilot/gpt-5-mini"), mode=mode,
                        budget_min_interval_seconds=0)
            client = create_llm_client(s, completion_fn=completion)
            assert client.request(LLMRequest("Assess risk")).text == "MODEL ANSWER"
    assert len(seen) == 6
    assert all(m.startswith("github_copilot/") and secret is None for m, secret, _ in seen)
    assert seen[0][2] != "http://127.0.0.1:3128"
    assert seen[3][2] == "http://127.0.0.1:3128"
    assert "GITHUB_COPILOT_TOKEN_DIR" not in os.environ


def test_github_oauth_login_without_explicit_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("COPILOT_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    seen = []
    def call(**params):
        seen.append(params)
        return _answer()
    s = configure_llm(LLMSettings(), provider="github",
                      model="github_copilot/gpt-5-mini")
    assert create_llm_client(s, completion_fn=call).request(LLMRequest("Q")).text == "MODEL ANSWER"
    assert seen[0]["model"].startswith("github_copilot/")
    assert "api_key" not in seen[0]


def test_request_token_is_temporary_and_takes_precedence(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "wrong-env-token")
    saved_path = None
    def completion(**kwargs):
        nonlocal saved_path
        saved_path = Path(os.environ["GITHUB_COPILOT_TOKEN_DIR"])
        assert (saved_path / "access-token").read_text() == "request-override"
        assert not (saved_path.stat().st_mode & 0o077)
        assert not ((saved_path / "access-token").stat().st_mode & 0o077)
        return _answer()
    s = configure_llm(LLMSettings(), provider="github",
                      model="github_copilot/gpt-5-mini")
    create_llm_client(s, completion_fn=completion).request(LLMRequest("Q", api_token="request-override"))
    assert saved_path is not None and not saved_path.exists()


def test_proxy_url_validation_and_env_scoping(monkeypatch):
    assert validate_proxy_url("http://127.0.0.1:3128") == ("127.0.0.1", 3128)
    for bad in ("https://127.0.0.1:3128", "http://user:pw@127.0.0.1:3128",
                "http://evil.internal:3128", "http://127.0.0.1:123"):
        with pytest.raises(ValueError):
            validate_proxy_url(bad)
    import stratflow.clients.provider_auth as auth
    monkeypatch.setattr(auth, "proxy_url_for", lambda _: "http://127.0.0.1:3128")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    with litellm_transport(replace(LLMSettings(), proxy_mode="px")):
        assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:3128"
    assert "HTTPS_PROXY" not in os.environ


def test_embedding_different_provider_and_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "embedding-env-key")
    observed = []
    def fake_embedding(**params):
        observed.append(params)
        return SimpleNamespace(data=[{"index": 0, "embedding": [0.1, 0.2]}])
    settings = EmbeddingSettings(model="openai/text-embedding-3-small", api_base=None)
    vectors = create_embedding_client(settings, embedding_fn=fake_embedding).embed_documents(["text"])
    assert vectors.shape == (1, 2)
    assert observed[0]["api_key"] == "embedding-env-key"


def test_embedding_can_use_litellm_compatible_provider(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-copilot-oauth")
    seen = []
    def fake_embedding(**params):
        seen.append(params)
        assert Path(os.environ["GITHUB_COPILOT_TOKEN_DIR"], "access-token").exists()
        return SimpleNamespace(data=[{"index": 0, "embedding": [0.1, 0.2]}])
    s = EmbeddingSettings(model="github_copilot/text-embedding-model", api_base=None)
    assert create_embedding_client(s, embedding_fn=fake_embedding).embed_documents(["text"]).shape == (1, 2)
    assert seen[0]["model"].startswith("github_copilot/")
    assert "api_key" not in seen[0]


def test_settings_profile_env_does_not_contain_token(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_TOKEN", "private-value")
    config = load_app_config(profile="dev")
    assert "private-value" not in repr(config)
    assert config.llm.api_token is None


def test_github_copilot_is_not_legacy_litellm_provider():
    with pytest.raises(ValueError, match="github_copilot/MODEL"):
        configure_llm(LLMSettings(), provider="github", model="github/some-model")


@pytest.mark.parametrize("provider,model,uses_api_key", [
    ("ollama", "ollama_chat/llama3.2", False),
    ("openai", "openai/gpt-4o-mini", True),
    ("anthropic", "anthropic/claude-sonnet-4-5", True),
    ("azure", "azure/gpt-4o-mini", True),
    ("deepseek", "deepseek/deepseek-chat", True),
    ("custom", "custom/custom-model", True),
    ("github", "github_copilot/gpt-5-mini", False),
])
def test_litellm_factory_uses_shared_provider_adapter(monkeypatch, provider, model,
                                                     uses_api_key):
    token = "provider-secret"
    calls = []

    def completion(**params):
        calls.append(params)
        return _answer()

    monkeypatch.setattr("stratflow.clients.provider_auth.proxy_url_for", lambda _settings: None)
    base = load_app_config(profile="dev").llm
    settings = configure_llm(base, provider=provider, model=model,
                             api_token=token, api_base=None)
    client = create_llm_client(settings, completion_fn=completion)
    assert client.request(LLMRequest("Q")).text == "MODEL ANSWER"
    assert calls[0]["model"] == model
    assert (calls[0].get("api_key") == token) is uses_api_key
    if model.endswith("gpt-5-mini"):
        assert "max_completion_tokens" in calls[0]
        assert "max_tokens" not in calls[0]


def test_deepseek_reasoning_model_gets_room_for_final_answer(monkeypatch):
    collected = []

    def completion(**kwargs):
        collected.append(kwargs)
        return _answer(**kwargs)

    monkeypatch.setattr(
        "stratflow.clients.litellm_adapter._model_info",
        lambda _model: {"supports_reasoning": True},
    )
    settings = replace(
        configure_llm(LLMSettings(), provider="deepseek", model="deepseek/deepseek-flash",
                      api_token="test-token"),
        max_tokens=350,
    )
    client = create_llm_client(settings, completion_fn=completion)
    assert client.request(LLMRequest("Return JSON")).text == "MODEL ANSWER"
    assert collected[0]["max_tokens"] >= 2048


def test_empty_provider_message_reports_litellm_response_details():
    def completion(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=""), finish_reason="length")],
            usage={"prompt_tokens": 20, "completion_tokens": 2048},
            model="deepseek/deepseek-flash",
        )

    settings = configure_llm(
        LLMSettings(), provider="deepseek", model="deepseek/deepseek-flash",
        api_token="test-token")
    client = create_llm_client(settings, completion_fn=completion)
    with pytest.raises(ValueError, match="finish_reason=length.*output_tokens=2048"):
         client.request(LLMRequest("Return JSON"))


def test_structured_litellm_content_parts_are_preserved_without_truncation():
    long_text = '{"question":"' + ("detail " * 1500) + '"}'

    def completion(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=[
                    {"type": "text", "text": long_text[:4000]},
                    SimpleNamespace(text=long_text[4000:]),
                ]),
                finish_reason="stop",
            )],
            usage={"prompt_tokens": 20, "completion_tokens": 2000},
            model="deepseek/deepseek-chat",
        )

    settings = configure_llm(
        LLMSettings(), provider="deepseek", model="deepseek/deepseek-chat",
        api_token="test-token")
    response = create_llm_client(settings, completion_fn=completion).request(
        LLMRequest("Return clarification JSON"))
    assert response.text == long_text


def test_nonempty_litellm_length_response_is_rejected_as_truncated():
    def completion(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"question":"incomplete'),
                finish_reason="length",
            )],
            usage={"prompt_tokens": 20, "completion_tokens": 4096},
            model="deepseek/deepseek-flash",
        )

    settings = configure_llm(
        LLMSettings(), provider="deepseek", model="deepseek/deepseek-flash",
        api_token="test-token")
    client = create_llm_client(settings, completion_fn=completion)
    with pytest.raises(ValueError, match="truncated.*finish_reason=length"):
        client.request(LLMRequest("Return JSON"))


def test_request_scoped_json_response_format_is_forwarded():
    captured = {}

    def completion(**kwargs):
        captured.update(kwargs)
        return _answer()

    settings = configure_llm(
        LLMSettings(), provider="ollama", model="ollama_chat/llama3.2",
        api_base="http://localhost:11434")
    response = create_llm_client(settings, completion_fn=completion).request(
        LLMRequest("Return JSON", response_format={"type": "json_object"}))
    assert response.text == "MODEL ANSWER"
    assert captured["response_format"] == {"type": "json_object"}


def test_ollama_never_forwards_optional_api_key():
    captured = {}

    def completion(**kwargs):
        captured.update(kwargs)
        return _answer()

    settings = configure_llm(
        LLMSettings(api_token="accidental-ollama-token"), provider="ollama",
        model="ollama_chat/llama3.2", api_base="http://localhost:11434")
    create_llm_client(settings, completion_fn=completion).request(LLMRequest("Q"))
    assert "api_key" not in captured


def test_github_profile_false_still_uses_oauth_transport(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic-copilot-oauth")
    seen = {}

    def completion(**params):
        seen.update(params)
        assert Path(os.environ["GITHUB_COPILOT_TOKEN_DIR"], "access-token").read_text() == "synthetic-copilot-oauth"
        return _answer()

    base = load_app_config(profile="dev").llm
    settings = configure_llm(base, provider="github",
                             model="github_copilot/claude-haiku-4.5",
                             api_token="synthetic-copilot-oauth", api_base=None)
    assert settings.forward_api_token is False
    create_llm_client(settings, completion_fn=completion).request(LLMRequest("Q"))
    assert "api_key" not in seen
