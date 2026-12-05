"""Model-level client selection is shared by Python, dashboard, and CLI."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from stratflow.clients import configure_llm, create_llm_client, LLMRequest
from stratflow.clients.llm import LLMClient, BatchedLLMClient
from stratflow.clients.budgeted import BudgetedLLMClient, LLMCallBudgetExceeded
from stratflow.config import LLMSettings, PROFILES, load_app_config


def test_all_profiles_and_environment_specific_model_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.delenv("STRATFLOW_LLM_MODEL", raising=False)
    monkeypatch.delenv("STRATFLOW_LLM_PROVIDER", raising=False)
    assert "data" in PROFILES
    assert load_app_config(profile="dev").llm.mode == "standard"
    assert load_app_config(profile="data").llm.mode == "batched"
    dev = load_app_config(profile="dev").llm
    data = load_app_config(profile="data").llm
    prod = load_app_config(profile="prod").llm
    assert configure_llm(dev, provider="deepseek").mode == "budgeted"
    assert configure_llm(data, provider="deepseek").budget_max_calls == 3
    assert configure_llm(prod, provider="github", model="github_copilot/test-model").budget_max_calls == 5
    deepseek_dev = configure_llm(dev, provider="deepseek")
    deepseek_data = configure_llm(data, provider="deepseek")
    github_prod = configure_llm(prod, provider="github", model="github_copilot/test-model")
    assert deepseek_dev.provider == "deepseek"
    assert deepseek_data.provider == "deepseek"
    assert github_prod.provider == "github"
    assert configure_llm(dev, provider="github", model="github_copilot/test-model").mode == "standard"
    assert configure_llm(dev, provider="openai").mode == "batched"
    assert configure_llm(dev, provider="ollama", model="unknown-tag").mode == "standard"


def test_explicit_yaml_can_override_one_model_while_inheriting_others(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    path = tmp_path / "override.yaml"
    path.write_text("""llm:
  model_profiles:
    deepseek:
      deepseek/deepseek-chat:
        client_type: standard
    github:
      github_copilot/gpt-5-mini:
            client_type: budgeted
            budget_max_calls: 3
""")
    config = load_app_config(path, profile="data")
    assert configure_llm(config.llm, provider="deepseek").mode == "standard"
    assert configure_llm(config.llm, provider="github", model="github_copilot/gpt-5-mini").budget_max_calls == 3
    assert configure_llm(config.llm, provider="github", model="github_copilot/gpt-5-mini").mode == "budgeted"
    assert configure_llm(config.llm, provider="ollama").mode == "batched"


def test_factory_still_uses_litellm_completion_for_every_client(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_TOKEN", "testing-token")
    base = load_app_config(profile="dev").llm
    output = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                             usage={"prompt_tokens": 1})
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return output

    for name, expected in (("standard", LLMClient),
                           ("batched", BatchedLLMClient),
                           ("budgeted", BudgetedLLMClient)):
        settings = replace(configure_llm(base, provider="deepseek"), mode=name,
                           budget_min_interval_seconds=0)
        client = create_llm_client(settings, completion_fn=completion)
        assert type(client) is expected
        assert client.request(LLMRequest("Explain")).text == "ok"
    assert len(calls) == 3
    assert all(call["api_key"] == "testing-token" for call in calls)


def test_standard_has_no_application_call_counter():
    output = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="yes"))],
                             usage={})
    calls = []
    s = LLMSettings(mode="standard", budget_max_calls=1, budget_max_segments=1)

    def completion(**kwargs):
        calls.append(kwargs)
        return output

    client = create_llm_client(s, completion_fn=completion)
    for _ in range(12):
        client.request(LLMRequest("Q"))
    assert len(calls) == 12
    # No application-imposed cap; provider quotas and request context limits still apply.


def test_legacy_single_alias_and_invalid_model_config():
    assert type(create_llm_client(LLMSettings(mode="single"))) is LLMClient
    with pytest.raises(ValueError, match="client_type"):
        LLMSettings(model_profiles={"ollama": {"ollama_chat/test": {"client_type": "unlimited"}}})
    with pytest.raises(ValueError, match="unsafe"):
        LLMSettings(model_profiles={"deepseek": {"deepseek/a": {"api_token": "do-not-log"}}})
    with pytest.raises(ValueError, match="model_profiles"):
        LLMSettings(model_profiles=["invalid"])


def test_forward_api_token_is_profile_controlled():
    deepseek = LLMSettings(
        provider="deepseek",
        model="deepseek/deepseek-chat",
        model_profiles={
            "deepseek": {"deepseek/deepseek-chat": {"forward_api_token": False}},
        },
    ).for_model()
    assert deepseek.forward_api_token is False

    ollama = LLMSettings(
        provider="ollama",
        model="ollama_chat/llama3.2",
        model_profiles={
            "ollama": {"ollama_chat/llama3.2": {"forward_api_token": True}},
        },
    ).for_model()
    assert ollama.forward_api_token is True
