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
    assert configure_llm(prod, provider="github").budget_max_calls == 2
    assert configure_llm(prod, provider="github_proxied").budget_max_segments == 1
    assert configure_llm(dev, provider="github").mode == "budgeted"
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
        budget_max_calls: 3
""")
    config = load_app_config(path, profile="data")
    assert configure_llm(config.llm, provider="deepseek").mode == "standard"
    assert configure_llm(config.llm, provider="github").budget_max_calls == 3
    assert configure_llm(config.llm, provider="github").mode == "budgeted"
    assert configure_llm(config.llm, provider="ollama").mode == "batched"


def test_factory_still_uses_litellm_completion_for_every_client(monkeypatch):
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
