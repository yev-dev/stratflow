"""Offline tests; no provider connection required."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from stratflow.clients import LLMRequest, create_llm_client
from stratflow.clients.budgeted import (BudgetedLLMClient, LLMCallBudgetExceeded,
                                     ProviderRateLimitPaused, _NEXT_ALLOWED)
from stratflow.config import LLMSettings


def _fake_answer(**kwargs):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="concise"))],
                           usage={"total_tokens": 9})


def _settings(**kw):
    return replace(LLMSettings(mode="budgeted", model="test/budgeted",
                               max_context_chars=240, batch_context_chars=110,
                               budget_min_interval_seconds=0.0), **kw)


def test_short_context_one_call():
    _NEXT_ALLOWED.clear()
    client = create_llm_client(_settings(), completion_fn=_fake_answer)
    assert isinstance(client, BudgetedLLMClient)
    response = client.request(LLMRequest(prompt="Q", context="brief evidence"))
    assert response.text == "concise"
    assert response.batches == 1
    assert client.calls == 1


def test_bounded_map_reduce():
    _NEXT_ALLOWED.clear()
    calls = []
    def fake(**kwargs):
        calls.append(kwargs)
        return _fake_answer(**kwargs)
    client = create_llm_client(_settings(), completion_fn=fake)
    response = client.request(LLMRequest(prompt="Q", context="x" * 300))
    assert response.batches == 4
    assert len(calls) == 4


def test_reject_large_context_before_any_calls():
    _NEXT_ALLOWED.clear()
    client = create_llm_client(_settings(), completion_fn=_fake_answer)
    with pytest.raises(LLMCallBudgetExceeded, match="Retrieved evidence"):
        client.request(LLMRequest(prompt="Q", context="x" * 900))
    assert client.calls == 0


def test_cap_includes_previous_planner_calls():
    _NEXT_ALLOWED.clear()
    client = create_llm_client(_settings(budget_max_calls=2,
                                         budget_max_segments=1), completion_fn=_fake_answer)
    for _ in range(2):
        client.request(LLMRequest(prompt="plan"))
    with pytest.raises(LLMCallBudgetExceeded, match="budget reached"):
        client.request(LLMRequest(prompt="answer"))


def test_429_respects_large_retry_after_without_sleep():
    _NEXT_ALLOWED.clear()
    class TooManyRequests(Exception):
        status_code = 429
        headers = {"Retry-After": "180"}
    def fail(**kwargs):
        raise TooManyRequests()
    client = create_llm_client(_settings(), completion_fn=fail,
                               sleep_fn=lambda x: (_ for _ in ()).throw(AssertionError(x)))
    with pytest.raises(ProviderRateLimitPaused, match="HTTP 429"):
        client.request(LLMRequest(prompt="Q"))
    assert client.calls == 1


def test_quota_or_auth_not_retried():
    _NEXT_ALLOWED.clear()
    class Forbidden(Exception):
        status_code = 403
    calls = []
    def fail(**kwargs):
        calls.append(kwargs)
        raise Forbidden()
    client = create_llm_client(_settings(), completion_fn=fail)
    with pytest.raises(Forbidden):
        client.request(LLMRequest(prompt="Q"))
    assert len(calls) == 1
