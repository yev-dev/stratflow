"""Shared fixtures for time-series construction integration modes."""
from __future__ import annotations

from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest

from stratflow.clients.llm import LLMResponse
from stratflow.clients.models import list_ollama_models
from stratflow.config import load_app_config

pytestmark = pytest.mark.integration
OLLAMA_MODEL = os.getenv("STRATFLOW_TEST_OLLAMA_MODEL", "ollama_chat/llama3.2")
OLLAMA_BASE = os.getenv("STRATFLOW_TEST_OLLAMA_API_BASE", "http://localhost:11434")


@pytest.fixture
def equity_sources() -> dict[str, pd.Series]:
    index = pd.bdate_range("2025-01-02", periods=180)
    rng = np.random.default_rng(20251129)
    clean = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.009, len(index)))), index=index)
    reuters = clean.copy()
    reuters.iloc[[20, 75, 76, 120]] = np.nan
    bloomberg = clean.copy()
    bloomberg.iloc[45] *= 1.08
    bloomberg.iloc[90:92] = np.nan
    refinitiv = clean * (1 + rng.normal(0, 0.0004, len(index)))
    refinitiv.iloc[130:134] = np.nan
    return {"Reuters": reuters, "Bloomberg": bloomberg, "Refinitiv": refinitiv}


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    base = load_app_config(profile="dev")
    return replace(
        base,
        database=replace(base.database, sqlite_path=str(tmp_path / "construction.sqlite3")),
        llm=replace(base.llm, enabled=False),
        construction=replace(base.construction, llm_context_enabled=False),
    )


@pytest.fixture
def llm_config(config):
    return replace(
        config,
        llm=replace(
            config.llm,
            enabled=True,
            provider="ollama",
            model=OLLAMA_MODEL,
            api_base=OLLAMA_BASE,
            mode="standard",
            max_tokens=1024,
        ),
        construction=replace(config.construction, llm_context_enabled=True),
    )


@pytest.fixture
def rl_config(config, tmp_path):
    return replace(
        config,
        construction=replace(config.construction, rl_enabled=True),
        rl=replace(config.rl, policy_path=str(tmp_path / "construction_policy.json")),
    )


class ScriptedConstructionLLM:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.requests = []

    def request(self, request):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected LLM call")
        return LLMResponse(
            text=json.dumps(self.responses.pop(0)),
            model="ollama_chat/integration-fixture",
            usage={"prompt_tokens": 20, "completion_tokens": 30},
        )


@pytest.fixture
def scripted_llm():
    return ScriptedConstructionLLM


@pytest.fixture
def start_run():
    def start(worker, equity_sources, *, mode="deterministic", **kwargs):
        return worker.start(
            "EQ_TEST",
            equity_sources,
            asset_class="EQUITY",
            mode=mode,
            prompt_id="select_two_best",
            prompt_values={"asset": "EQ_TEST"},
            **kwargs,
        )
    return start


@pytest.fixture
def finish_run():
    def finish(worker, run_id, *, priority=("Reuters", "Bloomberg"), method="forward_fill"):
        worker.service.approve_sources(run_id, list(priority), actor="test-sme",
                                      comment="Explicit source gate approval")
        worker.service.build_candidate(run_id, method=method, allow_lookahead=False)
        return worker.service.review_final(
            run_id, approve=True, actor="test-reviewer", comment="Explicit final approval")
    return finish


@pytest.fixture
def local_ollama_ready():
    if os.getenv("STRATFLOW_RUN_OLLAMA_TESTS") != "1":
        pytest.skip("Set STRATFLOW_RUN_OLLAMA_TESTS=1 to run local Ollama integration")
    try:
        models = list_ollama_models(OLLAMA_BASE)
    except (OSError, TimeoutError, ValueError, TypeError) as exc:
        pytest.skip(f"Ollama unavailable at {OLLAMA_BASE}: {exc}")
    normalized = OLLAMA_MODEL.removeprefix("ollama_chat/").removeprefix("ollama/")
    if not any(model.removeprefix("ollama_chat/").removeprefix("ollama/") == normalized
               for model in models):
        pytest.skip(f"Ollama model not installed: {OLLAMA_MODEL}")
    return True
