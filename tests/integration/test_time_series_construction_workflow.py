"""Front-to-back time-series construction integration and TDD contract tests."""
from __future__ import annotations

from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest

from stratflow.clients.context import LLMContext
from stratflow.clients.llm import LLMResponse
from stratflow.clients.models import list_ollama_models
from stratflow.config import load_app_config
from stratflow.services.construction_orchestrator import ConstructionOrchestrator


pytestmark = pytest.mark.integration
pytestmark = [pytest.mark.integration, pytest.mark.skip(
    reason="Superseded by deterministic, LLM and RL integration modules")]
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


def _start(worker, equity_sources, *, mode="deterministic", **kwargs):
    return worker.start(
        "EQ_TEST",
        equity_sources,
        asset_class="EQUITY",
        mode=mode,
        prompt_id="select_two_best",
        prompt_values={"asset": "EQ_TEST"},
        **kwargs,
    )


def _finish(worker, run_id, *, priority=("Reuters", "Bloomberg"), method="forward_fill"):
    worker.service.approve_sources(run_id, list(priority), actor="test-sme",
                                  comment="Explicit source gate approval")
    worker.service.build_candidate(run_id, method=method, allow_lookahead=False)
    return worker.service.review_final(
        run_id, approve=True, actor="test-reviewer", comment="Explicit final approval")


def test_01_front_to_back_equity_construction_with_two_human_gates(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        assert worker.service.get(run_id)["stage"] == "awaiting_source_selection"
        approved_id = _finish(worker, run_id)
        run = worker.service.get(run_id)
        assert run["stage"] == "approved"
        assert approved_id == run["state"]["approved_series_id"]
        assert worker.service.store.select_series(approved_id).isna().sum() == 0


def test_02_anomaly_screening_persists_quality_and_scores(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources, anomaly_method="statistical")
        run = worker.service.get(run_id)
        assert len(run["candidates"]) == 3
        assert all(item["quality"]["anomaly_status"] == "completed" for item in run["candidates"])
        assert all(item["score_series_id"] for item in run["candidates"])


@pytest.mark.parametrize("detector", ["statistical", "ml", "vector"])
def test_03_supported_anomaly_detectors_complete(config, equity_sources, detector):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources, anomaly_method=detector)
        assert all(item["quality"]["anomaly_status"] == "completed"
                   for item in worker.service.get(run_id)["candidates"])


def test_04_playbook_and_agent_are_persisted(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        state = worker.service.get(run_id)["state"]
        assert state["prompt_id"] == "select_two_best"
        assert state["agent_id"] == "data_quality_governance"
        assert state["stage_agents"]["source_selection"] == "data_quality_governance"


def test_05_scripted_llm_source_selection_is_advisory_and_persisted(llm_config, equity_sources):
    fake = ScriptedConstructionLLM([
        {"action": "inspect_candidate_quality"},
        {"action": "final", "recommendation": "Refinitiv",
         "rationale": "Best aggregate coverage", "confidence": "medium", "risk_flags": ["Review gaps"]},
    ])
    llm_config = replace(llm_config, llm=replace(llm_config.llm, model="ollama_chat/test"))
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = _start(worker, equity_sources, mode="llm")
        advice = worker.advise(run_id, "source_selection")
        run = worker.service.get(run_id)
        assert advice.recommendation == "Refinitiv"
        assert run["stage"] == "awaiting_source_selection"
        assert run["state"]["llm_guidance"]["source_selection"]["recommendation"] == "Refinitiv"
        assert all("100." not in req.context and len(req.context) <= 6500
                   for req in fake.requests)


def test_06_scripted_llm_gap_selection_cannot_bypass_human_gate(llm_config, equity_sources):
    fake = ScriptedConstructionLLM([
        {"action": "final", "recommendation": "forward_fill",
         "rationale": "Causal baseline", "confidence": "low", "risk_flags": []},
    ])
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = _start(worker, equity_sources, mode="llm")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        advice = worker.advise(run_id, "gap_filling")
        assert advice.recommendation == "forward_fill"
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"


def test_07_llm_cannot_use_unapproved_tool(llm_config, equity_sources):
    fake = ScriptedConstructionLLM([{"action": "write_database"}])
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = _start(worker, equity_sources, mode="llm")
        with pytest.raises(ValueError, match="unapproved"):
            worker.advise(run_id, "source_selection")
        assert worker.service.get(run_id)["stage"] == "awaiting_source_selection"


@pytest.mark.parametrize("method", ["forward_fill", "rolling_median", "kalman"])
def test_08_causal_fillers_preserve_observations(config, equity_sources, method):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        comparison = worker.service.build_candidate(run_id, method=method)
        assert comparison["observed_values_changed"] == 0
        assert comparison["missing_after"] == 0


def test_09_rejection_returns_to_gap_stage_and_can_retry(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        worker.service.build_candidate(run_id, method="forward_fill")
        assert worker.service.review_final(run_id, approve=False, actor="reviewer") is None
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"
        worker.service.build_candidate(run_id, method="kalman")
        assert worker.service.get(run_id)["stage"] == "awaiting_final_approval"


def test_10_source_priority_controls_lineage(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Bloomberg", "Reuters"], actor="human")
        lineage = worker.service.store.get_construction_lineage(run_id)
        counts = pd.Series([row["source"] for row in lineage]).value_counts()
        assert counts.index[0] == "Bloomberg"
        assert worker.service.get(run_id)["state"]["selected_sources"] == ["Bloomberg", "Reuters"]


def test_11_stage_guards_prevent_skipping_approvals(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
        with pytest.raises(ValueError, match="Approve source selection"):
            worker.service.build_candidate(run_id, method="forward_fill")
        with pytest.raises(ValueError, match="must await final review"):
            worker.service.review_final(run_id, approve=True, actor="human")
        worker.service.approve_sources(run_id, ["Reuters"], actor="human")
        worker.service.build_candidate(run_id, method="forward_fill")
        worker.service.review_final(run_id, approve=True, actor="human")


def test_12_run_resumes_across_service_restart(config, equity_sources):
    with ConstructionOrchestrator(config) as worker:
        run_id = _start(worker, equity_sources)
    with ConstructionOrchestrator(config) as reopened:
        run = reopened.service.get(run_id)
        assert run["stage"] == "awaiting_source_selection"
        assert len(run["candidates"]) == 3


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


@pytest.mark.ollama
@pytest.mark.slow
def test_13_live_ollama_anomaly_powered_llm_source_guidance(
        llm_config, equity_sources, local_ollama_ready):
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        run_id = _start(worker, equity_sources, mode="llm", anomaly_method="statistical")
        advice = worker.advise(run_id, "source_selection")
        run = worker.service.get(run_id)
        assert advice.recommendation in equity_sources
        assert advice.model
        assert run["stage"] == "awaiting_source_selection"
        assert all(item["quality"]["anomaly_status"] == "completed"
                   for item in run["candidates"])


@pytest.mark.ollama
@pytest.mark.slow
def test_14_live_ollama_agent_template_guides_source_selection_and_gap_stage(
        llm_config, equity_sources, local_ollama_ready):
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        run_id = worker.start(
            "EQ_LIVE", equity_sources, mode="llm", asset_class="EQUITY",
            agent_id="data_quality_governance", prompt_id="select_two_best",
            prompt_values={"asset": "EQ_LIVE"}, anomaly_method="statistical")
        source_advice = worker.advise(run_id, "source_selection")
        assert worker.service.get(run_id)["state"]["prompt_id"] == "select_two_best"
        assert worker.service.get(run_id)["state"]["agent_id"] == "data_quality_governance"
        assert source_advice.recommendation in equity_sources
        worker.service.approve_sources(run_id, [source_advice.recommendation], actor="integration-human")
        gap_advice = worker.advise(run_id, "gap_filling")
        assert gap_advice.recommendation
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"
