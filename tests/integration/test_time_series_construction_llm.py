"""Scripted and live-Ollama LLM construction integration tests."""
from __future__ import annotations

from dataclasses import replace

import pytest

from stratflow.clients.context import LLMContext
from stratflow.services.construction_orchestrator import ConstructionOrchestrator

pytestmark = [pytest.mark.integration, pytest.mark.llm]


def test_scripted_source_selection_is_advisory_and_persisted(
        llm_config, equity_sources, scripted_llm, start_run):
    fake = scripted_llm([
        {"action": "inspect_candidate_quality"},
        {"action": "final", "recommendation": "Refinitiv",
         "rationale": "Best aggregate coverage", "confidence": "medium",
         "risk_flags": ["Review gaps"], "next_stage": "source_approval",
         "human_action": "Confirm source priority and proceed to gap filling"},
    ])
    llm_config = replace(llm_config, llm=replace(llm_config.llm, model="ollama_chat/test"))
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = start_run(worker, equity_sources, mode="llm")
        advice = worker.advise(run_id, "source_selection")
        run = worker.service.get(run_id)
        assert advice.recommendation == "Refinitiv"
        assert advice.next_stage == "source_approval"
        assert "Confirm" in advice.human_action
        assert run["stage"] == "awaiting_source_selection"
        assert run["state"]["llm_guidance"]["source_selection"]["recommendation"] == "Refinitiv"
        assert all("100." not in req.context and len(req.context) <= 6500
                   for req in fake.requests)


def test_scripted_gap_selection_cannot_bypass_human_gate(
        llm_config, equity_sources, scripted_llm, start_run):
    fake = scripted_llm([
        {"action": "final", "recommendation": "forward_fill",
         "rationale": "Causal baseline", "confidence": "low", "risk_flags": [],
         "next_stage": "gap_build_and_final_review",
         "human_action": "Build candidate and review before final approval"},
    ])
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = start_run(worker, equity_sources, mode="llm")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        advice = worker.advise(run_id, "gap_filling")
        assert advice.recommendation == "forward_fill"
        assert advice.next_stage == "gap_build_and_final_review"
        assert advice.human_action.startswith("Build candidate")
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"


def test_llm_cannot_use_unapproved_tool(
        llm_config, equity_sources, scripted_llm, start_run):
    fake = scripted_llm([{"action": "write_database"}])
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = start_run(worker, equity_sources, mode="llm")
        with pytest.raises(ValueError, match="unapproved"):
            worker.advise(run_id, "source_selection")
        assert worker.service.get(run_id)["stage"] == "awaiting_source_selection"


@pytest.mark.ollama
@pytest.mark.slow
def test_live_ollama_anomaly_powered_source_guidance(
        llm_config, equity_sources, local_ollama_ready, start_run):
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        run_id = start_run(worker, equity_sources, mode="llm", anomaly_method="statistical")
        advice = worker.advise(run_id, "source_selection")
        run = worker.service.get(run_id)
        assert advice.recommendation in equity_sources
        assert advice.model
        assert run["stage"] == "awaiting_source_selection"
        assert all(item["quality"]["anomaly_status"] == "completed"
                   for item in run["candidates"])


@pytest.mark.ollama
@pytest.mark.slow
def test_live_ollama_agent_template_guides_source_and_gap_stages(
        llm_config, equity_sources, local_ollama_ready):
    context = LLMContext(llm_config, origin="cli")
    with context, ConstructionOrchestrator(context) as worker:
        run_id = worker.start(
            "EQ_LIVE", equity_sources, mode="llm", asset_class="EQUITY",
            agent_id="data_quality_governance", prompt_id="select_two_best",
            prompt_values={"asset": "EQ_LIVE"}, anomaly_method="statistical")
        source_advice = worker.advise(run_id, "source_selection")
        state = worker.service.get(run_id)["state"]
        assert state["prompt_id"] == "select_two_best"
        assert state["agent_id"] == "data_quality_governance"
        assert source_advice.recommendation in equity_sources
        worker.service.approve_sources(run_id, [source_advice.recommendation], actor="integration-human")
        gap_advice = worker.advise(run_id, "gap_filling")
        assert gap_advice.recommendation
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"


def test_time_series_react_is_permitted_to_start(llm_config, equity_sources):
    context = LLMContext(llm_config, origin="test")
    with context, ConstructionOrchestrator(context) as worker:
        run_id = worker.start(
            "EQ_REACT", equity_sources, mode="llm", asset_class="EQUITY",
            agent_id="time_series_react", prompt_id="equity_time_series_react",
            prompt_values={"asset": "EQ_REACT"}, anomaly_method="statistical")
        run = worker.service.get(run_id)
        assert run["state"]["agent_id"] == "time_series_react"
        assert run["state"]["prompt_id"] == "equity_time_series_react"
        assert run["stage"] == "awaiting_source_selection"


def test_scripted_gap_recommendation_uses_gap_schema(
        llm_config, equity_sources, scripted_llm, start_run):
    fake = scripted_llm([
        {"action": "inspect_gap_constraints"},
        {"action": "final", "recommendation": "forward_fill",
         "rationale": "Pinned causal construction policy",
         "confidence": "high", "risk_flags": [],
         "next_stage": "gap_build_and_final_review",
         "human_action": "Review and confirm the gap method"},
    ])
    context = LLMContext(llm_config, origin="test")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = start_run(worker, equity_sources, mode="llm")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        advice = worker.advise(run_id, "gap_filling")
        assert advice.recommendation == "forward_fill"
        assert len(fake.requests) == 2
        assert fake.requests[1].response_format["type"] == "json_schema"
        schema = fake.requests[1].response_format["json_schema"]["schema"]
        assert schema["properties"]["recommendation"]["enum"] == ["forward_fill"]
        assert schema["properties"]["confidence"]["enum"] == ["low", "medium", "high"]


def test_gap_advice_is_pinned_to_persisted_policy(
        llm_config, equity_sources, scripted_llm, start_run):
    fake = scripted_llm([
        {"action": "inspect_gap_constraints"},
        {"action": "final", "recommendation": "forward_fill",
         "rationale": "Configured causal policy", "confidence": "high",
         "risk_flags": [], "next_stage": "gap_build_and_final_review",
         "human_action": "Review the configured method"},
        {"action": "inspect_gap_constraints"},
        {"action": "final", "recommendation": "forward_fill",
         "rationale": "Same persisted dataset and policy", "confidence": "high",
         "risk_flags": [], "next_stage": "gap_build_and_final_review",
         "human_action": "Review the configured method"},
    ])
    context = LLMContext(llm_config, origin="test")
    with context, ConstructionOrchestrator(context) as worker:
        worker.service._llm_client = fake
        worker.service._use_langgraph = False
        run_id = start_run(worker, equity_sources, mode="llm")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        first = worker.advise(run_id, "gap_filling")
        second = worker.advise(run_id, "gap_filling")
        assert first.recommendation == second.recommendation == "forward_fill"
        assert all(request.response_format["json_schema"]["schema"]["properties"]
                   ["recommendation"]["enum"] == ["forward_fill"]
                   for request in fake.requests
                   if request.response_format["json_schema"]["name"] == "construction_react_final")
