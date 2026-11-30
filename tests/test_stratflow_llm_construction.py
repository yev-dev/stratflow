"""LLM-guided construction: injectable provider, safe context and durable reviews."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stratflow.clients.llm import LLMResponse
from stratflow.config import load_app_config
from stratflow.services.construction_workflow import ConstructionWorkflowService


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def request(self, request):
        self.requests.append(request)
        if not self.outputs:
            raise AssertionError("Unexpected LLM call")
        return LLMResponse(text=json.dumps(self.outputs.pop(0)), model="deepseek/deepseek-chat")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    conf = load_app_config(profile="dev")
    return replace(conf,
                   database=replace(conf.database, sqlite_path=str(tmp_path / "state.sqlite")),
                   llm=replace(conf.llm, enabled=True, provider="deepseek",
                               model="deepseek/deepseek-chat", api_base=None,
                               api_token="test_secret_not_logged"),
                   construction=replace(conf.construction, llm_context_enabled=True))


@pytest.fixture
def candidates():
    idx = pd.bdate_range("2025-01-01", periods=180)
    rng = np.random.default_rng(13)
    ref = pd.Series(99 * np.exp(np.cumsum(rng.normal(0, 0.008, len(idx)))), index=idx)
    a = ref.copy(); a.iloc[31] = np.nan; a.iloc[60:63] = np.nan
    b = ref.copy(); b.iloc[11] = np.nan; b.iloc[121] *= 1.015
    return {"Reuters": a, "Bloomberg": b}


def test_selected_model_injected_bounded_react_and_persisted_two_gates(setup, candidates):
    fake = ScriptedModel([
        {"action": "inspect_candidate_quality"},
        {"action": "final", "recommendation": "Bloomberg", "rationale": "Better coverage; inspect single spike",
         "confidence": "medium", "risk_flags": ["Check suspect tick"]},
        {"action": "inspect_available_actions"},
        {"action": "final", "recommendation": "forward_fill", "rationale": "A causal short-gap baseline",
         "confidence": "low", "risk_flags": ["Potential market shock"]},
    ])
    with ConstructionWorkflowService(setup, llm_client=fake, use_langgraph=False) as service:
        run_id = service.create_run("EQ_TEST", candidates)
        advice = service.llm_guidance(run_id, stage="source_selection")
        assert advice.model == setup.llm.model
        assert advice.provider == "deepseek"
        assert advice.tool_names == ("inspect_candidate_quality",)
        assert advice.recommendation == "Bloomberg"
        run = service.get(run_id)
        assert run["stage"] == "awaiting_source_selection"
        assert run["state"]["llm_guidance"]["source_selection"]["recommendation"] == "Bloomberg"
        assert any(e["event"] == "llm_source_selection_recommendation" for e in run["events"])
        # LLM recommends but never chooses vendor / approves a stage.
        with pytest.raises(ValueError, match="Approve source selection"):
            service.build_candidate(run_id)
        service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        gap = service.llm_guidance(run_id, stage="gap_filling")
        assert gap.recommendation == "forward_fill"
        assert service.get(run_id)["stage"] == "awaiting_gap_fill"
        comparison = service.build_candidate(run_id, method="forward_fill")
        assert comparison["observed_values_changed"] == 0
        assert service.get(run_id)["stage"] == "awaiting_final_approval"
        approved_id = service.review_final(run_id, approve=True, actor="human2")
        assert approved_id.endswith("/approved")
        assert service.get(run_id)["stage"] == "approved"
    assert len(fake.requests) == 4
    assert any('reconstruction_summary' in req.context and 'missing_count' in req.context
               for req in fake.requests)
    for request in fake.requests:
        assert "test_secret_not_logged" not in request.context
        assert "test_secret_not_logged" not in request.instructions
        assert "99." not in request.context  # never send raw reference prices
        assert "source" in request.context or "allowed" in request.context.lower()
    with ConstructionWorkflowService(setup) as reopened:
        assert reopened.get(run_id)["stage"] == "approved"
        assert len(reopened.get(run_id)["events"]) >= 5


def test_bad_llm_tool_and_invalid_recommendation_cannot_transition(setup, candidates):
    fake = ScriptedModel([{"action": "write_database"}])
    with ConstructionWorkflowService(setup, llm_client=fake, use_langgraph=False) as service:
        rid = service.create_run("EQ", candidates)
        with pytest.raises(ValueError, match="unapproved"):
            service.llm_guidance(rid, stage="source_selection")
        assert service.get(rid)["stage"] == "awaiting_source_selection"
        assert "llm_guidance" not in service.get(rid)["state"]

    fake = ScriptedModel([{"action": "final", "recommendation": "UnknownVendor",
                           "rationale": "not valid", "confidence": "high", "risk_flags": []}])
    with ConstructionWorkflowService(setup, llm_client=fake, use_langgraph=False) as service:
        rid = service.create_run("EQ2", candidates)
        with pytest.raises(ValueError, match="registered source"):
            service.llm_guidance(rid, stage="source_selection")
        assert service.get(rid)["stage"] == "awaiting_source_selection"


def test_disable_llm_and_no_rag_required(setup, candidates):
    config = replace(setup, llm=replace(setup.llm, enabled=False),
                     construction=replace(setup.construction, llm_context_enabled=False,
                                          rag_anomaly_enabled=False))
    with ConstructionWorkflowService(config) as service:
        rid = service.create_run("EQ", candidates, anomaly_method="statistical")
        with pytest.raises(ValueError, match="disabled"):
            service.llm_guidance(rid, stage="source_selection")
        assert service.get(rid)["stage"] == "awaiting_source_selection"
        service.approve_sources(rid, ["Reuters"], actor="human")
        service.build_candidate(rid, method="forward_fill")
        assert service.get(rid)["stage"] == "awaiting_final_approval"


def test_model_config_and_environment_names():
    root = Path(__file__).resolve().parents[1]
    assert "name: start_flow" in (root / "environment.yml").read_text()
    assert 'name = "stratflow"' in (root / "pyproject.toml").read_text()
    assert 'stratflow_construct = "stratflow.services.construction_cli:main"' in (
        root / "pyproject.toml").read_text()
    assert "llm_context_enabled: false" in (root / "config/base.yaml").read_text()
    assert "llm_context_enabled: true" in (root / "config/dev.yaml").read_text()
    assert (root / "dashboard/tabs/time_series_construction.py").is_file()


def test_langgraph_path_optional(setup, candidates):
    pytest.importorskip("langgraph")
    fake = ScriptedModel([{"action": "final", "recommendation": "Reuters",
                           "rationale": "Coverage", "confidence": "low", "risk_flags": []}])
    with ConstructionWorkflowService(setup, llm_client=fake) as service:
        rid = service.create_run("EQ", candidates)
        assert service.llm_guidance(rid, stage="source_selection").recommendation == "Reuters"


def test_review_records_persist_raw_and_normalized(setup, candidates):
    fake = ScriptedModel([
        {"action": "inspect_candidate_quality"},
        {"action": "final", "recommendation": "Bloomberg", "rationale": "Highest observed coverage",
         "confidence": "medium", "risk_flags": []},
        {"action": "inspect_available_actions"},
        {"action": "final", "recommendation": "forward_fill", "rationale": "A causal short-gap baseline",
         "confidence": "low", "risk_flags": ["Potential market shock"]},
    ])
    with ConstructionWorkflowService(setup, llm_client=fake, use_langgraph=False) as service:
        run_id = service.create_run("EQ_TEST", candidates)
        service.llm_guidance(run_id, stage="source_selection")
        service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        service.llm_guidance(run_id, stage="gap_filling")
        service.build_candidate(run_id, method="forward_fill")
        service.review_final(run_id, approve=True, actor="human2")
        rows = service.store.get_construction_reasoning(run_id)
    assert len(fake.requests) == 4
    source_call = rows[0]["evidence"]["provider_calls"][0]
    assert source_call["raw_response"] == json.dumps({"action": "inspect_candidate_quality"})
    assert source_call["normalized_response"] == {"action": "inspect_candidate_quality"}
    final_call = rows[0]["evidence"]["provider_calls"][-1]
    assert final_call["normalized_response"]["recommendation"] == "Bloomberg"
    assert json.loads(final_call["raw_response"])["rationale"] == "Highest observed coverage"
    assert rows[0]["agent"] == "anomaly_detection"
