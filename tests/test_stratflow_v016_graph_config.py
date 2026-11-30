"""Offline integration contracts for LangGraph routing, YAML, injected model and UI.

The miniature graph test double drives actual service/DB logic where LangGraph
isn't installed in CI; a separate real-LangGraph test runs when installed.
"""
from __future__ import annotations
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stratflow.config import (load_app_config, AppConfig, DatabaseSettings,
                              DashboardSettings, ConstructionSettings,
                              DEFAULT_CONFIG_DIR, DEFAULT_LLM_CONFIG_DIR)
from stratflow.llm_agents.tools import default_tool_registry, inspect_construction_run, ToolContext
from stratflow.llm_agents.catalogue import AgentCatalogue
from stratflow.services.construction_orchestrator import ConstructionOrchestrator
from stratflow.services.construction_prompts import load_construction_prompts
from stratflow.services.llm_diagnostics import test_llm_connection as check_connection
from stratflow.services.llm_diagnostics import inspect_llm_connection

ROOT = Path(__file__).resolve().parents[1]


def series(missing=(40, 41, 100)):
    result = pd.Series(101 + np.arange(160) * 0.04,
              index=pd.bdate_range("2025-01-02", periods=160), name="EQUITY")
    result.iloc[list(missing)] = np.nan
    return result


class GraphStub:
    """Only simulates documented StateGraph edge/node behavior; no inference."""
    def __init__(self, *args):
        self.nodes = {}
        self.edges = {}
        self.branches = {}

    def add_node(self, name, fn):
        self.nodes[name] = fn

    def add_edge(self, source, target):
        self.edges[source] = target

    def add_conditional_edges(self, source, decide, choices):
        self.branches[source] = (decide, choices)

    def compile(self):
        return self

    def invoke(self, initial, config=None):
        state = dict(initial)
        current = self.edges["__start__"]
        while current != "__end__":
            state.update(self.nodes[current](state) or {})
            current = (self.branches[current][1][self.branches[current][0](state)]
                       if current in self.branches else self.edges[current])
        return state


@pytest.fixture
def fake_langgraph(monkeypatch):
    package = types.ModuleType("langgraph")
    graph = types.ModuleType("langgraph.graph")
    graph.StateGraph = GraphStub
    graph.START = "__start__"
    graph.END = "__end__"
    monkeypatch.setitem(sys.modules, "langgraph", package)
    monkeypatch.setitem(sys.modules, "langgraph.graph", graph)


def test_yaml_reorganised_and_wheel_ready():
    assert (ROOT / "config/base.yaml").is_file()
    assert (ROOT / "llm_config/agents.yaml").is_file()
    assert (ROOT / "llm_config/prompts.yaml").is_file()
    assert (ROOT / "llm_config/agent_templates.yaml").is_file()
    assert not (ROOT / "config/llm_agents.yaml").exists()
    assert not (ROOT / "config/prompts.yaml").exists()
    assert not list((ROOT / "src/stratflow").rglob("*.yaml"))
    assert DEFAULT_LLM_CONFIG_DIR.is_dir()
    assert DEFAULT_CONFIG_DIR.is_dir()
    assert len(load_construction_prompts()) >= 10


def test_dashboard_settings_validation_and_sidebar_model_injection():
    cfg = load_app_config()
    assert cfg.dashboard.default_tab == "Time-Series Construction"
    assert "Model Evaluation" in cfg.dashboard.enabled_tabs
    assert "dashboard:" in (ROOT / "config/base.yaml").read_text()
    with pytest.raises(ValueError):
        DashboardSettings(default_tab="Not available")
    with pytest.raises(ValueError):
        DashboardSettings(enabled_tabs=("Agents & workflows", "Agents & workflows"))
    app = (ROOT / "dashboard/app.py").read_text()
    assert "PAGES[name](settings)" in app
    assert "on_change=\"rerun\"" in app
    assert "render_left_panel(settings)" in app
    panel = (ROOT / "dashboard/components/left_panel.py").read_text()
    assert "render_model_sanity(settings)" in panel
    assert "render_llm_connection(config)" in panel
    assert 'st.sidebar.radio' not in app


def test_catalogue_validates_all_trusted_tools():
    registry = default_tool_registry()
    catalogue = AgentCatalogue(known_tools=registry.names)
    assert len(catalogue.agents) >= 11
    assert "inspect_construction_run" in catalogue.agents["anomaly_detection"].tools
    assert "list_construction_actions" in registry.names
    assert all(set(x.tools) <= registry.names for x in catalogue.agents.values())


def test_connection_probe_never_reads_series():
    class Fake:
        def __init__(self): self.requests = []
        def request(self, request):
            self.requests.append(request)
            return types.SimpleNamespace(text="READY")
    fake = Fake()
    assert check_connection(load_app_config().llm, client=fake) == "READY"
    assert fake.requests[0].context == ""
    assert fake.requests[0].max_tokens <= 256
    with pytest.raises(ValueError):
        check_connection(load_app_config().llm, prompt="x" * 650, client=fake)


def test_all_deterministic_transitions_execute_through_graph(tmp_path, fake_langgraph):
    cfg = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "workflow.sqlite3")))
    with ConstructionOrchestrator(cfg) as app:
        original = series()
        run_id = app.start("EQUITY", {"VendorA": original}, mode="deterministic")
        rec = app.advise(run_id, "source_selection")
        assert rec.mode == "deterministic"
        assert rec.ordered_candidates == ("VendorA",)
        assert app.service.get(run_id)["stage"] == "awaiting_source_selection"
        with pytest.raises(ValueError):
            app.approve_sources(run_id, ["VendorA"], actor="")
        app.approve_sources(run_id, ["VendorA"], actor="Risk SME")
        assert app.service.get(run_id)["stage"] == "awaiting_gap_fill"
        assert app.advise(run_id, "gap_filling").recommendation == "forward_fill"
        metrics = app.build_candidate(run_id, method="forward_fill")
        assert metrics["filled"] == len(original.index[original.isna()])
        assert metrics["observed_values_changed"] == 0
        assert app.review_final(run_id, approve=True, actor="Risk SME")
        assert app.service.get(run_id)["stage"] == "approved"
        with pytest.raises(ValueError):
            app.advise(run_id, "source_selection")
    with ConstructionOrchestrator(cfg) as reloaded:
        record = reloaded.service.get(run_id)
        assert len(reloaded.service.store.get_construction_reasoning(run_id)) == 2
        assert record["state"]["workflow_guidance"]["source_selection"]["engine"] == "langgraph"
        assert record["state"]["approved_series_id"]
        ctx = ToolContext(cfg, reloaded.service.store, "agent-test", "anomaly_detection", "", {
            "construction_run_id": run_id,
        })
        obs = inspect_construction_run(ctx)
        assert json.loads(obs.summary)["stage"] == "approved"
        assert "price" not in obs.summary.lower()


def test_graph_rejects_unapproved_market_price_arrays(tmp_path, fake_langgraph):
    cfg = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "prices.db")))
    from stratflow.services.construction_graph import ConstructionGraphEngine
    with ConstructionOrchestrator(cfg) as app:
        run_id = app.start("EQUITY", {"A": series()})
        with pytest.raises(ValueError):
            ConstructionGraphEngine(app.service).invoke(run_id, "advise_source",
                prices=[10.1, 10.2])
        with pytest.raises(ValueError):
            app.build_candidate(run_id, method="forward_fill")
        assert app.service.get(run_id)["stage"] == "awaiting_source_selection"


def test_real_langgraph_integration_when_installed(tmp_path):
    pytest.importorskip("langgraph")
    cfg = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "real_graph.db")))
    with ConstructionOrchestrator(cfg) as app:
        run_id = app.start("EQUITY", {"A": series()})
        assert app.advise(run_id, "source_selection").recommendation == "A"
        app.approve_sources(run_id, ["A"], actor="SME")
        assert app.advise(run_id, "gap_filling").recommendation == "forward_fill"
        assert app.build_candidate(run_id, method="forward_fill")["observed_values_changed"] == 0
        assert app.review_final(run_id, approve=True, actor="SME")


def test_llm_mode_uses_injected_client_inside_graph_and_preserves_human_gate(tmp_path, fake_langgraph):
    class FakeModel:
        def __init__(self): self.requests = []
        def request(self, request):
            self.requests.append(request)
            answer = {"action": "final", "recommendation": "A", "rationale": "Fewest gaps",
                      "confidence": "medium", "risk_flags": []}
            return types.SimpleNamespace(text=json.dumps(answer), model="offline-model")

    from stratflow.config import LLMSettings
    from stratflow.db.sqlite_store import SQLiteDBStore
    from stratflow.services.construction_workflow import ConstructionWorkflowService
    client = FakeModel()
    cfg = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "graph_llm.db")),
              construction=ConstructionSettings(llm_context_enabled=True),
              llm=LLMSettings(enabled=True, provider="ollama", model="ollama_chat/test"))
    store = SQLiteDBStore(str(tmp_path / "graph_llm.db"))
    service = ConstructionWorkflowService(cfg, store=store, llm_client=client,
                                          use_langgraph=True)
    with ConstructionOrchestrator(cfg, service=service) as app:
        run_id = app.start("EQUITY", {"A": series()}, mode="llm")
        result = app.advise(run_id, "source_selection")
        assert result.mode == "llm" and result.recommendation == "A"
        assert app.service.get(run_id)["stage"] == "awaiting_source_selection"
        assert len(client.requests) == 1
        assert len(client.requests[0].context) < 8000
        assert "101.0" not in client.requests[0].context  # no raw price vector
        traces = app.service.store.get_construction_reasoning(run_id)
        assert len(traces) == 1 and traces[0]["mode"] == "llm"
        assert traces[0]["recommendation"] == "A"
    store.close()


def test_det_mode_does_not_instantiate_llm(tmp_path, fake_langgraph, monkeypatch):
    from stratflow.clients import factory
    monkeypatch.setattr(factory, "create_llm_client", lambda *a, **kw: (_ for _ in ()).throw(
                        AssertionError("deterministic mode must not call LiteLLM")))
    config = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "no_llm.db")))
    with ConstructionOrchestrator(config) as worker:
        run_id = worker.start("EQUITY", {"A": series()})
        assert worker.advise(run_id, "source_selection").recommendation == "A"


def test_llm_probe_reports_route_and_confirms_nonce():
    class ProbeClient:
        def request(self, request):
            from stratflow.clients.llm import LLMResponse
            token = request.prompt.rsplit("exact probe token: ", 1)[-1]
            return LLMResponse(text=f"READY {token}", model="deepseek/deepseek-chat",
                               usage={"completion_tokens": 8})

    settings = replace(load_app_config().llm, provider="deepseek",
                       model="deepseek/deepseek-chat", api_token="test-token")
    result = inspect_llm_connection(settings, prompt="Reply READY", client=ProbeClient(),
                                    max_tokens=80)
    assert result["text"].startswith("READY ")
    assert result["requested_model"] == "deepseek/deepseek-chat"
    assert result["reported_model"] == "deepseek/deepseek-chat"
    assert result["probe_confirmed"] is True
