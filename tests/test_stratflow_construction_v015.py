"""Three-mode workflow/proxy/persistence contracts, no network or dashboard needed."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from stratflow.config import AppConfig, ConstructionSettings, DatabaseSettings, LLMSettings, RLSettings
from stratflow.db.sqlite_store import SQLiteDBStore
from stratflow.gap_filling import ProxyBase, create_gap_filler
from stratflow.config import GapFillingSettings
from stratflow.services.construction_prompts import load_construction_prompts, ConstructionPlan
from stratflow.services.construction_orchestrator import ConstructionOrchestrator
from stratflow.services.construction_workflow import ConstructionWorkflowService


def price_source(seed=2, miss=(30, 36, 78, 105), index=None):
    if index is None:
        index = pd.bdate_range("2025-01-02", periods=165)
    rng = np.random.default_rng(seed)
    value = 100 * np.exp(np.cumsum(rng.normal(.0003, .007, len(index))))
    series = pd.Series(value, index, name="EQUITY")
    if miss:
        series.iloc[list(miss)] = np.nan
    return series


def build(mode="deterministic", *, config=None, llm_client=None):
    settings = config or AppConfig(database=DatabaseSettings(sqlite_path=":memory:"),
        construction=ConstructionSettings(rl_enabled=True, llm_context_enabled=mode == "llm"),
        llm=LLMSettings(enabled=mode == "llm"))
    store = SQLiteDBStore(":memory:")
    service = ConstructionWorkflowService(settings, store=store,
                                          llm_client=llm_client, use_langgraph=False)
    return ConstructionOrchestrator(settings, service=service)


def test_prompt_library_renders_and_dates():
    library = load_construction_prompts()
    assert len(library) >= 7
    assert library["select_two_best"].plan.source_count == 2
    item = library["equity_proxy"]
    prompt = item.render({"asset": "ABC", "proxy": "INDEX", "start_date": "2025-01-01",
                          "end_date": "2025-08-01"})
    assert "ABC" in prompt and "INDEX" in prompt and "{{" not in prompt
    with pytest.raises(ValueError):
        item.render({"asset": "ABC"})
    with pytest.raises(ValueError):
        item.render({"asset": "ABC", "proxy": "INDEX", "start_date": "2025-08-01",
                     "end_date": "2025-01-01"})


def test_deterministic_full_workflow_resume_and_two_gates(tmp_path):
    pytest.importorskip("langgraph")
    config = AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path / "construction.db")),
                       construction=ConstructionSettings(rl_enabled=True))
    a = price_source(seed=1, miss=(24, 44, 57, 70))
    b = price_source(seed=1, miss=(30, 52, 73, 111))
    with ConstructionOrchestrator(config) as worker:
        rid = worker.start("EQUITY", {"Alpha": a, "Beta": b},
             prompt_id="select_two_best", prompt_values={"asset": "EQUITY"})
        advice = worker.advise(rid, "source_selection")
        assert len(advice.ordered_candidates) == 2
        assert worker.service.get(rid)["stage"] == "awaiting_source_selection"
        worker.service.approve_sources(rid, ["Alpha", "Beta"], actor="Analyst")
        assert worker.service.get(rid)["stage"] == "awaiting_gap_fill"
        rec = worker.advise(rid, "gap_filling")
        assert rec.recommendation == "forward_fill"
        worker.service.build_candidate(rid, method="forward_fill")
        assert worker.service.get(rid)["stage"] == "awaiting_final_approval"
        assert worker.service.review_final(rid, approve=False, actor="Analyst") is None
        assert worker.service.get(rid)["stage"] == "awaiting_gap_fill"
        worker.service.build_candidate(rid, method="forward_fill")
        output_id = worker.service.review_final(rid, approve=True, actor="Analyst")
        assert output_id is not None
    # Service restarted and persisted result & agent decision records survived.
    with ConstructionOrchestrator(config) as reopened:
        run = reopened.service.get(rid)
        assert run["stage"] == "approved"
        assert reopened.service.store.select_series(output_id).notna().any()
        assert len(reopened.service.store.get_construction_reasoning(rid)) == 2
        assert run["state"]["prompt_id"] == "select_two_best"
        assert len(run["events"]) >= 6


def test_proxy_direct_and_scaled_preserve_observed():
    dates = pd.bdate_range("2025-01-02", periods=40)
    observed = pd.Series(100 + np.arange(40) * .2, index=dates).astype(float)
    observed.iloc[14:18] = np.nan
    proxy = pd.Series(200 + np.arange(40) * .4, index=dates)
    direct = create_gap_filler(GapFillingSettings(method="proxy_direct"), proxy=proxy).fill(observed)
    assert direct.filled.iloc[15] == pytest.approx(proxy.iloc[15])
    scaled = create_gap_filler(GapFillingSettings(method="proxy_scaled"), proxy=proxy).fill(observed)
    assert scaled.filled.iloc[15] == pytest.approx(observed.iloc[13] * proxy.iloc[15]/proxy.iloc[13])
    assert np.array_equal(scaled.filled[observed.notna()], observed[observed.notna()])
    with pytest.raises(ValueError):
        create_gap_filler(GapFillingSettings(method="proxy_direct"))
    partial = proxy.drop(dates[15])
    result = create_gap_filler(GapFillingSettings(method="proxy_direct"), proxy=partial).fill(observed)
    assert pd.isna(result.filled.iloc[15])


def test_proxy_upload_to_store_and_final_approval():
    pytest.importorskip("langgraph")
    with build() as worker:
        s = price_source(miss=(40, 41))
        rid = worker.start("EQUITY", {"A": s})
        worker.service.approve_sources(rid, ["A"], actor="reviewer")
        proxy = price_source(miss=())
        worker.service.attach_proxy(rid, proxy, name="INDEX", actor="reviewer")
        metrics = worker.service.build_candidate(rid, method="proxy_scaled")
        assert metrics["filled"] == 2
        assert metrics["observed_values_changed"] == 0
        assert worker.service.review_final(rid, approve=True, actor="reviewer") is not None


class FakeResponse:
    text = json.dumps({"action": "final", "recommendation": "A", "rationale": "Better quality aggregate.",
                       "confidence": "medium", "risk_flags": []})


class FakeLLM:
    def __init__(self): self.requests = []
    def request(self, req):
        self.requests.append(req)
        return FakeResponse()


def test_llm_injected_bounded_advice_no_price_arrays():
    pytest.importorskip("langgraph")
    client = FakeLLM()
    with build("llm", llm_client=client) as worker:
        rid = worker.start("EQUITY", {"A": price_source()}, mode="llm")
        response = worker.advise(rid, "source_selection")
        assert response.recommendation == "A"
        assert len(client.requests) == 1
        assert len(client.requests[0].context) < 8000
        saved = worker.service.store.get_construction_reasoning(rid)
        assert saved[0]["mode"] == "llm"
        assert saved[0]["explanation"] == "Better quality aggregate."
        assert worker.service.get(rid)["stage"] == "awaiting_source_selection"


def test_rl_requires_flag_and_trained_model(tmp_path):
    pytest.importorskip("langgraph")
    with pytest.raises(ValueError):
        with build(config=AppConfig(database=DatabaseSettings(sqlite_path=":memory:"),
             construction=ConstructionSettings(rl_enabled=False))) as worker:
            worker.start("EQUITY", {"A": price_source()}, mode="rl")
    config = AppConfig(database=DatabaseSettings(sqlite_path=":memory:"),
        construction=ConstructionSettings(rl_enabled=True),
        rl=RLSettings(policy_path=str(tmp_path / "nonexistent.json")))
    with build("rl", config=config) as worker:
        rid = worker.start("EQUITY", {"A": price_source()}, mode="rl")
        first = worker.advise(rid, "source_selection")
        assert first.recommendation == "A"
        worker.service.approve_sources(rid, ["A"], actor="SME")
        with pytest.raises(FileNotFoundError):
            worker.advise(rid, "gap_filling")
        assert worker.service.get(rid)["stage"] == "awaiting_gap_fill"


def test_langgraph_stage_router_optional():
    pytest.importorskip("langgraph")
    with build() as worker:
        rid = worker.start("EQUITY", {"A": price_source()})
        graph = worker.build_stage_graph()
        result = graph.invoke(worker.graph_state(rid))
        assert result["stage"] == "awaiting_source_selection"
