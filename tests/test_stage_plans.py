import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stratflow.clients.llm import LLMResponse
from stratflow.config import load_app_config, DashboardSettings
from stratflow.services.construction_workflow import ConstructionWorkflowService
from stratflow.services.stage_plans import propose, confirm, evaluate


class Reply:
    def __init__(self, payload):
        self.payload = payload

    def request(self, request):
        self.last_request = request
        return LLMResponse(json.dumps(self.payload), model="test")


def test_dated_sources_gaps_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg, llm=replace(cfg.llm, enabled=True),
                  construction=replace(cfg.construction, llm_context_enabled=True), database=replace(cfg.database, sqlite_path=str(tmp_path / "runs.db")))
    days = pd.bdate_range("2025-01-01", "2025-09-15")
    rng = np.random.default_rng(8)
    a = pd.Series(100 + np.cumsum(rng.normal(0, 2, len(days))), index=days)
    b = pd.Series(90 + np.cumsum(rng.normal(0, .05, len(days))), index=days)
    a.loc["2025-07-17"] = np.nan
    b.loc["2025-01-10"] = np.nan
    schedule = {"periods": [{"start": "2025-01-20", "end": "2025-07-15", "criterion": "stability"},
                            {"start": "2025-07-16", "end": "2025-09-01", "source": "A"}],
                "otherwise": {"source": "B"}}
    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"A": a, "B": b}, mode="llm")
        translator = Reply(schedule)
        preview = propose(service, rid, "Use stable vendor then A then B", client=translator)
        context = json.loads(translator.last_request.context)
        assert set(context["screening"]) == {"A", "B"}
        assert "gap_methods" not in context
        assert "criterion" in translator.last_request.instructions
        assert preview["status"] == "ready", preview
        assert preview["llm_response"]
        assert preview["raw_response"] == preview["llm_response"]
        assert preview["normalized_response"] == preview["plan"]
        reasoning = service.store.get_construction_reasoning(rid)
        assert reasoning[-1]["evidence"]["raw_response"] == preview["raw_response"]
        assert reasoning[-1]["evidence"]["normalized_response"] == preview["normalized_response"]
        assert reasoning[-1]["evidence"]["hidden_chain_of_thought_stored"] is False
        assert preview["evidence"][0]["selection"] == "B"
        assert "merged_series_id" not in service.get(rid)["state"]
        invalid = {"periods": [schedule["periods"][0]] * 2}
        bad = propose(service, rid, "Overlapping rules", client=Reply(invalid))
        assert bad["status"] == "clarification"
        with pytest.raises(ValueError):
            confirm(service, rid, preview["id"])
        preview = propose(service, rid, "Resolve dates", client=Reply(schedule))
        confirm(service, rid, preview["id"])
        lineage = {r["timestamp"][:10]: r["source"] for r in service.store.get_construction_lineage(rid)}
        assert [lineage[d] for d in ("2025-07-15", "2025-07-16", "2025-09-01", "2025-09-02")] == ["B", "A", "A", "B"]
        gaps = {"periods": [{"start": "2025-07-16", "end": "2025-09-01", "method": "time"}],
                "otherwise": {"method": "forward_fill"}}
        denied = propose(service, rid, "Interpolate", client=Reply(gaps))
        assert denied["status"] == "clarification"
        translator = Reply(gaps)
        ready = propose(service, rid, "Interpolate in summer, carry prior elsewhere",
                        allow_lookahead=True, client=translator)
        assert json.loads(ready["raw_response"]) == ready["normalized_response"]
        assert ready["normalized_response"] == gaps
        confirm(service, rid, ready["id"])
        comp = service.compare(rid)
        assert comp.loc["2025-07-17", "proposed"] == pytest.approx((a["2025-07-16"] + a["2025-07-18"]) / 2)
        assert comp.loc["2025-01-10", "proposed"] == b["2025-01-09"]
    with ConstructionWorkflowService(cfg) as reopened:
        run = reopened.get(rid)
        assert run["stage"] == "awaiting_final_approval"
        assert len([e for e in run["events"] if e["event"] == "stage_instruction_confirmed"]) == 2


def test_tab_visibility_falls_back_in_existing_order():
    base = DashboardSettings()
    filtered = replace(base, tab_visibility={base.default_tab: False})
    assert filtered.enabled_tabs == base.enabled_tabs[1:]
    assert filtered.default_tab == filtered.enabled_tabs[0]
    with pytest.raises(ValueError):
        replace(base, tab_visibility={t: False for t in base.enabled_tabs})


def test_best_quality_then_dated_vendor_override(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "best-quality.db")))
    days = pd.bdate_range("2025-01-01", "2025-09-15")
    primary = pd.Series(np.arange(len(days), dtype=float) + 100, index=days)
    factset = primary.copy()
    primary.iloc[10] = np.nan
    factset.iloc[40] = np.nan
    plan = {
        "periods": [{
            "start": "2025-01-01",
            "end": "2025-07-31",
            "criterion": "best_quality",
        }],
        "otherwise": {"source": "FactSet"},
    }
    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"Primary": primary, "FactSet": factset}, mode="llm")
        run = service.get(rid)
        output, assigned, evidence = evaluate(service, run, plan, allow_lookahead=False)
        assert output.notna().sum() > 0
        assert set(assigned.loc[:"2025-07-31"].dropna()) == {
            max(run["candidates"], key=lambda row: row["quality"]["quality_score"])["source"]
        }
        assert set(assigned.loc["2025-08-01":].dropna()) == {"FactSet"}
        assert evidence


def test_empty_provider_result_persists_clarification_instead_of_replacement_error(
        tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True, provider="deepseek",
                    model="deepseek/deepseek-flash", api_token="test-token"),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "failure.db")))
    days = pd.bdate_range("2025-01-01", periods=100)
    source = pd.Series(100 + np.arange(100), index=days)

    class EmptyReply:
        def request(self, request):
            raise ValueError("LiteLLM/provider returned no final text "
                             "(model=deepseek-flash, finish_reason=length, output_tokens=4096)")

    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"FactSet": source}, mode="llm")
        result = propose(
            service, rid,
            "Use the best quality suggested source, but use FactSet from August 1 going forward",
            client=EmptyReply())
        assert result["status"] == "clarification"
        assert "no final text" in result["question"]
        persisted = service.get(rid)["state"]["stage_request"]
        assert persisted["id"] == result["id"]


def test_plain_language_vendor_cutoff_becomes_ready_plan_without_model_call(
        tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "plain-language.db")))
    days = pd.bdate_range("2025-06-01", "2025-09-15")
    bloomberg = pd.Series(100 + np.arange(len(days)), index=days)
    factset = bloomberg * 0.999

    class MustNotCallLLM:
        def request(self, request):
            raise AssertionError("Deterministic schedule must not call the model")

    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"Bloomberg": bloomberg, "FactSet": factset}, mode="llm")
        preview = propose(
            service, rid,
            "select Bloomberg till August 1st and Factset after August 1st",
            client=MustNotCallLLM())
        assert preview["status"] == "ready"
        assert preview["model"] == "deterministic-instruction-parser"
        assert preview["plan"]["periods"][0]["source"] == "Bloomberg"
        assert preview["plan"]["periods"][0]["end"] == "2025-08-01"
        assert preview["plan"]["otherwise"] == {"source": "FactSet"}
        confirm(service, rid, preview["id"])
        lineage = pd.DataFrame(service.store.get_construction_lineage(rid))
        assert set(lineage.loc[lineage["timestamp"].str.startswith("2025-08-01"), "source"]) == {"Bloomberg"}
        assert set(lineage.loc[lineage["timestamp"].str.startswith("2025-08-04"), "source"]) == {"FactSet"}


def test_custom_whole_series_source_action_is_ready_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "whole-source.db")))
    days = pd.bdate_range("2025-01-01", periods=120)
    bloomberg = pd.Series(np.arange(120, dtype=float) + 100, index=days)
    factset = bloomberg.copy() - 1

    class MustNotCall:
        def request(self, request):
            raise AssertionError("whole-series deterministic action must not call LLM")

    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"Bloomberg": bloomberg, "FactSet": factset}, mode="llm")
        ready = propose(service, rid, "use FactSet", client=Reply({
            "periods": [], "otherwise": {"source": "FactSet"}}))
        assert ready["status"] == "ready"
        assert ready["plan"] == {"periods": [], "otherwise": {"source": "FactSet"}}


def test_custom_gap_method_cutover_is_ready_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "gap-cutover.db")))
    days = pd.bdate_range("2025-06-01", "2025-09-15")
    source = pd.Series(100 + np.arange(len(days)), index=days, dtype=float)
    source.loc["2025-07-15":"2025-07-17"] = np.nan
    source.loc["2025-08-10"] = np.nan

    class MustNotCall:
        def request(self, request):
            raise AssertionError("registered gap schedule must not call LLM")

    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"Bloomberg": source}, mode="llm")
        service.approve_sources(rid, ["Bloomberg"], actor="human")
        ready = propose(
            service, rid,
            "use forward fill until August 1st and kalman after August 1st",
            client=MustNotCall())
        assert ready["status"] == "ready"
        assert ready["plan"]["periods"][0]["method"] == "forward_fill"
        assert ready["plan"]["otherwise"] == {"method": "kalman"}


def test_markdown_source_recommendation_becomes_ready_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg,
        llm=replace(cfg.llm, enabled=True),
        construction=replace(cfg.construction, llm_context_enabled=True),
        database=replace(cfg.database, sqlite_path=str(tmp_path / "markdown-source.db")))
    days = pd.bdate_range("2025-01-01", periods=60)
    bloomberg = pd.Series(100 + np.arange(len(days), dtype=float), index=days)

    class MarkdownReply:
        def request(self, request):
            return LLMResponse(
                "# Source Review\n**Recommend for human approval:** `Bloomberg_SIM`",
                model="github_copilot/test-model",
            )

    with ConstructionWorkflowService(cfg) as service:
        rid = service.create_run("EQ", {"Bloomberg_SIM": bloomberg}, mode="llm")
        preview = propose(service, rid, "Use the best source", client=MarkdownReply())
        assert preview["status"] == "ready"
        assert preview["plan"] == {
            "periods": [],
            "otherwise": {"source": "Bloomberg_SIM"},
        }
