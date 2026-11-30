"""Construction migration, live session controls and persisted model decisions."""
from dataclasses import replace
from pathlib import Path
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from stratflow.clients.context import LLMContext
from stratflow.config import load_app_config
from stratflow.db.sqlite_store import SQLiteDBStore
from stratflow.services.construction_orchestrator import ConstructionOrchestrator

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"


def test_old_runs_revision_links_and_transactional_delete(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE construction_runs(run_id TEXT PRIMARY KEY,asset TEXT,stage TEXT,"
                   "state_json TEXT,created_at TEXT,updated_at TEXT)")
        db.execute("INSERT INTO construction_runs VALUES ('old','SPY','approved',?, '2000','2000')",
                   (json.dumps({"asset_class": "EQUITY"}),))
    state = {"stage": "awaiting_source_selection", "asset_class": "EQUITY"}
    with SQLiteDBStore(path) as db:
        db.create_construction_run("middle", "SPY", state)
        db.create_construction_run("latest", "SPY", state)
        middle = db.get_construction_run("middle")
        assert middle["analyst"] and middle["previous_run_id"] == "old" and not middle["is_current"]
        assert db.get_construction_run("old")["analyst"] is None
        values = pd.Series([1.0], index=pd.date_range("2024-01-01", periods=1))
        for rid in ("middle", "latest"):
            sid = f"construction/{rid}/raw/A"
            db.insert_series(sid, values)
            db.add_construction_candidate(rid, "A", sid, {})
            db.record_construction_reasoning(rid, "source_selection", mode="llm", agent="qa",
                model="mock", recommendation="A", explanation="Most coverage", evidence={})
        db.delete_construction_run("middle")
        assert db.get_construction_run("latest")["previous_run_id"] == "old"
        assert db.get_construction_run("latest")["is_current"]
        assert db.get_construction_reasoning("middle") == []
        assert db.connection.execute("SELECT COUNT(*) FROM series_values").fetchone()[0] == 1
        assert list(db.connection.execute("PRAGMA foreign_key_check")) == []


def test_context_restores_outer_after_error(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    config = load_app_config()
    with LLMContext(config) as outer:
        with pytest.raises(ValueError):
            with LLMContext(config) as inner:
                assert LLMContext.current() is inner
                raise ValueError("failed request")
        assert LLMContext.current() is outer
    assert LLMContext.current() is None


def test_construction_controls_and_query_scope(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from stratflow.clients import model_catalog
    import litellm
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.setattr(model_catalog, "embedding_models", lambda *a: ["ollama/nomic-embed-text"])
    monkeypatch.setattr(model_catalog, "discover_chat_models", lambda *a: ["ollama_chat/test"])
    def complete(**params):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Ready"))],
                               model="test-model", usage={})
    monkeypatch.setattr(litellm, "completion", complete)
    app = AppTest.from_file(str(APP)).run(timeout=45)
    assert not app.exception
    assert app.checkbox(key="sf_llm_enabled").value
    assert not any(w.label == "Specialist agent" for w in app.selectbox)
    app.button(key="sf_llm_sanity_run").click().run(timeout=20)
    assert not app.exception and app.session_state["sf_llm_sanity_answer"] == "Ready"
    assert "stratflow_llm_trace_history" not in app.session_state
    app.radio(key="sf_workflow_mode").set_value("llm").run(timeout=20)
    assert not app.exception
    agent = next(w for w in app.selectbox if w.label == "Specialist agent")
    agent.select("gap_filling").run(timeout=20)
    prompt = next(w for w in app.selectbox if w.label == "Workflow prompt")
    prompt.select("custom").run(timeout=20)
    next(w for w in app.text_area if w.label == "Your workflow instructions").input(
        "Compare {{ asset }} with ${benchmark}").run(timeout=20)
    assert not app.exception
    assert any(w.label.lower() == "benchmark" for w in app.text_input)


def test_stage_decision_uses_session_key_and_saves_litellm_usage(tmp_path, monkeypatch):
    import litellm
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    cfg = load_app_config()
    cfg = replace(cfg, llm=replace(cfg.llm, enabled=True, provider="deepseek",
                  model="deepseek/deepseek-chat", mode="standard", api_base=None, api_token="test-key"),
                  construction=replace(cfg.construction, llm_context_enabled=True))
    def complete(**kwargs):
        assert kwargs["api_key"] == "test-key"
        return SimpleNamespace(model="served-version", usage={"prompt_tokens": 60, "completion_tokens": 25,
            "completion_tokens_details": {"reasoning_tokens": 4}},
            choices=[SimpleNamespace(message=SimpleNamespace(reasoning_summary="Reviewed vendor coverage.", content=json.dumps({
                "action": "final", "recommendation": "A", "rationale": "Highest observed coverage",
                "confidence": "medium", "risk_flags": []})))])
    monkeypatch.setattr(litellm, "completion", complete)
    with LLMContext(cfg, "session-a"), ConstructionOrchestrator(cfg) as app:
        rid = app.start("SPY", {"A": pd.Series(range(50), index=pd.date_range("2022", periods=50))},
                        mode="llm")
        seen = []
        reply = app.advise(rid, "source_selection", listener=seen.append)
        assert reply.explanation == "Highest observed coverage"
        trace, = app.service.store.stage_traces(rid)
        assert trace["session_id"] == "session-a" and trace["events"] == seen
        assert any(x.get("reasoning_tokens") == 4 for x in seen)
        assert "test-key" not in json.dumps(trace)
        row, = app.service.store.get_construction_reasoning(rid)
        assert row["evidence"]["provider_calls"][0]["reasoning_summary"] == "Reviewed vendor coverage."
        assert row["agent"] == "data_quality_governance"
        assert row["evidence"]["provider_calls"][0]["model"] == "served-version"


def test_dashboard_upload_both_approval_gates_and_delete(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from stratflow.clients import model_catalog
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    monkeypatch.setattr(model_catalog, "embedding_models", lambda *args: ["ollama/embed"])
    monkeypatch.setattr(model_catalog, "discover_chat_models", lambda *args: ["ollama_chat/test"])
    app = AppTest.from_file(str(APP)).run(timeout=45)
    frame = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=40), "value": range(40)})
    app.file_uploader(key="sf_new_sources").upload("Vendor.csv", frame.to_csv(index=False).encode(),
                                                 "text/csv").run(timeout=20)
    app.button(key="sf_create_run").click().run(timeout=30)
    assert not app.exception and not app.error, (app.exception, app.error)
    app.button(key="sf_quality_advice").click().run(timeout=30)
    assert not app.exception and app.session_state["stratflow_llm_trace_history"]
    app.button(key="sf_approve_source").click().run(timeout=30)
    assert not app.exception and not app.error
    app.button(key="sf_gap_build").click().run(timeout=30)
    assert not app.exception and not app.error
    next(b for b in app.button if b.label.startswith("Approve and publish")).click().run(timeout=30)
    assert not app.exception and not app.error
    rid = app.selectbox(key="sf_active_selection").value
    with SQLiteDBStore(tmp_path / "data" / "stratflow.sqlite3") as db:
        assert db.get_construction_run(rid)["stage"] == "approved"
    app.checkbox(key="delete_confirm_" + rid).check().run(timeout=20)
    app.button(key="delete_run_" + rid).click().run(timeout=20)
    assert not app.exception
    with SQLiteDBStore(tmp_path / "data" / "stratflow.sqlite3") as db:
        assert not db.list_construction_runs()


def test_copilot_model_discovery_excludes_disabled_and_responses_only(monkeypatch):
    import httpx
    from litellm.llms.github_copilot.authenticator import Authenticator
    from stratflow.clients.model_catalog import discover_chat_models, embedding_models
    from stratflow.config import LLMSettings, EmbeddingSettings
    monkeypatch.setattr(Authenticator, "get_api_base", lambda self: "https://api.githubcopilot.com")
    def get(url, headers, **kwargs):
        assert url == "https://api.githubcopilot.com/models"
        assert headers["Authorization"] == "Bearer selected-oauth"
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": [
            {"id": "enabled", "supported_endpoints": ["/chat/completions"]},
            {"id": "other", "supported_endpoints": ["/responses"]},
            {"id": "denied", "policy": {"state": "disabled"}},
            {"id": "vector", "capabilities": {"type": "embeddings"}},
        ]})
    monkeypatch.setattr(httpx, "get", get)
    assert discover_chat_models("github", None, "selected-oauth", LLMSettings()) == ["github_copilot/enabled"]
    assert embedding_models("github", EmbeddingSettings(), None, "selected-oauth") == ["github_copilot/vector"]
