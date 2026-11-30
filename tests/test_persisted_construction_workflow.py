"""Offline integration tests for two human approvals and SQLite persistence."""
from dataclasses import replace
from io import BytesIO
import sqlite3
import zipfile

import numpy as np
import pandas as pd
import pytest

from stratflow.config import load_app_config
from stratflow.reporting.construction_quality import export_construction_excel
from stratflow.services.construction_workflow import ConstructionWorkflowService


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    base = load_app_config()
    return replace(base, database=replace(base.database,
                    sqlite_path=str(tmp_path / "persisted.sqlite")))


@pytest.fixture
def vendors():
    idx = pd.bdate_range("2025-01-01", periods=180)
    rng = np.random.default_rng(42)
    clean = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))),
                      index=idx, name="EQ")
    reuters = clean.copy()
    reuters.iloc[30] = np.nan
    reuters.iloc[70:73] = np.nan
    bloomberg = clean.copy()
    bloomberg.iloc[70] *= 1.02
    bloomberg.iloc[73:74] = np.nan
    return clean, reuters, bloomberg


def test_two_reviews_durable_across_service_restarts_and_excel(config, vendors):
    clean, reuters, bloomberg = vendors
    with ConstructionWorkflowService(config) as app:
        run_id = app.create_run(
            "EQ", {"Reuters": reuters, "Bloomberg": bloomberg},
            description="  Daily equity curve for risk-model validation  ")
        record = app.get(run_id)
        assert record["stage"] == "awaiting_source_selection"
        assert record["state"]["description"] == "Daily equity curve for risk-model validation"
        assert len(record["candidates"]) == 2
        assert all(c["quality"]["anomaly_status"] == "completed" for c in record["candidates"])
        assert all(c["score_series_id"] for c in record["candidates"])
        with pytest.raises(ValueError, match="Approve source selection"):
            app.build_candidate(run_id)
        with pytest.raises(ValueError, match="candidate"):
            app.review_final(run_id, approve=True, actor="analyst")

    with ConstructionWorkflowService(config) as app:
        assert app.get(run_id)["state"]["description"] == "Daily equity curve for risk-model validation"
        merged = app.approve_sources(run_id, ["Reuters", "Bloomberg"],
                                     actor="analyst1", comment="Reuters primary")
        assert merged.iloc[30] == pytest.approx(clean.iloc[30])
        assert merged.iloc[70] == pytest.approx(bloomberg.iloc[70])
        assert app.get(run_id)["stage"] == "awaiting_gap_fill"
        provenance = app.store.get_construction_lineage(run_id)
        assert next(item for item in provenance if item["timestamp"].startswith("2025-02-12"))[
            "source"] == "Bloomberg"
        with pytest.raises(ValueError, match="Source review"):
            app.approve_sources(run_id, ["Reuters"], actor="analyst1")
        compare = app.build_candidate(run_id, method="forward_fill")
        assert compare["observed_values_changed"] == 0
        assert compare["MAE_on_truly_missing_values"] is None
        assert app.get(run_id)["stage"] == "awaiting_final_approval"
        xlsx = export_construction_excel(app, run_id)
        with zipfile.ZipFile(BytesIO(xlsx)) as z:
            assert z.testzip() is None
            assert 'xl/workbook.xml' in z.namelist()
            assert len([x for x in z.namelist() if x.startswith('xl/worksheets/sheet')]) == 7
        assert xlsx.startswith(b"PK")
        app.review_final(run_id, approve=False, actor="analyst2", comment="Compare other")
        assert app.get(run_id)["stage"] == "awaiting_gap_fill"
        app.build_candidate(run_id, method="forward_fill")

    with ConstructionWorkflowService(config) as app:
        sid = app.review_final(run_id, approve=True, actor="analyst2",
                               comment="Approved after second review")
        assert sid.endswith("/approved")
        saved = app.store.select_series(sid)
        assert len(saved) == len(clean)
        assert app.get(run_id)["stage"] == "approved"
        assert [ev["event"] for ev in app.get(run_id)["events"]].count("construction_rejected") == 1
        assert len(app.store.get_operations(sid)) == 1
        with pytest.raises(ValueError, match="must await final"):
            app.review_final(run_id, approve=True, actor="analyst2")

    with sqlite3.connect(config.database.sqlite_path) as connection:
        tables = {x[0] for x in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"construction_runs", "construction_candidates", "construction_events",
                "construction_lineage", "series_values"} <= tables


def test_explicit_best_vendor_does_not_autocommit(config, vendors):
    _, reuters, bloomberg = vendors
    with ConstructionWorkflowService(config) as service:
        rid = service.create_run("EQ", {"Reuters": reuters, "Bloomberg": bloomberg},
                                 anomaly_method="ml")
        assert service.get(rid)["stage"] == "awaiting_source_selection"
        recommended = service.get(rid)["state"]["recommended_source"]
        assert recommended in {"Reuters", "Bloomberg"}
        service.approve_sources(rid, [recommended], actor="human")
        assert service.get(rid)["stage"] == "awaiting_gap_fill"


def test_analyst_override_metadata_is_persisted(config, vendors):
    _, reuters, bloomberg = vendors
    with ConstructionWorkflowService(config) as service:
        rid = service.create_run("EQ", {"Reuters": reuters, "Bloomberg": bloomberg})
        service.approve_sources(
            rid, ["Bloomberg", "Reuters"], actor="human",
            comment="Analyst selected Bloomberg first",
            override_requested=True,
            suggested_value="Reuters",
            selected_value="Bloomberg,Reuters",
            override_rationale="Bloomberg better matches the review period",
        )
        service.build_candidate(
            rid, method="kalman", override_requested=True,
            suggested_value="forward_fill",
            override_rationale="Kalman is preferred for the observed volatility profile",
        )
        run = service.get(rid)
        source_event = next(e for e in run["events"] if e["event"] == "source_selection_approved")
        candidate_event = next(e for e in run["events"] if e["event"] == "construction_candidate_ready")
        assert source_event["details"]["override_requested"] is True
        assert source_event["details"]["suggested_value"] == "Reuters"
        assert source_event["details"]["selected_value"] == "Bloomberg,Reuters"
        assert candidate_event["details"]["override_requested"] is True
        assert candidate_event["details"]["suggested_value"] == "forward_fill"
        assert candidate_event["details"]["selected_value"] == "kalman"


def test_rl_disabled_and_rag_off_are_independent(config, vendors):
    config = replace(config, construction=replace(config.construction, rag_anomaly_enabled=False))
    _, reuters, _ = vendors
    with ConstructionWorkflowService(config) as service:
        with pytest.raises(ValueError, match="RAG anomaly"):
            service.create_run("EQ", {"Reuters": reuters}, anomaly_method="rag")
        rid = service.create_run("EQ", {"Reuters": reuters}, anomaly_method="statistical")
        service.approve_sources(rid, ["Reuters"], actor="human")
        with pytest.raises(ValueError, match="disabled"):
            service.build_candidate(rid, method="rl")
        report = service.build_candidate(rid, method="forward_fill")
        assert report["filled"] >= 4
        assert report["missing_after"] == 0
        assert service.context_summary(rid).find("100.") == -1  # no price observations


def test_lookahead_requires_explicit_review(config, vendors):
    _, reuters, _ = vendors
    with ConstructionWorkflowService(config) as service:
        rid = service.create_run("EQ", {"Reuters": reuters})
        service.approve_sources(rid, ["Reuters"], actor="human")
        with pytest.raises(ValueError, match="future observations"):
            service.build_candidate(rid, method="linear", allow_lookahead=False)
        assert service.get(rid)["stage"] == "awaiting_gap_fill"
        service.build_candidate(rid, method="linear", allow_lookahead=True)
        assert service.get(rid)["stage"] == "awaiting_final_approval"
