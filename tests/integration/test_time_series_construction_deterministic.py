"""Deterministic front-to-back time-series construction integration tests."""
from __future__ import annotations

import pandas as pd
import pytest

from stratflow.services.construction_orchestrator import ConstructionOrchestrator

pytestmark = [pytest.mark.integration, pytest.mark.deterministic]


def test_front_to_back_equity_construction_with_two_human_gates(
        config, equity_sources, start_run, finish_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        assert worker.service.get(run_id)["stage"] == "awaiting_source_selection"
        approved_id = finish_run(worker, run_id)
        run = worker.service.get(run_id)
        assert run["stage"] == "approved"
        assert approved_id == run["state"]["approved_series_id"]
        assert worker.service.store.select_series(approved_id).isna().sum() == 0


def test_anomaly_screening_persists_quality_and_scores(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources, anomaly_method="statistical")
        run = worker.service.get(run_id)
        assert len(run["candidates"]) == 3
        assert all(item["quality"]["anomaly_status"] == "completed"
                   for item in run["candidates"])
        assert all(item["score_series_id"] for item in run["candidates"])


@pytest.mark.parametrize("detector", ["statistical", "ml", "vector"])
def test_supported_anomaly_detectors_complete(config, equity_sources, start_run, detector):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources, anomaly_method=detector)
        assert all(item["quality"]["anomaly_status"] == "completed"
                   for item in worker.service.get(run_id)["candidates"])


def test_playbook_and_agent_are_persisted(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        state = worker.service.get(run_id)["state"]
        assert state["prompt_id"] == "select_two_best"
        assert state["agent_id"] == "data_quality_governance"
        assert state["stage_agents"] == {}


@pytest.mark.parametrize("method", ["forward_fill", "rolling_median", "kalman"])
def test_causal_fillers_preserve_observations(
        config, equity_sources, start_run, method):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        comparison = worker.service.build_candidate(run_id, method=method)
        assert comparison["observed_values_changed"] == 0
        assert comparison["missing_after"] == 0


def test_rejection_returns_to_gap_stage_and_can_retry(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        worker.service.build_candidate(run_id, method="forward_fill")
        assert worker.service.review_final(run_id, approve=False, actor="reviewer") is None
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"
        worker.service.build_candidate(run_id, method="kalman")
        assert worker.service.get(run_id)["stage"] == "awaiting_final_approval"


def test_source_priority_controls_lineage(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        worker.service.approve_sources(run_id, ["Bloomberg", "Reuters"], actor="human")
        lineage = worker.service.store.get_construction_lineage(run_id)
        counts = pd.Series([row["source"] for row in lineage]).value_counts()
        assert counts.index[0] == "Bloomberg"
        assert worker.service.get(run_id)["state"]["selected_sources"] == ["Bloomberg", "Reuters"]


def test_stage_guards_prevent_skipping_approvals(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
        with pytest.raises(ValueError, match="Approve source selection"):
            worker.service.build_candidate(run_id, method="forward_fill")
        with pytest.raises(ValueError, match="must await final review"):
            worker.service.review_final(run_id, approve=True, actor="human")
        worker.service.approve_sources(run_id, ["Reuters"], actor="human")
        worker.service.build_candidate(run_id, method="forward_fill")
        approved = worker.service.review_final(run_id, approve=True, actor="human")
        assert approved.endswith("/approved")


def test_run_resumes_across_service_restart(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        run_id = start_run(worker, equity_sources)
    with ConstructionOrchestrator(config) as reopened:
        run = reopened.service.get(run_id)
        assert run["stage"] == "awaiting_source_selection"
        assert len(run["candidates"]) == 3
