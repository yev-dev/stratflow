"""Frozen-policy RL time-series construction integration tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from stratflow.rl import CAUSAL_ACTIONS, FEATURE_NAMES, LinUCBPolicy
from stratflow.services.construction_orchestrator import ConstructionOrchestrator

pytestmark = [pytest.mark.integration, pytest.mark.rl]


def test_rl_mode_is_disabled_without_feature_flag(config, equity_sources, start_run):
    with ConstructionOrchestrator(config) as worker:
        with pytest.raises(ValueError, match="RL workflow is disabled"):
            start_run(worker, equity_sources, mode="rl")


def test_rl_source_stage_uses_deterministic_quality_without_model_call(
        rl_config, equity_sources, start_run):
    with ConstructionOrchestrator(rl_config) as worker:
        run_id = start_run(worker, equity_sources, mode="rl")
        advice = worker.advise(run_id, "source_selection")
        assert advice.mode == "rl"
        assert advice.recommendation in equity_sources
        assert "RL policy" in advice.explanation or "deterministic" in advice.explanation.lower()
        assert worker.service.get(run_id)["stage"] == "awaiting_source_selection"


def test_rl_gap_stage_requires_saved_policy(rl_config, equity_sources, start_run):
    with ConstructionOrchestrator(rl_config) as worker:
        run_id = start_run(worker, equity_sources, mode="rl")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        with pytest.raises(FileNotFoundError, match="No trained RL policy"):
            worker.advise(run_id, "gap_filling")
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"


def test_rl_gap_stage_loads_frozen_policy_and_recommends_registered_action(
        rl_config, equity_sources, start_run):
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES), seed=9)
    policy.save(Path(rl_config.rl.policy_path))
    with ConstructionOrchestrator(rl_config) as worker:
        run_id = start_run(worker, equity_sources, mode="rl")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        advice = worker.advise(run_id, "gap_filling")
        assert advice.recommendation in CAUSAL_ACTIONS or advice.recommendation == "rl"
        assert advice.model == "LinUCB"
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"


def test_rl_candidate_preserves_observations_and_requires_human_final_gate(
        rl_config, equity_sources, start_run):
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES), seed=3)
    policy.save(Path(rl_config.rl.policy_path))
    with ConstructionOrchestrator(rl_config) as worker:
        run_id = start_run(worker, equity_sources, mode="rl")
        worker.service.approve_sources(run_id, ["Reuters", "Bloomberg"], actor="human")
        worker.service.build_candidate(
            run_id, method="rl", rl_policy_path=rl_config.rl.policy_path)
        comparison = worker.service.get(run_id)["state"]["comparison"]
        assert comparison["observed_values_changed"] == 0
        assert worker.service.get(run_id)["stage"] == "awaiting_final_approval"
        approved = worker.service.review_final(run_id, approve=True, actor="rl-reviewer")
        assert approved.endswith("/approved")


def test_rl_cannot_bypass_lookahead_constraints(rl_config, equity_sources, start_run):
    policy = LinUCBPolicy(CAUSAL_ACTIONS, len(FEATURE_NAMES), seed=11)
    policy.save(Path(rl_config.rl.policy_path))
    with ConstructionOrchestrator(rl_config) as worker:
        run_id = start_run(worker, equity_sources, mode="rl")
        worker.service.approve_sources(run_id, ["Reuters"], actor="human")
        with pytest.raises(ValueError, match="causal"):
            worker.service.build_candidate(
                run_id, method="rl", allow_lookahead=True,
                rl_policy_path=rl_config.rl.policy_path)
        assert worker.service.get(run_id)["stage"] == "awaiting_gap_fill"
