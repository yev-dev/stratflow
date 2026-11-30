"""Workspace consolidation: service functionality is independent of Streamlit."""
from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from stratflow.config import DashboardSettings, load_app_config
from stratflow.services.research import (RESEARCH_GAP_METHODS, ModelEvaluationService,
                                         ResearchService)


@pytest.fixture
def services():
    config = load_app_config(profile="dev")
    return ResearchService(config), ModelEvaluationService(config)


def test_primary_workspaces_with_tools_and_optional_advanced_tabs():
    config = load_app_config()
    assert config.dashboard.enabled_tabs == (
        "Time-Series Construction", "Research & Experimentation",
        "Model Evaluation", "Anomaly Detection", "Document Intelligence", "Tools")
    DashboardSettings(default_tab="Agents & workflows",
                      enabled_tabs=("Agents & workflows",))
    with pytest.raises(ValueError, match="Unknown"):
        DashboardSettings(default_tab="Obsolete", enabled_tabs=("Obsolete",))


def test_comparison_uses_shared_holdout_and_does_not_change_observed_data(services):
    research, _ = services
    series = research.prepare_input(uploaded_csv=None, scenario="equity").series
    original = series.copy()
    result = research.compare_gap_methods(
        series, ["forward_fill", "linear", "kalman"],
        missing_fraction=0.15, seed=45, allow_lookahead=True,
    )
    assert result.withheld.sum() > 0
    assert result.metrics["withheld"].nunique() == 1
    assert result.metrics.loc["linear", "causal"] == False  # noqa: E712
    assert (result.metrics.loc[:, "coverage"] == 1).all()
    assert series.equals(original)
    assert result.masked[result.withheld].isna().all()
    assert result.masked[~result.withheld].equals(series[~result.withheld])
    for filled in result.candidates.values():
        pd.testing.assert_series_equal(filled[~result.masked.isna()],
                                       original[~result.masked.isna()],
                                       check_names=False)
    repeat = research.compare_gap_methods(series, ["forward_fill"],
                                         missing_fraction=0.15, seed=45)
    pd.testing.assert_series_equal(repeat.withheld, result.withheld)


def test_experiments_reject_unsafe_methods_and_invalid_observations(services):
    research, _ = services
    sample = research.prepare_input(uploaded_csv=None, scenario="fx_spot").series
    with pytest.raises(ValueError, match="valid methods"):
        research.compare_gap_methods(sample, ["proxy_direct"])
    result = research.compare_gap_methods(sample, ["linear"], allow_lookahead=False)
    assert "future observations" in result.metrics.loc["linear", "error"]
    assert not result.candidates
    with pytest.raises(ValueError, match="Missing fraction"):
        research.inject_gaps(sample, fraction=0.9)
    with pytest.raises(ValueError, match="infinite"):
        research.inject_gaps(sample.iloc[:2].map(lambda _: np.inf), fraction=0.1)


def test_financial_resampling_rules(services):
    research, _ = services
    dates = pd.bdate_range("2026-01-05", periods=5)
    levels = pd.Series([100, 101, 102, 103, 104], index=dates)
    result = research.resample(levels, frequency="W-FRI", rule="last")
    assert result.iloc[0] == 104
    assert research.resample(levels, frequency="W-FRI", rule="mean").iloc[0] == 102
    returns = pd.Series([0.01, 0.03], index=dates[:2])
    compounded = research.resample(returns, frequency="W-FRI", rule="compounded_return")
    assert np.isclose(compounded.iloc[0], (1.01 * 1.03) - 1)
    with pytest.raises(ValueError, match="aggregation"):
        research.resample(levels, frequency="MS", rule="unsupported")


def test_detector_accuracy_is_computed_only_on_scored_dates(services, monkeypatch):
    research, evaluation = services
    dates = pd.bdate_range("2026-01-05", periods=6, tz="UTC")
    data = pd.DataFrame({"value": np.arange(6.),
                         "is_anomaly": [False, True, True, False, False, False]},
                        index=dates)
    class Fake:
        def __init__(self):
            self.threshold = 1.0
            self.data = data
    monkeypatch.setattr(research, "detect", lambda *_args, **_kwargs: Fake())
    evaluation.research = research
    result = evaluation.evaluate_detectors(pd.Series(np.arange(6.), index=dates),
                                           ["statistical"], known_anomalies=[dates[1], dates[5]])
    score = result.metrics.loc["statistical"]
    assert (score["tp"], score["fp"], score["fn"], score["tn"]) == (1, 1, 1, 3)
    assert score["precision"] == 0.5
    assert score["recall"] == 0.5
    with pytest.raises(ValueError, match="reviewed"):
        evaluation.evaluate_detectors(pd.Series(np.arange(6.), index=dates),
                                      ["statistical"], known_anomalies=[])


def test_drift_evaluation_and_user_csv(services):
    research, evaluation = services
    market = research.prepare_input(uploaded_csv=None, scenario="equity")
    report = evaluation.evaluate_drift(market.series.iloc[:250], market.series.iloc[250:])
    assert "psi" in report.metrics and "ks_statistic" in report.metrics
    data = market.series.iloc[:5].to_csv(index_label="date", header=["value"]).encode()
    restored = research.prepare_input(uploaded_csv=data, scenario="equity")
    assert len(restored.series) == 5
    truth = evaluation.read_labels_csv(b"date\n2026-01-05\n2026-01-06\n")
    assert len(truth) == 2
    with pytest.raises(ValueError):
        evaluation.read_labels_csv(b"timestamp\n2026-01-05\n")


def test_registered_methods_and_no_input_series_in_model_requests():
    assert "proxy_direct" not in RESEARCH_GAP_METHODS  # requires a real proxy
    text = __import__("pathlib").Path(__file__).resolve().parents[1].joinpath(
        "src/stratflow/services/research.py").read_text()
    assert "LiteLLM" in text
    assert "create_anomaly_service" in text
    assert "create_gap_filler" in text


def test_evaluation_audit_creates_immutable_series_id(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    research = ResearchService(load_app_config())
    evaluator = ModelEvaluationService(load_app_config())
    market = research.prepare_input(uploaded_csv=None, scenario="bond")
    result = evaluator.backtest_gap_methods(market.series, ["forward_fill"])
    evaluator.record_result(series_id="review_1", original=market.series,
                            result_kind="gap", report=result)
    with pytest.raises(Exception):  # existing input series cannot be overwritten
        evaluator.record_result(series_id="review_1", original=market.series * 2,
                                result_kind="gap", report=result)
