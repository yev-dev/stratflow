"""Offline RAG detection, retrieval, performance and temporal leakage tests."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stratflow.anomaly_rag.datasets import hourly_contextual_sample
from stratflow.anomaly_rag.instructions import load_instruction_library
from stratflow.anomaly_rag.workflow import create_anomaly_rag_processor
from stratflow.clients import create_llm_client
from stratflow.config import load_app_config
from stratflow.market_scenarios import generate_market_case


@pytest.fixture
def rag_config(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    return load_app_config(profile="dev")


@pytest.mark.parametrize("template,market", [
    ("fx_spot", "fx_spot"), ("fx_volatility", "fx_vol"),
    ("equity_prices", "equity"), ("equity_volatility", "equity_vol"),
    ("bond_prices", "bond"),
])
def test_every_market_template_runs_and_retrieves_earlier_windows(rag_config,
                                                                  template, market):
    example = generate_market_case(market)
    instruction = load_instruction_library()[template].parameters
    report = create_anomaly_rag_processor(rag_config).run(
        example.observations, instruction, template=template,
        known_labels=list(example.injected_timestamps),
    )
    assert len(report.scores) > 50
    assert report.summary["n_events"] <= report.summary["anomalies"]
    assert report.summary["numeric_features"] == instruction.metric_type
    assert np.isfinite(report.scores["z_score"]).all()
    assert report.validation["no_future_reference"] is True
    assert report.validation["train_only_normalization"] is True
    assert len(report.summary["instruction_sha256"]) == 64
    assert "precision" in report.validation
    assert report.retrieved
    for neighbor in report.retrieved:
        assert pd.Timestamp(neighbor.historic_end) < pd.Timestamp(neighbor.timestamp)
    assert json.loads(report.to_json())["template"] == template
    assert "## Validation" in report.to_markdown()


def test_hourly_one_week_context_uses_real_24h_half_life(rag_config):
    series, truth = hourly_contextual_sample()
    param = load_instruction_library()["hourly_contextual"].parameters
    result = create_anomaly_rag_processor(rag_config).run(
        series, param, template="hourly_contextual", known_labels=list(truth),
    )
    assert param.window_size == 168
    assert result.validation["monitor_alert_rate"] >= 0
    assert result.retrieved
    for timestamp in {item.timestamp for item in result.retrieved}:
        weights = [item.temporal_weight for item in result.retrieved
                   if item.timestamp == timestamp]
        assert sum(weights) == pytest.approx(1)


def test_detects_distribution_shift_and_retrieval_context(rag_config):
    series, _ = hourly_contextual_sample(n=900)
    shifted = series.copy()
    shifted.iloc[-180:] += 0.05  # monitoring-only shift
    parameters = replace(load_instruction_library()["hourly_contextual"].parameters,
                         window_size=48)
    result = create_anomaly_rag_processor(rag_config).run(shifted, parameters)
    assert result.validation["psi"] >= 0
    assert result.validation["embedding_centroid_shift"] > 0
    assert any("shift" in text.lower() or "changed" in text.lower()
               for text in result.warnings)


def test_llm_explanation_cannot_modify_numeric_scores(rag_config):
    def hallucinating_llm(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="The evidence definitely proves a fault"))],
            usage={})

    series = generate_market_case("bond").observations
    parameters = load_instruction_library()["bond_prices"].parameters
    original = create_anomaly_rag_processor(rag_config).run(series, parameters)
    fake = create_llm_client(rag_config.llm, completion_fn=hallucinating_llm)
    with_llm = create_anomaly_rag_processor(rag_config, llm=fake,
                                            llm_enabled=True).run(series, parameters)
    pd.testing.assert_frame_equal(original.scores, with_llm.scores)
    assert original.validation == with_llm.validation
    assert "Unverified LLM interpretation" in with_llm.explanation
    assert "The evidence definitely proves a fault" in with_llm.explanation


def test_rejects_training_shorter_than_requested_window(rag_config):
    data = generate_market_case("fx_spot", n=200).observations
    params = replace(load_instruction_library()["hourly_contextual"].parameters,
                     window_size=168)
    with pytest.raises(ValueError, match="Not enough training rows"):
        create_anomaly_rag_processor(rag_config).run(data, params)
