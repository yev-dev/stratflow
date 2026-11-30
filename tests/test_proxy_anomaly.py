"""Proxy-index and weighted basket RAG methodology, no external LLM required."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stratflow.anomaly_rag.instructions import (
    format_instruction_block,
    load_instruction_library,
    parse_instruction_block,
    parse_proxy_weights,
)
from stratflow.anomaly_rag.proxies import ProxyAnomalyRAGProcessor, generate_equity_proxy_case
from stratflow.config import load_app_config
from stratflow.services import create_anomaly_service
from stratflow.services.anomaly import ANOMALY_METHODS


@pytest.fixture
def equity_indexes():
    return generate_equity_proxy_case(n=600, seed=2026)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    return load_app_config(profile="dev")


@pytest.mark.parametrize("key,columns", [
    ("equity_proxy_index", ["SP500"]),
    ("equity_proxy_basket", ["SP500", "TECH", "SECTOR"]),
])
def test_proxy_rag_recovers_equity_specific_bad_ticks_and_explains_market_events(
    config, equity_indexes, key, columns
):
    instruction = load_instruction_library()[key].parameters
    report = ProxyAnomalyRAGProcessor(config).run(
        equity_indexes.target, equity_indexes.proxies[columns], instruction,
        known_labels=list(equity_indexes.injected_timestamps), template=key)
    assert set(report.summary["proxy_weights"]) == set(columns)
    assert sum(report.summary["proxy_weights"].values()) == pytest.approx(1)
    assert report.validation["proxy_fit_training_only"] is True
    assert "proxy_beta_relative_shift" in report.validation
    assert "proxy_tracking_error_std_ratio" in report.validation
    assert "training-only OLS" in report.summary["methodology"]
    assert len(report.retrieved) > 0
    assert len(report.summary["instruction_sha256"]) == 64
    assert "expected_return" in report.scores.columns
    assert "basket_return" in report.scores.columns
    labelled = report.scores.index.intersection(equity_indexes.injected_timestamps)
    assert report.scores.loc[labelled, "is_anomaly"].sum() >= 3
    # Shared market shocks are correctly priced by index moves; they must not
    # routinely be mistaken for stock-only data corruption.
    common = report.scores.index.intersection(equity_indexes.market_shock_timestamps)
    assert not report.scores.loc[common, "is_anomaly"].any()
    assert "proxy_beta" in report.to_json()


def test_weighted_index_basket_and_single_index_have_distinct_fits(config, equity_indexes):
    templates = load_instruction_library()
    single = ProxyAnomalyRAGProcessor(config).run(
        equity_indexes.target, equity_indexes.proxies[["SP500"]],
        templates["equity_proxy_index"].parameters)
    basket = ProxyAnomalyRAGProcessor(config).run(
        equity_indexes.target, equity_indexes.proxies,
        templates["equity_proxy_basket"].parameters)
    assert not np.isclose(single.summary["proxy_beta"], basket.summary["proxy_beta"])
    assert basket.validation["proxy_training_r_squared"] > 0.7


def test_prompt_includes_proxy_mode_and_weights_and_rejects_executable_payloads():
    parameters = load_instruction_library()["equity_proxy_basket"].parameters
    raw = format_instruction_block(parameters)
    assert "- proxy_mode: basket" in raw
    assert "- proxy_weights: SP500=0.50,TECH=0.35,SECTOR=0.15" in raw
    assert parse_instruction_block(raw) == parameters
    assert parse_proxy_weights("SP500=2,SECTOR=1") == {"SP500": 2.0, "SECTOR": 1.0}
    with pytest.raises(ValueError):
        parse_proxy_weights("SP500=__import__('os').system('echo bad')")
    with pytest.raises(ValueError):
        parse_instruction_block(raw.replace("proxy_mode: basket", "proxy_mode: arbitrary"))
    with pytest.raises(ValueError):
        parse_instruction_block(raw.replace("SP500=0.50", "SP500=-0.50"))


def test_misaligned_or_invalid_proxy_prices_fail_explicitly(config, equity_indexes):
    params = load_instruction_library()["equity_proxy_basket"].parameters
    runner = ProxyAnomalyRAGProcessor(config)
    with pytest.raises(ValueError, match="identical timestamp"):
        runner.run(equity_indexes.target, equity_indexes.proxies.iloc[1:], params)
    broken = equity_indexes.proxies.copy()
    broken.iloc[3, 0] = 0
    with pytest.raises(ValueError, match="positive price levels"):
        runner.run(equity_indexes.target, broken, params)
    wrong = replace(params, proxy_weights="SP500=0.5,UNKNOWN=0.5")
    with pytest.raises(ValueError, match="names must match"):
        runner.run(equity_indexes.target, equity_indexes.proxies, wrong)


def test_factory_exposes_five_detection_methods_with_shared_result(config, equity_indexes):
    assert set(ANOMALY_METHODS) == {"statistical", "vector", "ml", "rag", "proxy_rag"}
    for kind in ANOMALY_METHODS:
        worker = create_anomaly_service(kind, config)
        if kind == "proxy_rag":
            result = worker.analyze(equity_indexes.target, proxies=equity_indexes.proxies)
        else:
            # Conventional detectors and ordinary RAG receive stationary
            # log-return inputs; proxy-RAG accepts aligned price levels.
            returns = np.log(equity_indexes.target).diff().dropna()
            result = worker.analyze(returns)
        assert result.method == kind
        assert isinstance(result.data, pd.DataFrame)
        assert {"score", "is_anomaly", "value"} <= set(result.data.columns)
        assert np.isfinite(result.threshold)
        assert result.summary["n_events"] >= 0
    with pytest.raises(ValueError, match="requires"):
        create_anomaly_service("proxy_rag", config).analyze(equity_indexes.target)


def test_main_cli_single_proxy_template_uses_only_sp500(monkeypatch, tmp_path, capsys):
    import sys

    from stratflow.cli import main

    monkeypatch.setattr(sys, "argv", ["stratflow", "--detector", "proxy_rag",
                                    "--anomaly-template", "equity_proxy_index",
                                    "--home", str(tmp_path / "stratflow")])
    main()
    printed = capsys.readouterr().out
    assert '"proxy_mode": "single"' in printed
    assert '"SP500": 1.0' in printed
