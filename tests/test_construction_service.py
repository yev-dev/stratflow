"""Construction service invokes swappable detectors without changing price output."""

from dataclasses import replace
import numpy as np
import pytest

from stratflow.anomaly_rag.proxies import generate_equity_proxy_case
from stratflow.config import load_app_config
from stratflow.services import TimeSeriesConstructionService


@pytest.mark.parametrize("method", ["statistical", "vector", "ml", "rag", "proxy_rag"])
def test_construction_can_screen_using_any_anomaly_service(method, tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    sample = generate_equity_proxy_case(n=550)
    base = load_app_config()
    factory = TimeSeriesConstructionService(replace(
        base, construction=replace(base.construction, rag_anomaly_enabled=True)))
    # Traditional time-series screening accepts stationary returns; proxy RAG
    # requires positive levels and indexes (the API makes this explicit).
    if method == "proxy_rag":
        source, proxies = sample.target, sample.proxies
    else:
        source, proxies = np.log(sample.target).diff().dropna(), None
    outcome = factory.run(source, gap_method="forward_fill", frequency="Weekly (Friday)",
                          inject_missing_fraction=0.04, anomaly_method=method,
                          proxies=proxies)
    assert outcome.detection is not None
    assert outcome.detection.method == method
    assert outcome.detection.summary["n_anomalies"] >= 0
    assert outcome.metrics["filled"] > 0
    assert len(outcome.contracted) < len(outcome.repaired)
    assert outcome.original.equals(source)
    # Anomaly scores are advisory, construction output is not adjusted to them.
    assert len(outcome.repaired) == len(source)


def test_construction_rejects_mismatched_proxy_calendar(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    sample = generate_equity_proxy_case(n=550)
    base = load_app_config()
    factory = TimeSeriesConstructionService(replace(
        base, construction=replace(base.construction, rag_anomaly_enabled=True)))
    with pytest.raises(ValueError, match="identical timestamp"):
        factory.run(sample.target, anomaly_method="proxy_rag",
                    proxies=sample.proxies.iloc[1:])
