import numpy as np
import pandas as pd
import pytest

from stratflow import AnomalyPipeline, Settings
from stratflow.market_scenarios import MARKET_CASES, generate_market_case


@pytest.mark.parametrize(
    "fixture_name,kind", [
        ("fx_prices", "fx_spot"),
        ("fx_vol_prices", "fx_vol"),
        ("equity_prices", "equity"),
        ("equity_vol_prices", "equity_vol"),
        ("bond_prices", "bond"),
    ],
)
def test_named_market_fixtures(request, fixture_name, kind):
    scenario = request.getfixturevalue(fixture_name)
    assert scenario.kind == kind
    assert len(scenario.level) == 500
    assert len(scenario.observations) == 499
    assert isinstance(scenario.level.index, pd.DatetimeIndex)
    assert scenario.level.index.is_monotonic_increasing
    assert (scenario.level > 0).all()
    assert np.isfinite(scenario.observations.to_numpy()).all()
    assert len(scenario.injected_timestamps) == 3
    assert all(ts in scenario.observations.index for ts in scenario.injected_timestamps)


@pytest.mark.parametrize("method", ["statistical", "vector", "ml"])
def test_all_detectors_identify_labelled_market_spikes(market_case, method):
    report = AnomalyPipeline(Settings(
        detector=method, window_size=20, contamination=0.02,
        vector_backend="numpy",
    )).analyze(market_case.observations)
    flags = report.data.is_anomaly
    # A bad market tick often induces a reversal the following day. Count either
    # point as recovery; do not assert perfect coverage from these simple models.
    recovered = sum(
        bool(flags.reindex([ts, ts + pd.offsets.BDay(1)], fill_value=False).any())
        for ts in market_case.injected_timestamps
    )
    assert recovered >= 2, f"{market_case.kind} / {method}: recovered {recovered}/3"
    assert report.summary["n_events"] >= 1


@pytest.mark.parametrize("kind", MARKET_CASES)
def test_qdrant_backend_handles_each_asset_class(kind):
    scenario = generate_market_case(kind, n=300, seed=11)
    report = AnomalyPipeline(Settings(
        detector="vector", vector_backend="qdrant", window_size=20,
    )).analyze(scenario.observations)
    assert report.summary["n_anomalies"] >= 1
    assert report.nearest_patterns


def test_synthetic_generation_is_reproducible():
    a = generate_market_case("bond", n=250, seed=777)
    b = generate_market_case("bond", n=250, seed=777)
    pd.testing.assert_series_equal(a.level, b.level)
    pd.testing.assert_series_equal(a.observations, b.observations)


def test_unsupported_market_case_fails():
    with pytest.raises(ValueError, match="Unknown market scenario"):
        generate_market_case("crypto")
