"""Regression tests for all six methods across all five asset classes."""

import numpy as np
import pandas as pd
import pytest

from stratflow.config import GAP_METHODS, GapFillingSettings, Settings
from stratflow.gap_filling import create_gap_filler
from stratflow.pipeline import AnomalyPipeline


@pytest.mark.parametrize("method", GAP_METHODS)
def test_gap_methods_preserve_observed_values_and_repair_interior(market_case, method):
    truth = market_case.level
    gapped = truth.copy()
    gapped.iloc[70:75] = np.nan
    gapped.iloc[190] = np.nan
    filler = create_gap_filler(GapFillingSettings(
        method=method, allow_lookahead=True, min_training_rows=20,
    ), proxy=truth.shift(1) if method.startswith("proxy_") else None)
    result = filler.fill(gapped)
    assert result.n_filled == 6
    assert result.n_unresolved == 0
    assert result.filled.index.equals(truth.index)
    pd.testing.assert_series_equal(
        result.filled[gapped.notna()], truth[gapped.notna()]
    )
    assert np.isfinite(result.filled.to_numpy()).all()
    assert np.isfinite(result.filled.iloc[70:75]).all()


@pytest.mark.parametrize("method", ["linear", "time", "random_forest"])
def test_lookahead_methods_rejected_by_default(method):
    with pytest.raises(ValueError, match="future observations"):
        create_gap_filler(GapFillingSettings(method=method))


@pytest.mark.parametrize("method", ["forward_fill", "rolling_median", "kalman"])
def test_causal_fillers_never_see_future_values(method):
    idx = pd.bdate_range("2024-01-01", periods=50, tz="UTC")
    early = np.linspace(100, 110, 50)
    gapped_a = pd.Series(early, index=idx)
    gapped_a.iloc[24] = np.nan
    gapped_b = gapped_a.copy()
    gapped_b.iloc[25:] += 1000  # Far-future values must not affect t=24.
    filler = create_gap_filler(GapFillingSettings(method=method))
    assert filler.fill(gapped_a).filled.iloc[24] == pytest.approx(
        filler.fill(gapped_b).filled.iloc[24]
    )


def test_leading_gap_cannot_be_filled_causally():
    idx = pd.date_range("2024-01-01", periods=5, tz="UTC")
    original = pd.Series([np.nan, 2, 3, 4, 5], index=idx)
    result = create_gap_filler(GapFillingSettings()).fill(original)
    assert result.n_unresolved == 1


def test_gap_fill_rejects_infinity_and_duplicate_timestamps():
    idx = pd.date_range("2024-01-01", periods=3, tz="UTC")
    filler = create_gap_filler(GapFillingSettings())
    with pytest.raises(ValueError, match="Infinite"):
        filler.fill(pd.Series([1, np.inf, 3], index=idx))
    with pytest.raises(ValueError, match="duplicate"):
        filler.fill(pd.Series([1, 2, 3], index=[idx[0], idx[0], idx[1]]))


def test_langgraph_pipeline_can_impute_before_detector():
    idx = pd.bdate_range("2024-01-01", periods=400, tz="UTC")
    rng = np.random.default_rng(12)
    series = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    series.iloc[80:85] = np.nan
    settings = Settings(detector="statistical", window_size=20,
                        gap_fill_enabled=True, gap_method="forward_fill")
    report = AnomalyPipeline(settings).analyze(series)
    assert report.summary["gap_filling"]["n_filled"] == 5
