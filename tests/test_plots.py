"""Seaborn plots remain reusable independently of Streamlit and Jupyter."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from stratflow.pipeline import AnalysisReport
from stratflow.plots import (
    plot_detector_comparison,
    plot_monitoring,
    plot_scores,
    plot_series,
)

plt.switch_backend("Agg")


@pytest.fixture
def monitored():
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    return pd.DataFrame({
        "value": np.linspace(0.01, 0.05, len(dates)),
        "score": np.linspace(0.1, 1.3, len(dates)),
        "is_anomaly": [False] * 10 + [True, True],
    }, index=dates)


def test_market_chart_marks_known_injections(monitored):
    fig = plot_series(monitored["value"], title="FX prices", ylabel="EUR/USD",
                      anomalies=monitored.index[-2:])
    try:
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_title() == "FX prices"
        assert len(fig.axes[0].collections) >= 1  # Seaborn scatter marks
    finally:
        plt.close(fig)


def test_market_chart_without_injections(monitored):
    fig = plot_series(monitored["value"], title="Bond prices")
    try:
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_ylabel() == "Value"
    finally:
        plt.close(fig)


def test_monitoring_and_scores(monitored):
    monitor_fig = plot_monitoring(monitored)
    scores_fig = plot_scores(monitored, threshold=0.8)
    try:
        assert len(monitor_fig.axes[0].collections) >= 1
        assert "Threshold" in scores_fig.axes[0].get_legend_handles_labels()[1]
    finally:
        plt.close(monitor_fig)
        plt.close(scores_fig)


def test_comparison_uses_relative_scores(monitored):
    reports = {
        "statistical": AnalysisReport(data=monitored, threshold=0.8, summary={}),
        "ml": AnalysisReport(data=monitored, threshold=0.6, summary={}),
    }
    fig = plot_detector_comparison(reports)
    try:
        assert len(fig.axes[0].lines) >= 3  # two models plus threshold
        assert "ml" in fig.axes[0].get_legend_handles_labels()[1]
    finally:
        plt.close(fig)


def test_comparison_requires_report():
    with pytest.raises(ValueError, match="At least one"):
        plot_detector_comparison({})
