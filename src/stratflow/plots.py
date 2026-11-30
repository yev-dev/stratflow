"""Reusable Seaborn charts for the Streamlit UI and financial notebooks.

The plotting layer is separate from anomaly detection and returns Matplotlib
figures. Callers own figure display and cleanup (``plt.close(fig)``).
"""

from collections.abc import Iterable, Mapping

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from stratflow.pipeline import AnalysisReport


def plot_series(
    series: pd.Series,
    *,
    title: str,
    ylabel: str = "Value",
    anomalies: Iterable[pd.Timestamp] = (),
) -> Figure:
    """Plot a market or transformed time series, highlighting known bad quotes."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    sns.lineplot(x=series.index, y=series.to_numpy(), ax=ax,
                 color="steelblue", label="Observed series")
    anomaly_dates = pd.DatetimeIndex(anomalies)
    if len(anomaly_dates):
        flagged = series.reindex(anomaly_dates).dropna()
        if not flagged.empty:
            sns.scatterplot(x=flagged.index, y=flagged.to_numpy(), ax=ax,
                            color="crimson", marker="X", s=110,
                            label="Anomaly")
    ax.set(title=title, xlabel="Date", ylabel=ylabel)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_monitoring(data: pd.DataFrame) -> Figure:
    """Display monitored values with the detector's anomalous timestamps."""
    return plot_series(data["value"], title="Monitoring series",
                       ylabel="Observed value", anomalies=data.index[data["is_anomaly"]])


def plot_scores(data: pd.DataFrame, threshold: float) -> Figure:
    """Plot anomaly scores and the calibrated decision threshold."""
    fig, ax = plt.subplots(figsize=(11, 3.2))
    sns.lineplot(x=data.index, y=data["score"].to_numpy(), ax=ax,
                 color="steelblue", label="Anomaly score")
    ax.axhline(threshold, color="crimson", linestyle="--", label="Threshold")
    ax.set(title="Anomaly scores", xlabel="Date", ylabel="Score")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_detector_comparison(reports: Mapping[str, AnalysisReport]) -> Figure:
    """Compare each model's score relative to its calibrated threshold.

    Ratios share a decision boundary at one; they are not equal-probability
    scores and should not be interpreted as directly calibrated likelihoods.
    """
    if not reports:
        raise ValueError("At least one detector report is required")
    frames = []
    for name, report in reports.items():
        frames.append(pd.DataFrame({
            "date": report.data.index,
            "relative_score": report.data["score"].to_numpy()
            / max(abs(report.threshold), 1e-9),
            "detector": name,
        }))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    sns.lineplot(data=pd.concat(frames, ignore_index=True), x="date",
                 y="relative_score", hue="detector", estimator=None, ax=ax)
    ax.axhline(1.0, color="crimson", linestyle="--", label="Threshold")
    ax.set(title="Anomaly scores relative to threshold", xlabel="Date",
           ylabel="Score / threshold")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
