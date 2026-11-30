"""Presentation-only charts shared across quantitative dashboard pages."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_lines(series: dict[str, pd.Series], *, title: str, ylabel: str = "Value"):
    """Chart aligned series without changing observations or their underlying units."""
    fig, ax = plt.subplots(figsize=(11, 3.5))
    for label, values in series.items():
        if values is not None and not values.empty:
            ax.plot(values.index, values.values, label=label, alpha=0.85, lw=1.2)
    ax.set(title=title, ylabel=ylabel, xlabel="Date")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_drift(reference: pd.Series, current: pd.Series):
    """Overlay distributions; paired data must be in equivalent units."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.hist(reference.dropna(), bins=30, density=True, alpha=0.5, label="Reference")
    ax.hist(current.dropna(), bins=30, density=True, alpha=0.5, label="Current")
    ax.set(xlabel="Observation", ylabel="Density", title="Input distribution comparison")
    ax.legend()
    fig.tight_layout()
    return fig
