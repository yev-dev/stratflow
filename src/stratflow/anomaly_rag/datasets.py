"""Reproducible hourly fixture for 168-hour contextual anomaly research."""

import numpy as np
import pandas as pd


def hourly_contextual_sample(n: int = 1200, seed: int = 42,
                             ) -> tuple[pd.Series, tuple[pd.Timestamp, ...]]:
    if n < 400:
        raise ValueError("Hourly research sample needs at least 400 observations")
    rng = np.random.default_rng(seed)
    hours = np.arange(n)
    baseline = (0.002 * np.sin(2 * np.pi * hours / 24)
                + 0.001 * np.sin(2 * np.pi * hours / 168))
    values = baseline + rng.normal(0, 0.0012, n)
    targets = [int(n * ratio) for ratio in (0.82, 0.89, 0.96)]
    for index, shock in zip(targets, (0.022, -0.027, 0.031)):
        values[index] += shock
    dates = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return (pd.Series(values, index=dates, name="simulated_fx_hourly_changes"),
            tuple(dates[index] for index in targets))
