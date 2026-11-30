"""Strict ingestion and reproducible synthetic time series."""

import numpy as np
import pandas as pd


def validate_series(series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError("Expected a pandas Series")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("Series index must be a DatetimeIndex")
    if not series.index.is_unique:
        raise ValueError("Duplicate timestamps are not supported")
    if len(series) == 0:
        raise ValueError("Series is empty")
    values = pd.to_numeric(series, errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Series contains NaN or infinite values; clean these before analysis")
    return values.sort_index().rename(series.name or "value")


def load_csv(file_or_path, date_col: str = "date", value_col: str = "value",
             allow_missing: bool = False) -> pd.Series:
    df = pd.read_csv(file_or_path)
    if date_col not in df or value_col not in df:
        raise ValueError(f"CSV must contain '{date_col}' and '{value_col}' columns")
    dates = pd.to_datetime(df[date_col], errors="raise", utc=True)
    values = pd.to_numeric(df[value_col], errors="raise").to_numpy(dtype=float)
    series = pd.Series(values, index=dates, name=value_col)
    if allow_missing:
        if series.index.has_duplicates:
            raise ValueError("Duplicate timestamps are not supported")
        if np.isinf(series.to_numpy(dtype=float)).any():
            raise ValueError("Infinite CSV values are not valid gaps")
        return series.sort_index()
    return validate_series(series)


def generate_demo(n: int = 700, seed: int = 42) -> pd.Series:
    """Stationary returns with deliberate anomalies in the monitoring region."""
    if n < 100:
        raise ValueError("At least 100 observations required")
    rng = np.random.default_rng(seed)
    observations = rng.normal(0, 0.005, n)
    observations[int(n * 0.83)] += 0.055
    observations[int(n * 0.91)] -= 0.050
    observations[-14] += 0.065
    dates = pd.bdate_range("2021-01-01", periods=n, tz="UTC")
    return pd.Series(observations, index=dates, name="EURUSD simulated daily returns")

