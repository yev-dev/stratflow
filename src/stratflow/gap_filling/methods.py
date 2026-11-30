"""Six gap-filling algorithms: three causal and three retrospective.

Retrospective algorithms must never be used to backtest real-time detection:
they can use observations that were not available at the gap timestamp.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .base import GapFiller


class ForwardFill(GapFiller):
    name = "forward_fill"

    def _fill(self, series: pd.Series) -> pd.Series:
        # A leading gap stays NaN because no historical observation exists.
        return series.ffill()


class LinearInterpolation(GapFiller):
    name = "linear"
    causal = False

    def _fill(self, series: pd.Series) -> pd.Series:
        return series.interpolate(method="linear", limit_direction="both")


class TimeInterpolation(GapFiller):
    name = "time"
    causal = False

    def _fill(self, series: pd.Series) -> pd.Series:
        # Unlike linear interpolation, uses actual elapsed time between dates.
        return series.interpolate(method="time", limit_direction="both")


class RollingMedian(GapFiller):
    name = "rolling_median"

    def __init__(self, window: int = 10):
        self.window = window

    def _fill(self, series: pd.Series) -> pd.Series:
        result = series.copy()
        for i in range(len(result)):
            if pd.isna(result.iloc[i]):
                history = result.iloc[max(0, i - self.window):i].dropna()
                if not history.empty:
                    result.iloc[i] = float(history.median())
        return result


class KalmanFilter(GapFiller):
    """Scalar causal random-walk Kalman prediction/update."""

    name = "kalman"

    def __init__(self, process_var: float = 1e-4, measurement_var: float = 1e-2):
        self.process_var = process_var
        self.measurement_var = measurement_var

    def _fill(self, series: pd.Series) -> pd.Series:
        result = series.copy()
        # Parameters are absolute variances. Estimating either from the entire
        # input series would leak future volatility into earlier predictions.
        q = self.process_var
        r = self.measurement_var
        mean: float | None = None
        uncertainty = r
        for i, value in enumerate(series.to_numpy(dtype=float)):
            if mean is None:
                if np.isfinite(value):
                    mean = float(value)
                continue
            uncertainty += q  # State prediction: x[t|t-1] = x[t-1|t-1]
            if np.isfinite(value):
                gain = uncertainty / (uncertainty + r)
                mean += gain * (float(value) - mean)
                uncertainty *= 1.0 - gain
            else:
                result.iloc[i] = mean  # Predict without update for a missing tick
        return result


class RandomForestFill(GapFiller):
    """Retrospective ML regression on time and lagged observations.

    Training includes *all* observed rows, so earlier missing points can be
    informed by later dates. This is suitable for historical repair only.
    """

    name = "random_forest"
    causal = False

    def __init__(self, min_training_rows: int = 20):
        self.min_training_rows = min_training_rows

    @staticmethod
    def _features(series: pd.Series) -> np.ndarray:
        idx = series.index
        elapsed = (idx.asi8 - idx.asi8[0]) / 86_400_000_000_000
        baseline = series.ffill().bfill()
        return np.column_stack([
            elapsed / max(float(elapsed[-1]), 1.0),
            np.sin(2 * np.pi * idx.day_of_week / 7),
            np.cos(2 * np.pi * idx.day_of_week / 7),
            baseline.shift(1).bfill().to_numpy(dtype=float),
            baseline.shift(2).bfill().to_numpy(dtype=float),
        ])

    def _fill(self, series: pd.Series) -> pd.Series:
        observed = series.notna().to_numpy()
        if int(observed.sum()) < self.min_training_rows:
            raise ValueError(
                f"Random forest needs {self.min_training_rows} observed data points"
            )
        features = self._features(series)
        model = RandomForestRegressor(
            n_estimators=80, max_depth=7, min_samples_leaf=2, random_state=42,
            n_jobs=1,
        )
        model.fit(features[observed], series.to_numpy(dtype=float)[observed])
        result = series.copy()
        if (~observed).any():
            result.iloc[np.flatnonzero(~observed)] = model.predict(features[~observed])
        return result
