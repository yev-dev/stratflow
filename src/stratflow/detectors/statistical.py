"""Causal, rolling z-score anomaly detector."""

import numpy as np
import pandas as pd

from stratflow.detectors.base import AnomalyDetector


class RollingZScoreDetector(AnomalyDetector):
    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._fitted = False

    def fit(self, reference: pd.Series) -> "RollingZScoreDetector":
        if len(reference) < self.window_size:
            raise ValueError("Reference period is shorter than rolling window")
        self._fitted = True
        return self

    def score(self, segment: pd.Series, context: pd.Series) -> pd.Series:
        if not self._fitted:
            raise RuntimeError("Detector must be fitted")
        if len(context) < self.window_size:
            raise ValueError("Insufficient earlier observations")
        combined = pd.concat([context.iloc[-self.window_size:], segment])
        # Shift avoids incorporating the point being scored into its baseline.
        history = combined.shift(1)
        mean = history.rolling(self.window_size).mean()
        std = history.rolling(self.window_size).std(ddof=0).clip(lower=1e-9)
        scores = np.abs(combined - mean) / std
        return pd.Series(scores.iloc[-len(segment):].to_numpy(), index=segment.index,
                         name="anomaly_score")

