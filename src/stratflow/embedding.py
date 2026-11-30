"""Causal time-window encoder, independent of vector storage and models."""

import numpy as np
import pandas as pd


class WindowEncoder:
    """Robustly scale from training data, preserving amplitude and local shape."""

    def __init__(self, window_size: int):
        self.window_size = window_size
        self.center: float | None = None
        self.scale: float | None = None

    def fit(self, train: pd.Series) -> "WindowEncoder":
        values = train.to_numpy(dtype=float)
        self.center = float(np.median(values))
        mad = float(np.median(np.abs(values - self.center)))
        self.scale = max(1.4826 * mad, float(np.std(values)) * 0.01, 1e-9)
        return self

    def training_windows(self, train: pd.Series) -> np.ndarray:
        return self._windows(train.to_numpy(dtype=float))

    def transform(self, segment: pd.Series, context: pd.Series) -> np.ndarray:
        """One causal window per segment point, using only earlier context."""
        if len(context) < self.window_size - 1:
            raise ValueError("Not enough prior context for the window size")
        values = np.concatenate(
            [context.to_numpy(dtype=float)[-(self.window_size - 1):],
             segment.to_numpy(dtype=float)]
        )
        return self._windows(values)

    def _windows(self, values: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("Encoder must be fitted first")
        if len(values) < self.window_size:
            raise ValueError("Series shorter than the configured window")
        windows = np.lib.stride_tricks.sliding_window_view(values, self.window_size)
        return (windows - self.center) / self.scale

