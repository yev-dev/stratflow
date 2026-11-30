"""Window-based machine-learning anomaly detectors."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from stratflow.detectors.base import AnomalyDetector
from stratflow.embedding import WindowEncoder


class MLWindowDetector(AnomalyDetector):
    def __init__(self, window_size: int = 30, algorithm: str = "isolation_forest"):
        if algorithm not in {"isolation_forest", "lof"}:
            raise ValueError(f"Unsupported ML algorithm: {algorithm}")
        self.algorithm = algorithm
        self.encoder = WindowEncoder(window_size)
        self.model: IsolationForest | LocalOutlierFactor | None = None

    def fit(self, reference: pd.Series) -> "MLWindowDetector":
        windows = self.encoder.fit(reference).training_windows(reference)
        if len(windows) < 10:
            raise ValueError("Not enough training windows")
        if self.algorithm == "isolation_forest":
            self.model = IsolationForest(
                n_estimators=100, contamination="auto", random_state=42, n_jobs=1
            )
        else:
            self.model = LocalOutlierFactor(
                n_neighbors=min(20, len(windows) - 1), novelty=True
            )
        self.model.fit(windows)
        return self

    def score(self, segment: pd.Series, context: pd.Series) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Detector must be fitted")
        windows = self.encoder.transform(segment, context)
        # Both sklearn estimators have higher score_samples for more normal points.
        scores = -np.asarray(self.model.score_samples(windows), dtype=float)
        return pd.Series(scores, index=segment.index, name="anomaly_score")

