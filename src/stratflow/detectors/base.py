"""Uniform detection interface for statistical, similarity, and ML methods."""

from abc import ABC, abstractmethod

import pandas as pd

from stratflow.stores.base import Neighbor


class AnomalyDetector(ABC):
    @abstractmethod
    def fit(self, reference: pd.Series) -> "AnomalyDetector":
        """Fit using only the historical reference segment."""

    @abstractmethod
    def score(self, segment: pd.Series, context: pd.Series) -> pd.Series:
        """Higher score means more anomalous; context strictly precedes segment."""

    def similar_patterns(self, timestamp: pd.Timestamp) -> list[Neighbor]:
        return []

