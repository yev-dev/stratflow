"""Vector-neighbour anomaly score, with a backend-agnostic store."""

import numpy as np
import pandas as pd

from stratflow.detectors.base import AnomalyDetector
from stratflow.embedding import WindowEncoder
from stratflow.stores.base import Neighbor, VectorStore


class VectorSimilarityDetector(AnomalyDetector):
    def __init__(self, store: VectorStore, window_size: int = 30, neighbors: int = 5,
                 embedding_client=None):
        self.store = store
        self.encoder = WindowEncoder(window_size)
        self.embedding_client = embedding_client
        self.window_size = window_size
        self.neighbors = neighbors
        self._fitted = False
        self._retrieved: dict[pd.Timestamp, list[Neighbor]] = {}
        self.reference_vectors: np.ndarray | None = None
        self.monitoring_vectors: np.ndarray | None = None

    def fit(self, reference: pd.Series) -> "VectorSimilarityDetector":
        if len(reference) < self.window_size + self.neighbors:
            raise ValueError("Not enough reference windows for nearest-neighbour search")
        vectors = self._embed(self.encoder.fit(reference).training_windows(reference))
        self.reference_vectors = vectors.copy()
        metadata = [
            {"start": str(reference.index[i]),
             "end": str(reference.index[i + self.window_size - 1]),
             "position": i}
            for i in range(len(vectors))
        ]
        self.store.upsert(vectors, metadata)
        self._fitted = True
        return self

    def score(self, segment: pd.Series, context: pd.Series) -> pd.Series:
        if not self._fitted:
            raise RuntimeError("Detector must be fitted")
        vectors = self._embed(self.encoder.transform(segment, context))
        self.monitoring_vectors = vectors.copy()
        self._retrieved = {}
        scores: list[float] = []
        for timestamp, vector in zip(segment.index, vectors):
            nearest = self.store.query(np.asarray(vector), k=self.neighbors)
            if not nearest:
                raise ValueError("No historical matches from vector store")
            self._retrieved[timestamp] = nearest
            scores.append(float(np.mean([n.distance for n in nearest])))
        return pd.Series(scores, index=segment.index, name="anomaly_score")

    def similar_patterns(self, timestamp: pd.Timestamp) -> list[Neighbor]:
        return self._retrieved.get(timestamp, [])

    def _embed(self, normalized_windows: np.ndarray) -> np.ndarray:
        if self.embedding_client is None:
            return normalized_windows
        # Experimental text encoding of numeric windows. Use the default raw
        # numeric vectors for calibrated market-data anomaly research.
        texts = [
            "time series window: " + ", ".join(f"{value:.5f}" for value in row)
            for row in normalized_windows
        ]
        return self.embedding_client.embed_documents(texts)

