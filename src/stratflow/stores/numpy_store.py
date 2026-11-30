"""Exact in-process NumPy backend for tests and lightweight deployments."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from stratflow.stores.base import Neighbor, VectorStore


class NumpyVectorStore(VectorStore):
    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._metadata: list[dict[str, Any]] = []

    def upsert(self, vectors: np.ndarray, metadata: Sequence[dict[str, Any]]) -> None:
        array = np.asarray(vectors, dtype=float)
        if array.ndim != 2 or len(array) != len(metadata) or not len(array):
            raise ValueError("Vectors and metadata must have matching nonempty rows")
        if not np.isfinite(array).all():
            raise ValueError("Non-finite vectors")
        self._vectors = array.copy()
        self._metadata = [dict(item) for item in metadata]

    def query(
        self, vector: np.ndarray, k: int, filters: Mapping[str, Any] | None = None
    ) -> list[Neighbor]:
        if self._vectors is None:
            raise RuntimeError("Store is empty")
        q = np.asarray(vector, dtype=float)
        if q.shape != (self._vectors.shape[1],):
            raise ValueError("Query vector dimension mismatch")
        allowed = [
            i for i, meta in enumerate(self._metadata)
            if all(meta.get(key) == value for key, value in (filters or {}).items())
        ]
        distances = np.linalg.norm(self._vectors[allowed] - q, axis=1)
        indices = np.argsort(distances)[:k]
        return [
            Neighbor(id=allowed[j], distance=float(distances[j]),
                     metadata=self._metadata[allowed[j]])
            for j in indices
        ]

