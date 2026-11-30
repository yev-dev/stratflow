"""Qdrant adapter; detectors never depend on the Qdrant client API."""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models

from stratflow.stores.base import Neighbor, VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(
        self, url: str | None = None, api_key: str | None = None,
        collection_name: str | None = None, client: QdrantClient | None = None,
    ) -> None:
        self.client = client or (QdrantClient(url=url, api_key=api_key)
                                 if url else QdrantClient(":memory:"))
        # Distinct collection each run avoids overwriting other analyses.
        self.collection_name = collection_name or f"stratflow_{uuid4().hex[:12]}"
        self._initialized = False

    def upsert(self, vectors: np.ndarray, metadata: Sequence[dict[str, Any]]) -> None:
        array = np.asarray(vectors, dtype=float)
        if array.ndim != 2 or len(array) != len(metadata) or not len(array):
            raise ValueError("Vectors and metadata must have matching nonempty rows")
        if not np.isfinite(array).all():
            raise ValueError("Non-finite vectors")
        if not self._initialized:
            if self.client.collection_exists(self.collection_name):
                raise ValueError("Collection already exists; use a fresh name")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=array.shape[1], distance=models.Distance.EUCLID
                ),
            )
            self._initialized = True
        self.client.upsert(
            collection_name=self.collection_name,
            wait=True,
            points=[models.PointStruct(id=i, vector=v.tolist(), payload=dict(meta))
                    for i, (v, meta) in enumerate(zip(array, metadata))],
        )

    def query(
        self, vector: np.ndarray, k: int, filters: Mapping[str, Any] | None = None
    ) -> list[Neighbor]:
        if not self._initialized:
            raise RuntimeError("Store is empty")
        query_filter = None
        if filters:
            query_filter = models.Filter(must=[
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
                for key, value in filters.items()
            ])
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=np.asarray(vector, dtype=float).tolist(),
            limit=k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [Neighbor(id=int(point.id), distance=float(point.score),
                         metadata=dict(point.payload or {})) for point in response.points]

