"""Optional Qdrant adapter for second-stage passage embeddings.

Summary embeddings are *never* stored here: those belong to the SQLite/NumPy
catalogue. Qdrant is created lazily and only receives shortlisted passages.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np


class QdrantPassageStore:
    def __init__(self, settings):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise ImportError("Install qdrant-client to use rag.full_text_backend=qdrant") from exc
        self.models = models
        self.settings = settings
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url,
                                      api_key=settings.qdrant_api_key)
        else:
            Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=settings.qdrant_path)

    def collection(self, embedding_model: str, dimension: int) -> str:
        digest = hashlib.sha256(embedding_model.encode("utf-8")).hexdigest()[:12]
        return f"{self.settings.qdrant_collection_prefix}_{digest}_{dimension}"

    def ensure_collection(self, collection: str, dimension: int) -> None:
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=self.models.VectorParams(
                    size=dimension, distance=self.models.Distance.COSINE,
                ),
            )

    def upsert_document(self, collection: str, document_id: str,
                        rows: list[dict], vectors: np.ndarray) -> None:
        dimension = int(vectors.shape[1])
        self.ensure_collection(collection, dimension)
        self.client.upsert(
            collection_name=collection,
            wait=True,
            points=[self.models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"stratflow:{collection}:{document_id}:{row['ordinal']}")),
                vector=vector.astype(float).tolist(),
                payload={"document_id": document_id,
                         "ordinal": row["ordinal"], "page": row["page"],
                         "content": row["content"]},
            ) for row, vector in zip(rows, vectors)],
        )

    def search(self, collection: str, vector: np.ndarray, document_ids: list[str],
               limit: int) -> list[dict]:
        if not document_ids or not self.client.collection_exists(collection):
            return []
        response = self.client.query_points(
            collection_name=collection, query=vector.astype(float).tolist(),
            query_filter=self.models.Filter(must=[self.models.FieldCondition(
                key="document_id",
                match=self.models.MatchAny(any=document_ids),
            )]),
            with_payload=True, limit=limit,
        )
        return [{**dict(point.payload or {}), "similarity": float(point.score)}
                for point in response.points]

    def delete_document(self, collection: str, document_id: str) -> None:
        if not self.client.collection_exists(collection):
            return
        self.client.delete(
            collection_name=collection,
            points_selector=self.models.FilterSelector(filter=self.models.Filter(
                must=[self.models.FieldCondition(
                    key="document_id", match=self.models.MatchValue(value=document_id),
                )],
            )),
            wait=True,
        )

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()
