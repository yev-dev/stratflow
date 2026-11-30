"""Single vector backend selection point."""

from stratflow.config import Settings
from stratflow.stores.base import VectorStore
from stratflow.stores.numpy_store import NumpyVectorStore
from stratflow.stores.qdrant_store import QdrantVectorStore


def create_vector_store(config: Settings) -> VectorStore:
    if config.vector_backend == "numpy":
        return NumpyVectorStore()
    if config.vector_backend == "qdrant":
        return QdrantVectorStore(url=config.qdrant_url, api_key=config.qdrant_api_key)
    raise ValueError(f"Unknown vector store: {config.vector_backend}")

