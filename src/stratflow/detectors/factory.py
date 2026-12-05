"""Factory used by the LangGraph workflow, CLI, and dashboard."""

from stratflow.config import Settings
from stratflow.detectors.base import AnomalyDetector
from stratflow.detectors.ml import MLWindowDetector
from stratflow.detectors.statistical import RollingZScoreDetector
from stratflow.detectors.vector import VectorSimilarityDetector
from stratflow.stores.base import VectorStore
from stratflow.stores.factory import create_vector_store


def create_detector(config: Settings, store: VectorStore | None = None) -> AnomalyDetector:
    if config.detector == "statistical":
        return RollingZScoreDetector(window_size=config.window_size)
    if config.detector == "ml":
        return MLWindowDetector(window_size=config.window_size,
                                algorithm=config.ml_algorithm)
    if config.detector == "vector":
        embedding_client = None
        if config.vector_embedding_mode == "litellm":
             from stratflow.clients.factory import create_embedding_client
             from stratflow.config import EmbeddingSettings
             from stratflow.clients.context import LLMContext
             from stratflow.clients.context import EmbeddingContext
             ctx = LLMContext.current()
             embedding_ctx = EmbeddingContext.current()
             embedding_client = (embedding_ctx.embeddings if embedding_ctx
                                 else ctx.embeddings if ctx
                                 else create_embedding_client(EmbeddingSettings(
                                    model=config.embedding_model,
                                    api_base=config.embedding_api_base,
                                )))
        return VectorSimilarityDetector(
            store=store or create_vector_store(config),
            window_size=config.window_size,
            neighbors=config.neighbors,
            embedding_client=embedding_client,
        )
    raise ValueError(f"Unknown detector: {config.detector}")

