"""Configurable factories for model services."""

from stratflow.clients.embedding import EmbeddingClient, LiteLLMEmbeddingClient
from stratflow.clients.llm import BatchedLLMClient, LLMClient
from stratflow.clients.budgeted import BudgetedLLMClient
from stratflow.config import EmbeddingSettings, LLMSettings


def create_llm_client(settings: LLMSettings, **kwargs) -> LLMClient:
    """Build a LiteLLM-backed client for every provider, including Copilot."""
    if settings.mode == "batched":
        return BatchedLLMClient(settings, **kwargs)
    if settings.mode == "budgeted":
        return BudgetedLLMClient(settings, **kwargs)
    if settings.mode in {"standard", "single"}:
        return LLMClient(settings, **kwargs)
    raise ValueError(f"Unknown LLM mode: {settings.mode}")


def create_embedding_client(settings: EmbeddingSettings, **kwargs) -> EmbeddingClient:
    if settings.provider == "litellm":
        return LiteLLMEmbeddingClient(settings, **kwargs)
    raise ValueError(f"Unknown embedding provider: {settings.provider}")
