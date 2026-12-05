"""Model client contracts and factories."""

from .embedding import EmbeddingClient, LiteLLMEmbeddingClient
from .factory import create_embedding_client, create_llm_client
from .llm import BatchedLLMClient, LLMClient, LLMRequest, LLMResponse
from .budgeted import BudgetedLLMClient
from .provider_auth import credential_for, PROVIDERS
from .models import configure_llm, list_ollama_models, ollama_chat_model
from .context import AIContext, EmbeddingContext, LLMContext

__all__ = [
    "BatchedLLMClient",
    "BudgetedLLMClient",
    "EmbeddingClient",
    "LLMClient",
    "credential_for",
    "PROVIDERS",
    "LLMRequest",
    "LLMResponse",
    "LiteLLMEmbeddingClient",
    "configure_llm",
    "create_embedding_client",
    "create_llm_client",
    "list_ollama_models",
    "ollama_chat_model",
    "LLMContext",
    "EmbeddingContext",
    "AIContext",
]
