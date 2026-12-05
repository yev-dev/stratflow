"""Embedding client interface and LiteLLM implementation.

Natural-language embeddings are an *experimental* option for numeric anomaly
windows. The default numeric WindowEncoder remains preferred for market data.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

from stratflow.config import EmbeddingSettings
from stratflow.clients.provider_auth import require_credential, litellm_transport


class EmbeddingClient(ABC):
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return (n_texts, vector_dimension) float embeddings."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LiteLLMEmbeddingClient(EmbeddingClient):
    def __init__(
        self, settings: EmbeddingSettings | None = None,
        embedding_fn: Callable[..., Any] | None = None,
    ):
        self.settings = settings or EmbeddingSettings()
        self._embedding_fn = embedding_fn

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not self.settings.model.strip():
            raise ValueError("Select an embedding model or enter its deployment ID in AI controls.")
        if not texts:
            return np.empty((0, 0), dtype=float)
        if self._embedding_fn is None:
            from litellm import embedding
            call = embedding
        else:
            call = self._embedding_fn
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.settings.batch_size):
            batch = texts[start:start + self.settings.batch_size]
            params = {
                "model": self.settings.model, "input": batch,
                "timeout": self.settings.timeout,
            }
            if self.settings.api_base:
                params["api_base"] = self.settings.api_base
            model_prefix = self.settings.model.split("/", 1)[0]
            provider = "ollama" if model_prefix in {"ollama", "ollama_chat"} else model_prefix
            provider = self.settings.credential_provider or provider
            github = provider in {"github", "github_copilot"}
            if provider == "github_copilot":
                provider = "github"
            # GitHub Copilot embedding support depends on subscription/model;
            # keep the default embedding provider independent (Ollama).

            credential = require_credential(
                provider,
                self.settings.api_token,
                forward_api_token=self.settings.forward_api_token,
            )
            if credential and not github and self.settings.forward_api_token is True:
                params["api_key"] = credential
            with litellm_transport(self.settings, github_token=credential if github else None):
                response = call(**params)
            entries = sorted(response.data, key=lambda row: row["index"])
            if len(entries) != len(batch):
                raise ValueError("Embedding response count does not match input count")
            vectors.extend([entry["embedding"] for entry in entries])
        array = np.asarray(vectors, dtype=float)
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError("Embedding provider returned invalid vectors")
        return array
