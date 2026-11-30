"""No-network tests for LiteLLM factories and context batching."""

from types import SimpleNamespace

import numpy as np
import pytest

from stratflow.clients import (
    BatchedLLMClient,
    LLMClient,
    LLMRequest,
    create_embedding_client,
    create_llm_client,
)
from stratflow.config import EmbeddingSettings, LLMSettings


def fake_completion(**kwargs):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="summarized"))],
        usage={"total_tokens": 9},
    )


def test_single_llm_request_response():
    config = LLMSettings(model="ollama_chat/mock", max_context_chars=500,
                         batch_context_chars=100)
    client = create_llm_client(config, completion_fn=fake_completion)
    assert isinstance(client, LLMClient)
    response = client.request(LLMRequest(prompt="Describe an anomaly", context="tick"))
    assert response.text == "summarized"
    assert response.batches == 1
    assert response.usage["total_tokens"] == 9
    with pytest.raises(ValueError, match="Context exceeds"):
        client.request(LLMRequest(prompt="too long", context="x" * 501))


def test_batched_context_stays_within_provider_limits():
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return fake_completion()

    settings = LLMSettings(mode="batched", max_context_chars=500,
                           batch_context_chars=120)
    client = create_llm_client(settings, completion_fn=complete)
    assert isinstance(client, BatchedLLMClient)
    response = client.request(LLMRequest(
        prompt="Summarise", context=("prices moved sharply then reverted. " * 24)
    ))
    assert response.batches == len(calls)
    assert len(calls) > 2
    assert response.text == "summarized"
    for call in calls:
        assert len(call["messages"][-1]["content"]) < 1200


def test_embeddings_are_ordered_and_batched():
    calls = []

    def embed(**kwargs):
        calls.append(kwargs["input"])
        # Deliberately return rows in reverse order.
        return SimpleNamespace(data=[
            {"index": i, "embedding": [float(len(text)), float(i)]}
            for i, text in reversed(list(enumerate(kwargs["input"])))
        ])

    client = create_embedding_client(
        EmbeddingSettings(batch_size=2), embedding_fn=embed,
    )
    vectors = client.embed_documents(["a", "bb", "ccc"])
    assert vectors.shape == (3, 2)
    assert len(calls) == 2
    np.testing.assert_array_equal(vectors[:, 0], [1, 2, 3])
    assert client.embed_query("four").shape == (2,)
