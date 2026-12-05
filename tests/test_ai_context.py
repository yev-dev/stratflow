import pytest

from stratflow.clients.context import AIContext, EmbeddingContext, LLMContext
from stratflow.config import load_app_config


def test_ai_context_exposes_llm_and_embedding_children(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    config = load_app_config(profile="dev")
    ai = AIContext.from_config(config, origin="test", session_id="ctx-1")
    child = ai.child(session_id="ctx-child")
    assert isinstance(child.llm, LLMContext)
    assert isinstance(child.embedding, EmbeddingContext)
    assert child.llm.session_id == "ctx-child"
    assert child.embedding.session_id == "ctx-child"


def test_ai_context_contextvars_activate_and_restore(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path))
    ai = AIContext.from_config(load_app_config(profile="dev"), origin="test")
    with ai:
        assert LLMContext.current() is ai.llm
        assert EmbeddingContext.current() is ai.embedding
    assert LLMContext.current() is None
    assert EmbeddingContext.current() is None
