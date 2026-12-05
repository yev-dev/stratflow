"""Operation-scoped LiteLLM context shared by UI, CLI, and batch workflows."""
from __future__ import annotations

from contextvars import ContextVar
from functools import cached_property
from typing import Literal
from uuid import uuid4

from stratflow.clients.factory import create_embedding_client, create_llm_client
from stratflow.monitoring.llm_trace import trace_event

Origin = Literal["ui", "cli", "batch", "api", "service"]
_active = ContextVar("stratflow_llm_context", default=None)


class LLMContext:
    """Validated settings and lazily shared clients for one logical operation.

    Components receive this object instead of rebuilding provider, credential,
    proxy, and client state independently. Raw credentials are never exposed as
    context attributes.
    """

    def __init__(self, config, session_id=None, *, origin: Origin = "service",
                 active_tab: str | None = None,
                 activation_confirmed: bool = True):
        self.config = config
        self.session_id = session_id or uuid4().hex
        self.origin = origin
        self.active_tab = active_tab
        self.activation_confirmed = activation_confirmed
        self._token = None

    @classmethod
    def current(cls):
        return _active.get()

    @property
    def provider(self) -> str:
        return self.config.llm.provider

    @property
    def model(self) -> str:
        return self.config.llm.model

    @property
    def enabled(self) -> bool:
        return bool(self.config.llm.enabled)

    @property
    def operation_id(self) -> str:
        return self.session_id

    def require_active(self, *, require_llm: bool = True) -> "LLMContext":
        if not self.activation_confirmed:
            raise RuntimeError("Activate the selected workspace operation before using AI")
        if self.origin == "ui" and not self.active_tab:
            raise RuntimeError("The active dashboard tab must be selected")
        if require_llm and not self.enabled:
            raise RuntimeError("Enable the selected LLM connection for this operation")
        return self

    def summary(self) -> dict[str, object]:
        """Return safe context metadata suitable for UI, logs, and checkpoints."""
        return {
            "operation_id": self.operation_id,
            "origin": self.origin,
            "active_tab": self.active_tab,
            "activation_confirmed": self.activation_confirmed,
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "proxy_mode": self.config.llm.proxy_mode,
            "client_type": self.config.llm.mode,
        }

    def child(self, *, session_id: str | None = None) -> "LLMContext":
        """Create a thread-local context carrying the same operation settings."""
        return type(self)(
            self.config,
            session_id=session_id or self.session_id,
            origin=self.origin,
            active_tab=self.active_tab,
            activation_confirmed=self.activation_confirmed,
        )

    def diagnose(self, exc: BaseException) -> str:
        """Return a concise non-secret error for UI and CLI presentation."""
        message = str(exc)
        if self.enabled and self.provider == "github":
            from stratflow.clients.provider_auth import credential_for, github_copilot_status
            status = github_copilot_status(credential_for("github", self.config.llm.api_token))
            if not status["logged_in"]:
                return ("GitHub Copilot OAuth login is missing. Run "
                        "`stratflow --github-login` or complete device login in AI controls, "
                        "then refresh the model list.")
            message_lower = str(exc).lower()
            if "404" in message_lower or "not found" in message_lower:
                return ("GitHub Copilot is logged in, but the selected model or endpoint is unavailable. "
                        "Refresh account-visible models and choose an exact github_copilot/MODEL ID.")
            if "401" in message_lower or "403" in message_lower or "entitlement" in message_lower:
                return ("GitHub Copilot rejected authentication or Copilot entitlement. "
                        "Verify the account, subscription entitlement and OAuth login, then retry.")
            return ("GitHub Copilot OAuth login is present, but the provider/model request failed. "
                    "Refresh account-visible models and verify the exact github_copilot/MODEL ID.")
        if self.enabled and self.config.llm.proxy_mode == "px":
            return "Provider operation failed through Px. Check the local listener and upstream proxy."
        for secret in (self.config.llm.api_token, self.config.embedding.api_token):
            if secret:
                message = message.replace(secret, "***")
        safe_types = (ValueError, RuntimeError, FileNotFoundError, TimeoutError)
        sensitive = ("token", "secret", "api_key", "authorization")
        if isinstance(exc, safe_types) and not any(word in message.lower() for word in sensitive):
            return f"{type(exc).__name__}: {message[:500]}"
        return (f"{type(exc).__name__}: provider operation failed. "
                f"Check {self.provider} model, endpoint, credentials and account access.")

    @cached_property
    def chat(self):
        self.require_active(require_llm=True)
        return create_llm_client(self.config.llm)

    @cached_property
    def embeddings(self):
        self.require_active(require_llm=False)
        return create_embedding_client(self.config.embedding)

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("LLMContext is already active")
        self.require_active(require_llm=False)
        self._token = _active.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                trace_event("operation_failed", error_type=exc_type.__name__)
        finally:
            _active.reset(self._token)
            self._token = None
        return False

    @classmethod
    def from_value(cls, value, *, origin: Origin = "service",
                   active_tab: str | None = None,
                   session_id: str | None = None) -> "LLMContext":
        if isinstance(value, cls):
            return value
        return cls(value, session_id=session_id, origin=origin,
                   active_tab=active_tab)

    @classmethod
    def config_from(cls, value):
        """Compatibility helper for components migrating from AppConfig."""
        return value.config if isinstance(value, cls) else value


_embedding_active = ContextVar("stratflow_embedding_context", default=None)


class EmbeddingContext:
    """Operation-scoped embedding configuration, cache and lazy client."""

    def __init__(self, config, session_id=None, *, origin: Origin = "service",
                 active_tab: str | None = None,
                 activation_confirmed: bool = True):
        self.config = config
        self.session_id = session_id or uuid4().hex
        self.origin = origin
        self.active_tab = active_tab
        self.activation_confirmed = activation_confirmed
        self._token = None

    @property
    def provider(self) -> str:
        return self.config.embedding.credential_provider or self.config.embedding.provider

    @property
    def model(self) -> str:
        return self.config.embedding.model

    def require_active(self) -> "EmbeddingContext":
        if not self.activation_confirmed:
            raise RuntimeError("Activate the selected workspace operation before using embeddings")
        if self.origin == "ui" and not self.active_tab:
            raise RuntimeError("The active dashboard tab must be selected")
        return self

    def list_models(self, *, refresh: bool = False) -> tuple[str, ...]:
        from stratflow.clients.model_catalog import embedding_models
        if refresh:
            try:
                return tuple(embedding_models(
                    self.provider, self.config, self.config.embedding.api_base,
                    self.config.embedding.api_token, refresh=True))
            except (OSError, RuntimeError, ValueError, TypeError):
                return ()
        return tuple(embedding_models(
            self.provider, self.config, self.config.embedding.api_base,
            self.config.embedding.api_token, refresh=False))

    def refresh_models(self) -> tuple[str, ...]:
        return self.list_models(refresh=True)

    @cached_property
    def client(self):
        self.require_active()
        return create_embedding_client(self.config.embedding)

    @property
    def embeddings(self):
        return self.client

    def child(self, *, session_id: str | None = None) -> "EmbeddingContext":
        return type(self)(
            self.config, session_id=session_id or self.session_id,
            origin=self.origin, active_tab=self.active_tab,
            activation_confirmed=self.activation_confirmed,
        )

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("EmbeddingContext is already active")
        self.require_active()
        self._token = _embedding_active.set(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _embedding_active.reset(self._token)
        self._token = None
        return False

    @classmethod
    def current(cls):
        return _embedding_active.get()


class AIContext:
    """Composite operation context exposing separate chat and embedding contexts."""

    def __init__(self, llm: LLMContext, embedding: EmbeddingContext | None = None):
        self.llm = llm
        self.embedding = embedding or EmbeddingContext(
            llm.config,
            session_id=llm.session_id,
            origin=llm.origin,
            active_tab=llm.active_tab,
            activation_confirmed=llm.activation_confirmed,
        )

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(LLMContext(config, **kwargs), EmbeddingContext(config, **kwargs))

    def child(self, *, session_id: str | None = None) -> "AIContext":
        return AIContext(
            self.llm.child(session_id=session_id),
            self.embedding.child(session_id=session_id),
        )

    def __enter__(self):
        self.llm.__enter__()
        try:
            self.embedding.__enter__()
        except Exception:
            self.llm.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        embedding_result = self.embedding.__exit__(exc_type, exc, tb)
        llm_result = self.llm.__exit__(exc_type, exc, tb)
        return bool(embedding_result or llm_result)
