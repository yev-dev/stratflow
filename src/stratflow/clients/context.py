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
        if self.enabled and self.provider in {"github", "github_proxied"}:
            return ("GitHub Copilot operation failed. Verify the OAuth access token/device login, "
                    "Copilot entitlement, and selected github_copilot model. "
                    + ("Check the corporate Px listener/upstream proxy. "
                       if self.provider == "github_proxied" else "Direct GitHub does not use Px. "))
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
