"""LLM provider overrides and live Ollama model discovery."""

import json
from collections.abc import Callable
from dataclasses import replace
from urllib.parse import urlsplit
from urllib.request import urlopen

from stratflow.config import LLMSettings
from stratflow.clients.provider_auth import PROVIDERS


def ollama_chat_model(name: str) -> str:
    """Convert Ollama's local tag into the LiteLLM chat route."""
    return name if name.startswith(("ollama/", "ollama_chat/")) else f"ollama_chat/{name}"


def list_ollama_models(
    api_base: str = "http://localhost:11434", *,
    opener: Callable = urlopen, timeout: int = 3,
) -> list[str]:
    """GET /api/tags; returned names become valid LiteLLM dropdown choices."""
    parsed = urlsplit(api_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Ollama URL must use HTTP(S) and include a host")
    if parsed.username or parsed.password:
        raise ValueError("Credentials must not be embedded in Ollama URLs")
    url = api_base.rstrip("/") + "/api/tags"
    with opener(url, timeout=timeout) as response:
        data = response.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("Ollama model list exceeds the supported limit")
    payload = json.loads(data)
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise TypeError("Unexpected Ollama /api/tags response")
    names = [str(entry.get("name") or entry.get("model") or "").strip()
             for entry in payload["models"] if isinstance(entry, dict)]
    return sorted({ollama_chat_model(value) for value in names if value})


def configure_llm(
    base: LLMSettings, *, provider: str | None = None,
    model: str | None = None, api_base: str | None = None,
    api_token: str | None = None, proxy_mode: str | None = None,
    px_local_url: str | None = None, px_upstream_proxy: str | None = None,
    px_auto_start: bool | None = None,
) -> LLMSettings:
    """Select a compatible provider route and attach in-memory credentials.

    Every provider, including GitHub Copilot, uses LiteLLM. GitHub uses
    the `github_copilot/` LiteLLM route and a GitHub Copilot OAuth login.
    """
    chosen = provider or base.provider
    if chosen not in PROVIDERS:
        raise ValueError(f"Unsupported LLM provider {chosen!r}")
    if model and model.strip():
        selected_model = model.strip()
    elif chosen != base.provider:
        configured_models = base.model_catalog.get(chosen, [])
        if configured_models:
            selected_model = configured_models[0]
        else:
            selected_model = base.model
    else:
        selected_model = base.model
    if chosen == "ollama":
        selected_model = ollama_chat_model(selected_model)
    elif chosen == "github":
        if not selected_model.startswith("github_copilot/"):
            raise ValueError(
                "GitHub requires an exact LiteLLM github_copilot/MODEL ID "
                "from the account catalogue or explicit selection"
            )
    else:
        prefix = {"azure": "azure"}.get(chosen, chosen)
        if not selected_model.startswith(prefix + "/"):
            raise ValueError(f"Model for {chosen} must start with {prefix}/")
    if chosen == "github" and api_base:
        raise ValueError("For GitHub Copilot configure GITHUB_COPILOT_API_BASE in .env")
    selected_base = api_base if api_base is not None else (
        base.api_base if chosen == base.provider and chosen != "github" else None)
    configured = replace(base, provider=chosen, model=selected_model,
                   api_base=selected_base,
                   api_token=(api_token if api_token else
                              base.api_token if chosen == base.provider else None),
                   proxy_mode=("none" if chosen == "github" else
                               proxy_mode or (base.proxy_mode if chosen == base.provider
                                              else "none")),
                   px_local_url=px_local_url or base.px_local_url,
                   px_upstream_proxy=px_upstream_proxy or base.px_upstream_proxy,
                   px_auto_start=(px_auto_start if px_auto_start is not None
                                  else base.px_auto_start),
                   enabled=True)
    return configured.for_model() if chosen != base.provider or selected_model != base.model else configured
