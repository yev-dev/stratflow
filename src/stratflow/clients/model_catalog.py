"""Discovery for LiteLLM chat model choices without calling a hosted model.

Discovery is advisory: models advertised by a provider can require permissions,
region availability, deployment names or subscriptions. Operators can supply
an exact LiteLLM model ID if it is missing from the catalogue.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stratflow.clients.models import list_ollama_models
from stratflow.clients.model_catalogue import ModelCatalogue
from stratflow.clients.provider_auth import PROVIDERS

_PREFIX = {
    "ollama": ("ollama_chat/", "ollama/"),
    "github": ("github_copilot/",),
    "openai": ("openai/",),
    "anthropic": ("anthropic/",),
    "azure": ("azure/",),
    "deepseek": ("deepseek/",),
    "custom": (),
}


def models_for_provider(provider: str, settings: Any, *, discover_ollama: bool = False) -> list[str]:
    """Return configured models plus compatible LiteLLM catalogue model names.

    Never consult remote hosted APIs or send credentials. Ollama is contacted
    only if explicitly requested, and only at the user-configured endpoint.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    configured_catalog = getattr(settings, "model_catalog", {}).get(provider, [])
    candidates: set[str] = set(configured_catalog)
    candidates.discard("*")
    if settings.provider == provider:
        candidates.add(settings.model)

    try:
        import litellm
        catalogue: Mapping = getattr(litellm, "model_cost", {}) or {}
        for model, details in catalogue.items():
            if not isinstance(model, str) or not isinstance(details, dict):
                continue
            if details.get("mode", "chat") not in ("chat", "completion", None):
                continue
            if provider in ("custom", "azure"):
                # Account-specific deployment IDs are configured explicitly.
                continue
            meta_provider = str(details.get("litellm_provider", ""))
            if model.startswith(_PREFIX[provider]):
                candidates.add(model)
            elif meta_provider == provider and "/" not in model:
                # Many LiteLLM catalogue keys omit the normalised provider prefix.
                candidates.add(f"{provider}/{model}")
    except ImportError:
        pass  # Installed source without optional provider catalogue.

    if provider == "ollama" and discover_ollama:
        try:
            candidates.update(list_ollama_models(settings.api_base or "http://localhost:11434"))
        except (OSError, ValueError, TypeError, TimeoutError):
            pass  # Local server offline; configured names remain available.
    prefixes = _PREFIX[provider]
    return sorted(m for m in candidates if m and (not prefixes or m.startswith(prefixes)))


def _copilot_models(provider, token, settings, *, kind):
    import httpx
    from dataclasses import replace
    from litellm.llms.github_copilot.authenticator import Authenticator
    from litellm.llms.github_copilot.common_utils import get_copilot_default_headers
    from stratflow.clients.provider_auth import litellm_transport
    from pathlib import Path
    import os
    route = replace(settings, provider=provider, proxy_mode="none")
    with litellm_transport(route, github_token=token):
        auth = Authenticator()
        if not Path(auth.access_token_file).is_file():
            return []
        base = auth.get_api_base() or os.getenv("GITHUB_COPILOT_API_BASE") or "https://api.githubcopilot.com"
        headers = get_copilot_default_headers(auth.get_api_key())
        result = httpx.get(base.rstrip("/") + "/models", headers=headers, timeout=4)
        return sorted({"github_copilot/" + row["id"] for row in result.raise_for_status().json()["data"]
                       if row.get("capabilities", {}).get("type", "chat") in
                       ({"embedding", "embeddings"} if kind == "embedding" else {"chat"})
                       and (row.get("policy") or {}).get("state") != "disabled"
                       and (kind == "embedding" or "/chat/completions" in
                            (row.get("supported_endpoints") or ["/chat/completions"]))})


def discover_chat_models(provider, api_base, token, settings, *, refresh: bool = False):
    """Cache-first chat model discovery; remote probing occurs only on miss/refresh."""
    catalogue = ModelCatalogue()
    if not refresh:
        cached = catalogue.get(provider, api_base, "chat", token)
        if cached is not None:
            return list(cached)
    discovered: list[str] = []
    import httpx

    try:
        if provider == "ollama":
            discovered = list_ollama_models(api_base or "http://localhost:11434")
        elif provider == "github":
            discovered = _copilot_models(provider, token, settings, kind="chat")
        else:
            endpoints = {
             "openai": "https://api.openai.com/v1/models",
             "deepseek": "https://api.deepseek.com/models",
             "anthropic": "https://api.anthropic.com/v1/models",
            }
            if api_base and provider in endpoints:
             # Only list at the endpoint where the inference client will use the key.
                if api_base.rstrip("/") != endpoints[provider].rsplit("/models", 1)[0]:
                    discovered = []
            if provider not in endpoints or not token:
                discovered = []
            elif discovered == []:
                headers = ({"x-api-key": token, "anthropic-version": "2023-06-01"}
                    if provider == "anthropic" else {"Authorization": f"Bearer {token}"})
                models = set()
                params = {"limit": 1000} if provider == "anthropic" else {}
                with httpx.Client(timeout=3.0, follow_redirects=False) as client:
                    for _ in range(10):
                        response = client.get(endpoints[provider], headers=headers, params=params)
                        response.raise_for_status()
                        data = response.json()
                        for row in data["data"]:
                            models.add(f"{provider}/{row['id']}")
                        if provider != "anthropic" or not data.get("has_more"):
                            break
                        params["after_id"] = data["last_id"]
                if provider == "openai":
                    models.intersection_update(models_for_provider(provider, settings))
                discovered = sorted(models)
    except (httpx.HTTPError, RuntimeError, ImportError, OSError, KeyError, ValueError, TypeError):
        discovered = []
    if discovered:
        catalogue.put(provider, api_base, "chat", token, discovered)
    return discovered


def embedding_models(provider, settings, endpoint, token, *, refresh: bool = False):
    """Cache-first embedding discovery; remote/provider probing occurs on miss or refresh."""
    catalogue = ModelCatalogue()
    if not refresh:
        cached = catalogue.get(provider, endpoint, "embedding", token)
        if cached is not None:
            return list(cached)
    discovered: set[str] = set()
    configured_catalog = getattr(settings, "model_catalog", {}).get(provider, [])
    discovered.update(str(model).strip() for model in configured_catalog if str(model).strip())
    import httpx
    import litellm

    route = {"custom": "openai", "github": "github_copilot"}.get(provider, provider)
    found = set()
    if provider == "ollama":
        base = (endpoint or "http://localhost:11434").rstrip("/")
        try:
            with httpx.Client(timeout=2, follow_redirects=False) as client:
                tags = client.get(base + "/api/tags").raise_for_status().json()["models"]
                for tag in tags[:64]:
                    name = tag["name"]
                    caps = client.post(base + "/api/show", json={"model": name}).raise_for_status().json()
                    if "embedding" in caps.get("capabilities", []):
                        found.add("ollama/" + name)
        except (httpx.HTTPError, ImportError, ValueError, KeyError, TypeError):
            pass
    if provider == "github":
        from stratflow.config import LLMSettings
        try:
            found.update(_copilot_models(provider, token, LLMSettings(), kind="embedding"))
        except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError):
            pass
    if (provider == "openai" and token and not endpoint) or (provider == "custom" and endpoint):
        try:
            result = httpx.get((endpoint or "https://api.openai.com/v1").rstrip("/") + "/models",
                               headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=3)
            found.update("openai/" + row["id"] for row in result.raise_for_status().json()["data"]
                         if "embed" in row["id"].lower() or row.get("mode") == "embedding")
        except (httpx.HTTPError, ImportError, ValueError, KeyError, TypeError):
            pass
    if not found and provider not in {"custom", "azure"}:
        for model, meta in litellm.model_cost.items():
            if meta.get("mode") == "embedding" and meta.get("litellm_provider") == route:
                found.add(model if model.startswith(route + "/") else f"{route}/{model}")
    if settings.model.startswith(route + "/") and provider != "custom":
        found.add(settings.model)
    if found:
        catalogue.put(provider, endpoint, "embedding", token, found)
    return sorted(found)
