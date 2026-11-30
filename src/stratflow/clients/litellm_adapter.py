"""Provider-neutral LiteLLM request/response adaptation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from stratflow.clients.response_adapters import ExtractedResponse, ResponseAdapterFactory

_REASONING_MODEL_MARKERS = ("reason", "thinking", "flash")
_COMPLETION_TOKEN_MODELS = ("gpt-5", "o1", "o3", "o4")
_MIN_REASONING_OUTPUT_TOKENS = 4096


@dataclass(frozen=True)
class LiteLLMProviderPolicy:
    """Authentication behavior that surrounds an otherwise shared LiteLLM call."""

    uses_oauth_transport: bool = False


_PROVIDER_POLICIES = {
    "ollama": LiteLLMProviderPolicy(),
    "openai": LiteLLMProviderPolicy(),
    "anthropic": LiteLLMProviderPolicy(),
    "azure": LiteLLMProviderPolicy(),
    "deepseek": LiteLLMProviderPolicy(),
    "github": LiteLLMProviderPolicy(uses_oauth_transport=True),
    "github_proxied": LiteLLMProviderPolicy(uses_oauth_transport=True),
    "custom": LiteLLMProviderPolicy(),
}


def provider_policy(provider: str) -> LiteLLMProviderPolicy:
    """Return the registered LiteLLM policy, rejecting unknown routing names."""
    try:
        return _PROVIDER_POLICIES[provider]
    except KeyError as exc:
        raise ValueError(f"Unsupported LiteLLM provider policy: {provider}") from exc


def transport_kwargs(settings: Any, credential: str | None) -> dict[str, str]:
    """Build provider-specific transport arguments without leaking policy to clients."""
    if provider_policy(settings.provider).uses_oauth_transport and credential:
        return {"github_token": credential}
    return {}


def _model_info(model: str) -> dict[str, Any]:
    """Read installed LiteLLM capability metadata without a provider request."""
    try:
        from litellm import get_model_info
        value = get_model_info(model=model)
        return value if isinstance(value, dict) else {}
    except Exception:
        # LiteLLM may raise provider-specific exceptions for an unknown custom model.
        # Capability lookup is optional; request routing must still proceed.
        return {}


def _needs_reasoning_budget(model: str) -> bool:
    info = _model_info(model)
    if info.get("supports_reasoning") is True:
        return True
    model_id = model.rsplit("/", 1)[-1].lower()
    return any(marker in model_id for marker in _REASONING_MODEL_MARKERS)


def _uses_completion_token_parameter(model: str) -> bool:
    info = _model_info(model)
    if info.get("supports_max_completion_tokens") is True:
        return True
    model_id = model.rsplit("/", 1)[-1].lower()
    return model_id.startswith(_COMPLETION_TOKEN_MODELS)


def completion_params(settings: Any, request: Any, messages: list[dict[str, str]],
                      credential: str | None) -> dict[str, Any]:
    """Build one LiteLLM completion payload for any configured provider."""
    requested = request.max_tokens or settings.max_tokens
    if _needs_reasoning_budget(settings.model):
        requested = max(requested, _MIN_REASONING_OUTPUT_TOKENS)
    params: dict[str, Any] = {
        "model": settings.model,
        "messages": messages,
        "timeout": settings.timeout,
        "max_tokens": requested,
    }
    if settings.api_base:
        params["api_base"] = settings.api_base
    if request.response_format is not None:
        params["response_format"] = request.response_format
    if (credential and settings.provider != "ollama"
            and not provider_policy(settings.provider).uses_oauth_transport):
        params["api_key"] = credential
    if _uses_completion_token_parameter(settings.model):
        params["max_completion_tokens"] = params.pop("max_tokens")
    return params


def response_content(answer: Any, configured_model: str, provider: str = "custom") -> tuple[ExtractedResponse, str, dict[str, Any]]:
    """Extract one final text response and validate LiteLLM completion output."""
    choice = answer.choices[0]
    message = choice.message
    extracted = ResponseAdapterFactory.extract(provider, message)
    content = extracted.text
    usage = getattr(answer, "usage", None)
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    usage = usage if isinstance(usage, dict) else {}
    actual_model = getattr(answer, "model", None) or configured_model
    finish_reason = getattr(choice, "finish_reason", None) or "unknown"
    if finish_reason == "length":
        output_tokens = usage.get("completion_tokens")
        detail = f"model={actual_model}, finish_reason=length"
        if output_tokens is not None:
            detail += f", output_tokens={output_tokens}"
        raise ValueError(
            "LiteLLM/provider response was truncated by the output token limit "
            f"({detail}). Increase the model output limit and retry."
        )
    if not content.strip():
        output_tokens = usage.get("completion_tokens")
        detail = f"model={actual_model}, finish_reason={finish_reason}"
        if output_tokens is not None:
            detail += f", output_tokens={output_tokens}"
        raise ValueError(
            "LiteLLM/provider returned no final text "
            f"({detail}). Verify the model ID, output limit, and account access."
        )
    return extracted, actual_model, usage
