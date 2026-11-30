"""Safe model-connection probe shared by dashboard and API users.

Does not open a database, load source series or forward financial context.
Responses are transient; the common telemetry recorder stores metadata only.
"""
from __future__ import annotations

from uuid import uuid4

from stratflow.clients import LLMRequest, create_llm_client
from stratflow.config import LLMSettings


def inspect_llm_connection(settings: LLMSettings, *,
                           prompt: str = "Reply with READY and the model name.",
                           max_tokens: int = 80, client=None) -> dict:
    """Run the probe and return answer plus LiteLLM-reported routing metadata."""
    instruction = prompt.strip()
    if not instruction or len(instruction) > 600:
        raise ValueError("Sanity prompt must contain 1–600 characters")
    if not 10 <= max_tokens <= 256:
        raise ValueError("Sanity reply must be restricted to 10–256 tokens")
    llm = client or create_llm_client(settings)
    probe_token = str(uuid4())
    response = llm.request(LLMRequest(
        prompt=f"{instruction}\nReturn this exact probe token: {probe_token}", context="",
        instructions=("You are checking model connectivity for StratFlow. "
                      "Give a short text response. Do not ask for or reveal secrets. "
                      "No market or customer data has been supplied."),
        max_tokens=(max(max_tokens, 1024) if settings.provider.startswith("github")
                    and settings.model.split("/")[-1].startswith(("gpt-5", "o1", "o3", "o4"))
                    else max_tokens),
    ))
    return {
        "text": response.text,
        "requested_model": settings.model,
        "reported_model": response.model,
        "usage": response.usage,
        "probe_token": probe_token,
        "probe_confirmed": probe_token in response.text,
        "reasoning_summary": response.reasoning_summary,
    }


def test_llm_connection(settings: LLMSettings, *, prompt: str = "Reply with READY and the model name.",
                        max_tokens: int = 80, client=None) -> str:
    """Invoke exactly one short health prompt through the selected LiteLLM client.

    A provided client is useful for offline tests; no credentials or original
    prompts are persisted by this service. For batched/budgeted modes the
    normal client accounting and trace metadata still apply.
    """
    return inspect_llm_connection(
        settings, prompt=prompt, max_tokens=max_tokens, client=client)["text"]
