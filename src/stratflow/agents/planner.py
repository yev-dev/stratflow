"""One bounded LLM planning call; ignore non-allowlisted tool suggestions."""

import json

from stratflow.clients.llm import LLMClient, LLMRequest

from .tools import ResearchTools


def select_tools(llm: LLMClient, prompt: str, *, processor: str,
                 allowed_tools: tuple[str, ...] | None = None,
                 descriptions: dict[str, str] | None = None) -> tuple[str, ...]:
    """The planner never executes arbitrary code or user-supplied tool names."""
    allowed = allowed_tools or ResearchTools.names(processor)
    definitions = "\n".join(f"- {name}: {descriptions.get(name, '')}"
                            for name in allowed) if descriptions else ", ".join(allowed)
    response = llm.request(LLMRequest(
        prompt=(f"User request: {prompt}\nChoose up to two tools from:\n{definitions}\n"
                'Return only JSON: {"tools":["tool_name"]}.'),
        instructions="You route read-only research tools. Never invent tool names.",
        max_tokens=100,
    ))
    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    try:
        payload = json.loads(raw)
        requested = payload.get("tools", [])
        if not isinstance(requested, list):
            raise TypeError("Invalid tool list")
        selected = tuple(name for name in requested if name in allowed)[:2]
    except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
        selected = ()
    return selected or (allowed[0],)
