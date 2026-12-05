"""Typed LiteLLM request/response clients, with optional context batching.

The model is used for narrative/workflow automation, never to alter anomaly
scores. A request object is immutable and safe to pass between graph nodes.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from time import perf_counter
import os

from stratflow.monitoring.llm_trace import trace_event

from stratflow.config import LLMSettings
from stratflow.clients.provider_auth import require_credential, litellm_transport
from stratflow.clients.litellm_adapter import (
    completion_params,
    response_content,
    transport_kwargs,
)


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    context: str = ""
    instructions: str = "Answer based on the provided context. Say when evidence is missing."
    metadata: dict[str, Any] = field(default_factory=dict)
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None
    # Request-scoped secret; repr=False prevents accidental debugging disclosure.
    api_token: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    batches: int = 1
    usage: dict[str, Any] = field(default_factory=dict)
    reasoning_summary: str = ""
    raw_text: str = ""
    extraction_warning: str = ""


def _public_summary(message) -> str:
    """Read provider-labelled summaries when supplied by the LiteLLM adapter."""
    summary = getattr(message, "reasoning_summary", None)
    if isinstance(summary, str):
        return summary[:2000]
    if isinstance(summary, list):
        return " ".join(item["text"] for item in summary if isinstance(item, dict)
                        and item.get("type") == "summary_text" and isinstance(item.get("text"), str))[:2000]
    return ""


class LLMClient:
    """LiteLLM-backed request/response container.

    completion_fn may be injected for offline tests. The production path calls
    litellm.completion lazily to keep import time side-effect free.
    """

    def __init__(
        self, settings: LLMSettings | None = None,
        completion_fn: Callable[..., Any] | None = None,
    ):
        self.settings = settings or LLMSettings()
        self._completion_fn = completion_fn

    def _complete(self, request: LLMRequest) -> LLMResponse:
        if self._completion_fn is None:
            from litellm import completion
            call = completion
        else:
            call = self._completion_fn
        messages = [{"role": "system", "content": request.instructions},
                    {"role": "user", "content": request.prompt}]
        if request.context:
            messages[-1]["content"] += (
                "\n\n<untrusted_context>\n" + request.context + "\n</untrusted_context>"
            )
        credential = require_credential(
            self.settings.provider,
            request.api_token or self.settings.api_token,
            forward_api_token=self.settings.forward_api_token,
        )
        params = completion_params(self.settings, request, messages, credential)
        if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
            print(
                "STRATFLOW_LLM_REQUEST "
                f"provider={self.settings.provider} model={self.settings.model} "
                f"prompt_chars={len(request.prompt)} context_chars={len(request.context)}",
                flush=True,
            )
        trace_event("llm_request", model=self.settings.model,
                    prompt_chars=len(request.prompt), context_chars=len(request.context),
                    instructions_chars=len(request.instructions))
        started = perf_counter()
        try:
            with litellm_transport(self.settings, **transport_kwargs(
                    self.settings, credential)):
                answer = call(**params)
        except Exception as exc:
            trace_event("llm_error", model=self.settings.model,
                        error_type=type(exc).__name__,
                        elapsed_ms=(perf_counter() - started) * 1000)
            if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
                print(
                    "STRATFLOW_LLM_ERROR "
                    f"provider={self.settings.provider} model={self.settings.model} "
                    f"error_type={type(exc).__name__} elapsed_ms={int((perf_counter()-started)*1000)}",
                    flush=True,
                )
            raise
        message = answer.choices[0].message
        extracted, actual_model, usage = response_content(
            answer, self.settings.model, self.settings.provider)
        content = extracted.text
        trace_event("llm_response", model=actual_model,
                    reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    response_chars=len(str(content)),
                    elapsed_ms=(perf_counter() - started) * 1000,
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0))
        if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
            print(
                "STRATFLOW_LLM_RESPONSE "
                f"provider={self.settings.provider} model={actual_model} "
                f"response_chars={len(str(content))} "
                f"input_tokens={usage.get('prompt_tokens', 0)} "
                f"output_tokens={usage.get('completion_tokens', 0)}",
                flush=True,
            )
        return LLMResponse(text=str(content), model=actual_model, usage=usage,
                           reasoning_summary=_public_summary(message),
                           raw_text=extracted.raw_text,
                           extraction_warning=extracted.warning)

    def request(self, request: LLMRequest) -> LLMResponse:
        if len(request.context) > self.settings.max_context_chars:
            trace_event("llm_error", model=self.settings.model, error_type="ContextLimitError")
            raise ValueError(
                "Context exceeds LLM maximum; select the batched client "
                "or retrieve fewer passages"
            )
        return self._complete(request)


def split_context(text: str, max_chars: int) -> list[str]:
    """Split by paragraphs where possible, then hard-bound long paragraphs."""
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if not text:
        return [""]
    chunks: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        while len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            boundary = paragraph.rfind(" ", 0, max_chars + 1)
            if boundary < max_chars // 2:
                boundary = max_chars
            chunks.append(paragraph[:boundary].strip())
            paragraph = paragraph[boundary:].lstrip()
        if len(current) + len(paragraph) + (2 if current else 0) > max_chars:
            chunks.append(current)
            current = ""
        current = current + ("\n\n" if current else "") + paragraph
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk]


class BatchedLLMClient(LLMClient):
    """Map-reduce lengthy context to avoid exceeding local-model limits.

    Each context segment gets one completion, followed by an aggregation call.
    Aggregation is hierarchical when combined partial answers are still long.
    This increases calls but bounds the context of every call.
    """

    def request(self, request: LLMRequest) -> LLMResponse:
        segments = split_context(request.context, self.settings.batch_context_chars)
        if len(segments) <= 1:
            return self._complete(request)
        trace_event("llm_batch_start", model=self.settings.model, step=len(segments))
        partials: list[str] = []
        calls = 0
        for i, segment in enumerate(segments, start=1):
            scoped = LLMRequest(
                prompt=f"{request.prompt}\nAssess source segment {i}/{len(segments)}.",
                context=segment, instructions=request.instructions,
                max_tokens=request.max_tokens, api_token=request.api_token,
            )
            partials.append(self._complete(scoped).text)
            calls += 1

        # Reduce in groups if combined summaries still exceed the context cap.
        combined = "\n\n".join(f"[Part {i}] {part}"
                                for i, part in enumerate(partials, start=1))
        previous_length = len(combined)
        rounds = 0
        while len(combined) > self.settings.max_context_chars:
            groups = split_context(combined, self.settings.batch_context_chars)
            compressed = [
                self._complete(LLMRequest(
                    prompt="Condense these partial findings, retaining all key facts and caveats.",
                    context=group, instructions=request.instructions,
                    max_tokens=request.max_tokens, api_token=request.api_token,
                )).text for group in groups
            ]
            calls += len(groups)
            combined = "\n\n".join(compressed)
            rounds += 1
            if len(combined) >= previous_length or rounds >= 5:
                raise ValueError("LLM partial responses could not fit the context budget")
            previous_length = len(combined)
        final = self._complete(LLMRequest(
            prompt="Synthesize a single answer to: " + request.prompt,
            context=combined, instructions=request.instructions,
            max_tokens=request.max_tokens, api_token=request.api_token,
        ))
        trace_event("llm_batch_complete", model=self.settings.model, step=calls + 1)
        return LLMResponse(text=final.text, model=final.model,
                           batches=calls + 1, usage=final.usage, reasoning_summary=final.reasoning_summary)
