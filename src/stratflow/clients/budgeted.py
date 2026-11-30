"""Budgeted, serial LiteLLM calls for hosted research workflows.

This is compliant throttling, not a way around GitHub Copilot's limits.
A provider allowance exhaustion always requires waiting, paying, or switching
(with authorization) to a legitimate alternative provider.

In-process coordination works across clients in one Python interpreter only.
Multi-worker deployments require a shared limiter (Redis / database lease).
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

from stratflow.clients.llm import LLMClient, LLMRequest, LLMResponse, split_context
from stratflow.monitoring.llm_trace import trace_event


class LLMCallBudgetExceeded(RuntimeError):
    """Prevent a workflow exceeding the configured hosted-model call budget."""


class ProviderRateLimitPaused(RuntimeError):
    """Provider requested a longer cooldown than this interactive run permits."""


# Shared between client instances in one Python process. Deliberately serial.
_LIMIT_LOCK = threading.RLock()
_NEXT_ALLOWED: dict[tuple[str, str, str], float] = {}


def _status_code(exc: Exception) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        value = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _retry_after(exc: Exception) -> float | None:
    headers = (getattr(exc, "headers", None) or
               getattr(getattr(exc, "response", None), "headers", None) or {})
    header = next((value for name, value in headers.items()
                   if str(name).lower() == "retry-after"), None)
    if header is None:
        return None
    try:
        return max(0.0, float(header))
    except (TypeError, ValueError):
        try:
            dt = parsedate_to_datetime(header)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


class BudgetedLLMClient(LLMClient):
    """One call for short evidence; bounded map/reduce only if necessary.

    Additional calls for ReAct planning share the same instance budget.
    A quota error is never converted into retries for a different identity.
    """

    def __init__(self, settings=None, completion_fn=None, *, sleep_fn=None, clock_fn=None):
        super().__init__(settings=settings, completion_fn=completion_fn)
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.monotonic
        self.calls = 0
        self._key = (self.settings.provider, self.settings.model,
                     self.settings.api_base or "")

    def _paced_complete(self, request: LLMRequest) -> LLMResponse:
        retries = 0
        while True:
            if self.calls >= self.settings.budget_max_calls:
                raise LLMCallBudgetExceeded(
                    "LLM call budget reached: narrow document filters, reduce retrieved "
                    "passages, disable multi-step ReAct, or explicitly raise the budget."
                )
            with _LIMIT_LOCK:
                next_allowed = _NEXT_ALLOWED.get(self._key, self._clock())
                wait = max(0.0, next_allowed - self._clock())
                if wait:
                    self._sleep(wait)
                _NEXT_ALLOWED[self._key] = (self._clock() +
                                            self.settings.budget_min_interval_seconds)
                self.calls += 1
                trace_event("llm_budget_call", model=self.settings.model,
                            call_index=self.calls,
                            max_calls=self.settings.budget_max_calls)
                try:
                    return self._complete(request)
                except Exception as exc:
                    # Do not retry auth, quota/credit, content safety, or context errors.
                    if _status_code(exc) != 429:
                        raise
                    delay = _retry_after(exc)
                    if delay is None:
                        delay = min(2 ** retries, 16.0)
                    trace_event("llm_rate_limit", model=self.settings.model,
                                retry_after_seconds=round(delay, 2))
                    if (retries >= self.settings.budget_max_retries or
                            delay > self.settings.budget_max_retry_wait_seconds or
                            self.calls >= self.settings.budget_max_calls):
                        raise ProviderRateLimitPaused(
                            "Provider returned HTTP 429. Stop requests and follow its "
                            "retry/reset guidance. This may also be an exhausted usage quota."
                        ) from exc
                    _NEXT_ALLOWED[self._key] = max(
                        _NEXT_ALLOWED[self._key], self._clock() + delay)
                    retries += 1

    def request(self, request: LLMRequest) -> LLMResponse:
        if len(request.context) <= self.settings.max_context_chars:
            return self._paced_complete(request)
        chunks = split_context(request.context, self.settings.batch_context_chars)
        if len(chunks) > self.settings.budget_max_segments:
            raise LLMCallBudgetExceeded(
                f"Retrieved evidence needs {len(chunks)} calls; budget permits "
                f"{self.settings.budget_max_segments} segments. Reduce the document "
                "selection or top_k, rather than flooding the provider."
            )
        if self.calls + len(chunks) + 1 > self.settings.budget_max_calls:
            raise LLMCallBudgetExceeded(
                "Not enough calls left for map/reduce. Disable ReAct or narrow retrieval."
            )
        partials = []
        for i, chunk in enumerate(chunks, start=1):
            partials.append(self._paced_complete(replace(
                request,
                prompt=f"Question: {request.prompt}\nAnalyse evidence segment {i}/{len(chunks)}; "
                       "return only concise findings with source citations and caveats.",
                context=chunk,
                max_tokens=min(request.max_tokens or self.settings.max_tokens, 180),
            )).text)
        compact = "\n\n".join(f"[Evidence batch {i}] {finding}"
                                for i, finding in enumerate(partials, start=1))
        if len(compact) > self.settings.max_context_chars:
            raise LLMCallBudgetExceeded(
                "Map summaries exceed the reducer context budget. Narrow retrieval."
            )
        result = self._paced_complete(LLMRequest(
            prompt="Consolidate evidence for: " + request.prompt,
            context=compact, instructions=request.instructions,
            max_tokens=request.max_tokens, api_token=request.api_token,
        ))
        trace_event("llm_budget_reduce", model=self.settings.model,
                    evidence_segments=len(chunks))
        return replace(result, batches=len(chunks) + 1)
