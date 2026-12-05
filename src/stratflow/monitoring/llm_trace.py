"""Request-scoped, privacy-conscious LLM / ReAct execution traces.

The trace records *observable* model calls and agent actions, not internal chain
of thought. It never stores prompt text, retrieved passages, raw time series,
credentials, or complete model responses. ContextVars isolate concurrent runs.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import logging
import os
import re
from typing import Callable, Iterator
from uuid import uuid4

_SAFE_STRING = re.compile(r"^[A-Za-z0-9_.:/ -]{1,150}$")
_TEXT_KEYS = {
    "model", "provider", "action", "tool", "status", "error_type", "mode",
    "stage", "parse_status", "validation_status", "response_format", "transport",
    "confidence",
}
_NUMERIC_KEYS = {
    "reasoning_tokens", "step", "elapsed_ms", "prompt_chars", "context_chars", "instructions_chars",
    "response_chars", "observation_chars", "input_tokens", "output_tokens",
    "source_count", "market_rows", "series_points", "related_points", "tool_count",
}
_BOOL_KEYS = {"model_used"}


def _safe_metadata(metadata: dict) -> dict:
    """Allowlist telemetry fields instead of attempting to redact arbitrary data."""
    clean = {}
    for key, value in metadata.items():
        if key in _TEXT_KEYS and isinstance(value, str):
            clean[key] = value if _SAFE_STRING.fullmatch(value) else "[redacted]"
        elif key in _NUMERIC_KEYS and isinstance(value, (int, float)) and not isinstance(value, bool):
            clean[key] = round(value, 3) if isinstance(value, float) else value
        elif key in _BOOL_KEYS and isinstance(value, bool):
            clean[key] = value
    return clean


@dataclass
class TraceRecorder:
    workflow: str
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    events: list[dict] = field(default_factory=list)

    listener: Callable[[dict], None] | None = field(default=None, repr=False)

    def record(self, event: str, **metadata) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", event):
            raise ValueError("Trace event must have a safe identifier")
        row = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "trace_id": self.trace_id,
            "workflow": self.workflow,
            "event": event,
            **_safe_metadata(metadata),
        }
        self.events.append(row)
        if self.listener:
            self.listener(row)
        serialized = json.dumps(row, ensure_ascii=False)
        trace_logger = logging.getLogger("stratflow.trace")
        trace_logger.info(serialized)
        for handler in trace_logger.handlers:
            handler.flush()

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in self.events) + "\n"


_active_trace: ContextVar[TraceRecorder | None] = ContextVar("stratflow_trace", default=None)


def current_trace() -> TraceRecorder | None:
    return _active_trace.get()


def trace_event(event: str, **metadata) -> None:
    recorder = current_trace()
    if recorder is not None:
        recorder.record(event, **metadata)


@contextmanager
def capture_trace(workflow: str, *, listener=None) -> Iterator[TraceRecorder]:
    """Capture one run for UI, CLI or Jupyter; nested calls share this recorder."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", workflow):
        raise ValueError("Workflow must have a safe identifier")
    recorder = TraceRecorder(workflow, listener=listener)
    token = _active_trace.set(recorder)
    recorder.record("workflow_started")
    logging.getLogger("stratflow.app").info(
        "LLM workflow started workflow=%s trace_id=%s", workflow, recorder.trace_id)
    if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
        print(f"STRATFLOW_TRACE workflow_started workflow={workflow} trace_id={recorder.trace_id}", flush=True)
    try:
        yield recorder
    except BaseException as exc:
        recorder.record("workflow_failed", error_type=type(exc).__name__)
        logging.getLogger("stratflow.app").warning(
            "LLM workflow failed workflow=%s trace_id=%s error_type=%s",
            workflow, recorder.trace_id, type(exc).__name__)
        if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
            print(f"STRATFLOW_TRACE workflow_failed workflow={workflow} trace_id={recorder.trace_id} error_type={type(exc).__name__}", flush=True)
        raise
    else:
        recorder.record("workflow_finished", status="success")
        logging.getLogger("stratflow.app").info(
            "LLM workflow finished workflow=%s trace_id=%s", workflow, recorder.trace_id)
        if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
            print(f"STRATFLOW_TRACE workflow_finished workflow={workflow} trace_id={recorder.trace_id} status=success", flush=True)
    finally:
        _active_trace.reset(token)
