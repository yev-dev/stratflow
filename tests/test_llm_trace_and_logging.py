"""Telemetry contract: useful ReAct traces, rotation, and no raw data leakage."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from stratflow.clients.llm import LLMClient, LLMRequest
from stratflow.config import LLMSettings, LoggingSettings
from stratflow.monitoring.llm_trace import capture_trace, current_trace, trace_event
from stratflow.utils.logging import configure_logging


def _fake_completion(**params):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"final"}'))],
        usage={"prompt_tokens": 23, "completion_tokens": 7},
    )


def test_capture_model_and_react_tool_without_contents(tmp_path):
    configure_logging(LoggingSettings(directory=str(tmp_path / "logs")))
    secret = "PRIVATE-PRICE-1042-KEY-SECRET"
    client = LLMClient(LLMSettings(), completion_fn=_fake_completion)
    with capture_trace("data_insights") as trace:
        assert current_trace() is trace
        trace_event("react_decision", action="inspect_data_quality", step=1)
        trace_event("react_tool_call", tool="inspect_data_quality")
        trace_event("react_observation", tool="inspect_data_quality",
                    observation_chars=100, raw_value=secret)
        response = client.request(LLMRequest(prompt="Please analyse " + secret,
                                             context="Untrusted " + secret))
        assert response.text
    assert current_trace() is None
    payload = trace.to_jsonl()
    assert secret not in payload
    assert "raw_value" not in payload
    rows = [json.loads(row) for row in payload.splitlines()]
    assert rows[0]["event"] == "workflow_started"
    assert rows[-1]["event"] == "workflow_finished"
    assert [r["event"] for r in rows].count("llm_request") == 1
    assert [r["event"] for r in rows].count("llm_response") == 1
    assert any(r.get("output_tokens") == 7 for r in rows)
    assert any(r.get("action") == "inspect_data_quality" for r in rows)
    file_data = (tmp_path / "logs" / "llm_trace.jsonl").read_text(encoding="utf-8")
    assert secret not in file_data
    assert trace.trace_id in file_data
    assert (tmp_path / "logs" / "app.log").is_file()


def test_trace_isolated_and_errors_logged_as_types(tmp_path):
    configure_logging(LoggingSettings(directory=str(tmp_path / "logs")))
    with pytest.raises(RuntimeError, match="SENSITIVE"):
        with capture_trace("time_series_construction") as trace:
            trace_event("react_decision", action="final")
            raise RuntimeError("SENSITIVE INTERNAL ERROR")
    assert trace.events[-1]["event"] == "workflow_failed"
    assert trace.events[-1]["error_type"] == "RuntimeError"
    assert "SENSITIVE" not in trace.to_jsonl()
    assert "SENSITIVE" not in (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")


def test_rotating_trace_log_and_idempotent_setup(tmp_path):
    settings = LoggingSettings(directory=str(tmp_path / "logs"), max_bytes=1024,
                               backup_count=2)
    configure_logging(settings)
    configure_logging(settings)
    with capture_trace("test_tracing"):
        for i in range(100):
            trace_event("llm_request", model="ollama_chat/llama3.2", step=i,
                        context_chars=99)
    assert (tmp_path / "logs" / "llm_trace.jsonl").is_file()
    assert (tmp_path / "logs" / "llm_trace.jsonl.1").is_file()
    assert (tmp_path / "logs" / "llm_trace.jsonl").stat().st_size <= 1024


def test_oversized_context_is_recorded_without_payload():
    client = LLMClient(LLMSettings(max_context_chars=100, batch_context_chars=100), completion_fn=_fake_completion)
    with capture_trace("oversize") as trace:
        with pytest.raises(ValueError, match="Context exceeds"):
            client.request(LLMRequest(prompt="question", context="x" * 110))
    assert any(row.get("error_type") == "ContextLimitError" for row in trace.events)
    assert "x" * 50 not in trace.to_jsonl()


def test_disabled_logging_does_not_create_directory(tmp_path):
    folder = tmp_path / "off"
    configure_logging(LoggingSettings(directory=str(folder), enabled=False))
    assert not folder.exists()


def test_concurrent_request_traces_do_not_mix():
    from concurrent.futures import ThreadPoolExecutor

    def worker(name):
        with capture_trace(name) as recorder:
            trace_event("react_decision", action="final", step=1)
        return recorder

    with ThreadPoolExecutor(max_workers=2) as executor:
        traces = list(executor.map(worker, ("workflow_a", "workflow_b")))
    assert traces[0].trace_id != traces[1].trace_id
    assert all(row["workflow"] == "workflow_a" for row in traces[0].events)
    assert all(row["workflow"] == "workflow_b" for row in traces[1].events)
