# stratflow — ReAct execution tracing and rotating runtime logs

## Architecture

```
Streamlit / CLI / notebook
  -> capture_trace(workflow)        # one trace_id per request; ContextVar isolated
     -> LangGraph ReAct reason      # an allowlisted tool name OR final
     -> tool invocation             # predetermined, read-only typed tool inputs
     -> tool observation            # bounded tool result presented to LLM
     -> LiteLLMClient.request       # model, elapsed time and token usage
     -> answer, review or error
  -> download trace.jsonl / rotating local trace log
```

ReAct in this project is **an observable action/observation cycle**, not exposure
of private reasoning. The trace captures model/tool boundaries, parsed action
names, and metadata. It does not capture hidden chain of thought. The backend
uses deterministic numerical services and human approval for price changes;
no model narration can modify stored quotes.

## Outputs

By default, `config/base.yaml` enables both loggers in `~/stratflow/logs/`:

- `app.log` — workflow started, completed, or failed (exception type only).
- `llm_trace.jsonl` — one structured JSON event per line; model calls,
  parsed ReAct decisions, tool observations, final response metadata.

Both use Python `RotatingFileHandler`, 2,000,000 bytes per file, five backups.
They are portable across Windows/macOS/Linux; override `STRATFLOW_HOME` to choose
another root. `logs/` is created by `stratflow --init-home` and by dashboard startup.

Example safe event:

```json
{"timestamp":"2026-11-14T13:00:00.000+00:00","trace_id":"...","workflow":"data_insights","event":"react_tool_call","tool":"search_documents","step":1}
```

The event schema only permits known metadata keys, including `model`, `action`,
`tool`, `step`, `prompt_chars`, `context_chars`, `observation_chars`, `source_count`,
`input_tokens`, `output_tokens`, `elapsed_ms`, `status`, and `error_type`.
Unknown/custom fields are dropped. Raw messages, source passages, model output,
API keys, price arrays, file contents and exception text are never logged.
Token usage is zero if the provider omits it; such values should not be treated
as verified billing usage.

## Dashboard

Expand **LLM monitoring / ReAct execution trace** at the bottom of the page.
The selector shows the most recent 20 traces **for that Streamlit user session**;
click **Download selected LLM trace (.jsonl)** to export the chosen run.
The server also rotates all application-level traces into the log directory.

`allow_app_log_download` is deliberately **false** by default because server
logs may contain metadata from other users' runs. For a single-user local
installation, administrators can enable it explicitly in the YAML profile.

## CLI

```bash
stratflow --profile dev --ask 'Summarise the research view' --agent-react \
  --llm-trace-output ~/stratflow/reports/research_trace.jsonl
```

This writes the selected run's JSONL to the requested path and continues to
print the ordinary answer. If the CLI run fails before the trace is written,
the rotating server-side trace log still records its failure status.

## Jupyter / Python

```python
from stratflow.config import load_app_config
from stratflow.monitoring.llm_trace import capture_trace
from stratflow.utils.logging import configure_logging

cfg = load_app_config(profile="dev")
configure_logging(cfg.logging)
with capture_trace("notebook_investigation") as trace:
    # Call any LLMClient, WorkflowProcessor, or ConstructionContextBuilder.
    result = your_processor.run("Summarise quality evidence", use_react=True)

with open("my_trace.jsonl", "w", encoding="utf-8") as file:
    file.write(trace.to_jsonl())
```

No LLM is needed for statistical, ML or other numeric-only construction.
The optional LLM context follows the `construction.llm_context_enabled` flag;
`construction.react_enabled` controls whether the context builder uses the
ReAct loop. Data Insights offers its own ReAct toggle (default on).

## Operational validation

- Test that traces from concurrent ContextVars do not intermingle.
- Test that an invalid model tool request is rejected by the allowlist.
- Test oversized context handling, safe failure telemetry and log rollover.
- Keep log retention and access controls under the organisation's policy.
- Do not assume a trace proves factual correctness; cross-check citations,
  numeric evidence and analyst sign-off in the persisted SQLite audit record.
