# Flexible time-series construction, ReAct agents and shared instruction templates

## Goals and design

`stratflow` supports conventional time-series reconstruction **without calling an LLM**.
Anomaly screening can be disabled or use statistical, ML, or numeric vector detectors;
RAG and proxy RAG can be enabled independently. Trained RL construction policies are
also opt-in. A bounded read-only ReAct investigation can be enabled separately.

| Runtime setting | Default (`config/base.yaml`) | Purpose |
|---|---|---|
| `construction.rl_enabled` | `false` | Permit using a saved RL policy for gap-filler selection |
| `construction.anomaly_enabled` | `true` | Permit anomaly screening after numerical reconstruction |
| `construction.anomaly_method` | `statistical` | Default screening method |
| `construction.rag_anomaly_enabled` | `true` | Permit `rag` or `proxy_rag` features during construction |
| `construction.llm_context_enabled` | `false` | Call LiteLLM for contextual investigation |
| `construction.react_enabled` | `false` | Permit a bounded LangGraph ReAct tool loop |
| `construction.max_agent_steps` | `3` | Limit the number of tool invocations (maximum 8) |
| `construction.multi_series_join` | `outer` | Align imported CSV calendars without filling missing values |

These settings affect **construction only**. The stand-alone Anomaly RAG dashboard and
batch investigation remain distinct functionality. Use `dev.yaml`, `uat.yaml`,
`prod.yaml`, or an explicit YAML override to select profiles. A Streamlit feature
switch only overrides the active session; it does not rewrite the profile file.

```yaml
construction:
  rl_enabled: false
  anomaly_enabled: true
  anomaly_method: ml
  rag_anomaly_enabled: true
  llm_context_enabled: false
  react_enabled: false
  max_agent_steps: 3
  default_agent_template: construction_review
  multi_series_join: outer
agent_templates:
  library_path: llm_config/agent_templates.yaml
  max_rendered_chars: 12000
```

This runs using the ML anomaly detector and the selected numerical filler, with **no
Ollama, text embeddings, or external vector database required at runtime**.
LangGraph remains a package dependency because the existing statistical/ML
anomaly pipeline also uses StateGraph for deterministic orchestration. However,
no **LLM completion**, RAG retrieval, remote inference or vector database is
invoked in the default numeric-only construction path.

## Workflow and trust boundaries

```
Many uploaded CSVs --(calendar alignment)--> target series + optional proxy basket
                                                 |
                                  gap-filling factory OR saved RL policy
                                                 |
                                  constructed candidate series
                                                 |
                    optional statistical / ML / vector / RAG screening
                                                 |
                     optional read-only LLM / ReAct context builder
                                                 |
                        validation + review + auditable outputs
```

Anomaly screening is **advisory**: the detector does not silently alter a series.
The ReAct agent cannot execute arbitrary Python, write to the database, change
RL-policy settings, or overwrite market-data values. Only allowlisted tools may
be called. The numerical pipeline completes independently of the agent.

### ReAct: reasoning, tool selection, observation, answer

`ConstructionContextBuilder` implements a bounded LangGraph graph:

1. **Reason:** LiteLLM returns a small JSON object selecting an action or final text.
2. **Act:** A read-only tool is dispatched by name from the allowlist.
3. **Observe:** The tool result is recorded and fed back to the next reasoning step.
4. **Repeat** up to `max_agent_steps` and finish with an explanation, or mark
   the investigation incomplete. Invalid/unknown actions fail safely.

Built-in tools include `describe_series`, `inspect_data_quality`, and
`compare_benchmarks`; `extra_tools` allows registering additional trusted
read-only functions. Ollama or another LiteLLM provider is invoked only if
`construction.llm_context_enabled=true`.

This design uses a custom LangGraph StateGraph because a LiteLLM `LLMClient`
request/response wrapper was already established in `stratflow`; it avoids
requiring provider-specific native tool calling. The agent uses a
**ReAct-style action/observation loop**, not an unrestricted autonomous agent.
For provider-native tool calling, LangChain's current `create_agent` (built on
LangGraph) can be introduced behind the same service interface later.

## Reusable Jinja agent-template library

The catalogue lives in [`llm_config/agent_templates.yaml`](../llm_config/agent_templates.yaml).
Both the Time-Series Construction and Data Insights tabs call the same
`dashboard/components/agent_template_form.py` renderer and
`stratflow.agents.templates` API. Each template may also declare a `tools` list:
these names become the allowlist for a ReAct agent or the one-pass research
planner. The LLM cannot introduce an unregistered tool by mentioning it in
its response. Template `scope` can be `time_series`,
`data_insights` or `any`.

Example:

```yaml
templates:
  asset_review:
    title: Asset quality investigation
    scope: time_series
    tools: [describe_series, inspect_data_quality]
    prompt: |
      Inspect ${asset} from ${start_date} to ${end_date}.
      Review missing observations and explain any suspicious moves.
    fields:
      asset: {type: asset, label: Target asset}
      start_date: {type: date, label: Start date}
      end_date: {type: date, label: End date}
```

`${asset}` and `{{ asset }}` both work. All variables become input widgets
inside an optional collapsible section. Fields can have types `text`, `date`,
`asset`, `number`, `boolean` or `select` with `options`. Missing field metadata
is inferred from the variable name: e.g. `start_date` renders a date picker,
`asset` renders an asset dropdown when there are loaded assets.

Custom prompts work the same way, e.g.:

```text
Compare ${asset} with ${benchmark} between ${start_date} and ${end_date}.
```

The UI automatically creates four input controls, then renders a plain prompt
containing actual values. Dates must be ISO formatted and in order; empty required
fields are rejected. To avoid template injection or uncontrolled evaluation,
only **simple variable substitution** is accepted. Jinja statements, filters,
attribute access and function expressions are forbidden. The LLM only receives
rendered instructions, not executable template code.

This is an instruction-generation mechanism. Template dates/assets do not
independently execute database queries or change the numerical construction
parameters: such actions require dedicated, validated tools.

### Python API (works without Streamlit)

```python
from stratflow.agents.templates import render_agent_prompt

prompt = render_agent_prompt(
    template="construction_review",
    scope="time_series",
    values={
        "asset": "EQUITY",
        "start_date": "2025-01-01",
        "end_date": "2025-06-30",
    },
)
```

Custom:

```python
render_agent_prompt(
    custom="Compare ${asset} from ${start_date} to ${end_date}",
    values={"asset": "EQUITY", "start_date": "2025-01-01", "end_date": "2025-06-30"},
)
```

## Multiple CSVs and calendar alignment

Load multiple CSVs as separate sources, or one wide table with date/asset columns.
Supported layouts:

- `date,value` (asset inferred from CSV filename)
- `date,ticker,value` (long format, split into one column per ticker)
- `date,open,close` or any wide numeric columns (prefixed with source filename)

Dates must be parseable and duplicate timestamps are rejected. Outer joins
preserve different trading calendars without imputing values. Each asset's
construction is restricted to its own first/last observed dates: it does not
invent prices outside the instrument's lifespan. Within this window, a selected
gap filler handles the actual missing observations. Benchmark data must be
properly aligned for proxy RAG. Use inner joins if exact common calendars are
necessary, but note this may drop observations from original sources.

```python
from pathlib import Path
from stratflow.services.multi_series import read_time_series_files
from stratflow.services import TimeSeriesConstructionService
from stratflow.config import load_app_config

files = [
    (path.name, path.read_bytes())
    for path in Path("examples/multi_series").glob("*.csv")
]
collection = read_time_series_files(files)
config = load_app_config()
results = TimeSeriesConstructionService(config).run_many(
    collection.frame,
    targets=["EQUITY"], proxies=["SP500", "SECTOR"],
    gap_method="forward_fill", anomaly_method="statistical",
)
print(results.results["EQUITY"].metrics)
```

The UI can run construction across **multiple target assets** and export a single
repaired multi-asset CSV. Source data is never modified in place.

## Command line examples

```bash
# Available templates and fields
stratflow --list-agent-templates

# Multi-file construction: statistical detection only (no LLM, RL, RAG)
stratflow --construct-csv examples/multi_series/EQUITY.csv \
  --construct-csv examples/multi_series/SP500.csv \
  --construct-target EQUITY --construct-benchmark SP500 \
  --construct-method forward_fill --construct-anomaly statistical \
  --construct-output ~/stratflow/reports/equity_repaired.csv

# Use the shared template for numeric-only contextual evidence
stratflow --construct-csv examples/multi_series/EQUITY.csv \
  --construct-target EQUITY --construct-anomaly ml \
  --construct-template construction_review

# Explicitly enable LiteLLM/Ollama with ReAct investigation
stratflow --construct-csv examples/multi_series/EQUITY.csv \
  --construct-target EQUITY --construct-anomaly statistical \
  --construct-template construction_review \
  --construct-enable-llm --construct-react --provider ollama \
  --llm-model ollama_chat/llama3.2

# Explicit optional RAG (requires historical reference data and LangGraph)
stratflow --construct-csv examples/multi_series/EQUITY.csv \
  --construct-anomaly rag --construct-enable-rag
```

The CLI returns a JSON summary and writes a CSV. `--construct-values` can supply
extra custom template parameters as a JSON object. The `asset`, `start_date` and
`end_date` variables are automatically populated from each asset and file range
unless explicitly overridden.

## Validation and production considerations

- Do not let a prompt override numeric thresholds, selection of approved actions,
  asset permissions, or look-ahead restrictions.
- ReAct tool calls are bounded, read-only and fully observable.
- A trained RL policy may require the same anomaly-feature schema used during
  training. Changing from RAG to statistical inference **may require a separate
  policy or retraining**; do not merely drop a feature and assume compatibility.
- Never interpret a lack of relevant news as proof that a price is bad.
- Evaluate on point-in-time data using chronological splits, supervised
  reconstruction metrics, anomaly preservation and risk-impact checks.
- Report failures, unsupported file schemas, unaligned benchmarks and missing
  model services instead of fabricating data.
- Jinja template substitutions insert user text into prompts. Continue treating
  source and user-provided content as untrusted in the LLM workflow.

## Data Insights ReAct agent

Data Insights uses the same reusable prompt form and its permitted-tool metadata.
Select **Use ReAct multi-step tool investigation** to enable a bounded LangGraph
loop that gathers document passages or market-data evidence one tool at a time,
then generates a grounded answer. Evidence retrieved in earlier steps appears
as observations at the next decision. The tool selection logic is constrained
by the selected template, the document-type/ID filters and optional reference
selection. The old one-pass planner is still accessible by switching ReAct off.

The ReAct action loop uses the existing `WorkflowProcessor`, LiteLLM client,
market-data provider factory, document index and answer-report exporter.
It never permits unrestricted code execution or arbitrary write operations.

The CLI also supports the shared Data Insights prompts:

```bash
stratflow --ask "" --processor data_insights --agent-template research_comparison \
  --agent-values '{"asset":"FX volatility","start_date":"2025-01-01","end_date":"2025-06-30"}' \
  --agent-react
```

An Ollama or other configured LiteLLM model must be available when this
workflow is run. Document indexing requires an embedding model to have been
configured and indexed documents matching that model. CLI input values are
portable JSON; on Windows shells, quote/escape them according to your shell.
