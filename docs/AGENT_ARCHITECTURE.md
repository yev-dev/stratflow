# Version 0.12 — Specialist-agent architecture

## Why an agent library?

The application now defines six agents in `llm_config/agents.yaml`: **Anomaly Detection**, **Gap Filling**, **Market Data**, **Research**, **Document Insights**, and **Reference Comparison**. Each definition declares its **goal**, **description**, **system profile**, **allowlisted tools**, **deterministic default tools**, and **permitted output types**. Additional agents can be registered through the catalogue after their tools have been implemented and registered by trusted Python code.

The catalogue deliberately cannot load arbitrary Python from YAML. Naming a tool does not grant access unless it has been registered in the `AgentToolRegistry`. There is no shell execution, unrestricted SQL, arbitrary file browsing or arbitrary Python evaluation.

## Execution model and state

```mermaid
flowchart LR
    Request[CLI / Dashboard / Python] --> Registry[Validated YAML agent catalogue]
    Registry --> Graph[LangGraph state machine]
    Graph --> Agent1[Specialist agent]
    Agent1 --> Tools[Allowlisted service adapters]
    Tools --> SQLite[(DBStore / SQLite)]
    Agent1 --> Handoff[Bounded evidence summary + artifact IDs]
    Handoff --> Agent2[Next specialist agent]
    Graph --> Checkpoints[(LangGraph SQLite checkpoints)]
    Agent2 --> Publish[Markdown / Word / PDF / HTML / Email draft]
    Publish --> Artifacts[(Reports folder + DB artifact references)]
```

An agent is conceptually **stateless**. It is instantiated for a task, receives only the task, scalar identifiers and at most three short previous-agent summaries, and returns a bounded narrative plus durable artifact handles. The **workflow** is stateful. LangGraph's SQLite `SqliteSaver` stores checkpoints under `~/stratflow/data/llm_agents_checkpoints.sqlite3`, while the normal `DBStore` stores run records, tool events and generated file references in the configured application database.

Graph state contains small JSON-safe parameters and summary text, not raw price arrays, retrieved full documents or model credentials. Raw prices remain in `series_values`; documents remain in the document index. Tools load required values by IDs and return quantitative **summaries** or citation handles, which controls both token consumption and inadvertent leakage. A bounded ReAct loop allows up to 3 named-tool decisions by default. The LLM cannot execute arbitrary tools, overwrite observed values, approve a repair or send email.

**Security and operational notes:** The catalogue's `profile` is a system instruction, not executable policy. Do not put tokens in YAML or the graph parameters; use existing `.env` provider auth and dashboard overrides. LangGraph checkpointing is intended for lightweight single-user SQLite deployments here. For multi-user/high-throughput operations, move the checkpointer to PostgreSQL. Lock down checkpoint file access and enable LangGraph's strict deserialization setting where supported (`LANGGRAPH_STRICT_MSGPACK=true`). When tool failures occur, the run is marked failed and recorded in the audit trail without exposing secrets.

## Agent capability matrix

| Agent ID | Representative tools | Result |
|---|---|---|
| `anomaly_detection` | `inspect_series_quality`, `detect_anomalies`, `plot_time_series` | Anomaly summary, optional chart, downloadable briefing |
| `gap_filling` | `inspect_series_quality`, `propose_gap_fill` | **Unapproved** saved repair candidate ID, QA notes |
| `market_data` | `get_market_latest`, `get_market_history`, `get_market_fundamentals`, `plot_market_history` | Provider-labelled snapshot, PNG chart, report |
| `research` | Market tools, `query_local_rag` | Cited qualitative/quantitative brief |
| `documents_data_insight` | `query_local_rag`, `list_indexed_documents` | Source-cited document answer |
| `compare_documents_reference` | `compare_reference_documents`, `list_indexed_documents` | Reference-versus-main comparison |

The `query_local_rag` tool uses the existing two-stage summary-first retrieval configuration (or configured full scan) rather than embedding every document eagerly. RAG anomaly detection remains optional and is not necessary for statistical and ML anomaly scoring.

## ReAct and deterministic execution

With `llm_enabled: false` (default) the agent executes the catalogue's `default_tools` and constructs an evidence summary. This makes tests and deterministic reporting possible without Ollama or hosted LLM tokens.

With `llm_enabled: true` an agent asks LiteLLM for an **action name only** (`{"action":"registered_tool"}` or `{"action":"final"}`), checks it against its own allowlist, executes the trusted implementation, records the observation and optionally repeats. A final LiteLLM call synthesises bounded evidence. The event log records model/tool choices and measured metadata; it does not store hidden reasoning or full market data.

**Limitation:** LLM synthesis is a convenience over numerical tools, not a substitute for backtesting, source verification or analyst approval. Gaps are only proposed, not applied to the original source, and there is no agent-enabled path that bypasses the two existing human-in-the-loop construction approvals.

## End-to-end examples

Use the CLI to discover agents:

```bash
conda activate start_flow
stratflow_agents --list-agents
stratflow_agents --list-workflows
```

Create `params.json`:

```json
{"series_id":"SP500","anomaly_method":"statistical","gap_method":"forward_fill"}
```

Run the anomaly-to-repair chain without an LLM:

```bash
stratflow_agents --profile dev --workflow quality_then_repair \
  --prompt "Screen and propose a causal gap-fill" --params params.json --format pdf
```

Market research with an LLM:

```bash
stratflow_agents --profile data --workflow market_research \
  --prompt "Analyse AAPL fundamentals and indexed market-risk views" \
  --params market_params.json --llm --format docx
```

The CLI saves a run and its report/PNG file references in SQLite, plus the file contents under `~/stratflow/reports/agents/<run-id>/`. On Streamlit, select **Agents & workflows**, provide a JSON object with data IDs and optional chart tools, then use the generated download buttons. The result can also be used directly in Jupyter:

```python
from stratflow.config import load_app_config
from stratflow.llm_agents import AgentWorkflowService, AgentRequest

with AgentWorkflowService(load_app_config(profile="dev")) as service:
    result = service.run(AgentRequest(
        agent="anomaly_detection", prompt="Review this series",
        parameters={"series_id": "SP500", "anomaly_method": "statistical"},
        llm_enabled=False, output_format="pdf"))
    print(result.answer)
    print(service.get_run(result.run_id)["artifacts"])
```

## Output contracts

Artifacts are registered by ID, `run_id`, `agent_id`, kind, path and metadata. Formats are Markdown, HTML, Word (`.docx`), PDF, and **email draft (`.eml`)**. The system does **not** send email without a separate authorised connector, and does not fabricate graph image filenames. Chart tools generate actual PNG files using Matplotlib; Word/PDF renderers embed them.

The `agent_runs`, `agent_events`, `agent_artifacts` tables enforce SQLite foreign keys with `ON DELETE CASCADE` for events and artifact records. File content remains on disk; deleting a run record does not automatically remove external files (implement retention/cleanup as an explicit, audited policy).

## Extending the catalogue

1. Implement a trusted handler `handler(ctx: ToolContext) -> AgentObservation` that consumes IDs and returns a bounded summary and optional durable artifact IDs.
2. Register it at process startup: `registry.register("new_tool", "What it does", handler)`.
3. Add an agent definition or amend its tool list in `llm_config/agents.yaml`.
4. Create `AgentCatalogue(known_tools=registry.names)` to validate all declared names.
5. Add tests for allowed/denied tools, missing inputs, no-model mode, artifacts and graph checkpoint recovery.

Tool handlers should not forward full financial series, retrieved documents or secrets to language models. Use data IDs, numeric aggregates and source citations. Any future email sending or portfolio/trading write action must be gated by explicit user approval and separate scope-specific services.
