# v0.13 — Hybrid specialist agents, LangGraph approvals and feedback

## Goals

1. Reuse the existing anomaly, gap-fill, market-data, RAG, and RL services.
2. Keep agent definitions declarative while ensuring YAML cannot run arbitrary code.
3. Distinguish **deterministic workflows** (fixed steps) from **agentic workflows**
   (LiteLLM chooses from an allowlisted set of agents).
4. Pause after selected agents for explicit, authenticated-in-production approval.
5. Verify recorded outcomes, log the result, and collect human feedback for
   offline model-quality improvement. Never replay a data-writing tool automatically.
6. Pass only compact summaries and durable artifact IDs between agents;
   raw market series remain in `DBStore`, documents stay in their indexing database.

## Components

```mermaid
flowchart TD
    UI[Streamlit / stratflow_agents CLI / Jupyter] --> Catalogue[YAML agent and workflow catalogue]
    Catalogue --> Factory[AgentFactory: trusted Python implementations]
    Factory --> Mode{Execution mode}
    Mode -->|deterministic| Fixed[Fixed approved agents]
    Mode -->|agentic| Planner[LiteLLM allowlisted planner]
    Planner --> Graph[LangGraph execution]
    Fixed --> Graph
    Graph --> Tools[ReAct tool registry and typed service adapters]
    Tools --> Store[(DBStore: prices, proposals, metadata)]
    Graph --> Approval{Gate configured?}
    Approval -->|Yes| Interrupt[LangGraph interrupt / pending SQLite gate]
    Interrupt --> Human[Named human reviewer]
    Human -->|Approve| Graph
    Human -->|Reject| Audit[Rejected + audit]
    Approval -->|No| Verify[Verification node]
    Graph --> Verify
    Verify --> Result[Verified Word / PDF / Markdown / email draft]
    Verify --> DB[(SQLite verification + feedback)]
    Result --> Reviewer[Analyst outcome feedback]
    Reviewer --> DB
    DB --> Offline[Offline evaluation and training, not automatic deployment]
```

## What is an agent?

Each agent is a **stateless execution strategy**. The `AgentDefinition` has a
stable identifier, goal, system profile, `implementation` (registered ID),
`tools`, `default_tools`, outputs and `human_in_loop` eligibility. The factory
resolves only `tool_react` and `rl_policy`. Extensions require adding trusted
Python code to the factory/registry before updating YAML.

`ToolReActAgent`: uses deterministic default tools when LLM is off; when on,
LiteLLM selects from a strict allowlist in a bounded ReAct loop. ReAct traces
contain tool choices and observations, not hidden reasoning.

`RLPolicyAgent`: runs approved read-only data inspection and a **frozen saved
LinUCB policy** through a trusted Python tool, returning a separate unapproved
candidate. RL agent actions are not model-free generated prices. The optional
RAG anomaly features must also be enabled by environment configuration;
otherwise traditional statistical or ML features work independently.

## YAML example

```yaml
agents:
  rl_gap_filling:
    name: RL Gap Filling Agent
    goal: Choose a causal, validated filling action for each missing interval
    implementation: rl_policy
    human_in_loop:
      eligible: true
      default_required: true
    tools: [inspect_series_quality, inspect_rl_policy, propose_rl_gap_fill]
    default_tools: [inspect_rl_policy, propose_rl_gap_fill]
    outputs: [markdown, docx, pdf, html, email_draft]

workflows:
  rl_gap_review:
    mode: deterministic
    goal: Review stored prices, propose an RL repair, and obtain signoff
    instructions: |
      Inspect the series and apply the saved causal RL policy.
      Pause for human approval after proposing the repair.
      Verify outcome and never overwrite the source values.
    steps: [data_quality_governance, rl_gap_filling]
    approval_after: [rl_gap_filling]
```

For `mode: agentic`, replace `steps` with `candidates`, set `max_agents`,
`goal`, `instructions` and optionally `llm_verify: true`. The planner returns
`{"agents":["...", "..."]}`. The server rejects unknown, duplicate, excessively long, or
incorrectly ordered plans. `required_predecessors` in YAML can require, for
example, Data Quality Governance before a Gap Filling proposal. The planner
does not have permission to bypass these constraints. `agentic` requires an enabled LiteLLM connection.

### Registered agents

| Agent | Role | Tools / capabilities |
|---|---|---|
| `anomaly_detection` | Statistical/ML/RAG-if-enabled screening | quality, anomalies, charts |
| `gap_filling` | Create conventional causal or retrospective candidate | quality, proposal |
| `rl_time_series_construction` | Frozen RL construction proposal | policy metadata, causal RL proposal |
| `rl_gap_filling` | Frozen RL method selector for gaps | policy metadata, causal RL proposal |
| `market_data` | Provider-labelled prices and fundamentals | market tools, charts |
| `research` | Cited synthesis of quantitative and RAG evidence | market, RAG, charts |
| `documents_data_insight` | Summary-first two-stage document retrieval | list, document RAG |
| `compare_documents_reference` | Compare reference with main corpus | reference comparison |
| `data_quality_governance` | Coverage, anomaly review, data-quality gating | quality, anomaly |
| `proxy_analysis` | Retrieve market benchmark evidence | market history, charts |
| `model_validation` | Inspect saved RL policy contract | policy inspection |

Candidate **future agents**: `corporate_actions_validation` for split/dividend
checks; `market_news_events` for timestamped earnings and macro announcements;
`data_drift_monitor` for regime shift and benchmark relationship drift;
`source_reconciliation` for vendor-level quote disagreement; and
`report_publisher` for governed publication. These are proposals, not active
agents—each needs trusted tools and independent tests before registration.

## State and persistence

Graph state is bounded: `run_id`, prompt hash/short prompt, JSON scalar data
IDs, `agent_sequence`, `position`, up to three short handoff summaries, and
artifact IDs. No raw price arrays, document bodies, keys or email secrets should
enter state. The original series remain in the `DBStore` tables; large report
files stay under `~/stratflow/reports/agents/<run-id>/`.

The standard `DBStore` implementation uses SQLite. The LangGraph checkpointer
uses a **different SQLite file** (`~/stratflow/data/llm_agents_checkpoints.sqlite3`)
indexed by `thread_id = run_id`. The database abstraction exposes operations for
approvals, verifications and human feedback. They are kept in separate tables:

```text
agent_runs(run_id PK, workflow, status, request_json, summary, ...)
agent_events(event_id PK, run_id FK ON DELETE CASCADE, ...)
agent_artifacts(artifact_id PK, run_id FK ON DELETE CASCADE, ...)
agent_approvals(gate_id PK, run_id FK CASCADE, agent_id, status, actor, ...)
agent_verifications(verification_id PK, run_id FK CASCADE, status, findings_json, ...)
agent_feedback(feedback_id PK, run_id FK CASCADE, actor, decision, comment, ...)
```

### Human review lifecycle

A workflow containing `approval_after` first executes the proposal agent,
then requests a gate. The approval node writes an idempotent `pending` record
and calls `langgraph.types.interrupt()`. The caller receives
`AgentResult.status == 'awaiting_approval'` and `pending_approval` metadata.
Any process using the **same DB path, catalogue and checkpoint path** can resume
with `service.resume(run_id, actor=..., decision='approved'|'rejected')`.
An approval continues the next graph node; rejection terminates without
publishing. Approvals cannot be revised in place and must have a named actor.

**Production limitation:** The prototype trusts a user-supplied reviewer name.
Deploy an SSO/IAM identity provider, RBAC and approval attestation before
exposing this beyond a trusted single-user environment. SQLite checkpoint
storage is intended for low-concurrency usage; consider PostgreSQL for scale.
A transaction in the business DB is not automatically atomic with a separate
LangGraph checkpoint transaction: retry/resume recovery must be operationally
managed. Use versioned/idempotent tool implementations.

### Independent verification and feedback loop

After the last agent, the verification node checks successful tool observations,
file existence, bounded handoffs and configured approvals. For agentic workflows,
an optional LLM advisory reviewer may report that further investigation is
needed, using only bounded summaries. It **cannot override deterministic
failures** or approve any repair. Records are saved with findings and status:
`passed`, `warning`, `failed`, or `rejected`. A failed operational check, or an advisory request for further
human review, results in `needs_review`, not an apparently successful PDF. Financial accuracy,
backtesting, risk impact and source authenticity require additional domain
validators before auto-publishing in production.

A named analyst can append feedback `accepted`, `needs_revision`, or `rejected`;
this is stored in `agent_feedback`. A correction creates a **new run**, and the
outcome can later form a training dataset for imitation learning or RL offline.
There is no automatic self-training, self-approval or silent repeat of a
write-producing tool.

## Examples

```bash
stratflow_agents --list-agents
stratflow_agents --list-workflows
# Time series analysis without a model:
stratflow_agents --workflow time_series_construction_deterministic \
  --prompt 'Review this stored equity series' --params params.json
# RL gap proposal and human gate:
stratflow_agents --workflow rl_gap_review --params params.json \
  --prompt 'Propose a safe gap repair'
stratflow_agents --show-run RUN_ID
stratflow_agents --resume RUN_ID --actor 'Analyst A' --decision approved \
  --reason 'Source and repair method checked'
stratflow_agents --feedback-run RUN_ID --actor 'Analyst A' \
  --feedback needs_revision --reason 'Recalibrate proxy drift threshold'
# Agentic document routing (requires configured LiteLLM):
stratflow_agents --workflow data_insights_agentic --llm \
  --prompt 'Compare market-risk views with research notes'
```

Python/Jupyter uses the same service:

```python
from stratflow.config import load_app_config
from stratflow.llm_agents import AgentWorkflowService, AgentRequest

with AgentWorkflowService(load_app_config(profile='dev')) as service:
    result = service.run(AgentRequest(
        workflow='quality_repair_review',
        prompt='Evaluate equity series and propose a repair',
        parameters={'series_id': 'EQUITY', 'gap_method': 'forward_fill'},
        llm_enabled=False))
    if result.status == 'awaiting_approval':
        print(result.pending_approval)
        # After actual independent review:
        result = service.resume(result.run_id, actor='Analyst A',
                                decision='approved', reason='Reviewed source ticks')
    print(service.get_run(result.run_id)['verifications'])
```

The original separate two-gate **vendor selection / final constructed series
publication** workflow remains in place. Agent approval is a proposal-level
review and must not be confused with publishing a price into production.

## Testing and limits

`pytest tests/test_llm_agent_hitl_verification.py tests/test_llm_agents.py` covers
YAML constraints, agent factory IDs, policy safety, DB FK cleanup, approvals,
independent verification and simulated tool execution. The real LangGraph
pause/resume and live LiteLLM connection tests require a configured Python 3.11
environment with LangGraph installed; those tests must run before production.

Do not treat LLM explanations or agent self-evaluations as independent market
validation. Raw financial source values must be reviewed under the original
business-approved data-quality gates.
