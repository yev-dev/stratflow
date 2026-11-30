> **v0.17 notice:** Dashboard navigation defaults changed in v0.17.0. For the current four-page YAML, see [workspace migration](WORKSPACES_0.17.0.md); examples below may describe v0.16 configuration.

# StratFlow 0.16 — Configuration, LangGraph and LLM tool integration

## 1. Source-of-truth configuration

The project intentionally has **two YAML directories**, not multiple duplicated catalogues:

| Location | Purpose | Maintainer |
| --- | --- | --- |
| `config/base.yaml` | Shared runtime configuration, data stores, model profiles, construction and dashboard navigation | Platform engineering |
| `config/dev.yaml`, `data.yaml`, `uat.yaml`, `prod.yaml` | Environment overrides | Platform engineering |
| `config/anomaly_batch_example.yaml` | Sample batch job configuration | Platform engineering |
| `llm_config/agents.yaml` | Agent profiles, tool allowlists, declarative LangGraph workflows, HITL flags | Agent developers |
| `llm_config/prompts.yaml` | Document prompt library and asset-specific construction playbooks | Quant SMEs |
| `llm_config/agent_templates.yaml` | Safe dynamic form templates and variables | Quant SMEs |
| `llm_config/anomaly_instructions.yaml` | Asset-specific anomaly investigation instructions | Quant SMEs |

No editable YAML lives under `src/`. `setup.py` copies both *authoritative* directories into the wheel at build time. After a wheel installation, bundled copies are read automatically. In an editable checkout, modify the root files. Developers may supply a custom application config via `STRATFLOW_CONFIG`; explicit agent catalogue paths are accepted by `AgentCatalogue(path)`.

Use `stratflow_agents --validate-config` to check YAML shape, agent references, and registered tool IDs before deployment.

## 2. Dashboard active-tab control

In `config/base.yaml` or an environment profile:

```yaml
dashboard:
  default_tab: Time-series construction
  enabled_tabs:
    - Time-series construction
    - Agents & workflows
    - Tools and diagnostics
  show_llm_sanity_check: true
  sanity_max_tokens: 80
```

The sidebar **Dashboard tab** radio selection overrides `default_tab` during the current Streamlit session. Only the chosen page is rendered, so inactive workflows do not inadvertently execute. Disabled tabs are absent from navigation; `default_tab` must belong to `enabled_tabs` or configuration validation fails. Use the original list to restore all pages.

The common sidebar **LLM connection / credentials** sets provider, model, API token, provider proxy, client type and model-enabled state **once**. The effective `AppConfig` is passed into the active page. Existing local model controls use those shared values as their defaults and can optionally override a particular workflow. The optional collapsed **LLM sanity check** calls exactly the chosen client with a short bounded request and **empty context**. It neither opens the market-data database nor transmits source observations. It returns errors for missing credentials or unreachable endpoints and stores only telemetry (model, timing, token counts).

## 3. Deterministic LangGraph is mandatory

The `ConstructionGraphEngine` (`src/stratflow/services/construction_graph.py`) executes input screening and *all* source recommendations and state-changing construction actions. The mode is read from the persisted run, not trusted from a UI selection. It uses registered Python nodes, not YAML-executed code. No silent Python-only graph substitute is provided in production: `langgraph` must be installed.

```mermaid
flowchart TD
    Start[Run ID and selected action] --> Load[LangGraph: load persisted stage]
    Load --> Route{Persisted stage + mode}
    Route --> D[Deterministic source / gap advice]
    Route --> L[LiteLLM source / gap advice]
    Route --> R[Trained RL source / gap advice]
    D --> Record[SQLite reasoning and workflow event]
    L --> Record
    R --> Record
    Route --> Gate1[Human source approval]
    Gate1 --> Select[Merge reviewed sources]
    Route --> Candidate[Build numerical repair proposal]
    Candidate --> Gate2[Human final review]
    Gate2 --> Approved[Approved new SQLite series version]
    Record --> Stop[Await explicit human next action]
```

Every invocation reloads the persisted stage from `ConstructionWorkflowService`. `screen_sources`, `attach_proxy`, `approve_sources`, `build_candidate` and `review_final` invoke graph nodes which call the existing trusted service; invalid stage/action combinations are rejected. Graph state contains only run ID, selected *names*, methodology and compact advice. **Never store price arrays, secrets, raw PDF passages or raw chain-of-thought in graph state**. The SQLite construction service stores source series, QA scores, intermediate proposals, provenance, reviewers and final output.

LLM mode uses an injected LiteLLM client from the shared sidebar; it can call bounded, read-only tools and suggest recommendations but cannot approve a vendor or publication. RL mode requires a saved compatible trained policy. The deterministic mode uses deterministic asset-quality scores and configured gap policy without any model request. The execution route and review gates are identical.

## 4. Dependencies and setup

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e ".[dev,notebooks,reporting,market_data,rl]"
python -m streamlit run dashboard/app.py
stratflow_agents --validate-config
stratflow_agents --list-tools
stratflow_construct --help
```

The unpinned core dependencies in `pyproject.toml` include `langgraph`, `langgraph-checkpoint-sqlite`, `litellm`, `streamlit`, `PyYAML`, `Jinja2`, `numpy`, `pandas`, SQLite (Python standard library) and the existing analytics/document/reporting dependencies. The conda environment is named **`start_flow`** and targets Python 3.11. Real LiteLLM/SQLite-checkpointer tests require an environment with those packages installed and the intended credentials/provider available.

## 5. Concrete agent-tool examples

Tool implementations are Python services under `src/stratflow/llm_agents/tools.py`, **never** imported dynamically from YAML. Each agent has an explicit tool allowlist in `llm_config/agents.yaml`. A catalogue validation check rejects unregistered IDs. All tools require validated JSON parameters and return bounded summaries or artifact IDs.

Before using an example that references a series ID, populate the SQLite store from a dataset/constructed series. You can use the Time-Series Construction UI to create a run ID. The examples below use placeholders; they are not claims of existing live records.

### Source anomaly investigation

```bash
stratflow_agents --agent anomaly_detection \
  --prompt "Review missing values and statistical outliers. Summarise evidence without changing prices." \
  --params examples/agent_requests/series_quality.json --llm
```

The `inspect_series_quality` tool returns only count, coverage, min/max and missingness. `detect_anomalies` executes the numerical service and returns its bounded summary; `plot_time_series` creates a local image artifact **without** sending points to LiteLLM.

### Construction run review

Copy and edit `examples/agent_requests/construction_review.json` to contain a real `construction_run_id`:

```bash
stratflow_agents --agent data_quality_governance \
  --prompt "Inspect the saved vendor selection checkpoint, list permissible actions and explain the human gates." \
  --params examples/agent_requests/construction_review.json --llm
```

`inspect_construction_run` returns asset, stage, vendor QA aggregates, approved source names and approved method. `list_construction_actions` enumerates available actions but **cannot execute an approval**. Both are read-only services backed by SQLite.

### Local market data

```bash
stratflow_agents --agent market_data \
  --prompt "Compare stored history coverage for the supplied ticker and describe limitations." \
  --params examples/agent_requests/market_history.json --llm
```

`get_market_history` uses the selected market-data provider, which may have no imported rows. Provider warnings are returned in a compact report. Charts are saved as local artifacts. Do not claim real-time coverage for a local historical feed.

### RL governance

```bash
stratflow_agents --agent model_validation \
  --prompt "Check the configured frozen policy and explain limitations." \
  --params examples/agent_requests/rl_policy_review.json
```

The policy tool reads model metadata only. Real policy-based numerical reconstruction is a separate service action requiring RL to be enabled and a policy file to exist, followed by human approval.

### Deterministic construction from CLI

```bash
stratflow_construct start --mode deterministic --asset EQUITY --asset-class EQUITY \
  --file VendorA=examples/construction/Bloomberg_SIM.csv \
  --file VendorB=examples/construction/Refinitiv_SIM.csv --advise

# Use the run ID returned by the previous command:
stratflow_construct approve-sources RUN_ID --sources VendorA VendorB --actor "Risk SME"
stratflow_construct advise RUN_ID --stage gap_filling
stratflow_construct propose RUN_ID --method forward_fill
stratflow_construct review-final RUN_ID --actor "Risk SME"
```

These commands use LangGraph for recommendations, source approval, numeric reconstruction and final review. The risk SME must review the reports and explicitly authorise both gates. Replace `RUN_ID` with the identifier printed by `start`.

## 6. Validation checklist

- Check selected page, effective model, profile and expected enabled tabs.
- Run `stratflow_agents --validate-config` and `--list-tools`.
- Query the collapsed sanity prompt using a configured provider and confirm a bounded response.
- Execute the deterministic construction path through two human gates; verify output and SQLite events by run ID.
- Verify no raw prices or credentials are in the LiteLLM request context or persisted graph state.
- Test RL policy mismatch and missing-policy behavior.
- Test source data with missing ticks and inspect before/after chart; confirm observed prices are unchanged.
- Run real LangGraph + SQLite checkpoint integration in Python 3.11 for deployment.
