# StratFlow v0.15 — Three-mode Time-Series Construction

## Purpose and contracts

The **same** SQLite-backed `ConstructionWorkflowService` and `DBStore` handle data quality, vendor priority, gap filling, approvals and artifacts in all three execution modes. The UI and CLI never run numerical algorithms directly. This is also the engine consumed by Jupyter/Python callers.

| Mode | Source proposal | Repair proposal | Needs model inference? |
| --- | --- | --- | --- |
| **deterministic** | Fixed quality ranking with asset-weighted metrics and playbook goal | Approved method from playbook, reviewer may override | No |
| **llm** | Selected LiteLLM model runs read-only ReAct investigation against aggregate QA and returns a bounded recommendation | ReAct recommendation from permitted methods, based on compact gap statistics | Yes, selected model |
| **rl** | Fixed deterministic source screening (current saved RL policy has **no source-selector training**) | Pretrained LinUCB policy's causal gap recommendations, reviewer may override or select `rl` for per-gap inference | Trained RL checkpoint, **not** an LLM |

No mode can approve sources, select a repair without human review, overwrite original observations, or self-publish. A deliberate fallback is **not** silently substituted when the requested model or policy is unavailable: the corresponding advisor reports an error and numerical workflow state is preserved.

### Persisted state machine

```mermaid
flowchart TD
  A[Import 1-30 CSV vendor candidates] --> B[Screen quality and anomalous returns]
  B --> C[Agent recommends source ranking]
  C --> D{Human approval gate 1}
  D -->|Approved priority| E[Merge approved sources by first-valid fallback]
  D -->|Not approved| C
  E --> F[Agent recommends allowed gap method]
  F --> G[Reviewer selects gap method and optional proxy]
  G --> H[Save distinct unapproved reconstructed candidate]
  H --> I{Human approval gate 2}
  I -->|Rejected| G
  I -->|Approved| J[Persist approved time series, provenance and audit]
```

The run state in `construction_runs.state_json` stores only compact IDs, options, and safe advice; original arrays live in `series_values`. The append-only `construction_events` table captures stages, actors, decisions and review justifications; `construction_lineage` captures which approved vendor supplied a timestamp; `construction_reasoning` stores *observable* structured agent recommendations and rationale. It **does not** record the model's hidden chain-of-thought. No raw arrays, vendor CSV bodies, credentials or large reference passages go into LiteLLM requests or trace files.

The optional LangGraph `ConstructionOrchestrator.build_stage_graph()` routes a compact state `{run_id, stage, mode, asset}` and reads durable state from SQLite. When LangGraph is unavailable, the same explicit service calls still work; this doesn't imply a successful live LangGraph test.

## Prescriptive playbooks

`llm_config/prompts.yaml` now contains a `construction` section for equity, FX spot, credit, bonds and full pipelines. Each item declares:

- `agent` from the registered `llm_config/agents.yaml` library
- a safe template supporting `${asset}` or `{{ asset }}` (and date/benchmark variables)
- dynamic UI field types (`asset`, `date`, `text`, `select`, `boolean`, `number`)
- an executable `policy` with `selection_goal`, `source_count`, `anomaly_method`, `gap_method`, and `require_proxy`.

**Important:** Execution policy is validated YAML and explicit operator choices, not extracted by an untrusted LLM from arbitrary text. For a custom prompt, the same dynamic Jinja variable form is available and operators separately select numerical objectives and detectors. In LLM mode, rendered text is additional *advisory* guidance, not permission to bypass gates.

Examples:

- `equity_quality`: prefer fewer gaps;
- `equity_stability`: favour low anomaly/stale quote indicators;
- `equity_proxy`: ask for a benchmark and proxy-aware reconstruction;
- `select_two_best`: recommend two sources and let the reviewer adjust priority;
- `multi_source_pipeline`: screen, approve priority, then recommend filling.

The **asset quality weights** in `config/base.yaml` are overrideable per environment. They combine fraction missing, fraction unchanged returns (staleness proxy) and flagged anomaly rate. This is a heuristic ranking, **not** a ground-truth accuracy estimate. Detectors can be statistical, ML, numeric vector or optionally RAG; RAG requires explicit enablement.

## ProxyBase extension point

`stratflow.gap_filling.proxies.ProxyBase` is a subclass of `GapFiller` with strict original-tick preservation and timestamp-safe proxy handling. Call `register_proxy_filler('proxy_my_method', MyProxyFiller)` from trusted application code to register an in-house implementation. **Do not** load Python class names from YAML.

- `proxy_direct`: replace missing values with aligned **same instrument / same units** proxy quotes (e.g., alternative price vendor).
- `proxy_scaled`: at each gap, use last available observed target/proxy pair as a rebasing anchor; project with contemporaneous proxy returns. This uses only the prior target anchor and current proxy level. It is not a claim of statistical cointegration and can suffer proxy-basis drift.

A proxy must be **explicitly uploaded or selected and persisted** with `attach_proxy()` before either method is available. Gaps without proxy coverage remain unresolved and cannot pass approval unless repaired with a different method. No row-number alignment, hidden interpolation, target observation changes or automatic adjustment for splits/coupon effects occurs.

## Python/Jupyter usage

```python
from stratflow.config import load_app_config
from stratflow.services.construction_orchestrator import ConstructionOrchestrator

cfg = load_app_config(profile='dev')
with ConstructionOrchestrator(cfg) as worker:
    run_id = worker.start(
        'EQUITY', {'BLOOMBERG_SIM': equity_vendor_1, 'REUTERS_SIM': equity_vendor_2},
        asset_class='EQUITY', mode='deterministic',
        prompt_id='select_two_best', prompt_values={'asset': 'EQUITY'},
    )
    print(worker.advise(run_id, 'source_selection'))
    worker.service.approve_sources(run_id, ['BLOOMBERG_SIM', 'REUTERS_SIM'], actor='SME')
    print(worker.advise(run_id, 'gap_filling'))
    worker.service.build_candidate(run_id, method='forward_fill')
    comparison = worker.service.compare(run_id)
    # after reviewing before/after results:
    output_id = worker.service.review_final(run_id, approve=True, actor='SME')
```

## CLI

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting,market_data]'
stratflow_construct list-prompts
stratflow_construct start --help
stratflow_construct start --asset EQUITY --mode deterministic \
  --prompt-id select_two_best --params-json '{"asset":"EQUITY"}' \
  --file BLOOMBERG_SIM=examples/multi_series/EQUITY.csv
stratflow_construct advise RUN_ID --stage source_selection
stratflow_construct approve-sources RUN_ID --sources BLOOMBERG_SIM --actor SME
stratflow_construct attach-proxy RUN_ID --file my_proxy.csv --name INDEX --actor SME
stratflow_construct propose RUN_ID --method proxy_scaled
stratflow_construct review-final RUN_ID --actor SME
stratflow_construct status RUN_ID
```

For LLM mode, select `--mode llm` with a configured LiteLLM model and credentials (`--provider`, `--model`, `--client`), and use `--advise` or the `advise` command. For RL, configure `construction.rl_enabled: true` and provide a *trained/approved* `rl.policy_path` in your environment. No online training happens inside the construction workflow.

## Dashboard experience

The **Time-Series Construction** tab shows an active stage, available actions and review gates. On the first step choose `deterministic`, `llm` or `rl`, asset class, an agent from the shared YAML catalogue, a prescriptive/custom Jinja prompt, then import one or more CSV files. Only the next relevant step is actionable. Preview all candidate quality metrics and outlier scores, export Excel, choose vendor priority, attach an optional proxy, select a method, compare original/repaired charts, and approve or reject.

**Historical workflows** are searchable by date/asset/run ID. The bottom monitoring expander has tabs for workflow events, recorded model/agent decisions and authorised log downloads. Session-scoped model traces are also available in the existing dashboard-wide trace panel.

## Validation, guardrails and limitations

- The demo library intentionally does not assert that a statistical method or RL policy is superior. Evaluate out-of-time, by asset and regime, with known data-quality labels, risk sensitivities, gaps and real vendor disagreement.
- The model must not invent prices; numeric estimators and source lineage are authoritative. Review potential corporate actions, holidays, asset/unit mismatches and vendor timestamps separately.
- Retrospective interpolation uses future values: do not use for real-time inference or backtests without an explicit look-ahead allowance.
- Existing `construction_events` and new `construction_reasoning` are SQL audit records; they are not a substitute for corporate identity or electronic approvals.
- A live LiteLLM call and LangGraph pause/resume require a fully installed Python 3.11 environment. The offline tests use model stubs.
