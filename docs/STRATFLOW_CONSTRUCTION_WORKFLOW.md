# StratFlow — LLM-guided Time-Series Construction

**Version:** 0.14.0 · **Python:** 3.11 · **Conda environment:** `start_flow` · **Python import:** `stratflow`

## Purpose

Construct a financial time series from multiple market-data vendors while retaining numerical QA, explicit analyst approval and an audit trail. The **selected LiteLLM provider, model and client mode** are injected into a bounded ReAct LangGraph at both decision-support stages. The numerical detector and imputation methods still calculate actual values. The LLM only receives **compact, derived quality metadata** and **allowed action identifiers**; it cannot write prices or approve its own proposal.

## Stages

1. **Import and screen**: Upload 1–30 `date,value`, `ticker,date,value`, or wide-format CSV files. The loader aligns timestamps without inventing observations. Statistical, ML and vector detectors are always available. RAG anomaly detection is configurable and remains optional.
2. **Source guidance and approval (human gate 1)**: Rank candidate sources by an explicit numerical QA heuristic. The chosen LiteLLM model runs the `source_selection` ReAct workflow, optionally calls read-only `inspect_candidate_quality` or `inspect_available_actions`, then returns a validated JSON recommendation. Persist recommendation, model identity and visited tools in SQLite. **An analyst explicitly approves** one or more sources in priority order. Missing observations are taken from the next available source; vendors are never averaged.
3. **Gap-filling guidance**: The LLM runs the `gap_filling` ReAct stage, inspecting approved method names and known constraints. A human picks an actual method (`forward_fill`, `linear`, `time`, `rolling_median`, `kalman`, `random_forest`, optionally an approved RL policy). Only registered gap-filling implementations produce values. Historical methods requiring future observations must be explicitly permitted for retrospective analysis.
4. **Compare and approve (human gate 2)**: Show original merged source versus proposed reconstruction, missing-before/after counts, filled timestamps, return volatility and maximum moves. Export an Excel workbook; approve or reject. Only approval publishes the candidate to an `approved` SQLite series ID.
5. **Review/audit**: Resume runs from `construction_runs` and related `construction_candidates`, `construction_events` and `construction_lineage` tables. LLM recommendations are stored inside the run state and append-only events; secrets, input price arrays and full model prompts are not logged.

## Architecture

```mermaid
flowchart TD
    UI[Dashboard / stratflow_construct / Jupyter] --> SERVICE[ConstructionWorkflowService]
    SERVICE --> QA[Deterministic QA + anomaly detectors]
    SERVICE --> LLM[ConstructionLLMStageWorkflow]
    LLM --> FACTORY[create_llm_client / LiteLLM]
    FACTORY --> MODEL[Selected Ollama / DeepSeek / GitHub / other model]
    LLM --> TOOLS[Read-only QA & method-catalogue tools]
    SERVICE --> DB[(DBStore / SQLite)]
    QA --> DB
    SERVICE --> HUMAN1{Human gate 1}
    HUMAN1 --> REPAIR[Gap-filling factory]
    REPAIR --> HUMAN2{Human gate 2}
    HUMAN2 --> DB
```

- `src/stratflow/services/construction_llm.py`: model-injected ReAct graph and strict response validation.
- `src/stratflow/services/construction_workflow.py`: persisted run transitions and approval enforcement; `.llm_guidance()` is a pure recommendation operation with a same-stage audit record.
- `dashboard/tabs/time_series_construction.py`: step-by-step screen and AI guidance control.
- `src/stratflow/services/construction_cli.py`: headless command using **the same service**.
- `src/stratflow/clients/factory.py`: `standard`, `batched`, `budgeted` selection via profile settings; no separate SDK bypass.

## Configure

```yaml
# config/base.yaml; profile overrides may disable LLM for production
construction:
  anomaly_enabled: true
  rag_anomaly_enabled: true
  rl_enabled: false
  llm_context_enabled: false  # secure base default; dev.yaml overrides to true
  react_enabled: true
  max_agent_steps: 3
llm:
  provider: ollama
  model: ollama_chat/llama3.2
  default_mode: standard
```

The `dev.yaml` profile enables construction LLM guidance, while the base and production defaults stay off. The dashboard checkbox can enable/disable model guidance explicitly for the current session.

If the `LLM guidance` checkbox is disabled, all numeric steps, approvals and persistence still work. On production profiles, enable LLM guidance only after completing a model/provider approval process. Hosted model credentials must be supplied through the private `~/stratflow/.env` or a masked session override; do not commit them.

A minimal three-vendor synthetic demo is included in `examples/construction/` (Bloomberg_SIM, Refinitiv_SIM and the deliberately poor OpenData_SIM); these are not licensed vendor feeds.

The application-wide provider/model selector is injected as `config.llm` into the construction workflow and resolved via `create_llm_client`. The UI model selector affects both stage recommendations, not only freeform chat. The two `llm_guidance` calls use only summarized values from the persisted run, and **the LLM is not given raw source CSVs or price observations**.

## CLI example

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting]'
stratflow_construct --help

stratflow_construct --llm --provider ollama --model ollama_chat/llama3.2 \
  start --asset EQUITY --file Bloomberg=examples/construction/Bloomberg_SIM.csv \
  --file Reuters=examples/construction/Refinitiv_SIM.csv --advise

stratflow_construct approve-sources RUN_ID --sources Reuters Bloomberg --actor analyst1
stratflow_construct --llm advise RUN_ID --stage gap_filling
stratflow_construct propose RUN_ID --method forward_fill
stratflow_construct review-final RUN_ID --actor analyst2
stratflow_construct status RUN_ID
```

For interactive users, run `python -m streamlit run dashboard/app.py` and select **Time-Series Construction**. Upload several files from `time-series-test-harness` to compare synthetic vendors.

## Python / notebook example

```python
from dataclasses import replace
from stratflow.config import load_app_config
from stratflow.clients import create_llm_client
from stratflow.services.construction_workflow import ConstructionWorkflowService

cfg = load_app_config(profile="dev")
cfg = replace(cfg, llm=replace(cfg.llm, enabled=True),
              construction=replace(cfg.construction, llm_context_enabled=True))
client = create_llm_client(cfg.llm)

with ConstructionWorkflowService(cfg, llm_client=client) as service:
    run_id = service.create_run("EQUITY", {"Bloomberg": bloomberg, "Reuters": reuters})
    advice = service.llm_guidance(run_id, stage="source_selection")
    # Analyst may approve a DIFFERENT source; LLM advice never commits:
    service.approve_sources(run_id, ["Bloomberg", "Reuters"], actor="analyst")
    repair_advice = service.llm_guidance(run_id, stage="gap_filling")
    service.build_candidate(run_id, method="forward_fill")
    comparison = service.compare(run_id)
    approved_id = service.review_final(run_id, approve=True, actor="reviewer")
```

## Governance and limitations

- No calibrated numeric confidence is claimed for LLM's `low`, `medium`, `high` labels.
- The historical QA heuristic is not a trusted source-quality accuracy metric; its anomalies and missing-data rates can be biased. Distinct vendors can share errors.
- Source priority is explicit, with per-timestamp lineage in SQLite; prices are not averaged and raw observations are retained.
- LLM error, unavailable hosted model, timeout, invalid JSON or unauthorised tool selection raises an error. The dashboard keeps the persistent numeric run intact and permits manual progression.
- ReAct tool calls are bounded and allowlisted. Model responses are validated against registered vendors/methods before storage.
- The production approval actor is a free-text identifier; corporate authentication and authorisation are required before use in regulated environments.
- Separate Python 3.11 and live Ollama/LiteLLM/LangGraph integration testing is needed before production use.

## Migration from `fai` / `fin_ai`

The Python distribution and import namespace have changed to `stratflow`, the CLI family to `stratflow*`, and the Conda environment name to **`start_flow`** (as requested). New default local application home is `~/stratflow`. **No existing `~/fin_ai` database is automatically moved or overwritten.** To reuse existing runs, shut down the old app, back up your database and copy it into `~/stratflow/data/` before launching the new application. Preserve your `.env` manually and update environment-variable names from `FIN_AI_*` to `STRATFLOW_*`. The `time-series-test-harness` test-data project remains separate.
