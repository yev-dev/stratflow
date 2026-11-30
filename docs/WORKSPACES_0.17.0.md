# StratFlow 0.17 — Consolidated Quantitative Workspaces

## Navigation

The dashboard now defaults to four main workspaces. Set their visibility and
starting page in **`config/base.yaml`** (overridable by environment profiles):

```yaml
dashboard:
  default_tab: Time-Series Construction
  enabled_tabs:
    - Time-Series Construction
    - Research & Experimentation
    - Model Evaluation
    - Anomaly Detection
  show_llm_sanity_check: true
```

Optional expert workspaces are still supported but not enabled by default:
`Data Insights`, `Agents & workflows`, `Tools and diagnostics`. Add the exact
name to `enabled_tabs` to make it available. This avoids showing separate tabs
for the same numerical task while preserving the document-RAG, agent-runner and
diagnostic capabilities.

## Responsibilities and boundaries

| Workspace | Purpose | Mutates approved market data? | Core service |
| --- | --- | --- | --- |
| Time-Series Construction | Vendor alignment, anomaly screening, ranked sources, controlled reconstruction, two human gates, SQLite publication/history | **Only after final human approval** | `ConstructionOrchestrator`, `ConstructionWorkflowService`, `ConstructionGraphEngine` |
| Research & Experimentation | Synthetic/uploaded series, common-mask gap method comparisons, detector flag-rate comparisons, explicit financial resampling | **No** | `ResearchService` |
| Model Evaluation | Held-out reconstruction MAE/RMSE/coverage, labelled anomaly precision/recall/F1, PSI/KS/missing-rate drift | **No** | `ModelEvaluationService` |
| Anomaly Detection | One detector interface for statistical/ML/vector/RAG/proxy-RAG with optional selected-LiteLLM explanations | **No** | `ResearchService.detect` → `create_anomaly_service` |

**Separation of concerns:** `dashboard/tabs/*.py` own layout and user
interactions only. `src/stratflow/services/research.py` owns validation, data
loading, masked comparisons, metric calculations, resampling and shared detector
routing. The existing gap-filling and anomaly factories contain the numerical
methods. The governed construction graph retains its own persisted source
selection and two human approvals. No user-facing research page can accidentally
call `approve_final` or publish an unapproved candidate.

## Research & Experimentation

1. Choose an asset-appropriate synthetic case or upload `date,value` CSV.
2. Select one or more gap-filling methods and a reproducible random seed.
3. Withhold the same subset of originally observed timestamps across methods.
4. Compare coverage, MAE, RMSE, causal/retrospective status, errors and candidate
   plots. An error from one method does **not** imply that another failed.
5. Optionally compare detector *flag rates*. Without independently reviewed
   labels these are descriptive, **not** precision/F1 claims.
6. Resample using an **explicit** aggregation rule:
   - `last`: spot, equity and bond price levels (period-end price)
   - `mean`: yields or rates when an average is intentionally wanted
   - `sum`: additive measures such as volumes
   - `compounded_return`: decimal **simple** returns, compounded as
     `product(1 + r) - 1`. Never use this on prices or basis-point changes.

The prior Resampling Research/Time-Series Contraction dashboard is removed.
Its numerical and frequency-conversion use cases are retained here without its
duplicated construction/human-approval controls. The low-level
`TimeSeriesConstructionService` remains for existing notebooks and scripts.

## Model Evaluation

- **Gap-filling benchmark:** Same masked dates for all methods, ranked by MAE,
  RMSE and coverage. The masked values are part of a retrospective *research*
  comparison, not a fully out-of-time or simulated-live trading backtest.
  Retrospective methods (linear/time interpolation, random forest) are marked
  non-causal and require explicit look-ahead permission.
- **Anomaly accuracy:** Requires synthetic known-event timestamps or independently
  reviewed event labels (`date` column). Metrics are calculated *only* on each
  detector's scored monitoring range, not dates it did not evaluate. Precision,
  recall and F1 can be misleading if tick labels and detection windows differ;
  review event matching tolerances with the relevant SME.
- **Audit:** Optional save of input-series and evaluation metrics under a
  separate SQLite evaluation ID; this never approves/publishes constructed data.
- **Drift:** Reuses the canonical `DriftMonitor` with PSI, KS diagnostic, and
  missing-rate changes. PSI/KS indicate input shifts, not model accuracy, and
  KS p-values are descriptive for serially dependent financial data.

The old standalone Performance Monitoring dashboard is replaced by this page.
The underlying monitor, backtesting primitives and model-validation agents
remain reusable in Python, CLI and Jupyter.

## Anomaly Detection

The former standalone `Anomaly RAG` UI has been consolidated into the main
Anomaly Detection workspace. Users select statistical, ML, numerical-vector,
RAG or proxy-RAG methods in one selector; RAG templates still come from
`llm_config/anomaly_instructions.yaml`. Proxy-RAG requires explicit benchmark
CSV files and does not auto-substitute proxy prices. Numerical methods work
without LLM inference. The shared provider selected in the global sidebar is
passed through the same `AppConfig` to the backend; only compact summaries may
be sent to an LLM by its governed anomaly explainer, not entire CSV arrays.

## RL and agents

The previous `RL construction` dashboard was an experimental training UI and
has been removed. It did **not** perform construction's human-approved
publication. RL inference remains selectable inside **Time-Series Construction**
and policy training is available through `stratflow_rl --help`, the Python RL
module and RL notebooks. The optional **Agents & workflows** page is the general
YAML-driven agent orchestration workbench, not another numerical construction UI.

LLM agent/prompt definitions live under **`llm_config/`** and system/UI settings
under **`config/`**. The optional bottom-of-sidebar sanity prompt checks the
selected LiteLLM connection without transmitting a financial time series.

## API examples

```python
from stratflow.config import load_app_config
from stratflow.services.research import ResearchService, ModelEvaluationService

config = load_app_config()
research = ResearchService(config)
market = research.prepare_input(uploaded_csv=None, scenario="equity")

experiment = research.compare_gap_methods(
    market.series, ["forward_fill", "linear", "kalman"],
    missing_fraction=0.10, seed=42, allow_lookahead=True,
)
print(experiment.metrics[["mae", "rmse", "coverage", "causal"]])

weekly_close = research.resample(market.series, frequency="W-FRI", rule="last")

model_eval = ModelEvaluationService(config)
monitoring = model_eval.evaluate_drift(
    market.series.iloc[:280], market.series.iloc[280:]
)
print(monitoring.metrics)
```

## Migration from v0.16

| Old dashboard page | New destination |
| --- | --- |
| `Time-series construction` | `Time-Series Construction` (same approved SQLite/LangGraph workflow) |
| `Resampling research` | `Research & Experimentation` |
| `Performance monitoring` | `Model Evaluation` |
| `Anomaly detection`, `Anomaly RAG` | `Anomaly Detection` |
| `RL construction` | RL CLI and notebooks; trained policy choice in `Time-Series Construction` |
| `Agents & workflows`, `Data Insights`, `Tools and diagnostics` | Optional advanced pages enabled via YAML |

Change any custom `dashboard.default_tab` / `dashboard.enabled_tabs` values to
these new names before starting Streamlit. No existing SQLite databases are
automatically migrated or deleted. `start_flow` remains the Conda environment.

## Quality assurance

Offline service regression tests verify reproducible masks, untouched original
observations, retrospective-mode guardrails, financially correct resampling,
detector confusion metrics and drift delegation. Streamlit navigation and
LangGraph execution require their declared dependencies and a configured
Python 3.11 environment; the minimal build runner cannot prove provider
connectivity or every interactive widget's rendering.
