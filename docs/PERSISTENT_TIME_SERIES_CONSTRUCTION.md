> **v0.17 notice:** As of v0.17.0 use the **Time-Series Construction** page; the old Resampling Research page has been replaced by **Research & Experimentation**. See [workspace migration](WORKSPACES_0.17.0.md).

# Persisted, two-review Time-Series Construction (v0.11)

This feature implements a **stateful data-quality workflow**, not a model that invents prices.
The same `ConstructionWorkflowService` is called from Streamlit and notebooks; all
persistence uses the existing `DBStore` interface / `create_db_store()` factory.
SQLite is the initial implementation, with PostgreSQL replaceable behind `DBStore`.

## Stages and human-in-the-loop contract

```text
CSV imports: Reuters, Bloomberg, Vendor C
   ↓ validated numeric timestamp series
SQLite raw series + vendor quality + anomaly scores
   ↓ recommended vendor quality (advisory)
[HUMAN GATE 1] select 1..N sources and their priority
   ↓ selected series + per-timestamp vendor provenance saved
Optional read-only LLM explanation (aggregated statistics only)
   ↓ explicit gap-filling method or approved RL policy (if enabled)
SQLite proposal + statistical before/after report
   ↓
[HUMAN GATE 2] approve / reject the proposed output
   ├── reject → choose and run another filling method
   └── approve → immutable-intent published series reference, with review audit
```

Stages are `awaiting_source_selection`, `awaiting_gap_fill`,
`awaiting_final_approval`, and `approved`. The service rejects attempts to
skip a stage or approve a second time. `create_run` scores candidates before
source approval, and can use conventional `statistical`, `ml` or `vector`
detectors or the `rag` detector. Choose `rag` for historical-window retrieval. `proxy_rag` is not a vendor-source QA default; it
requires a separately aligned proxy series.

## How vendor selection works

If you select `['Reuters', 'Bloomberg']`, the first nonmissing Reuters quote
is kept on each timestamp; Bloomberg is used only when the Reuters quote is
missing. Neither data-source values nor LLM responses are averaged or used
to *replace anomalous-but-present observations*. Suspect observed values must
be investigated and corrected upstream, using an independently reviewed
quality policy. Anomaly scores remain advisory.

The source ranking uses a simple **heuristic**, currently missing rate (55%),
flat return rate (20%) and detected anomaly rate (25%), rather than claiming
one vendor has superior truth. If a detector lacks enough history the status
is `insufficient_history` and its anomaly rate is unknown; do not interpret
an unavailable score as proof of clean data. Quality rules should ultimately
be instrument-specific (FX, equity, vol, bond) and backed by source SLAs.

## SQLite schema

The existing `series_values` and `operations` tables remain the single
store of raw and reconstructed observations and execution summaries.
Additional new tables are created automatically in existing databases:

| Table | Contents |
|---|---|
| `construction_runs` | Run ID, asset, stage, state JSON, timestamps |
| `construction_candidates` | Vendor name, original series ID, scored series ID, QA metrics |
| `construction_events` | Append-only approval/rejection and execution actions, actor, notes |
| `construction_lineage` | UTC timestamp and vendor used in final selected series |
| `series_values` | All raw candidate values, selected series, proposed repair and approved output |
| `operations` | Approved reconstruction metadata and audit trace |

The same configured `database.sqlite_path` (default `~/stratflow/data/stratflow.sqlite3`)
is used for all of this. Update the DBStore factory when introducing PostgreSQL;
never write raw SQL directly in a dashboard or notebook.

> This is a research implementation. Add authentication, DB-level write
> permissions, transactional group commits, access control and robust schema
> migration tooling before production use. The current reviewed series are
> separately stored under a new output ID, but do not constitute cryptographic
> immutability or full event-sourced replay protection.

## Jupyter and Python usage — no Streamlit required

```python
from stratflow.config import load_app_config
from stratflow.services.construction_workflow import ConstructionWorkflowService
from stratflow.reporting.construction_quality import export_construction_excel

config = load_app_config(profile="dev")
with ConstructionWorkflowService(config) as svc:
    run = svc.create_run("EQ_TEST", {
        "Reuters": reuters_series, "Bloomberg": bloomberg_series,
    }, anomaly_method="statistical")

# Human gate 1: explicit choice and priority
with ConstructionWorkflowService(config) as svc:
    svc.approve_sources(run, ["Reuters", "Bloomberg"], actor="analyst")
    qa = svc.build_candidate(run, method="forward_fill")
    comparison = svc.compare(run)  # DataFrame for charts / investigations
    report_bytes = export_construction_excel(svc, run)

# Human gate 2: must explicitly accept or reject
with ConstructionWorkflowService(config) as svc:
    approved_series_id = svc.review_final(run, approve=True,
                                          actor="analyst", comment="QA approved")
    approved_series = svc.store.select_series(approved_series_id)
```

See `notebooks/22_persisted_time_series_construction.ipynb` for a complete,
plotted and reproducible experiment, including synthetic vendor data, source
selection, optional RL and Excel reporting.

## Streamlit

Start `python -m streamlit run dashboard/app.py` and open **Time-series construction**.
The page resumes an existing run by ID or creates a new one. It shows vendor
scores, source priority selection, approval controls, gap-filling options,
comparison graphs, original-versus-repaired values, drift-relevant metrics,
lineage and downloadable Excel reporting. The older **Resampling research**
tab remains available for historical gap-filling experiments.

## What the LLM may and may not do

With `construction.llm_context_enabled: true`, the optional analyst assistant
receives only **aggregated** quality metrics (`missing_rate`, anomaly counts,
rank score and stages) plus the user's prompt; raw data points, returns and
series arrays are not sent to the language model. It may explain why a
selected source deserves further investigation. It cannot approve an action,
modify numeric scores, select a vendor automatically, impute a value or
publish a constructed series. These constraints are in the service and
schema rather than only in the prompt.

## Metrics and limitations

- Missing values before/after, filled count, unchanged observed ticks.
- Level standard deviation, return volatility and max absolute return
  before and after. A point-wise reconstruction error cannot be measured
  for **truly unknown** missing observations, so it is not reported.
- Excel includes quality, anomaly scores, vendor lineage, before/after values,
  metrics and user-event history. Long tabular sheets are capped for export;
  full sequences remain in SQLite.
- Anomaly screening is not a quality guarantee. Reproducing an extreme but
  legitimate shock or discarding it requires domain-specific adjudication.
- For historical vendor reconstruction, `linear`, `time`, and `random_forest`
  can use future data **only when** `allow_lookahead=True`. Live construction
  must enforce causal methods and proper market trading calendars.
- A `GapMethod='rl'` choice is available only when
  `construction.rl_enabled: true` and a compatible saved policy exists.
  RAG remains optional, and the RL policy cannot skip either approval gate.
