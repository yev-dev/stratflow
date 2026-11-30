"""Generate a beginner-friendly, reproducible Jupyter HITL construction tutorial."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks" / "22_persisted_time_series_construction.ipynb"


def main():
    cells = []
    def md(value): cells.append(nbf.v4.new_markdown_cell(value))
    def py(value): cells.append(nbf.v4.new_code_cell(value))

    md("""# 22 · A real, auditable Time-Series Construction workflow

**Goal:** combine candidate Reuters/Bloomberg-style time series safely, compare data quality,
select source priority with **human approval 1**, run gap filling, inspect before/after metrics,
and publish only with **human approval 2**.

This notebook uses the **exact same Python service as the Streamlit dashboard**.
It stores inputs, outputs and human decisions in SQLite. No prices are sent to an LLM.

> All market data are synthetic. Vendor names illustrate the workflow; no actual Reuters or Bloomberg feed is used.

### Process

`Upload / collect → anomaly & quality report → HUMAN SOURCE APPROVAL → gap filling (optional RL) → compare → HUMAN FINAL APPROVAL → persisted output`

**Prerequisite:** `conda activate start_flow` and `python -m pip install -e '.[notebooks]'`.
""")
    py("""from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from stratflow.config import load_app_config
from stratflow.services.construction_workflow import ConstructionWorkflowService
from stratflow.reporting.construction_quality import export_construction_excel

home = Path.home() / 'stratflow'
database_file = home / 'data' / 'notebook_construction_demo.sqlite3'
database_file.parent.mkdir(parents=True, exist_ok=True)
config = load_app_config()
config = replace(config, database=replace(config.database, sqlite_path=str(database_file)))
print('Persistent SQLite database:', database_file)
""")
    md("""## Step 1 — Create two candidate sources

The first vendor is missing observations; the second has fewer gaps but may contain an
erroneous spike. A data-quality report should help an analyst choose a priority,
**not** make an irreversible automatic decision.
""")
    py("""rng = np.random.default_rng(2026)
dates = pd.bdate_range('2025-01-02', periods=220)
true_price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .009, len(dates)))),
                       index=dates, name='EQ_TEST')
reuters = true_price.copy()
reuters.iloc[38:42] = np.nan
reuters.iloc[121] = np.nan
bloomberg = true_price * (1 + rng.normal(0, .0008, len(dates)))
bloomberg.iloc[149] *= 1.17  # a synthetic bad tick
bloomberg.iloc[120] = np.nan
bloomberg.iloc[39:41] = np.nan  # two gaps shared by both vendors, so fill stage has work
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(reuters.index, reuters, label='Reuters candidate', alpha=.85)
ax.plot(bloomberg.index, bloomberg, label='Bloomberg candidate', alpha=.65)
ax.set(title='Two candidate vendors: missing quotes and one bad spike', ylabel='Price')
ax.legend(); plt.show()
""")
    md("""## Step 2 — Persist both sources and evaluate anomalies

This runs **statistical** screening, using chronological reference/calibration/monitoring
segments. Select `anomaly_method='ml'` to investigate Isolation Forest.
RAG anomaly detection is **optional** and disabled in the default profile.
The numerical quality score is a ranking aid, not an estimate of vendor truthfulness.
""")
    py("""with ConstructionWorkflowService(config) as svc:
    run_id = svc.create_run('EQ_TEST', {'Reuters': reuters, 'Bloomberg': bloomberg},
                            anomaly_method='statistical')
    run = svc.get(run_id)
    quality_table = pd.DataFrame([{'source': x['source'], **x['quality']}
                                  for x in run['candidates']])
print('Run:', run_id)
print('Current stage:', run['stage'])
display(quality_table)
""")
    md("""## Human approval gate 1 — Select source priority

Look at coverage, anomaly flags and vendor provenance. The selection below is
**explicitly made by the analyst**, not by RL or an LLM.

The first vendor wins whenever it has a quote. The next vendor is used **only when the
first is missing**. This avoids averaging inconsistent vendor levels.

To investigate using a different priority, swap the list order below.
""")
    py("""# This cell is the first human-approval action; edit the priority as appropriate.
with ConstructionWorkflowService(config) as svc:
    source_priority = ['Reuters', 'Bloomberg']
    selected = svc.approve_sources(run_id, source_priority, actor='notebook_analyst',
                                   comment='Prefer Reuters; Bloomberg only as a fallback')
    lineage = pd.DataFrame(svc.store.get_construction_lineage(run_id))
    print('Stage:', svc.get(run_id)['stage'])
    print('Source contributions:', lineage['source'].value_counts().to_dict())
""")
    md("""## Step 3 — Construct the proposal (not published)

Use the six approved methods. `forward_fill` is causal; interpolation using future
observations must be explicitly enabled for historical experiments.

If you have trained a compatible RL policy **and enabled RL construction in config**,
change `method='forward_fill'` to `method='rl'` to let that policy select a method.
A ReAct/LLM investigation may discuss aggregate metrics but must never alter prices.
""")
    py("""with ConstructionWorkflowService(config) as svc:
    metrics = svc.build_candidate(run_id, method='forward_fill',
                                  allow_lookahead=False)
    comparison = svc.compare(run_id)
    print('Current stage:', svc.get(run_id)['stage'])
    display(pd.DataFrame({'metric': ['Missing before','Missing after','Filled','Observed changed'],
                          'value': [metrics['missing_before'],metrics['missing_after'],
                                    metrics['filled'],metrics['observed_values_changed']]}))
""")
    md("""## Step 4 — Compare before and after, not just a smooth-looking chart

The reconstructed path must preserve every original observed quote. Monitor changes
in return volatility and maximum moves; a model that suppresses real shocks can be
unsuitable for Market Risk even if it visually looks smooth.

The error against **truly missing** ground truth is unknown. In this synthetic exercise
we can calculate it because the original simulation is retained; that is not possible
for live, genuinely missing observations.
""")
    py("""fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                      gridspec_kw={'height_ratios': [3, 1]})
ax1.plot(comparison.index, comparison['source_selected'], color='gray',
         label='Selected original', alpha=.8)
ax1.plot(comparison.index, comparison['proposed'], color='teal',
         label='Proposed repaired', ls='--')
missing = comparison['was_missing']
ax1.scatter(comparison.index[missing], comparison.loc[missing, 'proposed'],
            color='darkorange', s=42, label='Imputed points')
ax1.legend(); ax1.set_ylabel('Price'); ax1.set_title('Human review: source versus reconstructed')
ax2.plot(comparison.index, comparison['difference'].fillna(0), color='teal')
ax2.set_ylabel('Difference'); ax2.set_xlabel('Timestamp')
plt.tight_layout(); plt.show()
print('Before metrics:', metrics['before'])
print('After metrics:', metrics['after'])
""")
    md("""## Human approval gate 2 — Approve, reject, or retry

A rejected proposal returns to the gap-filling stage; the same run can then propose
another method. Only final approval creates an `approved` series in SQLite.
The model cannot skip this step.
""")
    py("""# This cell performs the SECOND human-approval decision.
with ConstructionWorkflowService(config) as svc:
    approved_series_id = svc.review_final(run_id, approve=True,
                                          actor='notebook_analyst',
                                          comment='Approved the simulated series after reviewing differences')
    print('Published ID:', approved_series_id)
    print('Stage:', svc.get(run_id)['stage'])
""")
    md("""## Step 5 — Export the Excel quality report and resume after restart

The report includes vendor quality, scored anomalies, source priority provenance,
before/after observations, statistical comparisons and both human approvals.
The run state survives this notebook/kernel being closed.
""")
    py("""with ConstructionWorkflowService(config) as svc:
    final = svc.get(run_id)
    exported = export_construction_excel(svc, run_id)
    report_file = home / 'reports' / f'construction_{run_id[:12]}.xlsx'
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_bytes(exported)
    output = svc.store.select_series(final['state']['approved_series_id'])
    print('Excel:', report_file)
    print('Stored series:', len(output), 'observations')
    display(pd.DataFrame(final['events'])[['event', 'actor', 'created_at']])
""")
    md("""## Optional: interactive selection widgets in Jupyter

For an even more interactive notebook, install `ipywidgets` (included in the `notebooks` extra)
and use the code below **before the source-approval cell**. It renders vendor selection
widgets. The selection has to be copied into the first approval call; simply displaying
a widget does not approve a financial series.
""")
    py("""try:
    import ipywidgets as widgets
    vendor_widget = widgets.SelectMultiple(
        options=['Reuters', 'Bloomberg'], value=('Reuters', 'Bloomberg'),
        description='Vendors')
    display(vendor_widget)
    print('Chosen ordering is visible as:', list(vendor_widget.value))
except ImportError:
    print('ipywidgets is optional: pip install ipywidgets')
""")
    md("""### Suggested experiments

1. Reverse source priority and note the changes in provenance and anomaly flags.
2. Remove the second vendor to create true gaps, then compare forward-fill and Kalman.
3. Try retrospective linear interpolation with `allow_lookahead=True` (historical-only).
4. Switch to the `ml` anomaly model; RAG stays optional.
5. Reject a proposal (`approve=False`), re-run construction and approve a different result.

For real deployments, add source entitlements, retention and access controls, a trading
calendar, market-specific tolerance thresholds and delayed validation against later source corrections.
""")
    book = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}})
    nbf.validate(book)
    DEST.write_text(nbf.writes(book), encoding="utf-8")
    print('Created', DEST)


if __name__ == '__main__':
    main()
